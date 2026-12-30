"""
AlphaDesk — the engine.

Pulls everything from a DataProvider, scores each pillar, reads filings, blends
into a composite + verdict, then runs the tax-aware horizon comparison to find
where the after-tax alpha actually is. The composite weighting is explicit and
overridable; an optional ML `model` can replace or augment the rules score
without changing anything else.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Protocol
from zoneinfo import ZoneInfo

from . import analysis, options as options_mod, catalyst as catalyst_mod
from .models import (
    ResearchReport, Pillar, HorizonView, FilingRead, OptionsView,
)
from .providers import DataProvider, SampleProvider
from .tax import TaxProfile, after_tax_return


# Default pillar weights for the composite. Sum need not be 1; normalized.
# Options is a deliberately minor input — it shades the verdict via the implied-
# risk environment but doesn't drive it; the actionable options call is the
# defined-risk strategy attached to the report, not this score.
DEFAULT_WEIGHTS: Dict[str, float] = {
    "Fundamentals": 0.30,
    "Valuation": 0.22,
    "Supply / Demand": 0.18,
    "Market Context": 0.12,
    "Filings": 0.18,
    "Options": 0.06,
}

VERDICT_BANDS = [
    (78, "Strong Buy"),
    (62, "Buy"),
    (45, "Hold"),
    (30, "Sell"),
    (0, "Strong Sell"),
]


# Below this share of the score's weight resting on real figures, there is no verdict.
MIN_COMPLETENESS = 0.4


class NotEnoughData(Exception):
    """Raised instead of a verdict built on too little. Its text is shown to the visitor."""

    def __init__(self, ticker: str, no_price: bool, completeness: float, pillars: List[Pillar]):
        t = ticker.upper()
        if no_price:
            text = f"There is no price for {t} right now, so there is no research report. Check the symbol, or try again in a few minutes."
        else:
            names = ", ".join(p.name.replace(" / ", " and ").lower() for p in pillars if p.score is None) or "several figures"
            text = f"There isn't enough data on {t} for a verdict. Not available: {names}."
        super().__init__(text)
        self.completeness = completeness


class ModelScorer(Protocol):
    """Optional ML hook: maps pillar scores + features to a 0-100 score."""
    def score(self, features: Dict[str, float]) -> float: ...


def _verdict(score: float) -> str:
    for thresh, label in VERDICT_BANDS:
        if score >= thresh:
            return label
    return "Strong Sell"


# A last trade more than this many weekdays old is flagged. A holiday counts as one.
STALE_AFTER_DAYS = 5
_NEW_YORK = ZoneInfo("America/New_York")


def trade_day(traded_at: Optional[str]) -> Optional[date]:
    """The New York day of a trade from its own time ("2026-12-24T17:59:59.123456789Z").
    None when the source gave no time that can be read."""
    text = re.sub(r"\.\d+", "", str(traded_at or "")).replace("Z", "+00:00")
    try:
        at = datetime.fromisoformat(text)
    except ValueError:
        return None
    return at.astimezone(_NEW_YORK).date() if at.tzinfo else None


def is_stale(day: Optional[date], today: date) -> bool:
    """Is the last trade older than about five trading days?"""
    if day is None:
        return False
    weekdays = sum(1 for i in range(1, min((today - day).days, 60) + 1) if (day + timedelta(days=i)).weekday() < 5)
    return weekdays > STALE_AFTER_DAYS


def _filing_pillar_score(read: Optional[FilingRead]) -> Optional[float]:
    if read is None:
        return None
    # sentiment in [-1,1] -> [0,100]
    return round((read.sentiment + 1) / 2 * 100, 1)


def analyze(
    ticker: str,
    provider: Optional[DataProvider] = None,
    tax: Optional[TaxProfile] = None,
    weights: Optional[Dict[str, float]] = None,
    model: Optional[ModelScorer] = None,
    filing_llm=None,
) -> ResearchReport:
    provider = provider or SampleProvider()
    tax = tax or TaxProfile()
    weights = weights or DEFAULT_WEIGHTS

    # The sources don't depend on each other: read them side by side.
    with ThreadPoolExecutor(max_workers=7) as pool:
        jobs = [pool.submit(fn, *a) for fn, *a in (
            (provider.quote, ticker), (provider.fundamentals, ticker), (provider.ownership, ticker),
            (provider.market_context,), (provider.filings, ticker, 5), (provider.options, ticker),
            (provider.news, ticker))]
        q, f, o, m, filings, opt_snap, news = [j.result() for j in jobs]

    pillars: List[Pillar] = [
        analysis.score_fundamentals(f),
        analysis.score_valuation(f),
        analysis.score_supply_demand(o, q),
        analysis.score_market_context(m),
        analysis.score_options(opt_snap),
    ]
    filing_read = analysis.FilingReasoner(llm=filing_llm).read(filings)
    pillars.append(Pillar("Filings", _filing_pillar_score(filing_read), [],
                          filing_read.summary if filing_read else "Not available: recent SEC filings.",
                          [] if filing_read else ["SEC filings"], 1.0 if filing_read else 0.0))

    # Composite (explainable, weighted average of available pillars). A pillar with
    # only part of its figures counts for that part, so one line can't stand in
    # for five.
    num = den = full = 0.0
    feature_vec: Dict[str, float] = {}
    for p in pillars:
        full += weights.get(p.name, 0.1)
        if p.score is None:
            continue
        w = weights.get(p.name, 0.1) * p.coverage
        num += p.score * w
        den += w
        feature_vec[p.name] = p.score
    completeness = round(den / full, 2) if full else 0.0
    if q.price is None or completeness < MIN_COMPLETENESS:
        raise NotEnoughData(ticker, q.price is None, completeness, pillars)
    rules_score = round(num / den, 1)

    # Optional ML overlay: average the model and the rules score so the model
    # informs but never silently dominates an unexplainable verdict.
    if model is not None:
        try:
            ml = float(model.score(feature_vec))
            composite = round(0.5 * rules_score + 0.5 * _clamp01_to_100(ml), 1)
        except Exception:
            composite = rules_score
    else:
        composite = rules_score

    # Conviction scales with data completeness and how far from neutral we are.
    conviction = round(min(100, abs(composite - 50) * 1.6 * (0.5 + 0.5 * completeness)), 1)

    horizons = _horizons(composite, pillars, tax)
    best = max(horizons, key=lambda h: h.after_tax_return)

    thesis, risks = _narrative(ticker, q.price, composite, pillars, filing_read, m)

    verdict = _verdict(composite)
    options_view = OptionsView(
        snapshot=opt_snap,
        strategy=options_mod.build_strategy(verdict, q.price, opt_snap),
    )

    # Catalyst overlay: a detected pending acquisition is a special situation that
    # supersedes the fundamentals read — lead the thesis with it so the verdict
    # pill never tells a misleading story on its own. Detection scans both recent
    # news and the (now real) SEC filing text — a merger 6-K reliably states the
    # deal terms even when the news window has moved on — while only the news is
    # shown to the user.
    from .models import NewsItem as _NewsItem
    _filing_sources = [
        _NewsItem(headline=f.title or f.form, summary=(f.text or "")[:6000],
                  url=f.url, source="SEC EDGAR", date=f.filed_at)
        for f in filings
    ]
    catalyst_view = catalyst_mod.build_view(
        catalyst_mod.detect_deal(news + _filing_sources, q.price, provider.company_names(ticker), ticker.upper()),
        q.price, news)
    if catalyst_view.catalyst.kind == "pending_acquisition" and catalyst_view.assessment:
        thesis = catalyst_view.assessment + " (Fundamentals view below.) " + thesis
        risks.insert(0, "Outcome hinges on deal completion (regulatory/closing risk), "
                        "not fundamentals — size for the break scenario.")

    traded = trade_day(q.traded_at)
    return ResearchReport(
        ticker=ticker.upper(),
        as_of=traded.isoformat() if traded else "",
        price_stale=is_stale(traded, datetime.now(_NEW_YORK).date()),
        price=q.price,
        verdict=verdict,
        conviction=conviction,
        composite_score=composite,
        pillars=pillars,
        supply_demand_read=next(p.note for p in pillars if p.name == "Supply / Demand"),
        filing_read=filing_read,
        market_note=next(p.note for p in pillars if p.name == "Market Context"),
        horizons=horizons,
        best_horizon=best.label,
        thesis=thesis,
        risks=risks,
        data_completeness=completeness,
        provider=provider.name,
        options=options_view,
        catalyst=catalyst_view,
    )


def _clamp01_to_100(x: float) -> float:
    return max(0.0, min(100.0, x if x > 1 else x * 100))


def _score_of(pillars: List[Pillar], name: str, missing: float = 50) -> float:
    """A part's score, or `missing` where it has none. A score of 0 is a score."""
    score = next((p.score for p in pillars if p.name == name), None)
    return missing if score is None else score


def _horizons(composite: float, pillars: List[Pillar], tax: TaxProfile) -> List[HorizonView]:
    """
    Translate the composite into a rough expected pre-tax return for two
    horizons, then tax each appropriately. The mapping is deliberately simple
    and transparent: edge above/below neutral (50) drives expected return,
    scaled differently for a swing vs a core hold.
    """
    edge = (composite - 50) / 50.0   # -1 .. +1
    val = _score_of(pillars, "Valuation")
    sd = _score_of(pillars, "Supply / Demand")

    # Swing leans on supply/demand + momentum; core leans on value + quality.
    swing_ret = round(edge * 0.18 + (sd - 50) / 50 * 0.06, 4)        # ~ +/-24%
    core_ret = round(edge * 0.40 + (val - 50) / 50 * 0.10, 4)        # ~ +/-50% over the hold

    out = []
    for label, days, ret, note in [
        ("swing (<1y)", 120, swing_ret, "taxed as ordinary income (short-term)"),
        ("core (>1y)", 540, core_ret, "qualifies for long-term cap-gains rate"),
    ]:
        rate, at = after_tax_return(ret, days, tax)
        out.append(HorizonView(
            label=label, horizon_days=days, expected_return=ret,
            tax_rate=rate, after_tax_return=at, note=note,
        ))
    return out


def _narrative(ticker, price, composite, pillars, fr: FilingRead, m):
    bull = _score_of(pillars, "Fundamentals")
    val = _score_of(pillars, "Valuation")
    parts = []
    if bull >= 60:
        parts.append("quality fundamentals")
    if val >= 60:
        parts.append("an undemanding valuation")
    if _score_of(pillars, "Supply / Demand") >= 60:
        parts.append("supportive supply/demand")
    if fr and fr.sentiment > 0.2:
        parts.append("constructive filing tone")
    driver = ", ".join(parts) if parts else "a mixed signal set"
    thesis = f"{ticker.upper()} scores {composite:.0f}/100 overall, driven by {driver}."
    if m.trend_label != "unknown":
        thesis += f" The market backdrop is {m.trend_label.replace('_', '-')}."

    risks: List[str] = list(fr.red_flags) if fr else []
    if val < 40:
        risks.append("Valuation is stretched — multiple compression risk if growth slows.")
    if bull < 40:
        risks.append("Weak fundamentals — profitability/leverage need watching.")
    if m.trend_label == "risk_off":
        risks.append("Risk-off market backdrop is a headwind regardless of the name.")
    if not risks:
        risks.append("No standout red flags, but model verdicts are not certainty.")
    return thesis, risks
