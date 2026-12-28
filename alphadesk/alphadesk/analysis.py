"""
AlphaDesk — analysis pillars.

Each function turns raw provider data into a 0-100 `Pillar` with auditable
`Factor`s. Scores are intentionally transparent (no hidden weights): you can
read why a name scored what it did. The ML hook lives in engine.py; this file
is the explainable, rules-based quant layer that also serves as the model's
feature set.
"""
from __future__ import annotations

import sys
from typing import List, Optional

from .models import (
    Fundamentals, Ownership, MarketContext, Filing, Quote,
    Factor, Pillar, FilingRead, OptionsSnapshot,
)


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def _band(value: Optional[float], lo: float, hi: float) -> Optional[float]:
    """Linear map value in [lo,hi] -> [0,100]; None passes through."""
    if value is None:
        return None
    if hi == lo:
        return 50.0
    return _clamp((value - lo) / (hi - lo) * 100.0)


# What each pillar weighs, with the weight each factor carries. A factor without
# a figure is left out of the score and named, never filled in.
EXPECTED = {
    "Fundamentals": {"Revenue growth": 1.2, "Gross margin": 0.8, "Operating margin": 1.0, "FCF margin": 1.2,
                     "Return on invested capital": 1.3, "EPS growth": 1.0, "Leverage (net debt/EBITDA)": 1.1},
    "Valuation": {"P/E vs 5y median": 1.3, "P/E vs sector": 1.0, "EV/EBITDA": 0.9, "Forward earnings expansion": 0.6},
    "Supply / Demand": {"Short interest (% float)": 1.0, "Days to cover": 0.8, "Borrow fee": 0.7,
                        "Insider net buying (6m)": 1.2, "Institutional flow (QoQ)": 1.1},
    "Market Context": {"Index trend": 1.0, "Breadth": 1.0, "Volatility (VIX)": 0.8, "Credit spreads": 0.9},
    "Options": {"IV rank": 0.8, "Put/call skew": 0.9, "Implied vs realized": 0.6},
}
# As they read in a sentence.
_IN_WORDS = {
    "Revenue growth": "revenue growth", "Gross margin": "gross margin", "Operating margin": "operating margin",
    "FCF margin": "free cash flow margin", "Return on invested capital": "return on invested capital",
    "EPS growth": "earnings growth", "Leverage (net debt/EBITDA)": "debt against EBITDA",
    "P/E vs 5y median": "P/E against its own history", "P/E vs sector": "P/E against its sector",
    "EV/EBITDA": "EV/EBITDA", "Forward earnings expansion": "forward P/E",
    "Short interest (% float)": "short interest", "Days to cover": "days to cover", "Borrow fee": "borrow fee",
    "Insider net buying (6m)": "insider buying", "Institutional flow (QoQ)": "institutional flow",
    "Index trend": "S&P 500 trend", "Breadth": "market breadth", "Volatility (VIX)": "VIX",
    "Credit spreads": "credit spreads", "IV rank": "IV rank", "Put/call skew": "put/call skew",
    "Implied vs realized": "implied against realized volatility",
}


def _pillar(name: str, factors: List[Factor], note: str, seen: tuple = ()) -> Pillar:
    """A pillar whose note says what it is missing. `seen` names factors that had
    a figure but earned no line (a forward P/E above the trailing one)."""
    expected = EXPECTED[name]
    have = {f.name for f in factors} | set(seen)
    missing = [n for n in expected if n not in have]
    coverage = round(1 - sum(expected[n] for n in missing) / sum(expected.values()), 2)
    if missing:
        note = f"{note} Not available: {', '.join(_IN_WORDS[n] for n in missing)}."
    return Pillar(name, _weighted(factors), factors, note.strip(), missing, coverage)


def _avg(scores: List[Optional[float]]) -> Optional[float]:
    vals = [s for s in scores if s is not None]
    return round(sum(vals) / len(vals), 1) if vals else None


# --------------------------------------------------------------------------- #
def score_fundamentals(f: Fundamentals) -> Pillar:
    factors: List[Factor] = []

    def add(name, raw, lo, hi, w, fmt="{:.1%}"):
        s = _band(raw, lo, hi)
        if s is not None:
            factors.append(Factor(name, round(s, 1), w,
                                   f"{fmt.format(raw)} (mapped {s:.0f}/100)"))

    add("Revenue growth", f.revenue_growth_yoy, -0.05, 0.30, 1.2)
    add("Gross margin", f.gross_margin, 0.20, 0.70, 0.8)
    add("Operating margin", f.operating_margin, 0.0, 0.35, 1.0)
    add("FCF margin", f.fcf_margin, 0.0, 0.30, 1.2)
    add("Return on invested capital", f.roic, 0.05, 0.30, 1.3)
    add("EPS growth", f.eps_growth_yoy, -0.10, 0.30, 1.0)
    # Balance sheet: lower leverage is better -> invert.
    if f.net_debt_to_ebitda is not None:
        s = _band(-f.net_debt_to_ebitda, -4.0, 1.0)
        factors.append(Factor("Leverage (net debt/EBITDA)", round(s, 1), 1.1,
                              f"{f.net_debt_to_ebitda:.1f}x (lower is better)"))

    score = _weighted(factors)
    note = ("" if score is None else "Quality + growth profile." if score >= 60
            else "Watch profitability/leverage.")
    return _pillar("Fundamentals", factors, note)


def score_valuation(f: Fundamentals) -> Pillar:
    """Cheaper vs own history and sector -> higher score (room to re-rate)."""
    factors: List[Factor] = []
    # A loss has no meaningful P/E (nor negative EBITDA a multiple): scoring one
    # as a number made loss-making companies look cheap.
    pe = f.pe if f.pe and f.pe > 0 else None
    seen = ()
    if pe and f.pe_5y_median:
        rel = pe / f.pe_5y_median
        s = _band(-rel, -1.6, -0.6)  # rel<1 (below own median) scores high
        factors.append(Factor("P/E vs 5y median", round(s, 1), 1.3,
                              f"{pe:.0f} vs {f.pe_5y_median:.0f} ({rel:.2f}x)"))
    if pe and f.sector_pe:
        rel = pe / f.sector_pe
        s = _band(-rel, -1.6, -0.6)
        factors.append(Factor("P/E vs sector", round(s, 1), 1.0,
                              f"{pe:.0f} vs {f.sector_pe:.0f} for its sector's fund"))
    if f.ev_ebitda is not None and f.ev_ebitda > 0:
        factors.append(Factor("EV/EBITDA", round(_band(-f.ev_ebitda, -25, -6), 1), 0.9,
                              f"{f.ev_ebitda:.1f}x (lower cheaper)"))
    if f.forward_pe and f.forward_pe > 0 and pe:
        seen = ("Forward earnings expansion",)
    if seen and f.forward_pe < pe:
        factors.append(Factor("Forward earnings expansion", 65.0, 0.6,
                              f"fwd P/E {f.forward_pe:.0f} < trailing {pe:.0f}"))
    score = _weighted(factors)
    if (f.pe if f.pe is not None else f.eps_ttm or 0) < 0:
        note = "The company is losing money, so it has no P/E."
        return _pillar("Valuation", factors, note, seen)
    note = ("" if score is None else "Looks inexpensive on these measures." if score >= 60
            else "Fairly to richly valued: needs growth to justify it.")
    return _pillar("Valuation", factors, note, seen)


def score_supply_demand(o: Ownership, q: Quote) -> Pillar:
    """
    Reads the share-supply structure: squeeze potential (short interest, days to
    cover, borrow fee), accumulation (insider + institutional flow), and demand
    (volume vs average).
    """
    factors: List[Factor] = []
    if o.short_pct_float is not None:
        # Elevated short interest = fuel; very high can also mean broken thesis.
        s = _band(o.short_pct_float, 0.02, 0.25)
        factors.append(Factor("Short interest (% float)", round(s, 1), 1.0,
                              f"{o.short_pct_float:.1%} of float short"))
    if o.short_days_to_cover is not None:
        factors.append(Factor("Days to cover", round(_band(o.short_days_to_cover, 0.5, 7), 1), 0.8,
                              f"{o.short_days_to_cover:.1f} days of volume to cover"))
    if o.borrow_fee_pct is not None:
        factors.append(Factor("Borrow fee", round(_band(o.borrow_fee_pct, 0.01, 0.30), 1), 0.7,
                              f"{o.borrow_fee_pct:.1%} cost to borrow (squeeze proxy)"))
    if o.insider_net_6m is not None:
        s = _band(o.insider_net_6m, -1e6, 2e6)
        factors.append(Factor("Insider net buying (6m)", round(s, 1), 1.2,
                              f"{o.insider_net_6m:,.0f} net shares"))
    if o.institutional_net_qoq is not None:
        s = _band(o.institutional_net_qoq, -0.05, 0.08)
        factors.append(Factor("Institutional flow (QoQ)", round(s, 1), 1.1,
                              f"{o.institutional_net_qoq:+.1%} change in holders"))
    if q.avg_volume_30d and q.day_volume:
        ratio = q.day_volume / q.avg_volume_30d
        factors.append(Factor("Volume vs 30d avg", round(_band(ratio, 0.5, 2.5), 1), 0.6,
                              f"{ratio:.2f}x average volume"))

    return _pillar("Supply / Demand", factors, _squeeze_note(o))


def _squeeze_note(o: Ownership) -> str:
    if o.short_pct_float and o.short_pct_float > 0.20 and (o.short_days_to_cover or 0) > 4:
        return ("High short interest + slow cover + borrow cost = squeeze fuel if a "
                "catalyst hits. Asymmetric, but elevated shorts can also signal a "
                "broken story — pair with the fundamental read.")
    if o.insider_net_6m and o.insider_net_6m > 5e5:
        return "Insiders took on more shares than they sold over the last 6 months. The count can include grants and conversions, not only purchases."
    if o.insider_net_6m and o.insider_net_6m < -5e5:
        return "Insiders sold more shares than they bought over the last 6 months. Many such sales are planned well ahead."
    if o.short_pct_float is None and o.insider_net_6m is None:
        return ""
    return "Balanced supply/demand; no standout squeeze or accumulation signal."


def score_market_context(m: MarketContext) -> Pillar:
    factors: List[Factor] = []
    if m.spx_above_200dma is not None:
        factors.append(Factor("Index trend", 70.0 if m.spx_above_200dma else 30.0, 1.0,
                              "S&P above 200dma" if m.spx_above_200dma else "S&P below 200dma"))
    if m.breadth_pct_above_50dma is not None:
        factors.append(Factor("Breadth", round(_band(m.breadth_pct_above_50dma, 0.3, 0.7), 1), 1.0,
                              f"{m.breadth_pct_above_50dma:.0%} of the 11 sector funds above 50dma"))
    if m.vix is not None:
        factors.append(Factor("Volatility (VIX)", round(_band(-m.vix, -30, -12), 1), 0.8,
                              f"VIX {m.vix:.0f} (lower calmer)"))
    if m.credit_spread_hy is not None:
        factors.append(Factor("Credit spreads", round(_band(-m.credit_spread_hy, -600, -300), 1), 0.9,
                              f"HY OAS {m.credit_spread_hy:.0f}bps (tighter = risk-on)"))
    return _pillar("Market Context", factors, "" if m.trend_label == "unknown" else
                   f"Backdrop is {m.trend_label.replace('_', '-')}.")


def score_options(s: OptionsSnapshot) -> Pillar:
    """Score the options *environment* for the name (not its direction). High
    implied vol / heavy put skew / IV richly above realized read as elevated
    implied risk → lower score; calm, fairly-priced options → higher. A minor
    composite input; the actionable directional call is the OptionsView strategy.
    """
    factors: List[Factor] = []
    if s.iv_rank is not None:
        # Elevated IV rank = the market is pricing more fear/uncertainty.
        factors.append(Factor("IV rank", round(_band(-s.iv_rank, -90, -20), 1), 0.8,
                              f"IV rank {s.iv_rank:.0f} (lower = calmer)"))
    if s.put_call_skew is not None:
        factors.append(Factor("Put/call skew", round(_band(-s.put_call_skew, -0.08, 0.0), 1), 0.9,
                              f"{s.put_call_skew * 100:.1f} vol-pt put skew (lower = less downside fear)"))
    if s.iv_30d is not None and s.hv_30d and s.hv_30d > 0:
        ratio = s.iv_30d / s.hv_30d
        factors.append(Factor("Implied vs realized", round(_band(-ratio, -1.6, -0.9), 1), 0.6,
                              f"IV/HV {ratio:.2f} (>1 = options pricing in extra risk)"))
    score = _weighted(factors)
    # The options idea below calls premium expensive or cheap by premium_regime; say the same here.
    from .options import premium_regime
    rich = premium_regime(s)[0] == "expensive"
    note = "" if score is None else "Options pricing in elevated risk." if score < 45 else \
        "No unusual fear in the options, though they cost more than the stock's recent moves." if rich else \
        "Calm options pricing."
    return _pillar("Options", factors, note)


# --------------------------------------------------------------------------- #
class FilingReasoner:
    """
    Reads recent filings 'like a human'. In production this delegates to an LLM
    (Claude) for genuine reading of MD&A, risk factors, and 8-K events. Offline
    it uses a transparent keyword heuristic so the engine still runs.
    """

    RED = ["going concern", "investigation", "restatement", "subpoena", "default",
           "impairment", "decline", "weakness", "litigation", "dilution"]
    GREEN = ["raised guidance", "record", "buyback", "expanded", "strong demand",
             "beat", "accelerat", "margin expansion", "new contract"]

    def __init__(self, llm=None):
        self.llm = llm  # object with .read(filings) -> FilingRead, optional

    def read(self, filings: List[Filing]) -> Optional[FilingRead]:
        if not any((f.text or "").strip() for f in filings):
            return None  # nothing to read is no reading, not a neutral one
        if self.llm is not None:
            try:
                return self.llm.read(filings)
            except Exception as e:  # fall through to the word count
                print(f"[alphadesk] filing reader: {type(e).__name__}", file=sys.stderr)
        blob = " ".join(f.text.lower() for f in filings)
        reds = sorted({w for w in self.RED if w in blob})
        greens = sorted({w for w in self.GREEN if w in blob})
        sentiment = _clamp(50 + 8 * len(greens) - 10 * len(reds), 0, 100) / 50 - 1
        summary = (f"The filings could not be read in full just now. A word search of the last {len(filings)} "
                   f"found {len(greens)} positive and {len(reds)} cautionary terms.")
        return FilingRead(
            summary=summary, sentiment=round(sentiment, 2),
            red_flags=[r.title() for r in reds],
            catalysts=[g.title() for g in greens],
            source="heuristic",
        )


# --------------------------------------------------------------------------- #
def _weighted(factors: List[Factor]) -> Optional[float]:
    if not factors:
        return None
    tw = sum(f.weight for f in factors)
    if tw == 0:
        return None
    return round(sum(f.score * f.weight for f in factors) / tw, 1)
