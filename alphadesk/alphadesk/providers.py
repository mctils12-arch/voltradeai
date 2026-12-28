"""
AlphaDesk — data providers.

The engine talks to a `DataProvider`. Two are shipped:

  SampleProvider  invented figures, seeded by ticker. For the self-test and
                  `--sample` only: nothing it returns may reach a live report.

  LiveProvider    real adapters: SEC EDGAR, Alpaca, Polygon, Finnhub, Yahoo.
                  A figure no source gives stays None, and the engine leaves it
                  out of the score and names it as not available (2026-12-27:
                  until then the gaps were filled from SampleProvider and the
                  report called them live).

Add a new source by implementing the same methods. The engine never imports a
concrete provider directly.
"""
from __future__ import annotations

import hashlib
import statistics
import sys
import threading
from datetime import datetime, timezone
from typing import List, Optional, Protocol

from .models import (
    Quote, Fundamentals, Ownership, Filing, MarketContext, PriceBar, OptionsSnapshot,
    NewsItem,
)


# --------------------------------------------------------------------------- #
class DataProvider(Protocol):
    def quote(self, ticker: str) -> Quote: ...
    def fundamentals(self, ticker: str) -> Fundamentals: ...
    def ownership(self, ticker: str) -> Ownership: ...
    def filings(self, ticker: str, limit: int = 5) -> List[Filing]: ...
    def price_history(self, ticker: str, days: int = 365) -> List[PriceBar]: ...
    def market_context(self) -> MarketContext: ...
    def options(self, ticker: str) -> OptionsSnapshot: ...
    def news(self, ticker: str, days: int = 30) -> List[NewsItem]: ...
    def company_names(self, ticker: str) -> List[str]: ...
    @property
    def name(self) -> str: ...


# --------------------------------------------------------------------------- #
def _u(t: str, salt: str) -> float:
    """Deterministic uniform[0,1) from ticker+salt."""
    h = hashlib.sha256(f"{t.upper()}|{salt}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _between(t: str, salt: str, lo: float, hi: float) -> float:
    return lo + (hi - lo) * _u(t, salt)


class SampleProvider:
    """Plausible, internally-consistent synthetic data. Deterministic."""

    name = "sample"

    def quote(self, ticker: str) -> Quote:
        t = ticker.upper()
        price = round(_between(t, "px", 8, 600), 2)
        shares = round(_between(t, "shares", 50e6, 4e9))
        return Quote(
            ticker=t, price=price, prev_close=round(price * _between(t, "pc", 0.97, 1.03), 2),
            day_volume=int(_between(t, "vol", 5e5, 8e7)),
            avg_volume_30d=int(_between(t, "avol", 5e5, 6e7)),
            market_cap=round(price * shares),
        )

    def fundamentals(self, ticker: str) -> Fundamentals:
        t = ticker.upper()
        rev = round(_between(t, "rev", 2e8, 4e11))
        gm = round(_between(t, "gm", 0.18, 0.78), 3)
        om = round(gm * _between(t, "om", 0.25, 0.7), 3)
        nm = round(om * _between(t, "nm", 0.5, 0.85), 3)
        pe = round(_between(t, "pe", 9, 55), 1)
        return Fundamentals(
            ticker=t, revenue_ttm=rev,
            revenue_growth_yoy=round(_between(t, "rg", -0.1, 0.45), 3),
            gross_margin=gm, operating_margin=om, net_margin=nm,
            fcf_ttm=round(rev * nm * _between(t, "fcfq", 0.6, 1.2)),
            fcf_margin=round(nm * _between(t, "fcfm", 0.6, 1.2), 3),
            roe=round(_between(t, "roe", 0.02, 0.4), 3),
            roic=round(_between(t, "roic", 0.02, 0.35), 3),
            net_debt_to_ebitda=round(_between(t, "nd", -1.0, 4.5), 2),
            current_ratio=round(_between(t, "cr", 0.8, 3.5), 2),
            eps_ttm=round(_between(t, "eps", 0.5, 18), 2),
            eps_growth_yoy=round(_between(t, "epsg", -0.2, 0.5), 3),
            pe=pe, forward_pe=round(pe * _between(t, "fpe", 0.75, 1.05), 1),
            ev_ebitda=round(_between(t, "ev", 6, 28), 1),
            price_sales=round(_between(t, "ps", 0.8, 14), 1),
            pe_5y_median=round(pe * _between(t, "pem", 0.7, 1.3), 1),
            sector_pe=round(_between(t, "spe", 12, 30), 1),
        )

    def ownership(self, ticker: str) -> Ownership:
        t = ticker.upper()
        return Ownership(
            ticker=t,
            float_shares=round(_between(t, "float", 30e6, 3e9)),
            short_pct_float=round(_between(t, "short", 0.005, 0.32), 3),
            short_days_to_cover=round(_between(t, "dtc", 0.3, 9), 1),
            insider_net_6m=round(_between(t, "ins", -2e6, 3e6)),
            institutional_pct=round(_between(t, "inst", 0.3, 0.95), 3),
            institutional_net_qoq=round(_between(t, "instq", -0.08, 0.12), 3),
            borrow_fee_pct=round(_between(t, "borrow", 0.003, 0.4), 3),
        )

    def filings(self, ticker: str, limit: int = 5) -> List[Filing]:
        t = ticker.upper()
        forms = ["10-K", "10-Q", "8-K", "4", "10-Q"]
        out = []
        for i, f in enumerate(forms[:limit]):
            out.append(Filing(
                ticker=t, form=f, filed_at=f"2026-{(i % 12) + 1:02d}-15",
                title=f"{t} {f} sample filing",
                url=f"https://www.sec.gov/sample/{t}/{f}",
                text=_sample_filing_text(t, f),
            ))
        return out

    def price_history(self, ticker: str, days: int = 365) -> List[PriceBar]:
        t = ticker.upper()
        p = _between(t, "histstart", 8, 600)
        drift = _between(t, "drift", -0.0008, 0.0014)
        bars = []
        for d in range(days):
            p *= (1 + drift + (_u(f"{t}{d}", "wiggle") - 0.5) * 0.03)
            bars.append(PriceBar(date=f"day-{days - d}", close=round(p, 2)))
        return bars

    def market_context(self) -> MarketContext:
        # Stable within a session; seeded by a fixed key.
        bias = _u("MKT", "bias")
        risk_on = bias > 0.5
        return MarketContext(
            spx_above_200dma=risk_on,
            breadth_pct_above_50dma=round(_between("MKT", "breadth", 0.3, 0.75), 2),
            vix=round(_between("MKT", "vix", 12, 30), 1),
            yield_10y=round(_between("MKT", "y10", 3.2, 4.8), 2),
            yield_curve_2s10s=round(_between("MKT", "curve", -0.6, 0.8), 2),
            credit_spread_hy=round(_between("MKT", "hy", 300, 600)),
            trend_label="risk_on" if risk_on else "risk_off",
        )

    def options(self, ticker: str) -> OptionsSnapshot:
        from .options import expected_move
        t = ticker.upper()
        iv = round(_between(t, "iv", 0.18, 0.65), 3)
        hv = round(iv * _between(t, "ivhv", 0.7, 1.2), 3)
        return OptionsSnapshot(
            ticker=t,
            iv_30d=iv,
            hv_30d=hv,
            iv_rank=round(_between(t, "ivrank", 8, 92), 1),
            put_call_skew=round(_between(t, "skew", 0.0, 0.06), 3),
            expected_move_30d=expected_move(iv, 30),
            expected_move_basis="implied",
        )

    def news(self, ticker: str, days: int = 30) -> List[NewsItem]:
        # Deterministic, generic headlines — no synthetic M&A, so the catalyst
        # detector correctly finds nothing under sample data.
        t = ticker.upper()
        return [
            NewsItem(headline=f"{t} reports quarterly results in line with expectations",
                     summary="Routine operating update; no special situation.",
                     source="sample", date="2026-01-01"),
            NewsItem(headline=f"Analysts weigh in on {t} outlook",
                     summary="Mixed analyst commentary on the sector.",
                     source="sample", date="2026-01-01"),
        ]

    def company_names(self, ticker: str) -> List[str]:
        return []


def _sample_filing_text(t: str, form: str) -> str:
    tone = _u(t, "filingtone")
    pos = ("Revenue grew on strong demand; management raised full-year guidance "
           "and expanded buyback authorization.")
    neg = ("Management cited softening demand and margin pressure; the company "
           "disclosed a new investigation and going-concern language was added.")
    body = pos if tone > 0.5 else neg
    return (f"[{form}] {t}. {body} Risk factors include competition, supply "
            f"concentration, and regulatory exposure. "
            "(Sample text; the live provider returns full extracted filing body.)")


# --------------------------------------------------------------------------- #
class LiveProvider:
    """
    Real data from the site's vendor keys (Alpaca/Polygon/Finnhub), Yahoo Finance
    and SEC EDGAR. Each read is wrapped: a source that errors is logged to stderr
    and its fields stay None. Nothing here ever returns a made-up value.

    EDGAR (free, public; requires a descriptive User-Agent via EDGAR_USER_AGENT):
      - Company lookup:  https://www.sec.gov/files/company_tickers.json
      - Submissions:     https://data.sec.gov/submissions/CIK##########.json
      - Company facts:   https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json
    """

    name = "live"

    def __init__(self, keys=None, yahoo_info=None):
        from .config import load_keys
        from .market import MarketAdapter
        from . import yahoo
        self.keys = keys or load_keys()
        self.ua = self.keys.edgar_user_agent
        self.market = MarketAdapter(self.keys) if self.keys.have_alpaca else None
        self._fetch_yahoo = yahoo_info or yahoo.fetch_info
        self._yahoo: dict = {}
        self._yahoo_lock = threading.Lock()
        self._polygon_name = ""

    @staticmethod
    def _read(what: str, fn, *a):
        """fn(*a), or None when the source fails. The key never reaches the log:
        only the kind of error does (a vendor URL carries the key)."""
        try:
            return fn(*a)
        except Exception as e:
            print(f"[alphadesk] {what}: {type(e).__name__} {getattr(e, 'code', '')}".rstrip(), file=sys.stderr)
            return None

    def _yahoo_info(self, ticker: str) -> dict:
        # fundamentals() and ownership() share one read.
        with self._yahoo_lock:
            if ticker not in self._yahoo:
                self._yahoo[ticker] = self._read("yahoo", self._fetch_yahoo, ticker) or {}
            return self._yahoo[ticker]

    def company_names(self, ticker: str) -> List[str]:
        """The company's legal name from the sources a report already reads."""
        info = self._yahoo_info(ticker)
        names = [info.get("longName"), info.get("shortName"), self._polygon_name]
        return [n for n in names if isinstance(n, str) and n.strip()]

    def quote(self, ticker: str) -> Quote:
        q = self._read("quote", self.market.quote, ticker) if self.market else None
        return q or Quote(ticker=ticker.upper(), price=None)

    def fundamentals(self, ticker: str) -> Fundamentals:
        from . import yahoo
        out = Fundamentals(ticker=ticker.upper())
        if self.market and self.keys.have_finnhub:
            raw = self._read("finnhub metrics", self.market.finnhub_metric_response, ticker) or {}
            _map_finnhub_metrics(raw.get("metric") or {}, out)
            out.pe_5y_median = pe_median((raw.get("series") or {}).get("annual") or {})
        info = self._yahoo_info(ticker)
        yahoo.map_info(info, out, Ownership(ticker=ticker.upper()))
        # The sector's P/E is its fund's own trailing P/E, a weighted figure for the
        # companies it holds. A company at a loss has no P/E to set beside it.
        fund = yahoo.SECTOR_FUNDS.get(str(info.get("sector")))
        if fund and out.pe and out.pe > 0:
            fund_pe = yahoo.num(self._yahoo_info(fund), "trailingPE")
            out.sector_pe = fund_pe if fund_pe and fund_pe > 0 else None
        return out

    def ownership(self, ticker: str) -> Ownership:
        from . import yahoo
        out = Ownership(ticker=ticker.upper())
        if self.market and self.keys.have_polygon:
            ref = self._read("polygon reference", self.market.polygon_reference, ticker) or {}
            shares = (ref.get("share_class_shares_outstanding")
                      or ref.get("weighted_shares_outstanding"))
            self._polygon_name = str(ref.get("name") or "")
            if shares:
                out.shares_outstanding = float(shares)
        if self.market and self.keys.have_finnhub:
            out.insider_net_6m = self._read("finnhub insiders", self.market.finnhub_insider_net, ticker)
        yahoo.map_info(self._yahoo_info(ticker), Fundamentals(ticker=ticker.upper()), out)
        # No free source: borrow fee, and the quarterly change in institutional holders.
        return out

    def filings(self, ticker: str, limit: int = 5) -> List[Filing]:
        # Real SEC EDGAR: ticker -> CIK -> recent submissions -> latest N docs
        # with extracted text. An unknown ticker or a failed read is no filings.
        from . import edgar
        return self._read("edgar", lambda: edgar.fetch_filings(ticker, self.ua, limit=limit)) or []

    def price_history(self, ticker: str, days: int = 365) -> List[PriceBar]:
        return (self._read("price history", self.market.price_history, ticker, days) if self.market else None) or []

    def market_context(self) -> MarketContext:
        # SPY vs its 200dma and the 11 SPDR sector ETFs' breadth above their 50dma,
        # plus VIX where the Polygon plan includes it. High-yield credit spreads are
        # not shown: the free copy (ICE BofA via FRED) may not be displayed.
        from . import market_context as mc
        out = MarketContext()
        if not self.market:
            return out
        closes = self._read("market prices", self.market.price_histories, ["SPY", *mc.SECTOR_ETFS], 400) or {}
        out.spx_above_200dma = mc.above_sma(closes.get("SPY", []), 200)
        sectors = [closes.get(etf, []) for etf in mc.SECTOR_ETFS]
        # A count of 11 funds needs the 11 funds: one read out of 11 once showed as "0% of the 11".
        breadth = mc.breadth_fraction(sectors, 50) if all(len(c) >= 50 for c in sectors) else None
        out.breadth_pct_above_50dma = None if breadth is None else round(breadth, 2)
        if self.keys.have_polygon:
            v = self._read("vix", self.market.polygon_index_value, "I:VIX")
            out.vix = round(v, 1) if v else None
        if any(x is not None for x in (out.spx_above_200dma, out.breadth_pct_above_50dma, out.vix)):
            out.trend_label = mc.derive_trend(out.spx_above_200dma, out.breadth_pct_above_50dma, out.vix)
        return out

    def options(self, ticker: str) -> OptionsSnapshot:
        # Realized vol from daily closes; implied vol and skew from Alpaca's free
        # (indicative) option quotes. IV rank needs a year of implied-vol history,
        # which nothing here keeps, so it stays None.
        from . import options as opt
        out = OptionsSnapshot(ticker=ticker.upper())
        if not self.market:
            return out
        closes = [b.close for b in self.price_history(ticker, 60)]
        out.hv_30d = opt.realized_vol(closes, 30)
        if closes:
            chain = self._read("option quotes", self.market.option_snapshots, ticker, closes[-1]) or {}
            out.iv_30d, out.put_call_skew = opt.implied_from_snapshots(chain)
            if out.iv_30d is None:
                print(f"[alphadesk] option quotes: {len(chain)} contracts, no volatility in them", file=sys.stderr)
        vol = out.iv_30d or out.hv_30d
        out.expected_move_30d = opt.expected_move(vol, 30) if vol else None
        out.expected_move_basis = ("implied" if out.iv_30d else "realized") if vol else None
        return out

    def news(self, ticker: str, days: int = 30) -> List[NewsItem]:
        # Real company news via Finnhub (drives catalyst detection).
        if not (self.market and self.keys.have_finnhub):
            return []
        raw = self._read("finnhub news", self.market.finnhub_company_news, ticker, days) or []
        items: List[NewsItem] = []
        for n in raw[:40]:
            try:
                date = datetime.fromtimestamp(int(n.get("datetime") or 0), timezone.utc).strftime("%Y-%m-%d") if n.get("datetime") else ""
            except (TypeError, ValueError, OverflowError, OSError):
                date = ""
            items.append(NewsItem(
                headline=str(n.get("headline", "")),
                summary=str(n.get("summary", "")),
                url=str(n.get("url", "")),
                source=str(n.get("source", "")),
                date=date,
            ))
        return items


def pe_median(annual: dict) -> Optional[float]:
    """Median of the last five fiscal years' P/E from Finnhub's `series.annual`.
    Loss years carry no P/E; fewer than three usable years is no median."""
    rows = sorted((r for r in annual.get("pe") or [] if isinstance(r, dict) and r.get("period")),
                  key=lambda r: str(r["period"]), reverse=True)[:5]
    vals = [float(r["v"]) for r in rows if isinstance(r.get("v"), (int, float)) and r["v"] > 0]
    return round(statistics.median(vals), 1) if len(vals) >= 3 else None


def _pct(v, default):
    """Finnhub returns margins/growth as percent (e.g. 42.1); engine wants 0.421."""
    if v is None:
        return default
    try:
        return round(float(v) / 100.0, 4)
    except Exception:
        return default


def _map_finnhub_metrics(m: dict, base: Fundamentals) -> Fundamentals:
    """
    Map a Finnhub /stock/metric?metric=all `metric` object onto Fundamentals.

    Pure function (no network) so it can be unit-checked offline — see
    `alphadesk selftest`. Only fields Finnhub actually provides are overwritten,
    everything else is left as it came in (None, for a live report). Percent-valued fields (margins, growth, returns) are divided by
    100 via `_pct`; ratios/multiples are taken as-is.

    Verified against documented Finnhub field names. Two fields that the prior
    handoff mapped are deliberately NOT mapped here because they are mislabeled:
      - forward_pe <- peExclExtraTTM : peExclExtraTTM is *trailing* P/E excluding
        extraordinary items, not a forward estimate. /stock/metric exposes no
        forward P/E, so forward_pe is left to Yahoo.
      - ev_ebitda  <- currentEv/freeCashFlowTTM : that key is EV/Free-Cash-Flow,
        not EV/EBITDA. Feeding it into the EV/EBITDA factor mis-scores valuation,
        so ev_ebitda is left to Yahoo.
    """
    # Valuation / per-share (raw ratios — no /100)
    base.pe = m.get("peTTM", base.pe)
    base.price_sales = m.get("psTTM", base.price_sales)
    base.eps_ttm = m.get("epsTTM", base.eps_ttm)
    base.current_ratio = m.get("currentRatioQuarterly", base.current_ratio)
    # Growth + margins + returns (Finnhub reports these as percent)
    base.revenue_growth_yoy = _pct(m.get("revenueGrowthTTMYoy"), base.revenue_growth_yoy)
    base.eps_growth_yoy = _pct(m.get("epsGrowthTTMYoy"), base.eps_growth_yoy)
    base.gross_margin = _pct(m.get("grossMarginTTM"), base.gross_margin)
    base.operating_margin = _pct(m.get("operatingMarginTTM"), base.operating_margin)
    base.net_margin = _pct(m.get("netProfitMarginTTM"), base.net_margin)
    base.roe = _pct(m.get("roeTTM"), base.roe)
    base.roic = _pct(m.get("roiTTM"), base.roic)
    return base


def make_provider(force_sample: bool = False) -> DataProvider:
    """The live provider, whatever keys are set: with none, its report says what
    is missing. Sample figures only on the explicit `--sample`."""
    return SampleProvider() if force_sample else LiveProvider()
