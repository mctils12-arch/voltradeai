"""
AlphaDesk — company figures from Yahoo Finance (free, no key).

Fills what the keyed vendors on this plan don't return: short interest, days to
cover, institutional holdings, forward P/E, EV/EBITDA, free cash flow and debt.
`yfinance` is imported lazily, so the core stays dependency-free; without it, or
when Yahoo doesn't answer, every one of these fields stays None.

The mapping is pure (`map_info`) so it can be checked offline.
"""
from __future__ import annotations

import re
from typing import Optional

from .models import Fundamentals, Ownership

# Yahoo's sector names -> the State Street fund that holds that sector's S&P 500 companies.
SECTOR_FUNDS = {
    "Technology": "XLK", "Consumer Cyclical": "XLY", "Communication Services": "XLC",
    "Healthcare": "XLV", "Financial Services": "XLF", "Basic Materials": "XLB",
    "Industrials": "XLI", "Consumer Defensive": "XLP", "Energy": "XLE",
    "Utilities": "XLU", "Real Estate": "XLRE",
}

_SHARE_CLASS = re.compile(r"^([A-Z]+)\.([A-Z])$")


def yahoo_symbol(ticker: str) -> str:
    """Yahoo writes share classes with a dash: BRK.B is BRK-B there."""
    return _SHARE_CLASS.sub(r"\1-\2", ticker.upper())


def fetch_info(ticker: str) -> dict:
    import yfinance as yf
    return yf.Ticker(yahoo_symbol(ticker)).info or {}


def num(info: dict, key: str) -> Optional[float]:
    v = info.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
        return None
    return float(v)


def map_info(info: dict, f: Fundamentals, o: Ownership) -> None:
    """Write Yahoo's figures into the empty fields of `f` and `o`. A figure
    another source already gave is kept; a missing one stays None."""
    def fill(obj, name, value):
        if value is not None and getattr(obj, name) is None:
            setattr(obj, name, value)

    fill(f, "pe", num(info, "trailingPE"))
    fill(f, "forward_pe", num(info, "forwardPE"))
    fill(f, "ev_ebitda", num(info, "enterpriseToEbitda"))
    fill(f, "eps_ttm", num(info, "trailingEps"))
    fill(f, "revenue_ttm", num(info, "totalRevenue"))
    fill(f, "fcf_ttm", num(info, "freeCashflow"))
    if f.fcf_ttm is not None and f.revenue_ttm and f.revenue_ttm > 0:
        fill(f, "fcf_margin", round(f.fcf_ttm / f.revenue_ttm, 4))
    debt, cash, ebitda = num(info, "totalDebt"), num(info, "totalCash"), num(info, "ebitda")
    if debt is not None and cash is not None and ebitda and ebitda > 0:
        fill(f, "net_debt_to_ebitda", round((debt - cash) / ebitda, 2))
    for name, key in (("gross_margin", "grossMargins"), ("operating_margin", "operatingMargins"),
                      ("net_margin", "profitMargins"), ("revenue_growth_yoy", "revenueGrowth"),
                      ("roe", "returnOnEquity")):
        fill(f, name, num(info, key))

    fill(o, "float_shares", num(info, "floatShares"))
    fill(o, "shares_outstanding", num(info, "sharesOutstanding"))
    fill(o, "short_pct_float", num(info, "shortPercentOfFloat"))
    fill(o, "short_days_to_cover", num(info, "shortRatio"))
    fill(o, "institutional_pct", num(info, "heldPercentInstitutions"))
