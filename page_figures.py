"""
Real figures for the Trade page's own read of a symbol (analyze.py, PAGE_READ).

analyze.py is shared: the bot's `--mode=scan` and the daemon run the same
analyze_ticker(). Its stand-in values (a fixed table of sector P/Es, a 5% rate,
"after the close" for every report, 1.00x options flow when nothing traded) are
the bot's inputs too, so they stay as they are there. This module holds what the
page uses in their place. Every function answers None when there is no real
figure, and the page then says "not available" and leaves it out of the verdict.
"""
import json
import math
import os
import re
import sys
import threading
import time
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from storage_config import CACHE_DIR

_CACHE = os.path.join(CACHE_DIR, "page_figures.json")
_CACHE_SECONDS = 6 * 3600
_ET = ZoneInfo("America/New_York")

# Yahoo's sector names -> the State Street fund that holds that sector's S&P 500 companies.
SECTOR_FUNDS = {
    "Technology": "XLK", "Consumer Cyclical": "XLY", "Communication Services": "XLC",
    "Healthcare": "XLV", "Financial Services": "XLF", "Basic Materials": "XLB",
    "Industrials": "XLI", "Consumer Defensive": "XLP", "Energy": "XLE",
    "Utilities": "XLU", "Real Estate": "XLRE",
}


# ── Benchmarks ───────────────────────────────────────────────────────────────

def _load_cache():
    try:
        with open(_CACHE, encoding="utf8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_cache(cache):
    tmp = f"{_CACHE}.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf8") as f:
            json.dump(cache, f)
        os.replace(tmp, _CACHE)
    except OSError as e:
        print(f"page_figures: cache not saved: {type(e).__name__}", file=sys.stderr)


def last_fred_value(csv_text):
    """(value, date) of the newest filled row in a FRED CSV, or None."""
    for line in reversed(csv_text.strip().split("\n")[1:]):
        day, _, raw = line.partition(",")
        if re.fullmatch(r"-?\d+(\.\d+)?", raw.strip()):  # an unfilled day is "." or empty
            return float(raw), day.strip()
    return None


def _fetch_yield(series):
    import requests
    start = (date.today() - timedelta(days=30)).isoformat()
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}", timeout=5)
    r.raise_for_status()
    got = last_fred_value(r.text)
    return got[0] if got else None


def _fetch_fund_pe(fund):
    import yfinance as yf
    pe = (yf.Ticker(fund).info or {}).get("trailingPE")
    return round(float(pe), 1) if pe and float(pe) > 0 else None


def benchmarks(sector, fetch_yield=_fetch_yield, fetch_fund_pe=_fetch_fund_pe):
    """
    What the page compares a stock with: its sector fund's trailing P/E (Yahoo),
    the 3-month bill (option pricing) and the 10-year Treasury yield (FRED). None
    for each one that could not be read. Read side by side, kept for six hours.
    """
    fund = SECTOR_FUNDS.get(sector or "")
    jobs = {"DGS3MO": lambda: fetch_yield("DGS3MO"), "DGS10": lambda: fetch_yield("DGS10")}
    if fund:
        jobs[fund] = lambda: fetch_fund_pe(fund)
    cache, now, got, wait = _load_cache(), time.time(), {}, []

    def read(key, job):
        try:
            got[key] = job()
        except Exception as e:
            print(f"page_figures: {key} not read: {type(e).__name__}", file=sys.stderr)

    for key, job in jobs.items():
        hit = cache.get(key)
        if hit and now - hit.get("at", 0) < _CACHE_SECONDS:
            got[key] = hit["value"]
        else:
            # daemon threads: a source that hangs must not hold up the page's process
            wait.append((key, threading.Thread(target=read, args=(key, job), daemon=True)))
    for _, t in wait:
        t.start()
    for _, t in wait:
        t.join(max(0.1, now + 7 - time.time()))
    got = dict(got)  # a source answering later changes nothing below
    for key, _ in wait:
        if got.get(key) is not None:
            cache[key] = {"value": got[key], "at": now}
    if wait:
        _save_cache(cache)
    return {"sector_fund": fund, "sector_pe": got.get(fund) if fund else None,
            "bill_yield": got.get("DGS3MO"), "bond_yield": got.get("DGS10")}


# ── Expiries and strikes ─────────────────────────────────────────────────────

def today_et():
    """The calendar day in New York, where the options and the reports are dated."""
    return datetime.now(_ET).date()


def days_until(day, today=None):
    """Whole calendar days from today in New York to an ISO day, never below 0."""
    return max((date.fromisoformat(str(day)[:10]) - (today or today_et())).days, 0)


def expiries_to_read(dated, count=8):
    """
    The nearest `count` expiries out of [(days, expiry)], sorted. A stock with an
    expiry every day would stop short of a month, so the one nearest 30 days
    takes the last place when it isn't among them.
    """
    near = sorted(dated)[:count]
    month = min(dated, key=lambda x: abs(x[0] - 30), default=None)
    return near if month is None or month in near else near[:count - 1] + [month]


def month_ahead(surface):
    """The point of the volatility surface nearest 30 days, or None."""
    return min(surface or [], key=lambda v: abs(v["days"] - 30), default=None)


def strike_text(strike):
    """12 for 12.0, 12.50 for 12.5: a strike as the chain lists it."""
    return f"{strike:.0f}" if float(strike).is_integer() else f"{strike:.2f}"


def open_interest(calls, puts):
    """Both chains with gaps in open interest as 0, or None when none is open on either."""
    if calls is None or puts is None or "openInterest" not in calls.columns or "openInterest" not in puts.columns:
        return None
    filled = [c.assign(openInterest=c["openInterest"].fillna(0)) for c in (calls, puts)]
    return filled if sum(c["openInterest"].sum() for c in filled) > 0 else None


# ── Leveraged and inverse funds ──────────────────────────────────────────────

# Daily multiple of each fund in analyze.LEVERAGED_ETFS that this repo names
# elsewhere with its multiple (shared/inverseEtfs.ts, position_sizing.py, the
# fund names in test_leveraged_etf_filter.py and research/csp_sim_asset_names.json).
# The single-stock bear funds move once against the stock, not twice.
_FUND_MULTIPLES = {
    "SSO": 2, "SDS": -2, "QLD": 2, "QID": -2, "TNA": 3, "TZA": -3, "FAS": 3, "FAZ": -3,
    "UGL": 2, "GLL": -2, "UBT": 2, "TBT": -2, "ERX": 2, "ERY": -2,
    "TSLL": 2, "TSLS": -1, "NVDL": 2, "AAPU": 2, "AAPD": -1, "AMZU": 2, "AMZD": -1,
    "MSFD": -1, "METU": 2, "METD": -1, "GGLL": 2, "GGLS": -1, "MSTX": 2,
}


def multiple_from_name(name, underlying):
    """-1 for "Direxion Daily AAPL Bear 1X Shares" on AAPL. None unless the name gives both."""
    m = re.search(r"(?<![A-Za-z0-9.])(-?)(\d(?:\.\d+)?)\s?[xX](?![A-Za-z0-9])", name or "")
    if not m or not re.search(rf"\b{re.escape(underlying)}\b", name):
        return None
    size = float(m.group(2))
    against = m.group(1) or re.search(r"\b(bear|short|inverse)\b", name, re.I)
    return (-1 if against else 1) * (int(size) if size.is_integer() else size)


def funds_on(symbol, pair, names=None):
    """
    [{"ticker", "multiple"}] for the long and the inverse fund on a symbol. A fund
    whose multiple is neither listed above nor in its own name (Alpaca's asset
    list, which the bot keeps on disk) is left out.
    """
    if names is None:
        from leveraged_etf_filter import load_universe_names
        names = load_universe_names()
    found = []
    for ticker in ((pair or {}).get("bull"), (pair or {}).get("bear")):
        multiple = _FUND_MULTIPLES.get(ticker) or multiple_from_name(names.get(ticker), symbol) if ticker else None
        if multiple:
            found.append({"ticker": ticker, "multiple": multiple})
    return found


# ── One company ──────────────────────────────────────────────────────────────

def year_range(high, low, spot, info):
    """52-week high and low with the latest session counted in: the bars end the day before."""
    def seen(*values):
        return [float(v) for v in values if v is not None and float(v) > 0]
    info = info or {}
    return (round(max(seen(high, spot, info.get("regularMarketDayHigh"))), 2),
            round(min(seen(low, spot, info.get("regularMarketDayLow"))), 2))


def short_interest_date(info):
    """The settlement day Yahoo gives for its short interest, as an ISO day, or None."""
    ts = (info or {}).get("dateShortInterest")
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).date().isoformat() if ts else None


def earnings_timing(info, today=None):
    """
    "AMC", "BMO" or "During Market" from the start time Yahoo lists for the next
    report, in New York time. None while Yahoo marks the date as an estimate or
    gives no time: the page then doesn't say, and offers no trade that needs it.
    """
    ts = (info or {}).get("earningsTimestampStart")
    if not ts or (info or {}).get("isEarningsDateEstimate") is not False:
        return None
    when = datetime.fromtimestamp(float(ts), tz=timezone.utc).astimezone(_ET)
    if when.date() < (today or datetime.now(_ET).date()) or (when.hour, when.minute) == (0, 0):
        return None
    minutes = when.hour * 60 + when.minute
    return "AMC" if minutes >= 16 * 60 else "BMO" if minutes < 9 * 60 + 30 else "During Market"


def insider_net(trades, today=None, days=90):
    """
    Shares insiders bought minus shares they sold over the last `days`. Gifts,
    awards and option exercises are neither. None when the table wasn't read;
    0 when it was and nobody traded.
    """
    if trades is None or getattr(trades, "empty", True):
        return None
    day_col = next((c for c in ("Start Date", "startDate") if c in trades.columns), None)
    text_col = next((c for c in ("Text", "transactionText") if c in trades.columns), None)
    n_col = next((c for c in ("Shares", "shares") if c in trades.columns), None)
    if not (day_col and text_col and n_col):
        return None  # the vendor renamed its columns: unknown, not zero
    cutoff = (today or date.today()) - timedelta(days=days)
    net = 0
    for when, text, shares in zip(trades[day_col], trades[text_col], trades[n_col]):
        if when is None or when != when or shares is None or shares != shares:
            continue
        if when.date() < cutoff:
            continue
        words = str(text or "").lower()
        if "sale" in words or "sell" in words:
            net -= int(shares)
        elif "purchase" in words or "buy" in words:
            net += int(shares)
    return net


def for_gamma(chain, days):
    """
    The chain as compute_gex can read it: each contract's own days to expiry
    (without them it takes 30 for all) and no gaps in open interest, one of which
    turns the whole sum into NaN. None when no open interest is listed.
    """
    if chain is None or "openInterest" not in chain.columns:
        return None
    oi = chain["openInterest"].fillna(0)
    return chain.assign(openInterest=oi, daysToExpiration=max(int(days), 1)) if oi.sum() > 0 else None


def report_move(surface, days_to_report):
    """
    The average move options price in for the report itself, in percent.

    The option that outlives the report carries more variance than the last one
    before it. Take off the ordinary days between them, at the earlier option's
    rate, and what is left is the report's. None without an expiry on each side,
    or when nothing is left.
    """
    if days_to_report is None:
        return None
    points = sorted((v["days"], v["atm_iv"] / 100) for v in surface or [] if v.get("atm_iv"))
    before = [p for p in points if p[0] <= days_to_report]
    after = [p for p in points if p[0] > days_to_report]
    if not before or not after:
        return None
    (d1, iv1), (d2, iv2) = before[-1], after[0]
    left = (iv2 ** 2 * d2 - iv1 ** 2 * (d2 - 1)) / 365
    return round(math.sqrt(left * 2 / math.pi) * 100, 2) if left > 0 else None


def _figure(v):
    """A number, or None for a gap in a table."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def past_moves(reports, closes, now=None, limit=8):
    """
    How far the stock moved on its past reports, from Yahoo's report dates
    (yfinance get_earnings_dates, New York time) and daily closes.

    A report before or during the session shows in that day's close, one after the
    close in the next session's. A report without an hour could be either, so it
    is left out, as is a day that hasn't closed. All None with fewer than two.
    """
    nothing = {"avg_move_pct": None, "max_drop_pct": None, "gap_and_hold": None, "past_reports": None}
    if reports is None or closes is None or not len(reports) or not len(closes):
        return nothing
    now = now or datetime.now(_ET)
    last_closed = now.date() if now.hour >= 16 else now.date() - timedelta(days=1)
    sessions = [(t.date(), float(c)) for t, c in closes.dropna().items() if t.date() <= last_closed]
    moves, held, seen = [], [], set()
    for when, row in reports.sort_index(ascending=False).iterrows():
        if len(moves) == limit:
            break
        when = when.tz_convert(_ET) if when.tzinfo else when.tz_localize(_ET)
        day, actual = when.date(), _figure(row.get("Reported EPS"))
        if actual is None or day in seen or (when.hour, when.minute) == (0, 0):
            continue
        after_close = when.hour >= 16
        i = next((n for n, (d, _) in enumerate(sessions) if (d > day if after_close else d >= day)), None)
        if not i or (sessions[i][0] - sessions[i - 1][0]).days > 7:  # no price on each side of it
            continue
        seen.add(day)
        moves.append((sessions[i][1] / sessions[i - 1][1] - 1) * 100)
        surprise, estimate = _figure(row.get("Surprise(%)")), _figure(row.get("EPS Estimate"))
        if surprise is None and estimate is not None:
            surprise = actual - estimate
        if surprise is not None and surprise >= 0 and i + 2 < len(sessions):
            held.append(sessions[i + 2][1] > sessions[i][1])
    if len(moves) < 2:
        return nothing
    return {"avg_move_pct": round(sum(abs(m) for m in moves) / len(moves), 2), "max_drop_pct": largest_drop(moves),
            "gap_and_hold": sum(held) / len(held) >= 0.6 if held else None, "past_reports": len(moves)}


def largest_drop(moves):
    """The biggest fall on the day after a report, as a positive percent. 0 when it never fell."""
    return round(max(0.0, -min(moves)), 2) if moves else None
