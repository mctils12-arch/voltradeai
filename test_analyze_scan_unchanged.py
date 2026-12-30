"""
analyze_ticker() is shared: the bot's scan and the Trade page run the same
function. On the same made-up inputs the scan must print, byte for byte, what it
printed on 2026-12-28 (scripts/fixtures/analyze_scan_unchanged.json), while the
page's read uses its own figures.
"""
import datetime as dt
import json
import math
import os
import sys
import types

import pandas as pd
import pytest

pytest.importorskip("scipy")
import analyze  # noqa: E402
import page_figures as pf  # noqa: E402

GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "fixtures", "analyze_scan_unchanged.json")
NOW = dt.datetime(2026, 12, 28, 11, 0)
EXPIRIES = {3: 0.62, 4: 0.55, 11: 0.58, 18: 0.47, 25: 0.44, 32: 0.41, 39: 0.40, 46: 0.39, 53: 0.385, 81: 0.37}
STRIKES = [80 + 2.5 * i for i in range(17)]


class Frozen(dt.datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return cls(*NOW.timetuple()[:6])
        return cls.fromtimestamp(NOW.replace(tzinfo=dt.timezone(dt.timedelta(hours=-5))).timestamp(), tz)


class FrozenDate(dt.date):
    @classmethod
    def today(cls):
        return cls(NOW.year, NOW.month, NOW.day)


def bars(n):
    idx = pd.bdate_range(end="2026-12-24", periods=n)
    close = [100 * (1 + 0.03 * math.sin(i / 3) + 0.01 * math.cos(i * 1.7)) for i in range(n)]
    close[-1] = 100.0
    return pd.DataFrame({"Open": close, "High": [c * 1.012 for c in close], "Low": [c * 0.989 for c in close],
                         "Close": close, "Volume": [1_000_000 + 13_000 * (i % 11) for i in range(n)]}, index=idx)


def chain(days, iv, shares=1):
    t = days / 365
    calls, puts = [], []
    for i, k in enumerate(STRIKES):
        smile = iv + 0.0008 * (100 - k)
        for rows, kind in ((calls, "call"), (puts, "put")):
            fair = analyze.black_scholes(100.0, k, t, 0.05, smile, kind)["price"]
            rows.append({"strike": k, "bid": round(max(fair - 0.06, 0.01), 2), "ask": round(fair + 0.06, 2), "lastPrice": round(fair, 2),
                         "impliedVolatility": smile, "openInterest": (400 + 37 * i) * shares,
                         "volume": 40 + 3 * i if kind == "call" else 30 + 2 * i})
    return types.SimpleNamespace(calls=pd.DataFrame(calls), puts=pd.DataFrame(puts))


class FakeTicker:
    shares = 1

    def __init__(self, symbol):
        self.options = [(NOW.date() + dt.timedelta(days=d)).isoformat() for d in EXPIRIES]
        self.info = {
            "longName": "Test Co", "sector": "Technology", "forwardPE": 25.0, "trailingPE": 40.0, "trailingEps": 5.0,
            "priceToBook": 3.0, "regularMarketDayHigh": 109.0, "regularMarketDayLow": 99.0, "shortPercentOfFloat": 0.17,
            "shortRatio": 6.1, "dateShortInterest": 1765756800, "sharesOutstanding": 1_000_000, "floatShares": 900_000,
        }
        self.calendar = {"Earnings Date": [dt.datetime(2027, 1, 2, 16, 30)]}
        ts = pd.Timestamp
        self.insider_transactions = pd.DataFrame([(ts("2026-12-01"), "Sale at price 9 per share.", 400)], columns=["Start Date", "Text", "Shares"])
        # quarter ends, as Yahoo indexes this table
        self.earnings_history = pd.DataFrame(
            {"epsEstimate": [1.0, 1.1, 1.2, 1.3], "epsActual": [1.1, 1.2, 1.1, 1.5]},
            index=pd.to_datetime(["2025-12-31", "2026-03-31", "2026-06-30", "2026-09-30"]))
        self.quarterly_earnings = None

    def get_earnings_dates(self, limit=12):
        when = [f"{d} {t}" for d, t in (("2027-01-02", "16:00"), ("2026-10-29", "16:00"), ("2026-07-30", "16:00"),
                                        ("2026-04-29", "07:00"), ("2026-01-28", "16:00"))]
        return pd.DataFrame({"EPS Estimate": [1.4, 1.3, 1.2, 1.1, 1.0], "Reported EPS": [None, 1.5, 1.1, 1.2, 1.1],
                             "Surprise(%)": [None, 15.4, -8.3, 9.1, 10.0]},
                            index=pd.DatetimeIndex(when, name="Earnings Date").tz_localize("America/New_York"))

    def option_chain(self, exp):
        days = (dt.date.fromisoformat(exp) - NOW.date()).days
        return chain(days, EXPIRIES[days], self.shares)

    def history(self, **_k):
        return bars(500)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(dt, "datetime", Frozen)
    monkeypatch.setattr(analyze, "datetime", Frozen)
    monkeypatch.setattr(pf, "datetime", Frozen)
    monkeypatch.setattr(pf, "date", FrozenDate)
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=FakeTicker))
    monkeypatch.setattr(analyze, "_fetch_alpaca_bars", lambda sym, days=365: bars(30 if sym == "SPY" else 252))
    monkeypatch.setattr(analyze.live_price, "latest", lambda *a, **k: {"price": 104.5, "source": "latest_trade", "asof": "2026-12-28T16:00:00Z"})
    monkeypatch.setattr(analyze, "get_sentiment", lambda _s: {
        "score": 60, "signal": "Bullish", "bull_pct": 70.0, "reddit_buzz": 0.5, "trend_spike": 1.0,
        "contrarian_flag": None, "sources": {"stocktwits": True, "reddit": False, "trends": False}})
    monkeypatch.setattr(pf, "benchmarks", lambda sector: {"sector_fund": "XLK", "sector_pe": 38.2, "bill_yield": 5.0, "bond_yield": 4.1})

    def go(page, symbol="AAPL"):
        monkeypatch.setattr(analyze, "PAGE_READ", page)
        return analyze.analyze_ticker_rpc(symbol)
    return go


def scan_text(run):
    out = {"scan": {s: run(False, s) for s in ("AAPL", "QQQ")}, "quick_scan": analyze.quick_scan("AAPL")}
    c = chain(18, 0.47)
    out["spreads"] = [analyze.build_bull_call_spread(c.calls, 101.0, 18 / 365, 0.05, 20.0, "2027-01-15"),
                      analyze.build_bear_put_spread(c.puts, 101.0, 18 / 365, 0.05, 20.0, "2027-01-15"),
                      analyze.build_short_straddle(c.calls, c.puts, 101.0, 18 / 365, 0.05, 20.0, "2027-01-15"),
                      analyze.build_iron_condor(c.calls, c.puts, 101.0, 18 / 365, 0.05, 20.0, "2027-01-15")]
    out["earnings"] = analyze.get_earnings_intelligence("AAPL", FakeTicker("AAPL"), 100.0, 40.0)
    return json.dumps(out, indent=0)


def test_the_bots_scan_is_byte_for_byte_what_it_was(run):
    with open(GOLDEN, encoding="utf8") as f:
        assert scan_text(run) == f.read()


def test_a_page_read_leaves_nothing_behind_for_the_scan(run):
    before = scan_text(run)
    page = run(True)
    assert page != run(False) and "error" not in page
    assert scan_text(run) == before


# ── What the page shows instead ──────────────────────────────────────────────

def test_past_moves_are_measured_on_the_report_days(run, monkeypatch):
    closes = bars(500)
    for day, c in (("2026-10-29", 100.0), ("2026-10-30", 106.0), ("2026-10-28", 100.0), ("2026-07-30", 100.0), ("2026-07-31", 92.0),
                   ("2026-04-28", 100.0), ("2026-04-29", 104.0), ("2026-01-28", 100.0), ("2026-01-29", 102.0)):
        closes.loc[day, "Close"] = c
    monkeypatch.setattr(FakeTicker, "history", lambda self, **_k: closes)
    intel = run(True)["earnings_intel"]
    assert (intel["avg_move_pct"], intel["max_drop_pct"], intel["past_reports"]) == (5.0, 8.0, 4)
    assert run(False)["earnings_intel"]["avg_move_pct"] != 5.0  # quarter ends


def test_without_report_dates_the_verdict_does_not_rest_on_past_moves(run, monkeypatch):
    monkeypatch.setattr(FakeTicker, "get_earnings_dates", lambda self, limit=12: None)
    page = run(True)
    assert [page["earnings_intel"][k] for k in ("avg_move_pct", "max_drop_pct", "options_edge", "gap_and_hold")] == [None] * 4
    assert "iv_crush_score" not in page["edge_factors"]
    assert page["earnings_intel"]["days_to_earnings"] == 5 and page["recommendation"]["action"] != "BUY CALL SPREAD"

    def fails(self, limit=12):
        raise ImportError("lxml")
    monkeypatch.setattr(FakeTicker, "get_earnings_dates", fails)
    assert run(True)["earnings_intel"]["avg_move_pct"] is None


def test_the_report_move_is_found_with_an_expiry_the_day_after(run, monkeypatch):
    """Report in 10 days, expiries in 4, 11, 18 and 25: an 8% event is a 6.4% average move."""
    def iv(days):
        return math.sqrt((0.30 ** 2 * (days - (days > 10)) / 365 + (0.08 ** 2 if days > 10 else 0)) * 365 / days)
    real = FakeTicker.__init__

    def init(self, symbol):
        real(self, symbol)
        self.options = [(NOW.date() + dt.timedelta(days=d)).isoformat() for d in (4, 11, 18, 25)]
        self.calendar = {"Earnings Date": [dt.date(2027, 1, 7)]}

    def flat(self, exp):
        days = (dt.date.fromisoformat(exp) - NOW.date()).days
        c = chain(days, iv(days))
        return types.SimpleNamespace(calls=c.calls.assign(impliedVolatility=iv(days)), puts=c.puts)
    monkeypatch.setattr(FakeTicker, "__init__", init)
    monkeypatch.setattr(FakeTicker, "option_chain", flat)
    page = run(True)
    assert [v["days"] for v in page["vol_surface"]] == [4, 11, 18, 25]
    assert page["earnings_intel"]["iv_implied_move"] == pytest.approx(6.4, abs=0.1)
    # one day short on every expiry, the one after the report counts as before it
    assert pf.report_move([dict(v, days=v["days"] - 1) for v in page["vol_surface"]], 10) is None


def test_the_headline_volatility_is_the_expiry_nearest_a_month(run):
    page, scan = run(True), run(False)
    assert (page["atm_iv"], page["atm_iv_expiry"]) == (40.6, "2027-01-29")
    assert scan["vol_surface"][0]["atm_iv"] == scan["atm_iv"]
    assert page["positioning_expiry"] == "2026-12-31"
    assert not {"atm_iv_expiry", "positioning_expiry"} & set(scan)


def test_the_year_range_holds_todays_price(run):
    page = run(True)
    assert (page["high_52"], run(False)["high_52"]) == (109.0, 105.14)
    assert page["low_52"] <= page["spot"] <= page["high_52"]
    assert pf.year_range(105.1, 94.9, 104.5, None) == (105.1, 94.9)
    assert pf.year_range(105.1, 94.9, 90.0, {"regularMarketDayLow": 89.5}) == (105.1, 89.5)


def test_no_open_interest_means_no_top_strike(run, monkeypatch):
    monkeypatch.setattr(FakeTicker, "shares", 0)
    assert "gamma_pin" not in run(True)["edge_factors"]
    assert run(False)["edge_factors"]["gamma_pin"] == 80.0


def test_each_fund_carries_its_own_multiple(run, monkeypatch):
    assert run(True)["recommendation"]["funds"] == [{"ticker": "AAPU", "multiple": 2}, {"ticker": "AAPD", "multiple": -1}]
    assert not {"alt", "leveraged_bull", "leveraged_bear"} & set(run(True)["recommendation"])
    assert "funds" not in run(False)["recommendation"]
    for sym, bear in (("TSLA", "TSLS"), ("AMZN", "AMZD"), ("MSFT", "MSFD"), ("GOOGL", "GGLS"), ("META", "METD")):
        assert {"ticker": bear, "multiple": -1} in pf.funds_on(sym, analyze.LEVERAGED_ETFS[sym], {})
    assert pf.funds_on("IWM", analyze.LEVERAGED_ETFS["IWM"], {}) == [{"ticker": "TNA", "multiple": 3}, {"ticker": "TZA", "multiple": -3}]
    # not placed anywhere in the repo: left out, unless the fund's own name says it
    assert pf.funds_on("NVDA", analyze.LEVERAGED_ETFS["NVDA"], {}) == [{"ticker": "NVDL", "multiple": 2}]
    names = {"NVDS": "Tradr 1.5X Short NVDA Daily ETF", "AMDS": "Something Else 2X Fund"}
    assert {"ticker": "NVDS", "multiple": -1.5} in pf.funds_on("NVDA", analyze.LEVERAGED_ETFS["NVDA"], names)
    assert pf.funds_on("AMD", analyze.LEVERAGED_ETFS["AMD"], names) == []
    assert pf.funds_on("KO", None, {}) == []


def test_short_interest_has_its_day(run):
    assert run(True)["fundamentals"]["short_date"] == "2025-12-15"
    assert "short_date" not in run(False)["fundamentals"]


# ── Spreads ──────────────────────────────────────────────────────────────────

def leg(strike, bid, ask):
    return {"strike": strike, "bid": bid, "ask": ask, "impliedVolatility": 0.30}


def test_win_chance_is_the_chance_of_ending_past_break_even():
    calls = pd.DataFrame([leg(100.0, 3.45, 3.57), leg(105.0, 1.64, 1.70)])
    page = analyze.build_bull_call_spread(calls, 100.0, 30 / 365, 0.05, 25.0, "2027-01-27", page=True)[0]
    scan = analyze.build_bull_call_spread(calls, 100.0, 30 / 365, 0.05, 25.0, "2027-01-27")[0]
    assert (page["net_debit"], page["max_loss"], page["max_profit"]) == (1.93, 1.93, 3.07)  # the ask less the bid
    assert page["prob_profit"] == pytest.approx(41, abs=0.6)
    assert (scan["net_debit"], scan["prob_profit"]) == (1.87, 50.2)
    puts = pd.DataFrame([leg(100.0, 3.05, 3.17), leg(95.0, 1.24, 1.30)])
    put = analyze.build_bear_put_spread(puts, 100.0, 30 / 365, 0.05, 25.0, "2027-01-27", page=True)[0]
    assert put["net_debit"] == 1.93
    assert put["prob_profit"] == analyze.black_scholes(100.0, 98.07, 30 / 365, 0.05, 0.30, "put")["prob_itm"].__round__(1)


def test_a_condor_wins_between_its_break_evens():
    calls = pd.DataFrame([leg(107.0, 1.10, 1.16), leg(110.0, 0.55, 0.60)])
    puts = pd.DataFrame([leg(93.0, 0.95, 1.00), leg(90.0, 0.45, 0.50)])
    args = (100.0, 30 / 365, 0.05, 25.0, "2027-01-27")
    page = analyze.build_iron_condor(calls, puts, *args, page=True)[0]
    scan = analyze.build_iron_condor(calls, puts, *args)[0]
    assert page["max_profit"] == scan["max_profit"] == 0.95
    outside = sum(analyze.black_scholes(100.0, k, 30 / 365, 0.05, 0.30, side)["prob_itm"] for k, side in ((107.95, "call"), (92.05, "put")))
    assert page["prob_profit"] == pytest.approx(100 - outside, abs=0.1)
    assert page["prob_profit"] > scan["prob_profit"]  # the credit widens the range


def test_strikes_keep_their_decimals():
    calls = pd.DataFrame([leg(12.0, 0.50, 0.55), leg(12.5, 0.28, 0.32), leg(13.0, 0.12, 0.15), leg(13.5, 0.03, 0.05)])
    puts = pd.DataFrame([leg(11.0, 0.10, 0.13), leg(11.5, 0.25, 0.30), leg(12.0, 0.45, 0.50)])
    args = (12.1, 30 / 365, 0.05, 25.0, "2027-01-27")
    assert analyze.build_bull_call_spread(calls, *args, page=True)[0]["description"].startswith("Buy $12C / Sell $12.50C")
    assert analyze.build_bull_call_spread(calls, *args)[0]["description"].startswith("Buy $12C / Sell $12C")
    assert analyze.build_bear_put_spread(puts, *args, page=True)[0]["description"].startswith("Buy $12P / Sell $11.50P")
    assert "between $11.05–$12.95" in analyze.build_short_straddle(calls, puts, *args, page=True)[0]["description"]
    condor = analyze.build_iron_condor(calls, puts, *args, page=True)[0]["description"]
    assert condor.startswith("Sell $11.50P/$13C, Buy $11P/$13.50C")
