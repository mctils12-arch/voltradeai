"""
The Trade page's figures are real or absent (page_figures.py), and the bot's
scan, which shares analyze_ticker(), keeps every value it had.
"""
import math
import sys
import types
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

import analyze
import page_figures as pf

TODAY = date(2026, 12, 27)
BENCH = {"sector_fund": "XLK", "sector_pe": 38.2, "bill_yield": 3.6, "bond_yield": 4.1}
NO_BENCH = {"sector_fund": "XLK", "sector_pe": None, "bill_yield": None, "bond_yield": None}
INFO = {"sector": "Technology", "forwardPE": 25.0, "trailingPE": 40.0, "trailingEps": 5.0, "priceToBook": 3.0}


def factor(v, name):
    return next((s for s in v["signals"] if s["factor"] == name), None)


# ── Insiders ─────────────────────────────────────────────────────────────────

def trades(rows):
    return pd.DataFrame(rows, columns=["Start Date", "Text", "Shares"])


def test_insider_net_reads_the_vendors_current_column_names():
    ts = pd.Timestamp
    df = trades([(ts("2026-12-01"), "Sale at price 230.00 per share.", 1000), (ts("2026-11-20"), "Purchase at price 210 per share.", 300),
                 (ts("2026-12-02"), "Stock Gift at price 0.00 per share.", 9000), (ts("2026-06-01"), "Sale at price 200 per share.", 5000)])
    assert pf.insider_net(df, TODAY) == -700


def test_insider_net_is_unknown_not_zero_when_unread_or_renamed():
    assert pf.insider_net(None, TODAY) is None
    assert pf.insider_net(pd.DataFrame(), TODAY) is None
    assert pf.insider_net(pd.DataFrame({"when": [1], "n": [2]}), TODAY) is None
    assert pf.insider_net(trades([(pd.Timestamp("2026-01-05"), "Sale at price 1", 10)]), TODAY) == 0


# ── Earnings time ────────────────────────────────────────────────────────────

def at(h, m=0, estimate=False, day=28):
    from zoneinfo import ZoneInfo
    ts = datetime(2027, 1, day, h, m, tzinfo=ZoneInfo("America/New_York")).timestamp()
    return {"earningsTimestampStart": ts, "isEarningsDateEstimate": estimate}


@pytest.mark.parametrize("info,want", [
    (at(16, 0), "AMC"), (at(17, 30), "AMC"), (at(7), "BMO"), (at(12), "During Market"),
    (at(16, estimate=True), None), (at(0), None), ({}, None), (None, None),
    ({"earningsTimestampStart": 1700000000, "isEarningsDateEstimate": False}, None),  # the last report
])
def test_earnings_time_is_read_or_unknown(info, want):
    assert pf.earnings_timing(info, TODAY) == want


def test_largest_drop_is_the_worst_day():
    assert pf.largest_drop([4.0, -6.5, 1.0, -2.0]) == 6.5
    assert pf.largest_drop([4.0, 1.0]) == 0
    assert pf.largest_drop([]) is None


# ── Benchmarks ───────────────────────────────────────────────────────────────

def test_fred_csv_skips_unfilled_days():
    assert pf.last_fred_value("DATE,DGS10\n2026-12-23,4.11\n2026-12-24,4.09\n2026-12-25,.\n") == (4.09, "2026-12-24")
    assert pf.last_fred_value("DATE,DGS10\n2026-12-25,.\n") is None


def test_benchmarks_are_read_once_and_a_failure_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr(pf, "_CACHE", str(tmp_path / "c.json"))
    calls = []

    def rate(series):
        calls.append(series)
        if series == "DGS10":
            raise OSError("down")
        return 3.6

    got = pf.benchmarks("Technology", rate, lambda f: 38.2 if f == "XLK" else None)
    assert got == {"sector_fund": "XLK", "sector_pe": 38.2, "bill_yield": 3.6, "bond_yield": None}
    assert pf.benchmarks("Technology", rate, lambda f: 1 / 0)["sector_pe"] == 38.2  # kept
    assert sorted(calls) == ["DGS10", "DGS10", "DGS3MO"]  # only the failed one is asked again
    assert pf.benchmarks(None, rate)["sector_pe"] is None


# ── Valuation ────────────────────────────────────────────────────────────────

def test_valuation_for_the_bot_is_unchanged():
    v = analyze.assess_valuation(dict(INFO), 100.0)
    assert factor(v, "P/E vs Sector")["detail"] == "P/E 25.0 vs Technology median 28x (0.89x)"
    assert factor(v, "Earnings Yield")["detail"] == "Earnings yield 5.00% vs 5.0% risk-free"
    assert (v["score"], v["factors_count"]) == (53.3, 3)


def test_valuation_on_the_page_uses_read_benchmarks():
    v = analyze.assess_valuation(dict(INFO), 100.0, BENCH)
    pe = factor(v, "P/E vs Sector")
    assert pe["value"] == 40.0 and pe["benchmark"] == 38.2 and "XLK" in pe["detail"]  # both on the last 12 months
    assert factor(v, "Earnings Yield")["benchmark"] == 4.1


def test_valuation_on_the_page_leaves_out_what_it_could_not_read():
    v = analyze.assess_valuation(dict(INFO), 100.0, NO_BENCH)
    assert factor(v, "P/E vs Sector")["verdict"] == factor(v, "Earnings Yield")["verdict"] == "not available"
    assert v["factors_count"] == 1 and v["score"] == 45  # price-to-book alone


# ── The whole read, page against bot ─────────────────────────────────────────

def bars(n, start=100.0):
    idx = pd.date_range(end="2026-12-24", periods=n, freq="B")
    close = [start * (1 + 0.01 * math.sin(i)) for i in range(n)]
    return pd.DataFrame({"Open": close, "High": [c * 1.01 for c in close], "Low": [c * 0.99 for c in close],
                         "Close": close, "Volume": [1_000_000] * n}, index=idx)


def chain(put_volume):
    rows = [{"strike": k, "bid": 2.0, "ask": 2.1, "lastPrice": 2.05, "impliedVolatility": 0.3,
             "openInterest": 100 + k, "volume": 50} for k in range(85, 116, 5)]
    puts = [dict(r, volume=put_volume) for r in rows]
    return types.SimpleNamespace(calls=pd.DataFrame(rows), puts=pd.DataFrame(puts))


class FakeTicker:
    def __init__(self, symbol):
        soon = pf.today_et() + timedelta(days=9)
        self.options = [soon.isoformat(), (soon + timedelta(days=28)).isoformat()]
        self.info = dict(INFO, longName="Test Co")
        self.calendar = {"Earnings Date": [pf.today_et() + timedelta(days=20)]}
        self.insider_transactions = trades([(pd.Timestamp(pf.today_et() - timedelta(days=5)), "Sale at price 9 per share.", 400)])
        self.earnings_history = self.quarterly_earnings = None

    def option_chain(self, _exp):
        return chain(put_volume=0)

    def history(self, **_k):
        return bars(260)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=FakeTicker))
    monkeypatch.setattr(analyze, "_fetch_alpaca_bars", lambda sym, days=365: bars(15 if sym == "SPY" else 260))
    monkeypatch.setattr(analyze.live_price, "latest", lambda *a, **k: None)
    monkeypatch.setattr(analyze, "get_sentiment", lambda _s: {
        "score": 60, "signal": "Bullish", "bull_pct": 50.0, "reddit_buzz": 0.5, "trend_spike": 1.0,
        "contrarian_flag": None, "sources": {"stocktwits": False, "reddit": False, "trends": False}})
    asked = []
    monkeypatch.setattr(pf, "benchmarks", lambda sector: asked.append(sector) or dict(BENCH))

    def go(page):
        monkeypatch.setattr(analyze, "PAGE_READ", page)
        return analyze.analyze_ticker("TEST"), asked
    return go


def test_the_bots_scan_keeps_every_stand_in(run):
    r, asked = run(False)
    assert "error" not in r and asked == []
    m, e = r["vol_metrics"], r["edge_factors"]
    assert (m["flow_ratio"], m["flow_signal"]) == (1.0, "Balanced")
    assert m["insider_net"] == 0
    assert e["squeeze_signal"] == "No Squeeze Risk"
    assert "relative_strength" in e
    assert (r["earnings_intel"]["timing"], r["earnings_intel"]["days_to_earnings"]) == (None, None)
    assert factor(r["valuation"], "P/E vs Sector")["benchmark"] == 28.0


def test_the_page_shows_the_real_figure_or_none(run):
    r, asked = run(True)
    assert "error" not in r and asked == ["Technology"]
    m, e = r["vol_metrics"], r["edge_factors"]
    assert "flow_ratio" not in m and "flow_signal" not in m
    assert m["insider_net"] == -400
    assert not [k for k in e if k.startswith(("squeeze", "relative_strength"))]
    assert (r["earnings_intel"]["timing"], r["earnings_intel"]["days_to_earnings"]) == (None, 20)
    assert factor(r["valuation"], "P/E vs Sector")["benchmark"] == 38.2


def test_gamma_reads_each_contracts_days_and_survives_a_gap_in_open_interest():
    c = chain(0).calls
    c.loc[0, "openInterest"] = float("nan")
    got = pf.for_gamma(c, 9)
    assert set(got["daysToExpiration"]) == {9} and got["openInterest"].isna().sum() == 0
    assert pf.for_gamma(c.assign(openInterest=0), 9) is None
    assert pf.for_gamma(None, 9) is None


# ── The move priced in for the report ────────────────────────────────────────

def test_report_move_takes_out_the_ordinary_days():
    daily = 0.20 ** 2 / 365
    event = 0.05 ** 2  # a 5% standard deviation on the report day
    iv2 = math.sqrt((daily * 34 + event) * 365 / 35)
    surface = [{"days": 28, "atm_iv": 20.0}, {"days": 35, "atm_iv": iv2 * 100}, {"days": 7, "atm_iv": None}]
    assert pf.report_move(surface, 32) == pytest.approx(5 * math.sqrt(2 / math.pi), abs=0.02)


def test_report_move_is_unknown_without_an_expiry_on_each_side_or_a_bump():
    flat = [{"days": 28, "atm_iv": 20.0}, {"days": 35, "atm_iv": 15.0}]
    assert pf.report_move(flat, 32) is None
    assert pf.report_move(flat, 40) is None
    assert pf.report_move(flat, 3) is None
    assert pf.report_move([], 3) is None and pf.report_move(flat, None) is None


def test_the_page_never_calls_an_unreadable_gamma_explosive(run, monkeypatch):
    pytest.importorskip("scipy")
    real = FakeTicker.option_chain

    def gap(self, exp):
        c = real(self, exp)
        c.calls.loc[0, "openInterest"] = float("nan")
        return c
    monkeypatch.setattr(FakeTicker, "option_chain", gap)
    page = run(True)[0]["vol_metrics"]
    assert page["gex"] == page["gex"] and page["gex_regime"] in ("pinned", "explosive")
    monkeypatch.setattr(FakeTicker, "option_chain", lambda self, exp: types.SimpleNamespace(
        calls=real(self, exp).calls.assign(openInterest=0), puts=real(self, exp).puts.assign(openInterest=0)))
    assert not {"gex", "gex_regime"} & set(run(True)[0]["vol_metrics"])


# ── Past reports ─────────────────────────────────────────────────────────────

def report_rows(rows):
    idx = pd.DatetimeIndex([r[0] for r in rows]).tz_localize("America/New_York")
    return pd.DataFrame({"EPS Estimate": [r[1] for r in rows], "Reported EPS": [r[2] for r in rows], "Surprise(%)": [r[3] for r in rows]}, index=idx)


def closes_from(start, prices):
    return pd.Series(prices, index=pd.bdate_range(start, periods=len(prices)).tz_localize("America/New_York"))


NOON = datetime(2026, 12, 28, 12, 0, tzinfo=timezone(timedelta(hours=-5)))


def test_a_report_after_the_close_shows_in_the_next_session():
    # Mon 2 Nov to Fri 13 Nov
    closes = closes_from("2026-11-02", [100, 100, 110, 112, 113, 100, 100, 90, 91, 92])
    late = report_rows([("2026-11-03 16:00", 1.0, 1.1, 10.0), ("2026-11-11 07:00", 1.0, 0.9, -10.0)])
    got = pf.past_moves(late, closes, NOON)
    assert got == {"avg_move_pct": 10.0, "max_drop_pct": 10.0, "gap_and_hold": True, "past_reports": 2}
    early = pf.past_moves(report_rows([("2026-11-03 08:00", 1.0, 1.1, None), ("2026-11-11 07:00", 1.0, 0.9, None)]), closes, NOON)
    assert early["avg_move_pct"] == 5.0  # the same day's close, which hadn't moved


def test_a_report_that_cannot_be_placed_is_left_out():
    closes = closes_from("2026-11-02", [100, 100, 110, 112, 113, 100, 100, 90, 91, 92])
    known = ("2026-11-03 16:00", 1.0, 1.1, 10.0)
    none = {"avg_move_pct": None, "max_drop_pct": None, "gap_and_hold": None, "past_reports": None}
    for other in (("2026-11-11 00:00", 1.0, 0.9, -10.0),   # no hour given
                  ("2026-11-11 07:00", 1.0, None, None),    # not reported yet
                  ("2026-11-13 16:00", 1.0, 1.1, 10.0),     # no session after it
                  ("2025-11-13 16:00", 1.0, 1.1, 10.0)):    # before the first price
        assert pf.past_moves(report_rows([known, other]), closes, NOON) == none, other
    assert pf.past_moves(None, closes, NOON) == pf.past_moves(report_rows([known]), None, NOON) == none


def test_a_report_day_that_has_not_closed_is_not_a_move():
    closes = closes_from("2026-12-21", [100, 100, 104, 104, 104, 90])
    rows = report_rows([("2026-12-22 16:00", 1.0, 1.1, 10.0), ("2026-12-28 07:00", 1.0, 0.9, -10.0)])
    assert pf.past_moves(rows, closes, NOON)["past_reports"] is None
    assert pf.past_moves(rows, closes, NOON.replace(hour=17))["avg_move_pct"] == 8.73


# ── Expiries ─────────────────────────────────────────────────────────────────

def test_the_expiry_nearest_a_month_is_always_read():
    daily = [(d, f"d{d}") for d in (3, 4, 5, 6, 7, 10, 11, 12, 18, 25, 32, 46)]
    assert [d for d, _ in pf.expiries_to_read(daily)] == [3, 4, 5, 6, 7, 10, 11, 32]
    weekly = [(d, f"d{d}") for d in (4, 11, 18, 25, 32, 39)]
    assert pf.expiries_to_read(weekly) == weekly and pf.expiries_to_read([]) == []
    assert pf.month_ahead([{"days": 4, "atm_iv": 70}, {"days": 25, "atm_iv": 40}, {"days": 60, "atm_iv": 35}])["atm_iv"] == 40
    assert pf.month_ahead([]) is None


def test_days_are_counted_on_the_calendar():
    assert pf.days_until("2027-01-08", date(2026, 12, 28)) == 11
    assert pf.days_until("2026-12-01", date(2026, 12, 28)) == 0


def test_strike_text():
    assert [pf.strike_text(k) for k in (12.0, 12.5, 1002.5, 750)] == ["12", "12.50", "1002.50", "750"]
