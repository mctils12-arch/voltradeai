"""The fund page's figures (etf_analyzer.py, etf_data_sources.py): returns, contributions, weights, fees and labels."""
import types
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import etf_analyzer as etf
import etf_data_sources as src

NOW = datetime(2026, 12, 28, 17, tzinfo=timezone.utc)


def history(start, close=lambda d: 100.0):
    day, rows = datetime.fromisoformat(start), []
    while day.date() <= NOW.date():
        if day.weekday() < 5:
            rows.append([day.date().isoformat(), close(day.date().isoformat())])
        day += timedelta(days=1)
    return rows


# ── Period returns ───────────────────────────────────────────────────────────

def test_a_short_history_has_no_long_return():
    got = src.returns_from_history(history("2024-09-02", lambda d: 200.0 if d >= "2026-06-01" else 50.0), NOW)
    assert got["5y"] is None and got["1y"] == 3.0
    listed_this_autumn = src.returns_from_history(history("2026-10-05"), NOW)
    assert [listed_this_autumn[p] for p in ("6mo", "ytd", "1y", "5y")] == [None] * 4 and listed_this_autumn["1mo"] == 0.0
    # a first price inside a holiday week still counts
    assert src.returns_from_history(history("2025-12-31"), NOW)["1y"] == 0.0


def test_the_year_counts_from_the_last_close_of_the_year_before():
    closes = {"2025-12-31": 100.0, "2026-01-02": 110.0}
    got = src.returns_from_history(history("2025-01-01", lambda d: closes.get(d, 90.0 if d < "2025-12-31" else 121.0)), NOW)
    assert got["ytd"] == pytest.approx(0.21)  # 0.10 from the first close of the year
    # on New Year's Day there is no session to count yet
    assert src.returns_from_history(history("2025-01-01"), datetime(2027, 1, 1, tzinfo=timezone.utc))["ytd"] is None


# ── Contribution ─────────────────────────────────────────────────────────────

def test_contribution_uses_the_weight_at_the_start():
    # A at 20 goes to 60, B stays at 80: the fund goes from 100 to 140, and A made all of it
    fund, a_now = 0.40, 60 / 140
    assert etf._contribution(a_now, 2.0, fund) == pytest.approx(0.40)  # today's weight would say 0.86
    assert etf._contribution(80 / 140, 0.0, fund) == 0
    assert etf._contribution(a_now, 2.0, None) is None and etf._contribution(None, 2.0, fund) is None
    assert etf._contribution(a_now, -1.0, fund) is None


# ── Holdings list ────────────────────────────────────────────────────────────

def holdings(monkeypatch, weights):
    rows = [{"symbol": f"S{i}", "weight": w, "companyName": "x"} for i, w in enumerate(weights)]
    monkeypatch.setattr(src, "_cache_get", lambda *a, **k: None)
    monkeypatch.setattr(src, "_cache_set", lambda *a, **k: None)
    monkeypatch.setattr(src.requests, "get", lambda *a, **k: types.SimpleNamespace(
        status_code=200, json=lambda: {"data": {"holdings": {"rows": rows}}}))
    return {h["symbol"]: round(h["weight"], 6) for h in src.fetch_full_holdings_nasdaq("SPY")}


def test_a_small_percentage_stays_small(monkeypatch):
    assert holdings(monkeypatch, ["7.25%", "0.45%", "1.5%"]) == {"S0": 0.0725, "S1": 0.0045, "S2": 0.015}
    assert holdings(monkeypatch, ["7.25", "0.45", "1.5"]) == {"S0": 0.0725, "S1": 0.0045, "S2": 0.015}
    assert holdings(monkeypatch, [0.0725, 0.0045]) == {"S0": 0.0725, "S1": 0.0045}


# ── Fee ──────────────────────────────────────────────────────────────────────

def test_the_fee_is_read_in_its_own_unit():
    assert etf._extract_expense_ratio(None, {"netExpenseRatio": 0.0945}) == pytest.approx(0.000945)  # SPY: 0.0945%
    assert etf._extract_expense_ratio(None, {"netExpenseRatio": 1.35}) == pytest.approx(0.0135)
    assert etf._extract_expense_ratio(None, {"annualReportExpenseRatio": 0.000945, "netExpenseRatio": 0.0945}) == 0.000945
    table = types.SimpleNamespace(fund_operations=pd.DataFrame({"SPY": [0.000945], "Category Average": [0.0036]}, index=["Annual Report Expense Ratio"]))
    assert etf._extract_expense_ratio(table, {"netExpenseRatio": 0.0945}) == 0.000945
    assert etf._extract_expense_ratio(None, {}) is None


# ── What is said about a fund and its holdings ───────────────────────────────

@pytest.mark.parametrize("ticker,info,want", [
    ("SPY", {}, "Passive (index-tracking)"), ("GLD", {}, "Passive (index-tracking)"),
    ("MOAT", {}, "Passive (index-tracking)"), ("QYLD", {}, "Passive (index-tracking)"),
    ("XYLD", {}, "Passive (index-tracking)"), ("RYLD", {}, "Passive (index-tracking)"),
    ("ARKK", {}, "Active"), ("JEPI", {}, "Active"),
    ("ABCD", {"longName": "Some Active Bond ETF"}, "Active"), ("ABCD", {"fundFamily": "ARK ETF Trust"}, "Active"),
    ("ABCD", {"longName": "Some Total Bond Index Fund"}, "Passive (index-tracking)"),
    ("ABCD", {"longName": "Some Growth ETF", "fundFamily": "Clark Capital"}, "Not stated"), ("ABCD", {}, "Not stated"),
])
def test_management_is_said_only_where_it_is_known(ticker, info, want):
    assert etf._management_style(info, ticker) == want
    assert etf._index_for("MOAT") == "Morningstar Wide Moat Focus"
    assert etf._index_for("ABCD") == "Not stated"  # a category is not an index the fund follows


def test_a_holding_has_no_guessed_sector_and_no_trailing_forward_pe(monkeypatch):
    monkeypatch.setattr(src, "fetch_ticker_details_polygon", lambda s: {
        "name": "NVIDIA Corp", "type": "CS", "sic_code": "3674", "sic_description": "SEMICONDUCTORS & RELATED DEVICES"})
    monkeypatch.setattr(src, "have_finnhub", lambda: True)
    monkeypatch.setattr(src, "_cache_get", lambda *a, **k: None)
    monkeypatch.setattr(src, "_cache_set", lambda *a, **k: None)
    metric = {"peTTM": 50.0, "peExclExtraTTM": 51.0}
    monkeypatch.setattr(src.requests, "get", lambda *a, **k: types.SimpleNamespace(status_code=200, json=lambda: {"metric": metric}))
    got = src.fetch_holding_metadata("NVDA")
    assert "sector" not in got and got["industry"] == "SEMICONDUCTORS & RELATED DEVICES"
    assert got["trailing_pe"] == 50.0 and got["forward_pe"] is None
    metric["forwardPE"] = 28.0
    assert src.fetch_holding_metadata("NVDA")["forward_pe"] == 28.0
    assert "industrials" not in src.classify_ticker("NVDA")[1]
