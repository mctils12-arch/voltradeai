"""The sums behind Smart money and Structure (insights.py): volume, pivots, float and open interest."""
import types
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import insights

NY = timezone(timedelta(hours=-5))
FRIDAY_NOON, FRIDAY_NIGHT, SUNDAY = (datetime(2026, 12, d, h, tzinfo=NY) for d, h in ((18, 12), (18, 20), (20, 12)))


def daily(closes, volumes=None, last="2026-12-18"):
    n = len(closes)
    return pd.DataFrame({"Open": closes, "High": [c + 1.0 for c in closes], "Low": [c - 1.0 for c in closes], "Close": closes,
                         "Volume": volumes or [1000] * n}, index=pd.bdate_range(end=last, periods=n).tz_localize("America/New_York"))


@pytest.fixture
def yahoo(monkeypatch):
    def use(hist=None, info=None, chain=None):
        ticker = types.SimpleNamespace(info=info or {}, history=lambda **_k: hist, options=["2027-01-15"], option_chain=lambda _e: chain)
        monkeypatch.setattr(insights, "yf", types.SimpleNamespace(Ticker=lambda _t: ticker))
    return use


# ── Buying and selling pressure ──────────────────────────────────────────────

@pytest.mark.parametrize("step,want", [(-1.0, "distribution"), (1.0, "accumulation")])
def test_on_balance_volume_reads_the_same_below_zero(yahoo, step, want):
    yahoo(daily([100 + step * i for i in range(30)]))
    assert insights._flow_section("ABCD")["obv_signal"] == want


def test_a_slow_fall_below_zero_is_not_a_rise(yahoo):
    # 25 falling days, then down and up in turn with slightly more volume on the way down
    closes = [100.0 - i for i in range(25)] + [75.0, 76.0] * 5
    volumes = [1000] * 25 + [300, 100] * 5
    yahoo(daily(closes, volumes))
    assert insights._flow_section("ABCD")["obv_signal"] == "neutral"


def test_money_flow_counts_the_newest_day(yahoo):
    rising = [100.0 + i for i in range(29)]
    yahoo(daily(rising + [90.0], [1000] * 30))
    fell = insights._flow_section("ABCD")["mfi"]
    yahoo(daily(rising + [129.0], [1000] * 30))
    assert insights._flow_section("ABCD")["mfi"] == 100.0 and 90 < fell < 95


def test_volume_is_read_from_full_sessions(yahoo, monkeypatch):
    hist = daily([100.0] * 30, [1000] * 28 + [2000, 150])
    assert len(insights._full_sessions(hist, FRIDAY_NOON)) == 29  # today's bar is part of a day
    assert len(insights._full_sessions(hist, FRIDAY_NIGHT)) == len(insights._full_sessions(hist, SUNDAY)) == 30
    monkeypatch.setattr(insights, "_full_sessions", lambda h, now=None: h.iloc[:-1])
    yahoo(hist)
    assert insights._flow_section("ABCD")["volume_ratio"] == 1.9  # 2000 against 1050


def test_pivots_come_from_the_last_full_session(yahoo, monkeypatch):
    hist = daily([100.0] * 28 + [110.0, 120.0])
    real = insights._full_sessions
    yahoo(hist)
    for now, close in ((FRIDAY_NOON, 110.0), (FRIDAY_NIGHT, 120.0), (SUNDAY, 120.0)):
        monkeypatch.setattr(insights, "_full_sessions", lambda h, now=now: real(h, now))
        levels = {lvl["label"]: lvl["price"] for lvl in insights._support_resistance_section("ABCD")["levels"]}
        assert (levels["Pivot"], levels["R1"], levels["S1"]) == (close, close + 1, close - 1), now


# ── Float ────────────────────────────────────────────────────────────────────

def test_a_float_above_all_shares_has_no_share_held_back(yahoo):
    yahoo(info={"sharesOutstanding": 1_000_000, "floatShares": 1_200_000, "shortPercentOfFloat": 0.02})
    out = insights._float_section("ABCD")
    assert out["insider_locked_pct"] is None and out["float_shares"] == 1_200_000
    yahoo(info={"sharesOutstanding": 1_000_000, "floatShares": 600_000, "shortPercentOfFloat": 0.02})
    out = insights._float_section("ABCD")
    assert out["insider_locked_pct"] == 40.0 and "40% of shares" in out["plain_english"]


def test_short_interest_carries_its_day(yahoo):
    yahoo(info={"sharesShort": 5, "dateShortInterest": 1765756800})
    assert insights._float_section("ABCD")["short_date"] == "2025-12-15"
    yahoo(info={"sharesShort": 5})
    assert insights._float_section("ABCD")["short_date"] is None


# ── Options ──────────────────────────────────────────────────────────────────

def chain(call_oi, put_oi):
    strikes = [90.0, 100.0, 110.0]
    return types.SimpleNamespace(calls=pd.DataFrame({"strike": strikes, "openInterest": call_oi}),
                                 puts=pd.DataFrame({"strike": strikes, "openInterest": put_oi}))


def test_no_open_interest_is_not_the_lowest_strike(yahoo):
    yahoo(daily([100.0]), chain=chain([0, 0, 0], [0, float("nan"), 0]))
    out = insights._options_section("ABCD")
    assert [out[k] for k in ("gamma_pin", "gamma_pin_oi", "max_pain", "put_call_ratio")] == [None] * 4
    assert out["plain_english"] == "Yahoo lists no open interest for this expiry."


def test_a_gap_in_open_interest_does_not_hide_the_rest(yahoo):
    yahoo(daily([100.0]), chain=chain([5, 50, float("nan")], [5, 40, 5]))
    out = insights._options_section("ABCD")
    assert (out["gamma_pin"], out["gamma_pin_oi"], out["max_pain"]) == (100.0, 90, 100.0)
