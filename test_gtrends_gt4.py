"""Tests for scripts/gtrends_gt4.py (gt4, the return half; prereg
research/gtrends_gt4_2026-12-20.md). Offline: no network, synthetic data."""
import datetime as dt
import json
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
import gtrends_gt4 as g  # noqa: E402

D = dt.date


def _quarters(n=12, first_end=D(2022, 3, 31)):
    """Calendar quarters ending at month ends, n of them."""
    out, end = [], first_end
    for _ in range(n):
        start = (end.replace(day=1) - dt.timedelta(days=62)).replace(day=1)
        out.append({"start": start, "end": end, "value": 1.0, "derived": False, "concept": "x"})
        m = end.month + 3
        y = end.year + (m - 1) // 12
        m = (m - 1) % 12 + 1
        nxt = D(y, m, 28)
        while True:
            try:
                nxt = nxt.replace(day=nxt.day + 1)
            except ValueError:
                break
        end = nxt
    return out


def _weekly(level_fn, start=D(2021, 1, 4), weeks=320):
    return [(start + dt.timedelta(days=7 * i), level_fn(i)) for i in range(weeks)]


# ---------------------------------------------------------------- event dates
def test_event_date_prefers_first_8k_202_after_quarter_end():
    q = D(2024, 3, 31)
    filings = [
        {"form": "8-K", "filingDate": "2024-03-30", "reportDate": "", "items": "2.02,9.01"},  # before the end
        {"form": "8-K", "filingDate": "2024-05-08", "reportDate": "", "items": "2.02,9.01"},
        {"form": "8-K", "filingDate": "2024-05-02", "reportDate": "", "items": "5.02"},       # not earnings
        {"form": "8-K", "filingDate": "2024-05-06", "reportDate": "", "items": "2.02"},
        {"form": "10-Q", "filingDate": "2024-05-03", "reportDate": "2024-03-31", "items": ""},
        {"form": "8-K/A", "filingDate": "2024-05-01", "reportDate": "", "items": "2.02"},     # amendment ignored
    ]
    assert g.event_date(q, filings) == (D(2024, 5, 6), "8-K 2.02")


def test_event_date_falls_back_to_10q_and_drops_late_8k():
    q = D(2024, 3, 31)
    filings = [
        {"form": "8-K", "filingDate": "2024-07-15", "reportDate": "", "items": "2.02"},  # > 100 days
        {"form": "10-Q", "filingDate": "2024-05-10", "reportDate": "2024-03-30", "items": ""},
    ]
    assert g.event_date(q, filings) == (D(2024, 5, 10), "10-Q/10-K")
    assert g.event_date(q, [{"form": "10-Q", "filingDate": "2024-05-10",
                             "reportDate": "2023-12-31", "items": ""}]) is None


# ---------------------------------------------------------------- signal
def test_search_yoy_and_delta_are_scale_free():
    qs = _quarters()
    w1 = _weekly(lambda i: 10 + (i % 13) + i * 0.1)
    w2 = [(d, 3 * v) for d, v in w1]  # a per-pull rescale (one term per request)
    a = g.delta_yoy(g.search_yoy_by_quarter(qs, w1))
    b = g.delta_yoy(g.search_yoy_by_quarter(qs, w2))
    assert a and [x["end"] for x in a] == [x["end"] for x in b]
    assert all(abs(x["d"] - y["d"]) < 1e-12 for x, y in zip(a, b))


def test_delta_needs_consecutive_quarters():
    pts = [{"end": D(2023, 3, 31), "yoy": 0.1}, {"end": D(2023, 9, 30), "yoy": 0.3},
           {"end": D(2023, 12, 31), "yoy": 0.2}]
    out = g.delta_yoy(pts)
    assert out == [{"end": D(2023, 12, 31), "d": pytest.approx(-0.1)}]


def test_point_in_time_peers_exclude_quarters_ending_after_the_release():
    ev = [
        # A: quarter ends 09-30, releases 10-20; C's quarter (ends 10-31) is NOT yet over
        {"ticker": "A", "quarter_end": D(2024, 9, 30), "cal_q": "2024Q3", "event_date": D(2024, 10, 20), "raw": 0.5},
        {"ticker": "B", "quarter_end": D(2024, 9, 30), "cal_q": "2024Q3", "event_date": D(2024, 11, 5), "raw": 0.1},
        {"ticker": "C", "quarter_end": D(2024, 10, 31), "cal_q": "2024Q3", "event_date": D(2024, 12, 1), "raw": -9.0},
        {"ticker": "E", "quarter_end": D(2024, 9, 28), "cal_q": "2024Q3", "event_date": D(2024, 11, 1), "raw": 0.3},
    ]
    out, dropped = g.point_in_time_signal(ev)
    sig = {e["ticker"]: e["signal"] for e in out}
    # A's peers on 10-20: A, B, E (C excluded) -> median 0.3
    assert sig["A"] == pytest.approx(0.2)
    # C's peers on 12-01: all four -> median of (-9, .1, .3, .5) = 0.2
    assert sig["C"] == pytest.approx(-9.2)
    assert dropped == 0
    out2, dropped2 = g.point_in_time_signal(ev[:2])
    assert out2 == [] and dropped2 == 2


def test_canonical_hash_is_stable_and_detects_tampering(tmp_path):
    ev = [{"ticker": "B", "quarter_end": D(2024, 3, 31), "cal_q": "2024Q1", "event_date": D(2024, 5, 1),
           "event_source": "8-K 2.02", "signal": 0.123456789012345, "raw": 1.0},
          {"ticker": "A", "quarter_end": D(2024, 3, 31), "cal_q": "2024Q1", "event_date": D(2024, 4, 30),
           "event_source": "10-Q/10-K", "signal": -0.5, "raw": 2.0}]
    rows = g.canonical(ev)
    assert [r["ticker"] for r in rows] == ["A", "B"] and "raw" not in rows[0]
    assert g.digest(rows) == g.digest(g.canonical(list(reversed(ev))))
    p = tmp_path / "f.json"
    p.write_text(json.dumps({"sha256": g.digest(rows), "events": rows}))
    assert len(g.load_frozen(str(p))) == 2
    rows[0]["signal"] = 0.9
    p.write_text(json.dumps({"sha256": g.digest(g.canonical(ev)), "events": rows}))
    with pytest.raises(ValueError):
        g.load_frozen(str(p))


# ---------------------------------------------------------------- returns
def _series(start, n, f):
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append((d.isoformat(), f(len(out))))
        d += dt.timedelta(days=1)
    return out


def test_forward_return_enters_the_bar_after_the_event_and_never_reads_it():
    s = _series(D(2024, 1, 1), 40, lambda i: 100.0 + i)
    # event on a trading day (2024-01-03, index 2): entry index 3, exit index 23
    e0, e1, r = g.forward_return(s, "2024-01-03")
    assert e0 == s[3][0] and e1 == s[23][0] and r == pytest.approx(123 / 103 - 1)
    # event on a weekend -> the next bar
    assert g.forward_return(s, "2024-01-06")[0] == "2024-01-08"
    # changing the event-day close or anything before entry changes nothing
    s2 = list(s)
    s2[2] = (s2[2][0], 1.0)
    assert g.forward_return(s2, "2024-01-03") == g.forward_return(s, "2024-01-03")
    # an incomplete window is dropped, not truncated
    assert g.forward_return(s, s[25][0]) is None


def test_forward_return_drops_an_event_whose_series_starts_later():
    # WW 2026-12-21: the listing begins 2025-06-27; a 2023 event must not be
    # entered on that first bar (all such events would share one window)
    s = _series(D(2025, 6, 27), 40, lambda i: 10.0 + i)
    assert g.forward_return(s, "2023-08-03") is None
    assert g.forward_return(s, "2025-06-19") is None          # 8 days before the first bar
    assert g.forward_return(s, "2025-06-20")[0] == s[0][0]    # 7 days: a long weekend still enters
    # a mid-series gap of more than a week also drops the event
    gap = s[:5] + [(d, v) for d, v in _series(D(2025, 8, 1), 30, lambda i: 20.0 + i)]
    assert g.forward_return(gap, s[4][0]) is None
    rows, dropped = g.net_returns([{"ticker": "W", "cal_q": "2023Q2", "event_date": "2023-08-03", "signal": 0.1}],
                                  {"W": s}, s)
    assert rows == [] and dropped["window_incomplete"] == 1


def test_net_returns_subtract_spy_over_the_same_dates():
    s = _series(D(2024, 1, 1), 40, lambda i: 100.0 * (1.01 ** i))
    spy = _series(D(2024, 1, 1), 40, lambda i: 50.0 * (1.005 ** i))
    ev = [{"ticker": "X", "cal_q": "2023Q4", "event_date": "2024-01-02", "signal": 1.0},
          {"ticker": "Y", "cal_q": "2023Q4", "event_date": "2024-01-02", "signal": 1.0},
          {"ticker": "X", "cal_q": "2023Q4", "event_date": "2024-02-20", "signal": 1.0}]
    rows, dropped = g.net_returns(ev, {"X": s}, spy)
    assert len(rows) == 1
    assert rows[0]["net"] == pytest.approx(1.01 ** 20 - 1.005 ** 20)
    assert dropped == {"no_price_series": 1, "window_incomplete": 1, "spy_missing": 0}


def _synthetic_rows(beta, n_firms=12, n_q=16, seed=3):
    rng = random.Random(seed)
    rows = []
    for f in range(n_firms):
        for q in range(n_q):
            s = rng.gauss(0, 1)
            rows.append({"ticker": f"F{f:02d}", "cal_q": f"Q{q:02d}", "event_date": f"2024-{q % 12 + 1:02d}-15",
                         "signal": s, "net": beta * s * 0.05 + rng.gauss(0, 0.05)})
    return rows


def test_a_real_signal_passes_and_noise_fails():
    strong = g.analyze_returns(_synthetic_rows(1.0), n_perm=400)
    assert strong["S1_rank_r"]["verdict"] == "PASS" and strong["gate2_return_half"] == "PASS"
    assert strong["S2_tercile_spread"]["gross"] > 0.03
    noise = g.analyze_returns(_synthetic_rows(0.0), n_perm=400)
    assert noise["S1_rank_r"]["verdict"] == "FAIL" and noise["gate2_return_half"] == "FAIL"


def test_tercile_spread_pays_three_percent_and_needs_six_events_per_quarter():
    rows = [{"ticker": f"T{i}", "cal_q": "Q1", "signal": i, "net": 0.01 * i} for i in range(6)]
    rows += [{"ticker": f"T{i}", "cal_q": "Q2", "signal": i, "net": 0.5} for i in range(5)]  # too few
    s, nq = g.tercile_spread(rows)
    assert nq == 1 and s == pytest.approx((0.045) - (0.005))
    res = g.analyze_returns(rows, n_perm=50)
    assert res["S2_tercile_spread"]["net_of_3pct"] == pytest.approx(0.04 - 0.03)


def test_base_rate_never_pairs_a_firm_with_itself():
    rows = _synthetic_rows(1.0, n_firms=4, n_q=3)
    perm = {"F00": "F01", "F01": "F02", "F02": "F03", "F03": "F00"}
    out = g._relabel(rows, perm)
    own = {(r["ticker"], r["cal_q"]): r["signal"] for r in rows}
    assert len(out) == len(rows)
    assert all(r["signal"] == own[(perm[r["ticker"]], r["cal_q"])] for r in out)


def test_freeze_side_never_imports_prices():
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "gtrends_gt4.py")).read()
    freeze_src = src[src.index("def freeze("):src.index("# ------------------------------------------------------------ return side")]
    assert "price" not in freeze_src.lower()
