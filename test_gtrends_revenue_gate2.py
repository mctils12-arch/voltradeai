"""Tests for scripts/gtrends_revenue_gate2.py (gt1: brand search vs revenue).

Pins the arithmetic the pre-registered verdict rests on: revenue quarters
from XBRL (tag merge, derived Q4, fresh-start duplicates), the search join,
YoY pairing, Spearman, the peer-relative demeaning and the derangement base
rate. No network.
"""
import datetime as dt
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scripts"))
import gtrends_revenue_gate2 as g  # noqa: E402

D = dt.date


def fact(start, end, val, filed="2026-01-01"):
    return {"start": start, "end": end, "val": val, "filed": filed}


def facts(**concepts):
    return {"facts": {"us-gaap": {c: {"units": {"USD": fs}} for c, fs in concepts.items()}}}


def test_tags_merge_across_years_and_priority_wins_per_period():
    doc = facts(
        Revenues=[fact("2021-01-01", "2021-03-31", 100),
                  fact("2021-04-01", "2021-06-30", 999)],
        RevenueFromContractWithCustomerExcludingAssessedTax=[
            fact("2021-04-01", "2021-06-30", 110),
            fact("2022-01-01", "2022-03-31", 130)],
    )
    q = g.quarterly_revenue(doc)
    assert [(r["end"], r["value"]) for r in q] == [
        (D(2021, 3, 31), 100), (D(2021, 6, 30), 999), (D(2022, 3, 31), 130)]
    assert q[-1]["concept"] == "RevenueFromContractWithCustomerExcludingAssessedTax"


def test_latest_filing_wins_within_a_concept():
    doc = facts(Revenues=[fact("2021-01-01", "2021-03-31", 100, "2021-05-01"),
                          fact("2021-01-01", "2021-03-31", 105, "2022-05-01")])
    assert g.quarterly_revenue(doc)[0]["value"] == 105


def test_q4_derived_from_fy_minus_three_quarters():
    doc = facts(Revenues=[
        fact("2021-01-01", "2021-03-31", 100), fact("2021-04-01", "2021-06-30", 110),
        fact("2021-07-01", "2021-09-30", 120), fact("2021-01-01", "2021-12-31", 480)])
    q = g.quarterly_revenue(doc)
    assert q[-1]["derived"] and q[-1]["value"] == 150
    assert q[-1]["start"] == D(2021, 10, 1) and q[-1]["end"] == D(2021, 12, 31)


def test_q4_not_derived_when_reported_or_incomplete():
    reported = facts(Revenues=[
        fact("2021-01-01", "2021-03-31", 100), fact("2021-04-01", "2021-06-30", 110),
        fact("2021-07-01", "2021-09-30", 120), fact("2021-10-01", "2021-12-31", 140),
        fact("2021-01-01", "2021-12-31", 470)])
    q = g.quarterly_revenue(reported)
    assert len(q) == 4 and not any(r["derived"] for r in q)
    two = facts(Revenues=[fact("2021-01-01", "2021-03-31", 100),
                          fact("2021-04-01", "2021-06-30", 110),
                          fact("2021-01-01", "2021-12-31", 480)])
    assert len(g.quarterly_revenue(two)) == 2


def test_fresh_start_duplicate_end_keeps_the_91_day_period():
    doc = facts(Revenues=[fact("2025-06-25", "2025-09-30", 172),   # 98 days
                          fact("2025-07-01", "2025-09-30", 184)])  # 92 days
    q = g.quarterly_revenue(doc)
    assert len(q) == 1 and q[0]["value"] == 184


def test_non_usd_and_odd_durations_ignored():
    doc = facts(Revenues=[fact("2021-01-01", "2021-06-30", 200)])  # 6 months
    assert g.quarterly_revenue(doc) == []
    assert g.quarterly_revenue({"facts": {}}) == []


def weekly_series(start, n, fn):
    return [(start + dt.timedelta(days=7 * i), fn(i)) for i in range(n)]


def test_quarter_level_needs_ten_weeks_inside():
    w = weekly_series(D(2021, 1, 3), 20, lambda i: 10)
    assert g.quarter_level(w, D(2021, 1, 1), D(2021, 3, 31)) == 10
    assert g.quarter_level(w, D(2021, 4, 1), D(2021, 6, 30)) is None  # 7 weeks


def test_yoy_points_same_fiscal_quarter_a_year_earlier():
    w = weekly_series(D(2021, 1, 3), 110, lambda i: 10 if i < 52 else 20)
    rev = [{"start": D(2021, 1, 1), "end": D(2021, 3, 31), "value": 100.0},
           {"start": D(2021, 4, 1), "end": D(2021, 6, 30), "value": 100.0},
           {"start": D(2022, 1, 1), "end": D(2022, 3, 31), "value": 150.0}]
    pts = g.yoy_points(rev, w)
    assert len(pts) == 1
    assert math.isclose(pts[0]["search_yoy"], math.log(2))
    assert math.isclose(pts[0]["revenue_yoy"], math.log(1.5))


def test_spearman_ties_and_perfect():
    assert math.isclose(g.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
    assert math.isclose(g.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
    assert g.spearman([1, 1, 1], [1, 2, 3]) is None
    r = g.spearman([1, 2, 2, 3], [1, 2, 3, 4])
    assert 0.9 < r < 1.0


def test_calendar_quarter_maps_offset_fiscal_ends():
    assert g.calendar_quarter(D(2025, 3, 31)) == "2025Q1"
    assert g.calendar_quarter(D(2025, 2, 1)) == "2024Q4"   # Jan fiscal end
    assert g.calendar_quarter(D(2025, 11, 2)) == "2025Q3"


def test_demeaning_removes_a_common_shock():
    # every firm's search and revenue fall together in one quarter: pooled r
    # is high, peer-relative r has nothing to explain.
    pts = []
    for k in range(5):
        pts.append({"end": D(2022, 3, 31), "search_yoy": -1.0 + 0.01 * k,
                    "revenue_yoy": -1.0 - 0.01 * k})
        pts.append({"end": D(2023, 3, 31), "search_yoy": 1.0 + 0.01 * k,
                    "revenue_yoy": 1.0 - 0.01 * k})
    raw = g.spearman([p["search_yoy"] for p in pts], [p["revenue_yoy"] for p in pts])
    dm = g.demean_by_quarter(pts)
    rel = g.spearman([p["search_yoy"] for p in dm], [p["revenue_yoy"] for p in dm])
    assert raw > 0.5 and rel < 0


def test_demeaning_drops_quarters_with_fewer_than_three_firms():
    pts = [{"end": D(2022, 3, 31), "search_yoy": 0.1, "revenue_yoy": 0.2}] * 2
    assert g.demean_by_quarter(pts) == []


def test_derangement_moves_every_firm():
    rng = random.Random(1)
    items = list("abcdefg")
    for _ in range(200):
        p = g.derangement(items, rng)
        assert sorted(p) == items and all(a != b for a, b in zip(items, p))


def _world(signal: bool, n_firms=8, seed=3):
    """Synthetic panel: each firm's revenue YoY follows its own search YoY
    (signal) or an unrelated path (no signal)."""
    rng = random.Random(seed)
    rev, weekly = {}, {}
    start = D(2021, 1, 3)
    for f in range(n_firms):
        tk = f"F{f}"
        # quarterly search multiplier path
        mult = [math.exp(rng.gauss(0, 0.3)) for _ in range(24)]
        w = []
        for i in range(24 * 13):
            w.append((start + dt.timedelta(days=7 * i), 50 * mult[i // 13]))
        weekly[tk] = w
        rows = []
        for qi in range(24):
            qs = start + dt.timedelta(days=7 * 13 * qi)
            qe = qs + dt.timedelta(days=7 * 13 - 1)
            base = mult[qi] if signal else math.exp(rng.gauss(0, 0.3))
            rows.append({"start": qs, "end": qe, "value": 100 * base})
        rev[tk] = rows
    return rev, weekly


def test_analyze_passes_a_real_signal_and_fails_noise():
    rev, weekly = _world(signal=True)
    res = g.analyze(rev, weekly, n_perm=200)
    assert res["primary"]["r"] > 0.9 and res["primary"]["p"] < 0.025
    assert res["verdict"] == "PASS"
    rev, weekly = _world(signal=False)
    res = g.analyze(rev, weekly, n_perm=200)
    assert abs(res["primary"]["r"]) < 0.3
    assert res["verdict"] == "FAIL"


def test_base_rate_never_uses_a_firms_own_series():
    rev, weekly = _world(signal=True, n_firms=4)
    # if a permutation ever paired a firm with its own series the null would
    # sometimes reach r ~ 1; a derangement keeps the null far below it.
    obs, _ = g.pooled({tk: g.yoy_points(rev[tk], weekly[tk]) for tk in rev}, False)
    res = g.permutation_p(rev, weekly, obs, False, n_perm=300)
    assert res["null_p95"] < 0.6 and res["p"] < 0.01


def test_accel_points_needs_consecutive_quarters():
    pts = [{"end": D(2022, 3, 31), "search_yoy": 0.1, "revenue_yoy": 0.2},
           {"end": D(2022, 6, 30), "search_yoy": 0.3, "revenue_yoy": 0.1},
           {"end": D(2023, 3, 31), "search_yoy": 0.0, "revenue_yoy": 0.0}]  # gap
    a = g.accel_points(pts)
    assert len(a) == 1
    assert math.isclose(a[0]["search_yoy"], 0.2) and math.isclose(a[0]["revenue_yoy"], -0.1)
    assert a[0]["end"] == D(2022, 6, 30)


def test_accel_alpha_is_bonferroni_three():
    assert math.isclose(g.ACCEL_ALPHA, 0.05 / 3)
