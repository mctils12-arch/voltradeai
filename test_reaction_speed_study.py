"""Tests for scripts/reaction_speed_study.py (research/reaction_speed_study_2026-12-15.md)."""
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))

import floor_study  # noqa: E402
import reaction_speed_study as rs  # noqa: E402


def _series(n=400, seed=3, vol=0.012):
    rng = random.Random(seed)
    r = [rng.gauss(0.0004, vol) for _ in range(n)]
    px = [100.0]
    for x in r:
        px.append(px[-1] * (1 + x))
    rf = [0.0001] * n
    days = []
    y, d = 2020, 0
    for i in range(n):
        # synthetic business-ish calendar: 250 days per year, ISO strings in order
        y = 2020 + i // 250
        d = i % 250
        days.append(f"{y}-{1 + d // 21:02d}-{1 + d % 21:02d}")
    return px, r, rf, days


def test_v1_equals_the_floor_study_v1_exactly():
    px, r, rf, _ = _series()
    t = rs.design_targets(px, r)
    mine, ws = rs.simulate(r, rf, t["V1_live"])
    theirs, ws2 = floor_study.run_v1(r, rf)
    assert ws == ws2
    assert all(abs(a - b) < 1e-15 for a, b in zip(mine, theirs))


def test_no_design_reads_the_return_it_is_held_over_or_later():
    px, r, rf, _ = _series()
    base = {}
    t = rs.design_targets(px, r)
    for name in rs.DESIGNS:
        base[name] = rs.simulate(r, rf, t[name])[1]
    k = 300
    r2 = list(r)
    r2[k] = -0.09                      # a crash on day k
    px2 = [100.0]
    for x in r2:
        px2.append(px2[-1] * (1 + x))
    t2 = rs.design_targets(px2, r2)
    for name in rs.DESIGNS:
        ws2 = rs.simulate(r2, rf, t2[name])[1]
        assert ws2[:k + 1] == base[name][:k + 1], name   # exposure over r[k] was decided before it


def test_ewma_seed_and_recursion():
    r = [0.01] * 20 + [0.02]
    s = rs.ewma_sigmas(r, 0.94)
    assert s[19] is None
    assert abs(s[20] - 0.01 * math.sqrt(252)) < 1e-12
    var = 0.94 * 0.0001 + 0.06 * 0.0004
    assert abs(s[21] - math.sqrt(var * 252)) < 1e-12


def test_cut_fast_add_slow_never_above_the_live_rule():
    px, r, rf, _ = _series(vol=0.02)
    t = rs.design_targets(px, r)
    for i in range(len(r)):
        assert t["F2_cut_fast_add_slow"](i, 0.0) <= t["V1_live"](i, 0.0) + 1e-12


def test_trend_halves_below_the_200_day_average():
    px = [100.0 + i * 0.1 for i in range(250)] + [100.0] * 5     # last closes well under the SMA
    r = floor_study.returns(px)
    t = rs.design_targets(px, r)
    i = len(r) - 1
    assert abs(t["F3_trend200"](i, 0.0) - t["V1_live"](i, 0.0) * rs.F3_MULT) < 1e-12
    assert t["F3_trend200"](220, 0.0) == t["V1_live"](220, 0.0)  # in the up-trend


def test_walk_away_latches_at_minus_10_and_releases_at_minus_5():
    r = [0.0] * 30
    px = [100.0] * 31
    t = rs.design_targets(px, r)["F4_walk_away"]
    t(0, 0.0)                                                     # i == 0 resets the latch
    assert t(21, -0.11) <= rs.F4_CAP
    assert t(22, -0.07) <= rs.F4_CAP                             # still latched between -10% and -5%
    assert t(23, -0.04) > rs.F4_CAP                              # released (flat returns -> cap 1.5)


def test_buy_and_hold_pays_no_tax_before_the_end():
    _, r, _, days = _series(n=600)
    res = rs.after_tax(days, r, list(r), [1.0] * len(r))
    w = 1.0
    for x in r:
        w *= 1 + x
    assert abs(res["wealth_after_tax"] - round(w, 4)) < 1e-4
    assert res["taxes_paid_over_final_wealth_pct"] == 0.0


def test_short_term_gain_on_a_cut_is_taxed_at_the_short_rate():
    days = ["2021-01-04", "2021-01-05", "2021-01-06", "2021-12-31"]
    r = [0.10, 0.0, 0.0, 0.0]
    ws = [1.0, 0.0, 0.0, 0.0]              # hold through +10%, sell everything at the next start
    rets = [0.10, 0.0, 0.0, 0.0]
    res = rs.after_tax(days, r, rets, ws)
    assert abs(res["wealth_after_tax"] - (1.10 - 0.10 * rs.TAX_ST)) < 1e-4


def test_highest_cost_first_never_pays_more_tax_than_fifo():
    _, r, rf, days = _series(n=750, vol=0.015)
    px = [100.0]
    for x in r:
        px.append(px[-1] * (1 + x))
    t = rs.design_targets(px, r)
    rets, ws = rs.simulate(r, rf, t["F2_cut_fast_add_slow"])
    fifo = rs.after_tax(days, r, rets, ws, "fifo")
    hifo = rs.after_tax(days, r, rets, ws, "hifo")
    assert hifo["wealth_after_tax"] >= fifo["wealth_after_tax"] - 1e-6


def test_falls_finds_one_fall_and_its_trough():
    px = [100, 105, 100, 92, 94, 90, 95, 106]
    days = [f"2020-01-{i + 1:02d}" for i in range(len(px))]
    out = rs.falls(days, px)
    assert out == [(1, 5)]


def test_whipsaw_counts_a_cut_that_was_bought_back_higher():
    days = [f"2020-01-{i + 1:02d}" for i in range(6)]
    px_after = [100, 98, 102, 101, 102, 103]   # cut at the 100 close, back in at the 102 close
    ws = [1.0, 0.6, 0.6, 1.0, 1.0, 1.0]
    w = rs.whipsaw(days, px_after, ws)
    assert w["episodes"] == 1 and w["false_exits"] == 1
