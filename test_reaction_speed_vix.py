"""Tests for scripts/reaction_speed_vix.py (F5 implied-volatility cut, 2026-12-17 addendum)."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))

import reaction_speed_vix as rv  # noqa: E402
from reaction_speed_study import rule, sample_sigma  # noqa: E402


def _series(n=120, seed=3):
    rng = random.Random(seed)
    r = [rng.gauss(0.0004, 0.01) for _ in range(n)]
    vix = [max(9.0, 18 + rng.gauss(0, 5)) for _ in range(n + 1)]
    return r, vix


def test_load_fred_skips_missing(tmp_path):
    p = tmp_path / "X.csv"
    p.write_text("observation_date,X\n2026-01-02,10.5\n2026-01-05,.\n2026-01-06,\n2026-01-07,11\n")
    assert rv.load_fred(str(p)) == {"2026-01-02": 10.5, "2026-01-07": 11.0}


def test_aligned_vix_forward_fills_never_backward():
    out = rv.aligned_vix({"2026-01-05": 20.0, "2026-01-08": 30.0},
                         ["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"])
    assert out == [None, 20.0, 20.0, 20.0, 30.0]


def test_f5_never_above_v1():
    r, vix = _series()
    t = rv.design_targets(r, vix)
    for i in range(len(r)):
        assert t["F5_vix_cut"](i, 0.0) <= t["V1_live"](i, 0.0) + 1e-12


def test_f5_equals_rule_on_scaled_vix_when_vix_binds():
    r, vix = _series()
    t = rv.design_targets(r, vix)
    i = 60
    vix[i] = 80.0                                  # a shock print at the decision close
    expect = min(rule(sample_sigma(r, i)), rule(rv.VIX_RATIO * 80.0 / 100.0))
    assert t["F5_vix_cut"](i, 0.0) == expect
    assert expect < 0.3


def test_no_lookahead_return_or_vix_after_decision():
    r, vix = _series()
    i = 70
    base = rv.design_targets(r, vix)["F5_vix_cut"](i, 0.0)
    r2, vix2 = list(r), list(vix)
    for k in range(i, len(r2)):
        r2[k] = -0.2                               # the held-over return and everything after
    for k in range(i + 1, len(vix2)):
        vix2[k] = 90.0                             # every VIX print after the decision close
    assert rv.design_targets(r2, vix2)["F5_vix_cut"](i, 0.0) == base


def test_warmup_uses_v1_only():
    r, vix = _series()
    vix = [80.0] * len(vix)
    t = rv.design_targets(r, vix)
    assert t["F5_vix_cut"](5, 0.0) == t["V1_live"](5, 0.0)


def test_bonferroni_five():
    assert abs(rv.BOOT_ALPHA_5 - 0.01) < 1e-12
