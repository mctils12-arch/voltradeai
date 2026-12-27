"""Tests for scripts/floor_cap_study.py (research/floor_cap_study_2026-12-21.md)."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))

import floor_cap_study as fc  # noqa: E402
import reaction_speed_study as rs  # noqa: E402


def _series(n=400, seed=5, vol=0.012):
    rng = random.Random(seed)
    r = [rng.gauss(0.0004, vol) for _ in range(n)]
    rf = [0.0001] * n
    return r, rf


def test_live_design_is_the_reaction_study_v1_exactly():
    r, rf = _series()
    px = [100.0]
    for x in r:
        px.append(px[-1] * (1 + x))
    mine = rs.simulate(r, rf, fc.design_targets(r)["V1_live"])
    theirs = rs.simulate(r, rf, rs.design_targets(px, r)["V1_live"])
    assert mine == theirs


def test_each_design_never_exceeds_its_cap():
    r, rf = _series(vol=0.003)          # calm: the rule wants far more than any cap
    for name, cap in fc.CAPS.items():
        _, ws = rs.simulate(r, rf, fc.design_targets(r)[name])
        assert max(ws[fc.V1_WIN:]) <= cap + 1e-12
        assert abs(max(ws[fc.V1_WIN:]) - cap) < 1e-12      # and reaches it when calm


def test_caps_agree_when_volatility_is_high():
    # sigma well above 16% -> 0.16/sigma < 1.0, so every cap is slack and the paths are identical
    r, rf = _series(vol=0.02)
    paths = [rs.simulate(r, rf, fc.design_targets(r)[n])[1] for n in fc.DESIGNS]
    tail = [p[fc.V1_WIN:] for p in paths]
    assert tail[0] == tail[1] == tail[2]


def test_no_design_reads_the_return_it_is_held_over_or_later():
    r, rf = _series()
    k = 250
    r2 = list(r)
    for j in range(k, len(r2)):
        r2[j] = -0.08                    # rewrite the future from k on
    for name in fc.DESIGNS:
        _, a = rs.simulate(r, rf, fc.design_targets(r)[name])
        _, b = rs.simulate(r2, rf, fc.design_targets(r2)[name])
        assert a[:k + 1] == b[:k + 1]    # exposure held over r[k] decided from r[..k-1]


def test_bonferroni_level_counts_all_seven_alternatives():
    assert fc.N_TRIED == 7
    assert abs(fc.BOOT_ALPHA - 0.05 / 7) < 1e-12
