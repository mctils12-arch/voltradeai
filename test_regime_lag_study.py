"""Pins scripts/regime_lag_study.py: timing (the state at close i governs day i+1),
the fall measurements, and the mechanical reading of the pre-registered priors."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
import regime_lag_study as rl  # noqa: E402


def _path(spy, ex, comp=None, vol=None):
    n = len(spy)
    return {"dates": [f"d{i:03d}" for i in range(n)], "spy": spy, "exposure": ex,
            "composite": comp or ["CALM_BULL"] * n, "budget": [None] * n,
            "vol_pct": vol or [0.5] * n}


def test_overlay_uses_previous_close_exposure():
    spy = [100.0, 110.0, 99.0]
    # exposure 0 at close 0 -> day 1's +10% is not earned; exposure 1 at close 1 -> day 2's -10% is
    assert abs(rl.overlay(spy, [0.0, 1.0, 1.0], 0, 2) - (-10.0)) < 1e-9
    assert abs(rl.overlay(spy, [1.0, 0.0, 0.0], 0, 2) - 10.0) < 1e-9


def _fall_fixture():
    # peak at 1 (100), falls to 80 at 6, rebounds; a new high at the end closes the fall
    spy = [95, 100, 97, 94, 90, 85, 80] + [82 + i * 0.5 for i in range(70)] + [130]
    n = len(spy)
    ex = [1.0] * n
    for i in range(3, 5):
        ex[i] = 0.5
    for i in range(5, 20):
        ex[i] = 0.0
    for i in range(20, n):
        ex[i] = 1.0
    comp = ["CALM_BULL"] * n
    for i in range(5, 20):
        comp[i] = "CRISIS"
    return [float(x) for x in spy], ex, comp


def test_fall_row_measures():
    spy, ex, comp = _fall_fixture()
    rows = rl.fall_rows(_path(spy, ex, comp))
    assert len(rows) == 1
    r = rows[0]
    assert (r["peak"], r["trough"], r["spy_pct"]) == ("d001", "d006", -20.0)
    assert r["first_le_half"]["sessions"] == 2 and r["first_le_half"]["spy_pct"] == -6.0
    assert r["first_zero"]["sessions"] == 4 and r["first_zero"]["share_of_fall_done"] == 0.75
    assert r["first_non_bull_label"]["label"] == "CRISIS" and r["first_non_bull_label"]["sessions"] == 4
    assert r["label_lag_vs_first_cut"] == 2          # first cut d003, label d005
    assert r["back_in"]["sessions_after_trough"] == 14
    assert r["rebound"]["sessions_judged"] == 60
    assert r["rebound"]["sessions_at_or_below_low"] == 14   # d006..d019
    # SPY 80 -> 82 + 13*0.5 = 88.5 while the close-before exposure was 0
    assert abs(r["rebound"]["spy_gain_sat_out_pct"] - round((88.5 / 80 - 1) * 100, 1)) < 1e-9
    assert r["overlay"]["saving_in_fall_pp"] > 0 and r["overlay"]["giveback_in_rebound_pp"] > 0


def test_falls_before_engine_warmup_are_excluded():
    spy, ex, comp = _fall_fixture()
    vol = [None] * 3 + [0.5] * (len(spy) - 3)   # first vol reading after the peak
    assert rl.fall_rows(_path(spy, ex, comp, vol)) == []


def test_judge_reads_priors_mechanically():
    spy, ex, comp = _fall_fixture()
    rows = rl.fall_rows(_path(spy, ex, comp))
    j = rl.judge(rows)
    assert j["n_falls"] == 1 and j["n_rebounds_judged"] == 1
    assert j["P1_zero_after_half"]["held"] is True        # 0.75 of the fall done at first zero
    assert j["P2_sat_out"]["held"] is False               # 14 sessions < 15
    assert j["P4_label_lag"]["held"] is False             # 2 < 10


def test_open_rebound_excluded_from_rebound_priors():
    spy, ex, comp = _fall_fixture()
    cut = 30                                             # trough + 24 sessions, no new high
    rows = rl.fall_rows(_path(spy[:cut], ex[:cut], comp[:cut]))
    j = rl.judge(rows)
    assert j["n_falls"] == 1 and j["n_rebounds_judged"] == 0
    assert j["P2_sat_out"]["held"] is False
