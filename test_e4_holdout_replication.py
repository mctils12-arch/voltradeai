"""Pins the pre-registered back-out estimator (research/e4_holdout_replication_2026-12-26.md §1.1)."""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "e4_holdout_replication", os.path.join(os.path.dirname(__file__), "scripts", "e4_holdout_replication.py"))
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def test_frozen_constants():
    assert m.N_ORIG == 76970 and m.N_IN_MEASURED == 3155 and m.M_IN == -0.0100 and m.PASS_T == -2.0
    assert m.CUTOFF == "2026-10-29T03:39:00.000Z"


def test_backout_recovers_holdout_mean():
    # 3,155 in-sample at -1.00% plus 5,000 holdout at -0.40% -> pooled mean
    n_all = 3155 + 5000
    m_all = (3155 * -0.0100 + 5000 * -0.0040) / n_all
    r = m.backout(n_all, m_all, 0.002)
    assert abs(r["m_hold"] - -0.0040) < 1e-12
    assert r["n_hold"] == 5000
    assert abs(r["se_hold"] - 0.002 * (n_all / 5000) ** 0.5) < 1e-12


def test_backout_bar_is_one_sided_negative():
    assert m.backout(8155, -0.0080, 0.0015)["pass"] is True          # strong negative holdout
    assert m.backout(8155, -0.0040, 0.0015)["pass"] is False         # in-sample drags pooled negative, holdout ~0
    assert m.backout(8155, +0.0050, 0.0010)["pass"] is False         # positive never passes


def test_backout_degenerate():
    assert m.backout(3000, -0.01, 0.002)["pass"] is False
    assert m.backout(8155, -0.01, None)["m_hold"] is None
