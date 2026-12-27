"""Pins scripts/fleet_coverage_check.py: the common-mode index removes an
archive-wide coverage change, finds where it happened, and leaves an owner's
own change standing."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))

import fleet_coverage_check as fc  # noqa: E402

WEEKS = [f"2026-{m:02d}-{d:02d}" for m, d in
         [(8, 10), (8, 17), (8, 24), (8, 31), (9, 7), (9, 14), (9, 21), (9, 28), (10, 5), (10, 12)]]


def owner(name, hrs, rtype="corporation"):
    return {"owner": name, "registrant_type": rtype, "n_airframes": 3,
            "weekly": {w: {"f": 1, "h": h} for w, h in zip(WEEKS, hrs)}}


def coverage_step(base, k=5, mult=3.0):
    """base hours each week, multiplied by mult from week k on (the archive's change)."""
    return [base * (mult if i >= k else 1.0) for i in range(len(WEEKS))]


def body(target_hrs, extra=()):
    panel = [owner(f"CO{i}", coverage_step(10 + i)) for i in range(7)]
    return {"as_of": "x", "owners": panel + [owner("TARGET", target_hrs)] + list(extra)}


def test_pure_coverage_change_is_removed():
    # the target changes exactly as the archive does: its normalized hours are flat
    res = fc.run(body(coverage_step(50)), start="", targets=("TARGET",))
    norm = [r["norm"] for r in res["targets"]["TARGET"]["weeks"]]
    assert max(norm) / min(norm) == pytest.approx(1.0, abs=1e-6)
    s = res["level_shift"]
    assert s["first_week_after"] == WEEKS[5]
    assert s["ratio"] == pytest.approx(3.0, rel=1e-3)
    assert s["flagged"] is True


def test_owner_own_change_survives_normalization():
    # the archive triples from week 5; the target ALSO doubles its real flying from week 5
    tgt = [50 * (3.0 * 2.0 if i >= 5 else 1.0) for i in range(len(WEEKS))]
    res = fc.run(body(tgt), start="", targets=("TARGET",))
    norm = [r["norm"] for r in res["targets"]["TARGET"]["weeks"]]
    assert norm[-1] / norm[0] == pytest.approx(2.0, rel=1e-6)


def test_no_change_reports_no_flag():
    flat_panel = [owner(f"CO{i}", [10 + i] * len(WEEKS)) for i in range(5)]
    res = fc.run({"owners": flat_panel + [owner("TARGET", [5] * len(WEEKS))]}, start="", targets=("TARGET",))
    assert res["level_shift"]["ratio"] == pytest.approx(1.0)
    assert res["level_shift"]["flagged"] is False


def test_panel_rules():
    gap = owner("GAP", coverage_step(10))
    del gap["weekly"][WEEKS[3]]                      # a missing week: out of the panel
    zero = owner("ZERO", [0.0] * len(WEEKS))         # zero mean: out
    other = owner("AIRLINE", coverage_step(99), "operator")  # another registrant type: out
    tgt = owner("TARGET", coverage_step(50))         # the target is never its own control
    panel = fc.control_panel([gap, zero, other, tgt, owner("OK", coverage_step(7))],
                             WEEKS, ("TARGET",), "corporation")
    assert [o["owner"] for o in panel] == ["OK"]
    assert len(fc.control_panel([other], WEEKS, (), None)) == 1


def test_target_missing_week_is_absent_not_zero():
    tgt = owner("TARGET", coverage_step(50))
    del tgt["weekly"][WEEKS[2]]
    res = fc.run(body([0] * len(WEEKS), extra=()) | {"owners": body(coverage_step(1))["owners"][:-1] + [tgt]},
                 start="", targets=("TARGET",))
    rows = res["targets"]["TARGET"]["weeks"]
    assert rows[2]["h"] is None and rows[2]["norm"] is None
    assert res["targets"]["TARGET"]["quarters"]["2026Q3"]["weeks"] == len(WEEKS) - 2 - 1  # Q3 weeks minus the gap


def test_start_filter_and_quarters():
    assert fc.weeks_of([owner("A", [1] * len(WEEKS))], "2026-09-01") == WEEKS[4:]
    assert fc.quarter_of("2026-09-28") == "2026Q3"   # quarter of the week's start day
    assert fc.quarter_of("2026-10-05") == "2026Q4"
    assert fc.quarter_of("2027-01-04") == "2027Q1"


def test_short_series_has_no_shift():
    assert fc.level_shift({w: 1.0 for w in WEEKS[:7]}) is None


def test_empty_panel_raises():
    with pytest.raises(ValueError):
        fc.common_mode_index([], WEEKS)
