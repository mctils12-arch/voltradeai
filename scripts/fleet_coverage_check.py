#!/usr/bin/env python3
"""
fleet_coverage_check.py — is a change in an owner's weekly airborne hours the
owner's, or the archive's?

The fleet-utilization series (/api/data/fleet-utilization, server/
fleetUtilization.ts) counts each FAA registrant's weekly airborne hours from our
own aircraft-position archive. Those hours are LOWER BOUNDS whose level depends
on how much of the world the feed chain saw that week. When the feed chain
changes (a new fallback provider, a quota fix), every owner's hours move
together. A single owner's raw week-over-week or quarter-over-quarter change is
then partly or wholly the archive's.

This script measures that common mode and removes it:

  index[w]   = median over a CONTROL PANEL of hours[o][w] / mean_w(hours[o])
               (each control owner in units of its own average week)
  norm[t][w] = hours[t][w] / index[w]          (target t, de-common-moded)

The control panel is owners of the same registrant_type as the target (default
"corporation": TransMedics' class), with a reading in every week of the window
and a non-zero mean, targets excluded. A LEVEL SHIFT is the split point that
maximises |mean log index after - mean log index before| (ratio of geometric means) with at least MIN_SIDE
weeks on each side; it is reported, never silently corrected.

First run and its pre-registered read: research/open_questions.md 2026-12-17
"FLEET UTILIZATION: the archive's coverage break" (fl1)-(fl3). Ladder root:
datacore/signal_ladder.json fleet_utilization_aircraft.

Usage:
  python3 scripts/fleet_coverage_check.py <fleet.json> <out.json> [--start YYYY-MM-DD]
      [--target "TRANSMEDICS INC"] [--target ...] [--panel-type corporation]
  fleet.json is the body of GET /api/data/fleet-utilization?top=200 (public).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from typing import Dict, List, Optional, Sequence, Tuple

MIN_SIDE = 4                # weeks each side of a candidate level shift
LOG_FLOOR = 1e-3            # a week the whole panel missed counts as 0.1% of normal, not -inf
SHIFT_FLAG = 1.5            # a shift at least this large (either way) is flagged
DEFAULT_START = "2026-08-10"  # first week clear of the v1.0.578 weekly-archive rollout (2026-09-03 finding)
DEFAULT_TARGETS = ("TRANSMEDICS INC", "LABORATORY CORPORATION OF AMERICA HOLDINGS")


def weeks_of(owners: Sequence[dict], start: str = "") -> List[str]:
    """Every week key any owner has, on or after start, sorted."""
    return sorted({w for o in owners for w in o.get("weekly", {}) if w >= start})


def hours(o: dict, w: str) -> Optional[float]:
    cell = o.get("weekly", {}).get(w)
    if cell is None:
        return None
    h = cell.get("h")
    return float(h) if h is not None else None


def control_panel(owners: Sequence[dict], weeks: Sequence[str], targets: Sequence[str],
                  panel_type: Optional[str]) -> List[dict]:
    """Owners with a reading in every week, non-zero mean, same registrant_type, not a target."""
    out = []
    for o in owners:
        if o.get("owner") in targets:
            continue
        if panel_type and o.get("registrant_type") != panel_type:
            continue
        hs = [hours(o, w) for w in weeks]
        if any(h is None for h in hs):
            continue
        if statistics.mean(hs) <= 0:
            continue
        out.append(o)
    return out


def common_mode_index(panel: Sequence[dict], weeks: Sequence[str]) -> Dict[str, float]:
    """Median over the panel of each owner's week in units of its own mean week."""
    if not panel:
        raise ValueError("empty control panel")
    means = {id(o): statistics.mean(hours(o, w) for w in weeks) for o in panel}
    return {w: statistics.median(hours(o, w) / means[id(o)] for o in panel) for w in weeks}


def level_shift(index: Dict[str, float], min_side: int = MIN_SIDE) -> Optional[Tuple[str, float]]:
    """(first week after the split, median after / median before) for the largest
    shift in either direction, or None when the series is too short."""
    ws = sorted(index)
    logs = [math.log(max(index[w], LOG_FLOOR)) for w in ws]
    best: Optional[Tuple[str, float]] = None
    best_size = -1.0
    for k in range(min_side, len(ws) - min_side + 1):
        # geometric means each side: a median ties when the break is a week off the split
        d = statistics.mean(logs[k:]) - statistics.mean(logs[:k])
        if abs(d) > best_size + 1e-12:
            best, best_size = (ws[k], math.exp(d)), abs(d)
    return best


def quarter_of(week: str) -> str:
    """Calendar quarter of a week's START date (a Monday)."""
    y, m = int(week[:4]), int(week[5:7])
    return f"{y}Q{(m - 1) // 3 + 1}"


def target_report(o: dict, weeks: Sequence[str], index: Dict[str, float]) -> dict:
    rows = []
    for w in weeks:
        h = hours(o, w)
        rows.append({"week": w, "h": h, "index": round(index[w], 4),
                     "norm": None if h is None else round(h / index[w], 2)})
    by_q: Dict[str, Dict[str, List[float]]] = {}
    for r in rows:
        q = by_q.setdefault(quarter_of(r["week"]), {"raw": [], "norm": []})
        if r["h"] is not None:
            q["raw"].append(r["h"])
            q["norm"].append(r["norm"])
    quarters = {q: {"weeks": len(v["raw"]),
                    "raw_mean_h": round(statistics.mean(v["raw"]), 2) if v["raw"] else None,
                    "norm_mean_h": round(statistics.mean(v["norm"]), 2) if v["norm"] else None,
                    "norm_median_h": round(statistics.median(v["norm"]), 2) if v["norm"] else None}
                for q, v in sorted(by_q.items())}
    return {"owner": o.get("owner"), "registrant_type": o.get("registrant_type"),
            "n_airframes": o.get("n_airframes"), "weeks": rows, "quarters": quarters}


def run(body: dict, start: str = DEFAULT_START, targets: Sequence[str] = DEFAULT_TARGETS,
        panel_type: Optional[str] = "corporation") -> dict:
    owners = body.get("owners", [])
    weeks = weeks_of(owners, start)
    panel = control_panel(owners, weeks, targets, panel_type)
    index = common_mode_index(panel, weeks)
    shift = level_shift(index)
    # the same index on every owner of any type, as a cross-check that the shift is not one class's
    all_panel = control_panel(owners, weeks, targets, None)
    all_index = common_mode_index(all_panel, weeks) if all_panel else {}
    all_shift = level_shift(all_index) if all_index else None
    found = {o.get("owner"): o for o in owners}
    return {
        "as_of": body.get("as_of"),
        "start": start,
        "weeks": weeks,
        "panel_type": panel_type,
        "panel_n": len(panel),
        "index": {w: round(v, 4) for w, v in index.items()},
        "level_shift": None if shift is None else {
            "first_week_after": shift[0], "ratio": round(shift[1], 3),
            "flagged": max(shift[1], 1 / shift[1]) >= SHIFT_FLAG},
        "all_types_panel_n": len(all_panel),
        "all_types_level_shift": None if all_shift is None else {
            "first_week_after": all_shift[0], "ratio": round(all_shift[1], 3)},
        "targets": {t: (target_report(found[t], weeks, index) if t in found else None) for t in targets},
    }


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fleet_json")
    ap.add_argument("out_json")
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--target", action="append")
    ap.add_argument("--panel-type", default="corporation")
    a = ap.parse_args(argv)
    raw = open(a.fleet_json, "rb").read()
    body = json.loads(raw)
    res = run(body, a.start, tuple(a.target or DEFAULT_TARGETS),
              None if a.panel_type in ("", "any") else a.panel_type)
    res["input_sha256"] = hashlib.sha256(raw).hexdigest()
    with open(a.out_json, "w") as f:
        json.dump(res, f, indent=1)
    s = res["level_shift"]
    print(f"panel {res['panel_type']} n={res['panel_n']}; shift {s}; all-types {res['all_types_level_shift']}")
    for t, r in res["targets"].items():
        if r:
            print(t, json.dumps(r["quarters"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
