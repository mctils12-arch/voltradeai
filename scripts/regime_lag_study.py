#!/usr/bin/env python3
"""
regime_lag_study.py — how fast did the regime engine (the satellites' gate) cut in
each SPY fall of 10%+, and how long did it keep them out of the rebound?
(pre-registered 2026-12-23; research/regime_lag_study_2026-12-23.md)

The 2026-12-16 reaction speed study replayed the FLOOR only. The regime engine's
exposure_multiplier is the one regime multiplier every satellite sizer applies
(REGIME_SIZING_DEFAULT "all"; 0 = the stock sizer blocks new entries), so its
lag is the other half of the owner's question.

Everything measured comes from the LIVE engine code, unchanged: build_inputs ->
signal_series -> run_states / risk_budget_series with default parameters. Falls
use reaction_speed_study.falls() (close to close, a new high ends a fall).

Timing: the state at the close of day i governs day i+1 (overlay return on day
i+1 = exposure[i] * r[i+1]). Nothing reads a later close.

Usage:
  python3 scripts/regime_lag_study.py <out.json>               # fetch via regime_engine.build_inputs
  python3 scripts/regime_lag_study.py <out.json> --inputs F    # a saved inputs JSON (tests, reruns)
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from typing import Dict, List, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import regime_engine as re_  # noqa: E402
from reaction_speed_study import falls  # noqa: E402

AFTER_TROUGH = 60          # sessions after the trough judged for the rebound
BACK_LEVEL = 0.75          # "back in" = exposure >= this
LOW_LEVEL = 0.25           # "sat out" = exposure <= this
BULL = ("CALM_BULL", "VOLATILE_BULL")


def engine_paths(inp: Dict) -> Dict[str, List]:
    """Per-day engine outputs on `inp` (build_inputs shape), the live functions unchanged."""
    d = inp["dates"]
    sig = re_.signal_series(d, inp["gating"], inp["basket"], inp.get("vix"), inp.get("vix3m"))
    st = re_.run_states(sig)
    bud = re_.risk_budget_series(sig)["budget"]
    return {"dates": list(d), "spy": list(inp["gating"]),
            "exposure": [r["exposure_multiplier"] for r in st],
            "composite": [r["composite"] for r in st],
            "budget": bud,
            "vol_pct": [s["vol_pct"] for s in sig]}


def first_index(seq: Sequence, lo: int, hi: int, pred) -> Optional[int]:
    return next((j for j in range(lo, min(hi, len(seq))) if pred(seq[j])), None)


def overlay(spy: Sequence[float], expo: Sequence[float], lo: int, hi: int) -> float:
    """Growth of exposure[i-1] * r[i] for i in (lo, hi], percent."""
    w = 1.0
    for i in range(lo + 1, min(hi, len(spy) - 1) + 1):
        w *= 1.0 + expo[i - 1] * (spy[i] / spy[i - 1] - 1.0)
    return (w - 1.0) * 100.0


def pct(a: float, b: float) -> float:
    return (b / a - 1.0) * 100.0


def fall_rows(p: Dict) -> List[Dict]:
    d, spy, ex, comp = p["dates"], p["spy"], p["exposure"], p["composite"]
    start = first_index(p["vol_pct"], 0, len(d), lambda v: v is not None)
    if start is None:
        return []
    rows = []
    for pk, tr in falls(d, spy):
        if pk < start:
            continue
        loss = spy[tr] - spy[pk]                       # negative
        row = {"peak": d[pk], "trough": d[tr], "spy_pct": round(pct(spy[pk], spy[tr]), 1),
               "sessions": tr - pk, "exposure_at_peak": ex[pk]}
        for key, pred in (("first_le_half", lambda x: x <= 0.5), ("first_zero", lambda x: x <= 0.0)):
            j = first_index(ex, pk, tr + 1, pred)
            row[key] = None if j is None else {
                "date": d[j], "sessions": j - pk, "spy_pct": round(pct(spy[pk], spy[j]), 1),
                "share_of_fall_done": round((spy[j] - spy[pk]) / loss, 2) if loss else None}
        j = first_index(comp, pk, tr + 1, lambda c: c not in BULL)
        row["first_non_bull_label"] = None if j is None else {
            "date": d[j], "label": comp[j], "sessions": j - pk, "spy_pct": round(pct(spy[pk], spy[j]), 1)}
        jc = first_index(ex, pk, len(ex), lambda x: x < 1.0)
        row["label_lag_vs_first_cut"] = (row["first_non_bull_label"]["sessions"] - (jc - pk)
                                         if row["first_non_bull_label"] and jc is not None and jc <= tr else None)
        row["exposure_at_trough"], row["composite_at_trough"] = ex[tr], comp[tr]
        end = min(tr + AFTER_TROUGH, len(spy) - 1)
        jb = first_index(ex, tr, len(ex), lambda x: x >= BACK_LEVEL)
        row["back_in"] = None if jb is None else {
            "date": d[jb], "sessions_after_trough": jb - tr, "spy_gain_from_trough_pct": round(pct(spy[tr], spy[jb]), 1)}
        sat = 1.0
        for i in range(tr + 1, end + 1):
            if ex[i - 1] <= LOW_LEVEL:
                sat *= spy[i] / spy[i - 1]
        row["rebound"] = {
            "sessions_judged": end - tr, "spy_pct": round(pct(spy[tr], spy[end]), 1),
            "spy_gain_sat_out_pct": round((sat - 1.0) * 100.0, 1),
            "sessions_at_or_below_low": sum(1 for i in range(tr, end) if ex[i] <= LOW_LEVEL)}
        o_fall, o_reb = overlay(spy, ex, pk, tr), overlay(spy, ex, tr, end)
        row["overlay"] = {"fall_pct": round(o_fall, 1), "rebound_pct": round(o_reb, 1),
                          "saving_in_fall_pp": round(o_fall - row["spy_pct"], 1),
                          "giveback_in_rebound_pp": round(row["rebound"]["spy_pct"] - o_reb, 1)}
        rows.append(row)
    return rows


def judge(rows: List[Dict]) -> Dict:
    """The four pre-registered priors, read mechanically. A fall still open at the
    data's end (trough + 60 sessions not reached) is excluded from P2/P3's rebound half."""
    done = [r for r in rows if r["rebound"]["sessions_judged"] >= AFTER_TROUGH]
    med = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
    shares = [r["first_zero"]["share_of_fall_done"] if r["first_zero"] else 1.0 for r in rows]
    sat_n = [r["rebound"]["sessions_at_or_below_low"] for r in done]
    sat_g = [r["rebound"]["spy_gain_sat_out_pct"] for r in done]
    saves = [r["overlay"]["saving_in_fall_pp"] for r in rows]
    gb = [r["overlay"]["giveback_in_rebound_pp"] / r["overlay"]["saving_in_fall_pp"]
          for r in done if r["overlay"]["saving_in_fall_pp"] > 0]
    lags = [r["label_lag_vs_first_cut"] for r in rows if r["label_lag_vs_first_cut"] is not None]
    return {
        "n_falls": len(rows), "n_rebounds_judged": len(done),
        "P1_zero_after_half": {"median_share_done_at_first_zero": med(shares),
                               "held": (med(shares) or 0) > 0.5},
        "P2_sat_out": {"median_sessions_le_025": med(sat_n), "median_spy_gain_sat_out_pct": med(sat_g),
                       "held": bool(done) and med(sat_n) >= 15 and med(sat_g) >= 5.0},
        "P3_overlay": {"saves_every_fall": all(s > 0 for s in saves), "median_giveback_share": med(gb),
                       "held": all(s > 0 for s in saves) and bool(gb) and med(gb) >= 0.5},
        "P4_label_lag": {"median_sessions": med(lags), "held": bool(lags) and med(lags) >= 10},
    }


def path_rows(p: Dict, lo: str) -> List[Dict]:
    return [{"date": d, "spy": round(s, 2), "exposure": e, "composite": c,
             "budget": None if b is None else round(b, 2)}
            for d, s, e, c, b in zip(p["dates"], p["spy"], p["exposure"], p["composite"], p["budget"]) if d >= lo]


def main(argv: List[str]) -> int:
    out_path = argv[1]
    if "--inputs" in argv:
        inp = json.load(open(argv[argv.index("--inputs") + 1]))
    else:
        inp = re_.build_inputs(days=4200, use_cache=False, ebp=False)
    p = engine_paths(inp)
    rows = fall_rows(p)
    res = {"study": "regime_lag_study", "prereg": "research/regime_lag_study_2026-12-23.md",
           "params_version": re_.PARAMS_VERSION, "first_day": p["dates"][0], "last_day": p["dates"][-1],
           "falls": rows, "priors": judge(rows), "path_2026": path_rows(p, "2026-09-25")}
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"falls": [{k: r[k] for k in ("peak", "trough", "spy_pct")} for r in rows],
                      "priors": res["priors"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
