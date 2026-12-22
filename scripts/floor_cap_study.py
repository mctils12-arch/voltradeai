#!/usr/bin/env python3
"""
floor_cap_study.py — what would a lower cap on the volatility-managed floor have
cost and saved? (pre-registered 2026-12-21; research/floor_cap_study_2026-12-21.md;
open question rs4; the owner's pending wishlist call (b) "floor: lower cap").

Compares the LIVE floor rule (V1: E* = min(1.5, 0.16 / sigma_20), band 0.10) with
two caps fixed in the pre-registration, all else identical:
  C125  E* = min(1.25, 0.16 / sigma_20)
  C100  E* = min(1.0,  0.16 / sigma_20)   (never borrows)
and buy-and-hold SPY (B0).

Every piece of machinery (simulator, costs, financing, FIFO tax, whipsaw, fall
table, block bootstrap) is imported unchanged from reaction_speed_study.py so the
rows are comparable with the 2026-12-16 study. Timing is the same: the exposure
held over r[i] is decided from r[0..i-1]. The cap is an exposure cap (a risk limit
under RULE REVIEW): this script measures, it changes nothing live.

Usage: python3 scripts/floor_cap_study.py <dir with h_SPY.json, h_IRX.json> <out.json> [last_day]
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Callable, Dict, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floor_study import V1_BAND, V1_CAP, V1_TARGET, V1_WIN, daily_rf, load, returns  # noqa: E402
import reaction_speed_study as rs  # noqa: E402

CAPS = {"V1_live": V1_CAP, "C125": 1.25, "C100": 1.0}
DESIGNS = tuple(CAPS)
# 6th and 7th alternatives tried against the live floor on this history (F1-F5 before)
N_TRIED = 7
BOOT_ALPHA = 0.05 / N_TRIED


def capped_rule(sigma: Optional[float], cap: float) -> float:
    """The live rule with a different cap. sigma None (warm-up) -> 1.0, as the live rule."""
    if sigma is None:
        return 1.0
    return cap if sigma <= 0 else min(cap, V1_TARGET / sigma)


def design_targets(r: Sequence[float]) -> Dict[str, Callable[[int, float], float]]:
    def make(cap: float):
        def t(i, _dd):
            return capped_rule(rs.sample_sigma(r, i), cap)
        return t
    return {name: make(cap) for name, cap in CAPS.items()}


def reading(is_m, oos_m, boots) -> Dict:
    """The reaction-speed study's ship bar, applied as a READING (the cap is the owner's call)."""
    v_is, v_oos = is_m["V1_live"], oos_m["V1_live"]
    res = {}
    for name in DESIGNS[1:]:
        o, i = oos_m[name], is_m[name]
        conds = {
            "oos_maxdd_3pp_better": o["max_dd_pct"] - v_oos["max_dd_pct"] >= 3.0,
            "oos_after_tax_growth_within_0.25pp": (o["log_growth_after_tax_pct"] - v_oos["log_growth_after_tax_pct"]) >= -0.25,
            "oos_sharpe_within_0.02": o["sharpe"] - v_oos["sharpe"] >= -0.02,
            "is_maxdd_better": i["max_dd_pct"] > v_is["max_dd_pct"],
            "is_after_tax_growth_within_0.25pp": (i["log_growth_after_tax_pct"] - v_is["log_growth_after_tax_pct"]) >= -0.25,
            "is_sharpe_within_0.02": i["sharpe"] - v_is["sharpe"] >= -0.02,
            "oos_after_tax_not_significantly_worse": boots[name]["p_one_sided_worse"] > BOOT_ALPHA,
        }
        trade = {
            "oos_maxdd_saved_pp": round(o["max_dd_pct"] - v_oos["max_dd_pct"], 2),
            "oos_after_tax_growth_cost_pp_yr": round(v_oos["log_growth_after_tax_pct"] - o["log_growth_after_tax_pct"], 2),
            "oos_pretax_cagr_cost_pp_yr": round(v_oos["cagr_pct"] - o["cagr_pct"], 2),
            "is_maxdd_saved_pp": round(i["max_dd_pct"] - v_is["max_dd_pct"], 2),
            "is_after_tax_growth_cost_pp_yr": round(v_is["log_growth_after_tax_pct"] - i["log_growth_after_tax_pct"], 2),
        }
        res[name] = {"conditions": conds, "clearly_wins": all(conds.values()), "trade": trade}
    return res


def main(src: str, out_path: str, last_day: str = "2026-12-21") -> None:
    spy = load(f"{src}/h_SPY.json")
    irx = load(f"{src}/h_IRX.json", adjusted=False)
    days = sorted(d for d in spy if d <= last_day)
    px = [spy[d] for d in days]
    r = returns(px)
    rdays = days[1:]
    rf = daily_rf(irx, rdays)
    targets = design_targets(r)
    series, wss = {"B0_SPY": list(r)}, {}
    for name in DESIGNS:
        series[name], wss[name] = rs.simulate(r, rf, targets[name])
    px_after, p = [], 1.0
    for x in r:
        p *= 1.0 + x
        px_after.append(p)

    first = rdays[V1_WIN]
    last = rdays[-1]
    is_m = rs.evaluate(rdays, r, rf, series, wss, first, rs.IS_TO)
    oos_m = rs.evaluate(rdays, r, rf, series, wss, rs.OOS_FROM, last)
    oos_idx = rs.window(rdays, rs.OOS_FROM, last)
    sub = lambda xs: [xs[i] for i in oos_idx]  # noqa: E731
    base = rs.after_tax_daily(sub(rdays), sub(r), sub(series["V1_live"]), sub(wss["V1_live"]))
    boots = {name: rs.block_bootstrap_diff(
        rs.after_tax_daily(sub(rdays), sub(r), sub(series[name]), sub(wss[name])), base)
        for name in DESIGNS[1:]}
    # exposure decided after each close, one decision past the data
    r_ext, rf_ext = list(r) + [0.0], list(rf) + [rf[-1]]
    t_ext = design_targets(r_ext)
    w_ext = {name: rs.simulate(r_ext, rf_ext, t_ext[name])[1] for name in DESIGNS}
    # this sell-off, peak 2026-10-06 close -> 2026-12-15 close, and the rebound to the last close
    legs = {}
    for label, lo, hi in (("fall_1006_1215", "2026-10-06", "2026-12-15"), ("rebound_1215_last", "2026-12-15", last)):
        idx = [i for i, d in enumerate(rdays) if lo < d <= hi]
        legs[label] = {}
        for name, rets in series.items():
            w = 1.0
            for i in idx:
                w *= 1.0 + rets[i]
            legs[label][name] = round((w - 1) * 100, 2)
    # POST-HOC SENSITIVITY (reported, not used to read): highest-cost-first lots,
    # because the 2026-12-16 study found lot choice moves after-tax growth by ~2.5 pp/yr
    hifo = {}
    for lo, hi, label in ((first, rs.IS_TO, "is"), (rs.OOS_FROM, last, "oos")):
        idx = rs.window(rdays, lo, hi)
        for name in ("B0_SPY",) + DESIGNS:
            ws = [wss[name][i] for i in idx] if name in wss else [1.0] * len(idx)
            res = rs.after_tax([rdays[i] for i in idx], [r[i] for i in idx], [series[name][i] for i in idx], ws, "hifo")
            hifo.setdefault(name, {})[label] = res
    out = {
        "post_hoc_hifo_after_tax": hifo,
        "what": "lower caps (1.25x, 1.0x) on the volatility-managed floor vs the live 1.5x",
        "preregistration": "research/floor_cap_study_2026-12-21.md",
        "script": "scripts/floor_cap_study.py",
        "inputs": {f: {"sha256": hashlib.sha256(open(f"{src}/{f}", "rb").read()).hexdigest()} for f in ("h_SPY.json", "h_IRX.json")},
        "window": {"first_decision": first, "last": last, "sessions": len(r), "oos_from": rs.OOS_FROM, "is_to": rs.IS_TO},
        "params": {"target": V1_TARGET, "caps": CAPS, "band": V1_BAND, "win": V1_WIN, "tax": [rs.TAX_ST, rs.TAX_LT],
                   "n_tried": N_TRIED, "boot_alpha": round(BOOT_ALPHA, 5)},
        "in_sample_1993_2015": is_m,
        "out_of_sample_2016_2026": oos_m,
        "bootstrap_oos_after_tax_vs_V1": boots,
        "reading": reading(is_m, oos_m, boots),
        "this_selloff": legs,
        "falls": rs.fall_table(rdays, px_after, series, wss),
        "path_2026": rs.path_2026(rdays, r_ext, w_ext),
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"reading": out["reading"], "this_selloff": legs}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4]))
