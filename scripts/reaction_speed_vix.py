#!/usr/bin/env python3
"""
reaction_speed_vix.py — addendum to reaction_speed_study.py: ONE forward-looking
design, F5 implied-volatility cut (pre-registered 2026-12-17 in
research/reaction_speed_study_2026-12-15.md, "Addendum 2026-12-17").

  F5  E* = min(rule(sigma_20), rule(VIX_RATIO * VIX_close / 100))
      same rule, target, cap, band, costs and financing as the live rule V1.

Inputs are FRED CSVs (the only price source the 2026-12-17 routine could reach):
SP500.csv (S&P 500 price index, 10 years), VIXCLS.csv, DTB3.csv. Out-of-sample
leg only; F5 cannot pass the study's ship rule from this run (no 1993-2015 leg).

Timing, identical to reaction_speed_study.simulate: r[i] is the return INTO
rdays[i] = days[i+1]; the exposure held over r[i] is decided at the close of
days[i] from returns r[0..i-1] and the VIX close of days[i]. Nothing reads r[i]
or later. test_reaction_speed_vix.py pins this.

Usage: python3 scripts/reaction_speed_vix.py <dir with SP500.csv VIXCLS.csv DTB3.csv> <out.json> [first] [last]
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floor_study import V1_WIN, daily_rf, returns  # noqa: E402
from reaction_speed_study import (block_bootstrap_diff, evaluate, fall_table,  # noqa: E402
                                  rule, sample_sigma, simulate, after_tax_daily, window)

VIX_RATIO = 0.8                     # long-run realized/implied ratio, fixed in the pre-registration
BOOT_ALPHA_5 = 0.05 / 5             # five alternatives tried across the study
NAMES = ("V1_live", "F5_vix_cut")


def load_fred(path: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        next(rd, None)
        for row in rd:
            if len(row) < 2 or row[1] in ("", "."):
                continue
            out[row[0]] = float(row[1])
    return out


def aligned_vix(vix: Dict[str, float], days: Sequence[str]) -> List[Optional[float]]:
    """VIX close on each of `days`, forward-filled from the last earlier print (never a later one)."""
    out, last = [], None
    for d in days:
        if d in vix:
            last = vix[d]
        out.append(last)
    return out


def design_targets(r: Sequence[float], vix_at_days: Sequence[Optional[float]]):
    """vix_at_days[k] = VIX at the close of days[k]; the decision for r[i] is at days[i]."""
    def v1(i, _dd):
        return rule(sample_sigma(r, i))

    def f5(i, _dd):
        base = v1(i, _dd)
        v = vix_at_days[i]
        if v is None or i < V1_WIN:
            return base
        return min(base, rule(VIX_RATIO * v / 100.0))

    return {"V1_live": v1, "F5_vix_cut": f5}


def path(rdays, days, r_ext, w_ext, vix_at_days, lo="2026-09-01") -> List[Dict]:
    rows, p = [], 1.0
    for i, d in enumerate(rdays):
        p *= 1.0 + r_ext[i]
        if d < lo:
            continue
        j = i + 1                       # exposure decided at this close, held over r[j]
        rows.append({"close": d, "spx_index": round(p, 4), "sigma20_pct": round(sample_sigma(r_ext, j) * 100, 1),
                     "vix": vix_at_days[j], **{n: round(w_ext[n][j], 3) for n in NAMES if j < len(w_ext[n])}})
    return rows


def main(src: str, out_path: str, first: str = "2017-01-01", last: str = "2026-12-16") -> Dict:
    spx = load_fred(f"{src}/SP500.csv")
    vix = load_fred(f"{src}/VIXCLS.csv")
    tb = load_fred(f"{src}/DTB3.csv")
    days = sorted(d for d in spx if d <= last)
    px = [spx[d] for d in days]
    r = returns(px)
    rdays = days[1:]
    rf = daily_rf(tb, rdays)
    vdays = aligned_vix(vix, days)
    tg = design_targets(r, vdays)
    series, wss = {"B0_SPX_price": list(r)}, {}
    for n in NAMES:
        series[n], wss[n] = simulate(r, rf, tg[n])
    oos = evaluate(rdays, r, rf, series, wss, first, last)
    idx = window(rdays, first, last)
    sd, sr = [rdays[i] for i in idx], [r[i] for i in idx]
    a = after_tax_daily(sd, sr, [series["F5_vix_cut"][i] for i in idx], [wss["F5_vix_cut"][i] for i in idx])
    b = after_tax_daily(sd, sr, [series["V1_live"][i] for i in idx], [wss["V1_live"][i] for i in idx])
    boot = block_bootstrap_diff(a, b)
    o, v = oos["F5_vix_cut"], oos["V1_live"]
    conds = {
        "oos_maxdd_3pp_better": o["max_dd_pct"] - v["max_dd_pct"] >= 3.0,
        "oos_after_tax_growth_within_0.25pp": o["log_growth_after_tax_pct"] - v["log_growth_after_tax_pct"] >= -0.25,
        "oos_sharpe_within_0.02": o["sharpe"] - v["sharpe"] >= -0.02,
        "oos_after_tax_not_significantly_worse": boot["p_one_sided_worse"] > BOOT_ALPHA_5,
        "in_sample_leg_run": False,
    }
    px_after, p = [], 1.0
    for x in r:
        p *= 1.0 + x
        px_after.append(p)
    r_ext, rf_ext = list(r) + [0.0], list(rf) + [rf[-1]]
    v_ext = vdays + [vdays[-1]]
    t_ext = design_targets(r_ext, v_ext)
    w_ext = {n: simulate(r_ext, rf_ext, t_ext[n])[1] for n in NAMES}
    out = {
        "what": "F5 implied-volatility cut vs the live floor rule, out-of-sample leg only",
        "preregistration": "research/reaction_speed_study_2026-12-15.md (Addendum 2026-12-17)",
        "inputs": {f: hashlib.sha256(open(f"{src}/{f}", "rb").read()).hexdigest()
                   for f in ("SP500.csv", "VIXCLS.csv", "DTB3.csv")},
        "window": {"from": first, "to": last, "sessions": len(idx)},
        "vix_ratio": VIX_RATIO,
        "oos": oos,
        "bootstrap_after_tax_F5_minus_V1": boot,
        "ship_conditions": {"conditions": conds, "passes": all(conds.values())},
        "falls": fall_table(rdays, px_after, series, wss),
        "path_2026": path(rdays, days, r_ext, w_ext, v_ext),
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    res = main(*sys.argv[1:5])
    print(json.dumps({"ship": res["ship_conditions"], "boot": res["bootstrap_after_tax_F5_minus_V1"]}, indent=1))
