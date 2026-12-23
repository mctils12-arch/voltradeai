#!/usr/bin/env python3
"""
floor_tax_band_study.py — does a sell band that waits before realizing a
short-term gain close part of the floor's after-tax gap to SPY, without giving
back its drawdown control? (pre-registered 2026-12-22;
research/floor_tax_band_study_2026-12-22.md; open question rs6)

Designs (fixed in the pre-registration):
  V1_live     the live floor: E* = min(1.5, 0.16 / sigma_20), band 0.10
  T1_defer25  band 0.10, but a cut whose sale would realize a positive
              short-term gain on the lots it sells needs |E* - held| > 0.25
  T2_defer40  the same with 0.40
and buy-and-hold SPY (B0).

The decision needs the lots the account holds, so the simulator carries a
DecisionBook that replicates reaction_speed_study.after_tax line for line and
starts fresh at each measured window's first session (as the measurement does).
Everything measured (metrics, after-tax, bootstrap, falls, whipsaw) is imported
unchanged from reaction_speed_study.py. Timing: the exposure held over r[i] is
decided from r[0..i-1] and the book's state before r[i]; nothing reads r[i] or
later. test_floor_tax_band_study.py pins both.

This script measures; it changes nothing live.

Usage: python3 scripts/floor_tax_band_study.py <dir with h_SPY.json, h_IRX.json> <out.json> [last_day]
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import date
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floor_study import COST_BP, V1_BAND, V1_TARGET, V1_WIN, daily_rf, lever_ret, load, returns  # noqa: E402
import reaction_speed_study as rs  # noqa: E402

SELL_BANDS = {"V1_live": V1_BAND, "T1_defer25": 0.25, "T2_defer40": 0.40}
DESIGNS = tuple(SELL_BANDS)
N_TRIED = 9                       # F1-F5, C125, C100 before; T1, T2 now
BOOT_ALPHA = 0.05 / N_TRIED
LT_DAYS = 365


class DecisionBook:
    """The measurement's lot ledger (rs.after_tax), kept incrementally so a
    decision can ask what a sale would realize. step() must be called once per
    session, in order, with the exposure held over that session."""

    def __init__(self, lot_method: str = "fifo"):
        self.method = lot_method
        self.reset()

    def reset(self) -> None:
        self.P = self.W = 1.0
        self.lots: List[List] = []           # [units, price, day]
        self.carry_st = self.carry_lt = 0.0
        self.yr_st = self.yr_lt = 0.0
        self.taxes_paid = 0.0
        self.prev_w = None

    def _order(self, lots: List[List]) -> List[List]:
        return sorted(lots, key=lambda l: -l[1]) if self.method == "hifo" else lots

    def st_gain_if(self, w_new: float, day: str) -> float:
        """Short-term gain the sale down to exposure w_new would realize today (0 if not a sale)."""
        units = sum(l[0] for l in self.lots)
        sell = units - w_new * self.W / self.P
        if sell <= 1e-12:
            return 0.0
        d1 = date.fromisoformat(day)
        g = 0.0
        for q0, price, d0 in self._order([list(l) for l in self.lots]):
            if sell <= 1e-12:
                break
            q = min(sell, q0)
            if (d1 - date.fromisoformat(d0)).days < LT_DAYS:
                g += q * (self.P - price)
            sell -= q
        return g

    def step(self, day: str, w: float, r_i: float, ret_i: float, year_end: bool) -> None:
        if self.prev_w is None or w != self.prev_w:
            target_units = w * self.W / self.P
            units = sum(l[0] for l in self.lots)
            if target_units > units:
                self.lots.append([target_units - units, self.P, day])
            else:
                sell = units - target_units
                d1 = date.fromisoformat(day)
                if self.method == "hifo":
                    self.lots.sort(key=lambda l: -l[1])
                while sell > 1e-12 and self.lots:
                    lot = self.lots[0]
                    q = min(sell, lot[0])
                    g = q * (self.P - lot[1])
                    if (d1 - date.fromisoformat(lot[2])).days >= LT_DAYS:
                        self.yr_lt += g
                    else:
                        self.yr_st += g
                    lot[0] -= q
                    sell -= q
                    if lot[0] <= 1e-12:
                        self.lots.pop(0)
            self.prev_w = w
        self.P *= 1.0 + r_i
        self.W *= 1.0 + ret_i
        if year_end:
            st, lt = self.yr_st + self.carry_st, self.yr_lt + self.carry_lt
            if st < 0 < lt:
                lt, st = lt + st, 0.0
            elif lt < 0 < st:
                st, lt = st + lt, 0.0
            tax = max(0.0, st) * rs.TAX_ST + max(0.0, lt) * rs.TAX_LT
            self.carry_st, self.carry_lt = min(0.0, st), min(0.0, lt)
            self.W -= tax
            self.taxes_paid += tax
            self.yr_st = self.yr_lt = 0.0


def simulate_tax_band(rdays: Sequence[str], r: Sequence[float], rf: Sequence[float],
                      target_at: Callable[[int, float], float], sell_band: float,
                      resets: Iterable[int] = (0,), band: float = V1_BAND,
                      lot_method: str = "fifo") -> Tuple[List[float], List[float]]:
    """rs.simulate with one change: a cut that would realize a positive
    short-term gain (per the decision book) needs held - target > sell_band.
    With sell_band == band it is rs.simulate exactly."""
    resets = set(resets)
    book = DecisionBook(lot_method)
    out, ws = [], []
    held, wealth, peak = 1.0, 1.0, 1.0
    for i in range(len(r)):
        if i in resets:
            book.reset()
        target = target_at(i, wealth / peak - 1.0)
        need = band
        if target < held and sell_band != band and book.st_gain_if(target, rdays[i]) > 0:
            need = sell_band
        cost = 0.0
        if abs(target - held) > need:
            cost = abs(target - held) * COST_BP / 1e4
            held = target
        day = lever_ret(held, r[i], rf[i]) - cost
        out.append(day)
        ws.append(held)
        wealth *= 1.0 + day
        peak = max(peak, wealth)
        year_end = i + 1 == len(r) or rdays[i + 1][:4] != rdays[i][:4]
        book.step(rdays[i], held, r[i], day, year_end)
    return out, ws


def reading(is_m, oos_m, boots) -> Dict:
    v_is, v_oos = is_m["V1_live"], oos_m["V1_live"]
    res = {}
    for name in DESIGNS[1:]:
        o, i = oos_m[name], is_m[name]
        conds = {
            "oos_after_tax_growth_0.5pp_better": o["log_growth_after_tax_pct"] - v_oos["log_growth_after_tax_pct"] >= 0.5,
            "oos_maxdd_within_1pp": o["max_dd_pct"] - v_oos["max_dd_pct"] >= -1.0,
            "oos_sharpe_within_0.02": o["sharpe"] - v_oos["sharpe"] >= -0.02,
            "is_after_tax_growth_not_worse": i["log_growth_after_tax_pct"] >= v_is["log_growth_after_tax_pct"],
            "is_maxdd_within_1pp": i["max_dd_pct"] - v_is["max_dd_pct"] >= -1.0,
            "oos_after_tax_significantly_better": boots[name]["p_one_sided_better"] < BOOT_ALPHA,
        }
        trade = {
            "oos_after_tax_gain_pp_yr": round(o["log_growth_after_tax_pct"] - v_oos["log_growth_after_tax_pct"], 2),
            "oos_maxdd_change_pp": round(o["max_dd_pct"] - v_oos["max_dd_pct"], 2),
            "oos_pretax_cagr_change_pp_yr": round(o["cagr_pct"] - v_oos["cagr_pct"], 2),
            "is_after_tax_gain_pp_yr": round(i["log_growth_after_tax_pct"] - v_is["log_growth_after_tax_pct"], 2),
            "is_maxdd_change_pp": round(i["max_dd_pct"] - v_is["max_dd_pct"], 2),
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
    first, last = rdays[V1_WIN], rdays[-1]
    is_start = rs.window(rdays, first, rs.IS_TO)[0]
    oos_start = rs.window(rdays, rs.OOS_FROM, last)[0]
    resets = (0, is_start, oos_start)
    v1 = lambda i, _dd: rs.rule(rs.sample_sigma(r, i))  # noqa: E731

    def run(lot_method: str):
        series, wss = {"B0_SPY": list(r)}, {}
        for name, sb in SELL_BANDS.items():
            series[name], wss[name] = simulate_tax_band(rdays, r, rf, v1, sb, resets, lot_method=lot_method)
        return series, wss

    series, wss = run("fifo")
    is_m = rs.evaluate(rdays, r, rf, series, wss, first, rs.IS_TO)
    oos_m = rs.evaluate(rdays, r, rf, series, wss, rs.OOS_FROM, last)
    oos_idx = rs.window(rdays, rs.OOS_FROM, last)
    sub = lambda xs: [xs[i] for i in oos_idx]  # noqa: E731
    base = rs.after_tax_daily(sub(rdays), sub(r), sub(series["V1_live"]), sub(wss["V1_live"]))
    boots = {name: rs.block_bootstrap_diff(
        rs.after_tax_daily(sub(rdays), sub(r), sub(series[name]), sub(wss[name])), base)
        for name in DESIGNS[1:]}
    # how often the wider band held a cut back, and for how long, out of sample
    deferrals = {}
    for name in DESIGNS[1:]:
        diff = [i for i in oos_idx if wss[name][i] > wss["V1_live"][i] + 1e-9]
        gap = [wss[name][i] - wss["V1_live"][i] for i in oos_idx]
        deferrals[name] = {"sessions_above_live_pct": round(100 * len(diff) / len(oos_idx), 1),
                           "mean_excess_exposure_when_above": round(sum(g for g in gap if g > 1e-9) / max(1, len(diff)), 3),
                           "max_excess_exposure": round(max(gap), 3)}
    px_after, p = [], 1.0
    for x in r:
        p *= 1.0 + x
        px_after.append(p)
    legs = {}
    for label, lo, hi in (("fall_1006_1215", "2026-10-06", "2026-12-15"), ("rebound_1215_last", "2026-12-15", last)):
        idx = [i for i, d in enumerate(rdays) if lo < d <= hi]
        legs[label] = {}
        for name, rets in series.items():
            w = 1.0
            for i in idx:
                w *= 1.0 + rets[i]
            legs[label][name] = round((w - 1) * 100, 2)
    path = [{"close": rdays[i], **{n: round(wss[n][i], 3) for n in DESIGNS}}
            for i in range(len(rdays)) if rdays[i] >= "2026-09-01"]
    # POST-HOC (not used to read): decision book AND measurement highest-cost-first
    h_series, h_wss = run("hifo")
    hifo = {}
    for lo, hi, label in ((first, rs.IS_TO, "is"), (rs.OOS_FROM, last, "oos")):
        idx = rs.window(rdays, lo, hi)
        for name in ("B0_SPY",) + DESIGNS:
            ws = [h_wss[name][i] for i in idx] if name in h_wss else [1.0] * len(idx)
            res = rs.after_tax([rdays[i] for i in idx], [r[i] for i in idx], [h_series[name][i] for i in idx], ws, "hifo")
            res["max_dd_pct"] = rs.metrics([h_series[name][i] for i in idx], [rf[i] for i in idx])["max_dd_pct"]
            hifo.setdefault(name, {})[label] = res
    out = {
        "what": "a wider sell band for cuts that would realize a short-term gain, on the volatility-managed floor",
        "preregistration": "research/floor_tax_band_study_2026-12-22.md",
        "script": "scripts/floor_tax_band_study.py",
        "inputs": {f: {"sha256": hashlib.sha256(open(f"{src}/{f}", "rb").read()).hexdigest()} for f in ("h_SPY.json", "h_IRX.json")},
        "window": {"first_decision": first, "last": last, "sessions": len(r), "oos_from": rs.OOS_FROM, "is_to": rs.IS_TO},
        "params": {"target": V1_TARGET, "band": V1_BAND, "sell_bands": SELL_BANDS, "win": V1_WIN,
                   "tax": [rs.TAX_ST, rs.TAX_LT], "n_tried": N_TRIED, "boot_alpha": round(BOOT_ALPHA, 5)},
        "in_sample_1993_2015": is_m,
        "out_of_sample_2016_2026": oos_m,
        "bootstrap_oos_after_tax_vs_V1": boots,
        "reading": reading(is_m, oos_m, boots),
        "deferrals_oos": deferrals,
        "this_selloff": legs,
        "falls": rs.fall_table(rdays, px_after, series, wss),
        "path_2026": path,
        "post_hoc_hifo_decided_and_measured": hifo,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"reading": out["reading"], "deferrals_oos": deferrals, "this_selloff": legs}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4]))
