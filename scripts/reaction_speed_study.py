#!/usr/bin/env python3
"""
reaction_speed_study.py — how fast should the volatility-managed floor cut, and
when should it stay in? (pre-registered 2026-12-15; research/reaction_speed_study_2026-12-15.md)

Owner's question (2026-12-15): "it didn't seem like it reacted very fast ... how do
you know how fast to react, versus staying in?"

Compares the LIVE floor rule (V1: E* = min(1.5, 0.16 / sigma_20), band 0.10) with
four alternatives fixed in the pre-registration, all with the same target, cap,
band, costs and financing:
  F1  sigma = EWMA of squared returns, lambda 0.94 (RiskMetrics)
  F2  E* = min(rule(sigma_20), rule(EWMA half-life 5)): cut fast, add back slow
  F3  V1 x 0.5 while SPY closes below its 200-day average
  F4  V1 capped at 0.5 once the strategy's own wealth is 10% under its high,
      until it is back within 5% of that high ("walk away")
and buy-and-hold SPY (B0).

Timing (identical to scripts/floor_study.py run_v1): r[i] is the return INTO
rdays[i]; the exposure held over r[i] is decided from r[0..i-1] (closes up to
rdays[i-1]) and, for F4, the strategy's wealth through r[i-1]. Nothing reads r[i]
or later. test_reaction_speed_study.py pins this.

Usage: python3 scripts/reaction_speed_study.py <dir with h_SPY.json, h_IRX.json> <out.json> [last_day]
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floor_study import (COST_BP, TRADING_DAYS, V1_BAND, V1_CAP, V1_TARGET, V1_WIN,  # noqa: E402
                         daily_rf, lever_ret, load, metrics, returns)

F1_LAMBDA = 0.94
F2_HALFLIFE = 5.0
F2_LAMBDA = 0.5 ** (1.0 / F2_HALFLIFE)
F3_SMA, F3_MULT = 200, 0.5
F4_TRIGGER, F4_RELEASE, F4_CAP = -0.10, -0.05, 0.5
CUT_LEVEL = 0.75                          # a "cut" = exposure falls below this
TAX_ST, TAX_LT = 0.408, 0.238             # federal top + NIIT; state ignored
FALL_MIN = -0.10                          # SPY falls tabled: 10% or more, close to close
OOS_FROM = "2016-01-01"
IS_TO = "2015-12-31"
BOOT_BLOCK, BOOT_N, BOOT_ALPHA = 21, 2000, 0.05 / 4
DESIGNS = ("V1_live", "F1_ewma94", "F2_cut_fast_add_slow", "F3_trend200", "F4_walk_away")


# ── volatility estimates, each from returns strictly before index i ──────────
def sample_sigma(r: Sequence[float], i: int, win: int = V1_WIN) -> Optional[float]:
    if i < win:
        return None
    w = r[i - win:i]
    mu = sum(w) / win
    return math.sqrt(sum((x - mu) ** 2 for x in w) / (win - 1)) * math.sqrt(TRADING_DAYS)


def ewma_sigmas(r: Sequence[float], lam: float, seed_win: int = V1_WIN) -> List[Optional[float]]:
    """out[i] = annualised EWMA sigma from r[0..i-1]; seeded with the first seed_win returns' mean square."""
    out: List[Optional[float]] = [None] * (len(r) + 1)
    if len(r) < seed_win:
        return out
    var = sum(x * x for x in r[:seed_win]) / seed_win
    out[seed_win] = math.sqrt(var * TRADING_DAYS)
    for i in range(seed_win, len(r)):
        var = lam * var + (1.0 - lam) * r[i] * r[i]
        out[i + 1] = math.sqrt(var * TRADING_DAYS)
    return out


def rule(sigma: Optional[float]) -> float:
    if sigma is None:
        return 1.0
    return V1_CAP if sigma <= 0 else min(V1_CAP, V1_TARGET / sigma)


# ── one simulator; a design is a function giving the rule target at i ───────
def simulate(r: Sequence[float], rf: Sequence[float], target_at: Callable[[int, float], float],
             band: float = V1_BAND) -> Tuple[List[float], List[float]]:
    """target_at(i, own_drawdown_through_i_minus_1) -> exposure target held over r[i]."""
    out, ws = [], []
    held, wealth, peak = 1.0, 1.0, 1.0
    for i in range(len(r)):
        target = target_at(i, wealth / peak - 1.0)
        cost = 0.0
        if abs(target - held) > band:
            cost = abs(target - held) * COST_BP / 1e4
            held = target
        day = lever_ret(held, r[i], rf[i]) - cost
        out.append(day)
        ws.append(held)
        wealth *= 1.0 + day
        peak = max(peak, wealth)
    return out, ws


def design_targets(px: Sequence[float], r: Sequence[float]) -> Dict[str, Callable[[int, float], float]]:
    s94 = ewma_sigmas(r, F1_LAMBDA)
    sfast = ewma_sigmas(r, F2_LAMBDA)

    def v1(i, _dd):
        return rule(sample_sigma(r, i))

    def f1(i, _dd):
        return rule(s94[i]) if s94[i] is not None else 1.0

    def f2(i, _dd):
        slow = rule(sample_sigma(r, i))
        return min(slow, rule(sfast[i])) if sfast[i] is not None else slow

    def f3(i, _dd):
        base = v1(i, _dd)
        # decision at close px[i] (= close of rdays[i-1]); SMA over px[i-199..i]
        if i + 1 >= F3_SMA:
            sma = sum(px[i + 1 - F3_SMA:i + 1]) / F3_SMA
            if px[i] < sma:
                return base * F3_MULT
        return base

    state = {"capped": False}

    def f4(i, dd):
        if i == 0:
            state["capped"] = False
        if dd <= F4_TRIGGER:
            state["capped"] = True
        elif dd >= F4_RELEASE:
            state["capped"] = False
        base = v1(i, dd)
        return min(base, F4_CAP) if state["capped"] else base

    return {"V1_live": v1, "F1_ewma94": f1, "F2_cut_fast_add_slow": f2, "F3_trend200": f3, "F4_walk_away": f4}


# ── taxes: FIFO lots on the exposure, paid each 31 Dec ───────────────────────
def after_tax(rdays: Sequence[str], r: Sequence[float], rets: Sequence[float], ws: Sequence[float],
              lot_method: str = "fifo") -> Dict[str, float]:
    """Wealth path after tax. Units of the SPY total-return index are bought and
    sold FIFO whenever the held exposure changes (the band trades); the daily
    drift between trades is not taxed (the simulation's daily-constant exposure
    is an approximation the floor study also makes). Net yearly gains are taxed
    at TAX_ST (held < 365 days) or TAX_LT; a net loss carries forward.
    lot_method "fifo" (the pre-registered reading) or "hifo" (highest cost first,
    a post-hoc sensitivity: what a tax-aware seller would do)."""
    from datetime import date
    P, W = 1.0, 1.0
    lots: List[List] = []                      # [units, price, day]
    carry_st = carry_lt = 0.0
    yr_st = yr_lt = 0.0
    taxes_paid = 0.0
    prev_w = None
    for i in range(len(r)):
        day = rdays[i]
        w = ws[i]
        if prev_w is None or w != prev_w:          # trade at the start of day i, at price P
            target_units = w * W / P
            units = sum(l[0] for l in lots)
            if target_units > units:
                lots.append([target_units - units, P, day])
            else:
                sell = units - target_units
                d1 = date.fromisoformat(day)
                if lot_method == "hifo":
                    lots.sort(key=lambda l: -l[1])
                while sell > 1e-12 and lots:
                    lot = lots[0]
                    q = min(sell, lot[0])
                    g = q * (P - lot[1])
                    if (d1 - date.fromisoformat(lot[2])).days >= 365:
                        yr_lt += g
                    else:
                        yr_st += g
                    lot[0] -= q
                    sell -= q
                    if lot[0] <= 1e-12:
                        lots.pop(0)
            prev_w = w
        P *= 1.0 + r[i]
        W *= 1.0 + rets[i]
        year_end = i + 1 == len(r) or rdays[i + 1][:4] != day[:4]
        if year_end:
            st, lt = yr_st + carry_st, yr_lt + carry_lt
            # netting: a loss in one bucket offsets the other
            if st < 0 < lt:
                lt, st = lt + st, 0.0
            elif lt < 0 < st:
                st, lt = st + lt, 0.0
            tax = max(0.0, st) * TAX_ST + max(0.0, lt) * TAX_LT
            carry_st, carry_lt = min(0.0, st), min(0.0, lt)
            W -= tax
            taxes_paid += tax
            yr_st = yr_lt = 0.0
    unreal = sum(l[0] * (P - l[1]) for l in lots)
    years = len(r) / TRADING_DAYS
    liq = W - max(0.0, unreal + carry_lt + carry_st) * TAX_LT
    return {
        "wealth_after_tax": round(W, 4),
        "log_growth_after_tax_pct": round(math.log(W) / years * 100, 2) if W > 0 else None,
        "log_growth_after_tax_liquidated_pct": round(math.log(liq) / years * 100, 2) if liq > 0 else None,
        "taxes_paid_over_final_wealth_pct": round(taxes_paid / W * 100, 1) if W > 0 else None,
    }


def after_tax_daily(rdays, r, rets, ws) -> List[float]:
    """Daily returns with each year's tax charged on its last session (for the bootstrap)."""
    from datetime import date  # noqa: F401
    out = list(rets)
    # reuse after_tax year by year: cheap enough to recompute tax deltas by year
    by_year: Dict[str, List[int]] = {}
    for i, d in enumerate(rdays):
        by_year.setdefault(d[:4], []).append(i)
    W_pre, W_post = 1.0, 1.0
    cum_pre = []
    for x in rets:
        W_pre *= 1.0 + x
        cum_pre.append(W_pre)
    # wealth after tax at each year end, from the full simulation truncated there
    for y, idx in by_year.items():
        last = idx[-1]
        res = after_tax(rdays[:last + 1], r[:last + 1], rets[:last + 1], ws[:last + 1])
        W_post_y = res["wealth_after_tax"]
        # the ratio of after-tax to pre-tax wealth changes only at year ends
        ratio_now = W_post_y / cum_pre[last]
        ratio_prev = W_post / (cum_pre[idx[0] - 1] if idx[0] > 0 else 1.0)
        out[last] = (1.0 + rets[last]) * ratio_now / ratio_prev - 1.0
        W_post = W_post_y
    return out


def ulcer(rets: Sequence[float]) -> float:
    w, pk, s = 1.0, 1.0, 0.0
    for x in rets:
        w *= 1.0 + x
        pk = max(pk, w)
        s += (100 * (w / pk - 1.0)) ** 2
    return round(math.sqrt(s / len(rets)), 2) if rets else 0.0


def whipsaw(rdays, px_after, ws) -> Dict:
    """Cut episodes: exposure goes from >= CUT_LEVEL to < CUT_LEVEL; restored when back >= CUT_LEVEL.
    px_after[i] = SPY index at the close of rdays[i]. The trade happens at the close before r[i]."""
    eps, open_i = [], None
    for i in range(1, len(ws)):
        if open_i is None and ws[i - 1] >= CUT_LEVEL > ws[i]:
            open_i = i
        elif open_i is not None and ws[i] >= CUT_LEVEL:
            p0 = px_after[open_i - 1]          # close at which it cut
            p1 = px_after[i - 1]               # close at which it restored
            eps.append({"cut": rdays[open_i - 1], "restored": rdays[i - 1], "spy_move_pct": round((p1 / p0 - 1) * 100, 2),
                        "sessions": i - open_i})
            open_i = None
    false = [e for e in eps if e["spy_move_pct"] > 0]
    return {"episodes": len(eps), "false_exits": len(false),
            "false_exit_share_pct": round(100 * len(false) / len(eps), 1) if eps else None,
            "median_false_exit_cost_pct": round(sorted(e["spy_move_pct"] for e in false)[len(false) // 2], 2) if false else None,
            "open_at_end": open_i is not None}


def falls(rdays, px_after, min_dd=FALL_MIN) -> List[Tuple[int, int]]:
    """(peak index, trough index) for each SPY fall >= |min_dd| close to close; a new high ends a fall."""
    out, pk_i, tr_i, in_fall = [], 0, 0, False
    for i in range(len(px_after)):
        if px_after[i] >= px_after[pk_i]:
            if in_fall:
                out.append((pk_i, tr_i))
            pk_i, tr_i, in_fall = i, i, False
        else:
            if px_after[i] < px_after[tr_i] or tr_i < pk_i:
                tr_i = i
            if px_after[tr_i] / px_after[pk_i] - 1.0 <= min_dd:
                in_fall = True
    if in_fall:
        out.append((pk_i, tr_i))
    return out


def fall_table(rdays, px_after, series, wss) -> List[Dict]:
    rows = []
    for pk, tr in falls(rdays, px_after):
        row = {"peak": rdays[pk], "trough": rdays[tr], "spy_pct": round((px_after[tr] / px_after[pk] - 1) * 100, 1),
               "sessions": tr - pk, "designs": {}}
        for name, rets in series.items():
            w = 1.0
            for x in rets[pk + 1:tr + 1]:
                w *= 1.0 + x
            d = {"peak_to_trough_pct": round((w - 1) * 100, 1)}
            if name in wss:
                ws = wss[name]
                d["exposure_at_peak"] = round(ws[pk + 1], 2) if pk + 1 < len(ws) else None
                lag = next((j - pk - 1 for j in range(pk + 1, min(tr + 1, len(ws))) if ws[j] < CUT_LEVEL), None)
                d["sessions_to_first_cut"] = lag
                d["spy_pct_at_first_cut"] = (round((px_after[pk + lag] / px_after[pk] - 1) * 100, 1)
                                             if lag is not None else None)
                d["exposure_at_trough"] = round(ws[tr], 2)
            row["designs"][name] = d
        rows.append(row)
    return rows


def block_bootstrap_diff(a: Sequence[float], b: Sequence[float], block=BOOT_BLOCK, n=BOOT_N, seed=7) -> Dict:
    """Annualised log-growth difference a - b and its one-sided lower tail."""
    la = [math.log1p(x) - math.log1p(y) for x, y in zip(a, b)]
    T = len(la)
    obs = sum(la) / T * TRADING_DAYS
    rng = random.Random(seed)
    nb = T // block
    sims = []
    for _ in range(n):
        s = 0.0
        for _b in range(nb):
            j = rng.randrange(0, T - block)
            s += sum(la[j:j + block])
        sims.append(s / (nb * block) * TRADING_DAYS)
    sims.sort()
    # one-sided p that the true difference is >= 0 given obs < 0: share of resamples >= 0 (centred test)
    centred = sorted(x - obs for x in sims)
    p_neg = sum(1 for x in centred if x <= obs) / n          # P(diff <= obs | true diff 0)
    p_pos = sum(1 for x in centred if x >= obs) / n
    return {"diff_pp_per_yr": round(obs * 100, 2),
            "ci_95_pp": [round(sims[int(0.025 * n)] * 100, 2), round(sims[int(0.975 * n)] * 100, 2)],
            "p_one_sided_worse": round(p_neg, 4), "p_one_sided_better": round(p_pos, 4)}


def window(rdays, lo, hi):
    return [i for i, d in enumerate(rdays) if lo <= d <= hi]


def evaluate(rdays, r, rf, series, wss, lo, hi) -> Dict:
    idx = window(rdays, lo, hi)
    sub_d = [rdays[i] for i in idx]
    sub_r = [r[i] for i in idx]
    sub_rf = [rf[i] for i in idx]
    out = {}
    for name, rets in series.items():
        s = [rets[i] for i in idx]
        m = metrics(s, sub_rf)
        m["ulcer"] = ulcer(s)
        ws = [wss[name][i] for i in idx] if name in wss else [1.0] * len(idx)
        m.update(after_tax(sub_d, sub_r, s, ws))
        if name in wss:
            m["mean_exposure"] = round(sum(ws) / len(ws), 3)
            m["trades_per_year"] = round(sum(1 for k in range(1, len(ws)) if ws[k] != ws[k - 1]) / (len(ws) / TRADING_DAYS), 1)
            px_after, p = [], 1.0
            for x in sub_r:
                p *= 1.0 + x
                px_after.append(p)
            m["whipsaw"] = whipsaw(sub_d, px_after, ws)
        out[name] = m
    return out


def ship_check(is_m, oos_m, boots) -> Dict:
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
        res[name] = {"conditions": conds, "passes": all(conds.values())}
    return res


def path_2026(rdays, r, wss, lo="2026-09-01") -> List[Dict]:
    s94 = ewma_sigmas(r, F1_LAMBDA)
    rows, p = [], 1.0
    pxs = []
    for x in r:
        p *= 1.0 + x
        pxs.append(p)
    for i, d in enumerate(rdays):
        if d < lo:
            continue
        # exposure DECIDED at this close = held over r[i+1]
        j = i + 1
        row = {"close": d, "spy_index": round(pxs[i], 4), "sigma20_pct": round(sample_sigma(r, j) * 100, 1),
               "ewma94_pct": round(s94[j] * 100, 1) if s94[j] else None}
        for name, ws in wss.items():
            row[name] = round(ws[j], 3) if j < len(ws) else None
        rows.append(row)
    return rows


def main(src: str, out_path: str, last_day: str = "2026-12-15") -> None:
    spy = load(f"{src}/h_SPY.json")
    irx = load(f"{src}/h_IRX.json", adjusted=False)
    days = sorted(d for d in spy if d <= last_day)
    px = [spy[d] for d in days]
    r = returns(px)
    rdays = days[1:]
    rf = daily_rf(irx, rdays)
    targets = design_targets(px, r)
    series, wss = {"B0_SPY": list(r)}, {}
    for name in DESIGNS:
        rets, ws = simulate(r, rf, targets[name])
        series[name], wss[name] = rets, ws
    # forward-looking exposure for the path table: one more decision after the last close
    px_after = []
    p = 1.0
    for x in r:
        p *= 1.0 + x
        px_after.append(p)

    first = rdays[V1_WIN]
    is_m = evaluate(rdays, r, rf, series, wss, first, IS_TO)
    oos_m = evaluate(rdays, r, rf, series, wss, OOS_FROM, last_day)
    full_m = evaluate(rdays, r, rf, series, wss, first, last_day)
    oos_idx = window(rdays, OOS_FROM, last_day)
    boots = {}
    for name in DESIGNS[1:]:
        a = after_tax_daily([rdays[i] for i in oos_idx], [r[i] for i in oos_idx],
                            [series[name][i] for i in oos_idx], [wss[name][i] for i in oos_idx])
        b = after_tax_daily([rdays[i] for i in oos_idx], [r[i] for i in oos_idx],
                            [series["V1_live"][i] for i in oos_idx], [wss["V1_live"][i] for i in oos_idx])
        boots[name] = block_bootstrap_diff(a, b)
    # the path: exposure decided after each close (one extra decision past the data)
    r_ext = list(r) + [0.0]
    rf_ext = list(rf) + [rf[-1]]
    t_ext = design_targets(px + [px[-1]], r_ext)
    w_ext = {name: simulate(r_ext, rf_ext, t_ext[name])[1] for name in DESIGNS}
    # POST-HOC SENSITIVITIES (reported, not used to choose; see the .md):
    # (1) highest-cost-first lots; (2) the live rule's band width.
    sens = {"hifo_after_tax": {}, "band_sweep_V1": {}}
    for lo, hi, label in ((OOS_FROM, last_day, "oos"), (first, last_day, "full")):
        idx = window(rdays, lo, hi)
        sd_, sr_ = [rdays[i] for i in idx], [r[i] for i in idx]
        for name in DESIGNS:
            res = after_tax(sd_, sr_, [series[name][i] for i in idx], [wss[name][i] for i in idx], "hifo")
            sens["hifo_after_tax"].setdefault(name, {})[label] = res
    for band in (0.05, 0.10, 0.20, 0.30):
        rets, ws = simulate(r, rf, targets["V1_live"], band=band)
        row = {}
        for lo, hi, label in ((first, IS_TO, "is"), (OOS_FROM, last_day, "oos")):
            idx = window(rdays, lo, hi)
            sd_, sr_, s_, w_ = [rdays[i] for i in idx], [r[i] for i in idx], [rets[i] for i in idx], [ws[i] for i in idx]
            m = metrics(s_, [rf[i] for i in idx])
            m.update(after_tax(sd_, sr_, s_, w_))
            m["hifo"] = after_tax(sd_, sr_, s_, w_, "hifo")["log_growth_after_tax_pct"]
            m["trades_per_year"] = round(sum(1 for k in range(1, len(w_)) if w_[k] != w_[k - 1]) / (len(w_) / TRADING_DAYS), 1)
            row[label] = m
        sens["band_sweep_V1"][str(band)] = row
    out = {
        "post_hoc_sensitivities": sens,
        "what": "reaction speed of the volatility-managed floor vs four pre-registered alternatives",
        "preregistration": "research/reaction_speed_study_2026-12-15.md",
        "script": "scripts/reaction_speed_study.py",
        "inputs": {f: {"sha256": hashlib.sha256(open(f"{src}/{f}", "rb").read()).hexdigest()} for f in ("h_SPY.json", "h_IRX.json")},
        "window": {"first_decision": first, "last": last_day, "sessions": len(r), "oos_from": OOS_FROM, "is_to": IS_TO},
        "params": {"target": V1_TARGET, "cap": V1_CAP, "band": V1_BAND, "win": V1_WIN, "f1_lambda": F1_LAMBDA,
                   "f2_lambda": round(F2_LAMBDA, 4), "f3_sma": F3_SMA, "f3_mult": F3_MULT,
                   "f4": [F4_TRIGGER, F4_RELEASE, F4_CAP], "tax": [TAX_ST, TAX_LT], "cut_level": CUT_LEVEL},
        "in_sample_1993_2015": is_m,
        "out_of_sample_2016_2026": oos_m,
        "full": full_m,
        "bootstrap_oos_after_tax_vs_V1": boots,
        "ship_rule": ship_check(is_m, oos_m, boots),
        "falls": fall_table(rdays, px_after, series, wss),
        "path_2026": path_2026(rdays, r_ext, w_ext),
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["ship_rule"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4]))
