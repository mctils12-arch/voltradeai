#!/usr/bin/env python3
"""
small_stock_direction.py — ROOT VALIDATION LADDER gate 2 (SIGNAL): does anything
known at decision time predict up or down on US SMALL stocks, delisted names
included, better than the base rate, and does it survive costs?

PRE-REGISTERED in research/small_stock_direction_prereg_2026-12-29.md, committed
before this file existed. Universes, signals, models, the 33 tests, the periods
and both pass marks are that document's; test_small_stock_direction.py pins the
constants to it. No trading is involved and no trade path reads the output.

Runs ONCE, on the server at night (server/smallStockStudy.ts), because the 2016+
delisting-inclusive price panel (price_panel.py) exists only there. A run whose
inputs are not fit (no names, too few stocks, no delisted ones) stops before any
statistic and is tried again another night. OUTPUT: DATA_DIR/small_stock_direction/latest.json, derived
statistics only: no ticker and no price (Alpaca data licence).

CLI: python3 small_stock_direction.py --run [--panel-root DIR] [--out-dir DIR]
       [--names FILE] [--max-rss-mb N] [--nice N] [--code-version V]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import price_panel as pp
from walkforward import _write_atomic, cost_per_side, delisting_return, raw_share_volume

SCHEMA = "small_stock_direction/v1"
PREREG = "research/small_stock_direction_prereg_2026-12-29.md"

# ── the registration, as constants ──────────────────────────────────────────
SMALL_MIN_PRICE, SMALL_MIN_ADV, SMALL_MAX_ADV = 1.0, 0.5e6, 20e6
MOVER_MIN_PRICE, MOVER_MIN_MOVE, MOVER_MIN_SHARES = 5.0, 0.05, 500_000
MIN_BARS, MIN_DAILY_VOL = 80, 0.01
SEL_YEARS, HOLDOUT_FROM = (2018, 2021), "2022-01-01"
EMBARGO_SESSIONS = 10
MAX_TRAIN = 500_000
N_TESTS = 33
BAR = 0.05 / N_TESTS
BLOCK, RESAMPLES, SEED = 20, 10_000, 7
TOP_SHARE, TOP_MIN = 0.05, 5
SPREAD_DAYS = 60
TREES = {"objective": "binary", "num_leaves": 15, "learning_rate": 0.05, "min_data_in_leaf": 2000, "seed": SEED,
         "deterministic": True, "force_row_wise": True, "num_threads": 1, "verbose": -1}
TREE_ROUNDS = 150
# inputs that would make the answer about something else: no statistic is taken
MAX_UNKNOWN_NAMES, MIN_NAMES_A_DAY, MIN_DELISTED = 0.25, 100, 200

SIGNALS = ("F1", "F2", "F3", "F4", "F5", "F6", "F7")
TRAITS = ("price", "vol", "adv")
COLS = SIGNALS + ("G",) + TRAITS
TARGETS = ("D1", "D2", "W5")
ALL = SIGNALS + TRAITS


def registered_tests() -> List[dict]:
    """The 33 tests: {id, universe, target, cols, model, ref}. ref None = the constant up-rate."""
    out: List[dict] = []

    def add(tid, uni, target, cols, model="logit", ref=TRAITS):
        out.append({"id": tid, "universe": uni, "target": target, "cols": tuple(cols), "model": model, "ref": ref})
    for t in TARGETS:
        add(f"T0-{t}", "S", t, TRAITS, ref=None)
    for k, f in enumerate(SIGNALS, 1):
        for t in ("D1", "D2"):
            add(f"T{k}-{t}", "S", t, (f,) + TRAITS)
    add("T8-D2", "S", "D2", ("G",) + TRAITS)
    for f in ("F1", "F2", "F4"):
        add(f"T9-{f}-W5", "S", "W5", (f,) + TRAITS)
    for tid, model in (("T10", "logit"), ("T11", "trees")):
        for t in TARGETS:
            add(f"{tid}-{t}", "S", t, ALL + (("G",) if t == "D2" else ()), model)
    for t in ("D1", "D2"):
        gap = ("G",) if t == "D2" else ()
        add(f"T12-traits-{t}", "P", t, TRAITS, ref=None)
        add(f"T12-logit-{t}", "P", t, ALL + gap)
        add(f"T12-trees-{t}", "P", t, ALL + gap, "trees")
    return out


# ── what is not a common stock ──────────────────────────────────────────────
_NOT_STOCK = re.compile(
    r"\b(etf|etn|etp|etfs|fund|funds|proshares|direxion|ishares|spdr|graniteshares|yieldmax|leverage shares|"
    r"warrants?|rights?|units?|preferred|pfd|notes?|debentures?|bonds?|depositary shares? (?:each )?represent\w* .*preferred)\b"
    r"|(?<![\w.])-?\d(?:\.\d+)?x(?!\w)", re.I)


def is_stock_name(name: Optional[str]) -> bool:
    """False for funds, notes, warrants, units, rights and preferreds; an unknown name is kept."""
    return not name or _NOT_STOCK.search(name) is None


def fetch_names() -> Dict[str, str]:
    """{asset id or symbol: name} from Alpaca /v2/assets (active + inactive). One GET each."""
    import requests
    base = os.environ.get("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
    head = {"APCA-API-KEY-ID": os.environ.get("ALPACA_KEY", ""), "APCA-API-SECRET-KEY": os.environ.get("ALPACA_SECRET", "")}
    out: Dict[str, str] = {}
    for status in ("inactive", "active"):
        r = requests.get(f"{base}/v2/assets", params={"status": status, "asset_class": "us_equity"}, headers=head, timeout=60)
        r.raise_for_status()
        for a in r.json():
            if a.get("id"):
                out[str(a["id"])] = str(a.get("name") or "")
    return out


# ── features (every value at bar i uses bars <= i; G and the outcomes are bar i+1..) ─
def _roll(x: np.ndarray, w: int, fn: str) -> np.ndarray:
    """Trailing window statistic over x[i-w+1..i]; NaN until w values exist."""
    out = np.full(len(x), np.nan)
    if len(x) >= w:
        out[w - 1:] = getattr(np.lib.stride_tricks.sliding_window_view(x, w), fn)(axis=1)
    return out


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) > k:
        out[k:] = x[:-k]
    return out


def _lead(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) > k:
        out[:-k] = x[k:]
    return out


def half_spread(s: pp.Series) -> np.ndarray:
    """Half the Abdi-Ranaldo (2017) spread over the last SPREAD_DAYS bars, known at each close; 0 where negative."""
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = (np.log(s.h) + np.log(s.l)) / 2
        c = np.log(s.c)
        prod = np.full(len(c), np.nan)
        prod[1:] = (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
    m = _roll(np.where(np.isfinite(prod), prod, 0.0), SPREAD_DAYS, "mean")
    return np.sqrt(np.maximum(4 * np.where(np.isfinite(m), m, 0.0), 0.0)) / 2


def series_table(s: pp.Series, mkt: Dict[int, float], as_of_day: int) -> Optional[Dict[str, np.ndarray]]:
    """Every column for the bars of one series that are in either universe, or None."""
    n = len(s.c)
    if n < MIN_BARS + 1 or not np.all(s.c > 0):
        return None
    lc = np.log(s.c)
    o = np.where(s.o > 0, s.o, np.nan)
    ret = np.diff(lc, prepend=np.nan)
    sd = _lag(_roll(ret, 20, "std"), 1)                       # the 20 days BEFORE today
    on, intr = np.log(o) - _lag(lc, 1), lc - np.log(o)
    shares = raw_share_volume(s)
    adv = pp.trailing_mean(s.c * s.v.astype(np.float64), 20)
    price = pp.pit_price(s)
    sh20 = _lag(_roll(shares, 20, "mean"), 1)
    hist = np.arange(n) >= MIN_BARS
    good = hist & np.isfinite(sd) & (sd >= MIN_DAILY_VOL) & np.isfinite(ret)
    small = good & (price >= SMALL_MIN_PRICE) & (adv >= SMALL_MIN_ADV) & (adv <= SMALL_MAX_ADV)
    mover = good & (price >= MOVER_MIN_PRICE) & (np.abs(np.expm1(ret)) >= MOVER_MIN_MOVE) & (shares >= MOVER_MIN_SHARES)
    use = small | mover
    if not use.any():
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.clip(ret / sd, -6, 6)
        f2 = np.clip((lc - _lag(lc, 5)) / (sd * math.sqrt(5)), -6, 6)
        f3 = f1 * np.clip(np.log(np.maximum(shares, 1) / np.maximum(sh20, 1)), -2, 3)
        f4 = np.clip(_roll(ret, 20, "max"), 0, 1)
        rng = s.h - s.l
        f5 = np.where(rng > 0, 2 * (s.c - s.l) / np.where(rng > 0, rng, 1) - 1, 0.0)
        f6 = np.clip((_roll(np.where(np.isfinite(on), on, 0.0), 20, "mean") - _roll(np.where(np.isfinite(intr), intr, 0.0), 20, "mean")) / sd, -3, 3)
        gap = np.clip((np.log(_lead(o, 1)) - lc) / sd, -6, 6)
    f7 = np.array([mkt.get(int(d), np.nan) for d in s.days])
    # outcomes
    c1, o1, c5 = _lead(lc, 1), np.log(_lead(o, 1)), _lead(lc, 5)
    d1, d2, w5 = np.exp(c1 - lc) - 1, np.exp(c1 - o1) - 1, np.exp(c5 - o1) - 1
    if s.last_day < as_of_day - 7:                             # stopped trading before the panel's end
        dr = delisting_return(s)
        d1[n - 1] = dr
        for k in range(1, 5):                                  # bars whose 5th session never came, but whose next open did
            i = n - 1 - k
            if i >= 0:
                w5[i] = math.exp(lc[n - 1] - o1[i]) * (1 + dr) - 1
    cost = np.maximum(cost_per_side(shares, price), half_spread(s))
    cols = {"F1": f1, "F2": f2, "F3": f3, "F4": f4, "F5": f5, "F6": f6, "F7": f7, "G": gap,
            "price": np.log(np.maximum(price, 0.01)), "vol": np.log(sd), "adv": np.log(np.maximum(adv, 1.0))}
    base = use & np.isfinite(np.column_stack([cols[k] for k in COLS if k != "G"])).all(axis=1)
    if not base.any():
        return None
    out = {k: v[base].astype(np.float32) for k, v in cols.items()}
    out.update({t: v[base].astype(np.float32) for t, v in (("D1", d1), ("D2", d2), ("W5", w5))})
    out["day"], out["cost"] = s.days[base].astype(np.int32), cost[base].astype(np.float32)
    out["S"], out["P"] = small[base], mover[base]
    return out


# ── models and predictions ──────────────────────────────────────────────────
def fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 25) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ridge logistic (Newton) on standardized inputs: (coef with intercept first, mean, sd)."""
    mu, sd = X.mean(0, dtype=np.float64), X.std(0, dtype=np.float64)
    sd = np.where(sd > 0, sd, 1.0)
    A = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.zeros(A.shape[1])
    P = l2 * np.eye(len(w))
    P[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
        step = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + P, A.T @ (p - y) + P @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w, mu, sd


def predict_logit(m, X: np.ndarray) -> np.ndarray:
    w, mu, sd = m
    return 1 / (1 + np.exp(-np.clip(w[0] + ((X - mu) / sd) @ w[1:], -30, 30)))


def fit_predict(model: str, X: np.ndarray, y: np.ndarray, Xt: np.ndarray) -> np.ndarray:
    if model == "trees":
        import lightgbm as lgb
        return lgb.train(TREES, lgb.Dataset(X, label=y, free_raw_data=True), TREE_ROUNDS).predict(Xt, num_threads=1)
    return predict_logit(fit_logit(X, y), Xt)


def block_p(day_num: np.ndarray, day_den: np.ndarray, below: bool, seed: int = SEED) -> Tuple[float, float, float]:
    """(one-sided p, lo, hi) of sum(num)/sum(den) under a moving-block bootstrap of
    whole days: p = the share of resamples on the wrong side of zero (never 0: +1/+1)."""
    n = len(day_num)
    rng = np.random.default_rng(seed)
    blocks = max(1, math.ceil(n / BLOCK))
    starts = max(1, n - BLOCK + 1)
    cn, cd = np.concatenate([[0.0], np.cumsum(day_num)]), np.concatenate([[0.0], np.cumsum(day_den)])
    st = rng.integers(0, starts, size=(RESAMPLES, blocks))
    en = np.minimum(st + BLOCK, n)
    v = (cn[en] - cn[st]).sum(1) / np.maximum((cd[en] - cd[st]).sum(1), 1e-12)
    wrong = (v >= 0) if below else (v <= 0)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float((wrong.sum() + 1) / (RESAMPLES + 1)), float(lo), float(hi)


def money(day: np.ndarray, p: np.ndarray, r: np.ndarray, cost: np.ndarray, seg: np.ndarray, top: bool = True) -> Optional[dict]:
    """Buy each day's TOP_SHARE highest (top=False: short the lowest) at the open, close at the target; equal weight
    within a day, then the mean over days. Net of cost on both sides."""
    keep = seg & np.isfinite(r)
    d, q, x, c = day[keep], p[keep], r[keep].astype(np.float64), cost[keep].astype(np.float64)
    if not len(d):
        return None
    order = np.lexsort((-q if top else q, d))
    d, x, c = d[order], x[order], c[order]
    u, first, cnt = np.unique(d, return_index=True, return_counts=True)
    ok = cnt >= TOP_MIN * 4                                     # a day needs enough names for "the top 5%" to mean something
    u, first, cnt = u[ok], first[ok], cnt[ok]
    if len(u) < 60:
        return None
    k = np.maximum(TOP_MIN, np.floor(cnt * TOP_SHARE).astype(int))
    cx, cc, cu = (np.concatenate([[0.0], np.cumsum(v)]) for v in (x, c, (x > 0).astype(float)))
    sgn = 1.0 if top else -1.0
    gross = sgn * (cx[first + k] - cx[first]) / k
    net = gross - 2 * (cc[first + k] - cc[first]) / k
    every = sgn * (cx[first + cnt] - cx[first]) / cnt
    pv, lo, hi = block_p(net, np.ones(len(net)), below=False)
    return {"days": int(len(u)), "names_a_day": round(float(k.mean()), 1), "gross_pct": round(float(gross.mean()) * 100, 4),
            "net_pct": round(float(net.mean()) * 100, 4), "net_ci_pct": [round(lo * 100, 4), round(hi * 100, 4)], "p": round(pv, 5),
            "round_trip_cost_pct": round(float((2 * (cc[first + k] - cc[first]) / k).mean()) * 100, 4),
            "universe_gross_pct": round(float(every.mean()) * 100, 4), "up_rate": round(float((cu[first + k] - cu[first]).sum() / k.sum()), 4)}


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class MemoryBudgetExceeded(RuntimeError):
    pass


def collect(build_dir: str, names: Dict[str, str], mkt: Dict[int, float], as_of_day: int, max_rss: float) -> Tuple[Dict[str, np.ndarray], dict]:
    chunks: Dict[str, List[np.ndarray]] = {}
    st = {"series": 0, "used": 0, "removed_by_name": 0, "name_unknown": 0, "delisted_used": 0}
    for s in pp.iter_series(build_dir):
        st["series"] += 1
        if "." in s.symbol or len(s.symbol) > 5:
            continue
        name = next((names[a] for a in s.asset_ids if a in names), None)
        if not is_stock_name(name):
            st["removed_by_name"] += 1
            continue
        t = series_table(s, mkt, as_of_day)
        if t is None:
            continue
        st["used"] += 1
        st["name_unknown"] += int(name is None)
        st["delisted_used"] += int(s.last_day < as_of_day - 7)
        for k, v in t.items():
            chunks.setdefault(k, []).append(v)
        if st["series"] % 500 == 0 and rss_mb() > max_rss:
            raise MemoryBudgetExceeded(f"{rss_mb():.0f} MB > {max_rss:.0f} MB while reading the panel")
    rows = {k: np.concatenate(chunks.pop(k)) for k in list(chunks)}
    return rows, st


def market_moves(iwm: pp.Series) -> Dict[int, float]:
    r = np.diff(np.log(iwm.c), prepend=np.nan)
    sd = _lag(_roll(r, 20, "std"), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.clip(r / sd, -6, 6)
    return {int(d): float(v) for d, v in zip(iwm.days, z)}


def year_start(y: int) -> int:
    return pp.day_num(f"{y}-01-01")


def evaluate(rows: Dict[str, np.ndarray], days: np.ndarray, tests: Sequence[dict], max_rss: float = 1e9) -> List[dict]:
    """Every registered test. `days` = the trading calendar (for the embargo)."""
    day = rows["day"]
    last_year = int(pp.day_str(int(day.max()))[:4])
    years = list(range(SEL_YEARS[0], last_year + 1))
    hold = day >= pp.day_num(HOLDOUT_FROM)
    sel = (day >= year_start(SEL_YEARS[0])) & (day < year_start(SEL_YEARS[1] + 1))
    cache: Dict[tuple, np.ndarray] = {}

    def predictions(uni: str, target: str, cols: Optional[tuple], model: str) -> np.ndarray:
        key = (uni, target, cols, model)
        if key in cache:
            return cache[key]
        r = rows[target]
        valid = rows[uni] & np.isfinite(r)
        if cols and "G" in cols:
            valid &= np.isfinite(rows["G"])
        out = np.full(len(day), np.nan, dtype=np.float32)
        for y in years:
            cut = np.searchsorted(days, year_start(y)) - EMBARGO_SESSIONS - (5 if target == "W5" else 1)
            tr = np.flatnonzero(valid & (day < days[max(0, cut)]))
            te = np.flatnonzero(valid & (day >= year_start(y)) & (day < year_start(y + 1)))
            if len(tr) < 5000 or not len(te):
                continue
            step = math.ceil(len(tr) / MAX_TRAIN)
            tr = tr[::step]
            yt = (r[tr] > 0).astype(np.float64)
            if cols is None:
                out[te] = yt.mean()
                continue
            X = np.column_stack([rows[c][tr] for c in cols]).astype(np.float32)
            Xt = np.column_stack([rows[c][te] for c in cols]).astype(np.float32)
            out[te] = fit_predict(model, X, yt, Xt)
        if rss_mb() > max_rss:
            raise MemoryBudgetExceeded(f"{rss_mb():.0f} MB > {max_rss:.0f} MB while fitting")
        if cols is None or cols == TRAITS:
            cache[key] = out
        return out

    res = []
    for t in tests:
        p = predictions(t["universe"], t["target"], t["cols"], t["model"])
        ref = predictions(t["universe"], t["target"], t["ref"], "logit")
        y = (rows[t["target"]] > 0).astype(np.float64)
        ok = np.isfinite(p) & np.isfinite(ref)
        row = {k: (list(v) if isinstance(v, tuple) else v) for k, v in t.items()}
        for name, seg in (("selection", sel), ("holdout", hold)):
            m = ok & seg
            if not m.any():
                row[name] = None
                continue
            dl = (p[m].astype(np.float64) - y[m]) ** 2 - (ref[m].astype(np.float64) - y[m]) ** 2
            u, inv = np.unique(day[m], return_inverse=True)
            num, den = np.bincount(inv, dl), np.bincount(inv).astype(float)
            b_ref = float(((ref[m] - y[m]) ** 2).mean())
            pv, lo, hi = block_p(num, den, below=True)
            row[name] = {"n": int(m.sum()), "days": int(len(u)), "up_rate": round(float(y[m].mean()), 4), "brier_ref": round(b_ref, 6),
                         "d_brier_e4": round(float(dl.mean()) * 1e4, 3), "ci_e4": [round(lo * 1e4, 3), round(hi * 1e4, 3)],
                         "skill_pct": round(-float(dl.mean()) / b_ref * 100, 3), "p": round(pv, 5),
                         "hit_rate": round(float(((p[m] >= 0.5) == (y[m] == 1)).mean()), 4)}
        h, s0 = row["holdout"], row["selection"]
        row["predicts"] = bool(h and s0 and h["d_brier_e4"] < 0 and h["p"] < BAR and s0["d_brier_e4"] < 0)
        # money: bought at the next open, so D1's model is paid the open-to-close move
        pay = rows["W5"] if t["target"] == "W5" else rows["D2"]
        row["money"] = {"selection": money(day, p, pay, rows["cost"], ok & sel), "holdout": money(day, p, pay, rows["cost"], ok & hold),
                        "short_holdout": money(day, p, pay, rows["cost"], ok & hold, top=False)}
        mh, ms = row["money"]["holdout"], row["money"]["selection"]
        row["pays"] = bool(row["predicts"] and mh and ms and mh["net_pct"] > 0 and mh["p"] < BAR and ms["net_pct"] > 0
                           and mh["gross_pct"] > mh["universe_gross_pct"])
        if h:
            m = ok & hold
            yrs = np.array([int(pp.day_str(int(d))[:4]) for d in np.unique(day[m])])
            u, inv = np.unique(day[m], return_inverse=True)
            dl = (p[m].astype(np.float64) - y[m]) ** 2 - (ref[m].astype(np.float64) - y[m]) ** 2
            num, den = np.bincount(inv, dl), np.bincount(inv)
            row["by_year_e4"] = {str(k): round(float(num[yrs == k].sum() / den[yrs == k].sum()) * 1e4, 3) for k in sorted(set(yrs.tolist()))}
        res.append(row)
        print(f"[small_stock] {t['id']} done, {rss_mb():.0f} MB", file=sys.stderr, flush=True)
    return res


def unfit(rows: Dict[str, np.ndarray], st: dict) -> Optional[str]:
    """Why the inputs may not be tested, or None. Counts only: no outcome is read."""
    m = rows["S"] & (rows["day"] >= pp.day_num(HOLDOUT_FROM))
    a_day = m.sum() / max(1, len(np.unique(rows["day"][m])))
    if st["name_unknown"] > MAX_UNKNOWN_NAMES * st["used"]:
        return f"{st['name_unknown']} of {st['used']} series have no name, so funds cannot be told from stocks"
    if st["delisted_used"] < MIN_DELISTED:
        return f"only {st['delisted_used']} delisted series: the panel would leave out the failures"
    if a_day < MIN_NAMES_A_DAY:
        return f"only {a_day:.0f} small stocks a day in the holdout"
    return None


def code_hash() -> str:
    with open(os.path.abspath(__file__), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def verdict(tests: Sequence[dict]) -> Tuple[str, str]:
    signal = [t for t in tests if t["predicts"] and t["ref"]]
    traits = [t for t in tests if t["predicts"] and not t["ref"]]
    pays = [t for t in tests if t["pays"]]
    only_d1 = signal and all(t["target"] == "D1" for t in signal)
    if pays:
        return "PREDICTS_AND_PAYS_PROVISIONAL", f"{len(pays)} of {len(tests)} tests predict and pay after costs: {', '.join(t['id'] for t in pays)}"
    if signal and not only_d1:
        return "PREDICTS_BUT_DOES_NOT_PAY", f"{len(signal)} signal tests predict, none pays after costs"
    if only_d1:
        return "BOUNCE_ONLY", f"{len(signal)} signal tests pass only on close to close, which reads as bid-ask bounce"
    if traits:
        return "TRAITS_ONLY", "no signal predicts; only the kind of stock (price, volatility, size) changes how often it rises"
    return "NOTHING_PREDICTS", f"none of {len(tests)} tests beat the base rate"


def summary(path: str) -> Optional[dict]:
    """The result cut down for the owner's Forecast page (forecast.py daily_report), or None before the run."""
    try:
        with open(path, encoding="utf-8") as fh:
            r = json.load(fh)
        s = r["universes"]["S"]
        rows = [{"id": t["id"], "universe": t["universe"], "target": t["target"], "predicts": t["predicts"], "pays": t["pays"],
                 "skill_pct": (t["holdout"] or {}).get("skill_pct"), "p": (t["holdout"] or {}).get("p"),
                 "selection_skill_pct": (t["selection"] or {}).get("skill_pct"),
                 "gross_pct": (t["money"]["holdout"] or {}).get("gross_pct"), "net_pct": (t["money"]["holdout"] or {}).get("net_pct"),
                 "net_p": (t["money"]["holdout"] or {}).get("p")} for t in r["tests"]]
        return {**{k: r[k] for k in ("verdict", "why", "generated_at", "as_of", "holdout_from", "n_tests", "predicts", "pays", "bar_p", "series")},
                "doc": r["preregistration"], "names_a_day": s["names_a_day"], "up_rate": s["up_rate"],
                "round_trip_cost_pct": s["median_round_trip_cost_pct"], "movers": r["universes"]["P"], "tests": rows}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"[small_stock] unreadable result {path}: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def run(panel_root: Optional[str], out_dir: str, names: Optional[Dict[str, str]] = None, max_rss: float = 1500.0,
        code_version: Optional[str] = None, tests: Optional[Sequence[dict]] = None) -> dict:
    t0 = time.time()
    build = pp.current_build(panel_root)
    if not build:
        return {"status": "skipped", "reason": "no complete price-panel build"}
    as_of = str(build["manifest"].get("as_of") or "")
    iwm = None
    for s in pp.iter_series(build["dir"]):
        if s.symbol == "IWM" and (iwm is None or len(s.c) > len(iwm.c)):
            iwm = s
    if iwm is None or not as_of:
        return {"status": "insufficient", "reason": "panel has no IWM series or no as_of"}
    if names is None:
        try:
            names = fetch_names()
        except Exception as e:  # noqa: BLE001 — without names funds would be tested as stocks: stop, retry later
            return {"status": "insufficient", "reason": f"asset names unavailable: {type(e).__name__}"}
    rows, st = collect(build["dir"], names, market_moves(iwm), pp.day_num(as_of), max_rss)
    if not rows:
        return {"status": "insufficient", "reason": "no eligible rows"}
    bad = unfit(rows, st)
    if bad:
        return {"status": "insufficient", "reason": bad}
    order = np.argsort(rows["day"], kind="stable")
    for k in rows:
        rows[k] = rows[k][order]
    days = iwm.days.astype(np.int64)
    out = evaluate(rows, days, tests or registered_tests(), max_rss)
    v, why = verdict(out)
    hold = rows["day"] >= pp.day_num(HOLDOUT_FROM)
    uni = {}
    for u in ("S", "P"):
        m = rows[u] & hold
        uni[u] = {"rows": int(rows[u].sum()), "holdout_rows": int(m.sum()),
                  "names_a_day": round(float(m.sum() / max(1, len(np.unique(rows["day"][m])))), 1),
                  "up_rate": {t: round(float((rows[t][m & np.isfinite(rows[t])] > 0).mean()), 4) for t in TARGETS} if m.any() else None,
                  "median_round_trip_cost_pct": round(float(np.median(rows["cost"][m])) * 200, 4) if m.any() else None}
    payload = {"schema": SCHEMA, "status": "ok", "generated_at": datetime.now(timezone.utc).isoformat(), "code_version": code_version,
               "study_code": code_hash(), "preregistration": PREREG, "as_of": as_of, "build_id": build["build_id"], "verdict": v, "why": why,
               "bar_p": round(BAR, 6), "n_tests": len(out), "predicts": sum(t["predicts"] for t in out), "pays": sum(t["pays"] for t in out),
               "holdout_from": HOLDOUT_FROM, "universes": uni, "series": st, "corrupt_lines": len(pp.corrupt_lines()), "tests": out,
               "elapsed_s": round(time.time() - t0, 1), "peak_rss_mb": round(rss_mb(), 1)}
    _write_atomic(os.path.join(out_dir, "latest.json"), payload)
    return {"status": "ok", "verdict": v, "build_id": build["build_id"], "predicts": payload["predicts"], "pays": payload["pays"],
            "elapsed_s": payload["elapsed_s"], "peak_rss_mb": payload["peak_rss_mb"]}


def main(argv: Optional[List[str]] = None) -> int:
    import storage_config
    ap = argparse.ArgumentParser(description="Pre-registered small-stock direction study.")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--panel-root", default=None)
    ap.add_argument("--out-dir", default=storage_config.SMALL_STOCK_DIR)
    ap.add_argument("--names", default=None, help="JSON {asset id: name} instead of asking Alpaca")
    ap.add_argument("--max-rss-mb", type=float, default=1500.0)
    ap.add_argument("--nice", type=int, default=0)
    ap.add_argument("--code-version", default=None)
    a = ap.parse_args(argv)
    if not a.run:
        ap.print_help()
        return 2
    if a.nice > 0:
        try:
            os.nice(a.nice)
        except OSError as e:
            print(f"[small_stock] could not lower priority: {e}", file=sys.stderr)
    try:
        names = None
        if a.names:
            with open(a.names) as fh:
                names = json.load(fh)
        res = run(a.panel_root, a.out_dir, names, a.max_rss_mb, a.code_version)
    except Exception as e:  # noqa: BLE001 — one JSON line for the scheduler; the last good result stays
        res = {"status": "error", "reason": f"{type(e).__name__}: {e}"[:300]}
    _write_atomic(os.path.join(a.out_dir, "last_run.json"), {**res, "finished_at": datetime.now(timezone.utc).isoformat()})
    print(json.dumps(res, separators=(",", ":")))
    return 0 if res["status"] in ("ok", "skipped", "insufficient") else 1


if __name__ == "__main__":
    sys.exit(main())
