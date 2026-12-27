#!/usr/bin/env python3
"""
rg1_budget_shadow_judge.py — judge rg1 (pre-registered 2026-12-24,
research/rg1_budget_shadow_2026-12-24.md): did the stock entries the regime engine's
exposure 0 blocked, but the risk budget would have taken, make money net of costs and
beat SPY over the same 20 sessions?

Inputs, all read-only:
  * the regime counterfactual log (storage_config.REGIME_COUNTERFACTUAL_PATH, JSONL; its
    rotated `.1` too) — stock sizing rows carry `budget_shadow` (regime_engine
    budget_shadow_block); an rg1 entry is a row with budget_shadow.disagrees;
  * the shadow portfolio records (a JSON list, or {"records": [...]}) — the live sizer's
    refusal moved each blocked candidate to decision `rejected_sizing` with reason
    "sizing: regime engine: exposure 0 ..."; its `outcomes["+20d"].return_pct` is the
    shadow book's path-dependent exit (the same label the rule counterfactuals use);
  * SPY closes {date: close} for the base rate (fetched from Yahoo when not given).

The rule is the pre-registration's, fixed here, not tuned: one entry per (ticker, UTC
day); a day is one draw (each day's equal-weighted mean); 0.10% round-trip cost; must
beat cash AND SPY; at least 15 distinct entry days, else INSUFFICIENT; one-sided
day-block bootstrap (10,000 draws, seed 20261224) 5% lower bound on the excess over SPY
above 0. Nothing reads a return later than the entry's own +20d window.

Usage:
  python3 scripts/rg1_budget_shadow_judge.py --cf F.jsonl [--cf F.jsonl.1] --shadow S.json
          [--spy SPY.json] <out.json>
"""
from __future__ import annotations

import json
import os
import random
import statistics
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

PREREG = "research/rg1_budget_shadow_2026-12-24.md"
HORIZON = "+20d"
HORIZON_SESSIONS = 20
SECONDARY = "+5d"
COST_PCT = 0.10             # round trip, percent
MIN_DAYS = 15
N_BOOT = 10000
SEED = 20261224
ALPHA = 0.05
BLOCK_REASON = "regime engine: exposure 0"


def read_jsonl(paths: Iterable[str], bad: Optional[Dict[str, int]] = None) -> List[Dict]:
    """Rows of the JSONL files; an unreadable line (a torn last append) is counted in
    bad["torn_lines"] and reported, never silently dropped."""
    out: List[Dict] = []
    torn = 0
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    torn += 1
    if bad is not None:
        bad["torn_lines"] = bad.get("torn_lines", 0) + torn
    if torn:
        print(f"[rg1] {torn} unreadable counterfactual line(s) skipped", file=sys.stderr)
    return out


def rg1_entries(cf_rows: Sequence[Dict]) -> Dict[Tuple[str, str], Dict]:
    """(ticker, day) -> the first stock sizing row whose budget_shadow disagrees."""
    out: Dict[Tuple[str, str], Dict] = {}
    for r in cf_rows:
        if r.get("kind") != "sizing" or r.get("sleeve") != "stock":
            continue
        b = r.get("budget_shadow")
        if not isinstance(b, dict) or not b.get("disagrees"):
            continue
        t, d = str(r.get("ticker") or r.get("key") or "").upper(), str(r.get("date") or "")
        if t and d:
            out.setdefault((t, d), r)
    return out


def _ret(rec: Dict, key: str) -> Optional[float]:
    o = (rec.get("outcomes") or {}).get(key)
    if not isinstance(o, dict) or o.get("return_pct") is None:
        return None
    try:
        return float(o["return_pct"])
    except (TypeError, ValueError):
        return None


def join(entries: Dict[Tuple[str, str], Dict], shadow: Sequence[Dict]) -> Tuple[List[Dict], Dict[str, int]]:
    """Each rg1 entry joined to the live block's shadow record (same ticker, same UTC day,
    decision rejected_sizing, reason naming the engine's exposure 0). Counts what failed to join."""
    by_key: Dict[Tuple[str, str], Dict] = {}
    for rec in shadow:
        if rec.get("decision") != "rejected_sizing" or BLOCK_REASON not in str(rec.get("decision_reason") or ""):
            continue
        key = (str(rec.get("ticker") or "").upper(), str(rec.get("timestamp") or "")[:10])
        by_key.setdefault(key, rec)
    joined, counts = [], {"entries": len(entries), "no_shadow_record": 0, "no_outcome": 0, "joined": 0}
    for key in sorted(entries):
        rec = by_key.get(key)
        if rec is None:
            counts["no_shadow_record"] += 1
            continue
        r20 = _ret(rec, HORIZON)
        if r20 is None:
            counts["no_outcome"] += 1
            continue
        joined.append({"ticker": key[0], "day": key[1], "ret20": r20, "ret5": _ret(rec, SECONDARY),
                       "budget": entries[key]["budget_shadow"].get("budget")})
        counts["joined"] += 1
    return joined, counts


def spy_forward(spy: Dict[str, float], day: str, n: int = HORIZON_SESSIONS) -> Optional[float]:
    """SPY's percent return from the last close on/before `day` to the close n sessions later;
    None when that close does not exist yet."""
    dates = sorted(spy)
    i = None
    for k, d in enumerate(dates):
        if d <= day:
            i = k
        else:
            break
    if i is None or i + n >= len(dates):
        return None
    a, b = float(spy[dates[i]]), float(spy[dates[i + n]])
    return (b / a - 1.0) * 100.0 if a > 0 else None


def day_means(joined: Sequence[Dict], spy: Dict[str, float], cost: float = COST_PCT) -> List[Dict]:
    """One draw per entry day: the day's equal-weighted net return and net excess over SPY."""
    days: Dict[str, List[float]] = {}
    for j in joined:
        days.setdefault(j["day"], []).append(j["ret20"] - cost)
    out = []
    for d in sorted(days):
        s = spy_forward(spy, d)
        if s is None:
            continue
        net = statistics.fmean(days[d])
        out.append({"day": d, "n": len(days[d]), "net": net, "spy": s, "excess": net - s})
    return out


def bootstrap_lower(xs: Sequence[float], n_boot: int = N_BOOT, seed: int = SEED, alpha: float = ALPHA) -> Optional[float]:
    if not xs:
        return None
    rng = random.Random(seed)
    k = len(xs)
    means = sorted(statistics.fmean(rng.choice(xs) for _ in range(k)) for _ in range(n_boot))
    return means[int(alpha * n_boot)]


def judge(dm: Sequence[Dict], min_days: int = MIN_DAYS, n_boot: int = N_BOOT) -> Dict:
    n_days = len(dm)
    res = {"days": n_days, "entries": sum(d["n"] for d in dm), "min_days": min_days, "cost_pct": COST_PCT}
    if n_days == 0:
        res.update(verdict="INSUFFICIENT", mean_net=None, mean_spy=None, mean_excess=None, excess_lower_5pct=None)
        res["priors"] = {"P1_beats_cash": None, "P2_beats_spy": None, "P3_min_days": False}
        return res
    net = statistics.fmean(d["net"] for d in dm)
    exc = statistics.fmean(d["excess"] for d in dm)
    lb = bootstrap_lower([d["excess"] for d in dm], n_boot=n_boot)
    res.update(mean_net=round(net, 4), mean_spy=round(statistics.fmean(d["spy"] for d in dm), 4),
               mean_excess=round(exc, 4), excess_lower_5pct=round(lb, 4) if lb is not None else None)
    if n_days < min_days:
        res["verdict"] = "INSUFFICIENT"
    elif net > 0 and exc > 0 and lb is not None and lb > 0:
        res["verdict"] = "PASS"
    else:
        res["verdict"] = "FAIL"
    res["priors"] = {"P1_beats_cash": net > 0, "P2_beats_spy": bool(exc > 0 and lb is not None and lb > 0),
                     "P3_min_days": n_days >= min_days}
    return res


def _load_shadow(path: str) -> List[Dict]:
    data = json.load(open(path))
    if isinstance(data, dict):
        data = data.get("records") or data.get("shadow") or []
    return [r for r in data if isinstance(r, dict)]


def main(argv: List[str]) -> int:
    args, cf, shadow_path, spy_path = list(argv[1:]), [], None, None
    out_path = None
    while args:
        a = args.pop(0)
        if a == "--cf":
            cf.append(args.pop(0))
        elif a == "--shadow":
            shadow_path = args.pop(0)
        elif a == "--spy":
            spy_path = args.pop(0)
        else:
            out_path = a
    if not cf or not shadow_path or not out_path:
        print(__doc__)
        return 2
    if spy_path:
        spy = {str(k): float(v) for k, v in json.load(open(spy_path)).items()}
    else:
        import regime_engine as re_
        spy = re_._yahoo_closes("SPY", 400)
    bad: Dict[str, int] = {}
    entries = rg1_entries(read_jsonl(cf, bad))
    joined, counts = join(entries, _load_shadow(shadow_path))
    counts["torn_cf_lines"] = bad.get("torn_lines", 0)
    dm = day_means(joined, spy)
    res = {"study": "rg1_budget_shadow", "prereg": PREREG, "join": counts, "result": judge(dm), "by_day": dm}
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"join": counts, "result": res["result"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
