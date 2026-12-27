#!/usr/bin/env python3
"""
gtrends_revenue_gate2.py — Google Trends root, gt1: does brand search track
reported revenue? (pre-registered in research/gtrends_gate2_2026-12-19.md;
read that first — the pass rule and priors are there, written before data.)

Search: pytrends `today 5-y` weekly, US, the 20-brand panel of
gtrends_archive_job.PANEL. Revenue: SEC XBRL companyfacts, fiscal quarters.
Statistic: Spearman r of log-YoY search vs log-YoY revenue, pooled (primary)
and peer-relative (secondary, each calendar quarter's cross-sectional median
removed), each against a term-to-company derangement base rate.

No return claim, no trading path reads this.

Usage:
  python3 scripts/gtrends_revenue_gate2.py --fetch-sec    --cache DIR
  python3 scripts/gtrends_revenue_gate2.py --fetch-trends --cache DIR
  python3 scripts/gtrends_revenue_gate2.py --analyze      --cache DIR [--out JSON]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

REVENUE_CONCEPTS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
)
QUARTER_DAYS = (80, 100)
YEAR_DAYS = (340, 380)
YOY_GAP_DAYS = (350, 380)
MIN_WEEKS = 10
MIN_FIRM_POINTS = 8
ALPHA = 0.05 / 2  # two pre-registered statistics
PASS_R = 0.30
N_PERM = 10_000
SEC_UA = "voltradeai-datacore/1.0 (research@voltradeai.com)"


def _d(s: str) -> dt.date:
    return dt.date.fromisoformat(s[:10])


# ---------------------------------------------------------------- revenue
def quarterly_revenue(facts: dict) -> list[dict]:
    """Fiscal-quarter revenue from an SEC companyfacts document.

    Companies switch revenue tags over the years (FIGS: Revenues until 2022,
    then RevenueFromContract...), so concepts are MERGED per period: for each
    (start, end) the highest-priority concept in REVENUE_CONCEPTS that reports
    it wins; within a concept the latest-filed value wins. 3-month facts are
    kept directly; a fiscal year whose fourth quarter is missing gets
    Q4 = FY - (the three quarters inside it) when exactly three are found.
    Returns [{start, end, value, derived, concept}] sorted by end.
    """
    gaap = (facts.get("facts") or {}).get("us-gaap") or {}
    q: dict = {}
    fy: dict = {}
    for rank, concept in enumerate(REVENUE_CONCEPTS):
        units = ((gaap.get(concept) or {}).get("units") or {}).get("USD") or []
        for f in units:
            if "start" not in f or "end" not in f or f.get("val") is None:
                continue
            s, e = _d(f["start"]), _d(f["end"])
            days = (e - s).days
            filed = f.get("filed", "")
            key = (s, e)
            if QUARTER_DAYS[0] <= days <= QUARTER_DAYS[1]:
                bucket = q
            elif YEAR_DAYS[0] <= days <= YEAR_DAYS[1]:
                bucket = fy
            else:
                continue
            cur = bucket.get(key)
            # lower rank = higher priority; same rank -> later filing wins
            if cur is None or rank < cur[2] or (rank == cur[2] and filed >= cur[1]):
                bucket[key] = (float(f["val"]), filed, rank)
    if not q:
        return []
    out = {k: {"start": k[0], "end": k[1], "value": v[0], "derived": False,
               "concept": REVENUE_CONCEPTS[v[2]]} for k, v in q.items()}
    for (fs, fe), (fv, _, frank) in fy.items():
        inside = [k for k in q if k[0] >= fs and k[1] <= fe]
        if len(inside) != 3:
            continue
        last_end = max(k[1] for k in inside)
        if (fe - last_end).days < 60:
            continue  # Q4 already reported as a quarter
        if any(abs((k[1] - fe).days) <= 5 for k in out):
            continue
        val = fv - sum(q[k][0] for k in inside)
        if val <= 0:
            continue
        q4_start = last_end + dt.timedelta(days=1)
        out[(q4_start, fe)] = {"start": q4_start, "end": fe, "value": val,
                               "derived": True, "concept": REVENUE_CONCEPTS[frank]}
    # One row per quarter end (fresh-start accounting, e.g. WW 2025, files a
    # predecessor and a successor period ending the same day): keep the one
    # whose length is closest to a 91-day quarter, then the reported one.
    rows: list = []
    for r in sorted(out.values(), key=lambda r: (r["end"], r["start"])):
        if rows and abs((r["end"] - rows[-1]["end"]).days) <= 5:
            def badness(x):
                return (abs((x["end"] - x["start"]).days + 1 - 91), x["derived"])
            if badness(r) < badness(rows[-1]):
                rows[-1] = r
            continue
        rows.append(r)
    return rows


# ---------------------------------------------------------------- search
def quarter_level(weekly: list, start: dt.date, end: dt.date,
                  min_weeks: int = MIN_WEEKS):
    """Mean weekly index for weeks starting inside [start, end]."""
    vals = [v for (d, v) in weekly if start <= d <= end]
    if len(vals) < min_weeks:
        return None
    return sum(vals) / len(vals)


def yoy_points(rev: list[dict], weekly: list) -> list[dict]:
    """(end, search_yoy, revenue_yoy) for each quarter with a same-quarter
    year-earlier partner, both levels present and positive."""
    lv = []
    for r in rev:
        s = quarter_level(weekly, r["start"], r["end"])
        lv.append((r, s))
    pts = []
    for i, (r, s) in enumerate(lv):
        if s is None or s <= 0 or r["value"] <= 0:
            continue
        for (r0, s0) in lv[:i]:
            gap = (r["end"] - r0["end"]).days
            if YOY_GAP_DAYS[0] <= gap <= YOY_GAP_DAYS[1] and s0 and s0 > 0 \
                    and r0["value"] > 0:
                pts.append({"end": r["end"],
                            "search_yoy": math.log(s / s0),
                            "revenue_yoy": math.log(r["value"] / r0["value"])})
                break
    return pts


def calendar_quarter(d: dt.date) -> str:
    # A fiscal quarter ending up to ~45 days into a calendar quarter is
    # mostly the previous one (e.g. a quarter ending Jan 31 -> Q4).
    shifted = d - dt.timedelta(days=45)
    return f"{shifted.year}Q{(shifted.month - 1) // 3 + 1}"


# ---------------------------------------------------------------- stats
def _ranks(x: list[float]) -> list[float]:
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]):
    n = len(x)
    if n < 3:
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def demean_by_quarter(points: list[dict]) -> list[dict]:
    """Subtract each calendar quarter's cross-sectional median (both series).
    Quarters with fewer than 3 companies are dropped (no peer group)."""
    by_q: dict = {}
    for p in points:
        by_q.setdefault(calendar_quarter(p["end"]), []).append(p)

    def med(v):
        v = sorted(v)
        n = len(v)
        return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2

    out = []
    for qk, ps in by_q.items():
        if len(ps) < 3:
            continue
        ms = med([p["search_yoy"] for p in ps])
        mr = med([p["revenue_yoy"] for p in ps])
        for p in ps:
            out.append({**p, "search_yoy": p["search_yoy"] - ms,
                        "revenue_yoy": p["revenue_yoy"] - mr})
    return out


def pooled(per_firm_points: dict, demean: bool) -> tuple:
    pts = []
    for tk, ps in per_firm_points.items():
        pts.extend({**p, "ticker": tk} for p in ps)
    if demean:
        pts = demean_by_quarter(pts)
    return spearman([p["search_yoy"] for p in pts],
                    [p["revenue_yoy"] for p in pts]), len(pts)


def derangement(items: list, rng: random.Random) -> list:
    while True:
        p = items[:]
        rng.shuffle(p)
        if all(a != b for a, b in zip(items, p)):
            return p


def permutation_p(rev: dict, weekly: dict, observed: float, demean: bool,
                  n_perm: int = N_PERM, seed: int = 20261219) -> dict:
    """Base rate: pair company A's revenue with company B's search series
    (a random derangement of the term map). One-sided p = share of
    permutations with r >= observed (+1 smoothing)."""
    rng = random.Random(seed)
    firms = sorted(set(rev) & set(weekly))
    pair = {(tk, src): yoy_points(rev[tk], weekly[src])
            for tk in firms for src in firms if tk != src}
    rs = []
    for _ in range(n_perm):
        perm = derangement(firms, rng)
        fp = {tk: pair[(tk, src)] for tk, src in zip(firms, perm)}
        r, _ = pooled(fp, demean)
        if r is not None:
            rs.append(r)
    ge = sum(1 for r in rs if r >= observed)
    rs.sort()
    return {"p": (ge + 1) / (len(rs) + 1), "n_perm": len(rs),
            "null_mean": sum(rs) / len(rs) if rs else None,
            "null_p95": rs[int(0.95 * len(rs))] if rs else None}


def analyze(rev: dict, weekly: dict, n_perm: int = N_PERM) -> dict:
    firms = sorted(set(rev) & set(weekly))
    fp = {tk: yoy_points(rev[tk], weekly[tk]) for tk in firms}
    r1, n1 = pooled(fp, demean=False)
    r2, n2 = pooled(fp, demean=True)
    p1 = permutation_p(rev, weekly, r1, False, n_perm) if r1 is not None else None
    p2 = permutation_p(rev, weekly, r2, True, n_perm) if r2 is not None else None
    per_firm = {}
    for tk, ps in fp.items():
        r = spearman([p["search_yoy"] for p in ps], [p["revenue_yoy"] for p in ps]) \
            if len(ps) >= MIN_FIRM_POINTS else None
        per_firm[tk] = {"n": len(ps), "r": None if r is None else round(r, 3)}
    rated = [v["r"] for v in per_firm.values() if v["r"] is not None]
    passed = (r1 is not None and r1 >= PASS_R and p1["p"] < ALPHA
              and r2 is not None and r2 > 0 and p2["p"] < ALPHA)
    return {
        "firms": len(firms),
        "primary": {"r": r1, "n": n1, **(p1 or {})},
        "secondary_peer_relative": {"r": r2, "n": n2, **(p2 or {})},
        "per_firm": per_firm,
        "per_firm_positive_share": (sum(1 for r in rated if r > 0) / len(rated))
        if rated else None,
        "rule": f"PASS iff primary r>={PASS_R} and p<{ALPHA} and secondary r>0 and p<{ALPHA}",
        "verdict": "PASS" if passed else "FAIL",
    }


def accel_points(points: list[dict]) -> list[dict]:
    """Addendum A: change in YoY between consecutive fiscal quarters (end
    dates 80-100 days apart). Search for quarter q is complete at its end;
    revenue is reported weeks later."""
    pts = sorted(points, key=lambda p: p["end"])
    out = []
    for a, b in zip(pts, pts[1:]):
        if QUARTER_DAYS[0] <= (b["end"] - a["end"]).days <= QUARTER_DAYS[1]:
            out.append({"end": b["end"],
                        "search_yoy": b["search_yoy"] - a["search_yoy"],
                        "revenue_yoy": b["revenue_yoy"] - a["revenue_yoy"]})
    return out


ACCEL_ALPHA = 0.05 / 3


def analyze_accel(rev: dict, weekly: dict, n_perm: int = N_PERM,
                  seed: int = 20261220) -> dict:
    firms = sorted(set(rev) & set(weekly))
    own = {tk: accel_points(yoy_points(rev[tk], weekly[tk])) for tk in firms}
    obs, n = pooled(own, demean=True)
    pair = {(tk, src): accel_points(yoy_points(rev[tk], weekly[src]))
            for tk in firms for src in firms if tk != src}
    rng = random.Random(seed)
    rs = []
    for _ in range(n_perm):
        perm = derangement(firms, rng)
        r, _ = pooled({tk: pair[(tk, src)] for tk, src in zip(firms, perm)}, True)
        if r is not None:
            rs.append(r)
    rs.sort()
    p = (sum(1 for r in rs if r >= obs) + 1) / (len(rs) + 1) if obs is not None else None
    return {"r": obs, "n": n, "p": p, "n_perm": len(rs),
            "null_mean": sum(rs) / len(rs) if rs else None,
            "null_p95": rs[int(0.95 * len(rs))] if rs else None,
            "rule": f"SUPPORT iff r>0 and p<{ACCEL_ALPHA:.4f}",
            "verdict": "SUPPORT" if (obs is not None and obs > 0 and p < ACCEL_ALPHA)
            else "NO SUPPORT"}


# ---------------------------------------------------------------- fetch
def _get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": SEC_UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def fetch_sec(cache: str, panel) -> None:
    os.makedirs(cache, exist_ok=True)
    tickers = _get_json("https://www.sec.gov/files/company_tickers.json")
    cik = {v["ticker"].upper(): int(v["cik_str"]) for v in tickers.values()}
    for tk, _term in panel:
        path = os.path.join(cache, f"sec_{tk}.json")
        if os.path.exists(path):
            continue
        if tk not in cik:
            print(f"{tk}: no CIK", file=sys.stderr)
            continue
        try:
            doc = _get_json(
                f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik[tk]:010d}.json")
        except Exception as e:  # noqa: BLE001 — record and continue
            print(f"{tk}: {e}", file=sys.stderr)
            continue
        with open(path, "w") as f:
            json.dump(doc, f)
        time.sleep(0.3)


def fetch_trends(cache: str, panel, spacing_s: float = 5.0) -> None:
    from pytrends.request import TrendReq
    from gtrends_archive_job import is_rate_limited
    os.makedirs(cache, exist_ok=True)
    client = TrendReq(hl="en-US", tz=0, timeout=(10, 30))
    for tk, term in panel:
        path = os.path.join(cache, f"trends_{tk}.json")
        if os.path.exists(path):
            continue
        try:
            client.build_payload([term], timeframe="today 5-y", geo="US")
            df = client.interest_over_time()
        except Exception as e:  # noqa: BLE001
            print(f"{tk}: {type(e).__name__}: {e}", file=sys.stderr)
            if is_rate_limited(e):
                print("stopping at the first 429", file=sys.stderr)
                return
            continue
        rows = [[d.date().isoformat(), int(v)] for d, v in df[term].items()] \
            if df is not None and not df.empty else []
        with open(path, "w") as f:
            json.dump({"term": term, "pulled_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                       "weekly": rows}, f)
        time.sleep(spacing_s)


def load_cache(cache: str, panel):
    rev, weekly = {}, {}
    for tk, _ in panel:
        sp = os.path.join(cache, f"sec_{tk}.json")
        tp = os.path.join(cache, f"trends_{tk}.json")
        if os.path.exists(sp):
            with open(sp) as f:
                q = quarterly_revenue(json.load(f))
            if q:
                rev[tk] = q
        if os.path.exists(tp):
            with open(tp) as f:
                w = json.load(f)["weekly"]
            if w:
                weekly[tk] = [(_d(d), v) for d, v in w]
    return rev, weekly


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--fetch-sec", action="store_true")
    ap.add_argument("--fetch-trends", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    a = ap.parse_args(argv)
    from gtrends_archive_job import PANEL
    if a.fetch_sec:
        fetch_sec(a.cache, PANEL)
    if a.fetch_trends:
        fetch_trends(a.cache, PANEL)
    if a.analyze:
        rev, weekly = load_cache(a.cache, PANEL)
        res = analyze(rev, weekly, a.n_perm)
        res["addendum_a_acceleration"] = analyze_accel(rev, weekly, a.n_perm)
        res["coverage"] = {"revenue": sorted(rev), "search": sorted(weekly),
                           "terms_pulled": len(weekly), "of": len(PANEL)}
        if len(weekly) < 16:
            res["verdict"] = "INCONCLUSIVE (access: fewer than 16/20 terms)"
        out = json.dumps(res, indent=1, default=str)
        if a.out:
            with open(a.out, "w") as f:
                f.write(out)
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
