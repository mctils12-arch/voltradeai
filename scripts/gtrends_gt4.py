#!/usr/bin/env python3
"""
gtrends_gt4.py — Google Trends root, gt4: does the change in brand-search
growth, knowable before the earnings release, predict the return after it?
(pre-registered in research/gtrends_gt4_2026-12-20.md; read that first.)

Two halves, run separately ON PURPOSE:
  --freeze   pulls search fresh + EDGAR dates, computes the point-in-time
             signal per event, writes the frozen event file and its SHA-256.
             Reads NO price.
  --analyze  reads the frozen file (refusing it if the hash does not match)
             and prices, and computes S1 (rank r) and S2 (tercile spread net
             of cost), each against a derangement base rate.

No trading path reads this.

Usage:
  python3 scripts/gtrends_gt4.py --freeze  --cache DIR --out research/gtrends_gt4_frozen_<date>.json
  python3 scripts/gtrends_gt4.py --analyze --frozen FILE --prices DIR   [--out JSON]
  python3 scripts/gtrends_gt4.py --analyze --frozen FILE --panel        [--out JSON]
     --prices DIR: one <TICKER>.json per name plus SPY.json, each [[YYYY-MM-DD, close], ...]
     --panel:      the 2016+ price panel (price_panel.py; production volume or PRICE_PANEL_DIR)
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
import hashlib
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from gtrends_revenue_gate2 import (QUARTER_DAYS, YOY_GAP_DAYS, _get_json,  # noqa: E402
                                   calendar_quarter, derangement, fetch_trends,
                                   quarter_level, quarterly_revenue, spearman)

EVENT_MAX_DAYS = 100          # 8-K 2.02 must be filed within this many days of the quarter end
REPORT_DATE_TOL = 5           # 10-Q/10-K reportDate within this many days of the quarter end
MIN_PEERS = 3                 # point-in-time peer group, this firm included
HOLD = 20                     # trading days
MAX_ENTRY_GAP_DAYS = 7        # calendar days event -> entry bar (covers weekends + holidays; more = a gap in the series)
COST_PER_LEG = 0.015          # round trip, each leg
MIN_Q_EVENTS_TERCILE = 6
ALPHA = 0.0125                # gt4: Bonferroni over 4 statistics
N_PERM = 10_000


def _d(s) -> dt.date:
    return s if isinstance(s, dt.date) else dt.date.fromisoformat(str(s)[:10])


# ------------------------------------------------------------ signal side
def search_yoy_by_quarter(quarters: list[dict], weekly: list) -> list[dict]:
    """[{end, start, yoy}] for each fiscal quarter whose own window and the
    window ending 350-380 days earlier both have >= MIN_WEEKS weeks."""
    lv = [(q, quarter_level(weekly, q["start"], q["end"])) for q in quarters]
    out = []
    for i, (q, s) in enumerate(lv):
        if s is None or s <= 0:
            continue
        for (q0, s0) in lv[:i]:
            gap = (q["end"] - q0["end"]).days
            if YOY_GAP_DAYS[0] <= gap <= YOY_GAP_DAYS[1] and s0 and s0 > 0:
                out.append({"start": q["start"], "end": q["end"], "yoy": math.log(s / s0)})
                break
    return out


def delta_yoy(points: list[dict]) -> list[dict]:
    """Addendum A on the search side: YoY(q) - YoY(q-1), consecutive quarters."""
    pts = sorted(points, key=lambda p: p["end"])
    out = []
    for a, b in zip(pts, pts[1:]):
        if QUARTER_DAYS[0] <= (b["end"] - a["end"]).days <= QUARTER_DAYS[1]:
            out.append({"end": b["end"], "d": b["yoy"] - a["yoy"]})
    return out


def event_date(quarter_end: dt.date, filings: list[dict]):
    """(date, source) of the earnings release for a fiscal quarter, or None.
    filings: [{form, filingDate, reportDate, items}] (EDGAR submissions)."""
    best = None
    for f in filings:
        if f["form"] != "8-K":
            continue
        if "2.02" not in str(f.get("items") or "").split(","):
            continue
        fd = _d(f["filingDate"])
        if quarter_end < fd <= quarter_end + dt.timedelta(days=EVENT_MAX_DAYS):
            if best is None or fd < best:
                best = fd
    if best is not None:
        return best, "8-K 2.02"
    best = None
    for f in filings:
        if f["form"] not in ("10-Q", "10-K") or not f.get("reportDate"):
            continue
        if abs((_d(f["reportDate"]) - quarter_end).days) <= REPORT_DATE_TOL:
            fd = _d(f["filingDate"])
            if fd > quarter_end and (best is None or fd < best):
                best = fd
    return (best, "10-Q/10-K") if best is not None else None


def raw_events(quarters: dict, weekly: dict, filings: dict) -> tuple[list[dict], dict]:
    """One event per firm-quarter with a Δ search YoY and a release date."""
    ev, dropped = [], {"no_event_date": 0}
    for tk in sorted(set(quarters) & set(weekly)):
        for p in delta_yoy(search_yoy_by_quarter(quarters[tk], weekly[tk])):
            ed = event_date(p["end"], filings.get(tk, []))
            if ed is None:
                dropped["no_event_date"] += 1
                continue
            ev.append({"ticker": tk, "quarter_end": p["end"], "cal_q": calendar_quarter(p["end"]),
                       "event_date": ed[0], "event_source": ed[1], "raw": p["d"]})
    return ev, dropped


def _median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def point_in_time_signal(events: list[dict], min_peers: int = MIN_PEERS) -> tuple[list[dict], int]:
    """signal = raw - median(raw of same-cal_q events whose quarter_end <=
    this event's date). No peer whose quarter ended after the release."""
    by_q: dict = {}
    for e in events:
        by_q.setdefault(e["cal_q"], []).append(e)
    out, dropped = [], 0
    for e in events:
        peers = [x["raw"] for x in by_q[e["cal_q"]] if x["quarter_end"] <= e["event_date"]]
        if len(peers) < min_peers:
            dropped += 1
            continue
        out.append({**e, "signal": e["raw"] - _median(peers)})
    return out, dropped


def canonical(events: list[dict]) -> list[dict]:
    rows = [{"ticker": e["ticker"], "quarter_end": str(e["quarter_end"]), "cal_q": e["cal_q"],
             "event_date": str(e["event_date"]), "event_source": e["event_source"],
             "signal": round(float(e["signal"]), 10)} for e in events]
    return sorted(rows, key=lambda r: (r["event_date"], r["ticker"]))


def digest(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ------------------------------------------------------------ fetch (freeze only)
def fetch_submissions(cache: str, panel) -> None:
    os.makedirs(cache, exist_ok=True)
    tickers = _get_json("https://www.sec.gov/files/company_tickers.json")
    cik = {v["ticker"].upper(): int(v["cik_str"]) for v in tickers.values()}
    for tk, _ in panel:
        path = os.path.join(cache, f"subm_{tk}.json")
        if os.path.exists(path) or tk not in cik:
            continue
        doc = _get_json(f"https://data.sec.gov/submissions/CIK{cik[tk]:010d}.json")
        rows = _flatten_recent(doc.get("filings", {}).get("recent", {}))
        for extra in doc.get("filings", {}).get("files", []) or []:
            time.sleep(0.3)
            rows += _flatten_recent(_get_json(f"https://data.sec.gov/submissions/{extra['name']}"))
        with open(path, "w") as f:
            json.dump(rows, f)
        time.sleep(0.3)


def _flatten_recent(r: dict) -> list[dict]:
    keys = ("form", "filingDate", "reportDate", "items")
    n = len(r.get("form", []))
    return [{k: (r.get(k) or [""] * n)[i] for k in keys} for i in range(n)]


def load_freeze_inputs(cache: str, panel):
    quarters, weekly, filings = {}, {}, {}
    for tk, _ in panel:
        sp, tp, fp = (os.path.join(cache, f"{p}_{tk}.json") for p in ("sec", "trends", "subm"))
        if os.path.exists(sp):
            with open(sp) as f:
                q = quarterly_revenue(json.load(f))
            if q:
                quarters[tk] = q
        if os.path.exists(tp):
            with open(tp) as f:
                w = json.load(f)["weekly"]
            if w:
                weekly[tk] = [(_d(d), v) for d, v in w]
        if os.path.exists(fp):
            with open(fp) as f:
                filings[tk] = json.load(f)
    return quarters, weekly, filings


def freeze(cache: str, out: str, panel) -> dict:
    from gtrends_revenue_gate2 import fetch_sec
    fetch_sec(cache, panel)
    fetch_submissions(cache, panel)
    fetch_trends(cache, panel)
    quarters, weekly, filings = load_freeze_inputs(cache, panel)
    ev, dropped = raw_events(quarters, weekly, filings)
    sig, d_peers = point_in_time_signal(ev)
    dropped["fewer_than_3_point_in_time_peers"] = d_peers
    rows = canonical(sig)
    doc = {"frozen_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "prereg": "research/gtrends_gt4_2026-12-20.md",
           "terms_pulled": len(weekly), "of": len(panel), "firms": sorted({r["ticker"] for r in rows}),
           "dropped": dropped, "n_events": len(rows),
           "by_source": {s: sum(1 for r in rows if r["event_source"] == s) for s in ("8-K 2.02", "10-Q/10-K")},
           "sha256": digest(rows), "events": rows}
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
    return doc


# ------------------------------------------------------------ return side
def load_frozen(path: str) -> list[dict]:
    with open(path) as f:
        doc = json.load(f)
    if digest(doc["events"]) != doc["sha256"]:
        raise ValueError("frozen event file does not match its SHA-256: refusing to analyze")
    return doc["events"]


def forward_return(series: list, event: str, hold: int = HOLD):
    """series: sorted [(date_str, close)]. Entry = first bar strictly after
    `event`; exit = `hold` bars later. (entry_date, exit_date, ret) or None."""
    dates = [d for d, _ in series]
    i = bisect.bisect_right(dates, event)
    j = i + hold
    if i >= len(series) or j >= len(series):
        return None
    # The entry must BE the first trading day after the event, not merely the
    # first bar this series has: a series that starts (or resumes) later — WW's
    # post-reorganisation listing begins 2025-06-27 — has no entry bar for an
    # earlier event, which then drops as window_incomplete (the pre-registration's
    # stated expectation). Found on the first run 2026-12-21; see the .md RESULT.
    if (dt.date.fromisoformat(series[i][0]) - dt.date.fromisoformat(event[:10])).days > MAX_ENTRY_GAP_DAYS:
        return None
    a, b = series[i][1], series[j][1]
    if not a or a <= 0 or b is None:
        return None
    return series[i][0], series[j][0], b / a - 1.0


def net_returns(events: list[dict], prices: dict, spy: list, hold: int = HOLD) -> tuple[list[dict], dict]:
    spy_map = dict(spy)
    out, dropped = [], {"no_price_series": 0, "window_incomplete": 0, "spy_missing": 0}
    for e in events:
        s = prices.get(e["ticker"])
        if not s:
            dropped["no_price_series"] += 1
            continue
        fr = forward_return(s, e["event_date"], hold)
        if fr is None:
            dropped["window_incomplete"] += 1
            continue
        d0, d1, r = fr
        if d0 not in spy_map or d1 not in spy_map or not spy_map[d0]:
            dropped["spy_missing"] += 1
            continue
        out.append({**e, "entry": d0, "exit": d1, "net": r - (spy_map[d1] / spy_map[d0] - 1.0)})
    return out, dropped


def tercile_spread(rows: list[dict], key: str = "signal") -> tuple:
    by_q: dict = {}
    for r in rows:
        by_q.setdefault(r["cal_q"], []).append(r)
    spreads = []
    for q, rs in sorted(by_q.items()):
        if len(rs) < MIN_Q_EVENTS_TERCILE:
            continue
        rs = sorted(rs, key=lambda r: r[key])
        k = len(rs) // 3
        top = [r["net"] for r in rs[-k:]]
        bot = [r["net"] for r in rs[:k]]
        spreads.append(sum(top) / k - sum(bot) / k)
    return (sum(spreads) / len(spreads) if spreads else None), len(spreads)


def _relabel(rows: list[dict], perm: dict) -> list[dict]:
    """Firm A's events take firm perm[A]'s signal for the same calendar quarter."""
    sig = {(r["ticker"], r["cal_q"]): r["signal"] for r in rows}
    out = []
    for r in rows:
        s = sig.get((perm[r["ticker"]], r["cal_q"]))
        if s is not None:
            out.append({**r, "signal": s})
    return out


def analyze_returns(rows: list[dict], n_perm: int = N_PERM, seed: int = 20261221) -> dict:
    r1 = spearman([r["signal"] for r in rows], [r["net"] for r in rows])
    s2, nq = tercile_spread(rows)
    firms = sorted({r["ticker"] for r in rows})
    rng = random.Random(seed)
    null1, null2 = [], []
    for _ in range(n_perm if len(firms) > 1 else 0):
        perm = dict(zip(firms, derangement(firms, rng)))
        pr = _relabel(rows, perm)
        a = spearman([r["signal"] for r in pr], [r["net"] for r in pr])
        b, _ = tercile_spread(pr)
        if a is not None:
            null1.append(a)
        if b is not None:
            null2.append(b)

    def p(obs, null):
        if obs is None or not null:
            return None
        return (sum(1 for x in null if x >= obs) + 1) / (len(null) + 1)

    p1, p2 = p(r1, null1), p(s2, null2)
    net2 = None if s2 is None else s2 - 2 * COST_PER_LEG
    s1_pass = r1 is not None and r1 > 0 and p1 is not None and p1 < ALPHA
    s2_pass = net2 is not None and net2 > 0 and p2 is not None and p2 < ALPHA
    return {"n_events": len(rows), "firms": len(firms),
            "S1_rank_r": {"r": r1, "p": p1, "n_perm": len(null1),
                          "null_p95": sorted(null1)[int(0.95 * len(null1))] if null1 else None,
                          "verdict": "PASS" if s1_pass else "FAIL"},
            "S2_tercile_spread": {"gross": s2, "net_of_3pct": net2, "quarters": nq, "p": p2,
                                  "verdict": "PASS" if s2_pass else "FAIL"},
            "alpha": ALPHA,
            "gate2_return_half": "PASS" if s1_pass else "FAIL"}


def reported_splits(rows: list[dict]) -> dict:
    """Reported, not judged (prereg): pre-2025 vs 2025+, events per year."""
    pre = [r for r in rows if r["event_date"] < "2025-01-01"]
    post = [r for r in rows if r["event_date"] >= "2025-01-01"]
    years: dict = {}
    for r in rows:
        years[r["event_date"][:4]] = years.get(r["event_date"][:4], 0) + 1

    def one(rs):
        return {"n": len(rs), "r": spearman([r["signal"] for r in rs], [r["net"] for r in rs]),
                "spread_gross": tercile_spread(rs)[0]}
    return {"pre_2025": one(pre), "from_2025": one(post), "events_per_year": years}


def load_price_dir(d: str, tickers) -> tuple[dict, list]:
    def rd(t):
        p = os.path.join(d, f"{t}.json")
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return sorted((str(a)[:10], float(b)) for a, b in json.load(f) if b is not None)
    return {t: s for t in tickers if (s := rd(t))}, (rd("SPY") or [])


def load_price_panel(tickers) -> tuple[dict, list]:  # pragma: no cover — production volume
    import price_panel as pp
    build = pp.current_build()
    if not build:
        raise SystemExit("no complete price-panel build")
    want = set(tickers) | {"SPY"}
    lines = [ln for ln in pp.iter_lines(build["dir"]) if str(ln.get("s")) in want]
    best: dict = {}
    for s in pp.series_from_lines(lines):
        cur = best.get(s.symbol)
        if cur is None or s.last_day > cur.last_day:
            best[s.symbol] = s
    conv = {k: list(zip(v.dates, [float(x) for x in v.c])) for k, v in best.items()}
    return {t: conv[t] for t in tickers if t in conv}, conv.get("SPY", [])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--frozen")
    ap.add_argument("--prices")
    ap.add_argument("--panel", action="store_true")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    a = ap.parse_args(argv)
    if a.freeze:
        from gtrends_archive_job import PANEL
        doc = freeze(a.cache, a.out, PANEL)
        print(json.dumps({k: v for k, v in doc.items() if k != "events"}, indent=1))
        if doc["terms_pulled"] < 16:
            print("INCONCLUSIVE: fewer than 16/20 terms pulled", file=sys.stderr)
            return 2
        return 0
    if a.analyze:
        events = load_frozen(a.frozen)
        tickers = sorted({e["ticker"] for e in events})
        prices, spy = load_price_panel(tickers) if a.panel else load_price_dir(a.prices, tickers)
        rows, dropped = net_returns(events, prices, spy)
        res = analyze_returns(rows, a.n_perm)
        res["dropped"] = dropped
        res["reported_not_judged"] = reported_splits(rows)
        out = json.dumps(res, indent=1, default=str)
        if a.out:
            with open(a.out, "w") as f:
                f.write(out)
        print(out)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
