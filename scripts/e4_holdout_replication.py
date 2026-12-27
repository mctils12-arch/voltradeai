#!/usr/bin/env python3
"""E4 (sudden CEO/CFO exit) held-out replication driver.

Pre-registration and result: research/e4_holdout_replication_2026-12-26.md.
Uses event_reaction.py's frozen stages and measurement unchanged (no ruler
change); only selects which Item 5.02 rows are classified and measured.
  python3 scripts/e4_holdout_replication.py rows    CACHE   # universe, submissions, row count, branch
  python3 scripts/e4_holdout_replication.py docs    CACHE   # classify the target rows (~2.5 h at SEC's 8 req/s)
  python3 scripts/e4_holdout_replication.py prices  CACHE   # Yahoo adjusted bars
  python3 scripts/e4_holdout_replication.py measure CACHE OUT.json
Branch A: the rebuilt row list reproduces the 10-29 count exactly, so the
frozen seeded draw is redrawn and the other rows are the holdout. Branch B:
it does not, so every row is measured and the known 10-29 in-sample result is
backed out (backout()).
"""
import json, os, random, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import event_reaction as er
import sec_filings_text as sft

CUTOFF = "2026-10-29T03:39:00.000Z"
N_ORIG = 76970
N_IN_MEASURED = 3155
M_IN = -0.0100
PASS_T = -2.0


def backout(n_all: int, m_all: float, se_all: float, n_in: int = N_IN_MEASURED, m_in: float = M_IN) -> dict:
    """Holdout mean from a full-population mean that contains a known,
    already-seen in-sample part (pre-registration §1.1 Branch B). SE treats the
    two parts as independent draws: SE_hold = SE_all * sqrt(n_all / n_hold)."""
    n_h = n_all - n_in
    if n_h <= 0 or not se_all:
        return {"n_all": n_all, "n_hold": n_h, "m_hold": None, "se_hold": None, "t_hold": None, "pass": False}
    m_h = (n_all * m_all - n_in * m_in) / n_h
    se_h = se_all * (n_all / n_h) ** 0.5
    t_h = m_h / se_h
    return {"n_all": n_all, "n_hold": n_h, "m_hold": m_h, "se_hold": se_h, "t_hold": t_h,
            "pass": m_h < 0 and t_h <= PASS_T}


def rows(cache):
    client = sft.EdgarClient()
    uni = er.stage_universe(cache, client)
    subs = er.stage_submissions(cache, client, uni, defaultdict(set), 8)
    by = subs["by_cik"]
    op = {c for c, s in by.items() if s["has_10kq"]}
    f502 = []
    for cik in op:
        for f in by[cik]["eightk"]:
            if "5.02" in f["items"] and (f["acc_utc"] or "") < CUTOFF:
                f502.append({"cik": cik, **f})
    branch = "A" if len(f502) == N_ORIG else "B"
    info = {"universe": len(uni), "submissions_ok": len(by), "submissions_errors": len(subs["errors"]),
            "operating": len(op), "rows_502_pre_cutoff": len(f502), "branch": branch}
    if branch == "A":
        sample = random.Random(er.SEED).sample(sorted(f502, key=lambda f: f["acc"]), er.MAX_502_DOCS)
        ins = {(f["cik"], f["acc"]) for f in sample}
        target = [f for f in f502 if (f["cik"], f["acc"]) not in ins]
    else:
        target = f502
    info["target_rows"] = len(target)
    json.dump({"info": info, "target": target}, open(os.path.join(cache, "e4_target.json"), "w"))
    print(json.dumps(info))


def docs(cache):
    t = json.load(open(os.path.join(cache, "e4_target.json")))["target"]
    client = sft.EdgarClient()
    er.MAX_502_DOCS = 10 ** 9           # never subsample the target rows (selection already done)
    er.stage_502_text(cache, client, t, 8)


def prices(cache):
    uni = er._jload(os.path.join(cache, "universe.json.gz"))
    by = er._jload(os.path.join(cache, "submissions.json.gz"))["by_cik"]
    op = {c for c, s in by.items() if s["has_10kq"]}
    tickers = sorted({uni[c] for c in op} | {"SPY"})
    err = er.stage_prices(cache, tickers, 4)
    print("price errors", len(err), sorted(err)[:10])


def measure(cache, out):
    tgt = json.load(open(os.path.join(cache, "e4_target.json")))
    info, target = tgt["info"], tgt["target"]
    uni = er._jload(os.path.join(cache, "universe.json.gz"))
    by = er._jload(os.path.join(cache, "submissions.json.gz"))["by_cik"]
    op = {c for c, s in by.items() if s["has_10kq"]}
    cls = er._jload(os.path.join(cache, "e4_class.json.gz"))
    spy = er._jload(er._price_path(cache, "SPY"))
    days = spy["date"]
    spy_ret, spy_bull = er.spy_series(days, spy)
    ev = defaultdict(lambda: defaultdict(list))
    pos = 0
    for f in target:
        if cls.get(f["acc"]) is True:
            pos += 1
            i0 = er.event_day0(days, f["acc_utc"], f["fd"])
            if i0 is not None:
                ev[uni[f["cik"]]][er.EVENT_TYPES[3]].append(i0)
    tickers = sorted({uni[c] for c in op})
    recs, yearly = [], defaultdict(list)
    for tk in tickers:
        p = er._price_path(cache, tk)
        if tk == "SPY" or not os.path.exists(p):
            continue
        r, ym = er.measure_ticker(tk, days, spy_ret, spy_bull, er._jload(p), ev.get(tk, {}))
        recs.extend(r)
        for y, v in ym.items():
            yearly[y].append(v)
    breaks = {y: (er.percentile(v, 1 / 3), er.percentile(v, 2 / 3)) for y, v in yearly.items() if len(v) >= 30}
    summ = er.summarize(recs, breaks)
    e4 = summ[er.EVENT_TYPES[3]]
    errs = sum(1 for f in target if isinstance(cls.get(f["acc"]), str))
    res = {"info": info, "docs_classified": sum(1 for f in target if f["acc"] in cls), "doc_errors": errs,
           "positives": pos, "measured": len(recs), "day0_range": [min(r["day0"] for r in recs), max(r["day0"] for r in recs)] if recs else None,
           "e4": e4}
    pooled = e4["table"]["pooled"]["2_20"]
    res["pooled_2_20"] = pooled
    if info["branch"] == "B" and pooled:
        res["backout"] = backout(pooled["n"], pooled["mean"], pooled["se"])
    elif pooled:
        res["pass"] = pooled["mean"] < 0 and pooled["t"] <= PASS_T
    json.dump(res, open(out, "w"), indent=1, default=str)
    er._jdump(os.path.join(cache, "records_holdout.json.gz"), recs)
    print(json.dumps({k: v for k, v in res.items() if k != "e4"}, default=str, indent=1))


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("rows", "docs", "prices", "measure"):
        sys.exit(__doc__)
    cmd, cache = sys.argv[1], sys.argv[2]
    os.makedirs(cache, exist_ok=True)
    {"rows": rows, "docs": docs, "prices": prices}.get(cmd, lambda c: measure(c, sys.argv[3]))(cache)
