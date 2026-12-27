#!/usr/bin/env python3
"""
gtrends_archive_job.py — the nightly Google Trends archive, run by the server
(server/gtrendsArchive.ts) on the Railway volume. Repo root because the
production image ships root *.py and never scripts/.

WHY THIS EXISTS (research/open_questions.md 2026-12-19 GOOGLE TRENDS RE-PROBE;
datacore/signal_ladder.json google_trends_pytrends). The root died at gate 1
on 2026-07-05 for ACCESS, not for data: three 20-term rounds of the probe
(scripts/gtrends_probe.py) were stable (median cross-pull r 0.998) but the
third round collapsed to 6/20 on HTTP 429 after ~45 pulls in ~35 minutes. The
filed residual said a single low-rate round might be viable. On 2026-12-19 two
single rounds, >= 30 minutes apart, both returned 20/20 from a session machine.
A session machine is not Railway, and two rounds are not a habit, so the open
gate-1 question is now: does ONE round a night, from production, keep meeting
the probe's own bar (>= 16 of 20 terms, 80%)? This job answers it night by
night, and the nights it succeeds are the archive.

WHAT IT DOES, once per night:
  - pulls each panel term on its own (no shared normalisation between terms),
    timeframe "today 3-m" (daily points, 0-100 within the window), geo US;
  - waits SPACING_S between requests and STOPS AT THE FIRST 429: the job never
    retries into a rate limit (that is what killed round 3 in July). Terms
    after the stop are recorded as "not tried";
  - writes <DATA_DIR>/datacore_archive/gtrends/<UTC date>.jsonl (one line: every
    term's points, every failure's reason; the archive's day-file layout, so
    the freshness table and stream inventory judge it like every other stream)
    and _last_run.json beside it ("_" keeps it out of the newest-file read).
    A night whose file
    already exists is not pulled again (a restart costs no requests);
  - reports the access record so far: nights on file and nights that met the
    80% bar.

WHAT IT IS NOT: no signal, no score, nothing a trading path reads. Values are
Google's own index as served, unchanged. Each night's 90-day window is
re-normalised by Google to its own maximum, so nights overlap and are kept
whole; chaining them is a later reader's job, stated where it is done. The
panel is the probe's consumer-brand list (brand words people search, the
ticker beside each is a label only). Gate 2 (search inflections vs reported
revenue, filed 2026-07-05) is NOT run here and nothing here claims it.

TERMS: Google Trends has no public licence for redistribution; this archive
is internal research only and is not served on /api/v1 (MONETIZATION
TRIPWIRE: any sold surface needs its own terms check first).

The last stdout line is one JSON object for the scheduler:
  {"status": "ok"|"error"|"skipped", "ok": n, "of": 20, "met_bar": bool,
   "stopped_at_429": term|null, "nights": n, "nights_met_bar": n, ...}
"ok" means >= ACCESS_BAR of the panel came back. Below the bar is "error" so
the Pipeline health row says it, with the reason.

Run:
  python3 gtrends_archive_job.py --run [--out-root DIR] [--spacing 5]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import resource
import sys
import time

OUT_SUBDIR = os.path.join("datacore_archive", "gtrends")
LAST_RUN = "_last_run.json"
TIMEFRAME = "today 3-m"
GEO = "US"
SPACING_S = 5.0
# The probe's own pass bar (scripts/gtrends_probe.py PASS_CRITERION): >= 80%
# of the panel in a round.
ACCESS_BAR = 0.8

# The probe's panel, unchanged (scripts/gtrends_probe.py PANEL): small/mid-cap
# consumer brands, searched by brand word. The ticker is a label only.
PANEL = [
    ("BARK", "barkbox"), ("WRBY", "warby parker"), ("FIGS", "figs scrubs"),
    ("OLPX", "olaplex"), ("CAVA", "cava restaurant"), ("DNUT", "krispy kreme"),
    ("GRPN", "groupon"), ("REAL", "the realreal"), ("LOVE", "lovesac"),
    ("PRPL", "purple mattress"), ("YETI", "yeti cooler"), ("CROX", "crocs"),
    ("SFIX", "stitch fix"), ("WW", "weightwatchers"), ("CHWY", "chewy"),
    ("ELF", "elf cosmetics"), ("SG", "sweetgreen"), ("PTON", "peloton"),
    ("BYND", "beyond meat"), ("WEN", "wendys"),
]


def is_rate_limited(err: BaseException) -> bool:
    """pytrends raises TooManyRequestsError (4.9) or a ResponseError whose
    text carries the code; either way the text names 429."""
    name = type(err).__name__
    return name == "TooManyRequestsError" or "429" in str(err)


def default_client():
    from pytrends.request import TrendReq
    # NO retries kwarg: pytrends builds urllib3 Retry with the v1-only
    # `method_whitelist` argument when retries > 0 (TypeError before any
    # request; found by the 2026-07-05 probe).
    return TrendReq(hl="en-US", tz=0, timeout=(10, 30))


def pull_term(client, term: str) -> list:
    """One term's series: [[YYYY-MM-DD, value, is_partial], ...]."""
    client.build_payload([term], timeframe=TIMEFRAME, geo=GEO)
    df = client.interest_over_time()
    if df is None or len(df) == 0 or term not in df.columns:
        raise ValueError("empty response")
    partial = df["isPartial"].tolist() if "isPartial" in df.columns else [False] * len(df)
    out = []
    for ts, v, p in zip(df.index, df[term].tolist(), partial):
        out.append([ts.strftime("%Y-%m-%d"), int(v), bool(p)])
    return out


def pull_night(client, panel=PANEL, spacing_s: float = SPACING_S, sleep=time.sleep) -> dict:
    terms, errors = {}, {}
    stopped = None
    for i, (ticker, term) in enumerate(panel):
        if stopped is not None:
            errors[term] = "not tried (stopped at the first 429)"
            continue
        try:
            terms[term] = {"ticker": ticker, "points": pull_term(client, term)}
        except Exception as e:  # noqa: BLE001 — every failure is data for the access record
            errors[term] = f"{type(e).__name__}: {str(e)[:120]}"
            if is_rate_limited(e):
                stopped = term
        if i < len(panel) - 1 and stopped is None:
            sleep(spacing_s)
    return {"terms": terms, "errors": errors, "stopped_at_429": stopped}


def access_record(daily_dir: str, panel_size: int = len(PANEL)) -> dict:
    """daily_dir holds one <date>.jsonl per night (one JSON line each)."""
    """Nights on file and nights that met the bar, from the files themselves."""
    nights = met = unreadable = 0
    names = sorted(n for n in os.listdir(daily_dir) if n.endswith(".jsonl") and not n.startswith("_")) if os.path.isdir(daily_dir) else []
    for n in names:
        try:
            with open(os.path.join(daily_dir, n)) as f:
                d = json.load(f)
        except (OSError, ValueError) as e:
            # Counted and named, not dropped: a corrupt night is not a night on record.
            unreadable += 1
            print(f"[gtrends_archive] unreadable {n}: {type(e).__name__}", file=sys.stderr)
            d = None
        if d is None:
            continue
        nights += 1
        if len(d.get("terms", {})) >= ACCESS_BAR * panel_size:
            met += 1
    return {"nights": nights, "nights_met_bar": met, "unreadable_files": unreadable}


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def run(out_root: str, code_version: str, client_factory=None,
        spacing_s: float = SPACING_S, now: dt.datetime | None = None, sleep=time.sleep) -> dict:
    t0 = time.time()
    now = now or dt.datetime.now(dt.timezone.utc)
    day = now.strftime("%Y-%m-%d")
    daily_dir = out_root
    os.makedirs(daily_dir, exist_ok=True)
    fp = os.path.join(daily_dir, f"{day}.jsonl")
    if os.path.exists(fp):
        rec = access_record(daily_dir)
        return {"status": "skipped", "reason": f"{day} already on file", "day": day, **rec,
                "elapsed_s": round(time.time() - t0, 1), "peak_rss_mb": _peak_rss_mb()}

    # Resolved at call time (not bound as a default) so a test's patch holds.
    night = pull_night((client_factory or default_client)(), spacing_s=spacing_s, sleep=sleep)
    ok = len(night["terms"])
    met = ok >= ACCESS_BAR * len(PANEL)
    doc = {
        "pulled_at": now.isoformat(), "code_version": code_version, "source": "Google Trends (unofficial endpoint via pytrends)",
        "timeframe": TIMEFRAME, "geo": GEO, "spacing_s": spacing_s, "panel_size": len(PANEL),
        "met_bar": met, **night,
    }
    tmp = fp + ".tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(doc, separators=(",", ":")) + "\n")
    os.replace(tmp, fp)
    rec = access_record(daily_dir)
    summary = {
        "status": "ok" if met else "error", "day": day, "ok": ok, "of": len(PANEL), "met_bar": met,
        "stopped_at_429": night["stopped_at_429"],
        "first_errors": dict(list(night["errors"].items())[:3]),
        **rec, "elapsed_s": round(time.time() - t0, 1), "peak_rss_mb": _peak_rss_mb(),
    }
    if not met:
        summary["reason"] = f"{ok}/{len(PANEL)} terms (bar {int(ACCESS_BAR * 100)}%)" + (
            f", stopped at the first 429 on '{night['stopped_at_429']}'" if night["stopped_at_429"] else "")
    with open(os.path.join(out_root, LAST_RUN), "w") as f:
        json.dump({"finished_at": dt.datetime.now(dt.timezone.utc).isoformat(), **summary}, f)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="store_true", required=True)
    ap.add_argument("--nice", type=int, default=0)
    ap.add_argument("--code-version", default="unknown")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--spacing", type=float, default=SPACING_S)
    a = ap.parse_args(argv)
    if a.nice:
        try:
            os.nice(a.nice)
        except OSError as e:
            print(f"[gtrends_archive] os.nice failed: {e}", file=sys.stderr)
    data_dir = os.environ.get("DATA_DIR") or ("/data/voltrade" if os.path.exists("/data") else "/tmp")
    out_root = a.out_root or os.path.join(data_dir, OUT_SUBDIR)
    try:
        out = run(out_root, a.code_version, spacing_s=a.spacing)
    except Exception as e:  # noqa: BLE001 — one JSON line for the scheduler
        out = {"status": "error", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
    print(json.dumps(out))
    return 0 if out["status"] != "error" else 1


if __name__ == "__main__":
    sys.exit(main())
