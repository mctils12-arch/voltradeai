#!/usr/bin/env python3
"""
nasr_refresh_job.py — the nightly FAA NASR 28-day cycle refresh, run by the
server (server/nasrRefresh.ts) on the Railway volume. GridVision overhaul,
after G.3 (2026-12-06).

WHY: the bundled NASR tables (datacore/aircraft/nasr_fixes.json,
nasr_airways.json, nasr_atc.json) were refreshed only when a session ran
scripts/refresh_nasr.py and committed the result. They sat 9 days behind
before #1945 (2026-12-05), and research_state_check's nasr_cycle WARN is the
only thing that noticed. The builders now live at the repo root (the image
ships root *.py only) and this job runs them on the server.

WHAT IT DOES, for the cycle in effect and the next one (the FAA posts a cycle's
bundle about four weeks early: 2026-12-24's was up on 2026-11-25):
  1. a cycle whose directory is already complete is left alone ("present");
  2. otherwise downloads https://nfdc.faa.gov/webContent/28DaySub/extra/
     <d>_<Mon>_<yyyy>_CSV.zip (about 22 MB, capped at MAX_ZIP_BYTES) and
     extracts only the six CSVs the builders read (refused when they unpack
     past MAX_CSV_BYTES: the volume it unpacks on also holds the archives);
  3. runs the three builders into <cycle>.part/ (build_nasr_atc's own checks
     on known airports and ARTCC rings stay on);
  4. accepts the build only if the fix table names that cycle and the fix,
     airway and airport counts are at least MIN_SHARE of the bundled copy's;
     otherwise deletes it ("rejected");
  5. renames <cycle>.part/ to <cycle>/ and writes complete.json last. The
     server serves a cycle only when complete.json is there.
A next cycle the FAA has not posted yet is "not_posted", not an error. Keeps
the newest KEEP_CYCLES complete cycles and deletes older ones.

The server (server/nasrTables.ts) serves, per table, the newest complete
cycle that is IN EFFECT and newer than the bundled copy, so a cycle staged
ahead is never served early. The bundled files stay the cold-start copy and
the rollback (VOLTRADE_NASR_REFRESH=0 makes the server ignore the volume).

OUTPUT: <out-root>/<YYYY-MM-DD>/{nasr_fixes,nasr_airways,nasr_atc}.json +
complete.json, <out-root>/last_run.json. The last stdout line is one JSON
object (the scheduler reads it). FAA NASR is US-government public domain;
the tables are the same builders' output a session-run refresh writes.

Run:
  python3 nasr_refresh_job.py --run --out-root DIR [--bundled-dir DIR] [--nice 19] [--max-rss-mb N]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import resource
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

import build_nasr_airways
import build_nasr_atc
import build_nasr_fixes

ANCHOR = dt.date(2026, 10, 1)  # a known NASR effective date; cycles are 28 days (scripts/refresh_nasr.py)
URL = "https://nfdc.faa.gov/webContent/28DaySub/extra/{d:%d}_{m}_{d:%Y}_CSV.zip"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
UA = "voltradeai-datacore/1.0 (+https://voltradeai.com)"
CSVS = ("FIX_BASE.csv", "NAV_BASE.csv", "AWY_BASE.csv", "APT_BASE.csv", "FRQ.csv", "ARB_SEG.csv")
FILES = ("nasr_fixes.json", "nasr_airways.json", "nasr_atc.json")
MAX_ZIP_BYTES = 80 * 1024 * 1024
MAX_CSV_BYTES = 400 * 1024 * 1024   # the six CSVs unpacked; 2026-11-26 measured 29.9 MB. The volume also holds the archives.
MIN_SHARE = 0.9
KEEP_CYCLES = 3
TIMEOUT_S = 180


def cycle_in_effect(today: dt.date) -> dt.date:
    return ANCHOR + dt.timedelta(days=((today - ANCHOR).days // 28) * 28)


def bundle_url(cycle: dt.date) -> str:
    return URL.format(d=cycle, m=MONTHS[cycle.month - 1])


def counts(d: str) -> dict:
    """fixes, airway ids and ATC airports in a directory holding the three tables."""
    out = {}
    with open(os.path.join(d, "nasr_fixes.json")) as f:
        j = json.load(f)
        out["fix_cycle"] = j.get("cycle")
        out["fixes"] = len(j.get("fixes") or {})
    with open(os.path.join(d, "nasr_airways.json")) as f:
        j = json.load(f)
        out["airway_cycle"] = j.get("cycle")
        out["airways"] = len(j.get("airways") or {})
    with open(os.path.join(d, "nasr_atc.json")) as f:
        out["atc_airports"] = len(json.load(f).get("airports") or [])
    return out


def bundled_dir(arg: str | None) -> str | None:
    here = os.path.dirname(os.path.abspath(__file__))
    for d in ([arg] if arg else []) + [os.path.join(here, "datacore", "aircraft"), os.path.join(here, "dist", "datacore", "aircraft")]:
        if d and all(os.path.exists(os.path.join(d, f)) for f in FILES):
            return d
    return None


def fetch(url: str, dest: str, opener=urllib.request.urlopen) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    n = 0
    with opener(req, timeout=TIMEOUT_S) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            n += len(chunk)
            if n > MAX_ZIP_BYTES:
                raise ValueError(f"bundle larger than {MAX_ZIP_BYTES} bytes")
            f.write(chunk)
    return n


def build_cycle(cycle: dt.date, root: str, baseline: dict | None, opener=urllib.request.urlopen, atc_check: bool = True) -> dict:
    """One cycle: present / not_posted / built / rejected / error."""
    final = os.path.join(root, cycle.isoformat())
    if os.path.exists(os.path.join(final, "complete.json")):
        return {"status": "present"}
    part = final + ".part"
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(part, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        zp = os.path.join(tmp, "bundle.zip")
        try:
            size = fetch(bundle_url(cycle), zp, opener)
        except urllib.error.HTTPError as e:
            shutil.rmtree(part, ignore_errors=True)
            if e.code in (403, 404):
                return {"status": "not_posted", "reason": f"HTTP {e.code} for {bundle_url(cycle)}"}
            return {"status": "error", "reason": f"HTTP {e.code} for {bundle_url(cycle)}"}
        src = os.path.join(tmp, "csv")
        os.makedirs(src)
        with zipfile.ZipFile(zp) as z:
            names = {os.path.basename(n): n for n in z.namelist()}
            missing = [c for c in CSVS if c not in names]
            if missing:
                shutil.rmtree(part, ignore_errors=True)
                return {"status": "rejected", "reason": f"bundle lacks {', '.join(missing)}"}
            declared = sum(z.getinfo(names[c]).file_size for c in CSVS)
            if declared > MAX_CSV_BYTES:
                shutil.rmtree(part, ignore_errors=True)
                return {"status": "rejected", "reason": f"the six CSVs unpack to {declared} bytes (limit {MAX_CSV_BYTES})"}
            for c in CSVS:   # zipfile never yields more than an entry's declared size
                with z.open(names[c]) as fin, open(os.path.join(src, c), "wb") as fout:
                    shutil.copyfileobj(fin, fout)
        os.remove(zp)
        build_nasr_fixes.main(src, out=os.path.join(part, "nasr_fixes.json"))
        build_nasr_airways.main(src, out=os.path.join(part, "nasr_airways.json"))
        build_nasr_atc.main(src, out=os.path.join(part, "nasr_atc.json"), check=atc_check)
    c = counts(part)
    why = []
    if c["fix_cycle"] != cycle.isoformat():
        why.append(f"fix table names cycle {c['fix_cycle']}, not {cycle.isoformat()}")
    if baseline:
        for k in ("fixes", "airways", "atc_airports"):
            if c[k] < MIN_SHARE * baseline[k]:
                why.append(f"{k} {c[k]} < {int(MIN_SHARE * 100)}% of the bundled {baseline[k]}")
    if why:
        shutil.rmtree(part, ignore_errors=True)
        return {"status": "rejected", "reason": "; ".join(why), **c}
    shutil.rmtree(final, ignore_errors=True)
    os.replace(part, final)
    meta = {"cycle": cycle.isoformat(), "built": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "bundle_bytes": size, **c}
    with open(os.path.join(final, "complete.json.tmp"), "w") as f:
        json.dump(meta, f)
    os.replace(os.path.join(final, "complete.json.tmp"), os.path.join(final, "complete.json"))
    return {"status": "built", **c}


def prune(root: str, keep: int = KEEP_CYCLES) -> list[str]:
    dirs = sorted(d for d in os.listdir(root) if len(d) == 10 and d[4] == "-" and os.path.exists(os.path.join(root, d, "complete.json")))
    gone = dirs[:-keep] if len(dirs) > keep else []
    for d in gone:
        shutil.rmtree(os.path.join(root, d), ignore_errors=True)
    for d in os.listdir(root):  # a .part left by a killed run
        if d.endswith(".part"):
            shutil.rmtree(os.path.join(root, d), ignore_errors=True)
    return gone


def run(root: str, today: dt.date, bundled: str | None, opener=urllib.request.urlopen, atc_check: bool = True) -> dict:
    os.makedirs(root, exist_ok=True)
    t0 = time.time()
    baseline = counts(bundled) if bundled else None
    cur = cycle_in_effect(today)
    nxt = cur + dt.timedelta(days=28)
    cycles = {}
    for c in (cur, nxt):
        try:
            cycles[c.isoformat()] = build_cycle(c, root, baseline, opener, atc_check)
        except Exception as e:  # one cycle's failure never stops the other
            shutil.rmtree(os.path.join(root, c.isoformat() + ".part"), ignore_errors=True)
            cycles[c.isoformat()] = {"status": "error", "reason": f"{type(e).__name__}: {str(e)[:160]}"}
    pruned = prune(root)
    bad = [k for k, v in cycles.items() if v["status"] in ("error", "rejected")]
    out = {
        "status": "error" if bad else "ok",
        "in_effect": cur.isoformat(), "next": nxt.isoformat(), "cycles": cycles, "pruned": pruned,
        "bundled": (baseline or {}).get("fix_cycle"),
        "elapsed_s": round(time.time() - t0, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    with open(os.path.join(root, "last_run.json.tmp"), "w") as f:
        json.dump(out, f)
    os.replace(os.path.join(root, "last_run.json.tmp"), os.path.join(root, "last_run.json"))
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--bundled-dir")
    ap.add_argument("--nice", type=int, default=0)
    ap.add_argument("--max-rss-mb", type=int, default=0)
    a = ap.parse_args(argv)
    if not a.run:
        ap.print_help()
        return 2
    if a.nice:
        os.nice(a.nice)
    if a.max_rss_mb:
        lim = a.max_rss_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (lim * 4, lim * 4))  # address space, generous over RSS
    try:
        out = run(a.out_root, dt.datetime.now(dt.timezone.utc).date(), bundled_dir(a.bundled_dir))
    except Exception as e:
        out = {"status": "error", "reason": f"{type(e).__name__}: {str(e)[:200]}", "cycles": {}}
    print(json.dumps(out))
    return 0 if out["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
