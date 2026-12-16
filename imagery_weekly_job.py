#!/usr/bin/env python3
"""imagery_weekly_job.py — the weekly imagery refresh + GRID VISION retrain
attempt (Map Master Prompt Part 18; owner chose WEEKLY, 2026-12-15).

Run by server/imageryWeekly.ts once per ISO week (Saturday 16:00-22:00 ET)
from the repo root: the production image ships root *.py and never scripts/
(test_production_image_imports.py), so this file imports nothing from
scripts/ and uses the standard library only. A session can run the same job
WITH the session-side gates injected: scripts/imagery_weekly_session.py.

STEPS (each returns {step, status: ok|skipped|error, detail, ...}; one step's
failure never stops the others):

  sentinel2_captures  Free, keyless. For every watched site
                      (datacore/sites/strategic_sites.json, staged into
                      dist/datacore/ by script/build.ts) ask Element84
                      earth-search STAC for Sentinel-2 L2A scenes since that
                      site's newest recorded capture (minus an overlap) and
                      append each new scene's capture date, cloud cover and
                      tile to <out>/captures.jsonl (dedup by site + scene).
                      Metadata only: no pixels are read here.
  gibs_polar          The NASA GIBS polar imagery is already re-baked every
                      6 h in-process (server/polarImagery.ts); this step
                      records the newest baked date per pole and errors when
                      it is older than POLAR_STALE_DAYS (the bake stopped).
  cushing_tankfill    NOT run by this job, stated every run: the Cushing
                      tank-fill refresh (scripts/sentinel2_refresh.py) needs
                      rasterio/tifffile and writes the git-versioned
                      datacore/sentinel2 archive; neither is in the
                      production image. It stays session-run.
  gridvision_retrain  Only through the existing cost-cap gate (authorize_job
                      in scripts/runpod_budget.py, injected by the session
                      wrapper). No RUNPOD_API_KEY -> "skipped: no RunPod key
                      in this runtime". No gate or no readable spend ledger
                      -> skipped (never authorize against an unknown
                      balance). Authorized -> recorded; the LAUNCH is not
                      wired into this job (see LAUNCH_NOT_WIRED).
  gridvision_keep     Only when a candidate result is given: the new model
                      is kept only if it beats the old on the held-out set
                      (keep_decision: the leaderboard's own regression_check
                      on every "holdout:<region>" key that has a prior).

Every run appends one line to <out>/runs.jsonl (the run ledger) and, when a
candidate is kept, writes <out>/champion.json. Prints a one-line JSON summary
as its LAST stdout line (the server parses it).

Raw public metadata; nothing here is read by a trading path.
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "imagery_weekly_run/1"
STAC_SEARCH = "https://earth-search.aws.element84.com/v1/search"
STAC_COLLECTION = "sentinel-2-l2a"
STAC_SOURCE = "Element84 earth-search, sentinel-2-l2a (Copernicus Sentinel data, free and open)"
USER_AGENT = "voltrade-imagery-weekly/1"
SITE_HALF_DEG = 0.012       # ~1.3 km half-window, the same AOI as sentinel2_tankfill.py
OVERLAP_DAYS = 5            # re-ask a few days back; captures dedup by site + scene
FIRST_LOOKBACK_DAYS = 14    # a site with no capture recorded yet
STAC_LIMIT = 100
STAC_TIMEOUT_S = 30
STAC_SPACING_S = 1.0
POLAR_STALE_DAYS = 3        # the polar bake runs every 6 h; 3 days without a new date = stopped
HOLDOUT_PREFIX = "holdout:"

# The retrain the gate is asked about: the shape of every GRID VISION run on
# record (RTX 4090 community at $0.34/h, 4 h cap = $1.36 worst case; the Phase B
# pre-validation, research/grid_vision_phaseb.md), inside the owner's "about
# $1-2 a run".
RETRAIN_SPEC = {"gpu": "NVIDIA GeForce RTX 4090", "hourly": 0.34, "max_hours": 4.0,
                "workload": "grid-detector-weekly"}
LAUNCH_NOT_WIRED = ("launch not performed: a RunPod launch needs the launcher's watchdog "
                    "(scripts/runpod_launch.py, run from a session, Option A) and a git "
                    "checkout for the result branch; neither runs inside this job")


def _utc(now):
    return now.strftime("%Y-%m-%dT%H:%M:%SZ")


def default_out_dir(env=None):
    env = os.environ if env is None else env
    base = env.get("DATA_DIR") or ("/data/voltrade" if os.path.exists("/data") else "/tmp")
    return os.path.join(base, "imagery_weekly")


def sites_path(root=ROOT):
    """The watched-site list: the repo copy in a checkout, the dist/ copy in the image."""
    direct = os.path.join(root, "datacore", "sites", "strategic_sites.json")
    if os.path.exists(direct):
        return direct
    return os.path.join(root, "dist", "datacore", "sites", "strategic_sites.json")


def load_sites(path):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    return [s for s in d.get("sites", [])
            if isinstance(s.get("lat"), (int, float)) and isinstance(s.get("lon"), (int, float)) and s.get("id")]


def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as e:
                print(f"[imagery_weekly] malformed line {n} in {path}: {e}", file=sys.stderr)
    return rows


def append_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")


# ── sentinel2_captures (pure helpers) ──────────────────────────────────────

def site_since(captures, site_id, today, overlap=OVERLAP_DAYS, first_lookback=FIRST_LOOKBACK_DAYS):
    """ISO date to ask STAC from: the site's newest capture minus the overlap,
    or `first_lookback` days back for a site never recorded. Pure."""
    dates = [c.get("date") for c in captures if c.get("site") == site_id and c.get("date")]
    if not dates:
        return (today - timedelta(days=first_lookback)).isoformat()
    return (datetime.strptime(max(dates), "%Y-%m-%d").date() - timedelta(days=overlap)).isoformat()


def stac_body(site, since, until, half=SITE_HALF_DEG, limit=STAC_LIMIT):
    """The STAC /search body for one site. Pure."""
    lon, lat = float(site["lon"]), float(site["lat"])
    return {
        "collections": [STAC_COLLECTION],
        "bbox": [round(lon - half, 6), round(lat - half, 6), round(lon + half, 6), round(lat + half, 6)],
        "datetime": f"{since}T00:00:00Z/{until}T23:59:59Z",
        "sortby": [{"field": "properties.datetime", "direction": "asc"}],
        "limit": limit,
    }


def new_captures(features, site_id, known, recorded_at):
    """STAC features -> capture records not already known ((site, scene) pairs).
    Every scene is recorded with its own cloud cover, cloudy ones included:
    the record is when the satellite looked, not whether the view was clear. Pure."""
    out = []
    for f in features or []:
        props = f.get("properties") or {}
        scene, dt = f.get("id"), props.get("datetime")
        if not scene or not isinstance(dt, str) or len(dt) < 10 or (site_id, scene) in known:
            continue
        cc = props.get("eo:cloud_cover")
        out.append({
            "site": site_id, "scene": scene, "captured_at": dt, "date": dt[:10],
            "cloud_pct": round(float(cc), 2) if isinstance(cc, (int, float)) and math.isfinite(cc) else None,
            "platform": props.get("platform"),
            "tile": props.get("s2:mgrs_tile") or props.get("grid:code"),
            "source": STAC_SOURCE, "recorded_at": recorded_at,
        })
        known.add((site_id, scene))
    return out


def stac_fetch(body, timeout=STAC_TIMEOUT_S):
    req = urllib.request.Request(STAC_SEARCH, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", "user-agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r).get("features", [])


def sentinel2_step(out_dir, now, fetch=stac_fetch, sites_file=None, spacing_s=STAC_SPACING_S, sleep=time.sleep):
    path = sites_file or sites_path()
    try:
        sites = load_sites(path)
    except (OSError, ValueError) as e:
        return {"step": "sentinel2_captures", "status": "error", "detail": f"watched-site list unreadable ({path}): {e}"}
    if not sites:
        return {"step": "sentinel2_captures", "status": "error", "detail": f"no watched sites in {path}"}
    cap_path = os.path.join(out_dir, "captures.jsonl")
    captures = read_jsonl(cap_path)
    known = {(c.get("site"), c.get("scene")) for c in captures}
    today, stamp = now.date(), _utc(now)
    added, failed, newest = [], [], {}
    for i, site in enumerate(sites):
        if i and spacing_s:
            sleep(spacing_s)
        try:
            feats = fetch(stac_body(site, site_since(captures, site["id"], today), today.isoformat()))
        except Exception as e:  # one site's outage never stops the others; named in the detail
            failed.append(f"{site['id']}: {type(e).__name__}: {str(e)[:80]}")
            continue
        got = new_captures(feats, site["id"], known, stamp)
        added.extend(got)
    if added:
        append_jsonl(cap_path, added)
    for c in captures + added:
        d = c.get("date")
        if d and d > newest.get(c.get("site"), ""):
            newest[c.get("site")] = d
    status = "error" if failed else "ok"
    lead = f"{len(failed)}/{len(sites)} sites failed ({'; '.join(failed)[:160]}); " if failed else ""
    newest_all = max(newest.values()) if newest else None
    detail = f"{lead}{len(added)} new captures over {len(sites)} watched sites, newest {newest_all or 'none'}"
    return {"step": "sentinel2_captures", "status": status, "detail": detail,
            "new_captures": len(added), "sites": len(sites), "newest_by_site": newest}


# ── gibs_polar ──────────────────────────────────────────────────────────────

def polar_newest(names):
    """{"north_map": "2026-12-15", ...} from polar_imagery filenames
    ({pole}_{variant}_{date}.jpg with its .json beside it). Pure."""
    names = set(names)
    out = {}
    for n in names:
        if not n.endswith(".json"):
            continue
        parts = n[:-5].split("_")
        if len(parts) != 3 or parts[0] not in ("north", "south") or f"{n[:-5]}.jpg" not in names:
            continue
        key = f"{parts[0]}_{parts[1]}"
        if parts[2] > out.get(key, ""):
            out[key] = parts[2]
    return out


def gibs_polar_step(polar_dir, now, stale_days=POLAR_STALE_DAYS):
    try:
        names = os.listdir(polar_dir)
    except OSError:
        return {"step": "gibs_polar", "status": "skipped",
                "detail": f"no polar imagery store in this runtime ({polar_dir})"}
    newest = polar_newest(names)
    if not newest:
        return {"step": "gibs_polar", "status": "error", "detail": "polar store holds no baked image"}
    oldest_newest = min(newest.values())
    age = (now.date() - datetime.strptime(oldest_newest, "%Y-%m-%d").date()).days
    detail = "NASA GIBS polar bake (every 6 h, polarImagery.ts): " + ", ".join(f"{k} {v}" for k, v in sorted(newest.items()))
    if age > stale_days:
        return {"step": "gibs_polar", "status": "error", "detail": f"STALE {age}d: {detail}", "newest": newest}
    return {"step": "gibs_polar", "status": "ok", "detail": detail, "newest": newest}


def cushing_step():
    return {"step": "cushing_tankfill", "status": "skipped",
            "detail": "session-run: scripts/sentinel2_refresh.py needs rasterio and the git-versioned "
                      "datacore/sentinel2 archive, neither in the production image"}


# ── gridvision_retrain (the cost-cap gate is injected) ──────────────────────

def retrain_step(env, authorize=None, load_ledger=None, spec=None):
    """Ask the existing cost-cap gate whether this week's retrain may launch.
    `authorize` is runpod_budget.authorize_job and `load_ledger` returns the
    spend ledger's rows, or None when the ledger cannot be read; both come
    from the session wrapper. Never launches (LAUNCH_NOT_WIRED)."""
    spec = dict(RETRAIN_SPEC if spec is None else spec)
    if not env.get("RUNPOD_API_KEY"):
        return {"step": "gridvision_retrain", "status": "skipped", "detail": "skipped: no RunPod key in this runtime"}
    if authorize is None or load_ledger is None:
        return {"step": "gridvision_retrain", "status": "skipped",
                "detail": "skipped: the cost-cap gate (scripts/runpod_budget.py) and its spend ledger are "
                          "session-side, not in this runtime; never authorize against an unknown balance"}
    rows = load_ledger()
    if rows is None:
        return {"step": "gridvision_retrain", "status": "skipped",
                "detail": "skipped: spend ledger unreadable; never authorize against an unknown balance"}
    auth = authorize(rows, spec["gpu"], spec["hourly"], spec["max_hours"])
    if not auth.get("authorized"):
        return {"step": "gridvision_retrain", "status": "skipped", "authorized": False, "gate": auth,
                "detail": f"refused by the cost-cap gate ({auth.get('reason')}): {auth.get('detail')}"}
    return {"step": "gridvision_retrain", "status": "skipped", "authorized": True, "gate": auth, "spec": spec,
            "detail": f"authorized by the cost-cap gate ({auth.get('detail')}); {LAUNCH_NOT_WIRED}"}


# ── gridvision_keep: the held-out gate ──────────────────────────────────────

def keep_decision(records, candidate, regression_check, metric="map50"):
    """Keep the new model only if it beats the old on the held-out set.

    Held-out = every "holdout:<region>" eval key the candidate measured (an
    image split shares scenes' regions with training and is not held out).
    Each is compared by the leaderboard's own regression_check against the
    best prior model on that key. Kept only when at least one held-out key has
    a prior to beat, and EVERY such key reads "improved" — within noise,
    regression and suspicious_jump (investigate a leaky eval first) all keep
    the old model. A key with no prior ("baseline") is reported, not counted."""
    metrics = (candidate or {}).get("metrics") or {}
    verdicts = []
    for key in sorted(metrics):
        if not key.startswith(HOLDOUT_PREFIX):
            continue
        v = (metrics[key] or {}).get(metric)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            verdicts.append(regression_check(records, key, float(v), metric))
    comparable = [v for v in verdicts if v.get("status") != "baseline"]
    if not verdicts:
        return {"keep": False, "reason": f"no held-out {metric} in the candidate", "verdicts": verdicts}
    if not comparable:
        return {"keep": False, "reason": "no prior model on these held-out keys to beat", "verdicts": verdicts}
    losing = [v for v in comparable if v.get("status") != "improved"]
    if losing:
        return {"keep": False, "verdicts": verdicts,
                "reason": "; ".join(f"{v['eval_key']} {v['status']}" for v in losing)}
    return {"keep": True, "verdicts": verdicts,
            "reason": "; ".join(f"{v['eval_key']} {v['detail']}" for v in comparable)}


def keep_step(out_dir, now, candidate, records, regression_check):
    if candidate is None:
        return {"step": "gridvision_keep", "status": "skipped", "detail": "no candidate model this run (no retrain ran)"}
    if regression_check is None or records is None:
        return {"step": "gridvision_keep", "status": "error",
                "detail": "a candidate was given but the leaderboard gate is not in this runtime"}
    d = keep_decision(records, candidate, regression_check)
    ver = candidate.get("version") or "?"
    if d["keep"]:
        champ = {"version": ver, "job": candidate.get("job"), "metrics": candidate.get("metrics"),
                 "decided_at": _utc(now), "reason": d["reason"]}
        os.makedirs(out_dir, exist_ok=True)
        tmp = os.path.join(out_dir, "champion.json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(champ, fh, indent=2, sort_keys=True)
        os.replace(tmp, os.path.join(out_dir, "champion.json"))
    return {"step": "gridvision_keep", "status": "ok", "keep": d["keep"], "verdicts": d["verdicts"],
            "detail": f"{ver} {'KEPT' if d['keep'] else 'not kept'}: {d['reason']}"}


# ── run ─────────────────────────────────────────────────────────────────────

def overall_status(steps):
    sts = [s.get("status") for s in steps]
    if "error" in sts:
        return "error"
    return "ok" if "ok" in sts else "skipped"


def iso_week(d):
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def run(out_dir, env=None, now=None, fetch=stac_fetch, sites_file=None, polar_dir=None,
        authorize=None, load_ledger=None, candidate=None, board=None, regression_check=None,
        runtime="server", sleep=time.sleep):
    env = os.environ if env is None else env
    now = now or datetime.now(timezone.utc)
    t0 = time.time()
    steps = []
    for fn in (lambda: sentinel2_step(out_dir, now, fetch=fetch, sites_file=sites_file, sleep=sleep),
               lambda: gibs_polar_step(polar_dir or os.path.join(os.path.dirname(out_dir), "polar_imagery"), now),
               cushing_step,
               lambda: retrain_step(env, authorize=authorize, load_ledger=load_ledger),
               lambda: keep_step(out_dir, now, candidate, board, regression_check)):
        try:
            steps.append(fn())
        except Exception as e:  # a step that crashes is an error row, never a silent gap
            steps.append({"step": "unknown", "status": "error", "detail": f"{type(e).__name__}: {str(e)[:160]}"})
    status = overall_status(steps)
    line = {"schema": SCHEMA, "at": _utc(now), "week": iso_week(now.date()), "runtime": runtime,
            "status": status, "elapsed_s": round(time.time() - t0, 1),
            "detail": " | ".join(f"{s['step']} {s['status']}: {s.get('detail', '')}" for s in steps),
            "steps": steps}
    append_jsonl(os.path.join(out_dir, "runs.jsonl"), [line])
    return line


def summary_line(line):
    """The one-line stdout summary the server parses (steps without bulky fields)."""
    slim = [{k: v for k, v in s.items() if k in ("step", "status", "detail", "authorized", "keep", "new_captures")}
            for s in line["steps"]]
    return json.dumps({"status": line["status"], "week": line["week"], "elapsed_s": line["elapsed_s"], "steps": slim})


def main(argv=None):
    ap = argparse.ArgumentParser(description="weekly imagery refresh + GRID VISION retrain attempt")
    ap.add_argument("--run", action="store_true", help="run the job (without it, print the plan and exit)")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    out_dir = a.out_dir or default_out_dir()
    if not a.run:
        print(f"would run: sentinel2_captures, gibs_polar, cushing_tankfill (stated skip), gridvision_retrain, "
              f"gridvision_keep -> {out_dir}")
        return 0
    line = run(out_dir)
    print(summary_line(line))
    return 1 if line["status"] == "error" else 0


if __name__ == "__main__":
    sys.exit(main())
