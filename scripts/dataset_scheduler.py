#!/usr/bin/env python3
"""
dataset_scheduler.py — the cadence scheduler for BUILT map datasets (/data map
work order Part 2, piece 4).

Each dataset declares how often it should be rebuilt (datacore/datasets.json
rebuild_every_h) and how long one rebuild may run (budget_s). This one
scheduler decides what is due, runs it within its budget, and records the
outcome. It is a CLI run by a session or a scheduled routine, NEVER by the web
server: the builders fetch whole registers and run tippecanoe, the production
image carries neither scripts/ nor a place to publish, and nothing heavy may
touch the server's event loop. The server only READS what this records (the
last run per dataset, in datacore/dataset_manifests.json) into the freshness
table's row for the dataset.

    python3 scripts/dataset_scheduler.py plan                 # what is due and why (changes nothing)
    python3 scripts/dataset_scheduler.py run [--only ID] [--max N] [--work DIR] [--total-budget-s S]

DUE (pure, `due()`):
  * a repo dataset with no served manifest — due at once ("never built");
  * the served version's built_at is older than rebuild_every_h;
  * a tileset (storage "r2") is judged from a manifest handed in with --tilesets FILE
    ({"tilesets": {id: manifest}}, the GET /api/data/tilesets answer); without one it is
    "unknown" and never run blind;
  * after a failed run, the dataset waits RETRY_AFTER_H[outcome] before it is due again
    (a refused build is not retried for a day: the shrink guard said no, and asking again
    an hour later mostly asks the same upstream).
  Most overdue first.

RUN (`run_one()`): the builder (with its declared builder_args) in a subprocess at
nice 10, with --cache <work>/<id> so an interrupted build resumes, killed at budget_s.
The outcome is read from what the build recorded, never inferred from the exit code
alone:
  published  the served manifest's version changed
  unchanged  the build ran clean and the bytes were identical (nothing new recorded)
  refused    the shrink guard refused (a new entry under `refused` in the index)
  failed     non-zero exit without a refusal (network, parse, a cap)
  timeout    killed at its budget
A tileset is not run here: its build is the lead's tileset_bake.py flow (publishing
needs bucket keys); `plan` still lists it when due.

Every run appends one line to datacore/dataset_runs.jsonl (append-only) and sets
`last_run[<id>]` in datacore/dataset_manifests.json. A failed run's reason is the
end of the builder's error output with credentials removed (`scrub()`): it is
committed and it is shown on the public freshness row.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import dataset_manifest as dm  # noqa: E402

RUNS_PATH = os.path.join(ROOT, "datacore", "dataset_runs.jsonl")
OUTCOMES = ("published", "unchanged", "refused", "failed", "timeout")
RETRY_AFTER_H = {"failed": 6, "timeout": 12, "refused": 24}
STDERR_TAIL = 600


_SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.I)
_SECRET_PARAM = re.compile(r"([?&;\s\"'(]|^)([A-Za-z0-9_.-]*(?:key|token|secret|password|passwd|signature|sig|auth)[A-Za-z0-9_.-]*=)[^&\s\"')]+", re.I)
_BEARER = re.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}", re.I)


def scrub(text, environ=None):
    """A builder's error text with anything that could be a credential removed.

    The reason of a failed run is committed (datacore/dataset_runs.jsonl, the index's last_run)
    and shown on the public freshness row, so it must never carry a key: the value of every
    environment variable whose NAME says key/token/secret/password is cut out, and so is the
    value of any key=/token=/sig= parameter and any Bearer/Basic credential."""
    if not text:
        return text
    env = os.environ if environ is None else environ
    for name, val in env.items():
        if val and len(val) >= 8 and _SECRET_NAME.search(name):
            text = text.replace(val, "[removed]")
    text = _SECRET_PARAM.sub(lambda m: m.group(1) + m.group(2) + "[removed]", text)
    return _BEARER.sub(lambda m: m.group(1) + " [removed]", text)


def _hours(a_ms, b_ms):
    return round((b_ms - a_ms) / 3_600_000, 1)


def _ms(s):
    d = dm.parse_when(s)
    return d.timestamp() * 1000 if d else None


def due(registry, served, last_runs, now_ms, tilesets=None):
    """[{id, due, reason, built_age_h, storage}] for every declared dataset, most overdue first.

    served: {id: manifest} of repo datasets; tilesets: {id: manifest} from the pointers or None;
    last_runs: {id: run record} (the latest run per dataset)."""
    out = []
    for d in registry["datasets"]:
        m = served.get(d["id"]) if d["storage"] == "repo" else (tilesets or {}).get(d["id"])
        lr = last_runs.get(d["id"])
        item = {"id": d["id"], "storage": d["storage"], "due": False, "reason": "", "built_age_h": None,
                "overdue_h": None}
        if d.get("builder") is None or d.get("rebuild_every_h") is None:
            item["reason"] = ("cannot be rebuilt: no builder" if d.get("builder") is None else "not scheduled") + \
                (f" ({d['builder_note']})" if d.get("builder_note") else "")
            out.append(item)
            continue
        if d["storage"] == "r2" and tilesets is None:
            item["reason"] = "unknown: no tileset pointer handed in (--tilesets); never run blind"
            out.append(item)
            continue
        if m is None:
            item.update(due=True, reason="never built: no served manifest", overdue_h=float("inf"))
        else:
            b = _ms(m.get("built_at"))
            age = _hours(b, now_ms) if b is not None else None
            item["built_age_h"] = age
            if age is None:
                item.update(due=True, reason="built_at unreadable", overdue_h=float("inf"))
            elif age > d["rebuild_every_h"]:
                item.update(due=True, reason=f"built {age} h ago; rebuild every {d['rebuild_every_h']} h",
                            overdue_h=round(age - d["rebuild_every_h"], 1))
            else:
                item["reason"] = f"built {age} h ago; next due in {round(d['rebuild_every_h'] - age, 1)} h"
        if item["due"] and lr and lr.get("outcome") in RETRY_AFTER_H:
            f = _ms(lr.get("finished_at"))
            wait = RETRY_AFTER_H[lr["outcome"]]
            if f is not None and _hours(f, now_ms) < wait:
                item.update(due=False, reason=f"last run {lr['outcome']} {_hours(f, now_ms)} h ago; retry after {wait} h")
        out.append(item)
    out.sort(key=lambda x: (not x["due"], -(x["overdue_h"] or 0), x["id"]))
    return out


def classify(before_version, after_index, dataset_id, before_refused_version, exit_code, timed_out):
    """The outcome, from what the build recorded."""
    if timed_out:
        return "timeout"
    now = (after_index.get("datasets") or {}).get(dataset_id)
    ref = (after_index.get("refused") or {}).get(dataset_id)
    if ref and ref.get("version") != before_refused_version:
        return "refused"
    if exit_code != 0:
        return "failed"
    if now and now.get("version") != before_version:
        return "published"
    return "unchanged"


def run_one(decl, *, work_dir, root=ROOT, index_path=dm.INDEX_PATH, python=sys.executable, budget_s=None):
    """Run one repo dataset's builder within its budget; return the run record (not yet written)."""
    idx = dm.load_index(index_path)
    before = (idx.get("datasets") or {}).get(decl["id"])
    before_ref = (idx.get("refused") or {}).get(decl["id"])
    budget = budget_s if budget_s is not None else decl["budget_s"]
    cache = os.path.join(work_dir, decl["id"])
    os.makedirs(cache, exist_ok=True)
    cmd = ["nice", "-n", "10", python, os.path.join(root, decl["builder"]), "--cache", cache, *decl.get("builder_args", [])]
    started = datetime.now(timezone.utc)
    t0 = time.monotonic()
    timed_out, code, err = False, None, ""
    try:
        p = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=budget)
        code, err = p.returncode, p.stderr or ""
    except subprocess.TimeoutExpired as e:
        timed_out = True
        err = (e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or ""))
    after = dm.load_index(index_path)
    outcome = classify(before["version"] if before else None, after, decl["id"],
                       before_ref["version"] if before_ref else None, code, timed_out)
    now = (after.get("datasets") or {}).get(decl["id"])
    ref = (after.get("refused") or {}).get(decl["id"])
    return {
        "dataset_id": decl["id"],
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": dm.utc_now_iso(),
        "duration_s": round(time.monotonic() - t0, 1),
        "budget_s": budget,
        "outcome": outcome,
        "exit_code": code,
        "version": (ref or {}).get("version") if outcome == "refused" else (now or {}).get("version"),
        "previous_version": before["version"] if before else None,
        "reason": (ref or {}).get("reason") if outcome == "refused" else (scrub(err.strip())[-STDERR_TAIL:] or None) if outcome in ("failed", "timeout") else None,
    }


def record_run(rec, index_path=dm.INDEX_PATH, runs_path=RUNS_PATH):
    """Append the run to datacore/dataset_runs.jsonl and set last_run[<id>] in the index."""
    if rec.get("outcome") not in OUTCOMES:
        raise ValueError(f"unknown outcome {rec.get('outcome')!r}")
    os.makedirs(os.path.dirname(runs_path), exist_ok=True)
    with open(runs_path, "a") as f:
        f.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n")
    idx = dm.load_index(index_path)
    lr = idx.setdefault("last_run", {})
    lr[rec["dataset_id"]] = {k: rec[k] for k in ("started_at", "finished_at", "outcome", "version", "reason")}
    idx["last_run"] = dict(sorted(lr.items()))
    tmp = index_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(sorted(idx.items())), f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, index_path)
    dm.write_ages(index_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="cadence scheduler for built map datasets")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        s = sub.add_parser(name)
        s.add_argument("--tilesets", help="JSON {tilesets: {id: manifest}} (the GET /api/data/tilesets answer)")
    r = sub.choices["run"]
    r.add_argument("--only", action="append", default=[], help="dataset id (repeatable); runs it even if not due")
    r.add_argument("--max", type=int, default=1, help="most datasets to run this call (default 1)")
    r.add_argument("--total-budget-s", type=int, default=None, help="stop starting new runs past this many seconds")
    r.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "voltrade_dataset_builds"))
    a = ap.parse_args(argv)
    reg = dm.load_registry()
    idx = dm.load_index()
    tilesets = None
    if a.tilesets:
        with open(a.tilesets) as f:
            tilesets = json.load(f).get("tilesets") or {}
    now_ms = time.time() * 1000
    plan = due(reg, idx.get("datasets") or {}, idx.get("last_run") or {}, now_ms, tilesets)
    if a.cmd == "plan":
        print(json.dumps(plan, indent=1, default=str))
        return 0
    decls = {d["id"]: d for d in reg["datasets"]}
    ids = a.only or [p["id"] for p in plan if p["due"]]
    t0, ran, worst = time.monotonic(), 0, 0
    for i in ids:
        d = decls.get(i)
        if d is None:
            print(f"{i}: not declared in datacore/datasets.json", file=sys.stderr)
            worst = 2
            continue
        if d["storage"] != "repo":
            print(f"{i}: a tileset is built by scripts/tileset_bake.py (the lead's flow), not here", file=sys.stderr)
            continue
        if ran >= a.max:
            break
        left = None if a.total_budget_s is None else a.total_budget_s - (time.monotonic() - t0)
        if left is not None and left < 60:
            print("total budget spent; the rest stays due", file=sys.stderr)
            break
        budget = d["budget_s"] if left is None else int(min(d["budget_s"], left))
        rec = run_one(d, work_dir=a.work, budget_s=budget)
        record_run(rec)
        ran += 1
        print(json.dumps(rec))
        if rec["outcome"] in ("failed", "timeout", "refused"):
            worst = max(worst, 1)
    return worst


if __name__ == "__main__":
    sys.exit(main())
