#!/usr/bin/env python3
"""scripts/imagery_weekly_session.py — run the weekly imagery job FROM A SESSION
with the session-side gates injected (Map Master Prompt Part 18).

The server runs imagery_weekly_job.py (repo root) every Saturday; the
production image has no scripts/, so there the retrain step can only say
"no RunPod key" or "gate not in this runtime". In a session checkout this
wrapper hands the same job:
  - the cost-cap gate: runpod_budget.authorize_job over the spend ledger
    datacore/runpod/ledger.jsonl (refused when the ledger file is missing —
    an empty ledger would read as the full $50 balance);
  - the held-out gate: gridvision_leaderboard.regression_check over
    datacore/gridvision/leaderboard.json, for a --candidate result
    ({"version", "job", "metrics": {"holdout:<region>": {"map50": ...}}}).
It never launches a pod: an authorized retrain is launched by hand with
scripts/runpod_launch.py (its watchdog lives in the launching session).

Run:
  python3 scripts/imagery_weekly_session.py [--out-dir DIR] [--candidate result.json]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import gridvision_leaderboard as lb  # noqa: E402  (scripts/, session-side)
import imagery_weekly_job as job  # noqa: E402  (repo root)
import runpod_budget as rb  # noqa: E402  (scripts/, session-side)


def ledger_loader(path=None):
    """Rows of the spend ledger, or None when the file is missing (unknown balance)."""
    p = rb.LEDGER if path is None else path
    if not os.path.exists(p):
        return lambda: None
    return lambda: rb.load_ledger(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--candidate", default=None, help="a retrain result JSON to judge on the held-out set")
    a = ap.parse_args(argv)
    candidate = None
    if a.candidate:
        with open(a.candidate, encoding="utf-8") as fh:
            candidate = json.load(fh)
    line = job.run(a.out_dir or job.default_out_dir(), authorize=rb.authorize_job, load_ledger=ledger_loader(),
                   candidate=candidate, board=lb.load(), regression_check=lb.regression_check, runtime="session")
    print(job.summary_line(line))
    return 1 if line["status"] == "error" else 0


if __name__ == "__main__":
    sys.exit(main())
