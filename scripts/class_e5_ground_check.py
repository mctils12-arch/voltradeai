#!/usr/bin/env python3
"""
class_e5_ground_check.py: the DATA gate for the ground under Class E transition-area (E5) floors
(open_questions ca2b). The builder (scripts/class_airspace_build.py) draws each above-ground floor as a level
sheet at the MEDIAN terrain-model ground under the area + the published height. This compares that drawn
ground with an external truth: the published field elevation (OurAirports, datacore/aircraft/airports_min.json,
metres) of the airport inside the outline nearest its centre (E5 areas exist to contain the approaches to
that airport; heliports, seaplane bases excluded), and checks the field elevation lies inside the ground range
the card states (gmin..gmax, +-30 m).

Bar (tc1's, set before tc1's first run 2026-12-23): >= 80% within 50 m. Hilly areas are expected to miss and
are listed, not hidden.

    python3 scripts/class_e5_ground_check.py [--out research/class_e5_ground_check_<date>.json]
"""
import argparse
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import class_airspace_build as cb  # noqa: E402

PASS_M, PASS_SHARE, RANGE_SLACK_M = 50, 0.8, 30


def check(doc, airports):
    ap = [a for a in airports if a.get("ty") in ("L", "M", "S") and a.get("el") is not None]
    rows = [r for r in doc["rows"] if r["lo"]["ref"] == "AGL"]
    out = []
    for r in rows:
        ring = r["r"][0]
        c = cb.ring_centre(ring)
        xs, ys = [p[0] for p in ring], [p[1] for p in ring]
        cand = [a for a in ap if min(xs) <= a["lo"] <= max(xs) and min(ys) <= a["la"] <= max(ys)
                and cb._inside(a["lo"], a["la"], ring)]
        if not cand:
            continue
        a = min(cand, key=lambda a: (a["lo"] - c[0]) ** 2 + (a["la"] - c[1]) ** 2)
        lo = r["lo"]
        out.append({"area": r.get("n"), "st": r.get("st"), "oid": r.get("oid"), "field": a["n"], "field_id": a["id"],
                    "field_m": a["el"], "drawn_ground_m": lo["g"], "gmin": lo["gmin"], "gmax": lo["gmax"],
                    "diff_m": round(lo["g"] - a["el"], 1),
                    "in_range": lo["gmin"] - RANGE_SLACK_M <= a["el"] <= lo["gmax"] + RANGE_SLACK_M})
    d = sorted(abs(x["diff_m"]) for x in out)
    within = sum(1 for x in d if x < PASS_M)
    summary = {"areas": len(rows), "compared": len(out), "within_50m": within,
               "share_50m": round(within / len(d), 3) if d else None,
               "share_100m": round(sum(1 for x in d if x < 100) / len(d), 3) if d else None,
               "median_abs_m": round(st.median(d), 1) if d else None,
               "in_range_share": round(sum(1 for x in out if x["in_range"]) / len(out), 3) if out else None}
    summary["pass"] = None if not d else summary["share_50m"] >= PASS_SHARE
    return summary, sorted(out, key=lambda x: -abs(x["diff_m"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    with open(os.path.join(ROOT, cb.OUT_REL)) as f:
        doc = json.load(f)
    with open(os.path.join(ROOT, "datacore", "aircraft", "airports_min.json")) as f:
        airports = json.load(f)["airports"]
    summary, rows = check(doc, airports)
    print(json.dumps(summary, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"source_date": doc.get("source_date"), "summary": summary, "worst_20": rows[:20]}, f, indent=1)


if __name__ == "__main__":
    main()
