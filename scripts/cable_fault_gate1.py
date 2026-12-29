#!/usr/bin/env python3
"""
Submarine cable fault detection, ROOT VALIDATION LADDER gate 1 (DATA)
(map work order Part 3 item 6, 2026-12-08).

The candidate signal: a known cable ship (repair / lay vessel) present in a
cable's fault area during the reported fault-to-repair period, seen in the
vessel archive we already record. Gate 1 asks whether that reading matches
known past faults (datacore/cable_faults_2026.json: dated, publicly reported
2026 faults, each naming where it was read).

Read-only. It asks our own public archive API (/api/data/aircraft/window,
kind=vessels) for one hour at a few sample times per fault: a handful of light
requests, one at a time. Nothing is written into the repo.

    python3 scripts/cable_fault_gate1.py [--base https://voltradeai.com] [--samples 4] [--out FILE]

Identification: cable ships by NAME from ICPC's "Cableships of the World"
(names as facts; ICPC publishes no MMSI). A name match is "derived"
confidence and can collide with another vessel of the same name; the result
says so. Never traded on (CLAUDE.md: a SIGNAL below gate 2 is never surfaced
as a claim or traded).
"""
import argparse
import datetime
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GROUND_TRUTH = os.path.join(ROOT, "datacore", "cable_faults_2026.json")
USER_AGENT = "cable-fault-gate1/1.0 (read-only research)"


def norm_ship(name):
    """'CS RECORDER' / 'C.S. Recorder' / 'MV Rebecca' -> 'RECORDER' / 'REBECCA'."""
    s = re.sub(r"\(.*?\)", "", (name or "").upper())
    s = re.sub(r"^\s*(C\.?\s?S\.?|M\.?\s?V\.?|M/V)\s+", "", s)
    return re.sub(r"[^A-Z0-9]", "", s)


def ship_index(names, aliases=None):
    idx = {norm_ship(n): n for n in names if norm_ship(n)}
    for a, n in (aliases or {}).items():
        idx[norm_ship(a)] = n
    return idx


def bbox(lon, lat, km):
    dlat = km / 111.0
    dlon = km / (111.0 * max(0.2, math.cos(math.radians(lat))))
    return (round(lon - dlon, 3), round(lat - dlat, 3), round(lon + dlon, 3), round(lat + dlat, 3))


def sample_hours(start, end, now, n=4):
    """n hour starts (unix s) spread evenly from start to end (end = now when open), the last kept
    two hours before now (an hour still being written is not read)."""
    s = datetime.datetime.fromisoformat(start).replace(tzinfo=datetime.timezone.utc)
    e = datetime.datetime.fromisoformat(end).replace(tzinfo=datetime.timezone.utc) if end else now
    e = min(e, now)
    out = []
    for k in range(n):
        t = s + (e - s) * (k / (n - 1) if n > 1 else 0)
        t0 = int(t.replace(minute=0, second=0, microsecond=0).timestamp())
        out.append(min(t0, int(now.timestamp()) // 3600 * 3600 - 7200))
    return sorted(set(out))


def evaluate(faults, ships, fetch, now, n=4):
    """Per fault: each sampled hour's vessel count, whether the hour had rolled off the
    archive, and the cable ships seen in the fault box. Then the gate-1 summary."""
    rows = []
    for f in faults:
        hours = []
        for t0 in sample_hours(f["start"], f.get("end"), now, n):
            q = f.get("query") or f
            w = fetch(bbox(q["lon"], q["lat"], q["box_km"]), t0, t0 + 3600)
            seen = sorted({ships[norm_ship(h.get("c"))] for h in w.get("hexes", []) if norm_ship(h.get("c")) in ships})
            hours.append({"hour": datetime.datetime.fromtimestamp(t0, datetime.timezone.utc).strftime("%Y-%m-%dT%HZ"),
                          "vessels": int(w.get("hexes_seen") or 0),
                          "expired": int((w.get("coldTier") or {}).get("hoursExpired") or 0) > 0,
                          "cable_ships": seen})
        readable = [h for h in hours if not h["expired"]]
        rows.append({"cable": f["cable"], "start": f["start"], "end": f.get("end"), "hours": hours,
                     "readable_hours": len(readable), "covered": any(h["vessels"] > 0 for h in readable),
                     "detected": any(h["cable_ships"] for h in readable)})
    n_f = len(rows)
    summary = {"faults": n_f, "with_readable_hours": sum(1 for r in rows if r["readable_hours"]),
               "covered_by_our_ais": sum(1 for r in rows if r["covered"]),
               "detected": sum(1 for r in rows if r["detected"]),
               "recall": round(sum(1 for r in rows if r["detected"]) / n_f, 3) if n_f else None}
    summary["gate1"] = ("NOT PASSED: not measurable on our data (no readable, covered fault)" if not summary["covered_by_our_ais"]
                        else "NOT PASSED" if summary["recall"] is None or summary["recall"] < 0.5 else "CANDIDATE (needs precision)")
    return rows, summary


def http_fetch(base):
    def fetch(bb, t0, t1):
        q = {"kind": "vessels", "bbox": ",".join(map(str, bb)), "from": t0, "to": t1, "zoom": 11, "max": 2000}
        req = urllib.request.Request(base.rstrip("/") + "/api/data/aircraft/window?" + urllib.parse.urlencode(q),
                                     headers={"User-Agent": USER_AGENT, **({"x-diag-token": os.environ["DIAG_TOKEN"]} if os.environ.get("DIAG_TOKEN") else {})})
        with urllib.request.urlopen(req, timeout=240) as r:
            body = json.loads(r.read())
        time.sleep(1)
        return body
    return fetch


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="https://voltradeai.com")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    with open(GROUND_TRUTH) as f:
        gt = json.load(f)
    ships = ship_index(gt["cable_ships"]["names"], gt["cable_ships"].get("aliases"))
    rows, summary = evaluate(gt["faults"], ships, http_fetch(args.base), datetime.datetime.now(datetime.timezone.utc), args.samples)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "faults": rows}, f, indent=1)
    print(json.dumps(summary, indent=1))
    for r in rows:
        print(f"{r['cable']:<32} {r['start']}  readable {r['readable_hours']}  vessels {[h['vessels'] for h in r['hours']]}  ships {sorted({s for h in r['hours'] for s in h['cable_ships']})}")


if __name__ == "__main__":
    sys.exit(main())
