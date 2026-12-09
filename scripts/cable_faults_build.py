#!/usr/bin/env python3
"""
Reported submarine cable faults for the /data map (map work order Part 3 item 6,
first shipped form, 2026-12-08).

Reads the curated record datacore/cable_faults_2026.json (each row: what a named
source reported, where it was read) and writes client/public/cables/cable_faults.json:

  faults   every reported fault, for the cable cards (joined by Wikidata id only)
           and for the markers' cards
  markers  a GeoJSON point per fault whose source NAMES A PLACE (the row's
           anchor: the place's Wikidata coordinates). confidence "approximate":
           the marker is the named place, never the fault position, and is
           drawn hollow. A fault whose source names only a sea area or nothing
           gets no point.

Nothing here is detected by us. The detector (scripts/cable_fault_gate1.py) has
not passed ladder gate 1, so the map says "reported by <source>; not detected by us".

A session adds a fault: append a row to datacore/cable_faults_2026.json, run this
script, commit both. The written file is published through the dataset manifest's
shrink guard (scripts/dataset_manifest.py), like every built dataset; a run that
would drop a reported fault is refused unless --allow-shrink says why.

    python3 scripts/cable_faults_build.py [--allow-shrink REASON]
    python3 scripts/cable_faults_build.py --manifest-only
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "datacore", "cable_faults_2026.json")
DATASET_ID = "cable_faults"
OUT_REL = "client/public/cables/cable_faults.json"
OUT = os.path.join(ROOT, OUT_REL)
BUILDER = "scripts/cable_faults_build.py"
FAULT_ID_BASE = 2 ** 51  # marker ids: never an OSM way id or an approximate cable id (2^50 + QID)
CARD_KEYS = ("id", "cable", "wd", "what", "where", "start", "end", "repair_ships", "source", "read_at", "primary")


def stable_id(fid):
    """A stable integer < 2^53 from the fault's text id (FNV-1a 32-bit)."""
    h = 0x811C9DC5
    for ch in fid.encode():
        h = ((h ^ ch) * 0x01000193) & 0xFFFFFFFF
    return FAULT_ID_BASE + h


def reviewed_date(src):
    """The date a session last checked every row against its source and looked for new reports. It is the
    dataset's clock (the stale alarm says "nobody has checked for new faults in max_age_h"). It is stated in the
    record by whoever reviewed it, never the build date and never invented: a record without it is refused."""
    d = src.get("reviewed")
    if not (isinstance(d, str) and len(d) == 10 and d[4] == "-" and d[7] == "-"):
        raise SystemExit("datacore/cable_faults_2026.json has no `reviewed` date (YYYY-MM-DD): set it to the day "
                         "you checked every row against its source and searched for new reports")
    return d


def is_open(r, reviewed):
    """Open unless the source reported an end on or before the review date. A stated end AFTER the review date is
    a scheduled end (e.g. a repair window), not a repair that happened."""
    end = r.get("end")
    return end is None or end > reviewed


def build(src):
    reviewed = reviewed_date(src)
    faults, markers = [], []
    for r in src["faults"]:
        card = {k: r.get(k) for k in CARD_KEYS if r.get(k) not in (None, [], "")}
        if r.get("anchor"):
            a = r["anchor"]
            card["anchor"] = {"name": a["name"], "wd": a["wd"]}
            markers.append({"type": "Feature", "id": stable_id(r["id"]),
                            "properties": {"fid": r["id"], "source": "reported", "confidence": "approximate",
                                           "open": is_open(r, reviewed)},
                            "geometry": {"type": "Point", "coordinates": [a["lon"], a["lat"]]}})
        card["open"] = is_open(r, reviewed)
        faults.append(card)
    return {
        "_doc": ("Publicly reported submarine cable faults (2026), compiled from datacore/cable_faults_2026.json by "
                 "scripts/cable_faults_build.py. Reported by the named source; NOT detected by us. A marker sits at "
                 "the place the source names (Wikidata coordinates), never at a fault position."),
        "compiled": src.get("compiled"), "reviewed": reviewed, "count": len(faults), "with_marker": len(markers),
        "detector": {"status": "not available", "gate1": "NOT PASSED (not measurable on our data)",
                     "why": "our vessel archive covers too little of where faults happen, and its raw window is about 30 days"},
        "faults": faults,
        "markers": {"type": "FeatureCollection", "features": markers},
    }


def manifest_inputs(doc):
    """What the dataset manifest records about the written file, read from the file itself."""
    faults = doc.get("faults") or []
    return {"sources": [{"id": "reports", "name": "Publicly reported cable faults, each row naming its source and the page it was read at",
                         "as_of": doc.get("reviewed"), "licence": "facts only (each row cites its source)",
                         "commercial_use": True, "share_alike": False, "feature_count": len(faults)},
                        {"id": "wikidata", "name": "Wikidata coordinates (P625) of the place a report names (marker anchor)",
                         "as_of": doc.get("reviewed"), "licence": "CC0 1.0", "commercial_use": True, "share_alike": False,
                         "feature_count": doc.get("with_marker") or 0}],
            "licence": "facts only (reports cited per row); CC0 (Wikidata anchors)",
            "attribution": "Reported by the source named on each fault; Wikidata (CC0)",
            "feature_count": len(faults),
            "coverage": {"faults": len(faults), "with_marker": doc.get("with_marker") or 0,
                         "open": sum(1 for f in faults if f.get("open"))}}


def write_committed_manifest(override_reason=None):
    """--manifest-only: record the manifest of the file as committed (no data change)."""
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    with open(OUT) as f:
        doc = json.load(f)
    m, changed = dm.manifest_for_committed(DATASET_ID, [OUT_REL], built_at=doc["reviewed"], builder_script=BUILDER,
                                           override_reason=override_reason, **manifest_inputs(doc))
    if changed:
        dm.record(m)
    return m, changed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-only", action="store_true", help="record the manifest of the committed file")
    ap.add_argument("--cache", help="accepted for the cadence scheduler, which hands every builder one; this builder fetches nothing")
    ap.add_argument("--allow-shrink", metavar="REASON",
                    help="publish past the shrink guard: one sentence saying why a reported fault was removed (recorded)")
    args = ap.parse_args(argv)
    if args.manifest_only:
        m, changed = write_committed_manifest(args.allow_shrink)
        print(json.dumps({"version": m["version"], "recorded": changed}))
        return
    with open(SRC) as f:
        src = json.load(f)
    doc = build(src)
    tmp = OUT + ".candidate"
    with open(tmp, "w") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=dm.utc_now_iso(), builder_script=BUILDER,
                              override_reason=args.allow_shrink, **manifest_inputs(doc))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); the served file is unchanged; "
                         f"candidate kept in {m['rejected_candidate_dir']}.")
    print(json.dumps({"written": OUT, "version": m["version"], "guard": m["guard"]["verdict"],
                      "faults": doc["count"], "markers": doc["with_marker"]}))


if __name__ == "__main__":
    main()
