#!/usr/bin/env python3
"""
Historic infrastructure events for the /data map (map work order Part 5, first
shipped form, 2026-12-28).

Reads the curated record datacore/infra_events.json (each event: what named
sources reported, with the page each was read at) and writes
client/public/infra/infra_events.json:

  events   every event, for the cards: what was hit, each asset's state after,
           a dated timeline (each step citing its source), the attribution text
           and the sources
  sites    a GeoJSON point per site. basis "official": a position an authority
           published (the notice is cited). basis "named_area": the Wikidata
           coordinate of the place or sea area the sources name, NOT the damage
           position (drawn hollow and said so). An event with no site gets no
           point.

Nothing here is detected by us. The record is checked, and the build refused,
when a row breaks the rules the map relies on: every event, asset, site and
timeline step must name a source that the record lists; dates are ISO; an
official site carries its notice; a named-area site carries its Wikidata id;
asset states use the five map status buckets (Part 4.2); and the attribution
text must not state blame as fact (it has to report who said it).

A session adds an event: append it to datacore/infra_events.json, run this
script, commit both. The written file goes through the dataset manifest's
shrink guard (scripts/dataset_manifest.py); a run that would drop an event is
refused unless --allow-shrink says why.

    python3 scripts/infra_events_build.py [--allow-shrink REASON]
    python3 scripts/infra_events_build.py --manifest-only
"""
import argparse
import datetime as dt
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "datacore", "infra_events.json")
DATASET_ID = "infra_events"
OUT_REL = "client/public/infra/infra_events.json"
OUT = os.path.join(ROOT, OUT_REL)
BUILDER = "scripts/infra_events_build.py"
SITE_ID_BASE = 2 ** 52  # never an OSM id, a cable-fault id (2^51 + h) or an approximate-cable id (2^50 + QID)

KINDS = {"sabotage", "anchor_damage", "cable_cut", "rupture", "spill"}
ASSET_TYPES = {"gas_pipeline", "oil_pipeline", "telecom_cable", "power_cable"}
STATES = {"operational", "planned", "idle", "abandoned", "damaged"}  # the five Part 4.2 buckets
BASES = {"official", "named_area"}
# Attribution must report, never assert. One of these must appear in the text.
REPORTING = re.compile(r"\b(reported|report|alleg\w*|said|says|denies|denied|not attributed|not proven|"
                       r"court finding|court|investigat\w*|not confirmed)\b", re.I)
DATE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")


def stable_id(key):
    """A stable integer < 2^53 from a site's text key (FNV-1a 32-bit)."""
    h = 0x811C9DC5
    for ch in key.encode():
        h = ((h ^ ch) * 0x01000193) & 0xFFFFFFFF
    return SITE_ID_BASE + h


def date_ms(d):
    """Epoch ms at 00:00 UTC of a YYYY[-MM[-DD]] date (a month or year means its first day)."""
    parts = [int(p) for p in d.split("-")] + [1, 1]
    return int(dt.datetime(parts[0], parts[1], parts[2], tzinfo=dt.timezone.utc).timestamp() * 1000)


def check(src):
    """Refuse a record that breaks the rules the map's honesty depends on. Returns the problems found."""
    bad = []
    srcs = src.get("sources") or {}
    for sid, s in srcs.items():
        if not (s.get("url", "").startswith("https://") and s.get("publisher") and DATE.match(s.get("read_at") or "")):
            bad.append(f"source {sid}: needs an https url, a publisher and a read_at date")
    rv = src.get("reviewed")
    if not (isinstance(rv, str) and re.match(r"^\d{4}-\d{2}-\d{2}$", rv)):
        bad.append("record has no `reviewed` date (YYYY-MM-DD)")
    seen = set()
    for e in src.get("events") or []:
        eid = e.get("id") or "?"
        if eid in seen:
            bad.append(f"{eid}: duplicate id")
        seen.add(eid)
        if e.get("kind") not in KINDS:
            bad.append(f"{eid}: kind {e.get('kind')!r} not in {sorted(KINDS)}")
        if not DATE.match(e.get("date") or ""):
            bad.append(f"{eid}: date must be YYYY[-MM[-DD]]")
        if e.get("primary_asset") not in ASSET_TYPES:
            bad.append(f"{eid}: primary_asset {e.get('primary_asset')!r} not in {sorted(ASSET_TYPES)}")
        if not REPORTING.search(e.get("attribution") or ""):
            bad.append(f"{eid}: attribution must say who reported, alleged or found it (never blame as fact)")
        if not e.get("sources") or any(s not in srcs for s in e["sources"]):
            bad.append(f"{eid}: sources must be listed ids")
        for a in e.get("assets") or []:
            if a.get("type") not in ASSET_TYPES or a.get("state_after") not in STATES or a.get("source") not in srcs:
                bad.append(f"{eid}: asset {a.get('name')!r} needs a type, a Part 4.2 state and a listed source")
        if not e.get("assets"):
            bad.append(f"{eid}: no assets")
        for s in e.get("sites") or []:
            if s.get("basis") not in BASES or s.get("source") not in srcs:
                bad.append(f"{eid}: site {s.get('label')!r} needs a basis and a listed source")
            if not (-90 <= float(s.get("lat", 999)) <= 90 and -180 <= float(s.get("lon", 999)) <= 180):
                bad.append(f"{eid}: site {s.get('label')!r} has no valid position")
            if s.get("basis") == "official" and not s.get("notice"):
                bad.append(f"{eid}: an official site must cite the notice that published it")
            if s.get("basis") == "named_area" and not re.match(r"^Q\d+$", s.get("wd") or ""):
                bad.append(f"{eid}: a named-area site must give the place's Wikidata id")
        for st in e.get("timeline") or []:
            if not DATE.match(st.get("date") or "") or st.get("source") not in srcs or not st.get("text"):
                bad.append(f"{eid}: timeline step {st.get('date')!r} needs a date, text and a listed source")
    return bad


def build(src):
    problems = check(src)
    if problems:
        raise SystemExit("datacore/infra_events.json refused:\n  " + "\n  ".join(problems))
    srcs = src["sources"]
    events, sites = [], []
    for e in src["events"]:
        used = sorted(set(e["sources"]) |
                      {a["source"] for a in e["assets"]} | {s["source"] for s in e.get("sites") or []} |
                      {t["source"] for t in e.get("timeline") or []})
        card = {k: e.get(k) for k in ("id", "name", "kind", "date", "where", "what", "attribution", "primary_asset")}
        card["t"] = date_ms(e["date"])
        card["assets"] = e["assets"]
        card["timeline"] = sorted(e.get("timeline") or [], key=lambda st: st["date"])
        card["sites"] = [{k: s.get(k) for k in ("label", "basis", "notice", "as_written", "wd")
                          if s.get(k) is not None} for s in e.get("sites") or []]
        card["sources"] = {sid: srcs[sid] for sid in used}
        events.append(card)
        for i, s in enumerate(e.get("sites") or []):
            sites.append({"type": "Feature", "id": stable_id(f"{e['id']}#{i}"),
                          "properties": {"eid": e["id"], "t": card["t"], "basis": s["basis"],
                                         "asset": e["primary_asset"], "kind": e["kind"], "label": s["label"],
                                         "confidence": "official" if s["basis"] == "official" else "approximate"},
                          "geometry": {"type": "Point", "coordinates": [round(float(s["lon"]), 6), round(float(s["lat"]), 6)]}})
    events.sort(key=lambda c: c["t"])
    return {
        "_doc": ("Historic infrastructure events (sabotage, cuts, ruptures), compiled from datacore/infra_events.json "
                 "by scripts/infra_events_build.py. Reported by the named sources; NOT detected by us. An official "
                 "site is a position an authority published; a named-area site is the Wikidata point of the place the "
                 "sources name, never the damage position."),
        "compiled": src.get("compiled"), "reviewed": src["reviewed"],
        "count": len(events), "with_site": sum(1 for c in events if c["sites"]), "site_count": len(sites),
        "official_sites": sum(1 for f in sites if f["properties"]["basis"] == "official"),
        "events": events,
        "sites": {"type": "FeatureCollection", "features": sites},
    }


def manifest_inputs(doc):
    """What the dataset manifest records about the written file, read from the file itself."""
    events = doc.get("events") or []
    return {"sources": [{"id": "reports", "name": "Published reports and official notices, each event citing its pages",
                         "as_of": doc.get("reviewed"), "licence": "facts only (each event cites its sources)",
                         "commercial_use": True, "share_alike": False, "feature_count": len(events)},
                        {"id": "wikidata", "name": "Wikidata coordinates (P625) of the place a report names (named-area sites)",
                         "as_of": doc.get("reviewed"), "licence": "CC0 1.0", "commercial_use": True, "share_alike": False,
                         "feature_count": (doc.get("site_count") or 0) - (doc.get("official_sites") or 0)}],
            "licence": "facts only (reports cited per event); CC0 (Wikidata points)",
            "attribution": "Reported by the sources named on each event; Wikidata (CC0)",
            "feature_count": len(events),
            "coverage": {"events": len(events), "sites": doc.get("site_count") or 0,
                         "official_sites": doc.get("official_sites") or 0}}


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
                    help="publish past the shrink guard: one sentence saying why an event was removed (recorded)")
    args = ap.parse_args(argv)
    if args.manifest_only:
        m, changed = write_committed_manifest(args.allow_shrink)
        print(json.dumps({"version": m["version"], "recorded": changed}))
        return
    with open(SRC) as f:
        src = json.load(f)
    doc = build(src)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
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
                      "events": doc["count"], "sites": doc["site_count"], "official": doc["official_sites"]}))


if __name__ == "__main__":
    main()
