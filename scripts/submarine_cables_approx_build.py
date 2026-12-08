#!/usr/bin/env python3
"""
Approximate submarine cables (map work order Part 3 item 3, 2026-12-08): reference
cables our OpenStreetMap file (client/public/cables/submarine_cables.json) does not
hold, drawn as APPROXIMATE great-circle paths between their published landing
points. Never a surveyed route.

Inputs: Wikipedia's list of international submarine cables and Wikidata's
"submarine communications cable" items (Q506572), each cable's English Wikipedia
infobox landing points, and the places' Wikidata coordinates (P625). The
committed OSM file is only read, for the Wikidata items it already holds: a cable
OSM gains leaves this file at the next run. The rules live in
scripts/submarine_cables_enrich.py (add_missing_cables, approximate_feature).

Writes client/public/cables/submarine_cables_approx.json (its own map source,
drawn dashed). The candidate is published through the dataset manifest's shrink
guard (scripts/dataset_manifest.py), like every built dataset.

    python3 scripts/submarine_cables_approx_build.py [--cache DIR] [--allow-shrink REASON]
    python3 scripts/submarine_cables_approx_build.py --manifest-only
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import submarine_cables_build as B  # noqa: E402  (shared Wikidata client, facts and caches)
import submarine_cables_enrich as E  # noqa: E402

DATASET_ID = "submarine_cables_approx"
OUT_REL = "client/public/cables/submarine_cables_approx.json"
OUT = os.path.join(ROOT, OUT_REL)
BUILDER = "scripts/submarine_cables_approx_build.py"
COUNT_KEYS = ("reference_items", "already_in_file", "no_landing_points", "under_two_placed", "added")


def build(doc, cache_dir=None):
    """The approximate-cables document for the OSM file `doc` (only read)."""
    wd_get = lambda params, key: B._wd_get(params, cache_dir, key)  # noqa: E731
    refs = E.fetch_reference_items(B.USER_AGENT, wd_get, cache_dir)
    have = E.file_qids(doc)
    todo = {q: r for q, r in refs.items() if q not in have}
    wikitext = E.fetch_wikitext([r["enwiki"] for r in todo.values()], B.USER_AGENT, cache_dir)
    links, wd_places = set(), set()
    for q, r in todo.items():
        rev = wikitext.get(r.get("enwiki") or "")
        items = E.landing_items((E.parse_infobox(rev[1]) or {}).get("landing_points", "")) if rev else []
        for it in items:
            links.update(it["links"])
        if not items:
            wd_places.update(r["wd_landing"])
    title_qid, places = E.fetch_places(links, wd_places, B.USER_AGENT, wd_get, cache_dir)
    raw = {q: B.wikidata_facts(r["_entity"]) for q, r in todo.items()}
    ref_ids = {i for f in raw.values() for k in B.ITEM_PROPS.values() for i in f.get(k, [])}
    lab_ents = B.fetch_entities(ref_ids, "labels", cache_dir, "lab_missing") if ref_ids else {}
    labels = {q: ((e.get("labels") or {}).get("en") or {}).get("value") for q, e in lab_ents.items()}
    out = {"type": "FeatureCollection"}
    counts = E.add_missing_cables(doc, out, todo, wikitext, title_qid, places, lambda q: B.label_facts(raw[q], labels))
    counts["reference_items"], counts["already_in_file"] = len(refs), len(refs) - len(todo)
    rule = ("a reference cable not in the file is drawn only when 2+ of its listed landing points are placed by an "
            "identifier (an infobox {{Coord}}, or the linked place's Wikidata P625; countries and regions are skipped): "
            "straight great-circle legs in the listed order (Wikidata landing statements carry no order, so a "
            "Wikidata-only set is drawn only when it has exactly 2 points), confidence approximate, drawn dashed")
    return {
        "type": "FeatureCollection",
        "_doc": ("Submarine cables our OpenStreetMap source does not hold, drawn as APPROXIMATE paths: straight "
                 "great-circle legs between published landing points, in the order the source lists them. Never a "
                 "surveyed route. Feature keys as in submarine_cables.json plus source (an id in `source_ids`) and "
                 "confidence (always 'approximate'); `wikidata` holds each item's facts and how each landing point "
                 "was placed (approx.placed); `counts` says how many reference cables were looked at and why each "
                 "undrawn one was not drawn. Compiled by " + BUILDER + "."),
        "retrieved_date": B.RETRIEVED,
        "attribution": "Wikidata (CC0); Wikipedia infobox facts (CC BY-SA 4.0)",
        "source_ids": {"wikipedia": "Landing points listed in an English Wikipedia infobox (CC BY-SA 4.0), placed "
                                    "through an inline {{Coord}} or the place's Wikidata coordinates",
                       "wikidata": "Landing items on the Wikidata cable item (P2789/P559, CC0), placed by their P625"},
        "count": len(out["features"]), "approx_total_km": counts["approx_km"], "rule": rule,
        "counts": {k: counts[k] for k in COUNT_KEYS},
        "features": out["features"], "wikidata": out["wikidata"]}


def manifest_inputs(doc):
    """What the dataset manifest records about the written file, read from the file itself."""
    by_src = {}
    for f in doc.get("features") or []:
        k = (f.get("properties") or {}).get("source")
        by_src[k] = by_src.get(k, 0) + 1
    counts = doc.get("counts") or {}
    return {"sources": [{"id": "wikipedia", "name": "English Wikipedia infobox landing points (facts only), placed through Wikidata",
                         "as_of": doc.get("retrieved_date"), "licence": "CC BY-SA 4.0", "commercial_use": True,
                         "share_alike": True, "feature_count": by_src.get("wikipedia", 0)},
                        {"id": "wikidata", "name": "Wikidata landing items (P2789/P559), two-point sets only",
                         "as_of": doc.get("retrieved_date"), "licence": "CC0 1.0", "commercial_use": True,
                         "share_alike": False, "feature_count": by_src.get("wikidata", 0)}],
            "licence": "CC BY-SA 4.0 (Wikipedia facts); CC0 (Wikidata)", "attribution": doc.get("attribution"),
            "feature_count": len(doc.get("features") or []),
            "coverage": {"approx_total_km": doc.get("approx_total_km") or 0,
                         "reference_items": counts.get("reference_items") or 0}}


def write_committed_manifest(override_reason=None):
    """--manifest-only: record the manifest of the file as committed (no fetch, no data change)."""
    import dataset_manifest as dm
    with open(OUT) as f:
        doc = json.load(f)
    m, changed = dm.manifest_for_committed(DATASET_ID, [OUT_REL], built_at=doc["retrieved_date"], builder_script=BUILDER,
                                           override_reason=override_reason, **manifest_inputs(doc))
    if changed:
        dm.record(m)
    return m, changed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory for Wikidata / Wikipedia caches (resumable)")
    ap.add_argument("--manifest-only", action="store_true",
                    help="record the dataset manifest of the committed file; fetch nothing, change no data")
    ap.add_argument("--allow-shrink", metavar="REASON",
                    help="publish past the shrink guard: one sentence saying what happened upstream (recorded)")
    args = ap.parse_args(argv)
    if args.manifest_only:
        m, changed = write_committed_manifest(args.allow_shrink)
        print(json.dumps({"version": m["version"], "recorded": changed}))
        return
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    with open(B.OUT) as f:
        osm = json.load(f)
    doc = build(osm, args.cache)
    tmp = OUT + ".candidate"
    with open(tmp, "w") as f:
        json.dump(doc, f, separators=(",", ":"), ensure_ascii=False)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=dm.utc_now_iso(), builder_script=BUILDER,
                              reject_dir=args.cache or None, override_reason=args.allow_shrink, **manifest_inputs(doc))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); the served file is unchanged; "
                         f"candidate kept in {m['rejected_candidate_dir']}. A real upstream shrink: re-run with "
                         "--allow-shrink \"<what happened upstream>\".")
    print(json.dumps({"written": OUT, "version": m["version"], "guard": m["guard"]["verdict"],
                      "artifact_bytes": os.path.getsize(OUT), "count": doc["count"], "counts": doc["counts"]}, indent=2))


if __name__ == "__main__":
    main()
