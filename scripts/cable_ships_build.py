#!/usr/bin/env python3
"""
Cable ships for the /data map's RAW overlay (map work order Part 3 item 6, 2026-12-08).

Identity by NUMBER, never by name alone: the list is Wikidata's items that are an
instance of "cable layer" (Q348741, a ship type; CC0) and state an MMSI (P587).
A ship whose item states an end (P576 dissolved / P730 service retirement) is
left out. The live vessel feed is matched on MMSI exactly, so a namesake vessel
(e.g. a yacht called "Rebecca") can never be drawn as a cable ship.

Writes datacore/cable_ships.json (served through GET /api/data/cable_ships, server/cableShips.ts):
  ships        [{qid, name, mmsi, imo?}] in service, with an MMSI
  left_out     items without an MMSI (named in the PR / experiments entry)
  icpc_without_identifier  ICPC "Cableships of the World" names that match no
                           Wikidata item with an MMSI (reported, never drawn)

    python3 scripts/cable_ships_build.py [--cache DIR]
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "datacore", "cable_ships.json")  # read by server/cableShips.ts (statically imported)
FAULTS = os.path.join(ROOT, "datacore", "cable_faults_2026.json")
API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "voltradeai-reference-geography/2.0 (cable ships overlay build)"
CABLE_LAYER = "Q348741"
MMSI_RE = re.compile(r"^\d{9}$")
IMO_RE = re.compile(r"^\d{7}$")


def _get(params, cache_dir=None, key=None):
    path = os.path.join(cache_dir, f"cs_{key}.json") if cache_dir and key else None
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    for attempt in range(30):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=60) as r:
                doc = json.loads(r.read().decode())
            if "error" in doc and "query" not in doc and "entities" not in doc:
                raise RuntimeError(str(doc["error"])[:200])
            if path:
                with open(path, "w") as f:
                    json.dump(doc, f)
            time.sleep(1)
            return doc
        except Exception as e:  # noqa: BLE001  (Wikimedia 429: honour Retry-After)
            ra = getattr(e, "headers", None) and e.headers.get("Retry-After")
            time.sleep(min(120, int(ra) + 1) if ra and str(ra).isdigit() else min(120, 10 * (attempt + 1)))
    raise RuntimeError("Wikidata request failed: " + url)


def _vals(e, pid):
    return [c["mainsnak"]["datavalue"]["value"] for c in (e.get("claims") or {}).get(pid, [])
            if c.get("mainsnak", {}).get("snaktype") == "value" and "datavalue" in c["mainsnak"]]


def ship_rows(entities):
    """(ships, left_out): ships in service with exactly one valid MMSI; everything else left out with a reason."""
    ships, left = [], []
    for q, e in sorted(entities.items(), key=lambda kv: int(kv[0][1:])):
        name = ((e.get("labels") or {}).get("en") or {}).get("value")
        mmsi = sorted({str(v).strip() for v in _vals(e, "P587") if MMSI_RE.match(str(v).strip())})
        imo = sorted({str(v).strip() for v in _vals(e, "P458") if IMO_RE.match(str(v).strip())})
        ended = bool(_vals(e, "P576") or _vals(e, "P730"))
        if ended:
            left.append({"qid": q, "name": name, "why": "the item states the ship's end of service"})
        elif len(mmsi) != 1:
            left.append({"qid": q, "name": name, "why": "no MMSI on the item" if not mmsi else "more than one MMSI on the item"})
        else:
            row = {"qid": q, "name": name or (f"IMO {imo[0]}" if imo else f"MMSI {mmsi[0]}"), "mmsi": mmsi[0],
                   "source": "wikidata", "confidence": "source"}
            if imo:
                row["imo"] = imo[0]
            ships.append(row)
    return ships, left


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Z0-9]", "", re.sub(r"^(CS|MV|C\.S\.)\s+", "", re.sub(r"\(.*?\)", "", s.upper())))


DATASET_ID = "cable_ships"
OUT_REL = "datacore/cable_ships.json"


ICPC_MAX_AGE_H = 720
ICPC_MAX_AGE_NOTE = ("ICPC's names are hand-kept in the cable-faults record and re-read at its review (30 days); they only "
                     "list which named ships have no MMSI and never draw one, so they are judged on their own and do not "
                     "age the list the map draws, which is Wikidata read at every build")


def manifest_inputs(doc):
    """What the dataset manifest records about the written list, read from the file itself.

    The clock is the Wikidata read at build time (`built`): that is the list the map draws. The ICPC names
    (`icpc_without_identifier`) are a second, hand-kept input: dated by the cable-faults record's review
    (`icpc_reviewed`), judged against their own limit, never moving the drawn list's clock."""
    sources = [{"id": "wikidata", "name": "Wikidata: instance of cable layer (Q348741) with MMSI (P587)",
                "as_of": doc.get("built"), "licence": "CC0 1.0", "commercial_use": True, "share_alike": False,
                "feature_count": len(doc.get("ships") or [])}]
    if "icpc_without_identifier" in doc:
        sources.append({"id": "icpc", "name": "ICPC Cableships of the World (names only; never drawn)",
                        "as_of": doc.get("icpc_reviewed"), "licence": "facts only (names)", "commercial_use": True,
                        "share_alike": False, "feature_count": len(doc.get("icpc_without_identifier") or []),
                        "max_age_h": ICPC_MAX_AGE_H, "max_age_note": ICPC_MAX_AGE_NOTE})
    return {"sources": sources,
            "licence": "CC0 1.0 (Wikidata)", "attribution": "Wikidata (CC0)",
            "feature_count": len(doc.get("ships") or []),
            "coverage": {"ships": len(doc.get("ships") or []), "items": int(doc.get("items") or 0),
                         "left_out": len(doc.get("left_out") or [])}}


def write_committed_manifest():
    """--manifest-only: record the manifest of the list as committed (no fetch, no data change)."""
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    with open(OUT) as f:
        doc = json.load(f)
    m, changed = dm.manifest_for_committed(DATASET_ID, [OUT_REL], built_at=doc["built"],
                                           builder_script="scripts/cable_ships_build.py", **manifest_inputs(doc))
    if changed:
        dm.record(m)
    return m, changed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--manifest-only", action="store_true", help="record the manifest of the committed list; fetch nothing")
    args = ap.parse_args(argv)
    if args.manifest_only:
        m, changed = write_committed_manifest()
        print(json.dumps({"version": m["version"], "recorded": changed}))
        return
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    ids, off = [], 0
    while True:
        d = _get({"action": "query", "list": "search", "srsearch": f"haswbstatement:P31={CABLE_LAYER}", "srnamespace": 0,
                  "srlimit": 500, "sroffset": off, "srprop": ""}, args.cache, f"search_{off}")
        ids += [x["title"] for x in d["query"]["search"]]
        if "continue" not in d:
            break
        off = d["continue"]["sroffset"]
    ents = {}
    for i in range(0, len(ids), 50):
        ents.update(_get({"action": "wbgetentities", "ids": "|".join(ids[i:i + 50]), "props": "labels|claims",
                          "languages": "en"}, args.cache, f"ents_{i}_{len(ids)}")["entities"])
    ships, left = ship_rows(ents)
    with open(FAULTS) as f:
        rec = json.load(f)
    icpc = rec["cable_ships"]["names"]
    have = {norm(s["name"]) for s in ships}
    doc = {"_doc": ("Cable ships for the RAW overlay: Wikidata items P31=Q348741 (cable layer, CC0) in service with "
                    "one MMSI (P587). The live vessel feed is matched on MMSI exactly; a name alone never draws a ship. "
                    "Built by scripts/cable_ships_build.py."),
           "source": "Wikidata (CC0): instance of cable layer (Q348741), MMSI (P587), IMO (P458)",
           "built": time.strftime("%Y-%m-%d", time.gmtime()),
           "items": len(ents), "ships": ships, "left_out": left,
           "icpc_without_identifier": sorted(n for n in icpc if norm(n) not in have),
           # the names' own date: the cable-faults record's stated review (None when it states none; never the build date)
           "icpc_reviewed": rec.get("reviewed")}
    with open(OUT, "w") as f:
        json.dump(doc, f, ensure_ascii=False, indent=0)
    print(json.dumps({"items": len(ents), "ships": len(ships), "left_out": len(left),
                      "icpc_without_identifier": len(doc["icpc_without_identifier"])}))


if __name__ == "__main__":
    sys.exit(main())
