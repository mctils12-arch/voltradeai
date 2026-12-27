#!/usr/bin/env python3
"""portdwell_anchorages_build.py — documented anchorage areas around the
port-dwell layer's 9 imagery-verified ports, from NOAA Electronic Navigational
Charts (ENC Direct, ACHARE "Anchorage_Area" polygons, Harbor + Approach usage
bands). Output: datacore/sites/port_anchorages.json, consumed by
server/portAnchorage.ts (waiting-at-anchor classifier) and the /data port card.

Source: https://encdirect.noaa.gov/arcgis/rest/services/encdirect/
  enc_harbour/MapServer/186  (Harbor.Anchorage_Area)
  enc_approach/MapServer/191 (Approach.Anchorage_Area)
NOAA ENC data is a US Government work (public domain; commercial use OK).
NOAA's own disclaimer applies: ENC Direct is NOT for navigation.

Selection (stated, not tuned):
 - every ACHARE polygon intersecting a box of +/-0.45 deg lon, +/-0.40 deg lat
   around the port's verified terminal coordinate;
 - DROPPED (a ship waiting for a berth cannot be there): CATACH "small
   craft anchorage" / "seaplane anchorage" / "explosives anchorage" (naval
   ammunition berths); any polygon whose name/INFORM says "special
   anchorage" / "naval anchorage" (33 CFR 110.1: vessels < 20 m, no anchor
   lights; Navy-only areas) unless it also says "commercial"; "pleasure
   craft" areas; barge "mooring area" polygons; and five named recreational
   regulations inside the search boxes — 33 CFR 110.216 (Santa Catalina
   Island), 110.95 (Newport Bay), 110.111 (Marina del Rey), 110.100 (LA/LB
   special anchorage areas), 110.179 (Skidaway River);
 - each kept polygon is assigned to the NEAREST port (centroid distance) and
   kept only if that centroid is within MAX_KM of it;
 - the Harbor band wins over the Approach band when both carry the same
   named polygon (larger-scale chart, finer geometry); unnamed duplicates are
   collapsed by rounded centroid.
No geometry is invented or simplified beyond rounding to 5 decimals (~1 m).

    python3 scripts/portdwell_anchorages_build.py [--cache DIR]   # fetch + publish through the shrink guard
    python3 scripts/portdwell_anchorages_build.py --manifest-only # record the committed file's manifest
"""
import argparse, hashlib, json, math, os, re, sys, tempfile, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITES = ROOT / "datacore" / "sites" / "strategic_sites.json"
OUT = ROOT / "datacore" / "sites" / "port_anchorages.json"
OUT_REL = "datacore/sites/port_anchorages.json"
DATASET_ID = "port_anchorages"
BANDS = [("harbour", "enc_harbour", 186), ("approach", "enc_approach", 191)]
MAX_KM = 45.0
DROP_CATACH = {"small craft anchorage", "seaplane anchorage", "explosives anchorage"}
DROP_TEXT = re.compile(r"mooring area|pleasure craft|33 CFR 110\.(216|95|111|100|179)\b", re.I)


def km(a_lat, a_lon, b_lat, b_lon):
    R = 6371.0
    dl = math.radians(b_lat - a_lat); dn = math.radians(b_lon - a_lon)
    s = math.sin(dl / 2) ** 2 + math.cos(math.radians(a_lat)) * math.cos(math.radians(b_lat)) * math.sin(dn / 2) ** 2
    return 2 * R * math.asin(math.sqrt(s))


def centroid(geom):
    ring = geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0]
    xs = [p[0] for p in ring]; ys = [p[1] for p in ring]
    return sum(ys) / len(ys), sum(xs) / len(xs)


def rnd(c):
    if isinstance(c, (int, float)):
        return round(c, 5)
    return [rnd(x) for x in c]


def fetch(svc, layer, bbox, cache=None):
    q = urllib.parse.urlencode({
        "where": "1=1", "geometry": ",".join(str(x) for x in bbox),
        "geometryType": "esriGeometryEnvelope", "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
        "outFields": "OBJNAM,CATACH,INFORM,SORDAT,DSNM", "outSR": 4326, "f": "geojson",
    })
    url = f"https://encdirect.noaa.gov/arcgis/rest/services/encdirect/{svc}/MapServer/{layer}/query?{q}"
    cf = os.path.join(cache, hashlib.sha1(url.encode()).hexdigest() + ".json") if cache else None
    if cf and os.path.exists(cf):
        with open(cf) as f:
            return json.load(f).get("features", [])
    with urllib.request.urlopen(url, timeout=60) as r:
        doc = json.load(r)
    if cf:
        with open(cf, "w") as f:
            json.dump(doc, f)
    return doc.get("features", [])


def main(cache=None):
    if cache:
        os.makedirs(cache, exist_ok=True)
    ports = [s for s in json.loads(SITES.read_text())["sites"] if s["category"] == "port"]
    kept = {}
    for p in ports:
        bbox = [p["lon"] - 0.45, p["lat"] - 0.40, p["lon"] + 0.45, p["lat"] + 0.40]
        for band, svc, layer in BANDS:
            for f in fetch(svc, layer, bbox, cache):
                pr = f.get("properties") or {}
                g = f.get("geometry")
                if not g or g["type"] not in ("Polygon", "MultiPolygon"):
                    continue
                cat = (pr.get("CATACH") or "").strip()
                inform = (pr.get("INFORM") or "").strip()
                text = f"{pr.get('OBJNAM') or ''} {inform}"
                if cat in DROP_CATACH or DROP_TEXT.search(text):
                    continue
                low = text.lower()
                if ("special anchorage" in low or "naval anchorage" in low) and "commercial" not in low:
                    continue
                clat, clon = centroid(g)
                near = min(ports, key=lambda q: km(clat, clon, q["lat"], q["lon"]))
                d = km(clat, clon, near["lat"], near["lon"])
                if d > MAX_KM:
                    continue
                name = (pr.get("OBJNAM") or "").strip() or None
                key = (near["id"], name) if name else (near["id"], round(clat, 3), round(clon, 3))
                if key in kept and kept[key]["band"] == "harbour":
                    continue
                kept[key] = {
                    "port_id": near["id"], "name": name, "category": cat or None,
                    "inform": inform or None, "band": band, "source_cell": pr.get("DSNM"),
                    "source_date": pr.get("SORDAT"), "centroid": [round(clat, 5), round(clon, 5)],
                    "dist_km": round(d, 1), "geometry": {"type": g["type"], "coordinates": rnd(g["coordinates"])},
                }
    areas = sorted(kept.values(), key=lambda a: (a["port_id"], a["name"] or "~", a["centroid"]))
    for i, a in enumerate(areas):
        a["id"] = f"{a['port_id']}:anch{i:03d}"
    out = {
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "_doc": "Documented anchorage areas (NOAA ENC ACHARE polygons) assigned to the nearest port-dwell port. "
                "Built by scripts/portdwell_anchorages_build.py; see its header for the selection rule.",
        "source": "NOAA Office of Coast Survey, ENC Direct (encdirect.noaa.gov), Anchorage_Area (ACHARE) — Harbor and Approach bands",
        "license": "US Government work, public domain (NOAA ENC). Not for navigation.",
        "commercial_ok": True,
        "max_km": MAX_KM,
        "areas": areas,
    }
    fd, tmp = tempfile.mkstemp(suffix=".json", dir=str(OUT.parent))
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(out, separators=(",", ":")) + "\n")
    sys.path.insert(0, str(ROOT / "scripts"))
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=out["built"],
                              builder_script="scripts/portdwell_anchorages_build.py", reject_dir=cache or None,
                              **manifest_inputs(out))
    if os.path.exists(tmp):
        os.remove(tmp)
    print(json.dumps({"version": m["version"], "status": m["status"]}), file=sys.stderr)
    by = {}
    for a in areas:
        by[a["port_id"]] = by.get(a["port_id"], 0) + 1
    print(f"areas={len(areas)} per_port={by}", file=sys.stderr)


def manifest_inputs(doc):
    areas = doc.get("areas") or []
    ports = sorted({a["port_id"] for a in areas})
    return {"sources": [{"id": "noaa-enc", "name": "NOAA ENC Direct, Anchorage_Area (ACHARE), Harbor + Approach bands",
                         "as_of": doc.get("built"), "licence": "US Government work (public domain)",
                         "commercial_use": True, "share_alike": False, "feature_count": len(areas)}],
            "licence": "Public domain (NOAA ENC; not for navigation)", "attribution": "NOAA Office of Coast Survey, ENC Direct",
            "feature_count": len(areas), "coverage": {"areas": len(areas), "ports_documented": len(ports)}}


def write_committed_manifest():
    sys.path.insert(0, str(ROOT / "scripts"))
    import dataset_manifest as dm
    doc = json.loads(OUT.read_text())
    m, changed = dm.manifest_for_committed(DATASET_ID, [OUT_REL], built_at=doc["built"],
                                           builder_script="scripts/portdwell_anchorages_build.py", **manifest_inputs(doc))
    if changed:
        dm.record(m)
    return m, changed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="resumable cache dir for the ENC query responses (the scheduler passes one)")
    ap.add_argument("--manifest-only", action="store_true", help="record the manifest of the committed file; fetch nothing")
    args = ap.parse_args()
    if args.manifest_only:
        m, changed = write_committed_manifest()
        print(json.dumps({"version": m["version"], "recorded": changed}))
    else:
        main(args.cache)
