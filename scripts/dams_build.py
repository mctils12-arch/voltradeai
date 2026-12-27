#!/usr/bin/env python3
"""
US dams (USACE National Inventory of Dams): zoom-gated PMTiles for the /data `dams` layer.
RAW reference geography, no predictive claim, no ladder gating.

SOURCE: the NID public national file, https://nid.sec.usace.army.mil/api/nation/gpkg (GeoPackage, NAD83
geographic, one point per dam). The CSV twin (/api/nation/csv) was read first on 2026-12-16 and stopped at
14,398 of the 92,523 records while answering 200 with a clean last line, twice: a truncated export, not
the inventory. The GeoPackage carries every record with the same decoded labels, so it is the one read.
Licence: US government work; data.gov's catalogue entry for the NID states Creative Commons CC0
(catalog.data.gov/dataset/national-inventory-of-dams-nid). The NID site states no licence of its own and says
"This site is intended for informational purposes only ... the information provided is not real-time."

FIELDS KEPT (public file only; nothing behind the NID login is requested):
  NID ID, dam name, other names, latitude/longitude, state, county, nearest city, river or stream,
  primary owner TYPE (never the owner's NAME: private owners are often individuals or families, and the
  layer prints no person's name), primary purpose and all purposes, primary dam type, year completed,
  dam height and NID height (ft), NID storage (acre-ft), max discharge (cubic ft/s), hazard potential
  classification, condition assessment and its date (the public file prints it; "Not Available" and an
  empty field are NOT ratings and are shown as "not published"), last inspection date, federally
  regulated flag, the record's own "data last updated" date.
  Hazard potential is the consequence IF the dam failed (NID data dictionary: High = loss of life
  probable; Significant = no loss of life expected, economic/environmental/lifeline losses; Low = low
  losses generally limited to the owner). It says nothing about the dam's condition or how likely it is
  to fail; the card and legend say so in those words.

KIND (symbol), from the source's primary dam type only:
  embankment  Earth, Rockfill
  concrete    Gravity, Concrete, Buttress, Masonry, Stone, Roller-Compacted Concrete
  arch        Arch, Multi-Arch
  other       Timber Crib, Other, and no type given (the card prints the source's own word or "not stated")

ZOOM GATES (property "zg", applied by tippecanoe's -j filter, the pipelines-layer method):
  0  NID height >= 100 ft or NID storage >= 100,000 acre-ft (the big ones)
  4  NID height >= 50 ft or NID storage >= 10,000 acre-ft
  6  hazard High or Significant
  9  every other dam
  maxzoom 9 at tile detail 15 (~2.4 m position quantum; overzoomed beyond). Measured 2026-12-16: z10
  with every dam from z8 baked 26 MB (each small dam stored three times); this layout is ~14 MB. Law IV cap: MAX_FEATURES; above it the lowest-priority dams (highest
  gate, then smallest storage) are dropped and counted in the meta, never silently.

OUTPUT: client/public/tiles/dams.pmtiles (source-layer "dams") + client/public/tiles/dams.meta.json,
published through scripts/dataset_manifest.py's shrink guard.
"""
import argparse
import json
import os
import sqlite3
import subprocess
import sys
import urllib.request
from datetime import date, datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GPKG_URL = "https://nid.sec.usace.army.mil/api/nation/gpkg"
CSV_URL = "https://nid.sec.usace.army.mil/api/nation/csv"
USER_AGENT = "voltradeai-reference-geography/1.0 (dams layer build)"
DATASET_ID = "dams"
OUT_TILES = os.path.join(ROOT, "client/public/tiles/dams.pmtiles")
OUT_META = os.path.join(ROOT, "client/public/tiles/dams.meta.json")
OUT_RELS = ["client/public/tiles/dams.pmtiles", "client/public/tiles/dams.meta.json"]
MAX_FEATURES = 120000     # mirrored by DAM_MAX_FEATURES in client/src/lib/dams.ts
MAX_ZOOM = 9
TILE_DETAIL = 15         # z9 tile = 78 km / 2^15 = ~2.4 m position quantum at the equator (finer further north)

KINDS = ("embankment", "concrete", "arch", "other")      # = DAM_KIND_ORDER, client/src/lib/dams.ts
KIND_OF_TYPE = {
    "Earth": "embankment", "Rockfill": "embankment",
    "Gravity": "concrete", "Concrete": "concrete", "Buttress": "concrete", "Masonry": "concrete",
    "Stone": "concrete", "Roller-Compacted Concrete": "concrete",
    "Arch": "arch", "Multi-Arch": "arch",
}
HAZARDS = {"High": "H", "Significant": "S", "Low": "L", "Undetermined": "U"}   # = DAM_HAZARD_ORDER codes
# condition categories the NID defines; "Not Available" and empty are not a published rating (kept as null)
CONDITIONS = {"Satisfactory": "S", "Fair": "F", "Poor": "P", "Unsatisfactory": "U", "Not Rated": "N"}
GATES = (0, 4, 6, 9)


def _num(v):
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    return x


def _int(v):
    x = _num(v)
    return int(round(x)) if x is not None else None


def _txt(v, cap=120):
    if v is None:
        return None
    s = " ".join(str(v).split())
    return s[:cap] if s else None


PLACEHOLDERS = {"none", "n/a", "na", "unknown", "-", "null"}


def _named(v, cap=120):
    """A free-text name field (dam, other names, city, river): the NID's typed placeholders ("None",
    "N/A", "Unknown", 4,890 of them in `city` alone) mean the source states nothing, so they become null."""
    s = _txt(v, cap)
    return None if s is None or s.lower() in PLACEHOLDERS else s


def dam_kind(primary_type):
    return KIND_OF_TYPE.get((primary_type or "").strip(), "other")


def zoom_gate(nid_height_ft, storage_acft, hazard_code):
    h = nid_height_ft or 0
    s = storage_acft or 0
    if h >= 100 or s >= 100000:
        return 0
    if h >= 50 or s >= 10000:
        return 4
    if hazard_code in ("H", "S"):
        return 6
    return 9


def coord_decimals(v):
    """Decimal places the NID PUBLISHED for one coordinate (trailing zeros dropped), capped at 4. Position
    confidence comes from this: 2 decimals = ~1 km, 3 = ~100 m, 4+ = as precise as the imagery check can tell."""
    s = str(v or "").strip()
    if "." not in s:
        return 0
    return min(4, len(s.split(".", 1)[1].rstrip("0")))


def valid_position(lat, lon):
    """A usable point: inside lat/lon bounds and not the 0,0 placeholder (two NID records carry it)."""
    if lat is None or lon is None:
        return False
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return False
    return not (abs(lat) < 1e-9 or abs(lon) < 1e-9)


def record_from_row(r):
    """One NID row (dict of the GeoPackage's columns) -> the compact tile record, or None when it has no
    usable position. Short keys are documented in the meta's `_doc`."""
    lat, lon = _num(r.get("latitude")), _num(r.get("longitude"))
    if not valid_position(lat, lon):
        return None
    hz = HAZARDS.get((r.get("publicHazardId") or "").strip(), "U")
    nh, dh = _num(r.get("nidHeight")), _num(r.get("damHeight"))
    sto = _num(r.get("nidStorage"))
    purposes = _txt(r.get("purposeIds"), 200)
    ptype = _txt(r.get("primaryDamTypeId"), 40)
    cond = CONDITIONS.get((r.get("conditionAssessId") or "").strip())
    yc = _int(r.get("yearCompleted"))
    p = {
        "id": _txt(r.get("nidId"), 16),
        "n": _named(r.get("name"), 100),
        "on": _named(r.get("otherNames"), 110),
        "st": _txt(r.get("stateKey"), 2) or _txt(r.get("state"), 30),
        "co": _txt(r.get("county"), 40),
        "ci": _named(r.get("city"), 40),
        "rv": _named(r.get("riverName"), 80),
        "ow": _txt(r.get("primaryOwnerTypeId"), 30),
        "pp": _txt(r.get("primaryPurposeId"), 60),
        "pu": purposes if purposes and purposes != _txt(r.get("primaryPurposeId"), 60) else None,
        "hy": 1 if purposes and "Hydroelectric" in purposes else None,
        "ty": ptype,
        "yc": yc if yc and yc > 0 else None,
        "dh": dh if dh and dh > 0 else None,
        "nh": nh if nh and nh > 0 else None,
        "sto": sto if sto and sto > 0 else None,
        "md": _num(r.get("maxDischarge")) or None,
        "hz": hz,
        "ca": cond,
        "cad": _txt(r.get("conditionAssessDate"), 10) if cond else None,
        "ins": _txt(r.get("inspectionDate"), 10),
        "fr": 1 if (r.get("fedRegulatedId") or "").strip() == "Yes" else 0,
        "du": _txt(r.get("dataUpdated"), 10),
        "zg": zoom_gate(nh, sto, hz),
        "pq": min(coord_decimals(r.get("latitude")), coord_decimals(r.get("longitude"))),
    }
    p = {k: v for k, v in p.items() if v is not None}
    return {"lon": round(lon, 6), "lat": round(lat, 6), "p": p}


def read_gpkg(path):
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(x) for x in con.execute("SELECT * FROM dams")]
        last = con.execute("SELECT last_change FROM gpkg_contents WHERE table_name='dams'").fetchone()
    finally:
        con.close()
    return rows, (last[0] if last else None)


def downsample(recs, cap=MAX_FEATURES):
    """Law IV: above the cap keep the highest-priority dams (lowest gate, then largest storage, then id)."""
    if len(recs) <= cap:
        return recs, 0
    ordered = sorted(recs, key=lambda r: (r["p"]["zg"], -(r["p"].get("sto") or 0), r["p"].get("id") or ""))
    return ordered[:cap], len(recs) - cap


def summarize(recs, dropped_no_position, dropped_cap, total_rows):
    def count(key, keys):
        out = {k: 0 for k in keys}
        for r in recs:
            v = r["p"].get(key)
            out[v] = out.get(v, 0) + 1
        return out
    return {
        "count": len(recs),
        "source_rows": total_rows,
        "dropped_no_position": dropped_no_position,
        "dropped_over_cap": dropped_cap,
        "by_hazard": count("hz", HAZARDS.values()),
        "by_kind": {k: sum(1 for r in recs if dam_kind(r["p"].get("ty")) == k) for k in KINDS},
        "by_gate": {str(g): sum(1 for r in recs if r["p"]["zg"] == g) for g in GATES},
        "hydroelectric_purpose": sum(1 for r in recs if r["p"].get("hy")),
        "federally_regulated": sum(1 for r in recs if r["p"].get("fr")),
        "condition_published": sum(1 for r in recs if r["p"].get("ca")),
        "by_position_decimals": {str(q): sum(1 for r in recs if r["p"]["pq"] == q) for q in range(5)},
    }


def zoom_gate_filter():
    """tippecanoe -j filter: a dam enters the tiles from its gate zoom ("zg") on."""
    # the pipelines-layer form: tippecanoe 2.49 refuses a property-vs-$zoom comparison ("mismatched type")
    return {"*": ["any", *[["all", ["==", "zg", g], [">=", "$zoom", g]] for g in GATES]]}


def to_geojsonseq_line(r):
    return json.dumps({"type": "Feature", "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
                       "properties": r["p"]}, separators=(",", ":"), ensure_ascii=False)


DOC = {
    "id": "NID ID", "n": "dam name", "on": "other names", "st": "state (two-letter code)", "co": "county", "ci": "nearest city",
    "rv": "river or stream", "ow": "primary owner type (never a name)", "pp": "primary purpose",
    "pu": "all purposes (when more than the primary)", "hy": "1 = hydroelectric among its purposes",
    "ty": "primary dam type (NID word; the symbol class is derived from it, client/src/lib/dams.ts)",
    "yc": "year completed", "dh": "dam height, ft", "nh": "NID height, ft", "sto": "NID storage, acre-ft",
    "md": "max discharge, cubic ft/s", "hz": "hazard potential if the dam failed: H/S/L/U",
    "ca": "condition assessment S/F/P/U/N (absent = not published)", "cad": "condition assessment date",
    "ins": "last inspection date", "fr": "1 = federally regulated", "du": "record's data-last-updated date",
    "zg": "zoom gate", "pq": "decimal places the NID published for the position (min of lat/lon, capped at 4)",
}


def manifest_inputs(meta):
    s = meta.get("summary") or {}
    return {
        "sources": [{"id": "usace-nid", "name": "USACE National Inventory of Dams, public national file (GeoPackage)",
                     "url": GPKG_URL, "as_of": meta.get("source_date"),
                     "licence": "US government work; CC0 per data.gov's NID catalogue entry",
                     "commercial_use": True, "share_alike": False, "feature_count": int(s.get("count") or 0)}],
        "licence": "US government work (CC0 per data.gov)",
        "attribution": meta.get("attribution"),
        "feature_count": int(s.get("count") or 0),
        "coverage": {"by_hazard." + k: v for k, v in (s.get("by_hazard") or {}).items()},
    }


def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=900) as r, open(dest + ".part", "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(dest + ".part", dest)


def publish_build(meta, tmp_tiles, tmp_meta, args):
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_RELS[0], tmp_tiles), (OUT_RELS[1], tmp_meta)], built_at=dm.utc_now_iso(),
                              builder_script="scripts/dams_build.py", reject_dir=args.cache or None,
                              override_reason=args.allow_shrink, **manifest_inputs(meta))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); the served files are unchanged; "
                         f"candidates kept in {m['rejected_candidate_dir']}.")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory for the downloaded GeoPackage (reused when present)")
    ap.add_argument("--gpkg", help="read this local NID GeoPackage instead of downloading")
    ap.add_argument("--allow-shrink", metavar="REASON")
    args = ap.parse_args(argv)
    cache = args.cache or "/tmp/dams_build"
    os.makedirs(cache, exist_ok=True)
    gpkg = args.gpkg or os.path.join(cache, "nation.gpkg")
    if not os.path.exists(gpkg):
        fetch(GPKG_URL, gpkg)
    rows, last_change = read_gpkg(gpkg)
    recs = [x for x in (record_from_row(r) for r in rows) if x]
    no_pos = len(rows) - len(recs)
    recs, over_cap = downsample(recs)
    seq = os.path.join(cache, "dams.geojsonseq")
    with open(seq, "w") as f:
        for r in sorted(recs, key=lambda r: (r["p"]["zg"], r["p"].get("id") or "")):
            f.write(to_geojsonseq_line(r) + "\n")
    tmp_tiles, tmp_meta = OUT_TILES[:-len(".pmtiles")] + ".candidate.pmtiles", OUT_META + ".candidate"
    subprocess.run(["tippecanoe", "-o", tmp_tiles, "-l", "dams", "-Z0", f"-z{MAX_ZOOM}", f"-d{TILE_DETAIL}", "--force", "-r1",
                    "--no-feature-limit", "--no-tile-size-limit",
                    "-j", json.dumps(zoom_gate_filter()),
                    "-n", "US dams (USACE National Inventory of Dams)", "-A",
                    "U.S. Army Corps of Engineers, National Inventory of Dams", seq], check=True)
    source_date = (last_change or "")[:10] or date.today().isoformat()
    meta = {
        "built": date.today().isoformat(),
        "source_date": source_date,
        "source": {"url": GPKG_URL, "last_change": last_change,
                   "csv_note": f"{CSV_URL} returned a truncated export (14,398 rows) on 2026-12-16; not used"},
        "attribution": "U.S. Army Corps of Engineers, National Inventory of Dams (public national file)",
        "kind_order": list(KINDS), "hazard_order": list(HAZARDS.values()),
        "zoom": {"major": 0, "large": 4, "hazard": 6, "all": 9, "max": MAX_ZOOM, "detail": TILE_DETAIL},
        "summary": summarize(recs, no_pos, over_cap, len(rows)),
        "_doc": DOC,
        "tiles_bytes": os.path.getsize(tmp_tiles),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(tmp_meta, "w") as f:
        json.dump(meta, f, indent=1)
    publish_build(meta, tmp_tiles, tmp_meta, args)
    print(json.dumps(meta["summary"], indent=1))


if __name__ == "__main__":
    main()
