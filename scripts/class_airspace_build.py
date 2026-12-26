#!/usr/bin/env python3
"""
US Class B, C and D airspace, and the Class E areas that start at the surface (FAA Aeronautical Information
Services, "Class Airspace" open data): the
static file behind the /data `class_airspace` layer, which stands every shelf of the controlled airspace
around US airports as a column from its published floor to its published ceiling (Map Master Prompt
Part 19.5 step 5, the low-airspace family; open_questions.md tc4). RAW reference geography as the FAA
publishes it: no predictive claim, no ladder gating, NOT FOR NAVIGATION.

SOURCE: the FAA's own ArcGIS feature service for the Class Airspace dataset (the FAA ADDS open-data
portal's "Class Airspace" layer, the same organisation, ssFJjBXIUyZDrSYZ, that serves the FAA chart tiles
the aero layers already read):
  https://services6.arcgis.com/ssFJjBXIUyZDrSYZ/arcgis/rest/services/Class_Airspace/FeatureServer/0
The service is refreshed by the FAA on the 56-day aeronautical chart cycle; its layer metadata's
editingInfo.dataLastEditDate is kept as the source date (2026-12-23 12:04 UTC on the first build, the eve
of the 2026-12-24 cycle). Licence: a US government work, not subject to copyright in the United States
(17 U.S.C. 105), as for every other FAA aeronautical product the platform reads (datacore/LICENSING_AUDIT.md).

WHAT IS KEPT (US classes only):
  LOCAL_TYPE CLASS_B, CLASS_C or CLASS_D, and CLASS_E2, CLASS_E3 or CLASS_E4 (kept as class "E" with its
  type in `et`). The service also carries rows from other countries' agencies
  (Mexico, Canada, the Bahamas, Indonesia ...) whose CLASS letter means their own national rules and whose
  limits are written differently (a Canadian zone's ceiling is in feet above the SURFACE); those rows have
  LOCAL_TYPE empty and are not kept.
  CLASS E (added 2026-12-25, open_questions ca2, first half): E2 is the Class E surface area around an
  airport without a full-time tower (or a tower's hours off), E3 and E4 are its extensions and the
  extensions of a Class C/D surface area: all three start at the surface. Their ceiling is almost always
  "to the overlying airspace" (UPPER_DESC AA, no number: usually up to the base of Class A at 18,000 ft
  MSL, or of a Class B/C shelf above): kept as {"ref": "OVL"}, which is NOT a height. The client outlines
  such an area on the surface and draws no column, because the FAA states no ceiling to stand it to; the
  few E2 areas with a published ceiling in feet above sea level stand as columns like any other shelf.
  E5 (700/1,200 ft above the GROUND transition areas, 3,300+ rows) and E6 (en-route domestic) are not
  read: their floors are above the ground and need a ground read under every shelf (the later slice).
  Per shelf: the class, the airport identifier (IDENT, ICAO_ID), the airspace's name, its sector name
  (Class B "AREA A" ... ), city and state, the lower and upper limit exactly as the FAA writes them
  (value, unit, reference, and the "above/to, not including" qualifiers), the hours code (H24 =
  continuous; NOTAM = part-time, the hours are published by notice or in the Chart Supplement) and its
  remark, and the outline.
  A limit is KEPT ONLY when it is a height this file can state exactly: upper = feet above mean sea level;
  lower = the surface, or feet above mean sea level. Every other combination is dropped and counted by
  reason in the file's `dropped`, never silently: on the first build ONE row, Yuma's Class D sector whose
  floor is "300 ft above the surface" (a ground-relative floor, which needs the ground read the Class E
  slice will bring).
  EXCLUSION = 1 rows are areas the class leaves OUT (5 on the first build). They are counted and not kept:
  drawn as a column they would read as airspace, which they are the opposite of.

GEOMETRY: the service's own outlines, simplified at the server to MAX_OFFSET_DEG (0.0008 degrees, about 90 m
at the equator and less than that north of it) at 5 decimal places; a shelf with a hole (a Class B ring
around an inner area) keeps its hole as a second ring. Rings are closed, [lon, lat].

OUTPUT: client/public/airspace/class_airspace.json, published through scripts/dataset_manifest.py's shrink
guard (dataset id class_airspace).
"""

import argparse
import json
import os
import sys
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATASET_ID = "class_airspace"
OUT_REL = "client/public/airspace/class_airspace.json"
OUT = os.path.join(ROOT, OUT_REL)
SERVICE = "https://services6.arcgis.com/ssFJjBXIUyZDrSYZ/arcgis/rest/services/Class_Airspace/FeatureServer/0"
USER_AGENT = "VolTradeAI-datamap/1.0 (+class airspace build; one read per chart cycle)"
KEEP_TYPES = {"CLASS_B": "B", "CLASS_C": "C", "CLASS_D": "D", "CLASS_E2": "E", "CLASS_E3": "E", "CLASS_E4": "E"}
# the Class E types kept; the ceiling "to the overlying airspace" is allowed for these only
E_TYPES = {"CLASS_E2": "E2", "CLASS_E3": "E3", "CLASS_E4": "E4"}
CLASS_ORDER = "BCDE"
FIELDS = ["OBJECTID", "IDENT", "ICAO_ID", "NAME", "CLASS", "LOCAL_TYPE", "SECTOR", "CITY", "STATE", "EXCLUSION",
          "UPPER_VAL", "UPPER_UOM", "UPPER_CODE", "UPPER_DESC", "LOWER_VAL", "LOWER_UOM", "LOWER_CODE", "LOWER_DESC",
          "WKHR_CODE", "WKHR_RMK", "MIL_CODE"]
MAX_OFFSET_DEG = 0.0008
PRECISION = 5
PAGE = 1000
# Law IV cap shared with client/src/lib/classAirspace/classAirspaceModel.ts maxFeatures (a test holds them equal)
MAX_FEATURES = 3000
HOURS = {"H24": "continuous", "NOTAM": "part-time", "RMK": "see remark"}


def _txt(v, cap=120):
    if v is None:
        return None
    s = str(v).strip()
    if not s or s in ("<Null>", "None"):
        return None
    return s[:cap]


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and abs(x) < 1e7 else None


def lower_limit(a):
    """The lower limit as kept: {"ref": "SFC"} or {"ref": "MSL", "ft": n}, plus "ani" when the FAA writes
    "above, not including". None = not a height this file states exactly (the row is dropped)."""
    code, uom, val = _txt(a.get("LOWER_CODE")), _txt(a.get("LOWER_UOM")), _num(a.get("LOWER_VAL"))
    out = None
    if code == "SFC" and (val is None or val == 0):
        out = {"ref": "SFC"}
    elif code == "MSL" and uom == "FT" and val is not None and val >= 0:
        out = {"ref": "SFC"} if val == 0 else {"ref": "MSL", "ft": int(round(val))}
    if out is not None and _txt(a.get("LOWER_DESC")) == "ANI":
        out["ani"] = True
    return out


def upper_limit(a, allow_overlying=False):
    """The upper limit as kept: {"ref": "MSL", "ft": n}, plus "tni" when the FAA writes "to, not including".
    With allow_overlying (Class E only): the FAA's "to the overlying airspace" (UPPER_DESC AA, no value) is
    kept as {"ref": "OVL"}, a ceiling that is NOT a height."""
    code, uom, val = _txt(a.get("UPPER_CODE")), _txt(a.get("UPPER_UOM")), _num(a.get("UPPER_VAL"))
    if allow_overlying and _txt(a.get("UPPER_DESC")) == "AA" and code is None and (val is None or val < 0):
        return {"ref": "OVL"}
    if not (code == "MSL" and uom == "FT" and val is not None and val > 0):
        return None
    out = {"ref": "MSL", "ft": int(round(val))}
    if _txt(a.get("UPPER_DESC")) == "TNI":
        out["tni"] = True
    return out


def clean_rings(geom):
    """The feature's rings as closed [lon, lat] lists at PRECISION decimals; degenerate rings dropped."""
    out = []
    for ring in (geom or {}).get("rings") or []:
        pts = []
        for p in ring:
            if len(p) < 2:
                continue
            lon, lat = _num(p[0]), _num(p[1])
            if lon is None or lat is None or abs(lat) > 90 or abs(lon) > 180:
                continue
            q = [round(lon, PRECISION), round(lat, PRECISION)]
            if not pts or pts[-1] != q:
                pts.append(q)
        if len(pts) >= 3 and pts[0] != pts[-1]:
            pts.append(list(pts[0]))
        if len(pts) >= 4:
            out.append(pts)
    return out


def record_from_feature(f):
    """One service feature -> (record, None) or (None, drop reason)."""
    a = (f or {}).get("attributes") or {}
    lt = _txt(a.get("LOCAL_TYPE")) or ""
    cls = KEEP_TYPES.get(lt)
    if not cls:
        return None, "not_kept_class"
    if _txt(a.get("EXCLUSION")) == "1":
        return None, "exclusion_area"
    lo, hi = lower_limit(a), upper_limit(a, allow_overlying=lt in E_TYPES)
    if lo is None:
        return None, "lower_not_stated_exactly"
    if hi is None:
        return None, "upper_not_stated_exactly"
    if hi["ref"] == "MSL" and lo.get("ft", 0) >= hi["ft"]:
        return None, "ceiling_not_above_floor"
    rings = clean_rings(f.get("geometry"))
    if not rings:
        return None, "no_outline"
    r = {"c": cls, "id": _txt(a.get("IDENT"), 8), "icao": _txt(a.get("ICAO_ID"), 8), "n": _txt(a.get("NAME")),
         "s": _txt(a.get("SECTOR"), 60), "city": _txt(a.get("CITY"), 60), "st": _txt(a.get("STATE"), 4),
         "lo": lo, "hi": hi, "h": _txt(a.get("WKHR_CODE"), 8), "hr": _txt(a.get("WKHR_RMK"), 200),
         "oid": int(a["OBJECTID"]) if _num(a.get("OBJECTID")) is not None else None, "r": rings}
    if lt in E_TYPES:
        r["et"] = E_TYPES[lt]
    if (_txt(a.get("MIL_CODE")) or "").upper().startswith("MIL"):
        r["mil"] = True
    return {k: v for k, v in r.items() if v is not None}, None


def summarize(recs, dropped, total):
    by_class = {}
    for r in recs:
        by_class[r["c"]] = by_class.get(r["c"], 0) + 1
    return {
        "count": len(recs), "read": total, "by_class": dict(sorted(by_class.items())),
        "raised_floor": sum(1 for r in recs if r["lo"]["ref"] == "MSL"),
        "part_time": sum(1 for r in recs if r.get("h") == "NOTAM"),
        "to_overlying": sum(1 for r in recs if r["hi"]["ref"] == "OVL"),
        "with_hole": sum(1 for r in recs if len(r["r"]) > 1),
        "airports": len({(r["c"], r.get("id")) for r in recs}),
        "corners": sum(len(ring) - 1 for r in recs for ring in r["r"]),
        "dropped": dict(sorted(dropped.items())),
    }


def build_doc(features, source_edit_ms, built_at):
    recs, dropped = [], {}
    for f in features:
        r, why = record_from_feature(f)
        if r is None:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        recs.append(r)
    recs.sort(key=lambda r: (CLASS_ORDER.index(r["c"]), r.get("id") or "", r.get("s") or "", r.get("oid") or 0))
    if len(recs) > MAX_FEATURES:
        dropped["over_cap"] = len(recs) - MAX_FEATURES
        recs = recs[:MAX_FEATURES]
    src = (datetime.fromtimestamp(source_edit_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
           if source_edit_ms else None)
    return {
        "_doc": "US Class B/C/D airspace shelves and Class E surface areas (E2/E3/E4, type in et) as the FAA publishes "
                "them (scripts/class_airspace_build.py). lo/hi = the lower/upper limit: ref SFC (the surface) or MSL with "
                "ft = feet above mean sea level; hi ref OVL = 'to the overlying airspace' (Class E only; the FAA states no "
                "height); ani = 'above, not including', tni = 'to, not including'. h = hours code (H24 continuous, NOTAM part-time), hr = the FAA's "
                "hours remark. r = rings [lon, lat], closed; a second ring is a hole. Not for navigation.",
        # no build time in the file: the manifest records it, and identical FAA data must give identical bytes
        # (the scheduler's weekly rebuild then publishes nothing until the FAA edits the service)
        "source_date": src, "source": SERVICE,
        "attribution": "FAA Aeronautical Information Services, Class Airspace (US government work)",
        "licence": "US government work, not subject to copyright in the United States (17 U.S.C. 105)",
        "simplified_deg": MAX_OFFSET_DEG,
        "summary": summarize(recs, dropped, len(features)),
        "rows": recs,
    }


def _get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_features():
    where = "LOCAL_TYPE IN (" + ",".join(f"'{t}'" for t in KEEP_TYPES) + ")"
    feats, off = [], 0
    while True:
        q = urllib.parse.urlencode({"where": where, "outFields": ",".join(FIELDS), "outSR": 4326,
                                    "geometryPrecision": PRECISION, "maxAllowableOffset": MAX_OFFSET_DEG,
                                    "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": PAGE, "f": "json"})
        d = _get(f"{SERVICE}/query?{q}", timeout=300)
        if "error" in d:
            raise SystemExit(f"service error: {d['error']}")
        page = d.get("features") or []
        feats += page
        if not d.get("exceededTransferLimit") or not page:
            break
        off += len(page)
    meta = _get(f"{SERVICE}?f=json")
    return feats, ((meta.get("editingInfo") or {}).get("dataLastEditDate"))


def manifest_inputs(doc):
    s = doc["summary"]
    return {
        "sources": [{"id": "faa-class-airspace", "name": "FAA Aeronautical Information Services, Class Airspace feature service",
                     "url": SERVICE, "as_of": doc.get("source_date"), "licence": doc["licence"],
                     "commercial_use": True, "share_alike": False, "feature_count": s["count"]}],
        "licence": doc["licence"], "attribution": doc["attribution"], "feature_count": s["count"],
        "coverage": {**{"by_class." + k: v for k, v in s["by_class"].items()}, "raised_floor": s["raised_floor"],
                     "part_time": s["part_time"], "to_overlying": s["to_overlying"]},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", help="read a saved service answer (a JSON list of features) instead of the service")
    ap.add_argument("--source-edit-ms", type=int, help="with --features: the service's dataLastEditDate")
    ap.add_argument("--cache", help="directory for the service answer (reused when present: a resumable run)")
    ap.add_argument("--allow-shrink", metavar="REASON")
    args = ap.parse_args(argv)
    cached = os.path.join(args.cache, "class_airspace_features.json") if args.cache else None
    if args.features:
        with open(args.features) as f:
            feats = json.load(f)
        edit = args.source_edit_ms
    elif cached and os.path.exists(cached):
        with open(cached) as f:
            saved = json.load(f)
        feats, edit = saved["features"], saved.get("source_edit_ms")
    else:
        feats, edit = fetch_features()
        if cached:
            os.makedirs(args.cache, exist_ok=True)
            with open(cached + ".part", "w") as f:
                json.dump({"source_edit_ms": edit, "features": feats}, f)
            os.replace(cached + ".part", cached)
    built_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc = build_doc(feats, edit, built_at)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="class_airspace.", suffix=".candidate.json", dir=os.path.dirname(OUT))
    with os.fdopen(fd, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=built_at, builder_script="scripts/class_airspace_build.py",
                              override_reason=args.allow_shrink, **manifest_inputs(doc))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); the served file is unchanged.")
    print(json.dumps(doc["summary"], indent=1))


if __name__ == "__main__":
    main()
