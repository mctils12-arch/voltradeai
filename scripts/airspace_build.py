#!/usr/bin/env python3
"""
3D FAA airspace (Mike's work order 2026-12-16, item 7, verbatim: "3D FAA
AIRSPACE — Class B/C/D (and SUA if clean) from FAA public airspace data,
translucent volumes at their real floor/ceiling altitudes (the "upside-down
wedding cake"), in the altitude-stacked system.")

Writes ONE committed file the /data map draws as translucent volumes:
  client/public/airspace/class_bcd.json

SOURCE (read 2026-12-16): the FAA Aeronautical Data Delivery Service (ADDS)
public ArcGIS layer "Class_Airspace" (the FAA's NASR class-airspace shapes,
the same shapes the FAA's sectional charts print), plus the ADDS "US_Airport"
layer for field elevations. A US government work: no copyright in the United
States (17 USC 105), commercial use fine. The FAA says these are not for
navigation; the card says so.

SCOPE: the FAA's US Class B, C and D shelves only (LOCAL_TYPE CLASS_B /
CLASS_C / CLASS_D). The same FAA layer also carries ~190 foreign shapes
(Canadian/Mexican TCAs and CTLZs, Indonesian TMAs) tagged with a class letter
but NO LOCAL_TYPE; those are another country's class scheme, so they are left
out and counted. Shapes the FAA marks EXCLUSION=1 (VFR-corridor carve-outs
that are NOT part of the Class B) are left out and counted, never drawn as
airspace.

ALTITUDES — published values, converted, never guessed (altitude_ft below):
  * FT + MSL ("500 FT MSL"): feet above mean sea level, used directly.
  * FT + SFC with value 0: the surface. Drawn from the ground.
  * FT + SFC with value > 0: feet above the surface (AGL). Converted to MSL
    with the field elevation of the airport the shelf belongs to (ADDS
    US_Airport ELEVATION, joined by the shelf's IDENT); without an elevation
    the shelf is not given an MSL value and is left out and counted. (None of
    the FAA's US Class B/C/D rows used this form on 2026-12-16; kept for the
    next cycle.)
  * FL + STD ("FL 100"): a flight level, i.e. pressure altitude in hundreds of
    feet. Drawn at FL x 100 ft as if MSL; the card says it is a pressure
    altitude.
  * -9998 is the FAA's code for "up to but not including Class A" (FL180).
The raw values (value, unit, reference, and the FAA's TI / TNI / ANI words:
to-and-including, to-but-not-including, above-but-not-including) are kept on
every feature for the card.

HEIGHTS ON THE MAP: two pairs per shelf, both from the numbers above.
  base_m/top_m      metres MSL (SFC = 0). Used on the flat map and the globe
                    without 3D terrain, where the ground is drawn at sea level.
  base_ag_m/top_ag_m metres above the AIRPORT's field elevation (clamped at 0).
                    Used with 3D terrain on: MapLibre sets an extrusion on the
                    terrain under it, so an MSL height there would be lifted
                    twice. The field elevation is the reference: exact at the
                    airport, off by the local relief away from it (stated on
                    the card).

CYCLE: class airspace changes on the FAA's 56-day charting dates. The layer's
own last-edit date is read from the service; the cycle is the 56-day chart
date on or before it (anchor 2026-01-22, scripts/faa_charts/cycle.py), and the
28-day AIRAC cycle number is computed from the same anchor (AIRAC 2601 =
2026-01-22). Re-run this script each cycle.

Usage: python3 scripts/airspace_build.py [--out PATH]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from typing import Dict, Iterable, List, Optional, Tuple

ADDS = "https://services6.arcgis.com/ssFJjBXIUyZDrSYZ/arcgis/rest/services"
CLASS_URL = f"{ADDS}/Class_Airspace/FeatureServer/0"
AIRPORT_URL = f"{ADDS}/US_Airport/FeatureServer/0"
USER_AGENT = "voltradeai-datacore/1.0 (FAA airspace bake)"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_REL = "client/public/airspace/class_bcd.json"
OUT_DEFAULT = os.path.join(HERE, "..", OUT_REL)
DATASET_ID = "faa_airspace_bcd"
BUILDER = "scripts/airspace_build.py"

FT_TO_M = 0.3048
CLASS_A_FLOOR_FT = 18000  # FL180, the floor of Class A (14 CFR 71.33)
BELOW_CLASS_A = -9998
US_LOCAL_TYPES = {"CLASS_B": "B", "CLASS_C": "C", "CLASS_D": "D"}
# AIRAC 2601 and the 56-day chart cycle share this anchor (FAA_CYCLE_ANCHOR)
AIRAC_ANCHOR = dt.date(2026, 1, 22)
AIRAC_DAYS = 28
CHART_DAYS = 56
COORD_DECIMALS = 5  # ~1 m; the FAA's own shapes carry ~1e-8 deg
SIMPLIFY_DEG = 0.0003  # ~33 m Douglas-Peucker: the charted shapes are drawn at NM scale; 111k -> 69k vertices (render cost, measured 2026-12-16)

OUT_FIELDS = ",".join([
    "OBJECTID", "IDENT", "ICAO_ID", "NAME", "CLASS", "LOCAL_TYPE", "SECTOR", "CITY", "STATE",
    "UPPER_DESC", "UPPER_VAL", "UPPER_UOM", "UPPER_CODE",
    "LOWER_DESC", "LOWER_VAL", "LOWER_UOM", "LOWER_CODE",
    "WKHR_CODE", "WKHR_RMK", "EXCLUSION",
])

DESC_WORDS = {"TI": "to and including", "TNI": "up to but not including", "ANI": "above but not including"}


# ── pure helpers (unit-tested in test_airspace_build.py) ─────────────────────

def altitude_ft(val: Optional[float], uom: Optional[str], code: Optional[str],
                ground_ft: Optional[float]) -> Tuple[Optional[float], bool, str]:
    """(feet MSL or None, is_surface, basis) for one published limit.

    basis: "msl" | "surface" | "agl+field" | "flight_level" | "below_class_a" | "unknown"
    """
    if val is None:
        return None, False, "unknown"
    v = float(val)
    if v == BELOW_CLASS_A:
        return float(CLASS_A_FLOOR_FT), False, "below_class_a"
    u = (uom or "").upper()
    c = (code or "").upper()
    if u == "FL" or c == "STD":
        return v * 100.0, False, "flight_level"
    if u == "FT" and c == "MSL":
        return v, False, "msl"
    if u == "FT" and c == "SFC":
        if v == 0:
            return 0.0, True, "surface"
        if ground_ft is None:
            return None, False, "unknown"
        return v + float(ground_ft), False, "agl+field"
    return None, False, "unknown"


def raw_limit(val: Optional[float], uom: Optional[str], code: Optional[str], desc: Optional[str]) -> str:
    """The FAA's own words for a limit, e.g. '7000 FT MSL (to and including)'."""
    if val is None:
        return "not published"
    if float(val) == BELOW_CLASS_A:
        return "up to but not including Class A (FAA code -9998)"
    v = int(val) if float(val).is_integer() else val
    if (code or "").upper() == "SFC" and float(val) == 0:
        s = "SFC (surface)"
    elif (uom or "").upper() == "FL":
        s = f"FL {v}"
    else:
        s = f"{v} {uom or ''} {code or ''}".replace("  ", " ").strip()
    w = DESC_WORDS.get((desc or "").upper())
    return f"{s} ({w})" if w else s


def airac_cycle(day: dt.date) -> Tuple[str, dt.date]:
    """(AIRAC id 'YYNN', effective date) of the 28-day cycle containing `day`."""
    k = (day - AIRAC_ANCHOR).days // AIRAC_DAYS
    eff = AIRAC_ANCHOR + dt.timedelta(days=k * AIRAC_DAYS)
    # number within the effective date's year: count cycles since the first of that year
    first = AIRAC_ANCHOR
    while first.year < eff.year:
        first += dt.timedelta(days=AIRAC_DAYS)
    while first.year > eff.year:
        first -= dt.timedelta(days=AIRAC_DAYS)
    while (first - dt.timedelta(days=AIRAC_DAYS)).year == eff.year:
        first -= dt.timedelta(days=AIRAC_DAYS)
    n = (eff - first).days // AIRAC_DAYS + 1
    return f"{eff.year % 100:02d}{n:02d}", eff


def chart_cycle(day: dt.date) -> dt.date:
    """Start of the 56-day chart cycle containing `day`."""
    k = (day - AIRAC_ANCHOR).days // CHART_DAYS
    return AIRAC_ANCHOR + dt.timedelta(days=k * CHART_DAYS)


def heights(floor_ft: float, ceil_ft: float, ground_ft: Optional[float]) -> Dict[str, float]:
    """Metres MSL and metres above the field elevation (for the terrain mesh)."""
    g = float(ground_ft) if ground_ft is not None else 0.0
    return {
        "base_m": round(floor_ft * FT_TO_M, 1),
        "top_m": round(ceil_ft * FT_TO_M, 1),
        "base_ag_m": round(max(0.0, (floor_ft - g)) * FT_TO_M, 1) if floor_ft > 0 else 0.0,
        "top_ag_m": round(max(0.0, (ceil_ft - g)) * FT_TO_M, 1),
    }


def clean_ident(v: Optional[str]) -> Optional[str]:
    """The FAA layer writes some missing idents as the literal text '<Null>'."""
    s = (v or "").strip()
    return None if not s or s.upper() == "<NULL>" else s


def round_coords(geom: dict, nd: int = COORD_DECIMALS) -> dict:
    def r(c):
        if isinstance(c[0], (int, float)):
            return [round(c[0], nd), round(c[1], nd)]
        return [r(x) for x in c]
    return {"type": geom["type"], "coordinates": r(geom["coordinates"])}


def simplify(geom: dict) -> dict:
    try:
        from shapely.geometry import mapping, shape
    except ImportError:  # shapely is optional: unsimplified is still correct
        return geom
    s = shape(geom).simplify(SIMPLIFY_DEG, preserve_topology=True)
    if s.is_empty:
        return geom
    return json.loads(json.dumps(mapping(s)))


def build_feature(attrs: dict, geom: dict, elev: Dict[str, float]) -> Tuple[Optional[dict], Optional[str]]:
    """(feature, None) or (None, reason it was left out)."""
    lt = attrs.get("LOCAL_TYPE")
    cls = US_LOCAL_TYPES.get(lt or "")
    if not cls:
        return None, "not_us_class_bcd"
    if str(attrs.get("EXCLUSION") or "0") == "1":
        return None, "exclusion_area"
    if not geom or not geom.get("coordinates"):
        return None, "no_geometry"
    ident = clean_ident(attrs.get("IDENT"))
    ground = elev.get(ident) if ident else None
    lo_ft, lo_sfc, lo_basis = altitude_ft(attrs.get("LOWER_VAL"), attrs.get("LOWER_UOM"), attrs.get("LOWER_CODE"), ground)
    hi_ft, _hi_sfc, hi_basis = altitude_ft(attrs.get("UPPER_VAL"), attrs.get("UPPER_UOM"), attrs.get("UPPER_CODE"), ground)
    if lo_ft is None or hi_ft is None:
        return None, "limit_unconvertible"
    if hi_ft <= lo_ft:
        return None, "ceiling_not_above_floor"
    props = {
        "oid": attrs.get("OBJECTID"),
        "cls": cls,
        "name": attrs.get("NAME") or "",
        "sector": attrs.get("SECTOR") or None,
        "ident": ident or None,
        "icao": attrs.get("ICAO_ID") or None,
        "city": attrs.get("CITY") or None,
        "state": attrs.get("STATE") or None,
        "floor_ft": round(lo_ft),
        "ceil_ft": round(hi_ft),
        "floor_sfc": lo_sfc,
        "floor_basis": lo_basis,
        "ceil_basis": hi_basis,
        "ground_ft": round(ground) if ground is not None else None,
        "lo_raw": raw_limit(attrs.get("LOWER_VAL"), attrs.get("LOWER_UOM"), attrs.get("LOWER_CODE"), attrs.get("LOWER_DESC")),
        "hi_raw": raw_limit(attrs.get("UPPER_VAL"), attrs.get("UPPER_UOM"), attrs.get("UPPER_CODE"), attrs.get("UPPER_DESC")),
        "hours": attrs.get("WKHR_CODE") or None,
        "hours_rmk": attrs.get("WKHR_RMK") or None,
    }
    props.update(heights(lo_ft, hi_ft, ground))
    return {"type": "Feature", "properties": props, "geometry": round_coords(simplify(geom))}, None


# ── network ───────────────────────────────────────────────────────────────────

def _get(url: str, params: dict) -> dict:
    q = url + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            req = urllib.request.Request(q, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8"))
            # ArcGIS reports quota and query errors as HTTP 200 + {"error": ...}:
            # never read that as an empty answer
            if isinstance(d, dict) and d.get("error"):
                raise RuntimeError(f"ADDS error {d['error'].get('code')}: {d['error'].get('message')}")
            return d
        except Exception as e:  # network blips and the per-minute quota: wait, retry, then raise loudly
            if attempt == 3:
                raise RuntimeError(f"ADDS request failed after 4 tries: {q[:160]}: {e}") from e
            time.sleep(65 if "429" in str(e) or "quota" in str(e).lower() else 2 ** attempt)
    raise RuntimeError("unreachable")


def fetch_paged(url: str, where: str, fields: str, geometry: bool, page: int = 1000) -> Iterable[dict]:
    off = 0
    while True:
        d = _get(url + "/query", {
            "where": where, "outFields": fields, "returnGeometry": "true" if geometry else "false",
            "outSR": 4326, "f": "geojson" if geometry else "json",
            "resultOffset": off, "resultRecordCount": page, "orderByFields": "OBJECTID",
        })
        feats = d.get("features") or []
        for f in feats:
            yield f
        if len(feats) < page and not d.get("exceededTransferLimit") and not (d.get("properties") or {}).get("exceededTransferLimit"):
            return
        off += len(feats)
        if not feats:
            return


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="write here instead of publishing through the dataset manifest")
    ap.add_argument("--allow-shrink", metavar="REASON")
    a = ap.parse_args(argv)

    meta = _get(CLASS_URL, {"f": "json"})
    edit_ms = (meta.get("editingInfo") or {}).get("dataLastEditDate") or (meta.get("editingInfo") or {}).get("lastEditDate")
    edit_day = dt.datetime.fromtimestamp(edit_ms / 1000, dt.timezone.utc).date() if edit_ms else None

    where = "CLASS IN ('B','C','D')"
    rows = list(fetch_paged(CLASS_URL, where, OUT_FIELDS, True))
    idents = sorted({i for i in (clean_ident((f.get("properties") or {}).get("IDENT")) for f in rows) if i})
    elev: Dict[str, float] = {}
    for i in range(0, len(idents), 150):
        chunk = idents[i:i + 150]
        w = "IDENT IN (" + ",".join("'" + s.replace("'", "''") + "'" for s in chunk) + ")"
        for f in fetch_paged(AIRPORT_URL, w, "IDENT,ELEVATION", False):
            at = f.get("attributes") or {}
            if at.get("IDENT") and isinstance(at.get("ELEVATION"), (int, float)):
                elev[at["IDENT"]] = float(at["ELEVATION"])

    feats: List[dict] = []
    left_out: Dict[str, int] = {}
    for f in rows:
        feat, why = build_feature(f.get("properties") or {}, f.get("geometry") or {}, elev)
        if feat:
            feats.append(feat)
        else:
            left_out[why] = left_out.get(why, 0) + 1
    # biggest shelves first so a smaller shelf inside a bigger one is drawn after it
    if not feats:
        raise SystemExit(f"no Class B/C/D shelves built from {len(rows)} rows ({left_out}); refusing to write an empty layer")
    feats.sort(key=lambda x: (x["properties"]["cls"], -x["properties"]["top_m"], x["properties"]["oid"] or 0))
    counts = {c: sum(1 for x in feats if x["properties"]["cls"] == c) for c in ("B", "C", "D")}
    airac = airac_cycle(edit_day) if edit_day else (None, None)
    doc = {
        "type": "FeatureCollection",
        "meta": {
            "source": "FAA Aeronautical Data Delivery Service (ADDS): Class_Airspace and US_Airport",
            "source_url": CLASS_URL,
            "license": "US government work, no copyright in the United States (17 USC 105); not for navigation",
            "data_last_edit": edit_day.isoformat() if edit_day else None,
            "chart_cycle": chart_cycle(edit_day).isoformat() if edit_day else None,
            "next_chart_cycle": (chart_cycle(edit_day) + dt.timedelta(days=CHART_DAYS)).isoformat() if edit_day else None,
            "airac": airac[0],
            "airac_effective": airac[1].isoformat() if airac[1] else None,
            "fetched_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "counts": counts,
            "left_out": left_out,
            "airports_with_elevation": len(elev),
            "airports_referenced": len(idents),
        },
        "features": feats,
    }
    out = a.out or (OUT_DEFAULT + ".candidate")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    print(json.dumps(doc["meta"], indent=1))
    if a.out:
        print(f"wrote {out} ({os.path.getsize(out) / 1e6:.2f} MB, {len(feats)} shelves)")
        return 0
    m = publish(out, doc, override_reason=a.allow_shrink)
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']})")
    print(f"published {OUT_REL} version {m['version']} ({len(feats)} shelves)")
    return 0


def manifest_inputs(doc: dict) -> dict:
    m = doc["meta"]
    return {"sources": [{"id": "faa_adds_class_airspace", "name": "FAA ADDS Class_Airspace (NASR class airspace shapes)",
                         "as_of": m.get("data_last_edit"), "licence": "US government work (public domain in the US)",
                         "commercial_use": True, "share_alike": False, "feature_count": len(doc["features"])},
                        {"id": "faa_adds_us_airport", "name": "FAA ADDS US_Airport (field elevations)",
                         "as_of": m.get("data_last_edit"), "licence": "US government work (public domain in the US)",
                         "commercial_use": True, "share_alike": False, "feature_count": m.get("airports_with_elevation", 0)}],
            "licence": "US government work (public domain in the US); not for navigation",
            "attribution": "FAA Aeronautical Data Delivery Service (ADDS)",
            "feature_count": len(doc["features"]),
            "coverage": {"class_b": m["counts"]["B"], "class_c": m["counts"]["C"], "class_d": m["counts"]["D"]}}


def publish(candidate: str, doc: dict, override_reason: Optional[str] = None) -> dict:
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    built = doc["meta"].get("fetched_at") or dm.utc_now_iso()
    return dm.publish_repo_build(DATASET_ID, [(OUT_REL, candidate)], built_at=built, builder_script=BUILDER,
                                 override_reason=override_reason, **manifest_inputs(doc))


if __name__ == "__main__":
    sys.exit(main())
