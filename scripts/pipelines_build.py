#!/usr/bin/env python3
"""
Oil and gas pipelines: vector-tile layer builder (RAW reference geography, no
predictive claim). Owner 2026-12-07: "add oil rigs and pipe lines and the info
on them"; "what they are and who owns them, where they go, what data they have
flowing".

OUTPUT: client/public/tiles/pipelines.pmtiles (one source-layer "pipelines",
zoom-gated: low zooms carry only trunk lines) + client/public/tiles/
pipelines.meta.json (counts, sources, data age; read by the layer's status
line). A whole-world line set is NOT shipped as one GeoJSON drawn at every
zoom (research/scale_program.md).

SOURCES (licences read at the source 2026-12-07, datacore/LICENSING_AUDIT.md):
  * US EIA pipeline layers (crude oil trunk, petroleum products, hydrocarbon
    gas liquids, natural gas interstate/intrastate), served by DOE's National
    Energy Technology Laboratory (arcgis.netl.doe.gov Hosted/EIA_pipeline_data).
    eia.gov/about/copyrights_reuse.php: "U.S. government publications are in
    the public domain and are not subject to copyright protection."
    EIA's own atlas service now requires a token; NETL's is the federal copy.
  * Norwegian Offshore Directorate FactMaps, transport pipelines (layer 6100),
    NLOD 2.0 (same terms as the platforms layer).
  * OpenStreetMap man_made=pipeline with an oil/gas-family `substance` tag
    (ODbL), everywhere else, and in the US/Norway only where it is NOT already
    drawn by EIA/Sodir.
  * Global Energy Monitor pipeline trackers: owner and service status ONLY,
    joined by name (scripts/pipelines_gem.py), no route. CC BY 4.0, but the
    download form asks for a non-commercial promise: used while the site is not
    commercial (owner, 2026-12-15), kept in its own file so it can be removed.
  NOT used: PHMSA NPMS (public GIS
  export restricted to government/operators), anything paid.

NO DOUBLE DRAWING: an OSM way inside the EIA or Sodir coverage is dropped when
at least DUP_SHARE of its sampled points lie within DUP_M of an authority line
(the authority line is drawn; the OSM way would repeat it).

SUBSTANCE (colour), from the source's own code/tag only, decode table below.
STATUS (dash): OSM lifecycle tags, Sodir phase; EIA publishes operating lines
only (no status claim beyond "in EIA's operating set").
ZOOM GATES (property "zg", applied by tippecanoe's -j filter on $zoom):
  major (z0)   EIA crude/products/HGL lines, EIA interstate gas, every Sodir
               line, OSM lines with diameter >= MAJOR_DIAMETER_MM or longer
               than MAJOR_KM;
  trunk (z4)   other EIA gas, OSM usage=transmission, diameter >=
               TRUNK_DIAMETER_MM or longer than TRUNK_KM;
  local (z7)   other OSM lines; distribution (z9) OSM usage=distribution.
EIA's touching pieces with identical attributes are joined first
(merge_segments): the tiler drops sub-pixel pieces at low zooms.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_TILES = os.path.join(ROOT, "client", "public", "tiles", "pipelines.pmtiles")
OUT_META = os.path.join(ROOT, "client", "public", "tiles", "pipelines.meta.json")
LAYERS_JSON = os.path.join(ROOT, "datacore", "layers.json")
USER_AGENT = "voltradeai-reference-geography/1.0 (pipelines layer build)"
NETL = "https://arcgis.netl.doe.gov/server/rest/services/Hosted/EIA_pipeline_data/FeatureServer"
EIA_LAYERS = {0: "ngl", 1: "products", 2: "crude", 3: "gas"}
EIA_LAYER_NAMES = {0: "Hydrocarbon Gas Liquids (HGL) Pipelines", 1: "Petroleum Products Pipelines",
                   2: "Crude Oil Trunk Pipelines", 3: "Natural Gas Interstate and Intrastate Pipelines"}
SODIR = "https://factmaps.sodir.no/api/rest/services/DataService/Data/FeatureServer/6100"
OVERPASS_MIRRORS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass-api.de/api/interpreter"]

SUBSTANCES = ("crude", "oil", "products", "gas", "ngl", "oil_gas", "co2", "hydrogen")
# OSM `substance` (lower-case, split on ";") -> class. Only these values are kept.
OSM_SUBSTANCE = {
    "crude_oil": "crude", "crude": "crude",
    "oil": "oil",
    "fuel": "products", "petroleum": "products", "diesel": "products", "gasoline": "products",
    "petrol": "products", "kerosene": "products", "jet_fuel": "products", "naphtha": "products",
    "fuel_oil": "products", "heating_oil": "products",
    "gas": "gas", "natural_gas": "gas", "cng": "gas", "lng": "gas",
    "lpg": "ngl", "ngl": "ngl", "condensate": "ngl", "propane": "ngl", "butane": "ngl", "ethane": "ngl",
    "hydrocarbons": "oil_gas",
    "co2": "co2", "carbon_dioxide": "co2",
    "hydrogen": "hydrogen",
}
SODIR_MEDIUM = {"Gas": "gas", "Oil": "oil", "Condensate": "ngl", "Co2 injection": "co2"}
OSM_REGEX = ("^(" + "|".join(sorted(OSM_SUBSTANCE, key=len, reverse=True)) + ")(;.*)?$")
STATUSES = ("operating", "inactive", "planned")
SODIR_PHASE = {"IN SERVICE": "operating", "DECOMMISSIONED": "inactive", "ABANDONED IN PLACE": "inactive",
               "INSTALLATION": "planned"}
DUP_M = 400
DUP_SHARE = 0.8
TRUNK_DIAMETER_MM = 500
TRUNK_KM = 50
MINZOOM_LOCAL = 7
MINZOOM_TRUNK = 4
MAJOR_DIAMETER_MM = 700
MAJOR_KM = 200
MINZOOM_DISTRIBUTION = 9
MINZOOM_LONG_ONLY = 5      # contract output only: OSM lines that are trunk by length alone (contract_feature)
# deepest baked zoom, measured 2026-12-07 with every gated line kept (no drop-by-rate): z10 33.7 MB, z9 20.6 MB
# (before distribution lines were added at z9), z8 12.9 MB. MapLibre overzooms beyond it.
MAX_ZOOM = 9
MAX_FEATURES = 400000      # mirrored by PIPELINE_MAX_FEATURES in client/src/lib/pipelines.ts
TILE_DEG = 20


def osm_substance(tag):
    """Class for an OSM substance tag, or None. A two-class mix of oil and gas
    is 'oil_gas'; any other mix takes no guess."""
    vals = [v.strip().lower() for v in (tag or "").split(";") if v.strip()]
    classes = {OSM_SUBSTANCE.get(v) for v in vals}
    if not vals or None in classes:
        return None
    if len(classes) == 1:
        return classes.pop()
    if classes <= {"oil", "gas", "crude", "oil_gas"}:
        return "oil_gas"
    return None


def osm_status(tags):
    if any(k in tags for k in ("disused:man_made", "abandoned:man_made")) or tags.get("disused") == "yes" \
            or tags.get("abandoned") == "yes" or tags.get("substance") in ("none", "out of use"):
        return "inactive"
    if any(k in tags for k in ("construction:man_made", "proposed:man_made")) or tags.get("construction") == "yes" \
            or tags.get("proposed") == "yes":
        return "planned"
    return "operating"


# ── shared six-class status (client/src/lib/assetStatus.ts; Map Master Prompt Part 4) ──
STATUS_CLASSES = ("operating", "construction", "proposed", "shut_in", "abandoned", "unknown")
SODIR_PHASE_CLASS = {"IN SERVICE": "operating", "INSTALLATION": "construction", "FABRICATION": "construction",
                     "FUTURE": "proposed", "SHUT DOWN": "shut_in", "DECOMMISSIONED": "abandoned",
                     "ABANDONED IN PLACE": "abandoned", "PARTLY REMOVED": "abandoned"}


def osm_status_class(tags):
    """OSM lifecycle tags -> the shared status class. No lifecycle tag -> "unknown" (mapped as existing,
    service not tagged). Abandoned wins over disused; construction over proposed. Never inferred."""
    if any(k.startswith("abandoned:") for k in tags) or tags.get("abandoned") == "yes":
        return "abandoned"
    if any(k.startswith("disused:") for k in tags) or tags.get("disused") == "yes" \
            or tags.get("substance") in ("none", "out of use"):
        return "shut_in"
    if any(k.startswith("construction:") for k in tags) or tags.get("construction") in ("yes", "pipeline"):
        return "construction"
    if any(k.startswith("proposed:") for k in tags) or tags.get("proposed") in ("yes", "pipeline"):
        return "proposed"
    return "unknown"


def _ms_date(v):
    """ArcGIS epoch milliseconds -> YYYY-MM-DD, or None."""
    if isinstance(v, (int, float)) and v > 0:
        return datetime.fromtimestamp(v / 1000, tz=timezone.utc).date().isoformat()
    return None


def parse_diameter_mm(v):
    """OSM diameter (mm by convention; "24\"" or "24 in" inches) -> mm, or None."""
    s = (v or "").strip().lower().replace(",", ".")
    m = re.match(r'^([0-9]+(?:\.[0-9]+)?)\s*(mm|cm|m|in|inch|inches|")?$', s)
    if not m:
        return None
    n = float(m.group(1))
    unit = m.group(2) or "mm"
    mm = n * {"mm": 1, "cm": 10, "m": 1000, "in": 25.4, "inch": 25.4, "inches": 25.4, '"': 25.4}[unit]
    return int(round(mm)) if 10 <= mm <= 5000 else None


def line_km(coords):
    km = 0.0
    for i in range(1, len(coords)):
        (x1, y1), (x2, y2) = coords[i - 1][:2], coords[i][:2]
        dx = math.radians(x2 - x1) * math.cos(math.radians((y1 + y2) / 2))
        km += math.hypot(dx, math.radians(y2 - y1)) * 6371.0
    return km


# ── fetch ───────────────────────────────────────────────────────────────────
def http(url, data=None, timeout=300):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def cached(cache_dir, name, fn):
    path = os.path.join(cache_dir, name) if cache_dir else None
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    doc = fn()
    if path:
        with open(path, "w") as f:
            json.dump(doc, f)
    return doc


def arcgis_all(layer_url, out_fields="*"):
    feats, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"where": "1=1", "outFields": out_fields, "outSR": 4326, "f": "geojson",
                                    "resultOffset": offset, "resultRecordCount": 1000})
        for attempt in range(5):
            try:
                doc = json.loads(http(f"{layer_url}/query?{q}"))
                break
            except Exception:  # noqa: BLE001
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"{layer_url} offset {offset} failed")
        got = doc.get("features", [])
        feats += got
        if len(got) < 1000 and not (doc.get("properties") or {}).get("exceededTransferLimit"):
            break
        offset += len(got)
        if not got:
            break
    return {"type": "FeatureCollection", "features": feats}


class TileTooBig(Exception):
    pass


def overpass(query):
    last = None
    for _ in range(20):
        for url in OVERPASS_MIRRORS:
            try:
                doc = json.loads(http(url, urllib.parse.urlencode({"data": query}).encode(), timeout=290))
                if "runtime error" in (doc.get("remark") or "").lower():
                    raise TileTooBig(doc["remark"])
                return doc, url
            except TileTooBig:
                raise
            except Exception as e:  # noqa: BLE001
                last = f"{url}: {e}"
        time.sleep(15)
    raise RuntimeError(last)


def osm_tiles(cache_dir):
    ways, meta = {}, {"tiles": 0, "osm_base": None, "mirrors": set()}

    def run(s, w, n, e, depth=0):
        key = f"osm_{s}_{w}_{n}_{e}".replace(".", "p").replace("-", "m") + ".json"
        path = os.path.join(cache_dir, key) if cache_dir else None
        doc = None
        if path and os.path.exists(path):
            with open(path) as f:
                doc = json.load(f)
        if doc is None:
            q = (f'[out:json][timeout:250];way["man_made"="pipeline"]["substance"~"{OSM_REGEX}",i]'
                 f"({s},{w},{n},{e});out tags geom;")
            try:
                doc, url = overpass(q)
                doc["_mirror"] = url
            except TileTooBig:
                if depth >= 4:
                    raise
                ms, mw = (s + n) / 2, (w + e) / 2
                for b in ((s, w, ms, mw), (s, mw, ms, e), (ms, w, n, mw), (ms, mw, n, e)):
                    run(*b, depth=depth + 1)
                return
            if path:
                with open(path, "w") as f:
                    json.dump(doc, f)
        meta["tiles"] += 1
        if doc.get("_mirror"):
            meta["mirrors"].add(doc["_mirror"])
        base = (doc.get("osm3s") or {}).get("timestamp_osm_base")
        if base and (meta["osm_base"] is None or base > meta["osm_base"]):
            meta["osm_base"] = base
        for el in doc.get("elements", []):
            if el.get("type") == "way":
                ways[el["id"]] = el
        print(f"osm tile {s},{w},{n},{e}: {len(ways)} ways", file=sys.stderr, flush=True)

    cells = [(lat, lon) for lat in range(-90, 90, TILE_DEG) for lon in range(-180, 180, TILE_DEG)]
    # PIPE_ORDER=reverse lets a second fetcher work the same resumable cache from the other end
    if os.environ.get("PIPE_ORDER") == "reverse":
        cells.reverse()
    elif os.environ.get("PIPE_ORDER") == "middle":
        cells = cells[len(cells) // 2:] + cells[:len(cells) // 2]
    for lat, lon in cells:
        run(lat, lon, lat + TILE_DEG, lon + TILE_DEG)
    meta["mirrors"] = sorted(meta["mirrors"])
    return ways, meta


# ── records ─────────────────────────────────────────────────────────────────
def _lines(geom):
    if not geom:
        return []
    if geom["type"] == "LineString":
        return [geom["coordinates"]]
    if geom["type"] == "MultiLineString":
        return geom["coordinates"]
    return []


def _round(coords):
    return [[round(c[0], 5), round(c[1], 5)] for c in coords]


def eia_records(layers):
    recs = []
    for lid, fc in layers.items():
        for f in fc.get("features", []):
            p = {k.lower(): v for k, v in (f.get("properties") or {}).items()}
            for part in _lines(f.get("geometry")):
                if len(part) < 2:
                    continue
                ty = (p.get("typepipe") or "").strip()
                rec = {"s": "eia", "c": EIA_LAYERS[lid], "st": "operating", "trunk": True,
                       "major": lid != 3 or ty.lower() == "interstate",
                       "op": (p.get("opername") or p.get("operator") or "").strip() or None,
                       "n": (p.get("pipename") or "").strip() or None,
                       "ty": (p.get("typepipe") or "").strip() or None,
                       "el": lid, "status": "unknown",   # EIA publishes no per-line status
                       "fids": [f"{lid}:{p['fid']}"] if p.get("fid") is not None else [],
                       "coords": _round(part)}
                recs.append(rec)
    return recs


def sodir_records(fc):
    recs = []
    for f in fc.get("features", []):
        p = f.get("properties") or {}
        cls = SODIR_MEDIUM.get((p.get("pplMedium") or "").strip())
        if not cls:
            continue
        dim = p.get("pplDimension")
        for part in _lines(f.get("geometry")):
            if len(part) < 2:
                continue
            recs.append({
                "s": "sodir", "c": cls, "st": SODIR_PHASE.get((p.get("pplCurrentPhase") or "").strip(), "operating"),
                "trunk": True, "major": True, "n": (p.get("pplName") or "").strip() or None,
                "op": (p.get("cmpLongName") or "").strip() or None,
                "fr": (p.get("fclNameFrom") or "").strip() or None, "to": (p.get("fclNameTo") or "").strip() or None,
                "d": int(round(float(dim) * 25.4)) if isinstance(dim, (int, float)) and dim > 0 else None,
                "ph": (p.get("pplCurrentPhase") or "").strip().title() or None,
                "sm": (p.get("pplMedium") or "").strip() or None,
                "id": p.get("pplNpdidPipeline"), "u": (p.get("pplFactPageUrl") or "").strip() or None,
                "status": SODIR_PHASE_CLASS.get((p.get("pplCurrentPhase") or "").strip().upper(), "unknown"),
                "since": _ms_date(p.get("pplCurrentPhaseFromDate")),
                "coords": _round(part)})
    return recs


# ── NSTA (UK Continental Shelf) and Geoscience Australia (Map Master Prompt Part 4 gap-filling) ──
NSTA_PIPES = ("https://services-eu1.arcgis.com/OZMfUznmLTnWccBc/arcgis/rest/services/"
              "UKCS_offshore_infrastructure_pipeline_linear_(WGS84)/FeatureServer/1")
NSTA_PAGE = "https://www.nstauthority.co.uk/data-centre/nsta-open-data/"
# NSTA FLUID -> commodity class; only hydrocarbon lines are kept (water, chemical, hydraulic, umbilical services are not)
NSTA_FLUID = {"GAS": "gas", "OIL": "oil", "CONDENSATE": "ngl", "MIXED HYDROCARBONS": "oil_gas"}
# NSTA STATUS -> class (REMOVED is left out, counted)
NSTA_STATUS = {"ACTIVE": "operating", "NOT IN USE": "shut_in", "ABANDONED": "abandoned",
               "PRECOMMISSIONED": "construction", "PROPOSED": "proposed"}
GA_PIPES = "https://services.ga.gov.au/gis/rest/services/Oil_Gas_Pipelines/MapServer"
GA_LAYERS = {0: "oil", 1: "gas"}
GA_STATUS = {"FULLY CAPABLE OF OPERATION": "operating", "PROPOSED INFRASTRUCTURE": "proposed"}
# the old in-repo bake's three status codes, for records from the new sources (kept so summaries and merges stay one shape)
LEGACY_ST = {"operating": "operating", "unknown": "operating", "shut_in": "inactive", "abandoned": "inactive",
             "construction": "planned", "proposed": "planned"}


def _trunk_flags(coords, d):
    km = line_km(coords)
    major = (d is not None and d >= MAJOR_DIAMETER_MM) or km >= MAJOR_KM
    trunk = major or (d is not None and d >= TRUNK_DIAMETER_MM) or km >= TRUNK_KM
    return trunk, major


def nsta_records(fc):
    recs, meta = [], {"features": 0, "not_pipeline": 0, "not_hydrocarbon": 0, "removed": 0}
    for f in fc.get("features", []):
        p = f.get("properties") or {}
        meta["features"] += 1
        if (p.get("INF_TYPE") or "").strip().upper() != "PIPELINE":
            meta["not_pipeline"] += 1
            continue
        cls = NSTA_FLUID.get((p.get("FLUID") or "").strip().upper())
        if not cls:
            meta["not_hydrocarbon"] += 1
            continue
        code = (p.get("STATUS") or "").strip().upper()
        if code == "REMOVED":
            meta["removed"] += 1
            continue
        status = NSTA_STATUS.get(code, "unknown")
        d = p.get("DIAMETERMM")
        d = int(d) if isinstance(d, (int, float)) and 10 <= d <= 5000 else None
        for part in _lines(f.get("geometry")):
            if len(part) < 2:
                continue
            coords = _round(part)
            trunk, major = _trunk_flags(coords, d)
            recs.append({"s": "nsta", "c": cls, "st": LEGACY_ST[status], "status": status, "trunk": trunk, "major": major,
                         "n": (p.get("PIPE_NAME") or "").strip() or None,
                         "op": (p.get("REP_GROUP") or "").strip() or None if p.get("REP_OPERTR") == "Y" else None,
                         "d": d, "ph": (p.get("STATUS") or "").strip().title() or None,
                         "sm": (p.get("FLUID") or "").strip().title() or None,
                         "start": _ms_date(p.get("START_DATE")),
                         "id": (p.get("NSTAPIPNO") or p.get("FEATURE_ID") or "").strip() or None, "u": NSTA_PAGE,
                         "coords": coords})
    return recs, meta


BC_SEGMENTS = ("https://openmaps.gov.bc.ca/geo/pub/wfs?service=WFS&version=2.0.0&request=GetFeature"
               "&typeName=pub:WHSE_MINERAL_TENURE.OG_PIPELINE_SEGMENT_PERMIT_SP&outputFormat=application/json&srsName=EPSG:4326")
BC_PAGE = "https://catalogue.data.gov.bc.ca/dataset/oil-and-gas-commission-pipeline-segment-permits"
# BCER STATUS -> class. "New" is not defined by the register (permitted, built or not): unknown, with the register's own word
# on the card. Removed and Out of Jurisdiction are left out, counted.
BC_STATUS = {"ACTIVE": "operating", "DEACTIVATED": "shut_in", "ABANDONED": "abandoned", "NEW": "unknown"}
BC_DROP = {"REMOVED", "OUT OF JURISDICTION"}
UNSTATED = "unstated"   # the commodity class of a line whose source does not state what it carries (BCER has no such field)


def wfs_all(url, page=2000):
    feats, start = [], 0
    while True:
        doc = None
        for attempt in range(5):
            try:
                doc = json.loads(http(f"{url}&count={page}&startIndex={start}&sortBy=OG_PIPELINE_SEGMENT_PERMIT_ID"))
                break
            except Exception:  # noqa: BLE001 - retried, then raised below
                time.sleep(5 * (attempt + 1))
        if doc is None:
            raise RuntimeError(f"{url} start {start} failed")
        got = doc.get("features", [])
        feats += got
        if len(got) < page:
            break
        start += len(got)
    return {"type": "FeatureCollection", "features": feats}


def bc_records(fc):
    recs, meta = [], {"features": 0, "left_out": 0, "status_not_decoded": 0}
    for f in fc.get("features", []):
        p = f.get("properties") or {}
        meta["features"] += 1
        code = (p.get("STATUS") or "").strip().upper()
        if code in BC_DROP:
            meta["left_out"] += 1
            continue
        status = BC_STATUS.get(code)
        if status is None:
            meta["status_not_decoded"] += 1
            status = "unknown"
        for part in _lines(f.get("geometry")):
            if len(part) < 2:
                continue
            coords = _round(part)
            trunk, major = _trunk_flags(coords, None)
            if (p.get("LINE_TYPE_DESC") or "").strip() == "Transmission":
                trunk = True     # the register's own line type, not a guess at size
            appr = (p.get("ACTIVITY_APPROVAL_DATE") or "").strip().rstrip("Z") or None
            recs.append({"s": "bc", "c": UNSTATED, "st": LEGACY_ST[status], "status": status, "trunk": trunk, "major": major,
                         "holder": (p.get("PROPONENT") or "").strip() or None,
                         "ty": (p.get("LINE_TYPE_DESC") or "").strip() or None,
                         "ph": (p.get("STATUS") or "").strip() or None, "approved": appr,
                         "id": str(p.get("OG_PIPELINE_SEGMENT_PERMIT_ID")) if p.get("OG_PIPELINE_SEGMENT_PERMIT_ID") is not None else None,
                         "pr": f"{p.get('PROJECT_NUMBER')}/{p.get('SEGMENT_NUMBER')}" if p.get("PROJECT_NUMBER") else None,
                         "u": BC_PAGE, "coords": coords})
    return recs, meta


def ga_records(layers):
    recs, meta = [], {"features": 0, "status_not_decoded": 0}
    for lid, fc in layers.items():
        for f in fc.get("features", []):
            p = f.get("properties") or {}
            meta["features"] += 1
            code = (p.get("status") or "").strip().upper()
            status = GA_STATUS.get(code)
            if status is None:
                meta["status_not_decoded"] += 1
                status = "unknown"
            for part in _lines(f.get("geometry")):
                if len(part) < 2:
                    continue
                coords = _round(part)
                trunk, major = _trunk_flags(coords, None)
                recs.append({"s": "ga", "c": GA_LAYERS[lid], "st": LEGACY_ST[status], "status": status, "trunk": trunk,
                             "major": major, "n": (p.get("feature_name") or "").strip() or None,
                             "op": (p.get("operator") or "").strip() or None,
                             "ph": (p.get("status") or "").strip() or None,
                             "ty": "onshore" if p.get("onshore") == "Y" else "offshore" if p.get("onshore") == "N" else None,
                             "id": f"{lid}:{p.get('objectid')}", "u": "https://pid.geoscience.gov.au/dataset/ga/147583",
                             "coords": coords})
    return recs, meta


def osm_records(ways):
    recs, dropped = [], {"substance_not_decoded": 0, "no_geometry": 0}
    for w in ways.values():
        t = w.get("tags") or {}
        cls = osm_substance(t.get("substance"))
        if not cls:
            dropped["substance_not_decoded"] += 1
            continue
        coords = [[p["lon"], p["lat"]] for p in (w.get("geometry") or []) if p and "lon" in p]
        if len(coords) < 2:
            dropped["no_geometry"] += 1
            continue
        coords = _round(coords)
        d = parse_diameter_mm(t.get("diameter"))
        usage = (t.get("usage") or "").strip().lower() or None
        km = line_km(coords)
        trunk = usage == "transmission" or (d is not None and d >= TRUNK_DIAMETER_MM) or km >= TRUNK_KM
        major = (d is not None and d >= MAJOR_DIAMETER_MM) or km >= MAJOR_KM
        recs.append({"s": "osm", "c": cls, "st": osm_status(t), "trunk": trunk or major, "major": major,
                     "n": t.get("name") or t.get("seamark:name"), "op": t.get("operator"), "ow": t.get("owner"),
                     "fr": t.get("place:origin") or t.get("from"), "to": t.get("place:destination") or t.get("to"),
                     "d": d, "us": usage, "sub": t.get("substance"), "cap": t.get("capacity"),
                     "id": w["id"], "status": osm_status_class(t), "start": (t.get("start_date") or "").strip() or None,
                     "coords": coords})
    return recs, dropped



def merge_segments(recs, key_fields=("s", "c", "st", "op", "n", "ty", "el", "major", "trunk")):
    """Chain line pieces that share an exact end point and every attribute in
    key_fields into one line. EIA publishes its US network as ~33,000 short
    pieces; a piece shorter than a pixel is dropped by the tiler at low zooms,
    so unmerged the national network all but vanishes at z3. Pure, order-stable;
    never joins pieces that do not touch or that differ in any attribute."""
    groups = {}
    for r in recs:
        groups.setdefault(tuple(r.get(k) for k in key_fields), []).append(r)
    out = []
    for key, items in groups.items():
        lines = [list(map(tuple, r["coords"])) for r in items]
        proto = items[0]
        alive = set(range(len(lines)))
        ends = {}
        for i, ln in enumerate(lines):
            ends.setdefault(ln[0], set()).add(i)
            ends.setdefault(ln[-1], set()).add(i)

        def take(pt, exclude):
            for j in ends.get(pt, ()):
                if j != exclude and j in alive:
                    return j
            return None

        for i in range(len(lines)):
            if i not in alive:
                continue
            alive.discard(i)
            chain = list(lines[i])
            members = [i]
            for _ in range(len(lines)):
                j = take(chain[-1], i)
                if j is None:
                    break
                alive.discard(j)
                members.append(j)
                nxt = lines[j] if lines[j][0] == chain[-1] else lines[j][::-1]
                chain.extend(nxt[1:])
            for _ in range(len(lines)):
                j = take(chain[0], i)
                if j is None:
                    break
                alive.discard(j)
                members.append(j)
                prv = lines[j] if lines[j][-1] == chain[0] else lines[j][::-1]
                chain = list(prv[:-1]) + chain
            rec = dict(proto)
            rec["coords"] = [list(c) for c in chain]
            if any("fids" in items[m] for m in members):
                rec["fids"] = sorted({x for m in members for x in items[m].get("fids") or []})
            out.append(rec)
    return out

# ── no double drawing ───────────────────────────────────────────────────────
def _m(a, b):
    dx = math.radians(b[0] - a[0]) * math.cos(math.radians((a[1] + b[1]) / 2))
    return math.hypot(dx, math.radians(b[1] - a[1])) * 6371000.0


def _seg_dist_m(p, a, b):
    """Point-segment distance on a local equirectangular plane, metres."""
    k = math.cos(math.radians(p[1]))
    ax, ay, bx, by, px, py = a[0] * k, a[1], b[0] * k, b[1], p[0] * k, p[1]
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    qx, qy = ax + t * dx, ay + t * dy
    return math.hypot(px - qx, py - qy) * 111195.0


class SegmentIndex:
    CELL = 0.02

    def __init__(self, recs):
        self.g = {}
        for r in recs:
            c = r["coords"]
            for i in range(1, len(c)):
                a, b = c[i - 1], c[i]
                x0, x1 = sorted((a[0], b[0]))
                y0, y1 = sorted((a[1], b[1]))
                for cx in range(int(math.floor(x0 / self.CELL)), int(math.floor(x1 / self.CELL)) + 1):
                    for cy in range(int(math.floor(y0 / self.CELL)), int(math.floor(y1 / self.CELL)) + 1):
                        self.g.setdefault((cx, cy), []).append((a, b))
        self.bbox = None
        if recs:
            xs = [p[0] for r in recs for p in r["coords"]]
            ys = [p[1] for r in recs for p in r["coords"]]
            self.bbox = (min(xs), min(ys), max(xs), max(ys))

    def near(self, p, m):
        cx, cy = int(math.floor(p[0] / self.CELL)), int(math.floor(p[1] / self.CELL))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for a, b in self.g.get((cx + dx, cy + dy), ()):
                    if _seg_dist_m(p, a, b) <= m:
                        return True
        return False


def sample_points(coords, every_m=500):
    pts = [coords[0]]
    acc = 0.0
    for i in range(1, len(coords)):
        acc += _m(coords[i - 1], coords[i])
        if acc >= every_m:
            pts.append(coords[i])
            acc = 0.0
    if pts[-1] is not coords[-1]:
        pts.append(coords[-1])
    return pts


def drop_duplicates(osm, index, dup_m=DUP_M, share=DUP_SHARE):
    """OSM ways that repeat an authority line (most sampled points within dup_m)."""
    if not index.bbox:
        return osm, 0
    x0, y0, x1, y1 = index.bbox
    kept, dropped = [], 0
    for r in osm:
        c = r["coords"]
        if not any(x0 - 0.1 <= p[0] <= x1 + 0.1 and y0 - 0.1 <= p[1] <= y1 + 0.1 for p in (c[0], c[-1])):
            kept.append(r)
            continue
        pts = sample_points(c)
        hit = sum(1 for p in pts if index.near(p, dup_m))
        if hit / len(pts) >= share:
            dropped += 1
        else:
            kept.append(r)
    return kept, dropped


# ── tiles ───────────────────────────────────────────────────────────────────
PROP_KEYS = ("s", "c", "st", "n", "op", "ow", "fr", "to", "d", "us", "sub", "cap", "ty", "ph", "sm", "id", "el", "u", "gs", "gk")


def to_geojsonseq_line(r):
    props = {k: r[k] for k in PROP_KEYS if r.get(k) not in (None, "")}
    props["km"] = round(line_km(r["coords"]), 1)
    props["tr"] = 2 if r.get("major") else 1 if r["trunk"] else 0
    minzoom = (0 if r.get("major") else MINZOOM_TRUNK if r["trunk"]
               else MINZOOM_DISTRIBUTION if r.get("us") == "distribution" else MINZOOM_LOCAL)
    # The zoom gate travels as a property ("zg") and is applied by tippecanoe's -j feature filter on
    # $zoom. Measured 2026-12-07 with tippecanoe 2.49: a per-feature "tippecanoe": {"minzoom": N} key
    # switches on drop-by-rate for that feature (1 of 1,000 major lines kept at z0, most local lines
    # dropped even at the deepest zoom), so it is never written.
    props["zg"] = minzoom
    feat = {"type": "Feature", "properties": props, "geometry": {"type": "LineString", "coordinates": r["coords"]}}
    return json.dumps(feat, separators=(",", ":"), ensure_ascii=False)


def zoom_gate_filter():
    """tippecanoe -j filter: a line enters the tiles from its gate zoom ("zg") on."""
    gates = sorted({0, MINZOOM_TRUNK, MINZOOM_LOCAL, MINZOOM_DISTRIBUTION})
    return {"*": ["any", *[["all", ["==", "zg", g], [">=", "$zoom", g]] for g in gates]]}


def summarize(recs):
    out = {"count": len(recs), "by_source": {}, "by_substance": {k: 0 for k in SUBSTANCES},
           "by_status": {k: 0 for k in STATUSES}, "km_by_source": {}, "km_by_substance": {k: 0 for k in SUBSTANCES},
           "trunk": 0, "major": 0}
    total = 0.0
    for r in recs:
        km = line_km(r["coords"])
        total += km
        out["by_source"][r["s"]] = out["by_source"].get(r["s"], 0) + 1
        out["km_by_source"][r["s"]] = out["km_by_source"].get(r["s"], 0) + km
        out["by_substance"][r["c"]] += 1
        out["km_by_substance"][r["c"]] += km
        out["by_status"][r["st"]] += 1
        out["trunk"] += 1 if r["trunk"] else 0
        out["major"] += 1 if r.get("major") else 0
    out["total_km"] = round(total)
    out["km_by_source"] = {k: round(v) for k, v in out["km_by_source"].items()}
    out["km_by_substance"] = {k: round(v) for k, v in out["km_by_substance"].items()}
    out["vertices"] = sum(len(r["coords"]) for r in recs)
    return out


def registry_description(meta):
    s = meta["summary"]
    src = s["km_by_source"]
    g = meta.get("gem")
    gem = (f"Global Energy Monitor names the owner, the status or both for {g['pipelines']:,} pipelines drawn here "
           f"(~{sum(k['matched'] for k in g['km'].values()):,} km); where no source states one, the card says so. " if g else "")
    return (
        f"{s['count']:,} oil and gas pipeline lines (~{s['total_km']:,} km mapped): US EIA's pipeline layers "
        f"(~{src.get('eia', 0):,} km; public domain), the Norwegian Offshore Directorate's transport pipelines "
        f"(~{src.get('sodir', 0):,} km; NLOD 2.0) and OpenStreetMap pipelines with an oil/gas substance tag "
        f"(~{src.get('osm', 0):,} km; ODbL), an OSM line dropped where it repeats an EIA/Sodir line. Colour = what "
        "the source says it carries; line style = status as the source states it (client/src/lib/assetStatus.ts: solid = "
        "in service or not stated, dashed = not built, dash-dot / dotted = shut in / abandoned); the reader can colour by in service / out of service / planned / not stated instead. "
        f"{gem}Vector tiles: major lines from zoom 0, other "
        f"trunk lines from z{MINZOOM_TRUNK}, local lines from z{MINZOOM_LOCAL}, distribution from z{MINZOOM_DISTRIBUTION}. Live flow is not public for "
        "almost every pipeline and is not shown. RAW overlay, no predictive claim, no ladder gating."
    )


def write_registry(meta, path=LAYERS_JSON):
    with open(path) as f:
        text = f.read()
    start = text.index('"id": "pipelines"')
    end = text.index("\n  }", start)
    block = text[start:end]
    pat = re.compile(r'(\n\s*"description": )"(?:[^"\\]|\\.)*"')
    block = pat.sub(lambda m: m.group(1) + json.dumps(registry_description(meta), ensure_ascii=False), block, count=1)
    out = text[:start] + block + text[end:]
    json.loads(out)
    with open(path, "w") as f:
        f.write(out)


DATASET_ID = "pipelines"
GEM_AS_OF = "2025-11-01"   # the older of the two GEM releases held (gas: November 2025; oil and NGL: June 2026)
OUT_RELS = ["client/public/tiles/pipelines.pmtiles", "client/public/tiles/pipelines.meta.json",
            "client/public/tiles/pipelines_gem.json"]


def manifest_inputs(meta):
    """What the dataset manifest (scripts/dataset_manifest.py) records about a written build: read only
    from pipelines.meta.json, never typed by hand."""
    s = meta.get("summary") or {}
    as_of = meta.get("as_of") or {}
    src = meta.get("sources") or {}
    by_src = s.get("by_source") or {}
    coverage = {"total_km": s.get("total_km") or 0}
    for k, v in by_src.items():
        coverage[f"by_source.{k}"] = v
    for k, v in (s.get("km_by_source") or {}).items():
        coverage[f"km_by_source.{k}"] = v
    sources = [
        {"id": "eia", "name": "US EIA pipeline layers (DOE NETL federal copy)", "url": (src.get("eia") or {}).get("server"),
         "as_of": as_of.get("eia"), "licence": "US government work (public domain)", "commercial_use": True,
         "share_alike": False, "feature_count": by_src.get("eia", 0)},
        {"id": "sodir", "name": "Norwegian Offshore Directorate transport pipelines", "url": (src.get("sodir") or {}).get("server"),
         "as_of": as_of.get("sodir"), "licence": "NLOD 2.0", "commercial_use": True, "share_alike": False,
         "feature_count": by_src.get("sodir", 0)},
        {"id": "osm", "name": "OpenStreetMap (Overpass)", "as_of": as_of.get("osm"), "licence": "ODbL 1.0",
         "commercial_use": True, "share_alike": True, "feature_count": by_src.get("osm", 0)},
    ]
    licence = "US public domain (EIA); NLOD 2.0 (Sodir); ODbL 1.0 (OpenStreetMap)"
    gem = meta.get("gem")
    if gem:   # joined facts only (owner, status), never a route: scripts/pipelines_gem.py
        sources.append({"id": "gem", "name": "Global Energy Monitor gas, oil and NGL pipeline trackers (owner and status only)",
                        "url": "https://globalenergymonitor.org/", "as_of": GEM_AS_OF, "max_age_h": 24 * 800,
                        "max_age_note": "GEM releases each tracker about twice a year and the files are downloaded by hand",
                        "licence": "CC BY 4.0; the download form asks for a non-commercial promise (owner's decision pending)",
                        "commercial_use": False, "share_alike": False, "feature_count": gem.get("lines_matched", 0)})
        licence += "; CC BY 4.0 with a non-commercial download promise (Global Energy Monitor)"
        for k, d in (gem.get("km") or {}).items():
            coverage[f"gem_km.{k}"] = d.get("matched", 0)
    return {"sources": sources, "licence": licence,
            "attribution": meta.get("attribution"), "feature_count": int(s.get("count") or 0), "coverage": coverage}


def write_committed_manifest(override_reason=None):
    """--manifest-only: record the manifest of the committed tiles + meta (no fetch, no data change)."""
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    with open(OUT_META) as f:
        meta = json.load(f)
    m, changed = dm.manifest_for_committed(DATASET_ID, OUT_RELS, built_at=meta["built"],
                                           builder_script="scripts/pipelines_build.py", override_reason=override_reason,
                                           **manifest_inputs(meta))
    if changed:
        dm.record(m)
    return m, changed
# ── tileset contract v1.1 output (research/tileset_contract.md; scripts/tileset_bake.py bakes it) ─────
CONTRACT_SOURCES = {
    "eia": {"name": "US EIA pipeline layers (via DOE NETL's federal ArcGIS copy)", "url": NETL,
            "licence": "US government work, public domain", "licence_url": "https://www.eia.gov/about/copyrights_reuse.php",
            "licence_clause": "U.S. government publications are in the public domain and are not subject to copyright protection.",
            "commercial_use": True, "share_alike": False},
    "sodir": {"name": "Norwegian Offshore Directorate FactMaps, transport pipelines", "url": SODIR,
              "licence": "Norwegian licence for Open Government data (NLOD 2.0)", "licence_url": "https://data.norge.no/nlod/en/2.0",
              "licence_clause": "The licensee may copy, use and distribute the information, including for commercial purposes, "
                                "provided the source is acknowledged.",
              "commercial_use": True, "share_alike": False},
    "osm": {"name": "OpenStreetMap man_made=pipeline with an oil/gas substance tag", "url": "https://www.openstreetmap.org",
            "licence": "Open Database License (ODbL) 1.0", "licence_url": "https://www.openstreetmap.org/copyright",
            "licence_clause": "You are free to copy, distribute, transmit and adapt our data, as long as you credit "
                              "OpenStreetMap and its contributors. If you alter or build upon our data, you may distribute "
                              "the result only under the same licence.",
            "commercial_use": True, "share_alike": True},
    "nsta": {"name": "North Sea Transition Authority, UKCS offshore infrastructure pipeline linear (WGS84)", "url": NSTA_PIPES,
             "licence": "NSTA Open User Licence", "licence_url": "https://www.nstauthority.co.uk/footer/access-to-information/",
             "licence_clause": "You are free to: copy, publish, distribute and transmit the Information; adapt the Information; "
                               "exploit the Information commercially and non-commercially. Attribution: \"Contains information "
                               "provided by the OGA.\"", "commercial_use": True, "share_alike": False},
    "bc": {"name": "BC Energy Regulator, oil and gas pipeline segment permits (BC Geographic Warehouse)", "url": BC_PAGE,
           "licence": "Open Government Licence - British Columbia", "licence_url": "https://www2.gov.bc.ca/gov/content/data/policy-standards/open-data/open-government-licence-bc",
           "licence_clause": "You are free to copy, modify, publish, translate, adapt, distribute or otherwise use the Information "
                             "in any medium, mode or format for any lawful purpose. Attribution: \"Contains information licensed "
                             "under the Open Government Licence - British Columbia.\"", "commercial_use": True, "share_alike": False},
    "ga": {"name": "Geoscience Australia, Oil and Gas Pipelines (data by Petrosys GPinfo, June 2026)", "url": GA_PIPES,
           "licence": "Creative Commons Attribution 4.0 International", "licence_url": "https://creativecommons.org/licenses/by/4.0/",
           "licence_clause": "You are free to share and adapt the material for any purpose, even commercially, under the "
                             "terms of attribution. (c) Commonwealth of Australia (Geoscience Australia) 2026.",
           "commercial_use": True, "share_alike": False},
}
# Declared fields. Names keep the existing compact keys the client reads (client/src/lib/pipelines.ts);
# `status` is the shared six-class enum, `sid` the source's own id (the contract's `id` is the stable hash).
CONTRACT_FIELDS = {
    "c": {"type": "string", "enum": list(SUBSTANCES) + [UNSTATED], "required": True,
          "note": "commodity, from the source's own code/tag; 'unstated' = the source states no commodity (BCER), never inferred"},
    "holder": {"type": "string", "note": "permit holder as the register names it (BCER proponent)"},
    "approved": {"type": "string", "format": "date", "note": "permit approval date (BCER)"},
    "pr": {"type": "string", "note": "BCER project / segment number"},
    "status": {"type": "string", "enum": list(STATUS_CLASSES), "required": True,
               "note": "Sodir phase / NSTA status / GA status / OSM lifecycle tags decoded; EIA and untagged OSM lines are unknown"},
    "since": {"type": "string", "format": "date", "note": "date the current status took effect (Sodir only)"},
    "start": {"type": "string", "note": "start date: OSM start_date tag, NSTA START_DATE"},
    "n": {"type": "string", "note": "name"}, "op": {"type": "string", "note": "operator"},
    "ow": {"type": "string", "note": "owner (OSM tag)"}, "fr": {"type": "string", "note": "from"}, "to": {"type": "string", "note": "to"},
    "d": {"type": "integer", "unit": "mm", "note": "diameter"}, "us": {"type": "string", "note": "OSM usage tag"},
    "sub": {"type": "string", "note": "OSM substance tag, as tagged"}, "cap": {"type": "string", "note": "design capacity, OSM tag"},
    "ty": {"type": "string", "note": "EIA interstate / intrastate; GA onshore / offshore"},
    "ph": {"type": "string", "note": "the source's own status words (Sodir phase, NSTA status, GA status), as published"},
    "sm": {"type": "string", "note": "Sodir medium / NSTA fluid, as published"}, "u": {"type": "string", "note": "source page"},
    "sid": {"type": "string", "note": "the source's own id (OSM way, Sodir npdid, EIA layer:fid list, NSTA PL number, GA layer:objectid)"},
    "el": {"type": "integer", "note": "EIA layer 0-3"}, "km": {"type": "number", "unit": "km", "note": "mapped length"},
    "tr": {"type": "integer", "enum": [0, 1, 2], "note": "tier: 2 major, 1 other trunk, 0 local"},
}


CONUS_BOX = (-125.0, 24.0, -66.5, 49.5)   # lon/lat box of the lower 48, where EIA's layers carry the trunk network


def in_conus_box(pt):
    x0, y0, x1, y1 = CONUS_BOX
    return x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1


def stable_id(source, sid):
    """Stable non-negative integer < 2^53 from the source's own id (contract section 3)."""
    return int(hashlib.sha1(f"{source}:{sid}".encode()).hexdigest()[:13], 16)


def contract_feature(r):
    """One contract feature from a build record. Unknown values are absent, never empty."""
    sid = ",".join(r["fids"]) if r.get("fids") else r.get("id")
    if sid in (None, ""):
        sid = json.dumps(r["coords"][:2])   # no source id at all: the geometry's first points stand in
    props = {"source": r["s"], "confidence": "source"}
    gate = (0 if r.get("major") else MINZOOM_TRUNK if r["trunk"]
            else MINZOOM_DISTRIBUTION if r.get("us") == "distribution" else MINZOOM_LOCAL)
    if gate == MINZOOM_TRUNK and r["s"] == "osm" and r.get("us") != "transmission" \
            and not (r.get("d") is not None and r["d"] >= TRUNK_DIAMETER_MM):
        # an OSM line that is trunk only by its length enters one zoom later: measured 2026-12-08, the z4
        # tile over Texas/Oklahoma was 540,880 B (limit 500,000) with them at z4 (contract section 5)
        gate = MINZOOM_LONG_ONLY
    if gate == MINZOOM_TRUNK and r["s"] == "osm" and in_conus_box(r["coords"][len(r["coords"]) // 2]):
        # inside the lower-48 box EIA's layers are the trunk network at z4; OSM's non-major lines there enter
        # at z5. Measured 2026-12-08: with them at z4 the Texas/Oklahoma z4 tile was 534,467 B (limit 500,000)
        gate = MINZOOM_LONG_ONLY
    props["zg"] = gate
    vals = {"c": r["c"], "status": r.get("status") or "unknown", "since": r.get("since"), "start": r.get("start"),
            "n": r.get("n"), "op": r.get("op"), "ow": r.get("ow"), "fr": r.get("fr"), "to": r.get("to"),
            "d": r.get("d"), "us": r.get("us"), "sub": r.get("sub"), "cap": r.get("cap"), "ty": r.get("ty"),
            "ph": r.get("ph"), "sm": r.get("sm"), "u": r.get("u"), "sid": str(sid), "el": r.get("el"),
            "holder": r.get("holder"), "approved": r.get("approved"), "pr": r.get("pr"),
            "km": round(line_km(r["coords"]), 1), "tr": 2 if r.get("major") else 1 if r["trunk"] else 0}
    for k, v in vals.items():
        if v is None or v == "":
            continue
        if isinstance(v, str):
            v = v.strip()
            if not v:
                continue
        props[k] = v
    return {"type": "Feature", "id": stable_id(r["s"], sid), "properties": props,
            "geometry": {"type": "LineString", "coordinates": r["coords"]}}


def contract_spec(counts, as_of, retrieved):
    return {
        "contract": 1, "id": "pipelines", "title": "Oil and gas pipelines", "builder": "scripts/pipelines_build.py",
        "attribution": ("US EIA (public domain); Norwegian Offshore Directorate (NLOD 2.0); Contains information provided by the "
                        "OGA (NSTA); Geoscience Australia (CC BY 4.0); © OpenStreetMap contributors (ODbL)"),
        "sources": [{"id": k, **v, "as_of": as_of[k], "retrieved": retrieved, "feature_count": counts.get(k, 0)}
                    for k, v in CONTRACT_SOURCES.items() if k in as_of],   # the sources this build read
        "sublayers": [{
            "id": "pipelines", "geometry": "line", "minzoom": 0, "maxzoom": MAX_ZOOM, "fields": CONTRACT_FIELDS,
            "lod": [
                {"minzoom": 0, "rule": f"major: every EIA crude/products/HGL line, EIA interstate gas, every Sodir line, "
                                       f"OSM lines with diameter >= {MAJOR_DIAMETER_MM} mm or longer than {MAJOR_KM} km"},
                {"minzoom": MINZOOM_TRUNK, "rule": f"other trunk: other EIA gas, OSM usage=transmission or diameter >= "
                                                   f"{TRUNK_DIAMETER_MM} mm"},
                {"minzoom": MINZOOM_LONG_ONLY, "rule": f"OSM lines that are trunk by length alone (longer than {TRUNK_KM} km), "
                                                       f"and every non-major OSM trunk line whose midpoint is in the lower-48 "
                                                       f"box {list(CONUS_BOX)} (EIA's layers are the trunk network there at z4)"},
                {"minzoom": MINZOOM_LOCAL, "rule": "local: every other OSM line"},
                {"minzoom": MINZOOM_DISTRIBUTION, "rule": "distribution: OSM usage=distribution"},
            ],
            "confidence_rule": "source for every line: each route is drawn exactly as its source publishes it "
                               "(EIA's are generalised trunk routes, said on the card)",
            "max_age_h": 24 * 45, "rebuild_every_h": 24 * 30, "shrink": {"max_drop_fraction": 0.05},
        }],
    }


def write_contract(recs, out_dir, as_of):
    """spec.json + pipelines.geojsonl into out_dir. Returns counts by source. Fails on a repeated id."""
    os.makedirs(out_dir, exist_ok=True)
    counts, seen = {}, set()
    with open(os.path.join(out_dir, "pipelines.geojsonl"), "w") as f:
        for r in recs:
            feat = contract_feature(r)
            k = 1
            while feat["id"] in seen:
                # one source object published as several parts (a MultiLineString, an EIA piece chain that does
                # not touch): part k keeps the source id with "#k", in the source's own part order
                k += 1
                sid = f"{feat['properties']['sid'].split('#')[0]}#{k}"
                feat["properties"]["sid"] = sid
                feat["id"] = stable_id(r["s"], sid)
            if k > 1:
                counts["_parts_suffixed"] = counts.get("_parts_suffixed", 0) + 1
            seen.add(feat["id"])
            counts[r["s"]] = counts.get(r["s"], 0) + 1
            f.write(json.dumps(feat, separators=(",", ":"), ensure_ascii=False) + "\n")
    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(os.path.join(out_dir, "spec.json"), "w") as f:
        json.dump(contract_spec(counts, as_of, retrieved), f, indent=1, ensure_ascii=False)
    return counts


def fetched_date(cache_dir, name):
    path = os.path.join(cache_dir, name) if cache_dir else None
    if path and os.path.exists(path):
        return datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc).date().isoformat()
    return date.today().isoformat()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--registry", action="store_true")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--manifest-only", action="store_true",
                    help="record the dataset manifest of the committed files; fetch nothing, change no data")
    ap.add_argument("--allow-shrink", metavar="REASON",
                    help="publish past the shrink guard: one sentence saying what happened upstream (recorded)")
    ap.add_argument("--contract-out", help="write spec.json + pipelines.geojsonl to this directory (tileset contract "
                    "v1.1, scratchpad, never the repo) instead of baking client/public/tiles")
    args = ap.parse_args(argv)
    if args.manifest_only:
        m, changed = write_committed_manifest(args.allow_shrink)
        print(json.dumps({"version": m["version"], "recorded": changed}))
        return
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    eia = {lid: cached(args.cache, f"eia_{lid}.json", lambda lid=lid: arcgis_all(f"{NETL}/{lid}")) for lid in EIA_LAYERS}
    sodir = cached(args.cache, "sodir_pipelines.json", lambda: arcgis_all(SODIR))
    ways, osm_meta = osm_tiles(args.cache)
    if args.fetch_only:
        return
    e_raw = eia_records(eia)
    e_recs, s_recs = merge_segments(e_raw), sodir_records(sodir)
    o_recs, o_drop = osm_records(ways)
    n_osm = len(o_recs)
    o_recs, dup_eia = drop_duplicates(o_recs, SegmentIndex(e_recs))
    o_recs, dup_sodir = drop_duplicates(o_recs, SegmentIndex(s_recs))
    recs = e_recs + s_recs + o_recs
    if len(recs) > MAX_FEATURES:
        raise SystemExit(f"{len(recs)} lines exceed the declared cap {MAX_FEATURES}")
    if args.contract_out:
        # the national registers added for the contract build (UK NSTA, Geoscience Australia): an OSM way repeating one is
        # dropped by the same no-double-drawing rule as for EIA and Sodir
        nsta = cached(args.cache, "nsta_pipelines.json", lambda: arcgis_all(NSTA_PIPES))
        ga = {lid: cached(args.cache, f"ga_pipelines_{lid}.json", lambda lid=lid: arcgis_all(f"{GA_PIPES}/{lid}")) for lid in GA_LAYERS}
        n_recs, n_meta = nsta_records(nsta)
        g_recs, g_meta = ga_records(ga)
        bc = cached(args.cache, "bc_pipeline_segments.json", lambda: wfs_all(BC_SEGMENTS))
        b_recs, b_meta = bc_records(bc)
        o_recs, dup_nsta = drop_duplicates(o_recs, SegmentIndex(n_recs))
        o_recs, dup_ga = drop_duplicates(o_recs, SegmentIndex(g_recs))
        o_recs, dup_bc = drop_duplicates(o_recs, SegmentIndex(b_recs))
        recs = e_recs + s_recs + n_recs + g_recs + b_recs + o_recs
        as_of = {"eia": fetched_date(args.cache, "eia_3.json"), "sodir": fetched_date(args.cache, "sodir_pipelines.json"),
                 "nsta": fetched_date(args.cache, "nsta_pipelines.json"), "ga": fetched_date(args.cache, "ga_pipelines_1.json"),
                 "bc": fetched_date(args.cache, "bc_pipeline_segments.json"),
                 "osm": (osm_meta["osm_base"] or "")[:10] or date.today().isoformat()}
        counts = write_contract(recs, args.contract_out, as_of)
        print(json.dumps({"contract_out": args.contract_out, "counts": counts, "nsta": n_meta, "ga": g_meta, "bc": b_meta,
                          "osm_dropped_repeating": {"eia": dup_eia, "sodir": dup_sodir, "nsta": dup_nsta, "ga": dup_ga, "bc": dup_bc}}, indent=1))
        return
    # owner and service status from Global Energy Monitor, joined by name, country and commodity (scripts/pipelines_gem.py)
    sys.path.insert(0, HERE)
    import pipelines_gem as pg
    gem_index = pg.load_index()
    gem_table = pg.enrich_records(recs, gem_index)
    tmp_side = pg.SIDE + ".candidate"
    seq = os.path.join(args.cache or "/tmp", "pipelines.geojsonseq")
    with open(seq, "w") as f:
        for r in recs:
            f.write(to_geojsonseq_line(r) + "\n")
    # candidates are written beside the served files and replace them only once the shrink guard passes
    tmp_tiles, tmp_meta = OUT_TILES[:-len(".pmtiles")] + ".candidate.pmtiles", OUT_META + ".candidate"
    subprocess.run(["tippecanoe", "-o", tmp_tiles, "-l", "pipelines", "-Z0", f"-z{MAX_ZOOM}", "--force",
                    "--coalesce-densest-as-needed", "--simplification=6", "--maximum-tile-bytes=1000000",
                    "-j", json.dumps(zoom_gate_filter()),
                    "-n", "Oil and gas pipelines", "-A",
                    "US EIA (public domain); Norwegian Offshore Directorate (NLOD); © OpenStreetMap contributors (ODbL)",
                    seq], check=True)
    meta = {
        "built": date.today().isoformat(),
        "as_of": {"eia": date.today().isoformat(), "sodir": date.today().isoformat(), "osm": osm_meta["osm_base"]},
        "attribution": "US EIA (public domain); Norwegian Offshore Directorate (NLOD 2.0); © OpenStreetMap contributors (ODbL)",
        "substance_order": list(SUBSTANCES), "status_order": list(STATUSES),
        "zoom": {"major": 0, "trunk": MINZOOM_TRUNK, "local": MINZOOM_LOCAL, "distribution": MINZOOM_DISTRIBUTION, "max": MAX_ZOOM},
        "summary": summarize(recs),
        "sources": {
            "eia": {"layers": {EIA_LAYER_NAMES[k]: len(v.get("features", [])) for k, v in eia.items()},
                    "pieces": len(e_raw), "lines_after_joining_touching_pieces": len(e_recs),
                    "server": NETL},
            "sodir": {"features": len(sodir.get("features", [])), "server": SODIR},
            "osm": {"ways_fetched": len(ways), **o_drop, "decoded": n_osm, "dropped_repeats_eia": dup_eia,
                    "dropped_repeats_sodir": dup_sodir, "kept": len(o_recs), "tiles": osm_meta["tiles"],
                    "mirrors": osm_meta["mirrors"]},
        },
        "gem": gem_summary(recs, gem_table, gem_index),
        "tiles_bytes": os.path.getsize(tmp_tiles),
    }
    with open(tmp_side, "w") as f:
        json.dump(pg.side_doc(gem_table, gem_index, meta["gem"]["km"]), f, ensure_ascii=False, separators=(",", ":"))
    with open(tmp_meta, "w") as f:
        json.dump(meta, f, indent=1)
    publish_build(meta, tmp_tiles, tmp_meta, args, side=tmp_side)
    if args.registry:
        write_registry(meta)
    print(json.dumps(meta, indent=1))


def gem_summary(recs, table, index):
    """meta.json's `gem` block: km matched and km per status class, by drawn source."""
    km, n = {}, 0
    for r in recs:
        if r.get("gk") is None:
            continue
        n += 1
        d = km.setdefault(r["s"], {"matched": 0.0})
        length = line_km(r["coords"])
        for k in ("matched", r.get("gs") or "no_status"):
            d[k] = d.get(k, 0.0) + length
    return {"lines_matched": n, "pipelines": len({r["n"] for r in table.rows}),
            "km": {s: {k: round(v) for k, v in d.items()} for s, d in km.items()},
            "releases": index.provenance, "joined": date.today().isoformat()}


def publish_build(meta, tmp_tiles, tmp_meta, args, side=None):
    """Hand the written candidates to the dataset manifest's shrink guard (scripts/dataset_manifest.py).
    A refused build is kept (not published) and the script exits non-zero with the reason."""
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_RELS[0], tmp_tiles), (OUT_RELS[1], tmp_meta), (OUT_RELS[2], side)], built_at=dm.utc_now_iso(),
                              builder_script="scripts/pipelines_build.py", reject_dir=args.cache or None,
                              override_reason=args.allow_shrink, **manifest_inputs(meta))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); the served files are unchanged; "
                         f"candidates kept in {m['rejected_candidate_dir']}. A real upstream shrink: re-run with "
                         "--allow-shrink \"<what happened upstream>\".")
    return m


if __name__ == "__main__":
    main()
