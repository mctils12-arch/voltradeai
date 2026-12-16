#!/usr/bin/env python3
"""
Major roads: vector-tile layer builder (RAW reference geography, no predictive
claim). Owner 2026-12-16 (item 21): "ROAD NETWORK LAYER ... highway class,
ref/name, number of lanes ... honestly 'not tagged' where absent — never
guessed, one-way, direction-of-travel arrows at close zoom, speed limit where
tagged" and "is this a two-lane, a four-lane highway".

EXISTING-LAYER CHECK (2026-12-16): the /data basemap is raster imagery only
(Esri World Imagery + its pinned low-zoom copy, client/src/pages/datamap.tsx
style block); no vector basemap and no layer in datacore/layers.json draws
roads, so there is nothing to extend: this is a new layer.

SOURCE, and why (US first):
  FHWA Highway Performance Monitoring System (HPMS), the "full spatial"
  dataset each state DOT submits to FHWA, served per state and data year by
  USDOT's public ArcGIS (geo.dot.gov/server/rest/services/Hosted/
  HPMS_FULL_<ST>_<YEAR>/FeatureServer/0). A US federal government work:
  public domain (17 U.S.C. 105), no attribution required (credited anyway).
  Chosen over OpenStreetMap for the US because (a) Overpass/Geofabrik are not
  reachable from the build shell, and (b) the lane count is the point of the
  layer: HPMS `through_lanes` is the state DOT's own inventory of through
  lanes on every arterial (a federally required reporting item), where OSM's
  `lanes` tag is volunteer-entered and often absent. HPMS also carries the
  functional class, the signed route, facility type (one-way/two-way), posted
  speed limit and AADT. OTHER COUNTRIES need a different source (OSM through
  a reachable extract); queued, see research/master_status.md.

WHAT IS DRAWN: functional system 1-4 mainline (Interstate, other freeway /
expressway, other principal arterial, minor arterial), facility types 1
(one-way roadway), 2 (two-way roadway) and 6 (the opposite carriageway of a
divided road, which HPMS reports without lane data: its lanes are counted on
the inventory-direction record). Ramps (4), non-mainline (5) and unbuilt (7)
are not drawn.

ATTRIBUTES are passed through from the source fields only; a field the state
left empty stays empty (lanes null -> the card says "not reported").
Nothing is inferred: no lane count from class, no speed from class.

ZOOM GATES ("secondaries at close zoom"): Interstates from z4, other
freeways/expressways and principal arterials from z6, minor arterials from
z9; the opposite carriageway of a divided road from z10 (further out it draws on
top of the inventory carriageway). Deepest tile z11 (extent 4096: ~4 m vertex
grid at 40N), overzoomed beyond. One source-layer "roads".

OUTPUT: client/public/tiles/roads_us.pmtiles + roads_us.meta.json.

Build: python3 scripts/roads_build.py [--states RI,DE] [--cache DIR]
(needs `pmtiles`, `mapbox-vector-tile`, `shapely` — requirements-dev.txt).
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_TILES = os.path.join(ROOT, "client", "public", "tiles", "roads_us.pmtiles")
OUT_META = os.path.join(ROOT, "client", "public", "tiles", "roads_us.meta.json")
USER_AGENT = "voltradeai-reference-geography/1.0 (roads layer build)"
HPMS = "https://geo.dot.gov/server/rest/services/Hosted/HPMS_FULL_{st}_{year}/FeatureServer/0"
YEARS = (2024, 2023, 2022)
PAGE = 2000
FIELDS = ("route_id,begin_point,end_point,f_system,routenumber,routename,routesigning,routequalifier,"
          "facility_type,through_lanes,speed_limit,aadt,access_control,nhs,data_year")
WHERE = "f_system<=4 AND facility_type IN (1,2,6)"

STATES = ("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH "
          "NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY PR").split()

# HPMS Field Manual (2016, current) decode tables. Only these codes are decoded;
# anything else stays the raw number so nothing is mislabelled.
F_SYSTEM = {1: "interstate", 2: "freeway", 3: "principal", 4: "minor"}
F_SYSTEM_LABEL = {1: "Interstate", 2: "Other freeway / expressway", 3: "Other principal arterial", 4: "Minor arterial"}
FACILITY = {1: "one-way", 2: "two-way", 6: "opposite carriageway"}
FACILITY_CODE = {v: k for k, v in FACILITY.items()}
# Item 4 route signing -> the prefix a driver sees on the shield.
SIGNING_PREFIX = {2: "I-", 3: "US ", 4: "SR ", 5: "I-", 6: "CR ", 9: "Pkwy "}
QUALIFIER = {2: "Alt", 3: "Bus", 4: "Byp", 5: "Spur", 6: "Loop", 8: "Temp", 9: "Truck"}
ACCESS = {1: "full", 2: "partial", 3: "none"}
ZOOM_GATE = {1: 4, 2: 6, 3: 6, 4: 9}
MIN_ZOOM, MAX_ZOOM = 4, 11
OPPOSITE_ZOOM = 10
MAX_FEATURES = 1_500_000  # == ROAD_MAX_FEATURES in client/src/lib/roads.ts (Law IV)


# ---------------------------------------------------------------- pure helpers

def _int(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(round(f)) if math.isfinite(f) else None


def route_ref(signing, number, qualifier):
    """The signed route as a driver reads it ("I-95", "US 1 Bus"), or None when not signed/unknown."""
    s, n = _int(signing), _int(number)
    if s not in SIGNING_PREFIX or not n or n <= 0:
        return None
    ref = f"{SIGNING_PREFIX[s]}{n}"
    q = QUALIFIER.get(_int(qualifier))
    return f"{ref} {q}" if q else ref


def lanes_value(v):
    """Through lanes as reported; None when absent or not a positive count (never guessed)."""
    n = _int(v)
    return n if n is not None and 0 < n <= 20 else None


def speed_value(v):
    n = _int(v)
    return n if n is not None and 5 <= n <= 90 else None


def normalize(props, state):
    """One HPMS section -> the layer's attribute record, or None when it is not drawn."""
    fs, ft = _int(props.get("f_system")), _int(props.get("facility_type"))
    if fs not in F_SYSTEM or ft not in FACILITY:
        return None
    name = (props.get("routename") or "").strip() or None
    if name and ("~" in name or name.isdigit()):
        name = None  # a padded route code some states put in routename (AZ "07~~YUMA~~~RD"), not a name
    aadt = _int(props.get("aadt"))
    return {
        "cls": F_SYSTEM[fs], "fs": fs,
        "ref": route_ref(props.get("routesigning"), props.get("routenumber"), props.get("routequalifier")),
        "name": name,
        # lanes are reported on the inventory-direction record only; the opposite
        # carriageway (type 6) carries none in HPMS, and is left empty here
        "lanes": lanes_value(props.get("through_lanes")) if ft != 6 else None,
        "oneway": 1 if ft == 1 else 0,
        "fac": FACILITY[ft],
        "spd": speed_value(props.get("speed_limit")),
        "aadt": aadt if aadt and aadt > 0 else None,
        "acc": ACCESS.get(_int(props.get("access_control"))),
        "nhs": 1 if (_int(props.get("nhs")) or 0) > 0 else 0,
        "st": state,
        "rid": str(props.get("route_id") or ""),
        "yr": _int(props.get("data_year")),
    }


MERGE_KEYS = ("cls", "ref", "name", "lanes", "oneway", "fac", "spd", "acc", "nhs", "st", "rid", "yr")


def merge_runs(items):
    """Join consecutive sections of one route whose drawn attributes are identical and whose
    ends touch (end of one == start of the next, as the source orders them by milepoint).
    `items` are (record, begin_mp, end_mp, coords). AADT differs section to section, so a
    merged run keeps the AADT range it spans rather than a single invented value."""
    groups = {}
    for rec, b, e, coords in items:
        groups.setdefault(tuple(rec[k] for k in MERGE_KEYS), []).append((b, e, coords, rec))
    out = []
    for key, segs in groups.items():
        segs.sort(key=lambda s: (s[0] if s[0] is not None else 0))
        cur = None
        for b, e, coords, rec in segs:
            if (cur is not None and cur["coords"] and coords and _close(cur["coords"][-1], coords[0])
                    and cur["e"] is not None and b is not None and abs(cur["e"] - b) < 0.002):
                cur["coords"].extend(coords[1:])
                cur["e"] = e
                if rec.get("aadt"):
                    cur["a"].append(rec["aadt"])
            else:
                if cur is not None:
                    out.append(_finish(cur))
                cur = {"rec": rec, "b": b, "e": e, "coords": list(coords), "a": [rec["aadt"]] if rec.get("aadt") else []}
        if cur is not None:
            out.append(_finish(cur))
    return out


def _close(p, q, eps=2e-5):
    return abs(p[0] - q[0]) <= eps and abs(p[1] - q[1]) <= eps


def _finish(cur):
    rec = dict(cur["rec"])
    rec.pop("aadt", None)
    if cur["a"]:
        rec["aadt_min"], rec["aadt_max"] = min(cur["a"]), max(cur["a"])
    b, e = cur["b"], cur["e"]
    rec["mp"] = f"{b if b is not None else '?'}-{e if e is not None else '?'}"
    # stable id: state + HPMS route id + milepoint span (the camera layer keys on this)
    rec["id"] = f"{rec['st']}:{rec['rid']}:{rec['mp']}:{FACILITY_CODE[rec['fac']]}"
    return {"props": rec, "coords": cur["coords"]}


def length_km(coords):
    t = 0.0
    for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
        kx = 111.32 * math.cos(math.radians((y1 + y2) / 2))
        t += math.hypot((x2 - x1) * kx, (y2 - y1) * 110.57)
    return t


# ---------------------------------------------------------------- fetch

def http_json(url, timeout=180):
    last = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as exc:  # noqa: BLE001 - network retry with backoff, re-raised below
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{url}: {last}")


def id_ranges(ids, size):
    """Sorted object ids -> closed [first, last] ranges holding at most `size` ids each."""
    return [(ids[i], ids[min(i + size, len(ids)) - 1]) for i in range(0, len(ids), size)]


def service_for(state):
    for year in YEARS:
        url = HPMS.format(st=state, year=year)
        q = urllib.parse.urlencode({"where": WHERE, "returnCountOnly": "true", "f": "json"})
        try:
            doc = http_json(f"{url}/query?{q}", timeout=60)
        except RuntimeError as exc:
            print(f"[roads] {state} {year}: no answer ({exc}); trying an older data year", file=sys.stderr, flush=True)
            continue
        if isinstance(doc.get("count"), int):
            return url, year, doc["count"]
    return None, None, 0


def fetch_state(state, cache_dir):
    path = os.path.join(cache_dir, f"{state}.jsonl.gz")
    if os.path.exists(path):
        return path
    url, year, count = service_for(state)
    if not url:
        print(f"[roads] {state}: no HPMS service answered", file=sys.stderr, flush=True)
        return None
    # Page by OBJECTID ranges, not resultOffset: deep offsets make the server answer 500 (seen on
    # HPMS_FULL_NY_2024 at offset 100000). The id list is one request; each page is a closed id range.
    q = urllib.parse.urlencode({"where": WHERE, "returnIdsOnly": "true", "f": "json"})
    ids = sorted(http_json(f"{url}/query?{q}").get("objectIds") or [])
    ranges = id_ranges(ids, PAGE)

    def page(r):
        q = urllib.parse.urlencode({"where": f"({WHERE}) AND objectid>={r[0]} AND objectid<={r[1]}", "outFields": FIELDS,
                                    "outSR": 4326, "geometryPrecision": 5, "f": "geojson"})
        return http_json(f"{url}/query?{q}").get("features", [])

    offsets = ranges
    tmp = f"{path}.{os.getpid()}.part"
    n = 0
    with ThreadPoolExecutor(max_workers=4) as ex, gzip.open(tmp, "wt") as out:
        for feats in ex.map(page, offsets):
            for f in feats:
                g = f.get("geometry") or {}
                if g.get("type") not in ("LineString", "MultiLineString"):
                    continue
                out.write(json.dumps({"p": f.get("properties") or {}, "g": g}, separators=(",", ":")) + "\n")
                n += 1
    os.replace(tmp, path)
    print(f"[roads] {state}: {n}/{count} sections from {year}", file=sys.stderr, flush=True)
    return path


def read_state(path, state):
    items = []
    with gzip.open(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            rec = normalize(row["p"], state)
            if rec is None:
                continue
            g = row["g"]
            parts = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
            b, e = row["p"].get("begin_point"), row["p"].get("end_point")
            for coords in parts:
                coords = [(round(c[0], 5), round(c[1], 5)) for c in coords]
                if len(coords) >= 2:
                    items.append((rec, b, e, coords))
    return items


# ---------------------------------------------------------------- tiles

def lnglat_to_merc(lng, lat):
    x = (lng + 180.0) / 360.0
    s = math.sin(math.radians(max(-85.05, min(85.05, lat))))
    y = 0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)
    return x, y


def compact_feature(f, extent=4096):
    """(web-mercator LineString pre-simplified to half a pixel of the deepest zoom, tile props, gate zoom).
    Holding shapely geometries (C arrays) instead of Python coordinate lists keeps the whole-US build
    inside a few hundred MB (the first full build was killed for memory holding lists)."""
    from shapely.geometry import LineString
    merc = LineString([lnglat_to_merc(x, y) for x, y in f["coords"]])
    merc = merc.simplify(0.5 / ((1 << MAX_ZOOM) * extent), preserve_topology=False)
    p = f["props"]
    # the opposite carriageway of a divided road joins at OPPOSITE_ZOOM: further out the two
    # carriageways draw as one line anyway
    gz = ZOOM_GATE[p["fs"]]
    gate = max(gz, OPPOSITE_ZOOM) if p["fac"] == "opposite carriageway" else gz
    return (merc, _tile_props(p, MAX_ZOOM), gate)


def build_tiles(features, out_path, extent=4096):
    """`features` = compact_feature() tuples. Clip + simplify per zoom (shapely), encode MVT, write PMTiles."""
    from shapely.geometry import LineString, box
    from shapely import STRtree
    import mapbox_vector_tile
    from pmtiles.writer import Writer
    from pmtiles.tile import zxy_to_tileid, TileType, Compression

    geoms = [c[0] for c in features]
    props = [c[1] for c in features]
    gates = [c[2] for c in features]
    tiles = {}
    for z in range(MIN_ZOOM, MAX_ZOOM + 1):
        n = 1 << z
        idx = [i for i, gz in enumerate(gates) if gz <= z]
        if not idx:
            continue
        tol = 0.5 / (n * extent) * 2  # ~1 px of the 4096 grid, in unit-merc
        simp = [geoms[i] if z == MAX_ZOOM else geoms[i].simplify(tol, preserve_topology=False) for i in idx]
        tree = STRtree(simp)
        cover = set()
        for g in simp:
            x0, y0, x1, y1 = g.bounds
            for tx in range(int(x0 * n), min(n - 1, int(x1 * n)) + 1):
                for ty in range(int(y0 * n), min(n - 1, int(y1 * n)) + 1):
                    cover.add((tx, ty))
        for tx, ty in cover:
            pad = 8 / extent
            bb = box((tx - pad) / n, (ty - pad) / n, (tx + 1 + pad) / n, (ty + 1 + pad) / n)
            feats = []
            for j in tree.query(bb):
                c = simp[j].intersection(bb)
                if c.is_empty:
                    continue
                parts = [c] if c.geom_type == "LineString" else [p for p in getattr(c, "geoms", []) if p.geom_type == "LineString"]
                for p in parts:
                    pts = [((x * n - tx) * extent, (1 - (y * n - ty)) * extent) for x, y in p.coords]
                    if len(pts) >= 2:
                        feats.append({"geometry": LineString(pts).wkt, "properties": props[idx[j]]})
            if feats:
                data = mapbox_vector_tile.encode([{"name": "roads", "features": feats}], default_options={"extents": extent, "y_coord_down": False})
                tiles[zxy_to_tileid(z, tx, ty)] = gzip.compress(data, mtime=0)
        print(f"[roads] z{z}: {len(cover)} tiles", file=sys.stderr, flush=True)
    with open(out_path, "wb") as fh:
        w = Writer(fh)
        for tid in sorted(tiles):
            w.write_tile(tid, tiles[tid])
        w.finalize(
            {"tile_type": TileType.MVT, "tile_compression": Compression.GZIP, "min_zoom": MIN_ZOOM, "max_zoom": MAX_ZOOM,
             "min_lon_e7": int(-180e7), "min_lat_e7": int(-85e7), "max_lon_e7": int(180e7), "max_lat_e7": int(85e7),
             "center_zoom": 4, "center_lon_e7": int(-96e7), "center_lat_e7": int(38e7)},
            {"vector_layers": [{"id": "roads", "fields": {}}],
             "attribution": "FHWA HPMS (state DOT submissions, public domain)"},
        )
    return len(tiles)


TILE_DROP = ("fs", "st", "rid", "mp", "yr")


def _tile_props(p, z):
    """Every zoom carries the full card record; empty fields are omitted. State, HPMS route id and
    milepoints travel inside `id` (st:rid:mp:fac) and the data year per state in the meta, so they
    are not repeated on every feature (lib/roads.ts parseRoadId reads them back)."""
    return {k: v for k, v in p.items() if k not in TILE_DROP and v is not None}


# ---------------------------------------------------------------- manifest

DATASET_ID = "roads_us"
OUT_RELS = ["client/public/tiles/roads_us.meta.json", "client/public/tiles/roads_us.pmtiles"]


def manifest_inputs(meta):
    """What the dataset manifest (scripts/dataset_manifest.py) records: read only from roads_us.meta.json."""
    years = meta.get("data_year_by_state") or {}
    coverage = {"km": meta.get("km") or 0, "states": len(meta.get("states") or [])}
    for k, v in (meta.get("by_class") or {}).items():
        coverage[f"by_class.{k}"] = v
    yrs = sorted(set(years.values()))
    yr_words = (f"data year {yrs[0]}" if len(yrs) == 1 else f"data years {yrs[0]}-{yrs[-1]}") if yrs else "data year n/a"
    # as_of = the day the build read the service (the age the map shows); the HPMS data year is in the name
    sources = [{"id": "hpms", "name": f"FHWA Highway Performance Monitoring System, full spatial data ({yr_words}, per state, geo.dot.gov)",
                "url": "https://geo.dot.gov/server/rest/services/Hosted", "as_of": (meta.get("built_at") or "")[:10] or None,
                "licence": "US government work (public domain)", "commercial_use": True, "share_alike": False,
                "feature_count": meta.get("segments") or 0}]
    return {"sources": sources, "licence": "US government work (public domain)",
            "attribution": "FHWA Highway Performance Monitoring System (state DOT submissions)",
            "feature_count": int(meta.get("segments") or 0), "coverage": coverage}


def write_committed_manifest(override_reason=None):
    """--manifest-only: record the manifest of the committed tiles + meta (no fetch, no data change)."""
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    with open(OUT_META) as f:
        meta = json.load(f)
    m, changed = dm.manifest_for_committed(DATASET_ID, OUT_RELS, built_at=meta["built_at"],
                                           builder_script="scripts/roads_build.py", override_reason=override_reason,
                                           **manifest_inputs(meta))
    if changed:
        dm.record(m)
    return m, changed


# ---------------------------------------------------------------- main

def summarize(rows, years):
    """rows = (class, km, lanes reported?) per drawn segment."""
    by_cls, km_cls, lanes_known, km = {}, {}, 0, 0.0
    for c, L, has_lanes in rows:
        by_cls[c] = by_cls.get(c, 0) + 1
        km_cls[c] = km_cls.get(c, 0.0) + L
        km += L
        if has_lanes:
            lanes_known += 1
    features = rows
    return {
        "segments": len(features), "km": round(km), "by_class": by_cls,
        "km_by_class": {k: round(v) for k, v in km_cls.items()},
        "lanes_reported_share": round(lanes_known / max(1, len(features)), 3),
        "states": sorted(years), "data_year_by_state": years,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=",".join(STATES))
    ap.add_argument("--cache", default=os.path.join(ROOT, ".cache", "roads"))
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--maxzoom", type=int, default=None, help="deepest tile zoom (default MAX_ZOOM); overzoomed beyond")
    ap.add_argument("--out", default=OUT_TILES)
    ap.add_argument("--meta", default=OUT_META)
    ap.add_argument("--manifest-only", action="store_true", help="record the committed files' manifest and stop")
    a = ap.parse_args(argv)
    if a.manifest_only:
        m, changed = write_committed_manifest()
        print(json.dumps({"version": m["version"], "changed": changed}))
        return 0
    os.makedirs(a.cache, exist_ok=True)
    states = [s.strip().upper() for s in a.states.split(",") if s.strip()]
    paths = {}
    for st in states:
        try:
            p = fetch_state(st, a.cache)
        except RuntimeError as exc:
            # loud, not silent (Law V): the state is left out of this build and listed in meta "queued"
            print(f"[roads] {st}: FETCH FAILED, left out of this build: {exc}", file=sys.stderr, flush=True)
            continue
        if p:
            paths[st] = p
    if a.fetch_only:
        return 0
    global MAX_ZOOM
    if a.maxzoom:
        MAX_ZOOM = a.maxzoom
    compact, rows, years = [], [], {}
    for st, p in paths.items():
        items = read_state(p, st)
        if items:
            years[st] = max((r["yr"] or 0) for r, *_ in items)
        feats = merge_runs(items)
        print(f"[roads] {st}: {len(items)} sections -> {len(feats)} segments", file=sys.stderr, flush=True)
        del items
        for f in feats:
            rows.append((f["props"]["cls"], length_km(f["coords"]), bool(f["props"].get("lanes"))))
            compact.append(compact_feature(f))
        del feats
    if len(compact) > MAX_FEATURES:
        raise SystemExit(f"{len(compact)} segments exceeds the declared cap {MAX_FEATURES} (client/src/lib/roads.ts ROAD_MAX_FEATURES)")
    n_tiles = build_tiles(compact, a.out)
    meta = summarize(rows, years)
    meta.update({
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tiles": n_tiles, "minzoom": MIN_ZOOM, "maxzoom": MAX_ZOOM,
        "zoom_gates": {F_SYSTEM[k]: v for k, v in ZOOM_GATE.items()},
        "source": "FHWA Highway Performance Monitoring System (HPMS) full spatial data, per state, via geo.dot.gov",
        "license": "US federal government work, public domain",
        "queued": sorted(set(STATES) - set(years)),
    })
    with open(a.meta, "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({k: meta[k] for k in ("segments", "km", "by_class", "lanes_reported_share", "tiles")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
