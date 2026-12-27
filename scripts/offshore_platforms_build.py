#!/usr/bin/env python3
"""
Offshore oil and gas platforms: static reference-geography layer builder
(RAW overlay, no ladder gating, no predictive claim). Owner 2026-12-07: "add
oil rigs and pipe lines and the info on them".

WHAT THE LAYER SHOWS: installations that STAND at a fixed position at sea
(fixed platforms, floating production units moored on a field, subsea
templates, loading buoys), as three sources record them. It does NOT show
mobile drilling rigs moving between wells: no source we can use publishes
their positions (Sodir's movable-facility register has no coordinates). A
platform is never called a "rig" unless its source says so.

SOURCES (licences read at the source 2026-12-07, recorded in
datacore/LICENSING_AUDIT.md):
  * BOEM Data Center, Platform Structures (US Outer Continental Shelf, Gulf),
    https://www.data.boem.gov/Platform/Files/PlatStrucRawData.zip. BOEM's
    disclaimer: "Information presented on this website is considered public
    information and may be distributed or copied." Only structures with no
    removal date are kept, one feature per COMPLEX (structures joined by a
    walkway share a complex id). Coordinates are published on NAD27; they are
    used as published (NAD27 to WGS84 in the Gulf is tens of metres).
  * Norwegian Offshore Directorate (Sodir) FactPages, fixed facilities
    (facility_fixed CSV), NLOD 2.0. ED50 degrees-minutes-seconds, converted to
    WGS84 with the EPSG:1133 three-parameter shift (metre-level here).
  * OpenStreetMap man_made=offshore_platform / seamark:type=platform (ODbL),
    minus platforms tagged as something other than oil and gas (power
    substations, wind turbines, research/observation, artificial islands).
  NOT used: Global Energy Monitor's extraction tracker. Its download form asks
  the downloader to agree "I will not use this data for commercial purposes"
  and points to a "commercial exemption" page, which is a condition on top of
  the CC BY 4.0 notice (read 2026-12-07; filed for the human in
  research/wishlist.md). Paid registries (Rystad, Wood Mackenzie, S&P) are not
  used.

DEDUPLICATION: OSM in the US Gulf is largely an old import of the BOEM
register, and OSM in Norway overlaps Sodir. An OSM platform within MERGE_M of
a BOEM complex or a Sodir facility is merged into it (the authority's facts
win; the OSM id is kept as a second source link).

KIND (structure type), from the source's own code only:
  fixed    BOEM FIXED/CAIS/WP/CT; Sodir JACKET*/CONDEEP*/CONCRETE
           STRUCTURE/MONOTOWER/JACK-UP*
  floating BOEM SEMI/SPAR/TLP/MTLP/FPSO/MOPU; Sodir FPSO/FSU/SEMISUB*/TLP*/
           SPAR/MOPUStor/DORIS; OSM seamark:platform:category=fpso
  subsea   BOEM SSMNF/SSTMP/UCOMP; Sodir *WELL TEMPLATE/SUBSEA STRUCTURE
  loading  Sodir LOADING SYSTEM; OSM seamark:platform:category=mooring
  unstated everything else (most OSM platforms: their tags say what they do,
           not how they stand)
STATUS (colour): the shared six-class decode of client/src/lib/assetStatus.ts
(Map Master Prompt Part 4, 2026-12-08), from the source's own field only:
  operating     Sodir IN SERVICE
  construction  Sodir INSTALLATION / FABRICATION; OSM construction=yes|
                offshore_platform or construction:man_made
  proposed      Sodir FUTURE; OSM proposed:man_made or proposed=yes;
                seamark:status=preliminary (charted as not yet established)
  shut_in       Sodir SHUT DOWN; OSM disused=yes or disused:man_made
  abandoned     Sodir ABANDONED IN PLACE / DECOMMISSIONED / PARTLY REMOVED;
                OSM abandoned=yes or abandoned:man_made
  unknown       BOEM (no removal date; the register has no producing / idle
                field), OSM with no lifecycle tag, any Sodir phase not listed.
Removed structures are left out and counted.
"""
import argparse
import csv
import io
import json
import math
import os
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import date, datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "client", "public", "platforms", "offshore_platforms.json")
USER_AGENT = "voltradeai-reference-geography/1.0 (offshore platforms layer build)"
BOEM_URL = "https://www.data.boem.gov/Platform/Files/PlatStrucRawData.zip"
BOEM_PAGE = "https://www.data.boem.gov/Platform/PlatformStructures/Default.aspx"
SODIR_URL = ("https://factpages.sodir.no/public?/Factpages/external/tableview/facility_fixed&rs:Command=Render"
             "&rc:Toolbar=false&rc:Parameters=f&IpAddress=not_used&CultureCode=en&rs:Format=CSV&Top100=false")
OVERPASS_MIRRORS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]
OSM_QUERY = ('[out:json][timeout:250];(nwr["man_made"="offshore_platform"];nwr["seamark:type"="platform"];'
             'nwr["abandoned:man_made"="offshore_platform"];);out center tags;')
MERGE_M = 150
MAX_FEATURES = 15000          # mirrored by PLATFORM_MAX_FEATURES in client/src/lib/offshorePlatforms.ts
FT_TO_M = 0.3048

KINDS = ("fixed", "floating", "subsea", "loading", "unstated")
STATUSES = ("operating", "construction", "proposed", "shut_in", "abandoned", "unknown")  # = ASSET_STATUS_ORDER, client/src/lib/assetStatus.ts

BOEM_KIND = {
    "FIXED": "fixed", "CAIS": "fixed", "WP": "fixed", "CT": "fixed",
    "SEMI": "floating", "SPAR": "floating", "TLP": "floating", "MTLP": "floating", "FPSO": "floating", "MOPU": "floating",
    "SSMNF": "subsea", "SSTMP": "subsea", "UCOMP": "subsea",
}
# BOEM's own value descriptions (data.boem.gov field values for Platform Structures, read 2026-12-07)
BOEM_TYPE_WORDS = {
    "CAIS": "Caisson", "CT": "Compliant tower", "FIXED": "Fixed leg platform",
    "FPSO": "Floating production, storage and offloading", "MOPU": "Mobile production unit",
    "MTLP": "Mini tension leg platform", "SEMI": "Semi-submersible floating production system",
    "SPAR": "Spar platform (floating production system)", "SSANC": "Anchors or mooring piles",
    "SSMNF": "Subsea manifold", "SSTMP": "Subsea template", "TLP": "Tension leg platform",
    "UCOMP": "Underwater completion or subsea caisson", "WP": "Well protector",
}
SODIR_STATUS = {
    "IN SERVICE": "operating", "SHUT DOWN": "shut_in", "ABANDONED IN PLACE": "abandoned",
    "DECOMMISSIONED": "abandoned", "PARTLY REMOVED": "abandoned",
    "INSTALLATION": "construction", "FUTURE": "proposed", "FABRICATION": "construction",
}
SODIR_DROP_PHASE = {"REMOVED", "DISPOSAL COMPLETED"}
SODIR_DROP_KIND = {"ONSHORE FACILITY", "LANDFALL", "OFFSHORE WIND TURBINE"}
OSM_NOT_OIL_GAS = {"observation", "research", "substation", "windturbine", "island", "artificial_island"}


def sodir_kind(kind):
    k = (kind or "").upper()
    if k.startswith("JACKET") or k.startswith("CONDEEP") or k in ("CONCRETE STRUCTURE", "MONOTOWER") or k.startswith("JACK-UP"):
        return "fixed"
    if k in ("FPSO", "FSU", "SPAR", "MOPUSTOR", "DORIS") or k.startswith("SEMISUB") or k.startswith("TLP"):
        return "floating"
    if k.endswith("WELL TEMPLATE") or k == "SUBSEA STRUCTURE":
        return "subsea"
    if k == "LOADING SYSTEM":
        return "loading"
    return "unstated"


def osm_kind(tags):
    cat = (tags.get("seamark:platform:category") or "").lower()
    if cat == "fpso":
        return "floating"
    if cat == "mooring":
        return "loading"
    return "unstated"


def osm_is_oil_gas_candidate(tags):
    """False for platforms the tags say are something else; True otherwise
    (including purpose not tagged, which the card says)."""
    if "power" in tags:
        return False
    cat = (tags.get("seamark:platform:category") or "").lower()
    if any(c in OSM_NOT_OIL_GAS for c in cat.split(";")):
        return False
    return True


def osm_status(tags):
    """OSM lifecycle tags -> status class (docstring table). Abandoned wins over disused when both are tagged."""
    if tags.get("abandoned") == "yes" or "abandoned:man_made" in tags:
        return "abandoned"
    if tags.get("disused") == "yes" or "disused:man_made" in tags:
        return "shut_in"
    if tags.get("construction") in ("yes", "offshore_platform") or "construction:man_made" in tags:
        return "construction"
    if tags.get("proposed") == "yes" or "proposed:man_made" in tags or tags.get("seamark:status") == "preliminary":
        return "proposed"
    return "unknown"


def osm_product(tags):
    for k in ("substance", "seamark:platform:product", "production"):
        if tags.get(k) and tags[k].lower() not in ("yes", "no"):
            return tags[k].replace(";", " and ").replace("_", " ")
    cat = (tags.get("seamark:platform:category") or "").lower()
    if cat in ("oil", "gas", "oil;gas"):
        return cat.replace(";", " and ")
    if tags.get("industrial") == "oil":
        return "oil (industrial=oil)"
    return None


# ── geometry helpers ────────────────────────────────────────────────────────
def dms(deg, minute, sec, code):
    v = float(deg) + float(minute) / 60 + float(sec) / 3600
    return -v if code in ("S", "W") else v


def ed50_to_wgs84(lat, lon):
    """EPSG:1133 (ED50 to WGS 84 (1)): geocentric shift dx=-87, dy=-98,
    dz=-121 m, International 1924 -> WGS84 ellipsoid."""
    a1, f1 = 6378388.0, 1 / 297.0
    a2, f2 = 6378137.0, 1 / 298.257223563
    e1 = 2 * f1 - f1 * f1
    e2 = 2 * f2 - f2 * f2
    la, lo = math.radians(lat), math.radians(lon)
    n = a1 / math.sqrt(1 - e1 * math.sin(la) ** 2)
    x = n * math.cos(la) * math.cos(lo) - 87
    y = n * math.cos(la) * math.sin(lo) - 98
    z = n * (1 - e1) * math.sin(la) - 121
    p = math.hypot(x, y)
    lat2 = math.atan2(z, p * (1 - e2))
    for _ in range(6):
        n2 = a2 / math.sqrt(1 - e2 * math.sin(lat2) ** 2)
        lat2 = math.atan2(z + e2 * n2 * math.sin(lat2), p)
    return math.degrees(lat2), math.degrees(math.atan2(y, x))


def metres_between(a, b):
    dx = math.radians(b[0] - a[0]) * math.cos(math.radians((a[1] + b[1]) / 2))
    dy = math.radians(b[1] - a[1])
    return math.hypot(dx, dy) * 6371000.0


def _lonlat(row):
    """(lon, lat) from a BOEM row, or None when either does not parse."""
    try:
        return float(row["LONGITUDE"]), float(row["LATITUDE"])
    except (TypeError, ValueError, KeyError):
        return None


def _date(s, fmts):
    s = (s or "").strip()
    for fmt in fmts:
        try:
            parsed = datetime.strptime(s, fmt)
        except ValueError:
            parsed = None  # not this format: the next one is tried
        if parsed is not None:
            return parsed.date().isoformat()
    return None


# ── sources ─────────────────────────────────────────────────────────────────
def _get(url, cache_dir, name, binary=False):
    path = os.path.join(cache_dir, name) if cache_dir else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
            if path:
                with open(path, "wb") as f:
                    f.write(body)
            return body
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{url}: {last}")


def boem_complexes(zip_bytes):
    """One record per standing complex (no removal date on any structure)."""
    z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    rows = list(csv.DictReader(io.StringIO(z.read("PlatStrucRawData/mv_platstruc_structures.txt").decode("latin-1"))))
    by = {}
    removed = 0
    removed_pts = []
    no_position = 0  # rows whose LATITUDE / LONGITUDE does not parse: counted, never guessed
    for r in rows:
        pos = _lonlat(r)
        if (r.get("REMOVAL_DATE") or "").strip():
            removed += 1
            if pos is None:
                no_position += 1
            else:
                removed_pts.append(pos)
            continue
        if pos is None:
            no_position += 1
            continue
        by.setdefault(r["COMPLEX_ID_NUM"].strip(), []).append((r, pos[1], pos[0]))
    out = []
    for cid, items in sorted(by.items()):
        main = min(items, key=lambda it: int((it[0].get("STRUCTURE_NUMBER") or "1").strip() or 1))
        types = []
        for it in items:
            code = (it[0].get("STRUC_TYPE_CODE") or "").strip()
            if code and code not in types:
                types.append(code)
        kinds = [BOEM_KIND.get(t, "unstated") for t in types]
        kind = next((k for k in ("floating", "fixed", "subsea") if k in kinds), "unstated")
        r = main[0]
        installs = [_date(it[0].get("INSTALL_DATE"), ("%m/%d/%Y",)) for it in items]
        installs = sorted(d for d in installs if d)
        depth = (r.get("WATER_DEPTH") or "").strip()
        rec = {
            "src": "boem", "kind": kind, "status": "unknown",
            "lon": round(main[2], 5), "lat": round(main[1], 5),
            "name": " ".join(x for x in [(r.get("AREA_CODE") or "").strip(), (r.get("BLOCK_NUMBER") or "").strip(),
                                         (r.get("STRUCTURE_NAME") or "").strip()] if x),
            "op": (r.get("BUS_ASC_NAME") or "").strip() or None,
            "types": [BOEM_TYPE_WORDS.get(t, t) for t in types],
            "n_struct": len(items),
            "installed": installs[0] if installs else None,
            "depth_m": round(float(depth) * FT_TO_M) if depth.replace(".", "", 1).isdigit() and float(depth) > 0 else None,
            "field": (r.get("FIELD_NAME_CODE") or "").strip() or None,
            "lease": (r.get("LEASE_NUMBER") or "").strip() or None,
            "manned": {"Y": "yes", "N": "no"}.get((r.get("MANNED_24_HR_FL") or "").strip()),
            "heliport": {"Y": "yes", "N": "no"}.get((r.get("HELIPORT_FLAG") or "").strip()),
            "major": (r.get("MAJ_STRUC_FLAG") or "").strip() == "Y",
            "ref": f"BOEM complex {cid}",
        }
        out.append({k: v for k, v in rec.items() if v not in (None, [], "")})
    return out, {"structures": len(rows), "removed_dropped": removed, "complexes": len(out),
                 **({"rows_without_a_position": no_position} if no_position else {}),
                 "_removed_pts": removed_pts}


def sodir_facilities(csv_text):
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    out, dropped = [], {"removed": 0, "not_offshore_oil_gas": 0, "no_position": 0}
    for r in rows:
        phase = (r.get("fclPhase") or "").strip().upper()
        kind = (r.get("fclKind") or "").strip().upper()
        if phase in SODIR_DROP_PHASE:
            dropped["removed"] += 1
            continue
        if kind in SODIR_DROP_KIND:
            dropped["not_offshore_oil_gas"] += 1
            continue
        try:
            lat = dms(r["fclNsDeg"], r["fclNsMin"], r["fclNsSec"], r["fclNsCode"])
            lon = dms(r["fclEwDeg"], r["fclEwMin"], r["fclEwSec"], r["fclEwCode"])
        except (KeyError, ValueError):
            dropped["no_position"] += 1
            continue
        if (r.get("fclGeodeticDatum") or "").strip() == "ED50":
            lat, lon = ed50_to_wgs84(lat, lon)
        depth = (r.get("fclWaterDepth") or "").strip()
        rec = {
            "src": "sodir", "kind": sodir_kind(kind), "status": SODIR_STATUS.get(phase, "unknown"),
            "lon": round(lon, 5), "lat": round(lat, 5), "name": (r.get("fclName") or "").strip() or None,
            "op": (r.get("fclCurrentOperatorName") or "").strip() or None,
            "types": [kind.title()] if kind else [],
            "phase": phase.title() if phase else None,
            "installed": _date(r.get("fclStartupDate"), ("%d.%m.%Y",)),
            "shutdown": _date(r.get("fclDateShutdown"), ("%d.%m.%Y",)),
            "depth_m": int(float(depth)) if depth.replace(".", "", 1).isdigit() else None,
            "field": (r.get("fclBelongsToName") or "").strip() or None,
            "functions": (r.get("fclFunctions") or "").strip().title() or None,
            "nation": (r.get("fclNationName") or "").strip() or None,
            "surface": {"Y": "yes", "N": "no"}.get((r.get("fclSurface") or "").strip()),
            "url": (r.get("fclFactPageUrl") or "").strip() or None,
            "ref": f"Sodir facility {(r.get('fclNpdidFacility') or '').strip()}",
        }
        out.append({k: v for k, v in rec.items() if v not in (None, [], "")})
    return out, {"rows": len(rows), "kept": len(out), **dropped}


def osm_platforms(doc):
    out, dropped = [], 0
    for el in doc.get("elements", []):
        tags = el.get("tags") or {}
        if not osm_is_oil_gas_candidate(tags):
            dropped += 1
            continue
        c = el.get("center") or ({"lat": el["lat"], "lon": el["lon"]} if "lat" in el else None)
        if not c:
            continue
        rec = {
            "src": "osm", "kind": osm_kind(tags), "status": osm_status(tags),
            "lon": round(c["lon"], 5), "lat": round(c["lat"], 5),
            "name": tags.get("name") or tags.get("name:en") or tags.get("seamark:name"),
            "op": tags.get("operator"), "owner": tags.get("owner"),
            "product": osm_product(tags),
            "category": tags.get("seamark:platform:category"),
            "installed": tags.get("start_date"),
            "field": tags.get("field_name"),
            "wd": tags.get("wikidata"),
            "osm": f"{el['type']}/{el['id']}",
        }
        out.append({k: v for k, v in rec.items() if v not in (None, [], "")})
    return out, {"elements": len(doc.get("elements", [])), "not_oil_gas_dropped": dropped}


def drop_removed(osm, removed_pts, standing, merge_m=MERGE_M):
    """OSM platforms the authority records as REMOVED: an OSM point within
    merge_m of a removed BOEM structure and not within merge_m of a standing
    record is left out (OSM's Gulf import predates many removals)."""
    cell = 0.01

    def index(pts):
        g = {}
        for x, y in pts:
            g.setdefault((int(x // cell), int(y // cell)), []).append((x, y))
        return g

    gr, gs = index(removed_pts), index([(a["lon"], a["lat"]) for a in standing])

    def near(g, p):
        cx, cy = int(p[0] // cell), int(p[1] // cell)
        return any(metres_between(p, q) <= merge_m for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   for q in g.get((cx + dx, cy + dy), ()))

    kept, dropped = [], 0
    for o in osm:
        p = (o["lon"], o["lat"])
        if near(gr, p) and not near(gs, p):
            dropped += 1
            continue
        kept.append(o)
    return kept, dropped


def merge(authority, osm, merge_m=MERGE_M):
    """Fold OSM platforms within merge_m of an authority record into it; the
    authority's facts win, OSM adds its link and any field it alone has."""
    cell = 0.01
    grid = {}
    for i, a in enumerate(authority):
        grid.setdefault((int(a["lon"] // cell), int(a["lat"] // cell)), []).append(i)
    kept, merged = [], 0
    for o in osm:
        cx, cy = int(o["lon"] // cell), int(o["lat"] // cell)
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for i in grid.get((cx + dx, cy + dy), ()):
                    d = metres_between((o["lon"], o["lat"]), (authority[i]["lon"], authority[i]["lat"]))
                    if d <= merge_m and (best is None or d < best[0]):
                        best = (d, i)
        if best is None:
            kept.append(o)
            continue
        a = authority[best[1]]
        merged += 1
        a.setdefault("osm", o["osm"])
        for k in ("product", "owner", "wd", "category"):
            if o.get(k) and not a.get(k):
                a[k] = o[k]
        if o.get("name") and not a.get("osm_name") and o["name"] != a.get("name"):
            a["osm_name"] = o["name"]
    return authority + kept, merged


COMPACT = {"src": "s", "kind": "k", "status": "st", "name": "n", "op": "op", "owner": "ow", "product": "pr",
           "types": "ty", "n_struct": "ns", "installed": "in", "shutdown": "sd", "depth_m": "dm", "field": "fd",
           "lease": "ls", "manned": "mn", "heliport": "hp", "major": "mj", "functions": "fn", "nation": "na",
           "surface": "sf", "url": "u", "ref": "rf", "phase": "ph", "category": "ca", "wd": "wd", "osm": "o",
           "osm_name": "on"}


def to_feature(rec):
    props = {COMPACT[k]: v for k, v in rec.items() if k in COMPACT}
    if isinstance(props.get("ty"), list):
        props["ty"] = "; ".join(props["ty"])
    return {"type": "Feature", "properties": props, "geometry": {"type": "Point", "coordinates": [rec["lon"], rec["lat"]]}}


def counts(features):
    by_src, by_kind, by_status = {}, {}, {}
    for f in features:
        p = f["properties"]
        by_src[p["s"]] = by_src.get(p["s"], 0) + 1
        by_kind[p["k"]] = by_kind.get(p["k"], 0) + 1
        by_status[p["st"]] = by_status.get(p["st"], 0) + 1
    return {"by_source": by_src, "by_kind": {k: by_kind.get(k, 0) for k in KINDS},
            "by_status": {k: by_status.get(k, 0) for k in STATUSES}}


def registry_description(doc):
    c = doc["counts"]
    kinds = ", ".join(f"{k} {c['by_kind'][k]:,}" for k in KINDS)
    src = c["by_source"]
    return (
        f"{doc['count']:,} offshore oil and gas installations standing at sea: BOEM's US Gulf register "
        f"({src.get('boem', 0):,} complexes, public information), the Norwegian Offshore Directorate's fixed facilities "
        f"({src.get('sodir', 0):,}, NLOD 2.0) and OpenStreetMap platforms not in either ({src.get('osm', 0):,}, ODbL). "
        f"Symbol = structure type from the source's own code ({kinds}); colour = status as the source states it. "
        "Mobile drilling rigs are not shown (no usable source publishes their positions); removed structures are left "
        "out. Production figures are not in these sources. RAW overlay, no predictive claim, no ladder gating."
    )


DATASET_ID = "offshore_platforms"
OUT_REL = "client/public/platforms/offshore_platforms.json"


def manifest_inputs(doc):
    """What the dataset manifest (scripts/dataset_manifest.py) records about a written file: read only
    from the file's own fields, never typed by hand."""
    as_of = doc.get("as_of") or {}
    by_src = (doc.get("counts") or {}).get("by_source") or {}
    sources = [
        {"id": "boem", "name": "BOEM Data Center platform structures (US Gulf)", "url": BOEM_PAGE, "as_of": as_of.get("boem"),
         "licence": "US government public information", "commercial_use": True, "share_alike": False,
         "feature_count": by_src.get("boem", 0)},
        {"id": "sodir", "name": "Norwegian Offshore Directorate FactPages, fixed facilities", "as_of": as_of.get("sodir"),
         "licence": "NLOD 2.0", "commercial_use": True, "share_alike": False, "feature_count": by_src.get("sodir", 0)},
        {"id": "osm", "name": "OpenStreetMap (Overpass)", "as_of": as_of.get("osm"), "licence": "ODbL 1.0",
         "commercial_use": True, "share_alike": True, "feature_count": by_src.get("osm", 0)},
    ]
    return {"sources": sources, "licence": "US public information (BOEM); NLOD 2.0 (Sodir); ODbL 1.0 (OpenStreetMap)",
            "attribution": doc.get("attribution"), "feature_count": len(doc.get("features") or []),
            "coverage": {f"by_source.{k}": v for k, v in by_src.items()}}


def write_committed_manifest(override_reason=None):
    """--manifest-only: record the manifest of the file as committed (no fetch, no data change)."""
    import sys
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    with open(OUT) as f:
        doc = json.load(f)
    m, changed = dm.manifest_for_committed(DATASET_ID, [OUT_REL], built_at=doc["built"],
                                           builder_script="scripts/offshore_platforms_build.py", override_reason=override_reason,
                                           **manifest_inputs(doc))
    if changed:
        dm.record(m)
    return m, changed
def fetched_date(cache_dir, name):
    """Date the named source file was fetched: the cache file's mtime when it came from the cache, else today."""
    path = os.path.join(cache_dir, name) if cache_dir else None
    if path and os.path.exists(path):
        return datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc).date().isoformat()
    return date.today().isoformat()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--registry", action="store_true")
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
    boem, boem_meta = boem_complexes(_get(BOEM_URL, args.cache, "boem_plat.zip"))
    sodir, sodir_meta = sodir_facilities(_get(SODIR_URL, args.cache, "sodir_fixed.csv").decode("utf-8-sig"))
    osm_raw = None
    mirror_errors = []
    for url in OVERPASS_MIRRORS:
        try:
            body = _get(url + "?" + urllib.parse.urlencode({"data": OSM_QUERY}), args.cache, "osm_platforms.json")
            osm_raw = json.loads(body)
            break
        except Exception as e:  # noqa: BLE001 - the next mirror is tried; the reason is kept
            mirror_errors.append(f"{urllib.parse.urlparse(url).netloc}: {type(e).__name__}: {str(e)[:120]}")
    if osm_raw is None:
        raise SystemExit("no Overpass mirror answered: " + "; ".join(mirror_errors))
    osm, osm_meta = osm_platforms(osm_raw)
    osm, osm_removed = drop_removed(osm, boem_meta.pop("_removed_pts"), boem + sodir)
    osm_meta["removed_per_boem_dropped"] = osm_removed
    recs, merged = merge(boem + sodir, osm)
    feats = [to_feature(r) for r in recs]
    if len(feats) > MAX_FEATURES:
        raise SystemExit(f"{len(feats)} features exceed the declared cap {MAX_FEATURES}")
    doc = {
        "type": "FeatureCollection",
        "_doc": ("Offshore oil and gas installations (RAW reference geography). Keys: s source (boem/sodir/osm), k kind, "
                 "st status, n name, op operator, ow owner, pr product, ty structure type(s) as the source names them, "
                 "ns structures in a BOEM complex, in installed/start date, sd shutdown date, dm water depth in metres, "
                 "fd field, ls lease, mn manned 24 h, hp heliport, mj BOEM major structure, fn functions, na nation, "
                 "sf surface facility, u source page, rf source reference, ph phase, ca OSM platform category, wd "
                 "Wikidata id, o OSM element, on OSM name. Built by scripts/offshore_platforms_build.py."),
        "built": date.today().isoformat(),
        # a register read from the cache is as old as the cached file, not today (Law V: say the data's real age)
        "as_of": {"osm": (osm_raw.get("osm3s") or {}).get("timestamp_osm_base"),
                  "boem": fetched_date(args.cache, "boem_plat.zip"), "sodir": fetched_date(args.cache, "sodir_fixed.csv")},
        "attribution": ("BOEM Data Center (public information); Norwegian Offshore Directorate FactPages (NLOD 2.0); "
                        "© OpenStreetMap contributors (ODbL)"),
        "kind_order": list(KINDS), "status_order": list(STATUSES),
        "count": len(feats),
        "counts": counts(feats),
        "sources": {"boem": boem_meta, "sodir": sodir_meta, "osm": {**osm_meta, "merged_into_authority": merged,
                                                                      "kept": len(osm) - merged}},
        "features": feats,
    }
    # the candidate is written beside the served file and replaces it only once the shrink guard passes
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".candidate"
    with open(tmp, "w") as f:
        json.dump(doc, f, separators=(",", ":"), ensure_ascii=False)
    m = publish_build(doc, tmp, args)
    if args.registry:
        write_registry(doc)
    print(json.dumps({"written": OUT, "version": m["version"], "guard": m["guard"]["verdict"],
                      "bytes": os.path.getsize(OUT), "count": doc["count"], "counts": doc["counts"],
                      "sources": doc["sources"]}, indent=1))


def publish_build(doc, tmp, args):
    """Hand the written candidate to the dataset manifest's shrink guard (scripts/dataset_manifest.py).
    A refused build is kept (not published) and the script exits non-zero with the reason."""
    import sys
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=dm.utc_now_iso(),
                              builder_script="scripts/offshore_platforms_build.py", reject_dir=args.cache or None,
                              override_reason=args.allow_shrink, **manifest_inputs(doc))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); the served file is unchanged; "
                         f"candidate kept in {m['rejected_candidate_dir']}. A real upstream shrink: re-run with "
                         "--allow-shrink \"<what happened upstream>\".")
    return m


LAYERS_JSON = os.path.join(ROOT, "datacore", "layers.json")


def write_registry(doc, path=LAYERS_JSON):
    """Rewrite only the offshore_platforms entry's description (one line)."""
    import re
    with open(path) as f:
        text = f.read()
    start = text.index('"id": "offshore_platforms"')
    end = text.index("\n  }", start)
    block = text[start:end]
    pat = re.compile(r'(\n\s*"description": )"(?:[^"\\]|\\.)*"')
    block = pat.sub(lambda m: m.group(1) + json.dumps(registry_description(doc), ensure_ascii=False), block, count=1)
    out = text[:start] + block + text[end:]
    json.loads(out)
    with open(path, "w") as f:
        f.write(out)


if __name__ == "__main__":
    main()
