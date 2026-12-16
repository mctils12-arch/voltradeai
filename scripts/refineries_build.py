#!/usr/bin/env python3
"""
US petroleum refineries: point-layer builder (RAW reference geography, no
predictive claim). Owner work order 2026-12-16, item 13: "REFINERIES — EIA
refinery capacity (public), capacity in the card; tie to pipelines/SO2 where
real."

OUTPUT: client/public/refineries/refineries.json (GeoJSON FeatureCollection,
compact property keys documented in its `_doc`, plus `meta` with counts, the
data year and what could not be placed).

SOURCES (all US federal, public domain; eia.gov/about/copyrights_reuse.php:
"U.S. government publications are in the public domain"):
  * CAPACITY: EIA Refinery Capacity Report, survey Form EIA-820, the
    workbook refcapNN.xlsx (one row per refinery x process x capacity type).
    Every capacity on a card is a value in that workbook for that refinery,
    in the unit EIA publishes it (barrels per calendar day / per stream day;
    sulfur short tons/day; hydrogen MMcfd). The refinery LIST is this
    workbook's: a refinery not in it is not drawn.
  * LOCATION: EIA U.S. Energy Atlas "Petroleum Refineries" point layer
    (2021 edition, fields `Source: EIA-820 Refinery Capacity Report`,
    `Period: As of Jan. 1 2021`). EIA's own atlas service now requires a
    token (same as its pipeline service, see scripts/pipelines_build.py), so
    it is read from a public ArcGIS Online re-host of the same EIA layer
    (fields unchanged; ATLAS_URL). Joined to the workbook by (site, state),
    disambiguated by company; ownership changes since 2021 are joined by the
    explicit ALIASES table below (each named, never fuzzy).
  * Refineries the 2021 atlas does not hold are placed from EPA's Greenhouse
    Gas Reporting Program facility location (PUB_DIM_FACILITY, public domain)
    when one GHGRP facility is clearly the same site (EXTRA_LOCATIONS, each
    with its GHGRP facility id); otherwise listed in meta.not_placed, never
    guessed.
  * PIPELINE TIE: for each refinery, the nearest line of each EIA pipeline
    class (crude trunk, petroleum products, HGL, natural gas) within
    PIPE_SEARCH_KM, by point-to-segment distance against EIA's own mapped
    geometry (served by DOE NETL; the same lines the pipelines layer draws).
    EIA trunk geometry is generalised, so the distance is to EIA's mapped
    line, not a surveyed pipe; the card says so. No claim that the line
    serves the refinery.
  * SO2: no join is made. The card offers "view SO2 here" (the existing so2
    GIBS layer) as context only; no emissions figure is inferred.

KIND (symbol), from published unit capacities only:
  conversion  the workbook lists a catalytic cracking, hydrocracking or
              coking (delayed / fluid / other thermal) charge capacity > 0
  simple      crude distillation published, none of those units published
              (topping, asphalt, lube or condensate-splitter-type plants;
              the card lists what IS published)
  downstream  no atmospheric crude distillation capacity published at all
              (EIA lists the plant for its downstream/production units only)
COLOUR: published atmospheric crude distillation OPERABLE capacity class
(barrels per calendar day); IDLE when the workbook's operating capacity is 0
while operable capacity is > 0; NONE for downstream-only plants.
"""
import argparse
import io
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "client", "public", "refineries", "refineries.json")
USER_AGENT = "voltradeai-reference-geography/1.0 (refineries layer build)"
REFCAP_PAGE = "https://www.eia.gov/petroleum/refinerycapacity/"
REFCAP_URL = "https://www.eia.gov/petroleum/refinerycapacity/refcap{yy}.xlsx"
ATLAS_URL = ("https://services1.arcgis.com/uCzmkROI93nvI5HX/arcgis/rest/services/"
             "Petroleum_Refineries_US_EIA/FeatureServer/0/query")
NETL = "https://arcgis.netl.doe.gov/server/rest/services/Hosted/EIA_pipeline_data/FeatureServer"
PIPE_LAYERS = {2: "crude", 1: "products", 0: "hgl", 3: "gas"}
PIPE_SEARCH_KM = 25.0
MAX_FEATURES = 400            # mirrored by REFINERY_MAX_FEATURES in client/src/lib/refineries.ts

KINDS = ("conversion", "simple", "downstream")
CAP_CLASSES = ("idle", "lt50", "50to150", "150to300", "ge300", "none")   # = REFINERY_CAP_ORDER (client)
CONVERSION_PROCESSES = (
    "CAT CRACKING: FRESH FEED", "CAT HYDROCRACKING, DISTILLATE", "CAT HYDROCRACKING, GAS OIL",
    "CAT HYDROCRACKING, RESIDUAL", "THERM CRACKING, DELAYED COKING", "THERM CRACKING, FLUID COKING",
    "THERM CRACKING, OTHER (INCLDNG GAS OIL)",
)
# Ownership/name changes since the 2021 atlas: (2026 workbook company, site, state) -> 2021 atlas company.
# Each verified by the site having exactly these two names across the two editions.
ALIASES = {
    ("BP PRODUCTS NORTH AMERICA INC", "FERNDALE", "Washington"): "BP West Coast Products LLC",
    ("OHIO REFINING COMPANY LLC", "TOLEDO", "Ohio"): "BP-HUSKY REFINING LLC",
    ("HF SINCLAIR PUGET SOUND REFG LLC", "ANACORTES", "Washington"): "Shell Oil Products US",
    ("HF SINCLAIR WOODS CROSS REFINING LLC", "WOODS CROSS", "Utah"): "HOLLYFRONTIER WOODS CROSS REFINING L",
    ("PAR MONTANA LLC", "BILLINGS", "Montana"): "EXXONMOBIL REFINING & SUPPLY CO",
    ("TOTALENERGIES PETROCHEM & REFG USA", "PORT ARTHUR", "Texas"): "TOTAL PETROCHEMICALS & REFINING USA",
}
# Refineries not in the 2021 atlas, placed from EPA GHGRP facility locations (PUB_DIM_FACILITY, read 2026-12-16).
EXTRA_LOCATIONS = {
    ("ENTERPRISE PROD TEXAS OPERATING LLC", "MONT BELVIEU", "Texas"):
        {"lat": 29.857654, "lon": -94.910674, "ref": "EPA GHGRP facility 1006386 (Enterprise Mont Belvieu Complex)", "precision": "complex"},
    ("TARGA DOWNSTREAM LLC", "MONT BELVIEU", "Texas"):
        {"lat": 29.843056, "lon": -94.895278, "ref": "EPA GHGRP facility 1004614 (Targa Mont Belvieu Complex)", "precision": "complex"},
    ("TEXAS INTERNATIONAL TERMINALS", "GALVESTON", "Texas"):
        {"lat": 29.2992257, "lon": -94.8301354, "ref": "EPA GHGRP facility 1014593 (Galveston Crude Processing Unit)", "precision": "site"},
}

# Atlas points that high-zoom imagery showed to be off the plant, replaced by the EPA GHGRP
# facility location (PUB_DIM_FACILITY, reporting year 2023), which imagery showed on it. Reviewed
# 2026-12-16 against Esri World Imagery at z15 (research/experiments.md, refineries entry).
LOCATION_OVERRIDES = {
    ("EXXONMOBIL REFINING & SUPPLY CO", "BAYTOWN", "Texas"):
        {"lat": 29.73934, "lon": -95.022404, "ref": "EPA GHGRP facility 1007542 (ExxonMobil Baytown site); the EIA atlas point fell in a residential area NE of the plant",
         "precision": "site"},
    ("PETRO STAR INC", "VALDEZ", "Alaska"):
        {"lat": 61.08276, "lon": -146.25017, "ref": "EPA GHGRP facility 1005997 (Petro Star Valdez Refinery); the EIA atlas point fell on a large crude tank farm with marine berths (consistent with the Valdez Marine Terminal, not the refinery)",
         "precision": "site"},
}

STATE_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID",
    "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
    "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
    "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA", "West Virginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY", "Virgin Islands": "VI", "Puerto Rico": "PR",
}


def _get(url, cache=None, name=None, tries=3):
    if cache and name and os.path.exists(os.path.join(cache, name)):
        with open(os.path.join(cache, name), "rb") as f:
            return f.read()
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read()
            if cache and name:
                os.makedirs(cache, exist_ok=True)
                with open(os.path.join(cache, name), "wb") as f:
                    f.write(body)
            return body
        except Exception as e:  # network retry; the last error is raised below
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"fetch failed {url}: {last}")


def norm_site(s):
    return re.sub(r"[^a-z]", "", (s or "").lower())


# ── workbook ────────────────────────────────────────────────────────────────
def parse_refcap(rows):
    """rows: iterable of the workbook's data rows (header row excluded), columns
    CORPORATION, SURVEY, PERIOD, COMPANY_NAME, RDIST_LABEL, STATE_NAME, SITE, PADD,
    PRODUCT, SUPPLY, QUANTITY. Returns {(company, site, state): record}."""
    refs = {}
    for r in rows:
        if not r or r[3] is None:
            continue
        corp, _survey, period, company, rdist, state, site, padd, product, supply, qty = r[:11]
        key = (str(company).strip(), str(site).strip(), str(state).strip())
        rec = refs.setdefault(key, {"corp": str(corp or "").strip(), "company": key[0], "site": key[1], "state": key[2],
                                    "padd": str(padd or "").strip(), "district": str(rdist or "").strip(), "period": str(period or "").strip(),
                                    "ad": {}, "units": {}, "prod": {}})
        product = str(product or "").strip()
        supply = str(supply or "")
        if not isinstance(qty, (int, float)) or isinstance(qty, bool):
            continue   # a blank or non-numeric quantity cell is not a capacity
        q = float(qty)
        basis = "cd" if "calendar day" in supply else "sd"
        if supply.startswith("Atmospheric Crude Distillation"):
            rec["ad"][(product, basis)] = q
        elif supply.startswith("Downstream Charge Capacity, Current Year"):
            rec["units"].setdefault(product, {})[basis] = q
        elif supply.startswith("Production Capacity, Current Year"):
            rec["prod"][product] = q
    return refs


def refinery_kind(units, ad=None):
    if ad is not None and not any(v for (p, _b), v in ad.items() if p == "TOTAL OPERABLE CAPACITY"):
        return "downstream"
    return "conversion" if any((units.get(p) or {}).get("cd", 0) > 0 or (units.get(p) or {}).get("sd", 0) > 0
                               for p in CONVERSION_PROCESSES) else "simple"


def cap_class(operable_cd, operating_cd, idle_cd, operable_sd=None):
    if not operable_cd and not operable_sd:
        return "none"
    if operable_cd and operable_cd > 0 and (operating_cd is not None and operating_cd <= 0):
        return "idle"
    c = operable_cd if operable_cd else (operable_sd or 0)   # stream day only when no calendar-day value is published
    if c < 50000:
        return "lt50"
    if c < 150000:
        return "50to150"
    if c < 300000:
        return "150to300"
    return "ge300"


# ── locations ───────────────────────────────────────────────────────────────
def join_locations(refs, atlas):
    """atlas: list of attribute dicts with Company, Site, State, Latitude, Longitude, Period_.
    Returns ({key: loc}, not_placed[list])."""
    by_site = {}
    for a in atlas:
        by_site.setdefault((norm_site(a.get("Site")), (a.get("State") or "").lower()), []).append(a)
    placed, not_placed = {}, []
    for key in sorted(refs):
        company, site, state = key
        cands = by_site.get((norm_site(site), state.lower()), [])
        pick = None
        if key in LOCATION_OVERRIDES:
            x = LOCATION_OVERRIDES[key]
            placed[key] = {"lat": x["lat"], "lon": x["lon"], "src": "epa_ghgrp", "ref": x["ref"], "precision": x["precision"]}
            continue
        alias = ALIASES.get(key)
        if alias:
            pick = next((a for a in cands if (a.get("Company") or "").strip().lower() == alias.lower()), None)
        elif len(cands) == 1:
            pick = cands[0]
        elif cands:
            same = [a for a in cands if (a.get("Company") or "")[:5].lower() == company[:5].lower()]
            pick = same[0] if len(same) == 1 else None
        if pick and pick.get("Latitude") is not None and pick.get("Longitude") is not None:
            placed[key] = {"lat": float(pick["Latitude"]), "lon": float(pick["Longitude"]), "src": "eia_atlas",
                           "ref": f"EIA Energy Atlas site_id {pick.get('site_id')} ({pick.get('Company')}, {pick.get('Period_') or pick.get('Period') or 'n/a'})",
                           "precision": "site"}
        elif key in EXTRA_LOCATIONS:
            x = EXTRA_LOCATIONS[key]
            placed[key] = {"lat": x["lat"], "lon": x["lon"], "src": "epa_ghgrp", "ref": x["ref"], "precision": x["precision"]}
        else:
            not_placed.append({"company": company, "site": site, "state": state,
                               "reason": "not in EIA's 2021 atlas layer and no single matching EPA GHGRP facility"})
    return placed, not_placed


# ── pipeline proximity ──────────────────────────────────────────────────────
def _dist_point_seg_km(lat, lon, a, b):
    """Point-to-segment distance on a local equirectangular plane (km); fine at < 50 km."""
    kx = 111.320 * math.cos(math.radians(lat))
    ky = 110.574
    ax, ay = (a[0] - lon) * kx, (a[1] - lat) * ky
    bx, by = (b[0] - lon) * kx, (b[1] - lat) * ky
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / L2))
    px, py = ax + t * dx, ay + t * dy
    return math.hypot(px, py)


def nearest_line(lat, lon, features):
    """features: [{"attributes": {...}, "geometry": {"paths": [[[x,y],...],...]}}] -> (km, attributes) or None."""
    best = None
    for f in features:
        for path in (f.get("geometry") or {}).get("paths") or []:
            for i in range(len(path) - 1):
                d = _dist_point_seg_km(lat, lon, path[i], path[i + 1])
                if best is None or d < best[0]:
                    best = (d, f.get("attributes") or {})
    return best


def pipe_query(layer, lat, lon, cache=None):
    dlat = PIPE_SEARCH_KM / 110.574
    dlon = PIPE_SEARCH_KM / (111.320 * math.cos(math.radians(lat)))
    q = {"geometry": f"{lon - dlon},{lat - dlat},{lon + dlon},{lat + dlat}", "geometryType": "esriGeometryEnvelope",
         "inSR": "4326", "outSR": "4326", "spatialRel": "esriSpatialRelIntersects", "outFields": "*",
         "returnGeometry": "true", "f": "json"}
    name = f"pipe_{layer}_{lat:.4f}_{lon:.4f}.json"
    raw = _get(f"{NETL}/{layer}/query?" + urllib.parse.urlencode(q), cache, name)
    d = json.loads(raw)
    if "error" in d:
        raise RuntimeError(f"NETL layer {layer}: {d['error']}")
    return d.get("features") or []


def pipeline_ties(lat, lon, cache=None):
    ties = []
    for layer, cls in PIPE_LAYERS.items():
        hit = nearest_line(lat, lon, pipe_query(layer, lat, lon, cache))
        if hit and hit[0] <= PIPE_SEARCH_KM:
            a = hit[1]
            ties.append({"c": cls, "km": round(hit[0], 1),
                         "op": (a.get("opername") or a.get("operator") or None),
                         "nm": (a.get("pipename") or a.get("typepipe") or None)})
    return ties


# ── features ────────────────────────────────────────────────────────────────
UNIT_ORDER = (
    "VACUUM DISTILLATION", "CAT CRACKING: FRESH FEED", "CAT CRACKING: RECYCLED FEED", "CAT HYDROCRACKING, DISTILLATE",
    "CAT HYDROCRACKING, GAS OIL", "CAT HYDROCRACKING, RESIDUAL", "THERM CRACKING, DELAYED COKING",
    "THERM CRACKING, FLUID COKING", "THERM CRACKING, VISBREAKING", "THERM CRACKING, OTHER (INCLDNG GAS OIL)",
    "CAT REFORMING: HIGH PRESSURE", "CAT REFORMING: LOW PRESSURE", "FUELS SOLVENT DEASPHALTING",
)


def build_feature(rec, loc, ties):
    ad = rec["ad"]
    operable_cd = ad.get(("TOTAL OPERABLE CAPACITY", "cd"))
    operable_sd = ad.get(("TOTAL OPERABLE CAPACITY", "sd"))
    operating_cd = ad.get(("OPERATING CAPACITY", "cd"))
    idle_cd = ad.get(("IDLE CAPACITY", "cd"))
    units = []
    for p in UNIT_ORDER + tuple(sorted(set(rec["units"]) - set(UNIT_ORDER))):
        u = rec["units"].get(p)
        if u and (u.get("cd") or u.get("sd")):
            units.append([p, u.get("cd"), u.get("sd")])
    prod = [[p, q] for p, q in sorted(rec["prod"].items()) if q]
    props = {
        "co": rec["company"], "corp": rec["corp"], "site": rec["site"], "st": STATE_ABBR.get(rec["state"], rec["state"]),
        "padd": rec["padd"], "rd": rec["district"],
        "k": refinery_kind(rec["units"], ad), "cc": cap_class(operable_cd, operating_cd, idle_cd, operable_sd),
        "cd": operable_cd, "sd": operable_sd, "oc": operating_cd, "ic": idle_cd,
        "ocsd": ad.get(("OPERATING CAPACITY", "sd")), "nsd": ad.get(("TOTAL OPER CAP (PROJECTED, NEXT YEAR)", "sd")),
        "u": units, "p": prod, "pipes": ties,
        "ls": loc["src"], "lr": loc["ref"], "lp": loc["precision"],
    }
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(loc["lon"], 6), round(loc["lat"], 6)]},
            "properties": {k: v for k, v in props.items() if v not in (None, "", [])}}


def report_year(period):
    """The workbook PERIOD column is the two-digit report year ('26' = as of January 1, 2026)."""
    m = re.fullmatch(r"\d{2}", (period or "").strip())
    return 2000 + int(m.group(0)) if m else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--year", type=int, default=26, help="two-digit refcap report year (26 = as of Jan 1 2026)")
    ap.add_argument("--no-pipes", action="store_true")
    ap.add_argument("--allow-shrink", metavar="REASON")
    args = ap.parse_args(argv)

    import openpyxl
    wb_bytes = _get(REFCAP_URL.format(yy=f"{args.year:02d}"), args.cache, f"refcap{args.year:02d}.xlsx")
    wb = openpyxl.load_workbook(io.BytesIO(wb_bytes), read_only=True)
    rows = list(wb.worksheets[0].iter_rows(values_only=True))
    if [str(c) for c in rows[0][:11]] != ["CORPORATION", "SURVEY", "PERIOD", "COMPANY_NAME", "RDIST_LABEL", "STATE_NAME",
                                         "SITE", "PADD", "PRODUCT", "SUPPLY", "QUANTITY"]:
        raise SystemExit(f"refcap header changed: {rows[0]}")
    refs = parse_refcap(rows[1:])

    atlas_raw = _get(ATLAS_URL + "?" + urllib.parse.urlencode({"where": "1=1", "outFields": "*", "f": "json",
                                                               "resultRecordCount": 2000}), args.cache, "atlas.json")
    atlas = [f["attributes"] for f in json.loads(atlas_raw)["features"]]
    placed, not_placed = join_locations(refs, atlas)

    feats = []
    for key, rec in sorted(refs.items()):
        if key not in placed:
            continue
        loc = placed[key]
        ties = [] if args.no_pipes else pipeline_ties(loc["lat"], loc["lon"], args.cache)
        feats.append(build_feature(rec, loc, ties))
    if len(feats) > MAX_FEATURES:
        raise SystemExit(f"{len(feats)} features exceed MAX_FEATURES {MAX_FEATURES}")

    yr = report_year(next(iter(refs.values()))["period"])
    from collections import Counter
    doc = {
        "type": "FeatureCollection",
        "_doc": ("US petroleum refineries (scripts/refineries_build.py). Keys: co company, corp parent corporation, site, st state, "
                 "padd PADD, rd refining district, k kind (conversion|simple|downstream, from published unit capacities), cc capacity class, "
                 "cd/sd atmospheric crude distillation operable capacity (barrels per calendar day / per stream day), oc/ocsd "
                 "operating capacity, ic idle capacity, nsd projected next-year operable (b/sd), u downstream charge capacity "
                 "[process, b/cd, b/sd], p production capacity [product, value as EIA publishes it], pipes nearest EIA pipeline "
                 "line per class within 25 km [c class, km, op operator, nm line name], ls/lr/lp location source/record/precision."),
        "meta": {
            "as_of": f"January 1, {yr}" if yr else None,
            "year": yr,
            "report": f"EIA Refinery Capacity Report {yr} (Form EIA-820)" if yr else "EIA Refinery Capacity Report",
            "report_url": REFCAP_PAGE,
            "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "counts": {"refineries_in_report": len(refs), "placed": len(feats), "not_placed": len(not_placed),
                       "by_kind": dict(Counter(f["properties"]["k"] for f in feats)),
                       "by_location_source": dict(Counter(f["properties"]["ls"] for f in feats)),
                       "operable_bpcd_placed": round(sum(f["properties"].get("cd") or 0 for f in feats))},
            "not_placed": not_placed,
            "pipe_search_km": PIPE_SEARCH_KM,
        },
        "features": feats,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".candidate"
    with open(tmp, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    m = publish_build(doc, tmp, args)
    print(json.dumps({"version": m["version"], "guard": m["guard"]["verdict"], **doc["meta"]}, indent=1))
    return 0


DATASET_ID = "refineries"
OUT_REL = "client/public/refineries/refineries.json"


def manifest_inputs(doc):
    """What the dataset manifest (scripts/dataset_manifest.py) records, read only from the written file."""
    meta = doc.get("meta") or {}
    yr = meta.get("year")
    by_loc = (meta.get("counts") or {}).get("by_location_source") or {}
    sources = [
        {"id": "eia820", "name": "EIA Refinery Capacity Report (Form EIA-820)", "url": REFCAP_PAGE,
         "as_of": f"{yr}-01-01" if yr else None, "licence": "US government public domain (EIA)",
         "commercial_use": True, "share_alike": False, "feature_count": len(doc.get("features") or []),
         "max_age_h": 13140, "max_age_note": "published once a year (capacity as of 1 January); stale once a newer edition should exist (18 months)"},
        {"id": "eia_atlas", "name": "EIA U.S. Energy Atlas petroleum refineries layer (locations, 2021 edition)",
         "as_of": "2021-01-01", "licence": "US government public domain (EIA)", "commercial_use": True, "share_alike": False,
         "feature_count": by_loc.get("eia_atlas", 0), "max_age_h": 24 * 365 * 10,
         "max_age_note": "locations only; the 2021 edition is the newest EIA point layer readable without a token, checked against imagery"},
        {"id": "epa_ghgrp", "name": "EPA Greenhouse Gas Reporting Program facility locations", "as_of": "2023-12-31",
         "licence": "US government public domain (EPA)", "commercial_use": True, "share_alike": False,
         "feature_count": by_loc.get("epa_ghgrp", 0), "max_age_h": 24 * 365 * 10,
         "max_age_note": "locations only, for refineries the atlas lacks or misplaces"},
        {"id": "eia_pipelines", "name": "EIA pipeline layers via DOE NETL (nearest-line distances)", "as_of": meta.get("built", "")[:10] or None,
         "licence": "US government public domain (EIA)", "commercial_use": True, "share_alike": False, "feature_count": 0},
    ]
    return {"sources": sources, "licence": "US government public domain (EIA, EPA)",
            "attribution": "U.S. Energy Information Administration; U.S. EPA GHGRP",
            "feature_count": len(doc.get("features") or []),
            "coverage": {f"by_location_source.{k}": v for k, v in by_loc.items()}}


def publish_build(doc, tmp, args):
    """Hand the written candidate to the dataset manifest's shrink guard (scripts/dataset_manifest.py)."""
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=dm.utc_now_iso(),
                              builder_script="scripts/refineries_build.py", reject_dir=args.cache or None,
                              override_reason=args.allow_shrink, **manifest_inputs(doc))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); the served file is unchanged; "
                         f"candidate kept in {m['rejected_candidate_dir']}. A real upstream shrink: re-run with "
                         "--allow-shrink \"<what happened upstream>\".")
    return m


if __name__ == "__main__":
    sys.exit(main())
