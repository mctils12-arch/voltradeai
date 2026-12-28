#!/usr/bin/env python3
"""
Oil and gas wells: tileset builder (tileset contract v1.1, research/tileset_contract.md).
RAW reference geography, no predictive claim. Owner 2026-12-07: "add oil rigs and
pipe lines and the info on them". Map Master Prompt Part 4 (Agent C): wells from
regulators' open data, drawn by STATUS from the source's own status field.

OUTPUT: <out>/spec.json + <out>/wells.geojsonl (never the repo). scripts/tileset_bake.py
validates and bakes them; `--publish <baked>.pmtiles` then writes the served pair
client/public/tiles/wells.pmtiles + wells.meta.json (about 16 MB, the way the towers and
dams tilesets are served, so no bucket keys are needed).

SOURCES (licences read at the source 2026-12-08):
  boem   BOEM Data Center, Borehole raw data (US Outer Continental Shelf: Gulf, Pacific,
         Alaska, Atlantic), https://www.data.boem.gov/Well/Files/BoreholeRawData.zip.
         BOEM: "Information presented on this website is considered public information
         and may be distributed or copied." Coordinates as published: NAD27 in the Gulf,
         NAD83 elsewhere (BOEM's note), not shifted (tens of metres in the Gulf).
  sodir  Norwegian Offshore Directorate FactMaps, wellbores (layer 5000), NLOD 2.0:
         "The licensee may copy, use and distribute the information, including for
         commercial purposes, provided the source is acknowledged." Positions asked in
         WGS84 (outSR=4326, the server's own datum transform).
  nsta   North Sea Transition Authority, UKCS offshore wellbore top holes (WGS84),
         NSTA Open User Licence: "You are free to ... exploit the Information commercially
         and non-commercially"; attribution "Contains information provided by the OGA"
         (the NSTA was the OGA).
         BOEM also serves the same wells from its map service (--boem gis, MMC_Layers layer 1):
         fewer fields (no operator name, lease, status date or drilled depth; the operator is a
         BOEM company number) but BOEM has converted the positions to WGS84. Used when the
         register's zip cannot be read; the edition of 2026-12-27 is built this way.
  NOT used: Global Energy Monitor (the download form's non-commercial promise, pending the
  owner: research/wishlist.md); paid well databases (Enverus, S&P/IHS, Rystad).

STATUS, from the source's own field only (classes = client/src/lib/assetStatus.ts):
  BOEM BOREHOLE_STAT_CD (data.boem.gov "Field Values for Boreholes"):
    COM Borehole Completed -> completed; DRL Drilling Active -> construction;
    APD Application for Permit to Drill, AST Approved Sidetrack -> proposed;
    DSI Drilling Suspended, TA Temporarily Abandoned -> shut_in; PA Permanently Abandoned -> abandoned;
    ST Borehole Side Tracked, BP Bypass, CT Core Test Well, VCW Volume Chamber Well -> unknown;
    CNL (cancelled after approval: never drilled) -> left out, counted.
  Sodir wlbStatus: PRODUCING, INJECTING, PRODUCING/INJECTING, ONLINE/OPERATIONAL -> operating;
    DRILLING, PREDRILLED -> construction; SUSPENDED, CLOSED -> shut_in; P&A, PLUGGED, JUNKED ->
    abandoned; WILL NEVER BE DRILLED -> left out, counted; anything else (RE-CLASS TO DEV/TEST,
    BLOWOUT, none) -> unknown.
  NSTA WELLOPSTAT: Constructed -> completed; Constructing -> construction; Suspended -> shut_in;
    Decomissioned (sic) -> abandoned; anything else -> unknown.
  `completed` is a wells-only seventh class (lead's ruling 2026-12-08): the register says the
  well was drilled and finished, not that it produces. `operating` is used only where the
  register itself states production or injection (Sodir). The card always shows the source's
  own words (`code`).

KIND (symbol), from the source's own purpose field: exploration (BOEM E; Sodir WILDCAT,
APPRAISAL, EXPLORATION; NSTA Exploration, Appraisal), development (BOEM D; Sodir PRODUCTION,
DEVELOPMENT; NSTA Development), injection (Sodir/NSTA INJECTION), other (relief, core/strat
test, observation, shallow gas, soil drilling, ...), unstated.

LOD (deterministic, by status; declared in the spec): proposed + construction from z0 (a few
dozen: wells being drilled or permitted now), operating + shut_in from z6, abandoned + unknown
from z8; maxzoom 10.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import date, datetime, timezone

USER_AGENT = "voltradeai-reference-geography/1.0 (wells layer build)"
BOEM_URL = "https://www.data.boem.gov/Well/Files/BoreholeRawData.zip"
BOEM_PAGE = "https://www.data.boem.gov/Well/Borehole/Default.aspx"
BOEM_GIS_URL = "https://gis.boem.gov/arcgis/rest/services/BOEM_BSEE/MMC_Layers/MapServer/1"
SODIR_URL = "https://factmaps.sodir.no/api/rest/services/DataService/Data/FeatureServer/5000"
NSTA_URL = ("https://services-eu1.arcgis.com/OZMfUznmLTnWccBc/arcgis/rest/services/"
            "UKCS_offshore_wellbore_top_holes_(WGS84)/FeatureServer/0")
FT_TO_M = 0.3048
MAX_FEATURES = 200000      # mirrored by WELL_MAX_FEATURES in client/src/lib/wells.ts
MAXZOOM = 10

STATUSES = ("operating", "completed", "construction", "proposed", "shut_in", "abandoned", "unknown")  # = WELL_STATUS_ORDER, client/src/lib/assetStatus.ts
KINDS = ("exploration", "development", "injection", "other", "unstated")
GATE = {"proposed": 0, "construction": 0, "operating": 6, "completed": 6, "shut_in": 6, "abandoned": 8, "unknown": 8}

BOEM_STATUS = {"COM": "completed", "DRL": "construction", "APD": "proposed", "AST": "proposed",
               "DSI": "shut_in", "TA": "shut_in", "PA": "abandoned",
               "ST": "unknown", "BP": "unknown", "CT": "unknown", "VCW": "unknown"}
BOEM_STATUS_WORDS = {"APD": "Application for permit to drill", "AST": "Approved sidetrack", "BP": "Bypass",
                     "CNL": "Cancelled", "COM": "Borehole completed", "CT": "Core test well", "DRL": "Drilling active",
                     "DSI": "Drilling suspended", "PA": "Permanently abandoned", "ST": "Borehole side tracked",
                     "TA": "Temporarily abandoned", "VCW": "Volume chamber well"}
BOEM_DROP = {"CNL"}
BOEM_TYPE = {"E": "exploration", "D": "development", "R": "other", "C": "other", "S": "other", "N": "other", "O": "other"}
BOEM_TYPE_WORDS = {"C": "Core test", "D": "Development", "E": "Exploratory", "N": "Non-operation", "O": "Other",
                   "R": "Relief", "S": "Strat test"}
BOEM_REGION = {"G": "Gulf of America", "P": "Pacific", "A": "Atlantic", "Y": "Alaska"}

SODIR_STATUS = {"PRODUCING": "operating", "INJECTING": "operating", "PRODUCING/INJECTING": "operating",
                "ONLINE/OPERATIONAL": "operating", "DRILLING": "construction", "PREDRILLED": "construction",
                "SUSPENDED": "shut_in", "CLOSED": "shut_in", "P&A": "abandoned", "PLUGGED": "abandoned",
                "JUNKED": "abandoned"}
SODIR_DROP = {"WILL NEVER BE DRILLED"}
SODIR_KIND = {"WILDCAT": "exploration", "APPRAISAL": "exploration", "EXPLORATION": "exploration",
              "PRODUCTION": "development", "DEVELOPMENT": "development", "INJECTION": "injection"}

NSTA_STATUS = {"CONSTRUCTED": "completed", "CONSTRUCTING": "construction", "SUSPENDED": "shut_in",
               "DECOMISSIONED": "abandoned", "DECOMMISSIONED": "abandoned"}
NSTA_KIND = {"EXPLORATION": "exploration", "APPRAISAL": "exploration", "DEVELOPMENT": "development",
             "INJECTION": "injection"}

SOURCES = {
    "boem": {"name": "BOEM, wells on the US Outer Continental Shelf", "url": BOEM_URL,
             "licence": "US government information, public", "licence_url": "https://www.data.boem.gov/Main/Disclaimer.aspx",
             "licence_clause": "Information presented on this website is considered public information and may be "
                               "distributed or copied.", "commercial_use": True, "share_alike": False},
    "sodir": {"name": "Norwegian Offshore Directorate FactMaps, wellbores", "url": SODIR_URL,
              "licence": "Norwegian licence for Open Government data (NLOD 2.0)", "licence_url": "https://data.norge.no/nlod/en/2.0",
              "licence_clause": "The licensee may copy, use and distribute the information, including for commercial "
                                "purposes, provided the source is acknowledged.", "commercial_use": True, "share_alike": False},
    "nsta": {"name": "North Sea Transition Authority, UKCS offshore wellbore top holes (WGS84)", "url": NSTA_URL,
             "licence": "NSTA Open User Licence", "licence_url": "https://www.nstauthority.co.uk/footer/access-to-information/",
             "licence_clause": "You are free to: copy, publish, distribute and transmit the Information; adapt the "
                               "Information; exploit the Information commercially and non-commercially. Attribution: "
                               "\"Contains information provided by the OGA.\"", "commercial_use": True, "share_alike": False},
}
ATTRIBUTION = ("BOEM Data Center (public information); Norwegian Offshore Directorate (NLOD 2.0); "
               "Contains information provided by the OGA (North Sea Transition Authority)")

FIELDS = {
    "status": {"type": "string", "enum": list(STATUSES), "required": True, "note": "decoded from the source's own status (module docstring)"},
    "code": {"type": "string", "required": True, "note": "the source's own status, in its words"},
    "since": {"type": "string", "format": "date", "note": "date the status took effect (BOEM status date)"},
    "kind": {"type": "string", "enum": list(KINDS), "required": True, "note": "purpose, from the source's own field"},
    "purpose": {"type": "string", "note": "the source's own purpose / type words"},
    "n": {"type": "string", "note": "well or wellbore name"},
    "op": {"type": "string", "note": "operator as the register names it"},
    "spud": {"type": "string", "format": "date", "note": "spud / entry date"},
    "end": {"type": "string", "format": "date", "note": "total depth reached / completion date"},
    "td_m": {"type": "number", "unit": "m", "note": "total measured depth"},
    "tvd_m": {"type": "number", "unit": "m", "note": "true vertical depth"},
    "wd_m": {"type": "number", "unit": "m", "note": "water depth"},
    "fd": {"type": "string", "note": "field"},
    "content": {"type": "string", "note": "what the well found (Sodir content)"},
    "lease": {"type": "string", "note": "lease / licence number"},
    "region": {"type": "string", "note": "region or area"},
    "rig": {"type": "string", "note": "drilling facility as the register names it"},
    "rigtype": {"type": "string", "note": "drilling facility type / fixed-or-mobile, as the register says"},
    "datum": {"type": "string", "enum": ["nad27", "wgs84"], "note": "BOEM only: nad27 = the register's Gulf positions, unshifted; wgs84 = converted by BOEM"},
    "u": {"type": "string", "note": "source page"},
    "sid": {"type": "string", "note": "the source's own id (API well number, Sodir npdid, NSTA well registration no.)"},
}


# ── fetch ───────────────────────────────────────────────────────────────────
def http(url, timeout=300):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def cached(cache_dir, name, fn, binary=False):
    path = os.path.join(cache_dir, name) if cache_dir else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            raw = f.read()
        return raw if binary else json.loads(raw)
    doc = fn()
    if path:
        with open(path, "wb") as f:
            f.write(doc if binary else json.dumps(doc).encode())
    return doc


def fetched_date(cache_dir, name):
    path = os.path.join(cache_dir, name) if cache_dir else None
    if path and os.path.exists(path):
        return datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc).date().isoformat()
    return date.today().isoformat()


def arcgis_all(layer_url, page=2000):
    feats, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"where": "1=1", "outFields": "*", "outSR": 4326, "f": "json",
                                    "resultOffset": offset, "resultRecordCount": page, "orderByFields": "OBJECTID"})
        for attempt in range(5):
            try:
                doc = json.loads(http(f"{layer_url}/query?{q}"))
                if "error" in doc:
                    raise RuntimeError(doc["error"])
                break
            except Exception:  # noqa: BLE001 - retried, then raised below
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"{layer_url} offset {offset} failed")
        got = doc.get("features", [])
        feats += got
        print(f"{layer_url.split('/services/')[-1]}: {len(feats)}", file=sys.stderr, flush=True)
        if not got or (len(got) < page and not doc.get("exceededTransferLimit")):
            break
        offset += len(got)
    return {"features": feats}


# ── decode helpers ──────────────────────────────────────────────────────────
def us_date(v):
    """BOEM M/D/YYYY -> YYYY-MM-DD, or None."""
    try:
        return datetime.strptime((v or "").strip(), "%m/%d/%Y").date().isoformat()
    except ValueError:
        return None


def ms_date(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
        return datetime.fromtimestamp(v / 1000, tz=timezone.utc).date().isoformat()
    return None


def num(v, scale=1.0):
    try:
        x = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    return round(x * scale, 1) if x > 0 else None


def clean(v):
    if v is None:
        return None
    s = " ".join(str(v).split())
    return s or None


def stable_id(source, sid):
    return int(hashlib.sha1(f"{source}:{sid}".encode()).hexdigest()[:13], 16)


# ── records ─────────────────────────────────────────────────────────────────
def boem_records(zip_bytes):
    z = zipfile.ZipFile(io.BytesIO(zip_bytes))
    name = next(n for n in z.namelist() if n.lower().endswith(".txt"))
    rows = csv.DictReader(io.StringIO(z.read(name).decode("latin1")))
    recs, meta = [], {"rows": 0, "dropped_cancelled": 0, "no_position": 0, "codes": {}}
    for r in rows:
        meta["rows"] += 1
        code = (r.get("BOREHOLE_STAT_CD") or "").strip().upper()
        meta["codes"][code] = meta["codes"].get(code, 0) + 1
        if code in BOEM_DROP:
            meta["dropped_cancelled"] += 1
            continue
        try:
            lon, lat = float(r["SURF_LONGITUDE"]), float(r["SURF_LATITUDE"])
        except (TypeError, ValueError, KeyError):
            meta["no_position"] += 1
            continue
        api = (r.get("API_WELL_NUMBER") or "").strip()
        ty = (r.get("WELL_TYPE_CODE") or "").strip().upper()
        nm = " ".join(x for x in (clean(r.get("WELL_NAME")), clean(r.get("WELL_NAME_SUFFIX"))) if x)
        recs.append({
            "source": "boem", "sid": api, "lon": lon, "lat": lat,
            "status": BOEM_STATUS.get(code, "unknown"),
            "code": f"{BOEM_STATUS_WORDS.get(code, code or 'no status code')} (BOEM {code or 'blank'})",
            "since": us_date(r.get("BOREHOLE_STAT_DT")),
            "kind": BOEM_TYPE.get(ty, "unstated"), "purpose": BOEM_TYPE_WORDS.get(ty),
            "n": nm or None, "op": clean(r.get("COMPANY_NAME")), "spud": us_date(r.get("WELL_SPUD_DATE")),
            "end": us_date(r.get("TOTAL_DEPTH_DATE")),
            "td_m": num(r.get("BH_TOTAL_MD"), FT_TO_M), "tvd_m": num(r.get("WELL_BORE_TVD"), FT_TO_M),
            "wd_m": num(r.get("WATER_DEPTH"), FT_TO_M),
            "lease": clean(r.get("SURF_LEASE_NUMBER")), "region": BOEM_REGION.get((r.get("REGION_CODE") or "").strip()),
            "datum": "nad27" if (r.get("REGION_CODE") or "").strip() == "G" else None,
            "u": BOEM_PAGE,
        })
    return recs, meta


def boem_gis_region(lon, lat):
    """The OCS region a point lies in, by the coast it is off (the map service states none)."""
    if lon < -140 or lon > 0:
        return "Alaska"
    if lon < -110:
        return "Pacific"
    return "Gulf of America" if lon < -81.5 and lat < 31 else "Atlantic"


def boem_gis_records(doc):
    """BOEM's map service rows -> the same record shape as boem_records."""
    recs, meta = [], {"rows": 0, "dropped_cancelled": 0, "no_position": 0, "codes": {}}
    for f in doc.get("features", []):
        a, g = f.get("attributes") or {}, f.get("geometry") or {}
        meta["rows"] += 1
        code = (a.get("STATUS") or "").strip().upper()
        meta["codes"][code] = meta["codes"].get(code, 0) + 1
        if code in BOEM_DROP:
            meta["dropped_cancelled"] += 1
            continue
        lon, lat = g.get("x"), g.get("y")
        if not isinstance(lon, (int, float)) or not isinstance(lat, (int, float)) or not (lon or lat):
            meta["no_position"] += 1
            continue
        ty = (a.get("TYPE_CODE") or "").strip().upper()
        co = clean(a.get("OPERATOR"))
        recs.append({
            "source": "boem", "sid": (a.get("API_NUMBER") or "").strip(), "lon": lon, "lat": lat,
            "status": BOEM_STATUS.get(code, "unknown"),
            "code": f"{BOEM_STATUS_WORDS.get(code, code or 'no status code')} (BOEM {code or 'blank'})",
            "kind": BOEM_TYPE.get(ty, "unstated"), "purpose": BOEM_TYPE_WORDS.get(ty),
            "n": clean(a.get("WELL_NAME")), "op": f"BOEM company number {co}" if co else None,
            "spud": us_date(a.get("SPUD_DATE")), "wd_m": num(a.get("DEPTH"), FT_TO_M),
            "region": boem_gis_region(lon, lat), "datum": "wgs84", "u": BOEM_PAGE,
        })
    return recs, meta


def sodir_records(doc):
    recs, meta = [], {"rows": 0, "dropped_never_drilled": 0, "no_position": 0, "codes": {}}
    for f in doc.get("features", []):
        a = f.get("attributes") or {}
        g = f.get("geometry") or {}
        meta["rows"] += 1
        code = (a.get("wlbStatus") or "").strip().upper()
        meta["codes"][code] = meta["codes"].get(code, 0) + 1
        if code in SODIR_DROP:
            meta["dropped_never_drilled"] += 1
            continue
        if not isinstance(g.get("x"), (int, float)) or not isinstance(g.get("y"), (int, float)):
            meta["no_position"] += 1
            continue
        purpose = (a.get("wlbPurpose") or "").strip().upper()
        wtype = (a.get("wlbWellType") or "").strip().upper()
        kind = SODIR_KIND.get(purpose) or SODIR_KIND.get(wtype) or ("other" if purpose else "unstated")
        fixmove = clean(a.get("wlbDrillingFacilityFixedOrMove"))
        ftype = clean(a.get("wlbFacilityTypeDrilling"))
        recs.append({
            "source": "sodir", "sid": str(a.get("wlbNpdidWellbore")), "lon": g["x"], "lat": g["y"],
            "status": SODIR_STATUS.get(code, "unknown"),
            "code": f"{code.title() if code else 'No status'} (Sodir)",
            "kind": kind, "purpose": clean(" / ".join(x for x in (a.get("wlbPurpose"), a.get("wlbWellType")) if x)),
            "n": clean(a.get("wlbWellboreName")), "op": clean(a.get("wlbDrillingOperator")),
            "spud": ms_date(a.get("wlbEntryDate")), "end": ms_date(a.get("wlbCompletionDate")),
            "td_m": num(a.get("wlbTotalDepth")), "tvd_m": num(a.get("wlbFinalVerticalDepth")), "wd_m": num(a.get("wlbWaterDepth")),
            "fd": clean(a.get("wlbField")), "content": clean(a.get("wlbContent")),
            "lease": clean(a.get("wlbProductionLicence")), "region": clean((a.get("wlbMainArea") or "").title()),
            "rig": clean(a.get("wlbDrillingFacility")),
            "rigtype": clean(", ".join(x for x in (ftype, fixmove.lower() if fixmove else None) if x)),
            "u": clean(a.get("wlbFactPageUrl")),
        })
    return recs, meta


def nsta_records(doc):
    recs, meta = [], {"rows": 0, "no_position": 0, "codes": {}}
    for f in doc.get("features", []):
        a = f.get("attributes") or {}
        g = f.get("geometry") or {}
        meta["rows"] += 1
        code = (a.get("WELLOPSTAT") or "").strip().upper()
        meta["codes"][code] = meta["codes"].get(code, 0) + 1
        if not isinstance(g.get("x"), (int, float)) or not isinstance(g.get("y"), (int, float)):
            meta["no_position"] += 1
            continue
        intent = (a.get("CURRWELLIN") or a.get("ORIGINTENT") or "").strip()
        rig, fixmob = clean(a.get("FACILITY")), clean(a.get("FIXMOBILE"))
        if rig and rig.lower() == "no data available":
            rig = None
        recs.append({
            "source": "nsta", "sid": clean(a.get("WELLREGNO")) or str(a.get("OBJECTID")), "lon": g["x"], "lat": g["y"],
            "status": NSTA_STATUS.get(code, "unknown"),
            "code": f"{clean(a.get('WELLOPSTAT')) or 'No status'} (NSTA well operational status)",
            "kind": NSTA_KIND.get(intent.upper(), "other" if intent else "unstated"), "purpose": intent or None,
            "n": clean(a.get("WELLREGNO")), "op": clean(a.get("TDOPERATOR")),
            "spud": ms_date(a.get("SPUDDATE")), "end": ms_date(a.get("COMPLEDATE")),
            "td_m": num(a.get("TDMDDEPM")), "tvd_m": num(a.get("TDTVDSSM")), "wd_m": num(a.get("WATDEP_M")),
            "fd": None if (a.get("TARGETFLD") or "").strip().lower() in ("", "no data available") else clean(a.get("TARGETFLD")),
            "lease": clean(a.get("LICNO")), "region": "UK Continental Shelf",
            "rig": rig, "rigtype": None if (fixmob or "").lower() in ("", "no rig") else fixmob,
            "u": "https://www.nstauthority.co.uk/data-centre/nsta-open-data/",
        })
    return recs, meta


# ── contract output ─────────────────────────────────────────────────────────
def to_feature(r):
    props = {"source": r["source"], "confidence": "source", "zg": GATE[r["status"]]}
    for k in FIELDS:
        v = r.get(k)
        if v is None or v == "":
            continue
        props[k] = v
    return {"type": "Feature", "id": stable_id(r["source"], r["sid"]), "properties": props,
            "geometry": {"type": "Point", "coordinates": [round(r["lon"], 6), round(r["lat"], 6)]}}


# ── the aggregate for z0-z5 (lead's ask 2026-12-08): counts per grid cell, drawn as an aggregate ──
# A cell's point is the CELL CENTRE, not a well. It counts only the wells NOT drawn individually at
# that zoom (gate > zoom), so at every zoom aggregate + individual = every well, nothing twice.
AGG_LEVELS = ((0, 10.0), (2, 5.0), (4, 2.0), (5, 1.0))   # (first zoom it serves, cell size in degrees)
AGG_SOURCE = "registers_agg"
AGG_FIELDS = {
    "point_count": {"type": "integer", "required": True, "note": "wells in this cell not drawn individually at this zoom"},
    "zl": {"type": "integer", "enum": [z for z, _ in AGG_LEVELS], "required": True,
           "note": "the aggregate level: drawn from this zoom up to the next level's zoom"},
    "cell_deg": {"type": "number", "required": True, "note": "cell size in degrees; the point is the cell centre"},
    **{f"c_{s}": {"type": "integer", "note": f"wells with status {s} in the cell"} for s in STATUSES},
}


def level_for_zoom(z):
    """The aggregate level that serves zoom z (z < 6)."""
    return max(zl for zl, _ in AGG_LEVELS if zl <= z)


def aggregate_features(recs):
    """One feature per (level, occupied cell). Counts only wells whose own gate is above every zoom the level serves."""
    out = []
    levels = sorted(AGG_LEVELS)
    for i, (zl, deg) in enumerate(levels):
        last_zoom = (levels[i + 1][0] if i + 1 < len(levels) else 6) - 1
        cells = {}
        for r in recs:
            if GATE[r["status"]] <= last_zoom:      # drawn individually somewhere in this level's zooms
                continue
            ix, iy = int((r["lon"] + 180) // deg), int((r["lat"] + 90) // deg)
            c = cells.setdefault((ix, iy), {s: 0 for s in STATUSES})
            c[r["status"]] += 1
        for (ix, iy), c in sorted(cells.items()):
            lon, lat = -180 + (ix + 0.5) * deg, -90 + (iy + 0.5) * deg
            props = {"source": AGG_SOURCE, "confidence": "derived", "zg": zl, "point_count": sum(c.values()), "zl": zl,
                     "cell_deg": deg, **{f"c_{s}": n for s, n in c.items() if n}}
            out.append({"type": "Feature", "id": stable_id(AGG_SOURCE, f"{zl}:{ix}:{iy}"), "properties": props,
                        "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]}})
    return out


def spec(counts, as_of, retrieved):
    agg_src = {"id": AGG_SOURCE, "name": "Counts per grid cell of the three registers' wells (our aggregate)",
               "url": BOEM_PAGE, "licence": "derived from BOEM (public), Sodir (NLOD 2.0) and NSTA (Open User Licence)",
               "licence_url": "https://data.norge.no/nlod/en/2.0",
               "licence_clause": "Counts of the three sources above, each of which allows commercial use with attribution.",
               "commercial_use": True, "share_alike": False, "as_of": max(as_of.values()), "retrieved": retrieved,
               "feature_count": counts.get(AGG_SOURCE, 0)}
    return {
        "contract": 1, "id": "wells", "title": "Oil and gas wells (offshore registers)", "builder": "scripts/wells_build.py",
        "attribution": ATTRIBUTION,
        "sources": [{"id": k, **v, "as_of": as_of[k], "retrieved": retrieved, "feature_count": counts.get(k, 0)}
                    for k, v in SOURCES.items()] + [agg_src],
        "sublayers": [{
            "id": "wells_agg", "geometry": "point", "minzoom": 0, "maxzoom": 5, "fields": AGG_FIELDS,
            "lod": [{"minzoom": zl, "rule": f"aggregate level zl={zl}: wells counted per {deg:g}-degree cell, the point at the "
                                            f"cell centre (not a well); only wells not drawn individually at these zooms; "
                                            f"the page draws level zl from zoom {zl} to the next level"}
                    for zl, deg in AGG_LEVELS],
            "confidence_rule": "derived: a count of the registers' wells per grid cell (rule in lod)",
            "max_age_h": 24 * 45, "rebuild_every_h": 24 * 30, "shrink": {"max_drop_fraction": 0.05},
        }, {
            "id": "wells", "geometry": "point", "minzoom": 0, "maxzoom": MAXZOOM, "fields": FIELDS,
            "lod": [
                {"minzoom": 0, "rule": "status in (proposed, construction): wells permitted or being drilled now"},
                {"minzoom": 6, "rule": "status in (operating, completed, shut_in)"},
                {"minzoom": 8, "rule": "status in (abandoned, unknown): every remaining well"},
            ],
            "confidence_rule": "source for every well: positions and attributes as the register publishes them "
                               "(BOEM's register gives Gulf positions on NAD27, unshifted; its map service gives them in WGS84)",
            "max_age_h": 24 * 45, "rebuild_every_h": 24 * 30, "shrink": {"max_drop_fraction": 0.05},
        }],
    }


def write_contract(recs, out_dir, as_of):
    os.makedirs(out_dir, exist_ok=True)
    counts, seen = {}, set()
    with open(os.path.join(out_dir, "wells.geojsonl"), "w") as f:
        for r in recs:
            feat = to_feature(r)
            k, base = 1, r["sid"]
            while feat["id"] in seen:          # a register listing one id twice: each row is kept, "#k" in row order
                k += 1
                r = {**r, "sid": f"{base}#{k}"}
                feat = to_feature(r)
            seen.add(feat["id"])
            counts[r["source"]] = counts.get(r["source"], 0) + 1
            f.write(json.dumps(feat, separators=(",", ":"), ensure_ascii=False) + "\n")
    agg = aggregate_features(recs)
    counts[AGG_SOURCE] = len(agg)
    with open(os.path.join(out_dir, "wells_agg.geojsonl"), "w") as f:
        for feat in agg:
            f.write(json.dumps(feat, separators=(",", ":"), ensure_ascii=False) + "\n")
    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(os.path.join(out_dir, "spec.json"), "w") as f:
        json.dump(spec(counts, as_of, retrieved), f, indent=1, ensure_ascii=False)
    return counts


def summarize(recs):
    out = {"count": len(recs), "by_source": {}, "by_status": {s: 0 for s in STATUSES}, "by_kind": {k: 0 for k in KINDS},
           "by_source_status": {}}
    for r in recs:
        out["by_source"][r["source"]] = out["by_source"].get(r["source"], 0) + 1
        out["by_status"][r["status"]] += 1
        out["by_kind"][r["kind"]] += 1
        key = f"{r['source']}:{r['status']}"
        out["by_source_status"][key] = out["by_source_status"].get(key, 0) + 1
    return out


DATASET_ID, BUILDER = "wells", "scripts/wells_build.py"
TILES_REL = "client/public/tiles/wells.pmtiles"
META_REL = "client/public/tiles/wells.meta.json"


def manifest_inputs(meta):
    """The dataset manifest's facts, read from the served meta file."""
    return {"sources": [{k: x[k] for k in ("id", "name", "url", "as_of", "licence", "feature_count")}
                        | {"commercial_use": True, "share_alike": False} for x in meta["sources"]],
            "licence": "US public information; NLOD 2.0; NSTA Open User Licence", "attribution": meta["attribution"],
            "feature_count": meta["summary"]["count"],
            "coverage": {f"by_source.{k}": v for k, v in meta["summary"]["by_source"].items()}}


def publish(archive, out_dir, override_reason=None):
    """A baked archive -> the served pair (wells.pmtiles, wells.meta.json), through the shrink guard."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dataset_manifest as dm
    with open(os.path.join(out_dir, "spec.json")) as f:
        sp = json.load(f)
    with open(os.path.join(out_dir, "build_summary.json")) as f:
        built = json.load(f)
    counts, summary = built["counts"], built["summary"]
    regs = [x for x in sp["sources"] if x["id"] != AGG_SOURCE]
    meta = {
        "built_at": dm.utc_now_iso(), "source_date": min(x["as_of"] for x in regs), "attribution": sp["attribution"],
        "sources": [{k: x[k] for k in ("id", "name", "url", "as_of", "licence", "licence_url", "feature_count")} for x in regs],
        "summary": summary,
        "tileset": {"minzoom": 0, "maxzoom": MAXZOOM,
                    "sublayers": [{"id": "wells_agg", "feature_count": counts[AGG_SOURCE]}, {"id": "wells", "feature_count": summary["count"]}]},
    }
    tiles_tmp, meta_tmp = os.path.join(out_dir, "wells.pmtiles.candidate"), os.path.join(out_dir, "wells.meta.json.candidate")
    shutil.copyfile(archive, tiles_tmp)
    with open(meta_tmp, "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
        f.write("\n")
    m = dm.publish_repo_build(
        DATASET_ID, [(TILES_REL, tiles_tmp), (META_REL, meta_tmp)], built_at=meta["built_at"], builder_script=BUILDER,
        override_reason=override_reason, **manifest_inputs(meta))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']})")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory for the downloaded registers (resumable)")
    ap.add_argument("--out", required=True, help="output directory for spec.json + wells.geojsonl (scratchpad, never the repo)")
    ap.add_argument("--boem", choices=("register", "gis"), default="register", help="BOEM's register zip, or its map service")
    ap.add_argument("--publish", metavar="ARCHIVE", help="serve this baked archive of --out: client/public/tiles/wells.pmtiles + its meta file, and stop")
    ap.add_argument("--allow-shrink", metavar="REASON")
    args = ap.parse_args(argv)
    if args.publish:
        print(json.dumps(publish(args.publish, args.out, args.allow_shrink)["tileset"]))
        return
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    if args.boem == "gis":
        boem_file, (b, bm) = "boem_gis.json", boem_gis_records(cached(args.cache, "boem_gis.json", lambda: arcgis_all(BOEM_GIS_URL)))
    else:
        boem_file, (b, bm) = "boem_borehole.zip", boem_records(cached(args.cache, "boem_borehole.zip", lambda: http(BOEM_URL), binary=True))
    sodir = cached(args.cache, "sodir_wellbores.json", lambda: arcgis_all(SODIR_URL))
    nsta = cached(args.cache, "nsta_tophole.json", lambda: arcgis_all(NSTA_URL))
    s, sm = sodir_records(sodir)
    n, nm = nsta_records(nsta)
    recs = b + s + n
    if len(recs) > MAX_FEATURES:
        raise SystemExit(f"{len(recs)} wells exceed the declared cap {MAX_FEATURES}")
    as_of = {"boem": fetched_date(args.cache, boem_file), "sodir": fetched_date(args.cache, "sodir_wellbores.json"),
             "nsta": fetched_date(args.cache, "nsta_tophole.json")}
    counts = write_contract(recs, args.out, as_of)
    summary = {"written": args.out, "counts": counts, "summary": summarize(recs), "sources": {"boem": bm, "sodir": sm, "nsta": nm}}
    with open(os.path.join(args.out, "build_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
