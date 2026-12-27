#!/usr/bin/env python3
"""
Wind turbines: vector-tile layer builder (RAW reference geography, no
predictive claim). Every individual utility-scale wind turbine in the United
States, as the U.S. Wind Turbine Database (USWTDB) publishes it.

SOURCE: U.S. Wind Turbine Database (USGS Energy Resources Program, Lawrence
Berkeley National Laboratory, American Clean Power Association), the public
PostgREST API https://energy.usgs.gov/api/uswtdb/v1/turbines (whole table in
one GET, ~78k rows). The data release version is read from the metadata link
on https://energy.usgs.gov/uswtdb/data/ (e.g. uswtdb_V9_1_20260928.xml ->
"V9.1", 2026-09-28) and carried in the meta file. Licence: USGS data release,
US government work in the public domain; the metadata's use constraint is
"None" (read 2026-12-16; datacore/LICENSING_AUDIT.md). Suggested citation is
carried on every card.

OUTPUT: client/public/tiles/wind_turbines.pmtiles (one source-layer
"wind_turbines") + client/public/tiles/wind_turbines.meta.json (counts,
release, data age; read by the layer's status line). Low zooms are THINNED by
tippecanoe's rate-based point dropping (every turbine is present from
BASE_ZOOM; below it roughly 1 in DROP_RATE per zoom step survives), so the
national view draws a representative sample, never 78k symbols.

PER TURBINE (short keys, nothing derived beyond the decode tables below):
  id case_id · n project name · y year online · mf/md manufacturer/model ·
  kw rated capacity (kW) · hh hub height · rd rotor diameter · th total height
  (metres, as published; the client converts for display) · st/co state/county
  · ca/cl USWTDB attribute/location confidence 1..3 · im image date (ISO) · is
  image source · rf retrofit (1) · ry retrofit year · of offshore (1) · pn
  turbines in project · pc project capacity (MW) · eia EIA plant id · faa FAA
  obstruction number · k drawn kind · c capacity class.

KIND (symbol): "unconfirmed" (checked first) when the
location confidence t_conf_loc < 3 (USWTDB: 1 = nothing on the image / never
built / removed / needs newer imagery, 2 = developed pad or parts on the
ground) — the turbine may not stand at that point and the card says so;
then "offshore" when t_offshore == 1; otherwise "onshore". CAPACITY CLASS (colour): from t_cap only.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from datetime import date, datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_TILES = os.path.join(ROOT, "client", "public", "tiles", "wind_turbines.pmtiles")
OUT_META = os.path.join(ROOT, "client", "public", "tiles", "wind_turbines.meta.json")
API = "https://energy.usgs.gov/api/uswtdb/v1/turbines"
DATA_PAGE = "https://energy.usgs.gov/uswtdb/data/"
USER_AGENT = "voltradeai-reference-geography/1.0 (wind turbines layer build)"
DATASET_ID = "wind_turbines"
OUT_RELS = ["client/public/tiles/wind_turbines.meta.json", "client/public/tiles/wind_turbines.pmtiles"]  # meta first: the manifest test reads artifacts[0]

MAX_FEATURES = 120000   # declared cap (RENDERING & MOTION LAW IV); the build refuses more
MIN_ZOOM, MAX_ZOOM, BASE_ZOOM, DROP_RATE = 2, 12, 10, 2.2
KINDS = ("onshore", "offshore", "unconfirmed")
CAP_CLASSES = ("lt1", "1to2", "2to3", "3to4", "4to6", "ge6", "unk")
CITATION = ("Hoen, B.D., Diffendorfer, J.E., Rand, J.T., Kramer, L.A., Garrity, C.P., and Hunt, H.E., 2018, "
            "United States Wind Turbine Database: U.S. Geological Survey, American Clean Power Association, and "
            "Lawrence Berkeley National Laboratory data release, https://doi.org/10.5066/F7TX3DN0")


def get(url, timeout=300, accept="application/json"):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def cached(cache_dir, name, fn):
    path = os.path.join(cache_dir, name) if cache_dir else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    data = fn()
    if path:
        with open(path, "wb") as f:
            f.write(data)
    return data


def release_from_page(html):
    """The data release named by the metadata link on the USWTDB data page: ("V9.1", "2026-09-28") or (None, None)."""
    m = re.search(r"uswtdb_V(\d+)_(\d+)_(\d{8})\.xml", html or "")
    if not m:
        return None, None
    d = m.group(3)
    return f"V{m.group(1)}.{m.group(2)}", f"{d[:4]}-{d[4:6]}-{d[6:]}"


def num(v):
    """A published number, or None for missing (null, blank, or USWTDB's -9999 sentinel)."""
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x or x <= -9999 or x < 0:
        return None
    return int(x) if x == int(x) else round(x, 2)


def iso_date(v):
    """USWTDB "M/D/YYYY" (or ISO) image date -> "YYYY-MM-DD"; None when absent or unreadable."""
    s = str(v or "").strip()
    if not s:
        return None
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m:
        return f"{m.group(3)}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", s)
    return m.group(0) if m else None


def cap_class(kw):
    if kw is None:
        return "unk"
    if kw < 1000:
        return "lt1"
    if kw < 2000:
        return "1to2"
    if kw < 3000:
        return "2to3"
    if kw < 4000:
        return "3to4"
    if kw < 6000:
        return "4to6"
    return "ge6"


def kind(row):
    cl = num(row.get("t_conf_loc"))
    if cl is not None and cl < 3:
        return "unconfirmed"   # position honesty first: an offshore turbine not seen standing is drawn hollow too
    if num(row.get("t_offshore")) == 1:
        return "offshore"
    return "onshore"


def text(v):
    s = str(v).strip() if v is not None else ""
    return s if s and s not in ("missing", "-9999") else None


def record(row):
    """One API row -> a GeoJSON feature with the kept short-key properties, or None (bad position)."""
    lon, lat = num_signed(row.get("xlong")), num_signed(row.get("ylat"))
    if lon is None or lat is None or not (-180 <= lon <= 180 and -90 <= lat <= 90) or (lon == 0 and lat == 0):
        return None
    kw = num(row.get("t_cap"))
    p = {
        "id": row.get("case_id"), "n": text(row.get("p_name")), "y": num(row.get("p_year")),
        "mf": text(row.get("t_manu")), "md": text(row.get("t_model")), "kw": kw,
        "hh": num(row.get("t_hh")), "rd": num(row.get("t_rd")), "th": num(row.get("t_ttlh")),
        # USWTDB writes "NA" (not applicable) for turbines in federal offshore waters: no state, not a state code
        "st": None if text(row.get("t_state")) == "NA" else text(row.get("t_state")),
        "co": None if text(row.get("t_county")) == "NA" else text(row.get("t_county")),
        "ca": num(row.get("t_conf_atr")), "cl": num(row.get("t_conf_loc")),
        "im": iso_date(row.get("t_img_date")), "is": text(row.get("t_img_src")),
        "rf": 1 if num(row.get("t_retrofit")) == 1 else None, "ry": num(row.get("t_retro_yr")),
        "of": 1 if num(row.get("t_offshore")) == 1 else None,
        "pn": num(row.get("p_tnum")), "pc": num(row.get("p_cap")), "eia": num(row.get("eia_id")),
        "faa": text(row.get("faa_ors")), "k": kind(row), "c": cap_class(kw),
    }
    p = {k: v for k, v in p.items() if v is not None}
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]}, "properties": p}


def num_signed(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x or x <= -9999 else x


def summarize(feats):
    by_kind = {k: 0 for k in KINDS}
    by_cap = {c: 0 for c in CAP_CLASSES}
    by_loc = {"1": 0, "2": 0, "3": 0, "none": 0}
    states, years, kw_total = set(), [], 0
    for f in feats:
        p = f["properties"]
        by_kind[p["k"]] += 1
        by_cap[p["c"]] += 1
        by_loc[str(p["cl"]) if p.get("cl") in (1, 2, 3) else "none"] += 1
        if p.get("st"):
            states.add(p["st"])
        if p.get("y"):
            years.append(p["y"])
        kw_total += p.get("kw") or 0
    return {"count": len(feats), "by_kind": by_kind, "by_capacity_class": by_cap, "by_location_confidence": by_loc,
            "states": len(states), "year_min": min(years) if years else None, "year_max": max(years) if years else None,
            "rated_capacity_mw": round(kw_total / 1000)}


def manifest_inputs(meta):
    s = meta.get("summary") or {}
    coverage = {f"by_kind.{k}": v for k, v in (s.get("by_kind") or {}).items()}
    coverage["states"] = s.get("states") or 0
    coverage["rated_capacity_mw"] = s.get("rated_capacity_mw") or 0
    sources = [{"id": "uswtdb", "name": f"U.S. Wind Turbine Database {meta.get('release') or ''}".strip(), "url": API,
                "as_of": meta.get("as_of"), "licence": "USGS data release, US government work (public domain); use constraint None",
                "commercial_use": True, "share_alike": False, "feature_count": int(s.get("count") or 0)}]
    return {"sources": sources, "licence": "US public domain (USGS / LBNL / ACP data release)",
            "attribution": meta.get("attribution"), "feature_count": int(s.get("count") or 0), "coverage": coverage}


def publish_build(meta, tmp_tiles, tmp_meta, args):
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_RELS[0], tmp_meta), (OUT_RELS[1], tmp_tiles)], built_at=dm.utc_now_iso(),
                              builder_script="scripts/wind_turbines_build.py", reject_dir=args.cache or None,
                              override_reason=args.allow_shrink, **manifest_inputs(meta))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); the served files are unchanged; "
                         f"candidates kept in {m['rejected_candidate_dir']}. A real upstream shrink: re-run with "
                         "--allow-shrink \"<what happened upstream>\".")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory to keep the raw API reply and data page between runs")
    ap.add_argument("--allow-shrink", metavar="REASON",
                    help="publish past the shrink guard: one sentence saying what happened upstream (recorded)")
    args = ap.parse_args(argv)
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    rows = json.loads(cached(args.cache, "uswtdb_turbines.json", lambda: get(API)))
    page = cached(args.cache, "uswtdb_data_page.html", lambda: get(DATA_PAGE, 60, "text/html")).decode("utf-8", "replace")
    release, release_date = release_from_page(page)
    feats, dropped = [], 0
    for r in rows:
        f = record(r)
        if f is None:
            dropped += 1
        else:
            feats.append(f)
    if len(feats) > MAX_FEATURES:
        raise SystemExit(f"{len(feats)} turbines exceed the declared cap {MAX_FEATURES}")
    if len(feats) < 1000:
        raise SystemExit(f"only {len(feats)} turbines decoded: refusing to publish a broken read")
    tmp_dir = args.cache or "/tmp"
    seq = os.path.join(tmp_dir, "wind_turbines.geojsonseq")
    with open(seq, "w") as f:
        for ft in feats:
            f.write(json.dumps(ft, separators=(",", ":"), ensure_ascii=False) + "\n")
    tmp_tiles, tmp_meta = OUT_TILES[:-len(".pmtiles")] + ".candidate.pmtiles", OUT_META + ".candidate"
    attribution = "U.S. Wind Turbine Database (USGS, LBNL, ACP), public domain"
    subprocess.run(["tippecanoe", "-o", tmp_tiles, "-l", "wind_turbines", f"-Z{MIN_ZOOM}", f"-z{MAX_ZOOM}",
                    f"-B{BASE_ZOOM}", f"-r{DROP_RATE}", "--drop-densest-as-needed", "--maximum-tile-bytes=500000",
                    "--force", "--quiet", "-n", "Wind turbines (USWTDB)", "-A", attribution, seq], check=True)
    cache_file = os.path.join(args.cache, "uswtdb_turbines.json") if args.cache else None
    as_of = (datetime.fromtimestamp(os.path.getmtime(cache_file), tz=timezone.utc).date().isoformat()
             if cache_file and os.path.exists(cache_file) else date.today().isoformat())
    meta = {
        "built": date.today().isoformat(), "as_of": as_of, "release": release, "release_date": release_date,
        "api": API, "attribution": attribution, "citation": CITATION,
        "kind_order": list(KINDS), "capacity_class_order": list(CAP_CLASSES),
        "zoom": {"min": MIN_ZOOM, "max": MAX_ZOOM, "all_from": BASE_ZOOM, "drop_rate": DROP_RATE},
        "max_features": MAX_FEATURES, "rows_read": len(rows), "rows_dropped_bad_position": dropped,
        "summary": summarize(feats), "tiles_bytes": os.path.getsize(tmp_tiles),
    }
    with open(tmp_meta, "w") as f:
        json.dump(meta, f, indent=1)
    publish_build(meta, tmp_tiles, tmp_meta, args)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
