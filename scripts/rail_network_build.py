#!/usr/bin/env python3
"""
Rail network (track lines): vector-tile layer builder (RAW reference geography,
no predictive claim). Owner 2026-12-16, item 12: "RAIL NETWORK — track lines
(FRA North American Rail Network, public; OSM elsewhere), tied to live trains."

OUTPUT: client/public/tiles/rail_network.pmtiles (one source-layer "rail",
zoom-gated: low zooms carry only the trunk network) + client/public/tiles/
rail_network.meta.json (counts, source, data age; read by the layer's status
line). Same pattern as scripts/pipelines_build.py: a continent of track is
never one GeoJSON drawn at every zoom (research/scale_program.md).

SOURCE (licence read at the source 2026-12-16, datacore/LICENSING_AUDIT.md):
  US DOT BTS National Transportation Atlas Database (NTAD), North American Rail
  Network (NARN) Lines, from the Federal Railroad Administration. ArcGIS
  FeatureServer on services.arcgis.com (BTS's own org, xOi1kZaI0eWDREZv). Its
  own service text: "This NTAD dataset is a work of the United States
  government as defined in 17 U.S.C. § 101 and as such are not protected by
  any U.S. copyrights. This work is available for unrestricted public use."
  Covers the US, Canada and Mexico at 1:24,000 or better within the US.
  Data dictionary: https://doi.org/10.21949/1528950 (the decode tables below
  are copied from it, never extended by guess).
  NOT used: OpenStreetMap railways outside North America (Overpass and
  Geofabrik are unreachable from the build shell; queued, not faked).

CLASSES (NET, the source's own network code):
  M main sub network, I major industrial lead, F rail ferry connection,
  S passing siding over 4000 ft, Y yard tracks, O other track (minor
  industrial leads), X out of service line.
  DROPPED (not track you can run a train on, counted in the meta): A abandoned
  rail line, R abandoned and physically removed, T trail on former rail
  right-of-way.

IMPORTANCE TIER ("tr", from catalogued fields only, rule stated once here):
  3 trunk      NET=M on the 2018 Strategic Rail Corridor Network (STRACNET=S)
               or NET=M with TRACKS >= 2 (multi-track main line)
  2 main       other NET=M (incl. STRACNET connectors) and rail ferries (F)
  1 secondary  NET=I major industrial leads, NET=S passing sidings
  0 minor      NET=Y yards, NET=O other track, NET=X out of service
ZOOM GATES ("zg", applied by tippecanoe's -j filter on $zoom, never a per-
feature "tippecanoe" key — see pipelines_build.py for why):
  trunk z0, main z4, secondary z8, minor z10.

LINE IDENTITY ("ln", for tap-to-trace): the source's first owner mark plus its
subdivision name (or branch name) as published, e.g. "BNSF · TRANSCON" — the
railroads' own name for the line. No subdivision/branch → no "ln" (the trace
lights the tapped segment only and says so).
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_RELS = ("client/public/tiles/rail_network.pmtiles", "client/public/tiles/rail_network.meta.json")
OUT_TILES = os.path.join(ROOT, OUT_RELS[0])
OUT_META = os.path.join(ROOT, OUT_RELS[1])
DATASET_ID = "rail_network"
USER_AGENT = "voltradeai-reference-geography/1.0 (rail network layer build)"
NARN = ("https://services.arcgis.com/xOi1kZaI0eWDREZv/arcgis/rest/services/"
        "NTAD_North_American_Rail_Network_Lines/FeatureServer/0")
NARN_DICTIONARY = "https://doi.org/10.21949/1528950"
FIELDS = ("FRAARCID,COUNTRY,STATEAB,RROWNER1,RROWNER2,RROWNER3," +
          ",".join(f"TRKRGHTS{i}" for i in range(1, 10)) +
          ",DIVISION,SUBDIV,BRANCH,YARDNAME,PASSNGR,STRACNET,TRACKS,NET,MILES,KM")
PAGE = 2000

NET_KEEP = ("M", "I", "F", "S", "Y", "O", "X")
NET_DROP = ("A", "R", "T")
NET_LABEL = {
    "M": "Main sub network", "I": "Major industrial lead", "F": "Rail ferry connection",
    "S": "Passing siding over 4000 ft", "Y": "Yard tracks", "O": "Other track (minor industrial leads)",
    "X": "Out of service line", "A": "Abandoned rail line", "R": "Abandoned line, physically removed",
    "T": "Trail on former rail right-of-way",
}
MINZOOM = {3: 0, 2: 4, 1: 8, 0: 10}
# deepest baked zoom (MapLibre overzooms beyond it); measured in the build log, rail_network.meta.json "tiles_bytes"
MAX_ZOOM = 11
MAX_FEATURES = 320000      # mirrored by RAIL_MAX_FEATURES in client/src/lib/railNetwork.ts
# "#N\\A" is the dictionary's own code for None; NONE / UNKNOWN (Canada) and EN PROCESO ("in process", Mexico) are
# placeholders that state no name (verified 2026-12-16: 1,034 Mexican segments share "EN PROCESO" across unrelated
# lines, so as a line name they would join them in a trace)
NONE_CODES = ("#N\\A", "#N/A", "N/A", "NA", "", "NONE", "UNKNOWN", "EN PROCESO")


def tier(net, stracnet, tracks):
    """Importance tier from the source's own NET / STRACNET / TRACKS fields (module docstring)."""
    if net == "M":
        if stracnet == "S" or (isinstance(tracks, (int, float)) and tracks >= 2):
            return 3
        return 2
    if net == "F":
        return 2
    if net in ("I", "S"):
        return 1
    return 0


def clean(v):
    if v is None:
        return None
    s = str(v).strip()
    return None if s.upper() in NONE_CODES else s


def http(url, timeout=180):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_count():
    q = urllib.parse.urlencode({"where": "1=1", "returnCountOnly": "true", "f": "json"})
    return int(json.loads(http(f"{NARN}/query?{q}"))["count"])


def fetch_page(cache_dir, i):
    path = os.path.join(cache_dir, f"p{i:04d}.json")
    if os.path.exists(path):
        return
    q = urllib.parse.urlencode({"where": "1=1", "outFields": FIELDS, "outSR": 4326, "f": "geojson",
                                "orderByFields": "OBJECTID", "resultOffset": i * PAGE,
                                "resultRecordCount": PAGE, "geometryPrecision": 6})
    for attempt in range(6):
        try:
            doc = json.loads(http(f"{NARN}/query?{q}"))
            if "features" not in doc:
                raise RuntimeError(str(doc)[:200])
            with open(path + ".tmp", "w") as f:
                json.dump(doc, f)
            os.replace(path + ".tmp", path)
            return
        except Exception as e:  # noqa: BLE001 - retried, then raised below
            print(f"[rail] page {i} attempt {attempt}: {e}", file=sys.stderr, flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"NARN page {i} failed after retries")


def fetch_all(cache_dir, resume=False):
    os.makedirs(cache_dir, exist_ok=True)
    if not resume:  # a rebuild reads the service as it is today, never last run's pages
        for old in glob.glob(os.path.join(cache_dir, "p*.json")):
            os.remove(old)
    n = fetch_count()
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda i: fetch_page(cache_dir, i), range(math.ceil(n / PAGE))))
    return n


def line_km(coords):
    km = 0.0
    for (x0, y0), (x1, y1) in zip(coords, coords[1:]):
        p0, p1 = math.radians(y0), math.radians(y1)
        a = math.sin((p1 - p0) / 2) ** 2 + math.cos(p0) * math.cos(p1) * math.sin(math.radians(x1 - x0) / 2) ** 2
        km += 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))
    return km


def record(feat):
    """One NARN feature -> the tile feature's properties + geometry, or None when dropped (and why)."""
    a = feat.get("properties") or {}
    g = feat.get("geometry") or {}
    if g.get("type") != "LineString" or len(g.get("coordinates") or []) < 2:
        return None, "no_geometry"
    net = clean(a.get("NET"))
    if net in NET_DROP:
        return None, f"net_{net}"
    if net not in NET_KEEP:
        return None, "net_unknown"
    owners = [o for o in (clean(a.get(f"RROWNER{i}")) for i in (1, 2, 3)) if o]
    rights = [r for r in (clean(a.get(f"TRKRGHTS{i}")) for i in range(1, 10)) if r]
    tracks = a.get("TRACKS")
    tr = tier(net, clean(a.get("STRACNET")), tracks)
    sub, br = clean(a.get("SUBDIV")), clean(a.get("BRANCH"))
    props = {
        "id": a.get("FRAARCID"),
        "net": net,  # never "n": the shared tap-to-trace reads "n" as a line's NAME (lib/lineTrace.ts describeMeetingLine)
        "tr": tr,
        "zg": MINZOOM[tr],
        "o": ", ".join(owners) or None,
        "r": ", ".join(rights) or None,
        "dv": clean(a.get("DIVISION")),
        "sd": sub,
        "br": br,
        "yd": clean(a.get("YARDNAME")),
        "p": clean(a.get("PASSNGR")),
        "sn": clean(a.get("STRACNET")),
        "tk": tracks if isinstance(tracks, int) else None,
        "km": round(float(a["KM"]), 3) if isinstance(a.get("KM"), (int, float)) else round(line_km(g["coordinates"]), 3),
        "st": clean(a.get("STATEAB")),
        "c": clean(a.get("COUNTRY")),
    }
    name = sub or br
    if owners and name:
        props["ln"] = f"{owners[0]} · {name}"
    props = {k: v for k, v in props.items() if v is not None and v != ""}
    return {"type": "Feature", "properties": props, "geometry": {"type": "LineString", "coordinates": g["coordinates"]}}, None


def zoom_gate_filter():
    gates = sorted(set(MINZOOM.values()))
    return {"*": ["any", *[["all", ["==", "zg", g], [">=", "$zoom", g]] for g in gates]]}


def summarize(recs, dropped, fetched):
    by_net, by_tier, by_country, km_by_tier = {}, {}, {}, {}
    total_km, passenger, stracnet = 0.0, 0, 0
    for r in recs:
        p = r["properties"]
        by_net[p["net"]] = by_net.get(p["net"], 0) + 1
        by_tier[str(p["tr"])] = by_tier.get(str(p["tr"]), 0) + 1
        c = p.get("c", "?")
        by_country[c] = by_country.get(c, 0) + 1
        km = float(p.get("km") or 0)
        total_km += km
        km_by_tier[str(p["tr"])] = km_by_tier.get(str(p["tr"]), 0) + km
        passenger += 1 if p.get("p") else 0
        stracnet += 1 if p.get("sn") else 0
    return {"count": len(recs), "fetched": fetched, "dropped": dropped, "by_net": by_net, "by_tier": by_tier,
            "by_country": by_country, "total_km": round(total_km), "km_by_tier": {k: round(v) for k, v in km_by_tier.items()},
            "with_passenger_service": passenger, "on_stracnet": stracnet}


def manifest_inputs(meta):
    s = meta.get("summary") or {}
    coverage = {"total_km": s.get("total_km") or 0}
    for k, v in (s.get("by_country") or {}).items():
        coverage[f"by_country.{k}"] = v
    for k, v in (s.get("by_tier") or {}).items():
        coverage[f"by_tier.{k}"] = v
    sources = [{"id": "narn", "name": "BTS NTAD North American Rail Network Lines (FRA)", "url": NARN,
                "as_of": (meta.get("as_of") or {}).get("narn"), "licence": "US government work (public domain, 17 U.S.C. § 105)",
                "commercial_use": True, "share_alike": False, "feature_count": s.get("count", 0)}]
    return {"sources": sources, "licence": "US government work (public domain)", "attribution": meta.get("attribution"),
            "feature_count": int(s.get("count") or 0), "coverage": coverage}


def publish_build(meta, tmp_tiles, tmp_meta, args):
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_RELS[0], tmp_tiles), (OUT_RELS[1], tmp_meta)], built_at=dm.utc_now_iso(),
                              builder_script="scripts/rail_network_build.py", reject_dir=args.cache or None,
                              override_reason=args.allow_shrink, **manifest_inputs(meta))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); the served files are unchanged; "
                         f"candidates kept in {m['rejected_candidate_dir']}.")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "rail_network_cache"),
                    help="directory for the fetched NARN pages (scratch, never the repo)")
    ap.add_argument("--resume", action="store_true", help="keep pages already in --cache (default: a fresh fetch)")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--no-fetch", action="store_true", help="build from the pages already in --cache")
    ap.add_argument("--max-zoom", type=int, default=MAX_ZOOM)
    ap.add_argument("--allow-shrink", metavar="REASON")
    args = ap.parse_args(argv)
    fetched_n = None if args.no_fetch else fetch_all(args.cache, args.resume)
    if args.fetch_only:
        return
    recs, dropped, fetched = [], {}, 0
    for p in sorted(glob.glob(os.path.join(args.cache, "p*.json"))):
        with open(p) as f:
            doc = json.load(f)
        for feat in doc.get("features", []):
            fetched += 1
            r, why = record(feat)
            if r is None:
                dropped[why] = dropped.get(why, 0) + 1
            else:
                recs.append(r)
    if fetched_n is not None and fetched != fetched_n:
        raise SystemExit(f"fetched {fetched} features but the service counts {fetched_n}: refusing a partial build")
    if len(recs) > MAX_FEATURES:
        raise SystemExit(f"{len(recs)} lines exceed the declared cap {MAX_FEATURES}")
    seq = os.path.join(args.cache, "rail.geojsonseq")
    with open(seq, "w") as f:
        for r in recs:
            f.write(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n")
    tmp_tiles, tmp_meta = OUT_TILES[:-len(".pmtiles")] + ".candidate.pmtiles", OUT_META + ".candidate"
    attribution = "US DOT BTS NTAD / Federal Railroad Administration, North American Rail Network (public domain)"
    subprocess.run(["tippecanoe", "-o", tmp_tiles, "-l", "rail", "-Z0", f"-z{args.max_zoom}", "--force",
                    "--coalesce-densest-as-needed", "--simplification=6", "--maximum-tile-bytes=1000000",
                    "-j", json.dumps(zoom_gate_filter()), "-n", "Rail network (track lines)", "-A", attribution,
                    seq], check=True)
    today = date.today().isoformat()
    meta = {
        "built": today,
        "as_of": {"narn": today},
        "attribution": attribution,
        "source_edit_note": "BTS states the NARN lines were updated October 19, 2026 from FRA (service description).",
        "net_label": NET_LABEL,
        "zoom": {"trunk": MINZOOM[3], "main": MINZOOM[2], "secondary": MINZOOM[1], "minor": MINZOOM[0], "max": args.max_zoom},
        "summary": summarize(recs, dropped, fetched),
        "sources": {"narn": {"server": NARN, "dictionary": NARN_DICTIONARY}},
        "tiles_bytes": os.path.getsize(tmp_tiles),
    }
    with open(tmp_meta, "w") as f:
        json.dump(meta, f, indent=1)
    publish_build(meta, tmp_tiles, tmp_meta, args)
    print(json.dumps({k: meta[k] for k in ("summary", "tiles_bytes", "zoom")}, indent=1))


if __name__ == "__main__":
    main()
