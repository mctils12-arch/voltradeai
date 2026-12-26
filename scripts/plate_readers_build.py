#!/usr/bin/env python3
"""
License plate readers: vector-tile layer builder (RAW overlay, no predictive
claim). Every automated license plate reader (ALPR: Flock Safety and other
makers) that volunteers have mapped in OpenStreetMap, worldwide. Most are
added through the DeFlock project, whose map reads the same OSM data.

SOURCE: OpenStreetMap through Overpass (© OpenStreetMap contributors, ODbL
1.0): nodes tagged man_made=surveillance + surveillance:type=ALPR, the tags of
the OSM wiki page Tag:surveillance:type=ALPR (read 2026-12-25). DeFlock keeps
its own point and tile files on its CDN; no reuse terms for them were found
(README read 2026-12-25), so they are not used. A removed reader is
re-tagged with a lifecycle prefix (removed:, destroyed:, was:) and so falls
out of the query by itself.

ASKED POLITELY: one request at a time, PAUSE_S apart, the world in BOXES (the
US in narrow ones). A box that keeps failing is cut in four, down to
MAX_SPLITS; a box that still fails stops the build: a hole is never published.
An answer whose OSM data is older than MAX_BASE_AGE_D is refused.

KEPT PER READER (short keys): id OSM node id; mf maker as mapped
(manufacturer, else brand); mk maker class (MAKERS); md model; op operator;
d facing, degrees clockwise from north, when one is mapped (for a mapped view
arc "45-90" of at most half a turn, its middle); ds the arc, or every facing
when several are mapped; ed last edit date (the
node's OSM timestamp). Editor user names are NOT kept, nor any other tag.
Facing is read from `direction`, else `camera:direction`: degrees or compass
points; an unreadable value counts as none and is counted in the meta file.

OUTPUT: client/public/tiles/plate_readers.pmtiles (source-layer
"plate_readers") + plate_readers.meta.json, through the dataset manifest's
shrink guard. Below ALL_FROM_ZOOM the tiles are thinned (about 1 in DROP_RATE
survives each zoom step out); from it every reader is present.
Needs tippecanoe on PATH (`pip install tippecanoe` carries the binary).

    python3 scripts/plate_readers_build.py [--cache DIR] [--registry] [--allow-shrink REASON]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LAYERS_JSON = os.path.join(ROOT, "datacore", "layers.json")
OUT_TILES = os.path.join(ROOT, "client", "public", "tiles", "plate_readers.pmtiles")
OUT_META = os.path.join(ROOT, "client", "public", "tiles", "plate_readers.meta.json")
OUT_RELS = ["client/public/tiles/plate_readers.meta.json", "client/public/tiles/plate_readers.pmtiles"]
DATASET_ID = "plate_readers"
BUILDER = "scripts/plate_readers_build.py"
USER_AGENT = "voltrade-map/1.0"
ATTRIBUTION = "© OpenStreetMap contributors, DeFlock (ODbL)"

OVERPASS_MIRRORS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
FILTER = '["man_made"="surveillance"]["surveillance:type"="ALPR"]'
US_LONS = (-125.0, -119.0, -112.0, -100.0, -94.0, -88.0, -84.5, -81.0, -77.0, -66.0)
US_LATS = (24.0, 33.0, 37.0, 50.0)
# (south, west, north, east). The conterminous US first, then the rest of the world around it; a
# node on a shared edge comes back twice and is kept once, by id.
BOXES = ([(s, w, n, e) for s, n in zip(US_LATS, US_LATS[1:]) for w, e in zip(US_LONS, US_LONS[1:])]
         + [(-90.0, -180.0, 24.0, -30.0), (24.0, -180.0, 50.0, -125.0), (24.0, -66.0, 50.0, -30.0),
            (50.0, -180.0, 90.0, -30.0), (-90.0, -30.0, 35.0, 60.0), (35.0, -30.0, 48.0, 60.0),
            (48.0, -30.0, 53.0, 60.0), (53.0, -30.0, 90.0, 60.0), (-90.0, 60.0, 90.0, 180.0)])
PAUSE_S = 4
TRIES = 3
RETRY_WAIT_S = 20
MAX_SPLITS = 3
MAX_BASE_AGE_D = 14

MAX_FEATURES = 400000   # declared cap (RENDERING & MOTION LAW IV); the build refuses more
MIN_FEATURES = 50000    # fewer is a broken read, never published
MIN_ZOOM, ALL_FROM_ZOOM, DROP_RATE = 2, 10, 2.2
MAX_ZOOM, DETAIL = ALL_FROM_ZOOM, 14   # detail 14 at z10 keeps positions near 2.4 m; MapLibre over-zooms past it

MAKERS = ("flock", "motorola", "other", "none")
_MOTOROLA = re.compile(r"motorola|vigilant", re.I)   # Vigilant Solutions has been a Motorola Solutions company since 2019
_FLOCK = re.compile(r"\bflock\b", re.I)
_UNSTATED = re.compile(r"^(unknown|none|n/?a|other|\?+)$", re.I)

COMPASS = {p: i * 22.5 for i, p in enumerate(
    ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"))}
COMPASS.update({"NORTH": 0.0, "EAST": 90.0, "SOUTH": 180.0, "WEST": 270.0,
                "NORTHEAST": 45.0, "SOUTHEAST": 135.0, "SOUTHWEST": 225.0, "NORTHWEST": 315.0})


# ── tag handling (pure, unit-tested) ────────────────────────────────────────
def bearing(v):
    """One mapped facing -> degrees [0, 360), or None. Degrees or a compass point."""
    s = str(v).strip().upper().rstrip("°").strip()
    if s in COMPASS:
        return COMPASS[s]
    if not re.fullmatch(r"-?\d{1,3}(\.\d+)?", s):
        return None
    x = float(s)
    return round(x % 360, 1) if -360 <= x <= 360 else None


def _fmt(x):
    return str(int(x)) if x == int(x) else str(x)


def facing(tags):
    """-> (d, ds, state). d: the facing in degrees; ds: "90;270" or a view arc "45-135" as mapped.
    state: one | several | arc | none | unreadable. An arc runs clockwise (OSM's direction=* rule); its
    middle is the facing when it spans at most half a turn. Several facings are never averaged."""
    unreadable = False
    for key in ("direction", "camera:direction"):
        raw = (tags.get(key) or "").strip()
        if not raw:
            continue
        out = []
        for part in re.split(r"[;,]", raw):
            part = part.strip()
            if not part:
                continue
            b = bearing(part)
            if b is not None:
                out.append(_fmt(b))
                continue
            ends = [bearing(x) for x in part.split("-")] if part.count("-") == 1 else []
            if len(ends) == 2 and None not in ends:
                out.append(_fmt(ends[0]) if ends[0] == ends[1] else f"{_fmt(ends[0])}-{_fmt(ends[1])}")
                continue
            out = None
            break
        if not out:
            unreadable = True
            continue
        out = list(dict.fromkeys(out))
        if len(out) == 1:
            if "-" not in out[0]:
                return float(out[0]), None, "one"
            a, b = (float(x) for x in out[0].split("-"))
            width = (b - a) % 360
            return (round((a + width / 2) % 360, 1) if width <= 180 else None), out[0], "arc"
        return None, ";".join(out), "several"
    return None, None, ("unreadable" if unreadable else "none")


def clean(v, n=100):
    v = re.sub(r"\s+", " ", str(v or "")).strip()
    return v[:n] if v and not _UNSTATED.match(v) else None


def maker(tags):
    """-> (as mapped or None, class of MAKERS)."""
    name = clean(tags.get("manufacturer")) or clean(tags.get("brand"))
    if not name:
        return None, "none"
    if _FLOCK.search(name):
        return name, "flock"
    if _MOTOROLA.search(name):
        return name, "motorola"
    return name, "other"


def record(el):
    """One Overpass node -> (GeoJSON feature, facing state), or None (not an ALPR node, or no position)."""
    t = el.get("tags") or {}
    lat, lon = el.get("lat"), el.get("lon")
    if el.get("type") != "node" or t.get("surveillance:type") != "ALPR" or t.get("man_made") != "surveillance":
        return None
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    mf, mk = maker(t)
    d, ds, state = facing(t)
    ts = str(el.get("timestamp") or "")
    p = {"id": el["id"], "mf": mf, "mk": mk, "md": clean(t.get("model")), "op": clean(t.get("operator")),
         "d": int(d) if d is not None and d == int(d) else d, "ds": ds, "ed": ts[:10] if re.match(r"\d{4}-\d{2}-\d{2}", ts) else None}
    p = {k: v for k, v in p.items() if v is not None}
    return ({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
             "properties": p}, state)


# ── fetch ───────────────────────────────────────────────────────────────────
def box_query(b):
    return f"[out:json][timeout:180];node{FILTER}({b[0]},{b[1]},{b[2]},{b[3]});out meta;"


def quarter(b):
    s, w, n, e = b
    la, lo = (s + n) / 2, (w + e) / 2
    return [(s, w, la, lo), (s, lo, la, e), (la, w, n, lo), (la, lo, n, e)]


def check_answer(doc, now=None):
    """Raise when an Overpass answer is partial, malformed or built on old OSM data; return its data time."""
    if "elements" not in doc:
        raise ValueError("no elements in the answer")
    if "error" in str(doc.get("remark") or "").lower():
        raise ValueError(doc["remark"][:200])   # timed out or out of memory: partial, never used
    base = (doc.get("osm3s") or {}).get("timestamp_osm_base") or ""
    when = datetime.strptime(base, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    age = ((now or datetime.now(timezone.utc)) - when).days
    if age > MAX_BASE_AGE_D:
        raise ValueError(f"the mirror's OSM data is {age} days old ({base})")
    return base


def ask(url, query):
    req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": query}).encode(),
                                 headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=240) as r:
        doc = json.loads(r.read())
    check_answer(doc)
    return doc


def fetch_box(b, cache_dir, split=0):
    """[(osm data time, [slim nodes])] for a box; quartered when it keeps failing."""
    path = os.path.join(cache_dir, "box_" + "_".join(str(x) for x in b) + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return [tuple(json.load(f))]
    errors = []
    for attempt in range(TRIES):
        for url in OVERPASS_MIRRORS:
            try:
                doc = ask(url, box_query(b))
            except Exception as e:  # noqa: BLE001 - next mirror; the reason is printed and kept
                errors.append(f"{urllib.parse.urlparse(url).netloc}: {type(e).__name__}: {str(e)[:120]}")
                print(f"  {b}: {errors[-1]}", file=sys.stderr, flush=True)
                time.sleep(PAUSE_S)
                continue
            nodes = [{k: el[k] for k in ("type", "id", "lat", "lon", "timestamp", "tags") if k in el}
                     for el in doc["elements"]]      # user names are dropped before anything is written
            got = (doc["osm3s"]["timestamp_osm_base"], nodes)
            with open(path + ".part", "w") as f:
                json.dump(got, f, separators=(",", ":"))
            os.replace(path + ".part", path)
            print(f"  {b}: {len(nodes)} nodes, OSM data {got[0]}", file=sys.stderr, flush=True)
            time.sleep(PAUSE_S)
            return [got]
        time.sleep(RETRY_WAIT_S * (attempt + 1))
    if split >= MAX_SPLITS:
        raise SystemExit(f"box {b} never answered; nothing published. " + "; ".join(errors[-len(OVERPASS_MIRRORS):]))
    return [x for q in quarter(b) for x in fetch_box(q, cache_dir, split + 1)]


# ── build ───────────────────────────────────────────────────────────────────
def in_us48_box(lon, lat):
    """The boxes the US was asked in: the lower 48 states plus the strips of Canada and Mexico inside them."""
    return US_LONS[0] <= lon <= US_LONS[-1] and US_LATS[0] <= lat <= US_LATS[-1]


def collect(answers):
    """-> (features sorted by id, summary). A node seen in two boxes is kept once."""
    feats, states, dropped = {}, {k: 0 for k in ("one", "several", "arc", "none", "unreadable")}, 0
    for _, nodes in answers:
        for el in nodes:
            if el.get("id") in feats:
                continue
            r = record(el)
            if r is None:
                dropped += 1
                continue
            feats[el["id"]] = r[0]
            states[r[1]] += 1
    out = [feats[i] for i in sorted(feats)]
    by_maker = {k: 0 for k in MAKERS}
    names, edited, us, ops = {}, [], 0, 0
    for f in out:
        p = f["properties"]
        by_maker[p["mk"]] += 1
        if p["mk"] == "other":
            names[p["mf"]] = names.get(p["mf"], 0) + 1
        if p.get("ed"):
            edited.append(p["ed"])
        ops += 1 if p.get("op") else 0
        us += 1 if in_us48_box(*f["geometry"]["coordinates"]) else 0
    edited.sort()
    return out, {"count": len(out), "by_maker": by_maker, "facing": states, "with_operator": ops, "us48_box": us,
                 "top_other_makers": sorted(names.items(), key=lambda x: (-x[1], x[0]))[:12],
                 "edited_first": edited[0] if edited else None, "edited_last": edited[-1] if edited else None,
                 "edited_median": edited[len(edited) // 2] if edited else None, "dropped": dropped}


def readers_in_tiles(path):
    """Distinct readers at ALL_FROM_ZOOM, counted from the archive itself (a too-big tile would lose some)."""
    z = str(ALL_FROM_ZOOM)
    ids = set()
    with subprocess.Popen(["tippecanoe-decode", f"-Z{z}", f"-z{z}", path], stdout=subprocess.PIPE, text=True) as p:
        for line in p.stdout:
            ids.update(re.findall(r'"id": ?(\d+), ?"m', line))
    if p.returncode:
        raise SystemExit(f"tippecanoe-decode failed ({p.returncode})")
    return len(ids)


def registry_description(meta):
    s = meta["summary"]
    return (f"{s['count']:,} automated license plate readers that volunteers have mapped in OpenStreetMap, worldwide (OSM data "
            f"of {meta['osm_base'][:10]}): {s['us48_box']:,} in or near the lower 48 US states, {s['by_maker']['flock']:,} made by "
            "Flock Safety. Locations only: no live view and no plate data. The icon is turned to the facing OSM gives (the "
            "middle of a mapped view arc); it is round when no facing is mapped, and has arrows all round when several are. "
            "Colour = maker. Each card gives the maker, model and operator where mapped, the facing, the date of the last "
            "OpenStreetMap edit and a link to the OSM object. Volunteers mapped these: some readers are missing, and some "
            f"shown may be gone. A sample when zoomed out, every reader from zoom {ALL_FROM_ZOOM}. RAW overlay, no predictive claim.")


def write_registry(meta, path=LAYERS_JSON):
    """The layer's counts and data date in datacore/layers.json (that one description, nothing else)."""
    with open(path) as f:
        text = f.read()
    start = text.index(f'"id": "{DATASET_ID}"')
    end = text.index("\n  }", start)
    pat = re.compile(r'(\n\s*"description": )"(?:[^"\\]|\\.)*"')
    block = pat.sub(lambda m: m.group(1) + json.dumps(registry_description(meta), ensure_ascii=False), text[start:end], count=1)
    out = text[:start] + block + text[end:]
    json.loads(out)
    with open(path, "w") as f:
        f.write(out)


def manifest_inputs(meta):
    s = meta["summary"]
    coverage = {f"by_maker.{k}": v for k, v in s["by_maker"].items()}
    coverage.update({"us48_box": s["us48_box"], "with_facing": s["facing"]["one"] + s["facing"]["several"] + s["facing"]["arc"],
                     "with_operator": s["with_operator"]})
    return {"sources": [{"id": "osm", "name": "OpenStreetMap (Overpass: man_made=surveillance + surveillance:type=ALPR nodes; "
                                              "most mapped through DeFlock)",
                         "as_of": meta["osm_base"], "licence": "ODbL 1.0", "commercial_use": True, "share_alike": True,
                         "feature_count": s["count"]}],
            "licence": "ODbL 1.0", "attribution": ATTRIBUTION, "feature_count": s["count"], "coverage": coverage}


def publish_build(meta, tmp_tiles, tmp_meta, args):
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_RELS[0], tmp_meta), (OUT_RELS[1], tmp_tiles)], built_at=dm.utc_now_iso(),
                              builder_script=BUILDER, reject_dir=args.cache, override_reason=args.allow_shrink,
                              **manifest_inputs(meta))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); the served files are unchanged; "
                         f"candidates kept in {m['rejected_candidate_dir']}. A real upstream shrink: re-run with "
                         "--allow-shrink \"<what happened upstream>\".")
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/plate_readers_cache", help="keeps each box's answer, so an interrupted build resumes")
    ap.add_argument("--allow-shrink", metavar="REASON",
                    help="publish past the shrink guard: one sentence saying what happened upstream (recorded)")
    ap.add_argument("--registry", action="store_true", help="also refresh the layer's counts in datacore/layers.json")
    args = ap.parse_args(argv)
    os.makedirs(args.cache, exist_ok=True)
    answers = [x for b in BOXES for x in fetch_box(b, args.cache)]
    feats, summary = collect(answers)
    if not MIN_FEATURES <= len(feats) <= MAX_FEATURES:
        raise SystemExit(f"{len(feats)} readers is outside {MIN_FEATURES}..{MAX_FEATURES}: refusing to publish")
    seq = os.path.join(args.cache, "plate_readers.geojsonseq")
    with open(seq, "w") as f:
        for ft in feats:
            f.write(json.dumps(ft, separators=(",", ":"), ensure_ascii=False) + "\n")
    tmp_tiles, tmp_meta = OUT_TILES[:-len(".pmtiles")] + ".candidate.pmtiles", OUT_META + ".candidate"
    subprocess.run(["tippecanoe", "-o", tmp_tiles, "-l", "plate_readers", f"-Z{MIN_ZOOM}", f"-z{MAX_ZOOM}",
                    f"-B{ALL_FROM_ZOOM}", f"-r{DROP_RATE}", f"--full-detail={DETAIL}", "--drop-densest-as-needed",
                    "--maximum-tile-bytes=1000000", "--force", "--quiet", "-n", "License plate readers (OpenStreetMap, DeFlock)", "-A", ATTRIBUTION, seq],
                   check=True)
    in_tiles = readers_in_tiles(tmp_tiles)
    if in_tiles != len(feats):
        raise SystemExit(f"the z{ALL_FROM_ZOOM} tiles hold {in_tiles} of {len(feats)} readers: refusing to publish a thinned base level")
    meta = {"built": date.today().isoformat(), "osm_base": min(a[0] for a in answers), "attribution": ATTRIBUTION,
            "licence": "ODbL 1.0", "maker_order": list(MAKERS),
            "zoom": {"min": MIN_ZOOM, "max": MAX_ZOOM, "all_from": ALL_FROM_ZOOM, "drop_rate": DROP_RATE},
            "max_features": MAX_FEATURES, "summary": summary, "tiles_bytes": os.path.getsize(tmp_tiles)}
    with open(tmp_meta, "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    publish_build(meta, tmp_tiles, tmp_meta, args)
    if args.registry:
        write_registry(meta)
    print(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
