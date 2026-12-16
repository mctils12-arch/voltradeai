#!/usr/bin/env python3
"""
Communication towers: vector-tile layer builder from the FCC Antenna Structure
Registration (ASR) database. RAW overlay (registered positions and attributes
as the FCC publishes them; no predictive claim).

SOURCE: the ASR weekly complete registration file r_tower.zip (pipe-delimited
public-access files, no header). Primary URL data.fcc.gov/download/pub/uls/
complete/r_tower.zip (answered 200 from the build container on 2026-12-16);
wireless.fcc.gov/uls/data/complete/r_tower.zip is the documented URL and the
fallback (it answered 503 three times the same day). Field positions from the
FCC's "patower" definitions (fcc.gov/sites/default/files/patower-4.pdf) and
codes from pubacc_asr_codes_data_elem.pdf, both read 2026-12-16:
  RA (registration): 4 registration number, 5 unique system identifier (USI),
     9 status code, 13 date constructed, 16 archive flag (C current, A archive),
     24-28 street / city / state / county / ZIP, 29 height of structure,
     30 ground elevation, 31 overall height above ground, 32 overall height
     AMSL (all metres), 33 structure type, 35 FAA study number, 36 FAA circular
     number, 37 specification option (1-3 FAA AC chapters, 4 FCC paragraphs),
     38 painting and lighting.
  CO (coordinates): 5 USI, 6 coordinate type (T tower, A array centre),
     7-10 latitude D/M/S/dir, 12-15 longitude D/M/S/dir. NAD83 (the ASR form
     requires NAD83; within about 1 m of WGS84 in the conterminous US).
  EN (entities): 5 USI, 6 contact type (O owner, R representative), 7 entity
     type (I individual, C corporation, L LLC, G government, ...), 10 entity
     name, 11/13 first/last name.
LICENCE: a US government work (public domain); no restriction on reuse.

KEPT: current registrations (archive flag C) whose status is C (constructed)
or G (granted, not yet built), with a tower coordinate. DROPPED and counted in
the meta file: A cancelled, I dismantled, T terminated, D dismissed and any
other status; archived versions; rows without a position.

PRIVACY: the owner's name is shown only for an organisation. Entity type I
(individual), an owner row with no entity name (a person's first/last name
only), and an entity of type "not stated"/"other" whose name carries no
organisation marker or reads as a "DBA" of a person are all shown as
"individual owner" / "owner not shown". No contact name, phone, e-mail, FRN or
street address is written.

ZOOM GATES (property "zg", applied by tippecanoe's -j filter on $zoom, as
scripts/pipelines_build.py does): >= 305 m (1,000 ft) from z0, >= 152 m
(500 ft) from z3, >= 61 m (200 ft) from z6, the rest from z9. Below z9 the
tiles carry only overview properties (registration number, status, class,
height); z9 carries every structure with every card property (tile-join of the
two builds). Detail 15 at z9 keeps coordinates near 2.4 m (the source states
positions to 0.1 arc-second, about 3 m).

OUTPUT: client/public/tiles/comm_towers.pmtiles (source-layer "towers") and
client/public/tiles/comm_towers.meta.json, published through the dataset
manifest's shrink guard (scripts/dataset_manifest.py).
"""
import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LAYERS_JSON = os.path.join(ROOT, "datacore", "layers.json")
OUT_TILES = os.path.join(ROOT, "client", "public", "tiles", "comm_towers.pmtiles")
OUT_META = os.path.join(ROOT, "client", "public", "tiles", "comm_towers.meta.json")
DATASET_ID = "comm_towers"
OUT_RELS = ["client/public/tiles/comm_towers.pmtiles", "client/public/tiles/comm_towers.meta.json"]

URLS = (
    "https://data.fcc.gov/download/pub/uls/complete/r_tower.zip",
    "https://wireless.fcc.gov/uls/data/complete/r_tower.zip",
)
USER_AGENT = "voltrade-datacore/1 (comm_towers_build)"
SOURCE_PAGE = "https://www.fcc.gov/wireless/data/public-access-files-database-downloads"

# RENDERING & MOTION LAW IV: declared cap. Above it the shortest structures are
# dropped first (the build says how many); the client declares the same number.
MAX_FEATURES = 250000
# Deepest tile zoom: every structure, with the full card properties. Detail 15 at z9 keeps tile
# coordinates near 2.4 m (the source states positions to 0.1 arc-second, about 3 m); MapLibre
# over-zooms past it.
FULL_ZOOM = 9
MAX_ZOOM = FULL_ZOOM
# zoom gate by overall height above ground (metres): (min height, zoom)
# (the FAA's round feet: 1,000 / 500 / 200 ft, the 200 ft notice height, in metres)
HEIGHT_GATES = ((304.8, 0), (152.4, 3), (60.96, 6), (0.0, FULL_ZOOM))
# colour classes by overall height above ground (metres), the client's legend
HEIGHT_CLASSES = ((304.8, 3), (152.4, 2), (60.96, 1), (0.0, 0))

KEEP_STATUS = {"C": "constructed", "G": "granted"}
STATUS_WORDS = {"A": "cancelled", "C": "constructed", "D": "dismissed", "G": "granted", "I": "dismantled",
                "N": "inactive", "O": "owner removed", "P": "pending", "R": "returned", "T": "terminated",
                "W": "withdrawn"}

# Structure classes (one map glyph each). Codes from the ASR search form's type list.
CLASS_ORDER = ("tower", "guyed", "mono", "building", "array", "tank", "other")
STRUCTURE_CODE = {
    "TOWER": "Free-standing or guyed tower", "LTOWER": "Lattice tower", "UTOWER": "Unguyed free-standing tower",
    "GTOWER": "Guyed structure used for communications", "MTOWER": "Monopole", "POLE": "Pole",
    "UPOLE": "Utility pole or tower used to carry antennas", "MAST": "Mast", "PIPE": "Pipe",
    "B": "Building", "BANT": "Building with antenna on top", "BMAST": "Building with mast",
    "BPIPE": "Building with pipe", "BPOLE": "Building with pole", "BTWR": "Building with tower",
    "TANK": "Tank (water, gas, etc.)", "SILO": "Silo", "STACK": "Smoke stack", "TREE": "Tree used as an antenna support",
    "RIG": "Oil or other rig", "SIGN": "Sign or billboard", "BRIDG": "Bridge",
}


def structure_class(code):
    """ASR structure-type code -> one of CLASS_ORDER."""
    c = (code or "").strip().upper()
    if re.fullmatch(r"\d+[GLM]?TA\d+|N*[GLM]?TANN", c):
        return "array"                      # element of an AM antenna array, e.g. 3TA2, 2GTA1, NNTANN
    if c in ("GTOWER",):
        return "guyed"
    if c in ("TOWER", "LTOWER", "UTOWER") or re.fullmatch(r"\d+TOWER", c):
        return "tower"
    if c in ("MTOWER", "POLE", "UPOLE", "MAST", "PIPE"):
        return "mono"
    if c in ("B", "BANT", "BMAST", "BPIPE", "BPOLE", "BTWR") or re.fullmatch(r"\d+BTWR", c):
        return "building"
    if c in ("TANK", "SILO", "STACK"):
        return "tank"
    return "other"


def structure_words(code):
    c = (code or "").strip().upper()
    if not c:
        return "Structure type not stated"
    if c in STRUCTURE_CODE:
        return STRUCTURE_CODE[c]
    m = re.fullmatch(r"(\d+)([GLM]?)TA(\d+)", c)
    if m:
        kind = {"G": "guyed ", "L": "lattice ", "M": "monopole "}.get(m.group(2), "")
        return f"Tower {m.group(3)} of a {m.group(1)}-{kind}tower antenna array"
    m = re.fullmatch(r"(\d+)TOWER", c)
    if m:
        return f"Multiple structures ({m.group(1)})"
    return c


ORG_MARKER = re.compile(
    r"\b(LLC|L\.L\.C\.?|INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LP|LLP|LLLP|PLLC|PARTNERSHIP|PARTNERS|"
    r"TRUST|ASSOCIATION|ASSN|COOP|COOPERATIVE|AUTHORITY|DISTRICT|DEPT|DEPARTMENT|COUNTY|CITY|TOWN|TOWNSHIP|"
    r"VILLAGE|STATE|BOROUGH|PARISH|COMMONWEALTH|MUNICIPALITY|UNITED STATES|FEDERAL|UNIVERSITY|COLLEGE|SCHOOLS?|"
    r"BOARD|COMMISSION|CHURCH|MINISTR(Y|IES)|FOUNDATION|BROADCAST(ING|ERS)?|RADIO|TELEVISION|TV|"
    r"COMMUNICATIONS?|TELECOM|TELEPHONE|WIRELESS|CELLULAR|BROADBAND|TOWERS?|NETWORKS?|MEDIA|ELECTRIC|ENERGY|"
    r"POWER|UTILIT(Y|IES)|WATER|GAS|OIL|RAILROAD|RAILWAY|SERVICES?|SYSTEMS|ENTERPRISES|GROUP|HOLDINGS|"
    r"PROPERTIES|INVESTMENTS|MANAGEMENT|INDUSTRIES|INTERNATIONAL|NATIONAL|REGIONAL|HOSPITAL|AIRPORT|TRIBE|"
    r"NATION|INDIAN|COMMUNITY|RESERVATION|AFB|ARMY|NAVY|AIR FORCE)\b", re.I)
ORG_TYPES = {"C", "D", "E", "F", "G", "L", "O", "T", "U"}   # corporation, partnerships, government, LLC, consortium, trust, association


def owner_display(entity_type, entity_name, first, last):
    """(shown name or None, privacy class). Classes: org | individual | withheld | none."""
    t = (entity_type or "").strip().upper()
    name = (entity_name or "").strip()
    person = bool((first or "").strip() or (last or "").strip())
    if t == "I":
        return None, "individual"
    if not name:
        return None, ("individual" if person else "none")
    if re.search(r"\bD/?B/?A\b", name, re.I) and t not in ORG_TYPES:
        return None, "withheld"
    if t in ORG_TYPES:
        return name, "org"
    # type not stated (blank) or "other": shown only with an organisation marker in the name
    if ORG_MARKER.search(name):
        full = " ".join(x for x in ((first or "").strip(), (last or "").strip()) if x)
        if full and full.upper() == name.upper():
            return None, "withheld"
        return name, "org"
    return None, "withheld"


def dms(d, m, s, hemi):
    try:
        v = float(d) + float(m or 0) / 60.0 + float(s or 0) / 3600.0
    except ValueError:
        return None
    return -v if hemi in ("S", "W") else v


def num(v):
    try:
        return round(float(v), 1)
    except (TypeError, ValueError):
        return None


def iso_date(mdy):
    try:
        return datetime.strptime(mdy.strip(), "%m/%d/%Y").date().isoformat()
    except (AttributeError, ValueError):
        return None


def marking_words(spec, paint, circular):
    """Painting/lighting as the registration states it (chapters of FAA AC 70/7460-1, or FCC paragraphs)."""
    p = (paint or "").strip()
    if not p:
        return None
    if p.upper() == "NONE":
        return "None required"
    s = (spec or "").strip()
    if s in ("1", "2", "3"):
        ac = (circular or "").strip() or "70/7460-1"
        return f"FAA AC {ac}, chapters {p}"
    if s == "4":
        return f"FCC paragraphs {p}"
    return p


def height_class(h):
    for lo, c in HEIGHT_CLASSES:
        if h is not None and h >= lo:
            return c
    return 0


def zoom_gate(h):
    for lo, z in HEIGHT_GATES:
        if h is not None and h >= lo:
            return z
    return HEIGHT_GATES[-1][1]


def read_dat(zf, name):
    with zf.open(name) as f:
        for line in io.TextIOWrapper(f, encoding="latin-1", newline=""):
            line = line.rstrip("\r\n")
            if line:
                yield line.split("|")


def file_date(zf):
    """The FCC's own creation date from the zip's `counts` file ("File Creation Date: Sun Dec 13 06:21:25 EST 2026")."""
    try:
        first = zf.read("counts").decode("latin-1").splitlines()[0]
        m = re.search(r"(\w{3}) (\w{3}) +(\d+) [\d:]+ \w+ (\d{4})", first)
        if m:
            return datetime.strptime(f"{m.group(2)} {m.group(3)} {m.group(4)}", "%b %d %Y").date().isoformat()
    except (KeyError, IndexError, ValueError) as e:
        # the date is shown on the card; say why it is missing instead of hiding it
        print(f"comm_towers_build: FCC file date unreadable ({type(e).__name__}: {e}); source_date left empty", file=sys.stderr)
    return None


def parse(zf):
    """-> (records, stats). Each record: dict with the tile properties plus lon/lat."""
    stats = {"rows_ra": 0, "archived": 0, "dropped_status": {}, "no_position": 0, "kept": 0,
             "owner": {"org": 0, "individual": 0, "withheld": 0, "none": 0}}
    coords = {}
    for r in read_dat(zf, "CO.dat"):
        if len(r) < 16 or r[1] != "REG" or r[5] != "T":
            continue
        lat, lon = dms(r[6], r[7], r[8], r[9]), dms(r[11], r[12], r[13], r[14])
        if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
            continue
        coords[r[4]] = (round(lon, 6), round(lat, 6))
    owners = {}
    for e in read_dat(zf, "EN.dat"):
        if len(e) >= 13 and e[1] == "REG" and e[5] == "O":
            owners[e[4]] = (e[6], e[9], e[10], e[12])
    recs = []
    for r in read_dat(zf, "RA.dat"):
        if len(r) < 38 or r[1] != "REG":
            continue
        stats["rows_ra"] += 1
        if r[15] != "C":
            stats["archived"] += 1
            continue
        st = r[8]
        if st not in KEEP_STATUS:
            w = STATUS_WORDS.get(st, "status not stated")
            stats["dropped_status"][w] = stats["dropped_status"].get(w, 0) + 1
            continue
        pos = coords.get(r[4])
        if not pos:
            stats["no_position"] += 1
            continue
        h = num(r[30])
        o_name, o_cls = owner_display(*owners.get(r[4], ("", "", "", "")))
        stats["owner"][o_cls] += 1
        code = (r[32] or "").strip().upper()
        rec = {
            "lon": pos[0], "lat": pos[1],
            "r": r[3].strip(), "u": r[4].strip(), "s": st, "c": CLASS_ORDER.index(structure_class(code)), "ty": code,
            "h": h, "a": num(r[31]), "g": num(r[29]),
            "hc": height_class(h), "zg": zoom_gate(h),
            "dc": iso_date(r[12]), "fs": (r[34] or "").strip(), "ml": marking_words(r[36], r[37], r[35]),
            "st": (r[25] or "").strip(),
        }
        if o_name:
            rec["o"] = o_name
        else:
            rec["oc"] = {"individual": 1, "withheld": 2, "none": 3}[o_cls]
        recs.append(rec)
    stats["kept"] = len(recs)
    return recs, stats


# Full card properties: carried only at the deepest zoom (FULL_ZOOM), where every structure is in the tiles.
PROP_KEYS = ("r", "u", "s", "c", "ty", "h", "a", "g", "hc", "dc", "fs", "ml", "st", "o", "oc")
# Overview properties for the zoom-gated low zooms: what the symbol, its colour and a short card need.
# (Carrying the full set at every zoom made an 87 MB archive; the split build is about 14 MB.)
SLIM_KEYS = ("s", "c", "h", "hc", "zg")


def to_geojsonseq_line(rec, keys=PROP_KEYS):
    props = {k: rec[k] for k in keys if rec.get(k) not in (None, "")}
    return json.dumps({"type": "Feature", "properties": props,
                       "geometry": {"type": "Point", "coordinates": [rec["lon"], rec["lat"]]}},
                      separators=(",", ":"), ensure_ascii=False)


def zoom_gate_filter():
    gates = sorted({z for _, z in HEIGHT_GATES if z < FULL_ZOOM})
    return {"*": ["any", *[["all", ["==", "zg", g], [">=", "$zoom", g]] for g in gates]]}


def cap(recs, limit=MAX_FEATURES):
    """Law IV: keep the tallest `limit` structures; returns (kept, dropped_count)."""
    if len(recs) <= limit:
        return recs, 0
    ranked = sorted(recs, key=lambda x: -(x.get("h") or 0))
    return ranked[:limit], len(recs) - limit


def summarize(recs):
    out = {"count": len(recs), "by_class": {k: 0 for k in CLASS_ORDER}, "by_status": {"constructed": 0, "granted": 0},
           "by_height_class": {str(i): 0 for i in range(4)}, "tallest_m": 0.0}
    for r in recs:
        out["by_class"][CLASS_ORDER[r["c"]]] += 1
        out["by_status"][KEEP_STATUS[r["s"]]] += 1
        out["by_height_class"][str(r["hc"])] += 1
        if r.get("h") and r["h"] > out["tallest_m"]:
            out["tallest_m"] = r["h"]
    return out


def fetch(cache, tries=4):
    """Download r_tower.zip (each URL retried with backoff). Returns (path, url, last_modified, errors)."""
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, "r_tower.zip")
    errors = []
    for url in URLS:
        for i in range(tries):
            try:
                # curl first: on 2026-12-16 data.fcc.gov answered 403 to Python's urllib and 200 to curl
                # from the same container (same User-Agent string), so urllib is only the fallback.
                lm = None
                if shutil.which("curl"):
                    hdr = path + ".headers"
                    subprocess.run(["curl", "-sS", "-f", "--max-time", "600", "-A", USER_AGENT, "-D", hdr,
                                    "-o", path, url], check=True, capture_output=True)
                    with open(hdr, encoding="latin-1") as f:
                        for line in f:
                            if line.lower().startswith("last-modified:"):
                                lm = line.split(":", 1)[1].strip()
                else:
                    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                    with urllib.request.urlopen(req, timeout=600) as resp, open(path, "wb") as f:
                        shutil.copyfileobj(resp, f)
                        lm = resp.headers.get("Last-Modified")
                with open(path, "rb") as f:
                    if f.read(2) != b"PK":
                        raise ValueError(f"not a zip ({os.path.getsize(path)} bytes)")
                return path, url, lm, errors
            except subprocess.CalledProcessError as ex:
                errors.append(f"{url} try {i + 1}: curl exit {ex.returncode} {ex.stderr.decode('latin-1').strip()}")
                time.sleep(min(60, 5 * 2 ** i))
            except Exception as ex:   # noqa: BLE001 — every failure is recorded and retried
                errors.append(f"{url} try {i + 1}: {ex}")
                time.sleep(min(60, 5 * 2 ** i))
    raise SystemExit("FCC ASR download failed after retries:\n" + "\n".join(errors))


def registry_description(meta):
    s = meta["summary"]
    return (f"{s['count']:,} antenna structures registered with the FCC (Antenna Structure Registration, weekly "
            f"complete file of {meta['source_date']}): {s['by_status']['constructed']:,} constructed and "
            f"{s['by_status']['granted']:,} granted but not yet reported built. One mast symbol per structure class "
            "(tower, guyed tower, monopole/pole/mast, building-mounted, AM array element, tank/silo/stack, other); "
            "colour = overall height above ground. Cancelled, dismantled, terminated and dismissed registrations are "
            "left out. Positions as registered (NAD83). Owner shown for organisations only; individuals read "
            "\"individual owner\". Tallest from zoom 0, all from zoom 9. RAW overlay, no ladder gating.")


def write_registry(meta, path=LAYERS_JSON):
    with open(path) as f:
        text = f.read()
    start = text.index('"id": "comm_towers"')
    end = text.index("\n  }", start)
    block = text[start:end]
    pat = re.compile(r'(\n\s*"description": )"(?:[^"\\]|\\.)*"')
    block = pat.sub(lambda m: m.group(1) + json.dumps(registry_description(meta), ensure_ascii=False), block, count=1)
    out = text[:start] + block + text[end:]
    json.loads(out)
    with open(path, "w") as f:
        f.write(out)


def manifest_inputs(meta):
    s = meta["summary"]
    coverage = {f"by_class.{k}": v for k, v in s["by_class"].items()}
    coverage.update({f"by_status.{k}": v for k, v in s["by_status"].items()})
    sources = [{"id": "fcc-asr", "name": "FCC Antenna Structure Registration (weekly complete file r_tower.zip)",
                "url": meta["source_url"], "as_of": meta["source_date"], "licence": "US government work (public domain)",
                "commercial_use": True, "share_alike": False, "feature_count": s["count"]}]
    return {"sources": sources, "licence": "US government work (public domain)",
            "attribution": meta["attribution"], "feature_count": s["count"], "coverage": coverage}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--cache", default="/tmp/comm_towers_cache", help="download/work directory")
    ap.add_argument("--zip", help="use an already-downloaded r_tower.zip")
    ap.add_argument("--registry", action="store_true", help="rewrite the layers.json description counts")
    ap.add_argument("--allow-shrink", default=None, help="publish past the shrink guard, with the upstream reason")
    args = ap.parse_args()
    if args.zip:
        path, url, lm, errors = args.zip, URLS[0], None, []
    else:
        path, url, lm, errors = fetch(args.cache)
    with zipfile.ZipFile(path) as zf:
        src_date = file_date(zf)
        recs, stats = parse(zf)
    recs, over_cap = cap(recs)
    os.makedirs(args.cache, exist_ok=True)
    lo_seq, hi_seq = os.path.join(args.cache, "comm_towers_lo.geojsonseq"), os.path.join(args.cache, "comm_towers_hi.geojsonseq")
    with open(lo_seq, "w") as lo, open(hi_seq, "w") as hi:
        for r in recs:
            if r["zg"] < FULL_ZOOM:
                lo.write(to_geojsonseq_line(r, SLIM_KEYS) + "\n")
            hi.write(to_geojsonseq_line(r) + "\n")
    tmp_tiles, tmp_meta = OUT_TILES[:-len(".pmtiles")] + ".candidate.pmtiles", OUT_META + ".candidate"
    lo_tiles, hi_tiles = os.path.join(args.cache, "lo.pmtiles"), os.path.join(args.cache, "hi.pmtiles")
    common = ["-l", "towers", "--force", "-q", "-r1", "--no-feature-limit", "--no-tile-size-limit"]
    subprocess.run(["tippecanoe", "-o", lo_tiles, "-Z0", f"-z{FULL_ZOOM - 1}", "-d14", *common,
                    "-j", json.dumps(zoom_gate_filter()), lo_seq], check=True)
    subprocess.run(["tippecanoe", "-o", hi_tiles, f"-Z{FULL_ZOOM}", f"-z{FULL_ZOOM}", "-d15", *common, hi_seq], check=True)
    subprocess.run(["tile-join", "-q", "-o", tmp_tiles, "--force", "--no-tile-size-limit",
                    "-n", "FCC antenna structures", "-A", "FCC Antenna Structure Registration (public domain)",
                    lo_tiles, hi_tiles], check=True)
    meta = {
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_date": src_date or (lm and datetime.strptime(lm, "%a, %d %b %Y %H:%M:%S %Z").date().isoformat()),
        "source_url": url, "source_page": SOURCE_PAGE, "download_errors": errors,
        "attribution": "FCC Antenna Structure Registration (public domain)",
        "class_order": list(CLASS_ORDER),
        "height_classes_m": [lo for lo, _ in sorted(HEIGHT_CLASSES, key=lambda x: x[1])],
        "zoom_gates_m": [[lo, z] for lo, z in HEIGHT_GATES], "max_zoom": MAX_ZOOM, "full_zoom": FULL_ZOOM,
        "max_features": MAX_FEATURES, "over_cap_dropped": over_cap,
        "summary": summarize(recs), "parse": stats,
    }
    meta["tiles_bytes"] = os.path.getsize(tmp_tiles)
    with open(tmp_meta, "w") as f:
        json.dump(meta, f, indent=1)
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_RELS[0], tmp_tiles), (OUT_RELS[1], tmp_meta)], built_at=dm.utc_now_iso(),
                              builder_script="scripts/comm_towers_build.py", reject_dir=args.cache,
                              override_reason=args.allow_shrink, **manifest_inputs(meta))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); served files unchanged; "
                         f"candidates kept in {m['rejected_candidate_dir']}.")
    if args.registry:
        write_registry(meta)
    print(json.dumps({k: meta[k] for k in ("source_date", "summary", "parse", "tiles_bytes", "over_cap_dropped")}, indent=1))


if __name__ == "__main__":
    main()
