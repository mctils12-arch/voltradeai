#!/usr/bin/env python3
"""
Submarine cables: static reference-geography layer builder (RAW overlay).

v1: 2026-08-13 (telecom only, power-tagged ways dropped).
v2: 2026-12-07 (owner's ask: "the type and the color of the cables"): every
    segment carries a decoded CABLE TYPE from catalogued tags only, the power
    interconnectors come back as their own class, system names come from the
    way's parent OSM relations, and Wikidata facts are joined ONLY through an
    explicit `wikidata` / `wikipedia` tag (never by name).

Session-refresh cadence (no scheduler, no GitHub Actions; same pattern as
scripts/military_installations_build.py): re-run by hand when the layer needs
an OSM refresh:

    python3 scripts/submarine_cables_build.py [--cache DIR] [--registry]

`--cache DIR` keeps each Overpass tile and each Wikidata batch on disk so an
interrupted run resumes. `--registry` rewrites the `submarine_cables` entry's
description in datacore/layers.json from the counts of the file just written
(counts are never typed by hand; test_submarine_cables_build.py checks they
match the committed file).

SOURCES (licences read at the source 2026-12-07, recorded in
datacore/LICENSING_AUDIT.md):
  * OpenStreetMap via Overpass, ODbL 1.0: `way[seamark:type=cable_submarine]`
    plus the relations those ways belong to (`rel(bw)`, for system names,
    route ends and voltage). Attribution "(c) OpenStreetMap contributors".
  * Wikidata, CC0 (structured data): length, service entry/retirement,
    inception, operator, owners, connected ends, voltage, nominal power, for
    items reached ONLY through a `wikidata=Q…` tag or a `wikipedia=lang:Title`
    tag (resolved by Wikidata's own sitelink lookup, wbgetentities
    sites/titles, which is an exact-title lookup, not a search).
  NOT used: TeleGeography's submarine cable map data (CC BY-NC-SA,
  non-commercial), NOAA MarineCadastre (non-public-domain contributions in its
  lineage; research/open_questions.md 2026-08-11), EMODnet telecom "schematic
  routes" (EMODnet's own record says the underlying data is TeleGeography's
  property). EMODnet's "actual routes" cable datasets are CC BY 4.0 at the
  record level but are a second geometry source with their own originators;
  they are filed as a follow-up, not merged here (see LICENSING_AUDIT.md).

CABLE TYPE DECODE TABLE (catalogued tags only, applied in this order; the
first rule that matches wins; `classify_cable_type` is the code):
  1. seamark:cable_submarine:category (the S-57 CATCBL value OSM carries; its
     definitions are on the OSM wiki page Key:seamark:cable_submarine:category,
     read 2026-12-07):
        optical, fibre_optic, fiber_optic          -> fibre    (fibre-optic telecom)
        telephone, telegraph, telefon              -> telephone (legacy telephone/telegraph telecom)
        power, transmission                        -> power    ("transmission" is defined
                                                                there as an electric
                                                                transmission line)
        mooring, ferry                             -> other    (a mooring cable/chain or a
                                                                cable ferry's guide cable)
        communication                              -> telecom  (not an S-57 value, but an
                                                                explicit statement of service)
     any other category value (sensor, tunnel, "power;optical", …) falls through
     to the next rules; a multi-valued category never decides by itself.
  2. a `power` key, or a lifecycle power key (disused:power, construction:power,
     proposed:power)                                -> power
  3. telecom:medium in {fibre, fiber, optical}      -> fibre
  4. a `communication` key (or disused:communication) -> telecom  (telecom, medium not tagged)
  5. nothing above                                  -> untagged (type not tagged: drawn,
                                                                never hidden, never guessed)
  OTHER is kept as its own muted class rather than dropped: it is a real
  object charted on the seabed (a mooring line or a ferry guide cable), it is
  a handful of segments, and dropping it would hide what the chart says is
  there; the class says plainly that it is not a telecom or power cable.

STATUS (catalogued tags only): disused=yes, abandoned=yes, seamark:status or
seamark:cable_submarine:status = disused/abandoned, the category slot itself
set to "disused", or a disused:power /
disused:communication key without the live key -> "disused"; a
construction:power / proposed:power key, construction=yes|cable|power or
proposed=yes -> "planned". No status tag -> no status claim at all.

HONESTY: OSM's cable mapping is heavily skewed to Europe/NE-Atlantic; sparse
rendering elsewhere is mapping completeness, not an absence of cables.
"""
import argparse
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "client", "public", "cables", "submarine_cables.json")
# cables our OSM source lacks are their own dataset: scripts/submarine_cables_approx_build.py
LAYERS_JSON = os.path.join(ROOT, "datacore", "layers.json")

# maps.mail.ru first: on 2026-12-07 overpass-api.de reset every TLS handshake
# from this network and kumi.systems / private.coffee answered "no database".
OVERPASS_MIRRORS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "voltradeai-reference-geography/2.0 (submarine cables layer build)"
RETRIEVED = date.today().isoformat()
TILE_DEG = 30

# Declared feature cap (RENDERING & MOTION LAW IV). The client mirrors it as
# CABLE_MAX_FEATURES in client/src/lib/submarineCables.ts; a build over the cap
# fails loudly rather than shipping an unbounded file.
MAX_FEATURES = 12000

TELEGEOGRAPHY_TOTAL_KM_CITATION = (
    "TeleGeography's public submarine cable map (resources.telegeography.com), "
    "publicly cited as over 1.5 million km of cable in service, early 2026"
)

# ── decode table ────────────────────────────────────────────────────────────
CABLE_TYPES = ("fibre", "telephone", "telecom", "power", "other", "untagged")

CATEGORY_DECODE = {
    "optical": "fibre", "fibre_optic": "fibre", "fiber_optic": "fibre",
    "telephone": "telephone", "telegraph": "telephone", "telefon": "telephone",
    "power": "power", "transmission": "power",
    "mooring": "other", "ferry": "other",
    # not an S-57 value, but an explicit statement of the service (1 way on
    # 2026-12-07): telecom, medium not stated
    "communication": "telecom",
}
POWER_KEYS = ("power", "disused:power", "construction:power", "proposed:power")
FIBRE_MEDIA = {"fibre", "fiber", "optical"}
COMMUNICATION_KEYS = ("communication", "disused:communication")


def classify_cable_type(tags):
    """(cable_type, basis) from catalogued tags only — see the module docstring
    for the table. `basis` names the tag that decided it (shown on the card)."""
    tags = tags or {}
    cat = (tags.get("seamark:cable_submarine:category") or "").strip().lower()
    # a multi-valued category ("power;telephone") is ambiguous: no rule-1 class
    if cat and ";" not in cat and cat in CATEGORY_DECODE:
        return CATEGORY_DECODE[cat], "seamark:cable_submarine:category"
    for k in POWER_KEYS:
        if k in tags:
            return "power", k
    if (tags.get("telecom:medium") or "").strip().lower() in FIBRE_MEDIA:
        return "fibre", "telecom:medium"
    for k in COMMUNICATION_KEYS:
        if k in tags:
            return "telecom", k
    return "untagged", None


def cable_status(tags):
    """'disused' | 'planned' | None — only from explicit lifecycle tags."""
    tags = tags or {}
    if tags.get("disused") == "yes" or tags.get("abandoned") == "yes":
        return "disused"
    # mappers sometimes put the lifecycle in the category slot (6 ways on
    # 2026-12-07): an explicit "disused", so it is a status (the type stays
    # whatever the other rules decide, usually "not tagged")
    if (tags.get("seamark:cable_submarine:category") or "").strip().lower() == "disused":
        return "disused"
    for k in ("seamark:status", "seamark:cable_submarine:status"):
        if (tags.get(k) or "").lower() in ("disused", "abandoned"):
            return "disused"
    if ("disused:power" in tags and "power" not in tags) or \
       ("disused:communication" in tags and "communication" not in tags):
        return "disused"
    if "construction:power" in tags or "proposed:power" in tags:
        return "planned"
    if tags.get("construction") in ("yes", "cable", "power") or tags.get("proposed") == "yes":
        return "planned"
    return None


def way_name(tags):
    for k in ("name", "name:en", "seamark:cable_submarine:name", "seamark:name"):
        if tags.get(k):
            return tags[k]
    return None


# ── Overpass ────────────────────────────────────────────────────────────────
class TileTooBig(Exception):
    pass


def overpass(query, mirrors=OVERPASS_MIRRORS, rounds=20, pause=15):
    """POST one query; patient retries (the one working mirror on 2026-12-07
    answered nginx 504 to roughly half the requests). An Overpass runtime
    error (timeout / out of memory) raises TileTooBig so the caller splits."""
    last = None
    for _ in range(rounds):
        for url in mirrors:
            try:
                data = urllib.parse.urlencode({"data": query}).encode()
                req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=290) as r:
                    body = r.read().decode()
                doc = json.loads(body)
                remark = doc.get("remark") or ""
                if "runtime error" in remark.lower():
                    raise TileTooBig(remark)
                return doc, url
            except TileTooBig:
                raise
            except Exception as e:  # noqa: BLE001
                last = f"{url}: {e}"
        time.sleep(pause)
    raise RuntimeError(f"all Overpass mirrors failed: {last}")


def tile_query(s, w, n, e):
    return ("[out:json][timeout:250];"
            f'way["seamark:type"="cable_submarine"]({s},{w},{n},{e})->.c;'
            ".c out geom;rel(bw.c);out body;")


def fetch_tiles(cache_dir=None, tile_deg=TILE_DEG):
    """Every seamark cable way on Earth + its parent relations, in bbox tiles
    (one global query times out at the mirror's gateway). Deduped by id: a way
    crossing a tile edge comes back from both tiles with the same full
    geometry."""
    ways, rels, meta = {}, {}, {"mirrors": set(), "osm_base": None, "tiles": 0}

    def run(s, w, n, e, depth=0):
        key = f"{s}_{w}_{n}_{e}".replace(".", "p").replace("-", "m")
        path = os.path.join(cache_dir, f"tile_{key}.json") if cache_dir else None
        doc = None
        if path and os.path.exists(path):
            with open(path) as f:
                doc = json.load(f)
        if doc is None:
            try:
                doc, url = overpass(tile_query(s, w, n, e))
                doc["_mirror"] = url
            except TileTooBig:
                if depth >= 3:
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
        meta["osm_base"] = max(filter(None, [meta["osm_base"], (doc.get("osm3s") or {}).get("timestamp_osm_base")]),
                               default=None)
        for el in doc.get("elements", []):
            (ways if el.get("type") == "way" else rels)[el["id"]] = el
        print(f"tile {s},{w},{n},{e}: ways={len(ways)} rels={len(rels)}", file=sys.stderr, flush=True)

    for lat in range(-90, 90, tile_deg):
        for lon in range(-180, 180, tile_deg):
            run(lat, lon, lat + tile_deg, lon + tile_deg)
    meta["mirrors"] = sorted(meta["mirrors"])
    return ways, rels, meta


# ── geometry ────────────────────────────────────────────────────────────────
def _round_coords(coords, nd=4):
    """~11m precision at the equator: reference geography, not survey."""
    return [[round(c[0], nd), round(c[1], nd)] for c in coords]


def way_to_geometry(el):
    geom = el.get("geometry")
    if not geom:
        return None
    coords = [[p["lon"], p["lat"]] for p in geom if "lon" in p and "lat" in p]
    if len(coords) < 2:
        return None
    return {"type": "LineString", "coordinates": _round_coords(coords)}


def line_km(coords):
    """Equirectangular length: fine for a coverage total, not for navigation."""
    km = 0.0
    for i in range(1, len(coords)):
        lon1, lat1 = coords[i - 1]
        lon2, lat2 = coords[i]
        dx = math.radians(lon2 - lon1) * math.cos(math.radians((lat1 + lat2) / 2))
        dy = math.radians(lat2 - lat1)
        km += math.hypot(dx, dy) * 6371.0
    return km


# ── relations (systems) ─────────────────────────────────────────────────────
SYSTEM_RELATION_TYPES = ("route", "power", "circuit")
SYSTEM_TAGS = ("name", "ref", "operator", "owner", "voltage", "rating", "circuits", "frequency",
               "from", "to", "wikidata", "wikipedia", "start_date")


def relation_system(rel):
    """The system-level facts an OSM relation carries, or None if it names
    nothing (an unnamed circuit relation adds no information to a card)."""
    tags = rel.get("tags") or {}
    # only cable-system relations (route / power circuit); a way can also sit
    # in an area multipolygon (a charted cable area or fairway) whose name is
    # NOT the cable's system name (2 such relations on 2026-12-07)
    if tags.get("type") not in SYSTEM_RELATION_TYPES:
        return None
    name = tags.get("name") or tags.get("name:en")
    if not name and not tags.get("ref") and not tags.get("wikidata") and not tags.get("wikipedia"):
        return None
    out = {"rel": rel["id"]}
    for k in SYSTEM_TAGS:
        v = tags.get("name:en") if (k == "name" and not tags.get("name")) else tags.get(k)
        if v:
            out[k] = v
    return out


def way_relations(rels):
    """way id -> [relation ids], from relation member lists."""
    idx = {}
    for r in rels.values():
        for m in r.get("members") or []:
            if m.get("type") == "way":
                idx.setdefault(m["ref"], []).append(r["id"])
    return idx


# ── per-way feature ─────────────────────────────────────────────────────────
WAY_FACT_TAGS = ("operator", "owner", "ref", "voltage", "circuits", "cables", "frequency",
                 "capacity", "length", "location", "start_date", "end_date", "wikidata", "wikipedia",
                 "source", "seamark:source")
# The way's own `source` tag names the chart or notice the mapper drew it from.
# It is shipped (as `src`) only on a way whose mapped section stops at sea: there
# it is the answer to "why does it end here" (the audit of 2026-12-08 found every
# such way with a source tag citing a coastal chart or notice, whose coverage
# ends where the line ends). Trimmed, never rewritten.
SRC_MAX_CHARS = 160


def way_to_feature(el):
    """Classify one Overpass `way` into a GeoJSON Feature, or (None, reason).
    Pure, no network, unit-testable. v2: nothing is dropped for being power;
    every kept way carries `cable_type` (+ the deciding tag) and `status`."""
    if el.get("type") != "way":
        return None, "not_a_way"
    tags = el.get("tags", {})
    geometry = way_to_geometry(el)
    if not geometry:
        return None, "no_geometry"
    ctype, basis = classify_cable_type(tags)
    status = cable_status(tags)
    return {
        "type": "Feature",
        "properties": {
            "cable_type": ctype,
            "type_basis": basis,
            "status": status,
            "name": way_name(tags),
            "operator": tags.get("operator"),
            "category": tags.get("seamark:cable_submarine:category"),
            "disused": status == "disused",
            "start_date": tags.get("start_date") or tags.get("opening_date"),
            "wikipedia": tags.get("wikipedia"),
            "osm_id": el["id"],
            "source_url": f"https://www.openstreetmap.org/way/{el['id']}",
            "tags": {k: tags[k] for k in WAY_FACT_TAGS if tags.get(k)},
        },
        "geometry": geometry,
    }, None


# Compact output keys (the file is fetched whole by the client; nulls and the
# derivable OSM URL are omitted). client/src/lib/submarineCables.ts reads
# exactly these keys.
COMPACT_KEYS = {
    "operator": "op", "owner": "ow", "ref": "ref", "voltage": "v", "circuits": "ci", "cables": "cb",
    "frequency": "hz", "capacity": "cap", "length": "len",
    "start_date": "sd", "end_date": "ed", "wikidata": "wd", "wikipedia": "wp",
}


def compact_feature(feat, system_index=None):
    p = feat["properties"]
    out = {"t": p["cable_type"], "id": p["osm_id"]}
    if p.get("type_basis"):
        out["tb"] = p["type_basis"]
    if p.get("status"):
        out["st"] = p["status"]
    if p.get("name"):
        out["n"] = p["name"]
    for k, short in COMPACT_KEYS.items():
        v = p["tags"].get(k)
        if k == "start_date":
            v = p.get("start_date")
        if v:
            out[short] = v
    if system_index is not None:
        out["s"] = system_index
    src = p["tags"].get("source") or p["tags"].get("seamark:source")
    if src:
        out["_src"] = src  # kept by build_groups only on a way with an open-water end, else dropped
    return {"type": "Feature", "properties": out, "geometry": feat["geometry"]}


def chart_source(v):
    """The way's source tag as shown on the card: whitespace collapsed, trimmed
    to SRC_MAX_CHARS at a word boundary; None when empty."""
    s = re.sub(r"\s+", " ", str(v or "")).strip()
    if not s:
        return None
    if len(s) > SRC_MAX_CHARS:
        s = s[:SRC_MAX_CHARS].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return s


# ── Wikidata (explicit-tag join only) ──────────────────────────────────────
QID_RE = re.compile(r"^Q[1-9][0-9]*$")
WIKIPEDIA_RE = re.compile(r"^([a-z][a-z\-]{1,11}):(.+)$")


def explicit_wikidata_refs(tags):
    """(qids, wikipedia (site, title) pairs) from a way's or relation's OWN
    `wikidata` / `wikipedia` tags. Never reads `name`: the join is by explicit
    identifier only (semicolon lists are split; malformed values ignored)."""
    tags = tags or {}
    qids, pages = [], []
    for v in (tags.get("wikidata") or "").split(";"):
        v = v.strip()
        if QID_RE.match(v):
            qids.append(v)
    for v in (tags.get("wikipedia") or "").split(";"):
        m = WIKIPEDIA_RE.match(v.strip())
        if m:
            pages.append((m.group(1).replace("-", "_") + "wiki", m.group(2).strip().replace("_", " ")))
    return qids, pages


def _wd_get(params, cache_dir=None, cache_key=None):
    path = os.path.join(cache_dir, f"wd_{cache_key}.json") if (cache_dir and cache_key) else None
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    url = WIKIDATA_API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    last = None
    # Wikimedia answers "You are making too many requests" (plain text, not
    # JSON) when the shared egress address is over its rate: back off
    # patiently, one request at a time (Wikimedia API etiquette).
    for attempt in range(30):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                doc = json.loads(r.read().decode())
            if isinstance(doc, dict) and "error" in doc and not any(k in doc for k in ("entities", "query")):
                # an API error served with HTTP 200 (e.g. cirrussearch-too-busy-error): retry, never cache it
                raise RuntimeError(str(doc["error"])[:200])
            if path:
                with open(path, "w") as f:
                    json.dump(doc, f)
            time.sleep(2)
            return doc
        except Exception as e:  # noqa: BLE001
            last = e
            ra = getattr(e, "headers", None) and e.headers.get("Retry-After")
            # Wikimedia's 429 names its wait in Retry-After: take it (plus a second) when given
            time.sleep(min(120, int(ra) + 1) if ra and str(ra).isdigit() else min(120, 10 * (attempt + 1)))
    raise RuntimeError(f"Wikidata request failed: {last}")


def resolve_wikipedia_titles(pages, cache_dir=None):
    """{(site, title): QID} via wbgetentities sites=…&titles=… — Wikidata's exact
    sitelink lookup (a page title IS the explicit identifier the tag gave)."""
    out = {}
    by_site = {}
    for site, title in sorted(set(pages)):
        by_site.setdefault(site, []).append(title)
    for site, titles in by_site.items():
        for i in range(0, len(titles), 50):
            chunk = titles[i:i + 50]
            doc = _wd_get({"action": "wbgetentities", "sites": site, "titles": "|".join(chunk),
                           "props": "sitelinks", "sitefilter": site, "redirects": "yes"},
                          cache_dir, f"titles_{site}_{i}_{len(chunk)}")
            for qid, ent in (doc.get("entities") or {}).items():
                if not QID_RE.match(qid):
                    continue  # "-1" = no item for that title
                sl = ((ent.get("sitelinks") or {}).get(site) or {}).get("title")
                if sl is None:
                    continue
                # redirects=yes may land on the target title; map every
                # requested title whose normalized form equals the sitelink
                for t in chunk:
                    if t.replace("_", " ").lower() == sl.lower():
                        out[(site, t)] = qid
    return out


def fetch_entities(qids, props, cache_dir=None, tag="ent"):
    out = {}
    qids = sorted(set(qids))
    for i in range(0, len(qids), 50):
        chunk = qids[i:i + 50]
        doc = _wd_get({"action": "wbgetentities", "ids": "|".join(chunk), "props": props, "languages": "en"},
                      cache_dir, f"{tag}_{i}_{len(chunk)}_{chunk[0]}")
        for qid, ent in (doc.get("entities") or {}).items():
            if "missing" not in ent:
                out[qid] = ent
    return out


# Wikidata units -> km, and value properties we read.
LENGTH_UNIT_KM = {
    "Q828224": 1.0,        # kilometre
    "Q11573": 0.001,       # metre
    "Q253276": 1.609344,   # mile
    "Q93318": 1.852,       # nautical mile
}
# Unit QIDs checked against Wikidata's own labels on 2026-12-07. v2 had
# kilovolt as Q3241121, which is MILLIGRAM: five items stating voltage in kV
# (unit Q2554092) were silently read as "no voltage". Only verified units here.
VOLTAGE_UNIT_V = {"Q25250": 1.0, "Q2554092": 1000.0}          # volt, kilovolt
POWER_UNIT_MW = {"Q6982035": 1.0}                             # megawatt
# P2957 "throughput": on cable items it states a DESIGN capacity in bit/s
# units (5 of 99 items on 2026-12-07); never a live traffic figure.
THROUGHPUT_UNIT_GBPS = {"Q1084321": 1000.0, "Q2243141": 1.0, "Q7350781": 0.001}  # Tbit/s, Gbit/s, Mbit/s
ITEM_PROPS = {"P137": "operators", "P127": "owners", "P2789": "connects", "P559": "ends"}


def _claims(ent, pid):
    for c in (ent.get("claims") or {}).get(pid, []):
        if c.get("rank") == "deprecated":
            continue
        dv = (c.get("mainsnak") or {}).get("datavalue")
        if dv:
            yield dv.get("value")


def _year(v):
    t = (v or {}).get("time") if isinstance(v, dict) else None
    m = re.match(r"^[+]?(\d{4})", t or "")
    if not m or int(m.group(1)) == 0:
        return None
    return int(m.group(1))


def _quantity(v, units):
    if not isinstance(v, dict):
        return None
    unit = (v.get("unit") or "").rsplit("/", 1)[-1]
    if unit not in units:
        return None
    try:
        amt = float(v.get("amount"))
    except (TypeError, ValueError):
        return None
    if amt <= 0:
        return None
    return amt * units[unit]


def wikidata_facts(ent):
    """Pure: the card facts one Wikidata item states, with the QIDs of the
    items it points at (labels resolved separately). Missing -> absent."""
    facts = {"qid": ent["id"]}
    label = ((ent.get("labels") or {}).get("en") or {}).get("value")
    if label:
        facts["label"] = label
    for v in _claims(ent, "P2043"):
        km = _quantity(v, LENGTH_UNIT_KM)
        if km:
            facts["length_km"] = round(km, 1)
            break
    for pid, key in (("P729", "service_year"), ("P1619", "opened_year"), ("P730", "retired_year"),
                     ("P576", "demolished_year"), ("P571", "inception_year")):
        for v in _claims(ent, pid):
            y = _year(v)
            if y:
                facts[key] = y
                break
    for v in _claims(ent, "P2436"):
        volts = _quantity(v, VOLTAGE_UNIT_V)
        if volts:
            facts["voltage_v"] = volts
            break
    for pid in ("P2109", "P2957"):  # nominal power; throughput stated in MW on power links
        for v in _claims(ent, pid):
            mw = _quantity(v, POWER_UNIT_MW)
            if mw:
                facts["power_mw"] = round(mw, 1)
                break
        if "power_mw" in facts:
            break
    for v in _claims(ent, "P2957"):
        gbps = _quantity(v, THROUGHPUT_UNIT_GBPS)
        if gbps:
            facts["design_gbps"] = round(gbps, 3)
            break
    for v in _claims(ent, "P13628"):  # TeleGeography's page id: a LINK only, none of their data
        if isinstance(v, str) and re.match(r"^[a-z0-9-]+$", v):
            facts["tg_id"] = v
            break
    for pid, key in ITEM_PROPS.items():
        ids = [v.get("id") for v in _claims(ent, pid) if isinstance(v, dict) and v.get("id")]
        if ids:
            facts[key] = ids
    return facts


def label_facts(facts, labels):
    """Replace item QIDs with English labels; an item without a label is
    dropped (never shown as a bare Q-number)."""
    out = dict(facts)
    for key in ITEM_PROPS.values():
        if key in out:
            names = [labels[q] for q in out[key] if labels.get(q)]
            if names:
                out[key] = names
            else:
                del out[key]
    return out


# ── section ends and cable systems (2026-12-07, owner's bug report) ─────────
# "i want more information on these if they just randonly end or what they are
# and who onwer them where they go". Measured first: 436 of 8,764 ways end in
# open water, and for the three ways checked against the OSM API the way itself
# stops there (each cites a coastal state's chart notice as its source). So a
# way's end is classified, never extended:
#   land   — within LAND_KM of Natural Earth 10m land or minor islands, or inside
#   joined — within JOIN_KM of another cable way (a section boundary)
#   open   — neither: the SOURCE's mapped section stops in open water; the real
#            cable continues along a route our source does not hold.
# Natural Earth is public domain (naturalearthdata.com/about/terms-of-use, read
# 2026-12-07). It is a build-time input only; nothing of it is shipped.
NE_BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
NE_FILES = {"land": "ne_10m_land.geojson", "islands": "ne_10m_minor_islands.geojson",
            "countries": "ne_50m_admin_0_countries.geojson"}
LAND_KM = 5.0
JOIN_KM = 1.0
COUNTRY_NEAR_KM = 25.0
GRID_DEG = 0.25


def km_between(a, b):
    dx = math.radians(b[0] - a[0]) * math.cos(math.radians((a[1] + b[1]) / 2))
    dy = math.radians(b[1] - a[1])
    return math.hypot(dx, dy) * 6371.0


def _cell(p):
    return (int(math.floor(p[0] / GRID_DEG)), int(math.floor(p[1] / GRID_DEG)))


def _rings(geom):
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for poly in polys:
        yield poly


def _point_in_poly(p, poly):
    """Even-odd over all rings of one polygon (holes subtract)."""
    x, y = p
    inside = False
    for ring in poly:
        j = len(ring) - 1
        for i in range(len(ring)):
            xi, yi = ring[i][0], ring[i][1]
            xj, yj = ring[j][0], ring[j][1]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-15) + xi:
                inside = not inside
            j = i
    return inside


class LandIndex:
    """Coast vertices (densified to <= 1 km) in a 0.25-degree grid, plus the
    polygons for point-in-polygon; optional country polygons for naming the
    country a landed end reaches. Pure: built from GeoJSON dicts."""

    def __init__(self, land_collections, countries=None):
        self.coast = {}
        self.polys = []
        for fc in land_collections:
            for f in fc.get("features", []):
                for poly in _rings(f["geometry"]):
                    self._add_poly(poly, None)
        self.cpolys = []
        self.ccoast = {}
        for f in (countries or {}).get("features", []):
            name = (f.get("properties") or {}).get("NAME_EN") or (f.get("properties") or {}).get("NAME")
            if not name:
                continue
            for poly in _rings(f["geometry"]):
                self._add_poly(poly, name)

    def _add_poly(self, poly, country):
        xs = [p[0] for p in poly[0]]
        ys = [p[1] for p in poly[0]]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        target = self.ccoast if country else self.coast
        (self.cpolys if country else self.polys).append((bbox, poly, country))
        for ring in poly:
            prev = None
            for p in ring:
                p = (p[0], p[1])
                if prev is not None:
                    n = int(km_between(prev, p) // 1.0)
                    for k in range(1, n + 1):
                        t = k / (n + 1)
                        q = (prev[0] + (p[0] - prev[0]) * t, prev[1] + (p[1] - prev[1]) * t)
                        target.setdefault(_cell(q), []).append((q, country))
                target.setdefault(_cell(p), []).append((p, country))
                prev = p

    @staticmethod
    def _nearest(grid, p, r):
        cx, cy = _cell(p)
        span = int(math.ceil(r / (111.0 * GRID_DEG * max(0.2, math.cos(math.radians(p[1])))))) + 1
        best, who = None, None
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for q, c in grid.get((cx + dx, cy + dy), ()):
                    d = km_between(p, q)
                    if d <= r and (best is None or d < best):
                        best, who = d, c
        return best, who

    @staticmethod
    def _inside(polys, p):
        for (x0, y0, x1, y1), poly, country in polys:
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1 and _point_in_poly(p, poly):
                return True, country
        return False, None

    def is_land(self, p, r=LAND_KM):
        d, _ = self._nearest(self.coast, p, r)
        return d is not None or self._inside(self.polys, p)[0]

    def country(self, p, r=COUNTRY_NEAR_KM):
        ins, c = self._inside(self.cpolys, p)
        if ins:
            return c
        _, c = self._nearest(self.ccoast, p, r)
        return c


def classify_ends(features, land, join_km=JOIN_KM, land_km=LAND_KM):
    """[(kind_first, kind_last)] per compact feature; kind in land/joined/open."""
    grid = {}
    for f in features:
        wid = f["properties"]["id"]
        for p in f["geometry"]["coordinates"]:
            grid.setdefault(_cell(p), []).append((p[0], p[1], wid))

    def joined(p, wid):
        cx, cy = _cell(p)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in grid.get((cx + dx, cy + dy), ()):
                    if q[2] != wid and km_between(p, q[:2]) <= join_km:
                        return True
        return False

    out = []
    for f in features:
        c = f["geometry"]["coordinates"]
        kinds = []
        for e in (c[0], c[-1]):
            if land.is_land(e, land_km):
                kinds.append("land")
            elif joined(e, f["properties"]["id"]):
                kinds.append("joined")
            else:
                kinds.append("open")
        out.append(tuple(kinds))
    return out


def _endpoints_touch(a, b, join_km=JOIN_KM):
    ca, cb = a["geometry"]["coordinates"], b["geometry"]["coordinates"]
    return any(km_between(x, y) <= join_km for x in (ca[0], ca[-1]) for y in (cb[0], cb[-1]))


def group_systems(features, systems):
    """Union-find of compact features into cable systems. Two sections join
    when they share an OSM system relation, the same Wikidata item, or the same
    exact name AND touch end to end (a shared name alone never joins two cables
    on opposite sides of the world). Returns a group index per feature."""
    parent = list(range(len(features)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    by_key = {}
    for i, f in enumerate(features):
        p = f["properties"]
        keys = []
        if p.get("s") is not None:
            keys.append(("rel", p["s"]))
            qs = systems[p["s"]].get("wikidata")
            if qs:
                keys.append(("wd", qs))
        if p.get("wd"):
            keys.append(("wd", p["wd"]))
        for k in keys:
            if k in by_key:
                union(i, by_key[k])
            else:
                by_key[k] = i
    by_name = {}
    for i, f in enumerate(features):
        n = f["properties"].get("n")
        if n:
            by_name.setdefault(n.strip(), []).append(i)
    for idxs in by_name.values():
        if len(idxs) < 2 or len(idxs) > 400:  # a generic label repeated hundreds of times is not a system name
            continue
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                if _endpoints_touch(features[idxs[a]], features[idxs[b]]):
                    union(idxs[a], idxs[b])
    return [find(i) for i in range(len(features))]


def outward_bearing(prev, end):
    """Bearing (0-359, clockwise from north) from the section's second-to-last
    vertex to its end: the direction the cable leaves the mapped section."""
    dx = math.radians(end[0] - prev[0]) * math.cos(math.radians((end[1] + prev[1]) / 2))
    dy = math.radians(end[1] - prev[1])
    return int(round(math.degrees(math.atan2(dx, dy)))) % 360


def build_groups(features, systems, wikidata, ends, roots, land):
    """Per-system summaries for groups of 2+ sections, and per-feature
    additions: `km` mapped length, `oe` open-water ends, `lc` countries its
    landed ends reach, `g` group index. Returns (groups, open_end_points)."""
    members = {}
    for i, r in enumerate(roots):
        members.setdefault(r, []).append(i)
    groups, open_points = [], []
    for i, f in enumerate(features):
        p = f["properties"]
        c = f["geometry"]["coordinates"]
        p["km"] = round(line_km(c), 1)
        opens = [(e, prev) for e, prev, k in zip((c[0], c[-1]), (c[1], c[-2]), ends[i]) if k == "open"]
        src = chart_source(p.pop("_src", None))
        if opens:
            p["oe"] = len(opens)
            if src:
                p["src"] = src
            for e, prev in opens:
                # [lon, lat, way id, outward bearing in degrees clockwise from north]: the symbol's
                # dots point the way the cable goes on beyond the mapped section
                open_points.append([e[0], e[1], p["id"], outward_bearing(prev, e)])
        lc = sorted({land.country(e) for e, k in zip((c[0], c[-1]), ends[i]) if k == "land"} - {None})
        if lc:
            p["lc"] = lc
    for root in sorted(members):
        idxs = members[root]
        if len(idxs) < 2:
            continue
        props = [features[i]["properties"] for i in idxs]
        rels = sorted({systems[q["s"]]["rel"] for q in props if q.get("s") is not None})
        qids = sorted({q.get("wd") for q in props if q.get("wd")} |
                      {systems[q["s"]].get("wikidata") for q in props if q.get("s") is not None} - {None})
        names = {}
        for q in props:
            nm = (systems[q["s"]].get("name") if q.get("s") is not None else None) or q.get("n")
            if nm:
                names[nm] = names.get(nm, 0) + 1
        name = max(names, key=lambda k: (names[k], k)) if names else None
        if not name and qids and wikidata.get(qids[0], {}).get("label"):
            name = wikidata[qids[0]]["label"]
        g = {"sec": len(idxs), "km": round(sum(q["km"] for q in props)),
             "land": sum(1 for i in idxs for k in ends[i] if k == "land"),
             "open": sum(1 for i in idxs for k in ends[i] if k == "open")}
        cc = sorted({c for q in props for c in q.get("lc", [])})
        if name:
            g["n"] = name
        if cc:
            g["cc"] = cc
        if rels:
            g["rel"] = rels
        if qids:
            g["wd"] = qids[0]
        gi = len(groups)
        groups.append(g)
        for q in props:
            q["g"] = gi
    return groups, open_points


def load_natural_earth(cache_dir=None):
    out = {}
    for key, name in NE_FILES.items():
        path = os.path.join(cache_dir, name) if cache_dir else None
        if path and os.path.exists(path):
            with open(path) as f:
                out[key] = json.load(f)
            continue
        req = urllib.request.Request(NE_BASE + name, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=300) as r:
            body = r.read().decode()
        if path:
            with open(path, "w") as f:
                f.write(body)
        out[key] = json.loads(body)
    return out


# What is at an open-water end? A wind-farm array cable really does end at a
# turbine, and an export cable at an offshore substation: those are ends, not
# "the source stops". The build asks OSM about each open end's own node: its
# tags, the other ways it belongs to, and structures within STRUCTURE_M.
STRUCTURE_M = 300
STRUCTURE_VALUES = {
    "power": {"generator", "substation", "transformer", "tower", "pole", "terminal", "portal", "plant",
              "converter", "switch"},
    "man_made": {"offshore_platform", "pumping_rig", "platform", "petroleum_well", "lighthouse"},
    "seamark:type": {"platform", "light_vessel", "mooring", "pile"},
}
STRUCTURE_WORDS = {
    "generator": "a wind turbine or generator", "substation": "an offshore substation",
    "transformer": "an offshore substation", "converter": "a converter station", "plant": "a power plant",
    "tower": "a power tower", "pole": "a power pole", "terminal": "a line terminal", "portal": "a line portal",
    "switch": "a switch", "offshore_platform": "an offshore platform", "pumping_rig": "a pumping rig",
    "platform": "a platform", "petroleum_well": "a well", "lighthouse": "a lighthouse",
    "light_vessel": "a light vessel", "mooring": "a mooring", "pile": "a pile",
}
CONTINUATION_KEYS = ("power", "communication", "telecom")


def structure_kind(tags):
    """The structure word for a tagged OSM element, or None."""
    tags = tags or {}
    for key, values in STRUCTURE_VALUES.items():
        v = tags.get(key)
        if v in values:
            return v
    if tags.get("generator:source") == "wind":
        return "generator"
    return None


def end_context_query(node_ids):
    ids = ",".join(str(i) for i in sorted(node_ids))
    return ("[out:json][timeout:250];"
            f"node(id:{ids})->.e;.e out;"
            "way(bn.e)->.w;.w out body;"
            f"(nwr(around.e:{STRUCTURE_M})[power];nwr(around.e:{STRUCTURE_M})[man_made];"
            f"nwr(around.e:{STRUCTURE_M})[\"seamark:type\"~\"^(platform|light_vessel|mooring|pile)$\"];)->.n;"
            ".n out tags center;")


def classify_open_end(node_id, lonlat, doc, cable_way_ids):
    """('structure', word) | ('continues', word) | ('source_stops', None) for one
    open end, from an end_context_query answer. Pure."""
    els = doc.get("elements", [])
    node = next((e for e in els if e.get("type") == "node" and e.get("id") == node_id and "lat" in e), None)
    k = structure_kind((node or {}).get("tags"))
    if k:
        return "structure", k
    for w in els:
        if w.get("type") != "way" or w.get("id") in cable_way_ids or node_id not in (w.get("nodes") or ()):
            continue
        t = w.get("tags") or {}
        k = structure_kind(t)
        if k:
            return "structure", k
        for key in CONTINUATION_KEYS:
            if key in t:
                return "continues", f"{key}={t[key]}"
    for e in els:
        k = structure_kind(e.get("tags"))
        if not k:
            continue
        c = e.get("center") or ({"lat": e["lat"], "lon": e["lon"]} if "lat" in e else None)
        if c and km_between(lonlat, (c["lon"], c["lat"])) * 1000 <= STRUCTURE_M:
            return "structure", k
    return "source_stops", None


def fetch_end_context(node_ids, cache_dir=None):
    path = os.path.join(cache_dir, "end_context.json") if cache_dir else None
    if path and os.path.exists(path):
        with open(path) as f:
            doc = json.load(f)
        if set(doc.get("_node_ids", [])) == set(node_ids):
            return doc
    doc, url = overpass(end_context_query(node_ids))
    doc["_node_ids"] = sorted(node_ids)
    doc["_mirror"] = url
    if path:
        with open(path, "w") as f:
            json.dump(doc, f)
    return doc


def open_end_nodes(features, ends, ways):
    """{(feature index, 0|1): OSM node id} for every open end."""
    out = {}
    for i, (f, e) in enumerate(zip(features, ends)):
        w = ways.get(f["properties"]["id"])
        if not w or not w.get("nodes"):
            continue
        for j, k in enumerate(e):
            if k == "open":
                out[(i, j)] = w["nodes"][0 if j == 0 else -1]
    return out


def refine_open_ends(features, ends, ways, doc):
    """Replace 'open' with 'structure' / 'continues' where OSM says what is
    there; record the structure word on the feature (`se`). Pure on `doc`."""
    cable_ids = {f["properties"]["id"] for f in features}
    nodes = open_end_nodes(features, ends, ways)
    ends = [list(e) for e in ends]
    for (i, j), nid in nodes.items():
        c = features[i]["geometry"]["coordinates"]
        kind, word = classify_open_end(nid, c[0] if j == 0 else c[-1], doc, cable_ids)
        if kind == "structure":
            ends[i][j] = "structure"
            se = features[i]["properties"].setdefault("se", [])
            if word not in se:
                se.append(word)
        elif kind == "continues":
            ends[i][j] = "continues"
    return [tuple(e) for e in ends]


# ── assemble ────────────────────────────────────────────────────────────────
def build(ways, rels, osm_meta, cache_dir=None, with_wikidata=True):
    feats, dropped_no_geom = [], 0
    for el in ways.values():
        feat, reason = way_to_feature(el)
        if feat is None:
            if reason == "no_geometry":
                dropped_no_geom += 1
            continue
        feats.append(feat)
    feats.sort(key=lambda f: f["properties"]["osm_id"])
    if len(feats) > MAX_FEATURES:
        raise SystemExit(f"{len(feats)} features exceed the declared cap {MAX_FEATURES}: tile the layer (PMTiles)")

    # systems: the first named parent relation per way (stable: lowest rel id)
    w2r = way_relations(rels)
    systems, sys_index = [], {}
    for r in sorted(rels.values(), key=lambda r: r["id"]):
        s = relation_system(r)
        if s:
            sys_index[r["id"]] = len(systems)
            systems.append(s)
    way_sys = {}
    for wid, rids in w2r.items():
        for rid in sorted(rids):
            if rid in sys_index:
                way_sys[wid] = sys_index[rid]
                break

    # Wikidata: explicit tags on ways and systems only
    wikidata = {}
    wd_meta = {"activated": with_wikidata}
    if with_wikidata:
        qids, pages = set(), set()
        for f in feats:
            q, p = explicit_wikidata_refs(f["properties"]["tags"])
            qids.update(q)
            pages.update(p)
        for s in systems:
            q, p = explicit_wikidata_refs(s)
            qids.update(q)
            pages.update(p)
        title_qid = resolve_wikipedia_titles(pages, cache_dir)
        all_qids = qids | set(title_qid.values())
        ents = fetch_entities(all_qids, "labels|claims", cache_dir, "ent")
        raw = {q: wikidata_facts(e) for q, e in ents.items()}
        ref_ids = {i for f in raw.values() for k in ITEM_PROPS.values() for i in f.get(k, [])}
        lab_ents = fetch_entities(ref_ids, "labels", cache_dir, "lab") if ref_ids else {}
        labels = {q: ((e.get("labels") or {}).get("en") or {}).get("value") for q, e in lab_ents.items()}
        wikidata = {q: label_facts(f, labels) for q, f in raw.items()}
        # wikipedia tags resolve into the same QID map: write the resolved QID
        # back as the feature/system `wd` only where no explicit wikidata tag
        for f in feats:
            t = f["properties"]["tags"]
            if not t.get("wikidata"):
                _, p = explicit_wikidata_refs(t)
                for page in p:
                    if page in title_qid:
                        t["wikidata"] = title_qid[page]
                        break
        for s in systems:
            if not s.get("wikidata"):
                _, p = explicit_wikidata_refs(s)
                for page in p:
                    if page in title_qid:
                        s["wikidata"] = title_qid[page]
                        break
        wd_meta.update({"explicit_qids": len(qids), "wikipedia_tags": len(pages),
                        "wikipedia_resolved": len(title_qid), "items": len(wikidata)})
        # keep only the first QID of a semicolon list on the compact feature
    for f in feats:
        t = f["properties"]["tags"]
        if t.get("wikidata"):
            q, _ = explicit_wikidata_refs({"wikidata": t["wikidata"]})
            if q:
                t["wikidata"] = q[0]
            else:
                del t["wikidata"]
    for s in systems:
        if s.get("wikidata"):
            q, _ = explicit_wikidata_refs({"wikidata": s["wikidata"]})
            if q:
                s["wikidata"] = q[0]
            else:
                del s["wikidata"]

    out_feats = [compact_feature(f, way_sys.get(f["properties"]["osm_id"])) for f in feats]
    return out_feats, systems, wikidata, {"dropped_no_geometry": dropped_no_geom, "wikidata": wd_meta}


def summarize(features, systems, wikidata):
    by_type = {t: {"segments": 0, "km": 0.0} for t in CABLE_TYPES}
    named = with_system = status_disused = status_planned = with_wd = 0
    for f in features:
        p = f["properties"]
        b = by_type[p["t"]]
        b["segments"] += 1
        b["km"] += line_km(f["geometry"]["coordinates"])
        if p.get("n") or p.get("s") is not None:
            named += 1
        if p.get("s") is not None:
            with_system += 1
        if p.get("st") == "disused":
            status_disused += 1
        if p.get("st") == "planned":
            status_planned += 1
        wd = p.get("wd") or (systems[p["s"]].get("wikidata") if p.get("s") is not None else None)
        if wd and wd in wikidata:
            with_wd += 1
    for b in by_type.values():
        b["km"] = round(b["km"])
    return {
        "count": len(features),
        "approx_total_km": round(sum(b["km"] for b in by_type.values())),
        "by_type": by_type,
        "named_segments": named,
        "segments_in_a_named_system": with_system,
        "disused_segments": status_disused,
        "planned_segments": status_planned,
        "segments_with_wikidata_facts": with_wd,
        "systems": len(systems),
        "wikidata_items": len(wikidata),
    }


def end_stats(features, ends, groups):
    """How many ways stop in open water, and how much mapped length they carry."""
    kinds = {"land": 0, "joined": 0, "structure": 0, "continues": 0, "open": 0}
    ways_open = km_open = 0
    total_km = 0.0
    for f, e in zip(features, ends):
        for k in e:
            kinds[k] += 1
        L = line_km(f["geometry"]["coordinates"])
        total_km += L
        if "open" in e:
            ways_open += 1
            km_open += L
    return {
        "ends": kinds,
        "ways_with_open_end": ways_open,
        "km_with_open_end": round(km_open),
        "share_km_with_open_end": round(km_open / total_km, 3) if total_km else 0,
        "group_count": len(groups),
        "segments_in_groups": sum(g["sec"] for g in groups),
    }


TYPE_WORDS = {
    "fibre": "fibre-optic telecom", "telephone": "telephone/telegraph telecom",
    "telecom": "telecom (medium not tagged)", "power": "power", "other": "mooring or ferry guide cable",
    "untagged": "type not tagged",
}


def registry_description(stats):
    """The layers.json description, generated from the written file's counts."""
    bt = stats["by_type"]
    parts = ", ".join(f"{TYPE_WORDS[t]} {bt[t]['segments']:,}" for t in CABLE_TYPES)
    return (
        f"{stats['count']:,} submarine cable segments worldwide (~{stats['approx_total_km']:,} km mapped) from "
        "OpenStreetMap's seamark:type=cable_submarine tag, each coloured by a cable type decoded from its "
        f"catalogued tags only (scripts/submarine_cables_build.py decode table): {parts}. Power "
        "interconnectors are their own class; 'type not tagged' is drawn, never hidden or guessed. Disused "
        "segments are dashed, planned (proposed / under construction) dotted. "
        f"{stats['named_segments']:,} segments carry a name (their own or their OSM system relation's); "
        f"{stats['segments_with_wikidata_facts']:,} link to a Wikidata item through an explicit wikidata/"
        "wikipedia tag (CC0: length, in-service year, owners, ends where the item states them; never matched "
        "by name). "
        + (f"SECTION ENDS: {stats['ways_with_open_end']:,} segments ({stats['share_km_with_open_end']:.0%} of "
           "mapped km) stop in open water because the source maps only the charted section (often one coastal "
           "state's notice); those ends carry a 'mapped section ends here, cable continues' symbol and no route "
           "is drawn past them. " if "ways_with_open_end" in stats else "")
        + "HONEST COVERAGE CAVEAT: OSM's cable mapping is heavily skewed to Europe/NE-Atlantic; "
        "sparse elsewhere is mapping completeness, not an absence of cables (TeleGeography's public map cites "
        "over 1.5 million km in service). RAW overlay, no predictive claim, no ladder gating."
    )


SOURCE_LINE = "EMODnet Human Activities cables actual routes (CC BY 4.0, European waters) first; OpenStreetMap seamark:type=cable_submarine + parent relations (© OpenStreetMap contributors, ODbL) with Wikidata facts (CC0) joined by explicit tag only; TeleGeography's last open release (2022, CC BY-NC-SA 3.0, NON-COMMERCIAL) for attributes, landing stations and schematic routes only where neither charts the cable; one line per cable (scripts/submarine_cables_build.py + scripts/submarine_cables_merge.py) — NOT NOAA MarineCadastre or EMODnet schematic routes"


def registry_fields(stats):
    return {
        "name": "Submarine cables (telecom & power)",
        # the layer's three sources since 2026-12-15 (scripts/submarine_cables_merge.py adds the
        # EMODnet routes and the TeleGeography 2022 release on top of this file)
        "source": SOURCE_LINE,
        "description": registry_description(stats),
    }


def rewrite_registry_text(text, fields):
    """Replace ONLY the given string fields of the submarine_cables entry, line
    by line, so the rest of layers.json (a shared file) stays byte-identical."""
    start = text.index('"id": "submarine_cables"')
    end = text.index("\n  }", start)
    block = text[start:end]
    for key, value in fields.items():
        pat = re.compile(r'(\n\s*"' + re.escape(key) + r'": )"(?:[^"\\]|\\.)*"')
        if not pat.search(block):
            raise SystemExit(f"layers.json submarine_cables entry has no {key!r} line")
        block = pat.sub(lambda m: m.group(1) + json.dumps(value, ensure_ascii=False), block, count=1)
    out = text[:start] + block + text[end:]
    json.loads(out)  # still valid JSON
    return out


def write_registry(stats, path=LAYERS_JSON):
    with open(path) as f:
        text = f.read()
    with open(path, "w") as f:
        f.write(rewrite_registry_text(text, registry_fields(stats)))


def build_secondary():
    """location=underwater / submarine=yes secondary tags: NOT ACTIVATED.
    Verified live 2026-08-13/14 (see git history of this file): 18 and 13 extra
    telecom ways respectively, too few to justify the added query; the bare
    submarine=yes set is ~85% pipelines."""
    return [], {
        "count": 0,
        "activated": False,
        "reason": ("Verified live 2026-08-13/14: location=underwater+communication minus the primary tag = 18 "
                   "ways globally (0.24% of primary); submarine=yes+communication minus primary = 13 ways on two "
                   "independent Overpass mirrors (~10 genuinely submarine); 85% of the raw 1,297-way "
                   "submarine=yes set is pipelines. Too small to wire in."),
    }


DATASET_ID = "submarine_cables"
OUT_REL = "client/public/cables/submarine_cables.json"


def manifest_inputs(doc):
    """What the dataset manifest (scripts/dataset_manifest.py) records about a written file: read only
    from the file's own fields, never typed by hand."""
    by_type = doc.get("by_type") or {}
    coverage = {"approx_total_km": doc.get("approx_total_km") or 0, "named_segments": doc.get("named_segments") or 0,
                "systems": len(doc.get("systems") or []), "wikidata_items": doc.get("wikidata_items") or 0}
    for t, v in by_type.items():
        coverage[f"by_type.{t}.segments"] = v.get("segments", 0)
        coverage[f"by_type.{t}.km"] = v.get("km", 0)
    wd = (doc.get("sources") or {}).get("wikidata") or {}
    sources = [{"id": "osm", "name": "OpenStreetMap (Overpass, seamark:type=cable_submarine + rel(bw))",
                "as_of": doc.get("osm_base"), "licence": "ODbL 1.0", "commercial_use": True, "share_alike": True}]
    if wd.get("activated"):
        sources.append({"id": "wikidata", "name": "Wikidata (explicit wikidata/wikipedia tags only)",
                        "as_of": doc.get("retrieved_date"), "licence": "CC0 1.0", "commercial_use": True,
                        "share_alike": False, "feature_count": wd.get("items")})
    facts = ((doc.get("sources") or {}).get("enrichment") or {}).get("facts")
    if facts:
        sources.append({"id": "wikipedia", "name": "English Wikipedia cable infoboxes (facts only, through each item's sitelink)",
                        "as_of": facts.get("retrieved"), "licence": "CC BY-SA 4.0", "commercial_use": True,
                        "share_alike": True, "feature_count": facts.get("wikipedia_facts")})
        sources.append({"id": "fcc", "name": "FCC DA 25-1072, circuit capacity data at 31 Dec 2024",
                        "as_of": "2025-12-17", "licence": "US government work (public domain)", "commercial_use": True,
                        "share_alike": False, "feature_count": facts.get("fcc"),
                        # an annual report: its newest edition is as new as this source gets, so it does not
                        # set the dataset's clock (scripts/dataset_manifest.py, a source with its own limit).
                        # 18 months = one publication cycle plus six: past that a newer edition should exist.
                        "max_age_h": 13140,
                        "max_age_note": "published once a year; stale once a newer edition should exist (18 months)"})
        coverage["wikipedia_facts"] = facts.get("wikipedia_facts") or 0
        coverage["fcc_joins"] = facts.get("fcc") or 0
    return {"sources": sources,
            "licence": "ODbL 1.0 (OpenStreetMap); CC0 (Wikidata)" + ("; CC BY-SA 4.0 (Wikipedia facts); public domain (FCC)" if facts else ""),
            "attribution": doc.get("attribution"), "feature_count": len(doc.get("features") or []),
            "coverage": coverage}


def write_committed_manifest(override_reason=None):
    """--manifest-only: record the manifest of the file as committed (no fetch, no data change)."""
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    with open(OUT) as f:
        doc = json.load(f)
    m, changed = dm.manifest_for_committed(DATASET_ID, [OUT_REL], built_at=doc["retrieved_date"],
                                           builder_script="scripts/submarine_cables_build.py", override_reason=override_reason,
                                           **manifest_inputs(doc))
    if changed:
        dm.record(m)
    return m, changed



# ── enrich the committed file in place (no 72-tile refetch) ────────────────
# A full rebuild refetches every Overpass tile (hours when the one working
# mirror is busy, 2026-12-08). Stages that only ADD facts to ways already in the
# file run against the committed file instead: `--enrich-existing`. The OSM
# snapshot (osm_base) and every geometry stay as they are; the stage records
# itself in `sources.enrichment`, so a reader can see what was added and when.
def chart_source_query(way_ids):
    return "[out:json][timeout:300];way(id:" + ",".join(str(int(w)) for w in sorted(way_ids)) + ");out tags;"


def apply_chart_sources(doc, way_tags):
    """Set `src` on every way with an open-water end from that way's own OSM
    source tag (chart_source); remove a stale `src` anywhere else. Returns the
    number of ways that carry one."""
    n = 0
    for f in doc["features"]:
        p = f["properties"]
        p.pop("src", None)
        if not p.get("oe"):
            continue
        tags = way_tags.get(p["id"]) or {}
        src = chart_source(tags.get("source") or tags.get("seamark:source"))
        if src:
            p["src"] = src
            n += 1
    return n


FEATURE_SOURCE = {"osm": "OpenStreetMap way (seamark:type=cable_submarine)"}


def stamp_provenance(doc):
    """Tileset contract v1 section 3: every feature carries `source` (an id of
    doc["source_ids"]) and `confidence` (source | derived | approximate). An OSM
    way is drawn as the source states it: source "osm", confidence "source"."""
    for f in doc["features"]:
        p = f["properties"]
        p.setdefault("source", "osm")
        p.setdefault("confidence", "source")
    doc["source_ids"] = dict(FEATURE_SOURCE)


def enrich_facts(doc, cache_dir=None):
    """Stage 2 (Part 3 item 2): Wikipedia infobox facts and FCC records joined
    to the file's Wikidata items (scripts/submarine_cables_enrich.py)."""
    sys.path.insert(0, HERE)
    import submarine_cables_enrich as E
    sl = E.fetch_sitelinks(set(doc.get("wikidata", {})), lambda params, key: _wd_get(params, cache_dir, key))
    wt = E.fetch_wikitext([v.get("enwiki") for v in sl.values()], USER_AGENT, cache_dir)
    fcc = E.parse_fcc_report(E.fetch_fcc_text(USER_AGENT, cache_dir))
    counts = E.enrich(doc, sl, wt, fcc)
    counts.update({"fcc_rows_in_report": len(fcc), "retrieved": RETRIEVED,
                   "wikipedia_source": "English Wikipedia infobox facts (CC BY-SA 4.0), through each item's own sitelink",
                   "fcc_source": E.FCC_REPORT_ID + " " + E.FCC_REPORT_URL + " (US government work, public domain)",
                   "fcc_join": "exact normalised name: the FCC cable name equals one item's label/alias/enwiki title, "
                               "and no other FCC row claims that item (confidence: derived)"})
    return counts


def country_iso_table(doc, countries_fc):
    """{Natural Earth name: ISO 3166-1 alpha-2} for every country the file's ends
    reach (`lc` on features, `cc` on groups): the card's link-outs to each landing
    country's IODA / Cloudflare Radar page. ISO_A2_EH first (Natural Earth's
    'everything has a code' column, e.g. France and Norway, whose ISO_A2 is -99)."""
    names = {c for f in doc["features"] for c in f["properties"].get("lc", [])}
    names |= {c for g in doc.get("groups", []) for c in g.get("cc", [])}
    out = {}
    for f in (countries_fc or {}).get("features", []):
        pr = f.get("properties") or {}
        name = pr.get("NAME_EN") or pr.get("NAME")
        if name in names:
            for k in ("ISO_A2_EH", "ISO_A2"):
                v = pr.get(k)
                if isinstance(v, str) and re.fullmatch(r"[A-Z]{2}", v):
                    out[name] = v
                    break
    return dict(sorted(out.items()))


ATTRIBUTION = ("© OpenStreetMap contributors, ODbL; Wikidata (CC0); Wikipedia infobox facts (CC BY-SA 4.0); "
               "FCC records (public domain)")


def enrich_existing(path=OUT, cache_dir=None, facts=True, publish=None):
    """Add facts to the committed file. With `publish` (the CLI path) the result is written as a
    candidate and handed to the shrink guard, exactly like a full build; without it (tests) the
    file at `path` is rewritten in place."""
    with open(path) as f:
        doc = json.load(f)
    ids = {f["properties"]["id"] for f in doc["features"] if f["properties"].get("oe")}
    cache = os.path.join(cache_dir, "way_source_tags.json") if cache_dir else None
    if cache and os.path.exists(cache):
        with open(cache) as f:
            res = json.load(f)
    else:
        res, _ = overpass(chart_source_query(ids))
        if cache:
            with open(cache, "w") as f:
                json.dump(res, f)
    way_tags = {el["id"]: el.get("tags") or {} for el in res.get("elements", []) if el.get("type") == "way"}
    n = apply_chart_sources(doc, way_tags)
    enr = doc.setdefault("sources", {}).setdefault("enrichment", {})
    if facts:
        enr["facts"] = enrich_facts(doc, cache_dir)
        enr.pop("missing_cables", None)  # its own dataset now: scripts/submarine_cables_approx_build.py
        doc["attribution"] = ATTRIBUTION
    stamp_provenance(doc)
    doc["country_iso"] = country_iso_table(doc, load_natural_earth(cache_dir).get("countries"))
    enr.update({
        "chart_sources": {"ways_with_open_end": len(ids), "ways_naming_a_source": n,
                          "fetched_osm_base": (res.get("osm3s") or {}).get("timestamp_osm_base"),
                          "retrieved": RETRIEVED,
                          "meaning": "src = the way's own OSM source tag (the chart or notice it was drawn from), "
                                     "only on ways whose mapped section stops at sea"}})
    target = path + ".candidate" if publish else path
    with open(target, "w") as f:
        json.dump(doc, f, separators=(",", ":"), ensure_ascii=False)
    if publish:
        publish(doc, target)
    return n, len(ids)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--enrich-existing", action="store_true",
                    help="add facts to the committed file's ways (chart sources) without refetching the tiles")
    ap.add_argument("--cache", help="directory for Overpass tile / Wikidata batch caches (resumable)")
    ap.add_argument("--registry", action="store_true", help="rewrite the layers.json description from the counts")
    ap.add_argument("--no-wikidata", action="store_true")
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
    if args.enrich_existing:
        published = {}
        n, total = enrich_existing(OUT, args.cache, publish=lambda d, tmp: published.update(m=publish_build(d, tmp, args)))
        m = published["m"]
        print(json.dumps({"written": OUT, "version": m["version"], "guard": m["guard"],
                          "artifact_bytes": os.path.getsize(OUT), "ways_with_open_end": total,
                          "ways_naming_a_chart_source": n}, indent=2))
        return

    ways, rels, osm_meta = fetch_tiles(args.cache)
    features, systems, wikidata, bmeta = build(ways, rels, osm_meta, args.cache, not args.no_wikidata)
    ne = load_natural_earth(args.cache)
    land = LandIndex([ne["land"], ne["islands"]], ne["countries"])
    ends = classify_ends(features, land)
    ctx_nodes = open_end_nodes(features, ends, ways)
    if ctx_nodes:
        ctx = fetch_end_context(set(ctx_nodes.values()), args.cache)
        ends = refine_open_ends(features, ends, ways, ctx)
    roots = group_systems(features, systems)
    groups, open_points = build_groups(features, systems, wikidata, ends, roots, land)
    stats = summarize(features, systems, wikidata)
    stats.update(end_stats(features, ends, groups))
    _, secondary_meta = build_secondary()
    doc = {
        "type": "FeatureCollection",
        "_doc": (
            "Submarine cables (telecom and power), OpenStreetMap seamark:type=cable_submarine plus the "
            "relations those ways belong to (© OpenStreetMap contributors, ODbL), with Wikidata facts (CC0) "
            "joined only through explicit wikidata/wikipedia tags. Feature keys: t cable type, tb the tag that "
            "decided it, st status, id OSM way id, n name, s index into `systems`, op operator, ow owner, v "
            "voltage, ci circuits, cb cables, hz frequency, cap capacity, len length tag, sd/ed "
            "start/end date, wd Wikidata QID (key into `wikidata`), wp wikipedia tag, km mapped length, oe "
            "number of ends where the mapped section stops in open water, lc countries its landed ends reach "
            "(Natural Earth), g index into `groups` (a cable system of 2+ mapped sections), src the way's own OSM "
            "source tag (the chart or notice it was drawn from; only on a way whose mapped section stops at sea). "
            "RAW overlay, no ladder "
            "gating. OSM mapping completeness is heavily skewed to Europe/NE-Atlantic. Compiled by "
            f"scripts/submarine_cables_build.py. Global reference for scale: {TELEGEOGRAPHY_TOTAL_KM_CITATION}."
        ),
        "retrieved_date": RETRIEVED,
        "osm_base": osm_meta.get("osm_base"),
        "attribution": "© OpenStreetMap contributors, ODbL; Wikidata (CC0)",
        "type_order": list(CABLE_TYPES),
        **stats,
        "sources": {
            "primary": {"tag": "seamark:type=cable_submarine", "relations": "rel(bw)", "tiles": osm_meta["tiles"],
                        "mirrors": osm_meta["mirrors"], "dropped_no_geometry": bmeta["dropped_no_geometry"],
                        "dropped_power_tagged": 0},
            "secondary": secondary_meta,
            "wikidata": bmeta["wikidata"],
        },
        "end_rule": {"land_km": LAND_KM, "join_km": JOIN_KM,
                     "land_source": "Natural Earth 10m land + minor islands (public domain), build-time only",
                     "structure_m": STRUCTURE_M,
                     "meaning": ("an end at sea is first checked against OSM: an end on (or within "
                                 f"{STRUCTURE_M} m of) a turbine, platform or offshore substation is a real end "
                                 "('structure'); an end node shared with a non-charted OSM power/telecom way "
                                 "'continues'; only what remains is 'open': the SOURCE's mapped section stops in "
                                 "open water and the cable continues along a route our source does not hold")},
        "systems": systems,
        "groups": groups,
        "open_ends": open_points,
        "wikidata": wikidata,
        "features": features,
    }
    if not args.no_wikidata:
        doc["sources"]["enrichment"] = {"facts": enrich_facts(doc, args.cache)}
        doc["attribution"] = ATTRIBUTION
    stamp_provenance(doc)
    doc["country_iso"] = country_iso_table(doc, ne.get("countries"))
    # the candidate is written beside the served file and replaces it only once the shrink guard passes
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".candidate"
    with open(tmp, "w") as f:
        json.dump(doc, f, separators=(",", ":"), ensure_ascii=False)
    m = publish_build(doc, tmp, args)
    if args.registry:
        write_registry(stats)
    print(json.dumps({"written": OUT, "version": m["version"], "guard": m["guard"]["verdict"],
                      "artifact_bytes": os.path.getsize(OUT), **stats, "sources": doc["sources"]}, indent=2))


def publish_build(doc, tmp, args):
    """Hand the written candidate to the dataset manifest's shrink guard (scripts/dataset_manifest.py).
    A refused build is kept (not published) and the script exits non-zero with the reason."""
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=dm.utc_now_iso(),
                              builder_script="scripts/submarine_cables_build.py", reject_dir=args.cache or None,
                              override_reason=args.allow_shrink, **manifest_inputs(doc))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']}); the served file is unchanged; "
                         f"candidate kept in {m['rejected_candidate_dir']}. A real upstream shrink: re-run with "
                         "--allow-shrink \"<what happened upstream>\".")
    return m


if __name__ == "__main__":
    main()
