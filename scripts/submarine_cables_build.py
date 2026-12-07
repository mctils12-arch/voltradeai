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
                 "capacity", "length", "location", "start_date", "end_date", "wikidata", "wikipedia")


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
    return {"type": "Feature", "properties": out, "geometry": feat["geometry"]}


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
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                doc = json.loads(r.read().decode())
            if path:
                with open(path, "w") as f:
                    json.dump(doc, f)
            time.sleep(2)
            return doc
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(min(120, 10 * (attempt + 1)))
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
VOLTAGE_UNIT_V = {"Q25250": 1.0, "Q3241121": 1000.0}          # volt, kilovolt
POWER_UNIT_MW = {"Q25236": 1e-6, "Q6982035": 1.0, "Q3332095": 1e-3, "Q2789828": 1000.0}  # W, MW, kW, GW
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
    for pid, key in (("P729", "service_year"), ("P730", "retired_year"), ("P571", "inception_year")):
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
    for v in _claims(ent, "P2109"):
        mw = _quantity(v, POWER_UNIT_MW)
        if mw:
            facts["power_mw"] = round(mw, 1)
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
        "by name). HONEST COVERAGE CAVEAT: OSM's cable mapping is heavily skewed to Europe/NE-Atlantic; "
        "sparse elsewhere is mapping completeness, not an absence of cables (TeleGeography's public map cites "
        "over 1.5 million km in service). RAW overlay, no predictive claim, no ladder gating."
    )


def registry_fields(stats):
    return {
        "name": "Submarine cables (telecom & power)",
        "source": ("OpenStreetMap seamark:type=cable_submarine + parent relations (© OpenStreetMap "
                   "contributors, ODbL) with Wikidata facts (CC0) joined by explicit tag only, compiled by "
                   "scripts/submarine_cables_build.py — NOT NOAA MarineCadastre or TeleGeography (licence gates)"),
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory for Overpass tile / Wikidata batch caches (resumable)")
    ap.add_argument("--registry", action="store_true", help="rewrite the layers.json description from the counts")
    ap.add_argument("--no-wikidata", action="store_true")
    args = ap.parse_args(argv)
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)

    ways, rels, osm_meta = fetch_tiles(args.cache)
    features, systems, wikidata, bmeta = build(ways, rels, osm_meta, args.cache, not args.no_wikidata)
    stats = summarize(features, systems, wikidata)
    _, secondary_meta = build_secondary()
    doc = {
        "type": "FeatureCollection",
        "_doc": (
            "Submarine cables (telecom and power), OpenStreetMap seamark:type=cable_submarine plus the "
            "relations those ways belong to (© OpenStreetMap contributors, ODbL), with Wikidata facts (CC0) "
            "joined only through explicit wikidata/wikipedia tags. Feature keys: t cable type, tb the tag that "
            "decided it, st status, id OSM way id, n name, s index into `systems`, op operator, ow owner, v "
            "voltage, ci circuits, cb cables, hz frequency, cap capacity, len length tag, sd/ed "
            "start/end date, wd Wikidata QID (key into `wikidata`), wp wikipedia tag. RAW overlay, no ladder "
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
        "systems": systems,
        "wikidata": wikidata,
        "features": features,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(doc, f, separators=(",", ":"), ensure_ascii=False)
    if args.registry:
        write_registry(stats)
    print(json.dumps({"written": OUT, "artifact_bytes": os.path.getsize(OUT), **stats,
                      "sources": doc["sources"]}, indent=2))


if __name__ == "__main__":
    main()
