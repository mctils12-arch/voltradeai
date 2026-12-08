#!/usr/bin/env python3
"""
Submarine cables: AUDIT of the committed layer file against independent public
references (Part 3 item 1 of the /data map work order, 2026-12-08).

Read-only. It writes nothing into the repo: a JSON summary goes to --out (keep
it in a scratch directory) and a markdown table to stdout, which is what the
research/experiments.md entry of 2026-12-08 records.

    python3 scripts/submarine_cables_audit.py --cache DIR --out DIR/audit.json

WHAT IT MEASURES
  1. Coverage of the file (client/public/cables/submarine_cables.json): cables
     and km per class, and how many TELECOM cables carry a name, an owner, an
     operator, a system length, a ready-for-service / inception year, named
     landing points, a design capacity. A "cable" is a system group (2+
     sections), else a Wikidata item, else an exact name (per type), else one way.
  2. Reference 1: Wikipedia's "List of international submarine communications
     cables" (CC BY-SA; only the list rows and their article titles are read,
     as facts). Each row is resolved to its Wikidata item through the
     article's own sitelink (pageprops), then compared with the file:
     by Wikidata id (an identifier match), or by exact normalised name. The
     NAME match is an audit figure only; it never joins data (the layer joins
     by explicit identifier only, wishlist 2026-12-07).
  3. Reference 2: Wikidata items that are an instance of "submarine
     communications cable" (Q506572; CC0), found through the Wikidata API's
     own `haswbstatement:P31=Q506572` search (the Query Service was
     rate-limited to 1 request/min on 2026-12-08), and which facts they hold.
  4. Open-water ends (the file's `open_ends`): distance to the nearest coast
     (Natural Earth 10m land + minor islands, public domain), distance to the
     nearest OTHER charted cable, and the chart family each way's own OSM
     `source` tag names (fetched for those ways only). Plus a global count of
     OSM nodes on cable ways tagged as a branching unit, which decides
     whether "a real branching unit" can be told from our source at all.

TeleGeography's data is NOT used or fetched (not licensed to us); its public
headline total is quoted by the build script as a citation only.
"""
import argparse
import collections
import importlib.util
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FILE = os.path.join(ROOT, "client", "public", "cables", "submarine_cables.json")
USER_AGENT = "reference-geography-audit/1.0 (submarine cables layer audit; low volume)"
WIKI_LIST = "List of international submarine communications cables"
WD_CABLE_CLASS = "Q506572"  # submarine communications cable
TELECOM = ("fibre", "telephone", "telecom")
COAST_BINS_KM = ((5, 12), (12, 25), (25, 50), (50, 100), (100, 200), (200, 400), (400, None))
NEAR_CABLE_BINS_KM = ((1, 2), (2, 5), (5, 10), (10, 30), (30, 60), (60, None))

# Chart families named in OSM `source` tags of cable ways (first match wins).
SOURCE_FAMILIES = (
    ("KIS-ORCA (UK fishing-awareness charts)", r"kingfisher|kis-?orca|kisca"),
    ("China MSA navigational notice", r"china msa|msa notice"),
    ("LINZ nautical chart (NZ / Pacific)", r"\blinz\b"),
    ("SIGCables listing (France)", r"sigcables"),
    ("Notice to mariners", r"notices?[- ]to[- ]mariners|\bntm\b|hydro\.gov\.hk|mardep|defensie\.nl|preliminary notice"),
    ("Taiwan navy / maritime notice", r"mnd\.gov\.tw"),
    ("Operator", r"aramco"),
)


def _load_build():
    spec = importlib.util.spec_from_file_location("submarine_cables_build", os.path.join(HERE, "submarine_cables_build.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── 1. coverage of the file ────────────────────────────────────────────────
def system_name(doc, p):
    if p.get("s") is not None:
        return doc["systems"][p["s"]].get("name")
    return p.get("n")


def cable_units(doc):
    """{key: [feature properties]} — one entry per "cable" (see module doc)."""
    units = collections.OrderedDict()
    for f in doc["features"]:
        p = f["properties"]
        if p.get("g") is not None:
            key = ("g", p["g"])
        elif p.get("wd"):
            key = ("wd", p["wd"])
        elif system_name(doc, p):
            key = ("n", system_name(doc, p), p["t"])
        else:
            key = ("w", p["id"])
        units.setdefault(key, []).append(p)
    return units


def unit_facts(doc, props):
    wdd = doc.get("wikidata", {})
    out = dict.fromkeys(("named", "owner", "operator", "length", "service_year", "landing_points", "design_capacity"), False)
    for p in props:
        w = wdd.get(p.get("wd") or "", {})
        s = doc["systems"][p["s"]] if p.get("s") is not None else {}
        out["named"] |= bool(system_name(doc, p) or w.get("label"))
        out["owner"] |= bool(p.get("ow") or s.get("owner") or w.get("owners"))
        out["operator"] |= bool(p.get("op") or s.get("operator") or w.get("operators"))
        out["length"] |= bool(p.get("len") or w.get("length_km"))
        out["service_year"] |= bool(p.get("sd") or s.get("start_date") or w.get("service_year") or w.get("opened_year") or w.get("inception_year"))
        out["landing_points"] |= bool((s.get("from") and s.get("to")) or w.get("connects") or w.get("ends"))
        out["design_capacity"] |= bool(p.get("cap") or w.get("design_gbps"))
    return out


def coverage(doc):
    """Per class: cables, km, and how many carry each fact."""
    units = cable_units(doc)
    classes = {
        "telecom": lambda ps: any(p["t"] in TELECOM for p in ps),
        "power": lambda ps: any(p["t"] == "power" for p in ps),
        "untagged_only": lambda ps: all(p["t"] == "untagged" for p in ps),
        "all": lambda ps: True,
    }
    out = {}
    for name, pick in classes.items():
        sel = [ps for ps in units.values() if pick(ps)]
        row = {"cables": len(sel), "km": round(sum(p.get("km", 0) for ps in sel for p in ps))}
        for ps in sel:
            for k, v in unit_facts(doc, ps).items():
                row[k] = row.get(k, 0) + int(v)
        out[name] = row
    out["telecom_km_by_type"] = {t: round(doc["by_type"][t]["km"]) for t in TELECOM}
    return out


# ── 2/3. references ────────────────────────────────────────────────────────
def parse_wikipedia_list(wikitext):
    """Rows of the list's 'Alphabetic list' section: {title|None, name, desc}."""
    body = wikitext.split("==Alphabetic list==", 1)[-1]
    body = re.split(r"\n==[^=]", body, maxsplit=1)[0]
    rows = []
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("*"):
            continue
        line = re.sub(r"<ref[^>]*/>", "", line)
        line = re.sub(r"<ref.*?</ref>", "", line)
        m = re.match(r"\*\s*\[\[([^\]|]+)(?:\|([^\]]+))?\]\]\s*(.*)", line)
        if m:
            rows.append({"title": m.group(1).strip(), "name": (m.group(2) or m.group(1)).strip(),
                         "desc": re.sub(r"^[\s–\-:]+", "", m.group(3)).strip()})
        else:
            txt = line.lstrip("* ").strip()
            if txt:
                rows.append({"title": None, "name": re.sub(r"\[\[|\]\]", "", re.split(r"\s+[–-]\s+", txt, maxsplit=1)[0]),
                             "desc": txt})
    return rows


def row_status(desc):
    if re.search(r"decommission|abandon|retired|no longer", desc, re.I):
        return "decommissioned"
    if re.search(r"planned|under construction|proposed", desc, re.I):
        return "planned"
    return "listed"


def norm_name(s):
    s = (s or "").lower()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"\b(cable system|cable|submarine|system|the)\b", " ", s)
    return re.sub(r"[^a-z0-9]", "", s)


def file_identifiers(doc):
    """(QIDs, normalised names) the file holds, from ways, systems and groups."""
    qids, names = set(), set()
    for f in doc["features"]:
        p = f["properties"]
        s = doc["systems"][p["s"]] if p.get("s") is not None else {}
        qids.update(q for q in (p.get("wd"), s.get("wikidata")) if q)
        for n in (p.get("n"), s.get("name")):
            if n:
                names.add(norm_name(n))
                first = norm_name(re.split(r"[\s/,;]+", n.strip())[0])
                if len(first) >= 3:
                    names.add(first)
    qids.update(g["wd"] for g in doc.get("groups", []) if g.get("wd"))
    names.discard("")
    return qids, names


def claims(ent, pid):
    return [c["mainsnak"]["datavalue"]["value"] for c in (ent or {}).get("claims", {}).get(pid, [])
            if c.get("mainsnak", {}).get("snaktype") == "value" and "datavalue" in c["mainsnak"]]


ITEM_FACTS = (("owner", ("P127",)), ("operator", ("P137",)), ("length", ("P2043",)),
              ("service_or_inception_year", ("P729", "P571")), ("landing_points", ("P2789", "P559")),
              ("coordinates", ("P625",)), ("design_capacity", ("P2957",)), ("telegeography_id", ("P13628",)))


def item_facts(ent):
    return {k: any(claims(ent, pid) for pid in pids) for k, pids in ITEM_FACTS}


def compare_list(doc, rows, title_qid, entities):
    qids, names = file_identifiers(doc)
    out = collections.Counter()
    detail = []
    for r in rows:
        q = title_qid.get(r["title"]) if r["title"] else None
        ent = entities.get(q) if q else None
        cand = {norm_name(r["name"]), norm_name(r["title"] or "")}
        if ent:
            cand.add(norm_name(((ent.get("labels") or {}).get("en") or {}).get("value")))
            cand |= {norm_name(a["value"]) for a in (ent.get("aliases") or {}).get("en", [])}
        cand.discard("")
        match = "wikidata" if q and q in qids else ("name (audit only)" if cand & names else "none")
        out["rows"] += 1
        out["with_wikidata_item"] += bool(q)
        out[f"match: {match}"] += 1
        out[f"status: {row_status(r['desc'])}"] += 1
        detail.append({"name": r["name"], "title": r["title"], "qid": q, "match": match, "status": row_status(r["desc"])})
    return dict(out), detail


def compare_class(doc, entities, list_qids):
    qids, _ = file_identifiers(doc)
    out = collections.Counter(items=len(entities))
    for q, e in entities.items():
        out["in_file"] += q in qids
        out["enwiki_article"] += bool((e.get("sitelinks") or {}).get("enwiki"))
        for k, v in item_facts(e).items():
            out[k] += v
    union = set(entities) | set(list_qids)
    out["also_in_wikipedia_list"] = len(set(entities) & set(list_qids))
    out["union_of_references"] = len(union)
    out["union_in_file"] = len(union & qids)
    out["file_qids_in_neither_reference"] = len(qids - union)
    return dict(out)


# ── 4. open-water ends ─────────────────────────────────────────────────────
def bin_counts(values, bins):
    out = collections.OrderedDict()
    for lo, hi in bins:
        out[f"{lo}-{hi if hi is not None else 'inf'}"] = sum(1 for v in values if v is not None and v >= lo and (hi is None or v < hi))
    out["none"] = sum(1 for v in values if v is None)
    return out


def source_family(tag):
    if not tag:
        return "no source tag"
    for fam, rx in SOURCE_FAMILIES:
        if re.search(rx, tag, re.I):
            return fam
    return "other"


class CableGrid:
    """Vertices of every way in a 0.5° grid: nearest OTHER cable to a point."""

    def __init__(self, doc, km_between):
        self.km = km_between
        self.grid = collections.defaultdict(list)
        for f in doc["features"]:
            for x, y in f["geometry"]["coordinates"]:
                self.grid[(int(x // 0.5), int(y // 0.5))].append((x, y, f["properties"]["id"]))

    def nearest_other(self, p, way_id, rmax_km=60.0):
        import math
        cx, cy = int(p[0] // 0.5), int(p[1] // 0.5)
        span = int(rmax_km / 55 / max(0.2, math.cos(math.radians(p[1])))) + 1
        best = None
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for x, y, wid in self.grid.get((cx + dx, cy + dy), ()):
                    if wid != way_id:
                        k = self.km(p, (x, y))
                        if k <= rmax_km and (best is None or k < best):
                            best = k
        return best


def open_end_profile(doc, coast_km, cable_grid, way_sources):
    ends = doc.get("open_ends", [])
    coast = [coast_km((e[0], e[1])) for e in ends]
    near = [cable_grid.nearest_other((e[0], e[1]), e[2]) for e in ends]
    ways = sorted({e[2] for e in ends})
    fams = collections.Counter(source_family(way_sources.get(w)) for w in ways)
    by_type = collections.Counter()
    tmap = {f["properties"]["id"]: f["properties"]["t"] for f in doc["features"]}
    for e in ends:
        by_type[tmap.get(e[2], "?")] += 1
    return {"open_ends": len(ends), "ways": len(ways), "by_type": dict(by_type),
            "coast_km": bin_counts(coast, COAST_BINS_KM),
            "nearest_other_cable_km": bin_counts(near, NEAR_CABLE_BINS_KM),
            "way_source_family": dict(fams.most_common())}


def coast_distance_fn(land, B):
    def f(p):
        for r in (25, 50, 100, 200, 400, 800):
            k, _ = B.LandIndex._nearest(land.coast, p, r)
            if k is not None:
                return k
        return None
    return f


# ── network (cached, polite) ───────────────────────────────────────────────
def api_error(body):
    """A MediaWiki/Wikidata JSON answer that is an error object (served with HTTP 200)."""
    head = body[:400].lstrip()
    if not head.startswith(b"{"):
        return False
    try:
        return "error" in json.loads(body) and "query" not in json.loads(body)
    except ValueError:
        return False


def http_get(url, cache_dir, accept=None, data=None, tries=8):
    import hashlib
    key = os.path.join(cache_dir, "audit_" + hashlib.sha1((url + (data or "")).encode()).hexdigest())
    if os.path.exists(key):
        with open(key, "rb") as f:
            return f.read()
    wait = 15
    for _ in range(tries):
        try:
            h = {"User-Agent": USER_AGENT}
            if accept:
                h["Accept"] = accept
            req = urllib.request.Request(url, data=data.encode() if data else None, headers=h)
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
            if api_error(body):  # e.g. Wikidata's "cirrussearch-too-busy-error" arrives as HTTP 200: never cache it
                raise RuntimeError(f"API error: {body[:120]!r}")
            with open(key, "wb") as f:
                f.write(body)
            return body
        except urllib.error.HTTPError as e:  # Wikimedia asks for patience with 429 + Retry-After
            ra = e.headers.get("Retry-After")
            if e.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(min(int(ra) if ra and ra.isdigit() else wait, 120))
            wait *= 2
        except Exception:  # noqa: BLE001
            time.sleep(wait)
            wait *= 2
    raise RuntimeError("gave up: " + url)


def fetch_references(cache_dir):
    api = "https://en.wikipedia.org/w/api.php?"
    wt = json.loads(http_get(api + urllib.parse.urlencode({"action": "parse", "page": WIKI_LIST, "prop": "wikitext",
                                                            "format": "json", "formatversion": 2}), cache_dir))
    rows = parse_wikipedia_list(wt["parse"]["wikitext"])
    titles = sorted({r["title"] for r in rows if r["title"]})
    title_qid = {}
    for i in range(0, len(titles), 50):
        b = titles[i:i + 50]
        q = json.loads(http_get(api + urllib.parse.urlencode({"action": "query", "prop": "pageprops", "ppprop": "wikibase_item",
                                                              "redirects": 1, "titles": "|".join(b), "format": "json",
                                                              "formatversion": 2}), cache_dir))["query"]
        norm = {x["from"]: x["to"] for x in q.get("normalized", [])}
        red = {x["from"]: x["to"] for x in q.get("redirects", [])}
        pq = {p["title"]: (p.get("pageprops") or {}).get("wikibase_item") for p in q["pages"]}
        for t in b:
            x = red.get(norm.get(t, t), norm.get(t, t))
            if pq.get(x):
                title_qid[t] = pq[x]
    wd = "https://www.wikidata.org/w/api.php?"
    class_ids, off = [], 0
    while True:
        d = json.loads(http_get(wd + urllib.parse.urlencode({"action": "query", "list": "search", "srnamespace": 0,
                                                             "srsearch": f"haswbstatement:P31={WD_CABLE_CLASS}", "srlimit": 500,
                                                             "sroffset": off, "srprop": "", "format": "json"}), cache_dir))
        class_ids += [x["title"] for x in d["query"]["search"]]
        if "continue" not in d:
            break
        off = d["continue"]["sroffset"]
    want = sorted(set(title_qid.values()) | set(class_ids))
    ents = {}
    for i in range(0, len(want), 50):
        ents.update(json.loads(http_get(wd + urllib.parse.urlencode({"action": "wbgetentities", "ids": "|".join(want[i:i + 50]),
                                                                     "props": "labels|aliases|claims|sitelinks", "languages": "en",
                                                                     "sitefilter": "enwiki", "format": "json"}), cache_dir))["entities"])
    return rows, title_qid, {q: ents[q] for q in class_ids if q in ents}, ents


def fetch_osm_context(doc, cache_dir):
    ovp = "https://maps.mail.ru/osm/tools/overpass/api/interpreter"
    ways = sorted({e[2] for e in doc.get("open_ends", [])})
    q = "[out:json][timeout:300];way(id:" + ",".join(map(str, ways)) + ");out tags;"
    els = json.loads(http_get(ovp, cache_dir, data=urllib.parse.urlencode({"data": q})))["elements"]
    sources = {e["id"]: (e.get("tags") or {}).get("source") or (e.get("tags") or {}).get("seamark:source") for e in els}
    q2 = ('[out:json][timeout:500];way["seamark:type"="cable_submarine"];node(w)(if: count_tags() > 0);out tags;')
    nodes = json.loads(http_get(ovp, cache_dir, data=urllib.parse.urlencode({"data": q2})))["elements"]
    bu = sum(1 for n in nodes if any(re.search(r"branch(ing)?[ _-]?unit|\bBU\d*\b", f"{k}={v}", re.I) for k, v in (n.get("tags") or {}).items()))
    return sources, {"tagged_nodes_on_cable_ways": len(nodes), "branching_unit_nodes": bu}


def markdown(summary):
    c = summary["coverage"]
    lines = ["| class | cables | km | named | owner | operator | length | RFS/inception | landing points | design capacity |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ("telecom", "power", "untagged_only", "all"):
        r = c[k]
        lines.append(f"| {k} | {r['cables']:,} | {r['km']:,} | {r.get('named', 0)} | {r.get('owner', 0)} | {r.get('operator', 0)} | "
                     f"{r.get('length', 0)} | {r.get('service_year', 0)} | {r.get('landing_points', 0)} | {r.get('design_capacity', 0)} |")
    return "\n".join(lines) + "\n\n" + json.dumps({k: v for k, v in summary.items() if k != "coverage"}, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="directory for fetched references (resumable)")
    ap.add_argument("--out", help="write the JSON summary here (outside the repo)")
    ap.add_argument("--file", default=FILE)
    args = ap.parse_args(argv)
    os.makedirs(args.cache, exist_ok=True)
    with open(args.file) as f:
        doc = json.load(f)
    B = _load_build()
    summary = {"file": {"osm_base": doc.get("osm_base"), "ways": len(doc["features"]), "km": doc.get("approx_total_km")},
               "coverage": coverage(doc)}
    rows, title_qid, class_ents, all_ents = fetch_references(args.cache)
    summary["wikipedia_list"], detail = compare_list(doc, rows, title_qid, all_ents)
    summary["wikidata_class"] = compare_class(doc, class_ents, title_qid.values())
    ne = B.load_natural_earth(args.cache)
    land = B.LandIndex([ne["land"], ne["islands"]])
    sources, osm_nodes = fetch_osm_context(doc, args.cache)
    summary["open_ends"] = open_end_profile(doc, coast_distance_fn(land, B), CableGrid(doc, B.km_between), sources)
    summary["open_ends"].update(osm_nodes)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({**summary, "list_rows": detail}, f, indent=1)
    print(markdown(summary))


if __name__ == "__main__":
    sys.exit(main())
