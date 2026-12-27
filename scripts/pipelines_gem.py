#!/usr/bin/env python3
"""
Owner and service status for pipeline lines, from Global Energy Monitor's
pipeline trackers (datacore/gem/{gas,oil_ngl}_pipelines.json).

WHY: the sources the pipelines layer draws (EIA, OpenStreetMap) publish routes
and operators, but EIA publishes no per-line status and almost no OSM pipeline
carries an owner or a lifecycle tag. GEM's trackers publish owner, parent and
status per pipeline segment, but no route in the release we hold. This module
joins the two by NAME, COUNTRY and COMMODITY. No route is taken from GEM.

LICENCE: GEM's data is CC BY 4.0, but its download form asks for a
non-commercial promise (research/wishlist.md 2026-12-07, licence flag; the
owner's decision). So everything GEM contributes is kept apart: the tiles carry
only `gs` (status class) and `gk` (index into pipelines_gem.json), and that side
file holds every other GEM value. Rebuilding with no GEM files removes it all.

THE JOIN (a line gets GEM facts only when every rule holds):
  1. the line's own name (EIA gas lines have none: their operator, which EIA
     names after the pipeline system) equals a GEM pipeline name, other-language
     name or listed alternative name, after dropping accents, punctuation,
     company suffixes and the commodity words rule 3 already checks; or it is
     in EIA_ALIASES below, a table read line by line by hand;
  2. GEM lists the pipeline in a country the drawn line runs through, and only
     those segments are used;
  3. the commodity agrees (gas with gas; crude, oil, products and NGL with
     GEM's oil / NGL tracker);
  4. exactly one GEM pipeline fits. Two candidates = no join.
STATUS: only segments that were built count (operating, idle, mothballed,
retired). All agree -> that status. They differ -> "mixed": the card says so and
the line stays "not stated". None built (proposed, cancelled) -> no status.
The drawn source's own lifecycle field always wins over GEM's.

Pure functions; no network. Tests: test_pipelines_gem.py
"""
import json
import os
import re
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEM_FILES = {"gas": os.path.join(ROOT, "datacore", "gem", "gas_pipelines.json"),
             "oil": os.path.join(ROOT, "datacore", "gem", "oil_ngl_pipelines.json")}
ADMIN0 = os.path.join(ROOT, "datacore", "boundaries", "ne_110m_admin0.json")

BUILT = {"operating": "operating", "idle": "shut_in", "mothballed": "shut_in", "retired": "abandoned"}
FAMILY = {"gas": "gas", "crude": "oil", "oil": "oil", "products": "oil", "ngl": "oil", "oil_gas": None,
          "co2": None, "hydrogen": None, "unstated": None}

# within GEM's oil / NGL tracker, the tracker's own Fuel value each drawn commodity may join (crude never joins an NGL line)
FUELS = {"crude": {"Oil"}, "oil": {"Oil"}, "products": {"Oil", "NGL"}, "ngl": {"NGL"}, "gas": {"Gas"}}

# words that never identify a pipeline: the noun itself, company suffixes, articles, and the commodity (rule 3)
_DROP = set("""
pipeline pipelines pipe line lines system systems sys network project projects co company corp corporation inc llc lp ltd
the of and de del la el los las do da di du des der a
gas natural nat ngl lpg crude oil petroleum products product refined ethane condensate y grade
gasoducto oleoducto poliducto gasoduto gasduto oleoduto gazoduc oleoduc pipeline gasdotto oleodotto erdgasleitung gasleitung
erdgas rohrleitung ropociag gazociag rurociag plynovod ropovod
магистральныи магистральный газопровод нефтепровод нефтепродуктопровод продуктопровод газопроводы трубопровод
газопровід нафтопровід boru hatti dogalgaz dogal gaz petrol ham
""".split())
_ABBREV = {"trans": "transmission", "transportation": "transmission", "pl": "pipeline", "distr": "distribution",
           "am": "america", "intl": "international", "pipeine": "pipeline"}
# a key that is only one of these names a place, not a pipeline
_TOO_GENERIC = set("""
texas oklahoma louisiana kansas colorado wyoming montana california mississippi alabama georgia florida carolina michigan
ohio illinois indiana kentucky virginia pennsylvania mexico alberta canada ontario quebec china russia india iran iraq
north south east west northern southern eastern western central midwest gulf coast main mainline trunk loop lateral
connector transmission distribution gathering energy interstate intrastate houston pipeline лупинг перемычка отвод газ
""".split())

# EIA names the operator (gas) or a short system name (liquids) in its own shorthand. Each row was read by hand against
# GEM's pipeline list on 2026-12-27: same system, spelled differently. Left out when in doubt.
EIA_ALIASES = {
    ("gas", "Northern Natural Gas Co"): "Northern Natural Gas Pipeline",
    ("gas", "Gulf South Pipeline Co"): "Gulf South Gas Pipeline",
    ("gas", "Texas Eastern Trans Co"): "Texas Eastern Transmission (TETCO) Gas Pipeline",
    ("gas", "Southern Natural Gas Co"): "Southern Natural Gas Pipeline",
    ("gas", "Florida Gas Trans Co"): "Florida Gas Transmission Pipeline",
    ("gas", "Texas Gas Transmission Co"): "Texas Gas Transmission Pipeline",
    ("gas", "Columbia Gulf Pipeline"): "Columbia Gulf Transmission Pipeline",
    ("gas", "Kern River Gas Trans Co"): "Kern River Gas Pipeline",
    ("gas", "Bridgeline Holdings Pipeline LP"): "Bridgeline Gas Pipeline",
    ("gas", "Questar Southern Trails Line"): "Southern Trails Gas Pipeline",
    ("gas", "Sabal Trail Pipeline"): "Sabal Trail Gas Transmission Pipeline",
    ("gas", "Iroquois Gas Trans Co"): "Iroquois Gas Pipeline",
    ("gas", "TransColorado Gas Trans Co"): "TransColorado Gas Pipeline",
    ("gas", "Destin Pipeline Offshore (SHELL)"): "Destin Gas Pipeline",
    ("gas", "Enbridge Pipelines (AlaTenn)"): "AlaTenn Gas Pipeline",
    ("gas", "Maritimes & Northeast PL US"): "Maritimes and Northeast Gas Pipeline",
    ("gas", "ETC Tiger Pipeline"): "Tiger Gas Pipeline",
    ("gas", "Portland Natural Gas PL"): "Portland Natural Gas Transmission System (PNGTS)",
    ("gas", "Southern California Gas Co"): "SoCalGas Pipeline",
    ("gas", "Colorado Interstate Gas Co"): "Colorado Interstate Gas Pipeline",
    ("gas", "Wyoming Interstate PL Co"): "Wyoming Interstate Gas Pipeline",
    ("gas", "Louisiana Intrastate Gas Co"): "Louisiana Intrastate Gas (LIG) Pipeline",
    ("gas", "Houston Pipeline Co"): "Houston Gas Pipeline (HPL) System",
    # renamed companies: EIA keeps the old name, GEM the current one
    ("gas", "WBI Energy Transmission"): "Williston Basin Gas Pipeline",
    ("gas", "Dominion Transmission Co"): "Eastern Gas Transmission and Storage System (EGTS)",
    ("gas", "Questar Pipeline Co"): "MountainWest Gas Pipeline",
    ("gas", "Enogex Inc"): "Enable Oklahoma Instrastate Transmission (EOIT)",
    ("gas", "South Carolina PL Corp"): "Carolina Gas Transmission",
    ("oil", "TransMountain"): "Trans Mountain Oil Pipeline",
    ("oil", "ETCO Pipeline"): "Energy Transfer Crude Oil Pipeline (ETCOP)",
    ("oil", "Portland Pipeline"): "Portland-Montreal Pipe Line",
    ("oil", "Cochin Pipeline"): "Cochin Pipeline System",
    ("oil", "Chapparal"): "Chaparral NGL System",
    ("oil", "Tri-States Mainline"): "Tri-States NGL Pipeline",
    ("oil", "Utopia East"): "Utopia Ethane Pipeline",
    ("oil", "Cajun-Sibon I"): "Cajun-Sibon NGL Pipeline",
}

# OpenStreetMap names in the local language, with a line number, or spelled another way; read by hand the same way
# (2026-12-27). Left out: names that fit two GEM pipelines (西气东输, Ухта — Торжок) or a system GEM splits.
OSM_ALIASES = {
    **{("gas", n): "Nord Stream Gas Pipeline" for n in ("Nord Stream 1", "Северный поток 1A", "Северный поток 1B", "Северный Поток",
                                                         "Газопровод подключения Северного потока 1")},
    **{("gas", n): "Nord Stream 2 Gas Pipeline" for n in ("Nordstream-2", "Nordstream-2 onshore 22")},
    ("gas", "Сила Сибири"): "Power of Siberia Gas Pipeline",
    ("gas", "СРТО — Торжок"): "Northern Tyumen Regions (SRTO)–Torzhok Gas Pipeline",
    ("gas", "Ямбург — Западная граница"): "Progress Gas Pipeline",
    **{("gas", f"Ямбург — Тула {i}"): "Yamburg-Tula Gas Pipeline" for i in (1, 2)},
    **{("gas", f"Ямбург — Елец {i}"): "Yamburg-Yelets Gas Pipeline" for i in (1, 2)},
    ("gas", "Ямбург — Поволжье"): "Yamburg-Volga Region Gas Pipeline",
    **{("gas", f"Уренгой — Центр {i}"): "Urengoy-Center Gas Pipeline" for i in (1, 2)},
    ("gas", "Уренгой — Помары — Ужгород"): "Urengoy-Pomary-Uzhgorod Gas Pipeline",
    **{("gas", f"Пунга — Ухта — Грязовец {i}"): "Punga-Ukhta-Gryazovets Gas Pipeline" for i in (1, 2, 3, 4)},
    **{("gas", f"Грязовец — Выборг {i}"): "Gryazovets-Vyborg Gas Pipeline" for i in (1, 2)},
    **{("gas", f"СРТО — Урал {i}"): "SRTO-Ural Gas Pipeline" for i in (1, 2)},
    ("gas", "Gasoducto Bolivia-Brasil"): "GASBOL Gas Pipeline",
    ("gas", "Gasoducto Nor Andino"): "NorAndino Gas Pipeline",
    ("gas", "KKBMPL GAIL Pipeline"): "Kochi-Koottanad-Bangalore-Mangalore Gas Pipeline",
    ("gas", "Moomba to Adelaide Pipeline System"): "Moomba Adelaide Pipeline System",
    **{("gas", n): "NEL Gas Pipeline" for n in ("Nordeuropäische Erdgasleitung", "Nordeuropäische Erdgasleitung NEL")},
    ("gas", "Carolina Gas Transmission"): "Carolina Gas Transmission",
    ("gas", "Eastern Gas Transmission"): "Eastern Gas Transmission and Storage System (EGTS)",
    **{("gas", n): "Texas Eastern Transmission (TETCO) Gas Pipeline" for n in (
        "Texas Eastern Transmission", "Texas Eastern Transmission - Line 10", "Texas Eastern Transmission - Line 15",
        "Texas Eastern Transmission - Line 25")},
    **{("gas", f"TGT Main Line #{i}"): "Texas Gas Transmission Pipeline" for i in (1, 2, 3)},
    ("gas", "Maritimes and Northeast Pipeline"): "Maritimes and Northeast Gas Pipeline",
    ("oil", "East-West Pipeline"): "East-West Crude Oil Pipeline",   # Saudi Arabia: the country test keeps others out
    ("oil", "ВСТО"): "Eastern Siberia–Pacific Ocean Oil Pipeline",
    ("oil", "Дружба"): "Druzhba Oil Pipeline",
    ("oil", "Сургут — Полоцк"): "Surgut-Gorky-Polotsk Oil Pipeline",
    **{("oil", n): "Uzen-Atyrau-Samara (UAS) Pipeline" for n in ("Узень - Атырау", "Атырау - Самара")},
    ("oil", "Bakü-Tiflis-Ceyhan Petrol Boru Hattı"): "Baku-Tbilisi-Ceyhan Pipeline",
    ("oil", "Oil Pipeline Chad to Kribi"): "Chad–Cameroon Oil Pipeline",
    ("oil", "Oleoducto Nor Peruano"): "Northern Peruvian Oil Pipeline",
    ("oil", "North System Pipeline"): "North System Pipeline",
    ("oil", "Moomba Sydney Ethane Pipeline"): "Moomba to Sydney Ethane Pipeline",
}


def _words(s):
    s = unicodedata.normalize("NFKD", str(s)).lower()
    s = "".join(c for c in s if not unicodedata.combining(c))
    return [_ABBREV.get(w, w) for w in re.findall(r"\w+", s)]


def name_key(s):
    """The comparable form of a pipeline name; "" when nothing identifying is left."""
    ws = [w for w in _words(s) if w not in _DROP]
    if not ws or all(w in _TOO_GENERIC or w.isdigit() for w in ws):
        return ""
    k = " ".join(ws)
    return k if len(k) >= 3 else ""


_LINE_SUFFIX = re.compile(r"\s*[-–—/,(]?\s*\(?(?:main\s+)?line\s*#?\s*\d[\w/.-]*\)?\s*$", re.I)


def name_variants(s):
    """The name, then the name without a trailing "Line 100/2", then without a parenthesis."""
    out = []
    s = str(s or "").strip()
    acronyms = re.findall(r"\(([A-Z][A-Z0-9]{2,})\)", s)   # "... Ethane Pipeline (ATEX)"
    for v in (s, _LINE_SUFFIX.sub("", s), re.sub(r"\([^)]*\)", " ", s), *acronyms):
        k = name_key(v)
        if k and k not in out:
            out.append(k)
    return out


# ── countries ───────────────────────────────────────────────────────────────
_NE_TO_GEM = {"United States of America": "United States", "Bosnia and Herz.": "Bosnia and Herzegovina", "Turkey": "Türkiye",
              "Czechia": "Czech Republic", "Congo": "Republic of the Congo", "Gambia": "The Gambia", "S. Sudan": "South Sudan",
              "Eq. Guinea": "Equatorial Guinea", "Dem. Rep. Congo": "DR Congo"}


def load_countries(path=ADMIN0):
    out = []
    for f in json.load(open(path))["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        nm = f["properties"]["name"]
        for poly in polys:
            ring = poly[0]
            xs, ys = [p[0] for p in ring], [p[1] for p in ring]
            out.append((_NE_TO_GEM.get(nm, nm), min(xs), min(ys), max(xs), max(ys), ring))
    return out


def _inside(x, y, ring):
    c, j = False, len(ring) - 1
    for i in range(len(ring)):
        (xi, yi), (xj, yj) = ring[i][:2], ring[j][:2]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            c = not c
        j = i
    return c


def countries_of(points, countries, pad=0.35):
    """Countries the points fall in. The boundary file is coarse (1:110m), so a point also counts for a
    country it lies within `pad` degrees of (tested at eight points around it)."""
    out = set()
    ring8 = [(0, 0)] + [(pad * a, pad * b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    for x, y in points:
        for nm, x0, y0, x1, y1, ring in countries:
            if nm in out or x < x0 - pad or x > x1 + pad or y < y0 - pad or y > y1 + pad:
                continue
            if any(_inside(x + dx, y + dy, ring) for dx, dy in ring8):
                out.add(nm)
    return out


# ── GEM side ────────────────────────────────────────────────────────────────
def _clean(v):
    v = str(v if v is not None else "").strip()
    return "" if v in ("--", "-", "None", "unknown", "Unknown") else v


def clean_owner(v):
    """"Transneft [100.%]; X [30.00%]" -> "Transneft (100%); X (30%)"."""
    def pct(m):
        n = float(m.group(1).rstrip(".") or 0)
        return f"({n:g}%)"
    v = re.sub(r"\s*\[\s*unknown\s*%\s*\]", "", _clean(v))
    v = "; ".join(re.sub(r"^unknown(?=\s*\[)", "not named", x.strip()) for x in v.split(";") if _clean(x))
    return re.sub(r"\[\s*([\d.]+)\s*%\s*\]", pct, v)


class GemIndex:
    def __init__(self, rows_by_family):
        self.rows, self.idx, self.by_name = [], {}, {}
        for fam, rows in rows_by_family.items():
            for r in rows:
                nm = _clean(r.get("PipelineName"))
                if not nm:
                    continue
                i = len(self.rows)
                self.rows.append((fam, nm, r))
                self.by_name.setdefault((fam, nm), []).append(i)
                names = [nm, r.get("OtherLanguagePrimaryPipelineName")]
                names += re.split(r"[;,]", str(r.get("OtherEnglishNames") or ""))
                for n in names:
                    for k in name_variants(_clean(n)):
                        self.idx.setdefault((fam, k), set()).add(i)
        self.provenance = {}

    def candidates(self, fam, props):
        n, op = props.get("n"), props.get("op")
        if (props.get("s") or props.get("source")) == "eia":
            for nm in (n, op):
                a = EIA_ALIASES.get((fam, nm))
                if a:
                    return self.by_name[(fam, a)], "table"
        elif (fam, n) in OSM_ALIASES:
            return self.by_name[(fam, OSM_ALIASES[(fam, n)])], "table"
        # EIA's gas layers name the operator after the pipeline system and carry no pipeline name
        name = n or (op if (props.get("s") or props.get("source")) == "eia" and fam == "gas" else None)
        for k in name_variants(name) if name else []:
            hit = self.idx.get((fam, k))
            if hit:
                return sorted(hit), "name"
        return [], None

    def match(self, props, line_countries):
        """The GEM facts for one drawn line, or None. A line that touches no country runs wholly at sea: no country
        can contradict the name, so name and fuel decide."""
        fam = FAMILY.get(props.get("c"))
        if not fam:
            return None
        cand, how = self.candidates(fam, props)
        rows = [self.rows[i] for i in cand
                if (how == "table" or self.rows[i][2].get("Fuel") in FUELS[props["c"]]) and (not line_countries or line_countries & {c.strip() for c in re.split(r"[;,]", str(self.rows[i][2].get("CountriesOrAreas") or ""))})]
        if not rows or len({nm for _, nm, _ in rows}) != 1:
            return None
        rows = [r for _, _, r in rows]
        built = [r for r in rows if r.get("Status") in BUILT]
        if not line_countries and not built:
            return None                        # a cancelled project is not what runs at sea under the same name
        out = {"n": _clean(rows[0]["PipelineName"]), "by": how}
        st = sorted({BUILT[r["Status"]] for r in built})
        if any(r.get("Status") == "mixed status" for r in rows) or len(st) > 1:
            out["st"] = "mixed"
            out["words"] = sorted({r["Status"] for r in rows if r.get("Status") in BUILT or r.get("Status") == "mixed status"})
        elif st:
            out["st"] = st[0]
            out["words"] = sorted({r["Status"] for r in built})
        use = built or rows
        ow = sorted({clean_owner(r.get("Owner")) for r in use} - {""})
        pa = sorted({clean_owner(r.get("Parent")) for r in use} - {""})
        if ow:
            out["ow"] = ow
        if pa and pa != ow:
            out["pa"] = pa
        upd = sorted(x for x in (_clean(r.get("LastUpdated"))[:10] for r in use) if x)
        if upd:
            out["upd"] = upd[0] if upd[0] == upd[-1] else [upd[0], upd[-1]]
        wiki = _clean(rows[0].get("Wiki"))
        if wiki.startswith("https://www.gem.wiki/"):
            out["w"] = wiki
        return out


def load_index(files=None):
    files = files or GEM_FILES
    docs = {k: json.load(open(p)) for k, p in files.items() if os.path.exists(p)}
    ix = GemIndex({k: d["pipelines"] for k, d in docs.items()})
    ix.provenance = {k: {"release": d["provenance"].get("release"), "built_at": d["provenance"].get("built_at"),
                         "license": d["provenance"].get("license")} for k, d in docs.items()}
    return ix


def tile_status(props, gem):
    """The GEM status class a tile line carries (`gs`): only where the drawn source states none, and only one GEM
    status fits. The source's own lifecycle field always wins."""
    if not gem or gem.get("st") in (None, "mixed"):
        return None
    own = props.get("status")
    if own is None:
        s = props.get("s")
        own = "unknown" if s == "eia" or (s == "osm" and props.get("st") == "operating") else "stated"
    return gem["st"] if own == "unknown" else None


# ── writing the join into the tiles ─────────────────────────────────────────
TILES = os.path.join(ROOT, "client", "public", "tiles", "pipelines.pmtiles")
SIDE = os.path.join(ROOT, "client", "public", "tiles", "pipelines_gem.json")
META = os.path.join(ROOT, "client", "public", "tiles", "pipelines.meta.json")
SIDE_KEYS = ("n", "st", "words", "ow", "pa", "upd", "w", "by")


class FactTable:
    """The side file's rows: one per distinct set of GEM facts, referenced from the tiles by index (`gk`)."""

    def __init__(self):
        self.rows, self._at = [], {}

    def add(self, gem):
        row = {k: gem[k] for k in SIDE_KEYS if gem.get(k)}
        key = json.dumps(row, sort_keys=True, ensure_ascii=False)
        if key not in self._at:
            self._at[key] = len(self.rows)
            self.rows.append(row)
        return self._at[key]


def side_doc(table, index, km):
    return {
        "_doc": "Owner and service status per pipeline from Global Energy Monitor, joined by name, country and commodity "
                "(scripts/pipelines_gem.py). `facts` is indexed by the tiles' `gk`. Keys: n name in GEM, st status class or "
                "\"mixed\", words GEM's own status words, ow owners, pa parent companies, upd date GEM last updated the row "
                "([oldest, newest] when several), w GEM wiki page, by how the line was matched (name | table).",
        "attribution": "Global Energy Monitor, Global Gas Infrastructure Tracker and Global Oil Infrastructure Tracker",
        "license": "CC BY 4.0; GEM's download form also asks for a non-commercial promise, so remove or clear with GEM "
                   "before the site is sold (research/wishlist.md 2026-12-07)",
        "commercial_ok": None,
        "releases": index.provenance,
        "km": km,
        "facts": table.rows,
    }


def enrich_records(recs, index=None, countries=None):
    """Builder hook (scripts/pipelines_build.py): set `gs` / `gk` on records that carry coords. Returns the FactTable."""
    index, countries, table = index or load_index(), countries or load_countries(), FactTable()
    for r in recs:
        fam = FAMILY.get(r.get("c"))
        if not fam or not index.candidates(fam, r)[0]:
            continue
        cs = r["coords"]
        pts = [cs[0], cs[len(cs) // 4], cs[len(cs) // 2], cs[3 * len(cs) // 4], cs[-1]]
        gem = index.match(r, countries_of(pts, countries))
        if gem:
            r["gk"] = table.add(gem)
            st = tile_status(r, gem)
            if st:
                r["gs"] = st
    return table


def _decode_tile(data):
    import gzip
    from mapbox_vector_tile.Mapbox import vector_tile_pb2 as pb
    t = pb.tile()
    t.ParseFromString(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
    return t


def _value(v):
    for k in ("string_value", "sint_value", "int_value", "uint_value", "double_value", "float_value", "bool_value"):
        if v.HasField(k):
            return getattr(v, k)
    return None


def _strip_own_tags(layer):
    """Drop `gs` / `gk` left by an earlier run, so a second run replaces them (the values are re-derived)."""
    own = {i for i, k in enumerate(layer.keys) if k in ("gk", "gs")}
    if own:
        for f in layer.features:
            keep = [t for i in range(0, len(f.tags), 2) if f.tags[i] not in own for t in (f.tags[i], f.tags[i + 1])]
            if len(keep) != len(f.tags):
                del f.tags[:]
                f.tags.extend(keep)


def _props(layer, feat, vals):
    return {layer.keys[feat.tags[i]]: vals[feat.tags[i + 1]] for i in range(0, len(feat.tags), 2)}


def _first_points(feat, extent, z, x, y):
    """The feature's first point and the end of its first part, in lon/lat (enough to tell the country)."""
    import math
    g, i, cx, cy, pts = feat.geometry, 0, 0, 0, []
    while i < len(g):
        cmd, n = g[i] & 7, g[i] >> 3
        i += 1
        if cmd == 7:
            continue
        for _ in range(n):
            cx += (g[i] >> 1) ^ -(g[i] & 1)
            cy += (g[i + 1] >> 1) ^ -(g[i + 1] & 1)
            i += 2
            pts.append((cx, cy))
    out = []
    for px, py in {pts[0], pts[len(pts) // 2], pts[-1]}:
        X, Y = (x + px / extent) / 2 ** z, (y + py / extent) / 2 ** z
        out.append((X * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * Y))))))
    return out


def annotate_tiles(src=TILES, dst=None, index=None, countries=None):
    """Add `gs` / `gk` to the lines of an already-built archive. Geometry, zoom gates and every existing property are
    left byte for byte as they were; only tags are appended. Returns (FactTable, stats)."""
    import gzip
    from pmtiles.reader import MmapSource, Reader, all_tiles
    from pmtiles.tile import zxy_to_tileid
    from pmtiles.writer import Writer
    index, countries, table = index or load_index(), countries or load_countries(), FactTable()
    memo_cand, points = {}, {}
    with open(src, "rb") as fh:
        rd = Reader(MmapSource(fh))
        header, md = rd.header(), rd.metadata()
        tiles = [(zxy, data) for zxy, data in all_tiles(rd.get_bytes)]
        decoded = []
        for (z, x, y), data in tiles:                      # pass 1: where each distinct line runs
            t = _decode_tile(data)
            decoded.append(((z, x, y), t))
            for ly in t.layers:
                _strip_own_tags(ly)
                vals = [_value(v) for v in ly.values]
                for f in ly.features:
                    p = _props(ly, f, vals)
                    fam = FAMILY.get(p.get("c"))
                    ck = (fam, p.get("s"), p.get("n"), p.get("op"))
                    if ck not in memo_cand:
                        memo_cand[ck] = bool(fam and index.candidates(fam, p)[0])
                    if memo_cand[ck]:
                        k = json.dumps(p, sort_keys=True, ensure_ascii=False)
                        got = points.setdefault(k, set())
                        if len(got) < 40:
                            got.update((round(a, 2), round(b, 2)) for a, b in _first_points(f, ly.extent, z, x, y))
        joined, km = {}, {}
        for k, pts in points.items():
            p = json.loads(k)
            gem = index.match(p, countries_of(sorted(pts), countries))
            if gem:
                joined[k] = (table.add(gem), tile_status(p, gem))
        maxz = header["max_zoom"]
        with open(dst or src + ".candidate", "wb") as out:
            w = Writer(out)
            for (z, x, y), t in decoded:                   # pass 2: append the tags
                for ly in t.layers:
                    vals = [_value(v) for v in ly.values]
                    keyed = [(f, json.dumps(_props(ly, f, vals), sort_keys=True, ensure_ascii=False)) for f in ly.features]
                    hits = [(f, joined[k]) for f, k in keyed if k in joined]
                    if not hits:
                        continue
                    ki = {}
                    for name in ("gk", "gs"):
                        if name not in list(ly.keys):
                            ly.keys.append(name)
                        ki[name] = list(ly.keys).index(name)
                    vi = {}

                    def val(v):
                        if v not in vi:
                            vi[v] = len(ly.values)
                            nv = ly.values.add()
                            if isinstance(v, str):
                                nv.string_value = v
                            else:
                                nv.uint_value = v
                        return vi[v]
                    for f, (gk, gs) in hits:
                        f.tags.extend([ki["gk"], val(gk)])
                        if gs:
                            f.tags.extend([ki["gs"], val(gs)])
                w.write_tile(zxy_to_tileid(z, x, y), gzip.compress(t.SerializeToString(), 9, mtime=0))
            for vl in md.get("vector_layers") or []:
                vl.setdefault("fields", {}).update({"gk": "Number", "gs": "String"})
            w.finalize({k: header[k] for k in ("tile_type", "tile_compression", "min_zoom", "max_zoom", "min_lon_e7", "min_lat_e7",
                                               "max_lon_e7", "max_lat_e7", "center_zoom", "center_lon_e7", "center_lat_e7")}, md)
    # km per class, each distinct line counted once (the tiles repeat a line in every tile it crosses)
    for k, (gk, gs) in joined.items():
        p = json.loads(k)
        d = km.setdefault(p["s"], {"matched": 0.0})
        d["matched"] += p.get("km") or 0
        d[gs or "no_status"] = d.get(gs or "no_status", 0.0) + (p.get("km") or 0)
    stats = {"lines_matched": len(joined), "pipelines": len({r["n"] for r in table.rows}), "max_zoom": maxz,
             "km": {s: {a: round(b) for a, b in d.items()} for s, d in km.items()}}
    return table, stats


def main(argv=None):
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="Join GEM owner/status onto the committed pipeline tiles (no network). "
                                             "Needs `pip install pmtiles mapbox-vector-tile`.")
    ap.add_argument("--allow-shrink", metavar="REASON")
    ap.add_argument("--cache", help="where a build the shrink guard refuses is kept")
    args = ap.parse_args(argv)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pipelines_build as pb
    index = load_index()
    cand = TILES[:-len(".pmtiles")] + ".candidate.pmtiles"
    table, stats = annotate_tiles(TILES, cand, index)
    meta = json.load(open(META))
    meta["gem"] = {**stats, "releases": index.provenance, "joined": pb.date.today().isoformat()}
    meta["tiles_bytes"] = os.path.getsize(cand)
    with open(META + ".candidate", "w") as f:
        json.dump(meta, f, indent=1)
    with open(SIDE + ".candidate", "w") as f:
        json.dump(side_doc(table, index, stats["km"]), f, ensure_ascii=False, separators=(",", ":"))
    pb.publish_build(meta, cand, META + ".candidate", args, side=SIDE + ".candidate")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
