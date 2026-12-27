#!/usr/bin/env python3
"""
Submarine cables, second and third sources (Mike, 2026-12-15, by voice: "what's
accurate and free ... if we're missing information [add it], we don't need double
of the same thing").

Reads the two committed cable files (only read, never rewritten):
  client/public/cables/submarine_cables.json         OpenStreetMap seamark cables
  client/public/cables/submarine_cables_approx.json  Wikidata/Wikipedia approximate paths
and writes ONE more file the client merges with them:
  client/public/cables/submarine_cables_extra.json

SOURCES, by route accuracy (best first). Licences read at the source 2026-12-15,
recorded in datacore/LICENSING_AUDIT.md and datacore/attributions.json:
  1. EMODnet Human Activities, cables "actual routes" (European waters), the WFS
     layers below, one per data originator. Record-level licence CC BY 4.0.
     NEVER the EMODnet "schematic routes" set (EMODnet's own record says that
     data is TeleGeography's property). SKIPPED: `sigcables` (originator
     "France - SIGCables - Orange ©": a commercial originator whose own terms
     EMODnet tells users to check; none are published, so it is not reused).
  2. OpenStreetMap seamark cables: the committed file, as built by
     scripts/submarine_cables_build.py.
  3. TeleGeography's submarine cable map, its LAST open-data release (CC BY-NC-SA
     3.0, NON-COMMERCIAL), read from the archived copy at
     github.com/stevesong/open_undersea_cable_map (README: "a fork of
     TeleGeography's submarine cable map from when it was last licensed under a
     Creative Commons license in late 2022"; commit pinned in TG_COMMIT). Its
     routes are SCHEMATIC (drawn by hand in Illustrator, per TeleGeography's own
     README), so it is used mainly for ATTRIBUTES (name, owners, suppliers,
     ready-for-service year, length, landing stations); its geometry is drawn
     only where no better source has the cable, labelled "approximate route
     (schematic)". Everything from it carries nc=1 (commercial_ok false).

DEDUPE RULES (geometry plus explicit identifiers; a name is never enough alone):
  * Lines are densified to points every DENSIFY_KM; "A is covered by B within
    T km" means at least COVER_SHARE of A's points lie within T km of a point of
    B's densified line (a directed Hausdorff-style coverage test; the point
    spacing bounds the error at DENSIFY_KM / 2).
  * EMODnet vs OSM, T = EMOD_OSM_TOL_KM: an OSM way covered by the EMODnet
    routes is SUPERSEDED (not drawn; the client hides it; its id and attributes
    stay listed on the EMODnet line that replaced it). An EMODnet route covered
    by the OSM ways that remain is a DUPLICATE and is not drawn (OSM keeps the
    longer continuous section). Partial overlaps keep both.
  * TeleGeography schematic geometry is CLIPPED: a run of its points is drawn
    only where it lies farther than SCHEM_TOL_KM from every drawn better line
    (EMODnet, OSM, and approximate paths not superseded), and only runs longer
    than SCHEM_MIN_KM. So where OSM maps a coastal section and stops at sea, the
    schematic continuation is what is drawn beyond it, and nowhere is the same
    cable drawn twice.
  * An APPROXIMATE path (straight legs, submarine_cables_approx.json) is
    superseded by the TeleGeography line of the same cable, joined by the
    explicit identifier only: the Wikidata item's TeleGeography ID (P13628).
  * ATTRIBUTE JOIN TeleGeography -> OSM / EMODnet section: (a) explicit id: the
    section's Wikidata item states P13628; or (b) geometry AND name: the section
    (telecom or untyped, at least JOIN_MIN_KM long) is covered within
    JOIN_TOL_KM at COVER_SHARE by exactly one TeleGeography cable whose name
    agrees with the section's own name (names_agree). Geometry alone never
    joins (join_by_geometry_and_name says why) and a name alone never joins.
    Each join records its basis; every joined field is shown as
    TeleGeography's (per-field provenance), never merged into the OSM fields.

    python3 scripts/submarine_cables_merge.py [--cache DIR] [--registry] [--allow-shrink REASON]
"""
import argparse
import json
import math
import os
import re
import sys
import urllib.request
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OSM_FILE = os.path.join(ROOT, "client", "public", "cables", "submarine_cables.json")
APPROX_FILE = os.path.join(ROOT, "client", "public", "cables", "submarine_cables_approx.json")
OUT_REL = "client/public/cables/submarine_cables_extra.json"
OUT = os.path.join(ROOT, OUT_REL)
LAYERS_JSON = os.path.join(ROOT, "datacore", "layers.json")
DATASET_ID = "submarine_cables_extra"
BUILDER = "scripts/submarine_cables_merge.py"
USER_AGENT = "voltradeai-reference-geography/2.0 (submarine cables merge)"
RETRIEVED = date.today().isoformat()

EMOD_WFS = ("https://ows.emodnet-humanactivities.eu/wfs?service=WFS&version=2.0.0&request=GetFeature"
            "&typeNames=emodnet:{layer}&outputFormat=application/json&srsName=EPSG:4326")
# layer -> (cable class, originator as EMODnet names it). Decoding per layer below.
EMOD_LAYERS = {
    "pcablesbshcontis": ("power", "Germany, BSH CONTIS"),
    "pcablesshom": ("power", "France, SHOM"),
    "pcablesnve": ("power", "Norway, NVE"),
    "bshcontiscables": ("telecom", "Germany, BSH CONTIS"),
    "cicacables": ("telecom", "Spain, CICA"),
    "shomcables": ("telecom", "France, SHOM"),
    "maltacables": ("telecom", "Malta, IOI-MOC"),
    "ukfibrecables": ("telecom", "United Kingdom, OGA (NSTA)"),
}
EMOD_SKIPPED = {"sigcables": "originator 'France - SIGCables - Orange ©' (commercial; no published reuse terms)"}
EMOD_RECORD = "https://emodnet.ec.europa.eu/geonetwork/srv/eng/catalog.search#/metadata/39ebe289-6a7e-4f00-a2ac-4bfb44e2e6dd"

TG_REPO = "stevesong/open_undersea_cable_map"
TG_COMMIT = "e7903491e73bcac0d0b013b945897d10928483c4"  # 2023-10-23, "corrected urls"
TG_RAW = f"https://raw.githubusercontent.com/{TG_REPO}/{TG_COMMIT}/"
TG_RELEASE = "TeleGeography Submarine Cable Map, last CC BY-NC-SA 3.0 release (late 2022), archived copy " \
             f"github.com/{TG_REPO} at commit {TG_COMMIT[:7]} (2023-10-23)"

DENSIFY_KM = 0.5
COVER_SHARE = 0.8
EMOD_OSM_TOL_KM = 1.0
SCHEM_DENSIFY_KM = 2.0
SCHEM_TOL_KM = 15.0
SCHEM_MIN_KM = 25.0
JOIN_TOL_KM = 10.0
JOIN_MIN_KM = 5.0
NAME_MIN_CHARS = 6
SIMPLIFY_DEG = 0.0005  # ~50 m: EMODnet originators deliver survey-dense vertices (29 MB for 89 lines)
MAX_FEATURES = 6000    # Law IV cap; the client mirrors it as CABLE_EXTRA_MAX_FEATURES
MAX_LANDING = 3000
WORLD_KM = 1_500_000
TELECOM = ("fibre", "telephone", "telecom")


# ── geometry ────────────────────────────────────────────────────────────────
def km_between(a, b):
    dx = math.radians(b[0] - a[0]) * math.cos(math.radians((a[1] + b[1]) / 2))
    dy = math.radians(b[1] - a[1])
    return math.hypot(dx, dy) * 6371.0


def line_km(c):
    return sum(km_between(c[i - 1], c[i]) for i in range(1, len(c)))


def densify(c, step):
    """Points along the line at most `step` km apart (vertices included)."""
    out = []
    for i in range(1, len(c)):
        a, b = c[i - 1], c[i]
        n = max(1, int(math.ceil(km_between(a, b) / step)))
        for k in range(n):
            t = k / n
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    if c:
        out.append((c[-1][0], c[-1][1]))
    return out


def simplify(c, tol=SIMPLIFY_DEG):
    """Douglas-Peucker in degrees (iterative)."""
    if len(c) < 3:
        return c
    keep = [False] * len(c)
    keep[0] = keep[-1] = True
    stack = [(0, len(c) - 1)]
    while stack:
        i, j = stack.pop()
        ax, ay = c[i]
        bx, by = c[j]
        dx, dy = bx - ax, by - ay
        L = dx * dx + dy * dy
        best, bi = -1.0, None
        for k in range(i + 1, j):
            px, py = c[k]
            if L == 0:
                d = math.hypot(px - ax, py - ay)
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
                d = math.hypot(px - ax - t * dx, py - ay - t * dy)
            if d > best:
                best, bi = d, k
        if bi is not None and best > tol:
            keep[bi] = True
            stack.append((i, bi))
            stack.append((bi, j))
    return [p for p, k in zip(c, keep) if k]


class PointGrid:
    """Densified points of many lines, bucketed for radius queries; each point
    remembers which line (key) it belongs to."""

    def __init__(self, cell_km):
        self.cell = cell_km / 111.0
        self.g = {}

    def _c(self, p):
        return (int(math.floor(p[0] / self.cell)), int(math.floor(p[1] / self.cell)))

    def add_line(self, key, pts):
        for p in pts:
            self.g.setdefault(self._c(p), []).append((p[0], p[1], key))

    def any_near(self, p, r_km):
        """True when any line has a point within r_km of p (stops at the first)."""
        cx, cy = self._c(p)
        span_y = int(math.ceil((r_km / 111.0) / self.cell))
        span_x = int(math.ceil((r_km / (111.0 * max(0.05, math.cos(math.radians(p[1]))))) / self.cell))
        r_deg_y = r_km / 111.0
        coslat = max(0.05, math.cos(math.radians(p[1])))
        for dx in range(-span_x, span_x + 1):
            for dy in range(-span_y, span_y + 1):
                for q in self.g.get((cx + dx, cy + dy), ()):
                    ddy = q[1] - p[1]
                    if abs(ddy) > r_deg_y:
                        continue
                    ddx = (q[0] - p[0]) * coslat
                    if (ddx * ddx + ddy * ddy) * 12321.0 <= r_km * r_km:
                        return True
        return False

    def keys_near(self, p, r_km, exclude=None):
        """Set of line keys with a point within r_km of p."""
        cx, cy = self._c(p)
        span_y = int(math.ceil((r_km / 111.0) / self.cell))
        span_x = int(math.ceil((r_km / (111.0 * max(0.05, math.cos(math.radians(p[1]))))) / self.cell))
        out = set()
        coslat = max(0.05, math.cos(math.radians(p[1])))
        r2 = r_km * r_km
        for dx in range(-span_x, span_x + 1):
            for dy in range(-span_y, span_y + 1):
                for q in self.g.get((cx + dx, cy + dy), ()):
                    if q[2] == exclude or q[2] in out:
                        continue
                    ddx = (q[0] - p[0]) * coslat
                    ddy = q[1] - p[1]
                    if (ddx * ddx + ddy * ddy) * 12321.0 <= r2:
                        out.add(q[2])
        return out


def coverage(pts, grid, r_km, keys=None, exclude=None):
    """Share of pts within r_km of any line in grid (optionally only `keys`)."""
    if not pts:
        return 0.0
    if keys is None and exclude is None:
        return sum(1 for p in pts if grid.any_near(p, r_km)) / len(pts)
    hit = 0
    for p in pts:
        near = grid.keys_near(p, r_km, exclude)
        if keys is not None:
            near &= keys
        if near:
            hit += 1
    return hit / len(pts)


def coverage_by_key(pts, grid, r_km):
    """{key: share of pts within r_km of that line}."""
    counts = {}
    for p in pts:
        for k in grid.keys_near(p, r_km):
            counts[k] = counts.get(k, 0) + 1
    n = max(1, len(pts))
    return {k: v / n for k, v in counts.items()}


def lines_of(geom):
    if not geom:
        return []
    if geom["type"] == "LineString":
        return [geom["coordinates"]]
    if geom["type"] == "MultiLineString":
        return list(geom["coordinates"])
    return []


def _round(c, nd=4):
    return [[round(x, nd), round(y, nd)] for x, y in c]


def norm_name(s):
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


# ── EMODnet decode (catalogued fields only) ─────────────────────────────────
BSH_STATUS = {"inuse": None, "planned": "planned", "approved": "planned", "underconstruction": "planned",
              "outofuse": "disused"}
UK_STATUS = {"ACTIVE": None, "PRECOMMISSION": "planned", "ABANDONED": "disused"}


def emod_feature_props(layer, props):
    """(cable_type, status, name, extra facts) from one EMODnet record's own
    fields. Table:
      power layers -> power. bshcontiscables featurespe FiberOpticDataCable ->
      fibre, CoaxDataCable -> telephone. ukfibrecables fluid=FIBRE -> fibre.
      shomcables S-57 CATCBL 4 (telephone) -> telephone. cicacables: the record's
      own catalogue value "CABLES DE TELEFONO ABANDONADOS|OPERATIVOS" -> telephone,
      disused|in use. Anything else in a telecom layer -> telecom (medium not stated).
      Status: BSH status, S-57 STATUS 4 ("not in use") -> disused, UK status."""
    cls, _ = EMOD_LAYERS[layer]
    t, st, name, facts = cls, None, None, {}
    if layer in ("pcablesbshcontis", "bshcontiscables"):
        name = props.get("name_")
        st = BSH_STATUS.get(str(props.get("status") or "").lower().replace(" ", ""))
        spe = props.get("featurespe")
        if layer == "bshcontiscables":
            t = {"FiberOpticDataCable": "fibre", "CoaxDataCable": "telephone"}.get(spe, "telecom")
    elif layer in ("pcablesshom", "shomcables"):
        if str(props.get("status") or "").split(".")[0] == "4":
            st = "disused"
        if layer == "shomcables" and str(props.get("catcbl") or "").split(".")[0] == "4":
            t = "telephone"
    elif layer == "pcablesnve":
        name = props.get("navn")
        if props.get("eier"):
            facts["owner"] = props["eier"]
        if props.get("driftsatta"):
            facts["year"] = int(props["driftsatta"])
        if props.get("spenning_k"):
            facts["kv"] = props["spenning_k"]
    elif layer == "cicacables":
        nm = str(props.get("name") or "").upper()
        if "TELEFONO" in nm:
            t = "telephone"
        if "ABANDONADOS" in nm:
            st = "disused"
    elif layer == "maltacables":
        name = props.get("name")
    elif layer == "ukfibrecables":
        name = props.get("pipe_name")
        if props.get("fluid") == "FIBRE":
            t = "fibre"
        st = UK_STATUS.get(props.get("status"))
        if props.get("operator"):
            facts["operator"] = props["operator"]
        y = str(props.get("start_date") or "")[:4]
        if y.isdigit():
            facts["year"] = int(y)
    return t, st, name, facts


def emod_keep(layer, props):
    # NVE lists every sea cable in Norway; records without location=Offshore are
    # lake / river crossings (not submarine), so only Offshore is kept.
    if layer == "pcablesnve":
        return props.get("location") == "Offshore"
    return True


# ── fetch (with cache) ──────────────────────────────────────────────────────
def _get(url, cache_dir, name):
    path = os.path.join(cache_dir, name) if cache_dir else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return json.loads(f.read().decode())
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r:
        body = r.read()
    if path:
        with open(path, "wb") as f:
            f.write(body)
    return json.loads(body.decode())


def fetch_emodnet(cache_dir=None):
    return {layer: _get(EMOD_WFS.format(layer=layer), cache_dir, f"emod_{layer}.json") for layer in EMOD_LAYERS}


def fetch_telegeography(cache_dir=None):
    geo = _get(TG_RAW + "cable/cable-geo.json", cache_dir, "tg_cable-geo.json")
    lp = _get(TG_RAW + "landing-point/landing-point-geo.json", cache_dir, "tg_landing-point-geo.json")
    ids = sorted({f["properties"]["id"] for f in geo["features"]})
    cables = {}
    for cid in ids:
        try:
            cables[cid] = _get(TG_RAW + f"cable/{cid}.json", cache_dir, f"tg_cable_{cid}.json")
        except Exception as e:  # noqa: BLE001  a cable listed in the geo file with no detail file: geometry only
            print(f"telegeography detail missing for {cid}: {e}", file=sys.stderr)
    return geo, lp, cables


# ── build ───────────────────────────────────────────────────────────────────
def tg_catalogue(cables):
    """{tg id: compact attribute record}. Every field is TeleGeography's (nc)."""
    out = {}
    for cid, c in cables.items():
        rec = {"n": c.get("name")}
        m = re.match(r"^\s*([\d,\.]+)\s*km", str(c.get("length") or ""))
        if m:
            rec["km"] = float(m.group(1).replace(",", ""))
        for k, short in (("owners", "ow"), ("suppliers", "su"), ("rfs", "rfs"), ("url", "url")):
            if c.get(k):
                rec[short] = c[k]
        if c.get("rfs_year"):
            rec["y"] = c["rfs_year"]
        if c.get("is_planned"):
            rec["pl"] = 1
        lps = [lp.get("id") for lp in c.get("landing_points") or [] if lp.get("id")]
        if lps:
            rec["lp"] = lps
        out[cid] = rec
    return out


def build(osm, approx, emod, tg_geo, tg_lp, tg_cables):
    report = {}
    osm_feats = osm["features"]
    osm_km_before = sum(f["properties"].get("km") or line_km(f["geometry"]["coordinates"]) for f in osm_feats)
    approx_km_before = sum(line_km(c) for f in approx["features"] for c in lines_of(f["geometry"]))

    # 1. EMODnet routes, simplified, one feature per record (multi-part kept together)
    emod_feats = []
    per_layer = {}
    for layer, fc in emod.items():
        n_in = n_kept = 0
        for i, f in enumerate(fc.get("features") or []):
            n_in += 1
            props = f.get("properties") or {}
            if not emod_keep(layer, props):
                continue
            parts = [simplify([(p[0], p[1]) for p in ln]) for ln in lines_of(f.get("geometry"))]
            parts = [_round(p) for p in parts if len(p) >= 2]
            if not parts:
                continue
            t, st, name, facts = emod_feature_props(layer, props)
            fid = f"e:{layer}:{i}"
            p = {"t": t, "id": fid, "source": "emodnet", "confidence": "source", "lyr": layer,
                 "org": EMOD_LAYERS[layer][1]}
            if st:
                p["st"] = st
            if name:
                p["n"] = str(name).strip()
            p.update({k: v for k, v in facts.items()})
            geom = {"type": "LineString", "coordinates": parts[0]} if len(parts) == 1 else \
                {"type": "MultiLineString", "coordinates": parts}
            p["km"] = round(sum(line_km(x) for x in parts), 1)
            emod_feats.append({"type": "Feature", "properties": p, "geometry": geom})
            n_kept += 1
        per_layer[layer] = {"records": n_in, "kept": n_kept}

    def pts_of(f, step):
        out = []
        for ln in lines_of(f["geometry"]):
            out.extend(densify(ln, step))
        return out

    # 2. EMODnet vs OSM
    emod_grid = PointGrid(EMOD_OSM_TOL_KM)
    emod_pts = {}
    for f in emod_feats:
        emod_pts[f["properties"]["id"]] = pts_of(f, DENSIFY_KM)
        emod_grid.add_line(f["properties"]["id"], emod_pts[f["properties"]["id"]])
    # only OSM ways near Europe can meet EMODnet; a bbox pre-filter keeps this fast
    ex = [p for pts in emod_pts.values() for p in pts]
    bx = (min(p[0] for p in ex) - 0.5, min(p[1] for p in ex) - 0.5, max(p[0] for p in ex) + 0.5, max(p[1] for p in ex) + 0.5) if ex else None
    superseded = {}
    osm_pts = {}
    for f in osm_feats:
        c = f["geometry"]["coordinates"]
        wid = f["properties"]["id"]
        if bx and any(bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3] for x, y in c):
            pts = densify(c, DENSIFY_KM)
            osm_pts[wid] = pts
            if coverage(pts, emod_grid, EMOD_OSM_TOL_KM) >= COVER_SHARE:
                superseded[wid] = True
    remaining_grid = PointGrid(EMOD_OSM_TOL_KM)
    for wid, pts in osm_pts.items():
        if wid not in superseded:
            remaining_grid.add_line(wid, pts)
    kept_emod, emod_dups = [], []
    for f in emod_feats:
        fid = f["properties"]["id"]
        if coverage(emod_pts[fid], remaining_grid, EMOD_OSM_TOL_KM) >= COVER_SHARE:
            emod_dups.append(fid)
            continue
        kept_emod.append(f)
    kept_ids = {f["properties"]["id"] for f in kept_emod}
    # an OSM way whose superseding route turned out a duplicate is NOT superseded
    # (kept_emod lost that route) — re-test it against the kept routes only
    kept_grid = PointGrid(EMOD_OSM_TOL_KM)
    for f in kept_emod:
        kept_grid.add_line(f["properties"]["id"], emod_pts[f["properties"]["id"]])
    superseded = {w: e for w, e in superseded.items()
                  if coverage(osm_pts[w], kept_grid, EMOD_OSM_TOL_KM) >= COVER_SHARE}
    osm_by_id = {f["properties"]["id"]: f["properties"] for f in osm_feats}
    replaced_by = {}
    for w in superseded:
        for k, v in coverage_by_key(osm_pts[w], kept_grid, EMOD_OSM_TOL_KM).items():
            if v >= 0.5:
                replaced_by.setdefault(k, []).append(w)
    for f in kept_emod:
        rep = sorted(replaced_by.get(f["properties"]["id"], []))
        if rep:
            f["properties"]["osm"] = rep
            # the OSM name of a replaced way travels with the line (its provenance stays OSM: key `on`)
            names = sorted({osm_by_id[w].get("n") for w in rep if osm_by_id[w].get("n")})
            if names:
                f["properties"]["on"] = "; ".join(names[:3])
    report["emodnet"] = {"layers": per_layer, "skipped_layers": EMOD_SKIPPED, "routes_read": len(emod_feats),
                         "routes_drawn": len(kept_emod), "duplicates_of_osm_not_drawn": len(emod_dups),
                         "osm_ways_superseded": len(superseded),
                         "km_drawn": round(sum(f["properties"]["km"] for f in kept_emod))}

    # 3. TeleGeography: catalogue, explicit joins, approx supersession
    cat = tg_catalogue(tg_cables)
    for f in tg_geo["features"]:
        cid = f["properties"]["id"]
        cat.setdefault(cid, {"n": f["properties"].get("name")})
    wd_tg = {}
    for q, w in {**(approx.get("wikidata") or {}), **(osm.get("wikidata") or {})}.items():
        if w.get("tg_id") and w["tg_id"] in cat:
            wd_tg[q] = w["tg_id"]
    approx_sup = {}
    for f in approx["features"]:
        q = f["properties"].get("wd")
        if q in wd_tg:
            approx_sup[f["properties"]["id"]] = wd_tg[q]
    report["approx_superseded_by_telegeography"] = len(approx_sup)

    # better lines grid for clipping the schematic routes
    better = PointGrid(SCHEM_TOL_KM)
    for f in osm_feats:
        if f["properties"]["id"] not in superseded:
            better.add_line(("o", f["properties"]["id"]), densify(f["geometry"]["coordinates"], SCHEM_DENSIFY_KM))
    for f in kept_emod:
        better.add_line(("e", f["properties"]["id"]), pts_of(f, SCHEM_DENSIFY_KM))
    for f in approx["features"]:
        if f["properties"]["id"] not in approx_sup:
            better.add_line(("a", f["properties"]["id"]), pts_of(f, SCHEM_DENSIFY_KM))

    tg_feats, tg_seen, tg_fully_covered = [], set(), set()
    tg_km_total = 0.0
    for gi, f in enumerate(tg_geo["features"]):
        cid = f["properties"]["id"]
        tg_seen.add(cid)
        rec = cat.get(cid, {})
        drawn_any = False
        for li, ln in enumerate(lines_of(f["geometry"])):
            pts = densify([(p[0], p[1]) for p in ln], SCHEM_DENSIFY_KM)
            tg_km_total += line_km(pts)
            run = []
            runs = []
            for p in pts:
                if better.any_near(p, SCHEM_TOL_KM):
                    if len(run) >= 2:
                        runs.append(run)
                    run = []
                else:
                    run.append(p)
            if len(run) >= 2:
                runs.append(run)
            for ri, r in enumerate(runs):
                km = line_km(r)
                if km < SCHEM_MIN_KM:
                    continue
                g = _round(simplify(r, 0.01))
                if len(g) < 2:
                    continue
                props = {"t": "telecom", "id": f"t:{cid}:{gi}:{li}:{ri}", "source": "telegeography",
                         "confidence": "schematic", "tg": cid, "nc": 1, "km": round(km, 1)}
                if rec.get("pl"):
                    props["st"] = "planned"
                if rec.get("n"):
                    props["n"] = rec["n"]
                tg_feats.append({"type": "Feature", "properties": props, "geometry": {"type": "LineString", "coordinates": g}})
                drawn_any = True
        if not drawn_any:
            tg_fully_covered.add(cid)

    # 4. attribute joins onto OSM ways / groups / EMODnet routes / approx paths
    tg_grid = PointGrid(JOIN_TOL_KM)
    for f in tg_geo["features"]:
        for ln in lines_of(f["geometry"]):
            tg_grid.add_line(f["properties"]["id"], densify([(p[0], p[1]) for p in ln], SCHEM_DENSIFY_KM))
    joins = {"osm": {}, "group": {}, "emodnet": {}, "approx": {}}
    systems = osm.get("systems") or []

    def explicit_for(props):
        q = props.get("wd")
        if not q and props.get("s") is not None and 0 <= props["s"] < len(systems):
            q = systems[props["s"]].get("wikidata")
        return wd_tg.get(q) if q else None

    def geom_join(pts, name):
        return join_by_geometry_and_name(coverage_by_key(pts, tg_grid, JOIN_TOL_KM), name, cat)

    for f in osm_feats:
        p = f["properties"]
        wid = p["id"]
        if wid in superseded:
            continue
        ex_id = explicit_for(p)
        if ex_id:
            joins["osm"][str(wid)] = [ex_id, "wikidata P13628"]
            continue
        if p.get("t") not in TELECOM and p.get("t") != "untagged":
            continue
        km = p.get("km") or 0
        if km < JOIN_MIN_KM:
            continue
        nm = p.get("n") or (systems[p["s"]].get("name") if p.get("s") is not None and p["s"] < len(systems) else None)
        cid, basis = geom_join(densify(f["geometry"]["coordinates"], SCHEM_DENSIFY_KM), nm)
        if cid:
            joins["osm"][str(wid)] = [cid, basis]
    for gi, g in enumerate(osm.get("groups") or []):
        if g.get("wd") in wd_tg:
            joins["group"][str(gi)] = [wd_tg[g["wd"]], "wikidata P13628"]
    for f in kept_emod:
        p = f["properties"]
        if p["t"] not in TELECOM or p["km"] < JOIN_MIN_KM:
            continue
        cid, basis = geom_join(pts_of(f, SCHEM_DENSIFY_KM), p.get("n"))
        if cid:
            joins["emodnet"][p["id"]] = [cid, basis]
    for f in approx["features"]:
        q = f["properties"].get("wd")
        if q in wd_tg and f["properties"]["id"] not in approx_sup:
            joins["approx"][str(f["properties"]["id"])] = [wd_tg[q], "wikidata P13628"]
    joined_ids = {v[0] for d in joins.values() for v in d.values()}
    report["telegeography"] = {
        "release": TG_RELEASE, "cables": len(cat), "km_in_release": round(tg_km_total),
        "schematic_pieces_drawn": len(tg_feats),
        "schematic_km_drawn": round(sum(f["properties"]["km"] for f in tg_feats)),
        "cables_with_schematic_drawn": len({f["properties"]["tg"] for f in tg_feats}),
        "cables_fully_covered_by_better_sources": len(tg_fully_covered),
        "joins": {k: len(v) for k, v in joins.items()},
        "join_basis": _count_basis(joins),
        "cables_matched_to_a_better_line": len(joined_ids),
    }

    # 5. landing stations (TeleGeography, nc)
    lp_cables = {}
    for cid, c in tg_cables.items():
        for lp in c.get("landing_points") or []:
            if lp.get("id"):
                lp_cables.setdefault(lp["id"], []).append(cid)
    landing = []
    for f in tg_lp["features"]:
        pr = f.get("properties") or {}
        lid = pr.get("id")
        co = (f.get("geometry") or {}).get("coordinates")
        if not lid or not co:
            continue
        cs = sorted(lp_cables.get(lid, []))
        planned_only = 1 if cs and all(cat.get(c, {}).get("pl") for c in cs) else 0
        landing.append([round(co[0], 4), round(co[1], 4), lid, pr.get("name") or lid, cs, planned_only])
    report["landing_stations"] = {"count": len(landing), "planned_only": sum(r[5] for r in landing)}

    features = kept_emod + tg_feats
    if len(features) > MAX_FEATURES:
        raise SystemExit(f"{len(features)} features over the declared cap {MAX_FEATURES}")
    if len(landing) > MAX_LANDING:
        raise SystemExit(f"{len(landing)} landing stations over the declared cap {MAX_LANDING}")

    osm_drawn_km = sum((f["properties"].get("km") or 0) for f in osm_feats if f["properties"]["id"] not in superseded)
    approx_drawn_km = sum(line_km(c) for f in approx["features"] if f["properties"]["id"] not in approx_sup for c in lines_of(f["geometry"]))
    after = osm_drawn_km + approx_drawn_km + report["emodnet"]["km_drawn"] + report["telegeography"]["schematic_km_drawn"]
    def tel_km(feats, skip=()):
        return sum((f["properties"].get("km") or sum(line_km(c) for c in lines_of(f["geometry"])))
                   for f in feats if f["properties"].get("t") in TELECOM and not f["properties"].get("st")
                   and f["properties"]["id"] not in skip)
    tel_before = tel_km(osm_feats) + tel_km(approx["features"])
    tel_after = tel_km(osm_feats, superseded) + tel_km(approx["features"], approx_sup) + tel_km(features)
    report["km"] = {"telecom_in_service_before": round(tel_before), "telecom_in_service_after": round(tel_after),
                    "before": round(osm_km_before + approx_km_before), "before_osm": round(osm_km_before),
                    "before_approx": round(approx_km_before), "after": round(after),
                    "after_osm": round(osm_drawn_km), "after_approx": round(approx_drawn_km),
                    "after_emodnet": report["emodnet"]["km_drawn"],
                    "after_telegeography_schematic": report["telegeography"]["schematic_km_drawn"],
                    "world_benchmark_km": WORLD_KM, "share_before": round((osm_km_before + approx_km_before) / WORLD_KM, 3),
                    "share_after": round(after / WORLD_KM, 3),
                    "telecom_share_before": round(tel_before / WORLD_KM, 3), "telecom_share_after": round(tel_after / WORLD_KM, 3),
                    "note": ("before/after = drawn km of every class (power, planned and disused included); the "
                             "benchmark counts telecom cable in service only, so compare telecom_in_service_*. "
                             "Schematic routes are hand-drawn: their km is the drawing's length, not a surveyed length.")}
    report["duplicates_removed"] = {"osm_ways_replaced_by_emodnet": len(superseded),
                                    "emodnet_routes_already_in_osm": len(emod_dups),
                                    "approx_paths_replaced_by_telegeography": len(approx_sup),
                                    "telegeography_cables_with_no_schematic_drawn": len(tg_fully_covered),
                                    "of_which_joined_to_the_drawn_line": len(tg_fully_covered & joined_ids),
                                    "meaning": ("a TeleGeography cable gets no schematic line where better lines run within "
                                                f"{SCHEM_TOL_KM:g} km along its whole route; in a shared corridor that better "
                                                "line may be a different cable, so only the joined ones are known duplicates; "
                                                "the rest stay listed at their landing stations")}

    return {
        "type": "FeatureCollection",
        "_doc": ("Second and third submarine cable sources, merged with submarine_cables.json (OpenStreetMap) and "
                 "submarine_cables_approx.json by the client. features: EMODnet actual routes (source 'emodnet', "
                 "confidence 'source'; lyr = EMODnet layer, org = data originator, osm = OSM way ids this route "
                 "replaces, on = their OSM names) and TeleGeography schematic routes drawn only where no better line "
                 "exists (source 'telegeography', confidence 'schematic', nc = non-commercial licence, tg = id in "
                 "`telegeography`). superseded.osm / superseded.approx: features of the other two files NOT to draw "
                 "(a better line of the same cable is here). joins: TeleGeography attributes joined onto lines "
                 "[tg id, basis]. landing: [lon, lat, id, name, [tg cable ids], planned_only] (TeleGeography, nc). "
                 "Rules in " + BUILDER + "."),
        "retrieved_date": RETRIEVED,
        "attribution": "EMODnet Human Activities (CC BY 4.0); TeleGeography Submarine Cable Map 2022 (CC BY-NC-SA 3.0)",
        "source_ids": {
            "emodnet": "EMODnet Human Activities, cables actual routes (CC BY 4.0), " + EMOD_RECORD,
            "telegeography": TG_RELEASE + ", CC BY-NC-SA 3.0 (non-commercial); schematic routes",
        },
        "rules": {"densify_km": DENSIFY_KM, "cover_share": COVER_SHARE, "emodnet_osm_tol_km": EMOD_OSM_TOL_KM,
                  "schematic_tol_km": SCHEM_TOL_KM, "schematic_min_km": SCHEM_MIN_KM, "join_tol_km": JOIN_TOL_KM,
                  "join_min_km": JOIN_MIN_KM, "name_min_chars": NAME_MIN_CHARS},
        "report": report,
        "count": len(features),
        "superseded": {"osm": sorted(superseded), "approx": sorted(approx_sup)},
        "joins": joins,
        "telegeography": cat,
        "landing": landing,
        "features": features,
    }


def names_agree(a, b):
    """Two cable names agree when, lower-cased with punctuation and spaces
    removed, they are equal or one contains the other and the shorter has at
    least NAME_MIN_CHARS characters ("HAVSIL Fiber Cable System" / "Havsil")."""
    x, y = norm_name(a), norm_name(b)
    if not x or not y:
        return False
    if x == y:
        return True
    short, long_ = (x, y) if len(x) <= len(y) else (y, x)
    return len(short) >= NAME_MIN_CHARS and short in long_


def join_by_geometry_and_name(cov, name, cat):
    """(tg id, basis) or (None, None). `cov` = {tg id: share of the section's
    points within JOIN_TOL_KM of that cable}. Geometry ALONE never joins: in a
    shared corridor the one TeleGeography cable nearby is often a different
    cable (measured 2026-12-15: of 24 named sections a geometry-only rule
    matched, 11 named a different cable, e.g. OSM "FLAG Europe-Asia" ->
    SeaMeWe-6). So the section must be covered at COVER_SHARE by a cable whose
    name agrees with the section's own name, and by exactly one such cable."""
    if not name:
        return None, None
    hit = [k for k, v in cov.items() if v >= COVER_SHARE and names_agree(name, (cat.get(k) or {}).get("n"))]
    if len(hit) == 1:
        return hit[0], "geometry+name"
    return None, None


def _count_basis(joins):
    out = {}
    for d in joins.values():
        for v in d.values():
            out[v[1]] = out.get(v[1], 0) + 1
    return out


# ── registry / manifest ─────────────────────────────────────────────────────
def manifest_inputs(doc):
    r = doc.get("report") or {}
    return {"sources": [{"id": "emodnet", "name": "EMODnet Human Activities cables, actual routes",
                         "as_of": doc.get("retrieved_date"), "licence": "CC BY 4.0", "commercial_use": True,
                         "share_alike": False, "feature_count": (r.get("emodnet") or {}).get("routes_drawn", 0)},
                        {"id": "telegeography", "name": TG_RELEASE, "as_of": "2022",
                         "licence": "CC BY-NC-SA 3.0", "commercial_use": False, "share_alike": True,
                         "feature_count": (r.get("telegeography") or {}).get("schematic_pieces_drawn", 0)}],
            "licence": "CC BY 4.0 (EMODnet); CC BY-NC-SA 3.0 (TeleGeography, non-commercial)",
            "attribution": doc.get("attribution"), "feature_count": len(doc.get("features") or []),
            "coverage": {"km_after": (r.get("km") or {}).get("after", 0),
                         "landing_stations": (r.get("landing_stations") or {}).get("count", 0)}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory for EMODnet / TeleGeography downloads (resumable)")
    ap.add_argument("--allow-shrink", metavar="REASON")
    args = ap.parse_args(argv)
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    with open(OSM_FILE) as f:
        osm = json.load(f)
    with open(APPROX_FILE) as f:
        approx = json.load(f)
    emod = fetch_emodnet(args.cache)
    geo, lp, cables = fetch_telegeography(args.cache)
    doc = build(osm, approx, emod, geo, lp, cables)
    tmp = OUT + ".candidate"
    with open(tmp, "w") as f:
        json.dump(doc, f, separators=(",", ":"), ensure_ascii=False)
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=dm.utc_now_iso(), builder_script=BUILDER,
                              reject_dir=args.cache or None, override_reason=args.allow_shrink, **manifest_inputs(doc))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']})")
    print(json.dumps({"written": OUT, "bytes": os.path.getsize(OUT), "report": doc["report"]}, indent=1))


if __name__ == "__main__":
    main()
