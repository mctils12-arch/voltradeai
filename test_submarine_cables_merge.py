"""Tests for scripts/submarine_cables_merge.py (EMODnet actual routes +
TeleGeography 2022 open release merged with the OpenStreetMap cable file).

Pure fixtures for the rules; then invariants on the committed file:
no two drawn lines for one cable section, the non-commercial flag on every
TeleGeography-derived item, schematic only where nothing better exists."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import submarine_cables_merge as M  # noqa: E402

EXTRA = os.path.join(HERE, "client", "public", "cables", "submarine_cables_extra.json")
OSM = os.path.join(HERE, "client", "public", "cables", "submarine_cables.json")
APPROX = os.path.join(HERE, "client", "public", "cables", "submarine_cables_approx.json")


def _line(lon0, lat0, lon1, lat1, n=20):
    return [[lon0 + (lon1 - lon0) * i / n, lat0 + (lat1 - lat0) * i / n] for i in range(n + 1)]


def _osm(features, wikidata=None, groups=None, systems=None):
    return {"features": features, "wikidata": wikidata or {}, "groups": groups or [], "systems": systems or []}


def _osm_feat(wid, coords, t="fibre", **kw):
    p = {"t": t, "id": wid, "km": round(M.line_km(coords), 1)}
    p.update(kw)
    return {"type": "Feature", "properties": p, "geometry": {"type": "LineString", "coordinates": coords}}


def _emod(layer, coords, **props):
    return {layer: {"features": [{"properties": props, "geometry": {"type": "MultiLineString", "coordinates": [coords]}}]}}


def _tg(cables):
    """cables: {id: (coords, detail)} -> (geo, landing, details)."""
    geo = {"features": [{"properties": {"id": cid, "name": d.get("name")},
                         "geometry": {"type": "MultiLineString", "coordinates": [c]}} for cid, (c, d) in cables.items()]}
    lps = {}
    for cid, (c, d) in cables.items():
        for i, lp in enumerate(d.get("landing_points") or []):
            lps[lp["id"]] = c[0] if i == 0 else c[-1]
    landing = {"features": [{"properties": {"id": k, "name": k}, "geometry": {"type": "Point", "coordinates": v}}
                            for k, v in lps.items()]}
    return geo, landing, {cid: {"id": cid, **d} for cid, (c, d) in cables.items()}


def _build(osm, emod=None, tg=None, approx=None):
    emod = emod or {}
    geo, lp, det = tg or _tg({})
    return M.build(osm, approx or {"features": [], "wikidata": {}}, emod, geo, lp, det)


EMPTY_EMOD = {}


# ── EMODnet vs OSM ──────────────────────────────────────────────────────────
def test_emodnet_route_supersedes_the_osm_way_it_covers():
    c = _line(2.0, 51.0, 3.0, 51.5)
    doc = _build(_osm([_osm_feat(1, c, n="X")]), _emod("bshcontiscables", c, name_="X", featurespe="FiberOpticDataCable", status="inUse"))
    assert doc["superseded"]["osm"] == [1]
    e = [f for f in doc["features"] if f["properties"]["source"] == "emodnet"]
    assert len(e) == 1 and e[0]["properties"]["osm"] == [1] and e[0]["properties"]["t"] == "fibre"
    assert doc["report"]["duplicates_removed"]["osm_ways_replaced_by_emodnet"] == 1


def test_short_emodnet_piece_inside_a_longer_osm_way_is_a_duplicate_not_drawn():
    long_ = _line(2.0, 51.0, 4.0, 52.0, 80)
    piece = long_[10:20]
    doc = _build(_osm([_osm_feat(1, long_)]), _emod("shomcables", piece, catcbl=4.0, status="4"))
    assert doc["superseded"]["osm"] == []
    assert not [f for f in doc["features"] if f["properties"]["source"] == "emodnet"]
    assert doc["report"]["emodnet"]["duplicates_of_osm_not_drawn"] == 1


def test_separate_routes_keep_both():
    doc = _build(_osm([_osm_feat(1, _line(2.0, 51.0, 3.0, 51.5))]), _emod("maltacables", _line(14.0, 36.0, 15.0, 37.0), name="Melita"))
    assert doc["superseded"]["osm"] == []
    assert len([f for f in doc["features"] if f["properties"]["source"] == "emodnet"]) == 1


def test_orange_sigcables_is_never_read():
    assert "sigcables" not in M.EMOD_LAYERS and "sigcables" in M.EMOD_SKIPPED
    assert "schematic" not in json.dumps(list(M.EMOD_LAYERS)).lower()


def test_emodnet_decode_table():
    assert M.emod_feature_props("shomcables", {"catcbl": 4.0, "status": "4"})[:2] == ("telephone", "disused")
    assert M.emod_feature_props("cicacables", {"name": "CABLES DE TELEFONO ABANDONADOS"})[:2] == ("telephone", "disused")
    assert M.emod_feature_props("cicacables", {"name": "CABLES DE TELEFONO OPERATIVOS"})[:2] == ("telephone", None)
    assert M.emod_feature_props("ukfibrecables", {"fluid": "FIBRE", "status": "PRECOMMISSION"})[:2] == ("fibre", "planned")
    assert M.emod_feature_props("pcablesnve", {"navn": "A-B", "spenning_k": 300.0})[0] == "power"
    assert M.emod_feature_props("bshcontiscables", {"featurespe": "Unknown"})[0] == "telecom"
    assert not M.emod_keep("pcablesnve", {"location": None})


# ── TeleGeography ───────────────────────────────────────────────────────────
def test_schematic_is_drawn_only_beyond_the_better_line_and_flagged_nc():
    osm_part = _line(-10.0, 50.0, -12.0, 50.0, 40)          # OSM maps the coastal part and stops at sea
    tg_route = _line(-10.0, 50.0, -30.0, 50.0, 400)         # TeleGeography's schematic of the whole cable
    doc = _build(_osm([_osm_feat(7, osm_part)]), tg=_tg({"c1": (tg_route, {"name": "Cable One", "owners": "A, B", "rfs_year": 2020,
                                                                           "landing_points": [{"id": "lp-a"}, {"id": "lp-b"}]})}))
    tgf = [f for f in doc["features"] if f["properties"]["source"] == "telegeography"]
    assert tgf, "the continuation beyond the OSM section is drawn"
    for f in tgf:
        p = f["properties"]
        assert p["nc"] == 1 and p["confidence"] == "schematic" and p["tg"] == "c1"
        for pt in f["geometry"]["coordinates"]:
            assert pt[0] < -12.0, "no schematic point drawn over the OSM section"
    assert doc["telegeography"]["c1"]["ow"] == "A, B" and doc["telegeography"]["c1"]["y"] == 2020
    assert all(len(r) == 6 for r in doc["landing"]) and {r[2] for r in doc["landing"]} == {"lp-a", "lp-b"}


def test_geometry_alone_never_joins_attributes():
    c = _line(5.0, 55.0, 7.0, 56.0, 60)
    doc = _build(_osm([_osm_feat(3, c, n="Hermes North")]), tg=_tg({"concerto": (c, {"name": "Concerto"})}))
    assert doc["joins"]["osm"] == {}


def test_unnamed_section_never_joins_by_geometry():
    c = _line(5.0, 55.0, 7.0, 56.0, 60)
    doc = _build(_osm([_osm_feat(3, c)]), tg=_tg({"concerto": (c, {"name": "Concerto"})}))
    assert doc["joins"]["osm"] == {}


def test_geometry_plus_agreeing_name_joins():
    c = _line(5.0, 55.0, 7.0, 56.0, 60)
    doc = _build(_osm([_osm_feat(3, c, n="HAVSIL Fiber Cable System")]), tg=_tg({"havsil": (c, {"name": "Havsil"})}))
    assert doc["joins"]["osm"] == {"3": ["havsil", "geometry+name"]}


def test_a_name_alone_never_joins():
    doc = _build(_osm([_osm_feat(3, _line(5.0, 55.0, 7.0, 56.0, 60), n="Havsil")]),
                 tg=_tg({"havsil": (_line(-60.0, 10.0, -50.0, 12.0, 60), {"name": "Havsil"})}))
    assert doc["joins"]["osm"] == {}


def test_explicit_wikidata_id_joins_and_replaces_an_approximate_path():
    osm = _osm([_osm_feat(4, _line(5.0, 55.0, 6.0, 55.5), wd="Q1")], wikidata={"Q1": {"tg_id": "c9"}, "Q2": {"tg_id": "c8"}})
    approx = {"features": [_osm_feat(99, _line(100.0, 0.0, 110.0, 5.0), t="telecom", wd="Q2", confidence="approximate")],
              "wikidata": {"Q2": {"tg_id": "c8"}}}
    doc = _build(osm, tg=_tg({"c9": (_line(5.0, 55.0, 9.0, 57.0, 80), {"name": "Nine"}),
                              "c8": (_line(100.0, 0.0, 110.0, 6.0, 80), {"name": "Eight"})}), approx=approx)
    assert doc["joins"]["osm"]["4"] == ["c9", "wikidata P13628"]
    assert doc["superseded"]["approx"] == [99]
    assert any(f["properties"].get("tg") == "c8" for f in doc["features"])


def test_names_agree():
    assert M.names_agree("Skagen Fiber West", "Skagenfiber West")
    assert M.names_agree("Tasman Global Access (TGA)", "Tasman Global Access (TGA) Cable")
    assert not M.names_agree("FLAG Europe-Asia", "SeaMeWe-6")
    assert not M.names_agree("Lanis", "Lanis-1 Extension")  # 5 characters: too short to agree by containment
    assert not M.names_agree(None, "x")


# ── the committed file ──────────────────────────────────────────────────────
def _load(p):
    with open(p) as f:
        return json.load(f)


def test_committed_file_flags_every_telegeography_item_non_commercial():
    doc = _load(EXTRA)
    tg = [f for f in doc["features"] if f["properties"]["source"] == "telegeography"]
    assert tg and all(f["properties"].get("nc") == 1 and f["properties"]["confidence"] == "schematic" for f in tg)
    assert all(f["properties"]["source"] in ("emodnet", "telegeography") for f in doc["features"])
    assert "CC BY-NC-SA" in doc["source_ids"]["telegeography"]
    assert doc["landing"] and "nc = non-commercial" in doc["_doc"] and "TeleGeography, nc" in doc["_doc"]


def test_committed_file_never_holds_sigcables_or_schematic_emodnet():
    doc = _load(EXTRA)
    assert not [f for f in doc["features"] if f["properties"].get("lyr") in M.EMOD_SKIPPED]
    assert all(f["properties"].get("lyr") in M.EMOD_LAYERS for f in doc["features"] if f["properties"]["source"] == "emodnet")


def test_committed_schematic_lines_keep_clear_of_every_better_line():
    """Schematic only where nothing better exists: no drawn TeleGeography vertex
    within SCHEM_TOL_KM (minus the densify step) of a drawn OSM, EMODnet or
    approximate line."""
    doc, osm, ap = _load(EXTRA), _load(OSM), _load(APPROX)
    sup_o, sup_a = set(doc["superseded"]["osm"]), set(doc["superseded"]["approx"])
    grid = M.PointGrid(M.SCHEM_TOL_KM)
    for f in osm["features"]:
        if f["properties"]["id"] not in sup_o:
            grid.add_line(1, M.densify(f["geometry"]["coordinates"], M.SCHEM_DENSIFY_KM))
    for f in ap["features"]:
        if f["properties"]["id"] not in sup_a:
            for ln in M.lines_of(f["geometry"]):
                grid.add_line(1, M.densify(ln, M.SCHEM_DENSIFY_KM))
    for f in doc["features"]:
        if f["properties"]["source"] == "emodnet":
            for ln in M.lines_of(f["geometry"]):
                grid.add_line(1, M.densify(ln, M.SCHEM_DENSIFY_KM))
    tol = M.SCHEM_TOL_KM - M.SCHEM_DENSIFY_KM * 2
    bad = [f["properties"]["id"] for f in doc["features"] if f["properties"]["source"] == "telegeography"
           and any(grid.any_near(p, tol) for p in f["geometry"]["coordinates"])]
    assert not bad, bad[:5]


def test_committed_superseded_osm_ways_are_covered_by_a_drawn_emodnet_route():
    """No two overlapping lines for one cable: every superseded OSM way is
    covered at COVER_SHARE by the EMODnet routes drawn, and every drawn EMODnet
    route is NOT covered at COVER_SHARE by the OSM ways still drawn."""
    doc, osm = _load(EXTRA), _load(OSM)
    sup = set(doc["superseded"]["osm"])
    eg = M.PointGrid(M.EMOD_OSM_TOL_KM)
    og = M.PointGrid(M.EMOD_OSM_TOL_KM)
    for f in doc["features"]:
        if f["properties"]["source"] == "emodnet":
            for ln in M.lines_of(f["geometry"]):
                eg.add_line(f["properties"]["id"], M.densify(ln, M.DENSIFY_KM))
    by = {f["properties"]["id"]: f for f in osm["features"]}
    for w in sup:
        # the committed EMODnet lines are simplified (~50 m), so allow a little slack
        assert M.coverage(M.densify(by[w]["geometry"]["coordinates"], M.DENSIFY_KM), eg, M.EMOD_OSM_TOL_KM + 0.1) >= M.COVER_SHARE - 0.05
    xs = [p for f in doc["features"] if f["properties"]["source"] == "emodnet" for ln in M.lines_of(f["geometry"]) for p in ln]
    bx = (min(p[0] for p in xs) - 1, min(p[1] for p in xs) - 1, max(p[0] for p in xs) + 1, max(p[1] for p in xs) + 1)
    for f in osm["features"]:
        c = f["geometry"]["coordinates"]
        if f["properties"]["id"] not in sup and any(bx[0] <= x <= bx[2] and bx[1] <= y <= bx[3] for x, y in c):
            og.add_line(f["properties"]["id"], M.densify(c, M.DENSIFY_KM))
    for f in doc["features"]:
        if f["properties"]["source"] == "emodnet":
            pts = [p for ln in M.lines_of(f["geometry"]) for p in M.densify(ln, M.DENSIFY_KM)]
            assert M.coverage(pts, og, M.EMOD_OSM_TOL_KM - 0.1) < M.COVER_SHARE, f["properties"]["id"]


def test_committed_joins_are_only_explicit_or_geometry_plus_name():
    doc = _load(EXTRA)
    bases = {v[1] for d in doc["joins"].values() for v in d.values()}
    assert bases <= {"wikidata P13628", "geometry+name"}
    assert all(v[0] in doc["telegeography"] for d in doc["joins"].values() for v in d.values())


def test_committed_caps_and_counts():
    doc = _load(EXTRA)
    assert doc["count"] == len(doc["features"]) <= M.MAX_FEATURES
    assert len(doc["landing"]) <= M.MAX_LANDING
    km = doc["report"]["km"]
    assert km["telecom_in_service_after"] >= km["telecom_in_service_before"]
