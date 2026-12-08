"""test_pipelines_build.py: oil and gas pipelines builder (scripts/pipelines_build.py).
No network: decode tables, status, diameter parsing, the no-double-drawing rule,
zoom gating, and the committed tiles' meta against the registry."""
import importlib.util
import json
import os

import pytest

_spec = importlib.util.spec_from_file_location(
    "pipelines_build", os.path.join(os.path.dirname(__file__), "scripts", "pipelines_build.py"))
pb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pb)


@pytest.mark.parametrize("tag,expected", [
    ("gas", "gas"), ("natural_gas", "gas"), ("Gas", "gas"), ("lng", "gas"), ("oil", "oil"), ("crude_oil", "crude"),
    ("fuel", "products"), ("diesel", "products"), ("lpg", "ngl"), ("condensate", "ngl"), ("ethane", "ngl"),
    ("hydrocarbons", "oil_gas"), ("oil;gas", "oil_gas"), ("gas;oil", "oil_gas"), ("co2", "co2"),
    ("carbon_dioxide", "co2"), ("hydrogen", "hydrogen"),
    ("water", None), ("gas;water", None), ("ethylene", None), ("", None), (None, None), ("steam", None),
])
def test_osm_substance_decode_only_from_the_tag(tag, expected):
    assert pb.osm_substance(tag) == expected


def test_decode_tables_only_produce_known_classes():
    assert set(pb.OSM_SUBSTANCE.values()) <= set(pb.SUBSTANCES)
    assert set(pb.EIA_LAYERS.values()) <= set(pb.SUBSTANCES)
    assert set(pb.SODIR_MEDIUM.values()) <= set(pb.SUBSTANCES)


@pytest.mark.parametrize("tags,expected", [
    ({}, "operating"), ({"disused:man_made": "pipeline"}, "inactive"), ({"abandoned": "yes"}, "inactive"),
    ({"substance": "none"}, "inactive"), ({"construction:man_made": "pipeline"}, "planned"), ({"proposed": "yes"}, "planned"),
])
def test_osm_status(tags, expected):
    assert pb.osm_status(tags) == expected


@pytest.mark.parametrize("v,mm", [("914", 914), ("36\"", 914), ("36 in", 914), ("0.5 m", 500), ("50 cm", 500),
                                  ("big", None), ("", None), (None, None), ("3", None), ("99999", None)])
def test_diameter_parsing_without_guessing(v, mm):
    assert pb.parse_diameter_mm(v) == mm


def _way(i, coords, **tags):
    return {"type": "way", "id": i, "tags": {"man_made": "pipeline", **tags},
            "geometry": [{"lon": x, "lat": y} for x, y in coords]}


def test_osm_records_trunk_rule_and_dropped_counts():
    ways = {1: _way(1, [(0, 0), (0.1, 0)], substance="gas", usage="transmission"),
            2: _way(2, [(0, 1), (0.01, 1)], substance="gas", diameter="610"),
            3: _way(3, [(0, 2), (0.01, 2)], substance="oil", usage="distribution"),
            4: _way(4, [(0, 3), (0.01, 3)], substance="water"),
            5: _way(5, [(0, 4)], substance="gas")}
    recs, dropped = pb.osm_records(ways)
    by = {r["id"]: r for r in recs}
    assert by[1]["trunk"] and by[2]["trunk"] and not by[3]["trunk"]
    assert dropped == {"substance_not_decoded": 1, "no_geometry": 1}
    line3 = json.loads(pb.to_geojsonseq_line(by[3]))
    assert line3["properties"]["zg"] == pb.MINZOOM_DISTRIBUTION
    assert json.loads(pb.to_geojsonseq_line(by[1]))["properties"]["zg"] == pb.MINZOOM_TRUNK
    assert line3["properties"]["us"] == "distribution" and line3["properties"]["tr"] == 0
    # never the per-feature tippecanoe minzoom key: in tippecanoe 2.49 it switches on drop-by-rate
    assert "tippecanoe" not in line3


def test_zoom_gate_filter_admits_each_tier_from_its_own_zoom():
    f = pb.zoom_gate_filter()["*"]
    assert f[0] == "any"
    gates = sorted(c[1][2] for c in f[1:])
    assert gates == sorted({0, pb.MINZOOM_TRUNK, pb.MINZOOM_LOCAL, pb.MINZOOM_DISTRIBUTION})
    for c in f[1:]:
        assert c[1][1] == "zg" and c[2] == [">=", "$zoom", c[1][2]]


def test_major_lines_from_zoom_0():
    big = _way(9, [(0, 0), (3, 0)], substance="gas")     # ~334 km
    recs, _ = pb.osm_records({9: big})
    assert recs[0]["major"] and json.loads(pb.to_geojsonseq_line(recs[0]))["properties"]["zg"] == 0


def test_merge_segments_joins_only_touching_pieces_with_identical_attributes():
    base = {"s": "eia", "c": "gas", "st": "operating", "op": "A", "n": None, "ty": "Interstate", "el": 3, "major": True, "trunk": True}
    a = {**base, "coords": [[0, 0], [1, 0]]}
    b = {**base, "coords": [[2, 0], [1, 0]]}            # touches a's end, reversed
    c = {**base, "coords": [[5, 5], [6, 5]]}            # same attributes, does not touch
    d = {**base, "op": "B", "coords": [[2, 0], [3, 0]]}  # touches, different operator
    out = pb.merge_segments([a, b, c, d])
    coords = sorted(json.dumps(r["coords"]) for r in out)
    assert len(out) == 3
    assert json.dumps([[0, 0], [1, 0], [2, 0]]) in coords
    assert any(r["op"] == "B" for r in out)


def test_osm_way_repeating_an_eia_line_is_dropped_a_parallel_one_far_away_is_kept():
    eia = [{"coords": [[-95.0, 30.0], [-94.0, 30.0]]}]
    idx = pb.SegmentIndex(eia)
    same = {"coords": [[-94.9, 30.001], [-94.5, 30.0015], [-94.1, 30.001]]}      # ~110-170 m off the EIA line
    apart = {"coords": [[-94.9, 30.05], [-94.1, 30.05]]}                          # ~5.5 km away
    elsewhere = {"coords": [[10.0, 50.0], [10.5, 50.0]]}                          # outside EIA coverage
    kept, dropped = pb.drop_duplicates([same, apart, elsewhere], idx)
    assert dropped == 1 and kept == [apart, elsewhere]


def test_eia_and_sodir_records_carry_source_and_class():
    eia = {2: {"features": [{"properties": {"Opername": "Op", "Pipename": "P1"},
                             "geometry": {"type": "MultiLineString", "coordinates": [[[0, 0], [1, 1]], [[2, 2], [3, 3]]]}}]}}
    recs = pb.eia_records(eia)
    assert len(recs) == 2 and recs[0]["c"] == "crude" and recs[0]["op"] == "Op" and recs[0]["trunk"]
    sod = {"features": [{"properties": {"pplMedium": "Gas", "pplCurrentPhase": "DECOMMISSIONED", "pplDimension": 36.0,
                                        "fclNameFrom": "A", "fclNameTo": "B", "pplName": "X"},
                         "geometry": {"type": "LineString", "coordinates": [[2, 56], [3, 57]]}},
                        {"properties": {"pplMedium": "Water"}, "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]}}]}
    s = pb.sodir_records(sod)
    assert len(s) == 1 and s[0]["c"] == "gas" and s[0]["st"] == "inactive" and s[0]["d"] == 914
    assert s[0]["fr"] == "A" and s[0]["to"] == "B"


def test_committed_meta_tiles_and_registry_agree():
    with open(pb.OUT_META) as f:
        meta = json.load(f)
    s = meta["summary"]
    assert s["count"] <= pb.MAX_FEATURES
    assert sum(s["by_substance"].values()) == s["count"] == sum(s["by_source"].values())
    assert meta["substance_order"] == list(pb.SUBSTANCES)
    assert os.path.getsize(pb.OUT_TILES) == meta["tiles_bytes"]
    with open(pb.LAYERS_JSON) as f:
        entry = next(e for e in json.load(f)["layers"] if e["id"] == "pipelines")
    assert entry["description"] == pb.registry_description(meta)


# ── tileset contract output (Map Master Prompt Part 4; research/tileset_contract.md) ──
@pytest.mark.parametrize("tags,expected", [
    ({}, "unknown"), ({"disused": "yes"}, "shut_in"), ({"disused:man_made": "pipeline"}, "shut_in"),
    ({"substance": "none"}, "shut_in"), ({"abandoned:man_made": "pipeline"}, "abandoned"), ({"abandoned": "yes"}, "abandoned"),
    ({"abandoned": "yes", "disused": "yes"}, "abandoned"), ({"construction:man_made": "pipeline"}, "construction"),
    ({"construction": "yes"}, "construction"), ({"construction": "pipeline"}, "construction"),
    ({"construction": "1976"}, "unknown"),     # a year in the construction key says nothing about the lifecycle
    ({"proposed:man_made": "pipeline"}, "proposed"), ({"proposed": "yes"}, "proposed"),
])
def test_osm_status_class_from_lifecycle_tags_only(tags, expected):
    assert pb.osm_status_class(tags) == expected


def test_status_tables_match_the_shared_client_registry():
    import re
    with open(os.path.join(pb.ROOT, "client", "src", "lib", "assetStatus.ts")) as f:
        ts = f.read()
    order = re.search(r"ASSET_STATUS_ORDER: readonly AssetStatus\[\] = \[([^\]]+)\]", ts).group(1)
    assert list(pb.STATUS_CLASSES) == re.findall(r'"([a-z_]+)"', order)
    block = re.search(r"SODIR_PHASE_STATUS: Readonly<Record<string, AssetStatus>> = \{([^}]+)\}", ts).group(1)
    assert {k.strip('"'): v for k, v in re.findall(r'("[A-Z ]+"|[A-Z]+): "([a-z_]+)"', block)} == pb.SODIR_PHASE_CLASS


def _rec(**kw):
    base = {"s": "osm", "c": "gas", "st": "operating", "status": "unknown", "trunk": False, "major": False,
            "id": 42, "coords": [[10.0, 50.0], [10.1, 50.0]]}
    return {**base, **kw}


def test_contract_feature_carries_source_confidence_gate_and_a_stable_id_and_no_empty_values():
    f = pb.contract_feature(_rec(n="", op=None, d=610, us="transmission", trunk=True))
    p = f["properties"]
    assert p["source"] == "osm" and p["confidence"] == "source" and p["status"] == "unknown"
    assert "n" not in p and "op" not in p and "tippecanoe" not in f
    assert p["zg"] == pb.MINZOOM_TRUNK and p["d"] == 610 and p["sid"] == "42"
    assert f["id"] == pb.stable_id("osm", "42") == pb.contract_feature(_rec())["id"]
    assert 0 <= f["id"] < 2 ** 53
    assert set(p) - {"source", "confidence", "zg"} <= set(pb.CONTRACT_FIELDS)


def test_contract_zoom_gates_follow_the_declared_lod():
    g = lambda **kw: pb.contract_feature(_rec(**kw))["properties"]["zg"]
    assert g(major=True, trunk=True) == 0
    assert g(trunk=True, us="transmission") == pb.MINZOOM_TRUNK
    assert g(trunk=True) == pb.MINZOOM_LONG_ONLY                                   # trunk by length alone
    assert g(trunk=True, us="transmission", coords=[[-97.0, 32.0], [-96.9, 32.0]]) == pb.MINZOOM_LONG_ONLY  # lower 48
    assert g(s="eia", trunk=True, coords=[[-97.0, 32.0], [-96.9, 32.0]]) == pb.MINZOOM_TRUNK            # EIA keeps z4
    assert g(us="distribution") == pb.MINZOOM_DISTRIBUTION
    assert g() == pb.MINZOOM_LOCAL


def test_contract_writer_gives_every_part_its_own_id_and_a_spec_with_licences(tmp_path):
    recs = [_rec(s="sodir", id=7, status="abandoned", since="2001-05-01", major=True, trunk=True),
            _rec(s="sodir", id=7, status="abandoned", major=True, trunk=True, coords=[[3.0, 57.0], [3.1, 57.0]]),
            _rec(s="eia", id=None, fids=["3:1", "3:2"], status="unknown", trunk=True)]
    counts = pb.write_contract(recs, str(tmp_path), {"eia": "2026-12-07", "sodir": "2026-12-07", "osm": "2026-12-08"})
    feats = [json.loads(line) for line in open(tmp_path / "pipelines.geojsonl")]
    assert len(feats) == 3 and len({f["id"] for f in feats}) == 3
    assert feats[1]["properties"]["sid"] == "7#2" and feats[2]["properties"]["sid"] == "3:1,3:2"
    assert feats[0]["properties"]["since"] == "2001-05-01"
    assert counts == {"sodir": 2, "eia": 1, "_parts_suffixed": 1}
    spec = json.load(open(tmp_path / "spec.json"))
    assert spec["contract"] == 1 and spec["id"] == "pipelines"
    assert all(s["commercial_use"] is True and s["licence"] and s["as_of"] for s in spec["sources"])
    assert [s["share_alike"] for s in spec["sources"]] == [False, False, True]   # ODbL
    sub = spec["sublayers"][0]
    assert sub["fields"]["status"]["enum"] == list(pb.STATUS_CLASSES) and sub["fields"]["status"]["required"]
    assert {r["minzoom"] for r in sub["lod"]} == {0, pb.MINZOOM_TRUNK, pb.MINZOOM_LONG_ONLY, pb.MINZOOM_LOCAL, pb.MINZOOM_DISTRIBUTION}


def test_records_carry_the_status_class_and_since():
    sod = {"features": [{"properties": {"pplMedium": "Gas", "pplCurrentPhase": "DECOMMISSIONED", "pplCurrentPhaseFromDate": 901929600000},
                         "geometry": {"type": "LineString", "coordinates": [[2, 56], [3, 57]]}}]}
    s = pb.sodir_records(sod)[0]
    assert s["status"] == "abandoned" and s["since"] == "1998-08-01"
    e = pb.eia_records({3: {"features": [{"properties": {"fid": 5, "Operator": "X"},
                                          "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]}}]}})[0]
    assert e["status"] == "unknown" and e["fids"] == ["3:5"]
    merged = pb.merge_segments([{**e, "coords": [[0, 0], [1, 1]]}, {**e, "fids": ["3:6"], "coords": [[1, 1], [2, 2]]}])
    assert len(merged) == 1 and merged[0]["fids"] == ["3:5", "3:6"]


def _nsta(**p):
    base = {"INF_TYPE": "PIPELINE", "FLUID": "GAS", "STATUS": "ACTIVE", "PIPE_NAME": "X", "REP_GROUP": "OPCO", "REP_OPERTR": "Y",
            "DIAMETERMM": 914, "NSTAPIPNO": "PL1", "START_DATE": 909187200000}
    return {"properties": {**base, **p}, "geometry": {"type": "LineString", "coordinates": [[1.0, 57.0], [1.5, 57.2]]}}


def test_nsta_keeps_hydrocarbon_pipelines_and_decodes_its_own_status():
    fc = {"features": [_nsta(), _nsta(INF_TYPE="UMBILICAL"), _nsta(FLUID="WATER"), _nsta(STATUS="REMOVED"),
                       _nsta(STATUS="NOT IN USE", NSTAPIPNO="PL2"), _nsta(STATUS="ABANDONED", NSTAPIPNO="PL3"),
                       _nsta(STATUS="PRECOMMISSIONED", NSTAPIPNO="PL4"), _nsta(STATUS="PROPOSED", NSTAPIPNO="PL5"),
                       _nsta(STATUS="ODD", NSTAPIPNO="PL6"), _nsta(REP_OPERTR="N", FLUID="MIXED HYDROCARBONS", NSTAPIPNO="PL7")]}
    recs, meta = pb.nsta_records(fc)
    assert meta == {"features": 10, "not_pipeline": 1, "not_hydrocarbon": 1, "removed": 1}
    assert [r["status"] for r in recs] == ["operating", "shut_in", "abandoned", "construction", "proposed", "unknown", "operating"]
    r = recs[0]
    assert r["s"] == "nsta" and r["c"] == "gas" and r["d"] == 914 and r["op"] == "OPCO" and r["start"] == "1998-10-24"
    assert r["major"] and r["ph"] == "Active"
    assert recs[-1]["op"] is None and recs[-1]["c"] == "oil_gas"        # the reporting group is the operator only when it says so


def test_ga_decodes_its_two_statuses_and_proposed_lines_stay_proposed():
    ga = {0: {"features": [{"properties": {"objectid": 1, "status": "Fully capable of operation", "operator": "Santos",
                                           "feature_name": "Agincourt", "onshore": "N"},
                            "geometry": {"type": "LineString", "coordinates": [[115.0, -20.0], [115.1, -20.1]]}}]},
          1: {"features": [{"properties": {"objectid": 9, "status": "Proposed infrastructure", "onshore": "Y"},
                            "geometry": {"type": "LineString", "coordinates": [[150.0, -27.0], [150.5, -27.2]]}},
                           {"properties": {"objectid": 10, "status": "Something new"},
                            "geometry": {"type": "LineString", "coordinates": [[150.0, -27.0], [150.5, -27.2]]}}]}}
    recs, meta = pb.ga_records(ga)
    assert [(r["c"], r["status"]) for r in recs] == [("oil", "operating"), ("gas", "proposed"), ("gas", "unknown")]
    assert meta == {"features": 3, "status_not_decoded": 1}
    assert recs[0]["op"] == "Santos" and recs[0]["ty"] == "offshore" and recs[0]["id"] == "0:1" and recs[1]["st"] == "planned"
    for r in recs:
        f = pb.contract_feature(r)
        assert f["properties"]["source"] == "ga" and set(f["properties"]) - {"source", "confidence", "zg"} <= set(pb.CONTRACT_FIELDS)


def test_every_contract_source_quotes_a_commercial_use_licence():
    assert set(pb.CONTRACT_SOURCES) == {"eia", "sodir", "osm", "nsta", "ga", "bc"}
    for k, s in pb.CONTRACT_SOURCES.items():
        assert s["commercial_use"] is True and s["licence_clause"], k
    assert "commercially" in pb.CONTRACT_SOURCES["nsta"]["licence_clause"]
    assert "even commercially" in pb.CONTRACT_SOURCES["ga"]["licence_clause"]


def _bc(**p):
    base = {"OG_PIPELINE_SEGMENT_PERMIT_ID": 11, "PROJECT_NUMBER": "000003267", "SEGMENT_NUMBER": 2, "LINE_TYPE_DESC": "Gathering",
            "STATUS": "Active", "PROPONENT": "Pacific Northern Gas Ltd.", "ACTIVITY_APPROVAL_DATE": "1981-06-03Z"}
    return {"properties": {**base, **p}, "geometry": {"type": "LineString", "coordinates": [[-122.76, 54.24], [-122.77, 54.25]]}}


def test_bc_segments_commodity_unstated_status_decoded_new_left_unknown():
    fc = {"features": [_bc(), _bc(STATUS="New", OG_PIPELINE_SEGMENT_PERMIT_ID=12), _bc(STATUS="Deactivated", OG_PIPELINE_SEGMENT_PERMIT_ID=13),
                       _bc(STATUS="Abandoned", OG_PIPELINE_SEGMENT_PERMIT_ID=14), _bc(STATUS="Removed"), _bc(STATUS="Out of Jurisdiction"),
                       _bc(STATUS="Something", OG_PIPELINE_SEGMENT_PERMIT_ID=15), _bc(LINE_TYPE_DESC="Transmission", OG_PIPELINE_SEGMENT_PERMIT_ID=16)]}
    recs, meta = pb.bc_records(fc)
    assert meta == {"features": 8, "left_out": 2, "status_not_decoded": 1}
    assert [r["status"] for r in recs] == ["operating", "unknown", "shut_in", "abandoned", "unknown", "operating"]
    assert {r["c"] for r in recs} == {"unstated"}                     # never inferred from the line type
    r = recs[0]
    assert r["holder"] == "Pacific Northern Gas Ltd." and r.get("op") is None and r["approved"] == "1981-06-03"
    assert r["ph"] == "Active" and r["ty"] == "Gathering" and r["pr"] == "000003267/2" and not r["trunk"]
    assert recs[-1]["trunk"]                                           # the register's own "Transmission" type
    f = pb.contract_feature(recs[1])
    assert f["properties"]["c"] == "unstated" and f["properties"]["ph"] == "New" and f["properties"]["status"] == "unknown"
    assert "unstated" in pb.CONTRACT_FIELDS["c"]["enum"] and "unstated" not in pb.SUBSTANCES
    assert set(f["properties"]) - {"source", "confidence", "zg"} <= set(pb.CONTRACT_FIELDS)
    assert pb.CONTRACT_SOURCES["bc"]["commercial_use"] is True and "any lawful purpose" in pb.CONTRACT_SOURCES["bc"]["licence_clause"]
