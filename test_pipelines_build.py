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
