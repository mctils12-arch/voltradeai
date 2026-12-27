"""test_roads_build.py: major-roads builder (scripts/roads_build.py).
No network: HPMS decode tables, the never-guess rules for lanes/speed, the
merge of touching sections, stable ids, and the committed meta's shape."""
import importlib.util
import json
import os

import pytest

_spec = importlib.util.spec_from_file_location(
    "roads_build", os.path.join(os.path.dirname(__file__), "scripts", "roads_build.py"))
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)

META = os.path.join(os.path.dirname(__file__), "client", "public", "tiles", "roads_us.meta.json")


@pytest.mark.parametrize("signing,number,qual,expected", [
    (2, 95, 1, "I-95"), (3, 1, 3, "US 1 Bus"), (4, 2, None, "SR 2"), (6, 12, 1, "CR 12"),
    (1, 7, 1, None),          # 1 = not signed
    (10, 5, 1, None),         # 10 = none of the above: no prefix invented
    (2, None, 1, None), (2, 0, 1, None), (None, 95, 1, None), ("2", "95", "2", "I-95 Alt"),
])
def test_route_ref_only_from_the_signing_code(signing, number, qual, expected):
    assert rb.route_ref(signing, number, qual) == expected


@pytest.mark.parametrize("v,expected", [(2, 2), (4.0, 4), ("6", 6), (None, None), (0, None), (-1, None), (99, None), ("x", None)])
def test_lanes_never_guessed(v, expected):
    assert rb.lanes_value(v) == expected


def _props(**kw):
    base = {"f_system": 1, "facility_type": 2, "through_lanes": 4, "routesigning": 2, "routenumber": 95,
            "routequalifier": 1, "routename": "I-95 N", "speed_limit": 65, "aadt": 50000, "access_control": 1,
            "nhs": 1, "route_id": "R1", "data_year": 2024}
    base.update(kw)
    return base


def test_normalize_decodes_and_drops_what_is_not_drawn():
    r = rb.normalize(_props(), "RI")
    assert r["cls"] == "interstate" and r["ref"] == "I-95" and r["lanes"] == 4 and r["oneway"] == 0 and r["spd"] == 65
    assert r["acc"] == "full" and r["nhs"] == 1 and r["st"] == "RI"
    assert rb.normalize(_props(facility_type=4), "RI") is None       # ramp
    assert rb.normalize(_props(facility_type=7), "RI") is None       # unbuilt
    assert rb.normalize(_props(f_system=5), "RI") is None            # collector
    assert rb.normalize(_props(facility_type=1), "RI")["oneway"] == 1


def test_opposite_carriageway_carries_no_lane_count():
    # HPMS reports through lanes once, on the inventory direction (both directions' total)
    assert rb.normalize(_props(facility_type=6, through_lanes=4), "RI")["lanes"] is None


def test_blank_fields_stay_blank():
    r = rb.normalize(_props(through_lanes=None, speed_limit=None, aadt=0, routename="  "), "RI")
    assert r["lanes"] is None and r["spd"] is None and r["aadt"] is None and r["name"] is None


def test_merge_joins_only_touching_identical_sections():
    rec = rb.normalize(_props(), "RI")
    rec2 = dict(rec, aadt=60000)
    items = [
        (rec, 0.0, 1.0, [(-71.0, 41.0), (-71.0, 41.01)]),
        (rec2, 1.0, 2.0, [(-71.0, 41.01), (-71.0, 41.02)]),       # touches, same drawn attrs -> joined
        (dict(rec, lanes=6), 2.0, 3.0, [(-71.0, 41.02), (-71.0, 41.03)]),  # lanes change -> new segment
        (rec, 5.0, 6.0, [(-71.0, 41.05), (-71.0, 41.06)]),         # gap -> new segment
    ]
    out = rb.merge_runs(items)
    assert len(out) == 3
    joined = next(f for f in out if len(f["coords"]) == 3)
    assert joined["props"]["aadt_min"] == 50000 and joined["props"]["aadt_max"] == 60000
    assert joined["props"]["id"] == "RI:R1:0.0-2.0:2"
    assert len({f["props"]["id"] for f in out}) == 3


def test_zoom_gates_cover_every_class():
    assert set(rb.ZOOM_GATE) == set(rb.F_SYSTEM)
    assert rb.ZOOM_GATE[1] == rb.MIN_ZOOM and rb.ZOOM_GATE[4] > rb.ZOOM_GATE[3]


def test_tile_props_drop_empty_and_internal_fields():
    p = rb._tile_props({"fs": 1, "id": "x", "cls": "interstate", "lanes": None, "ref": "I-95", "st": "RI", "rid": "R", "mp": "0-1", "yr": 2024}, 6)
    assert p == {"id": "x", "cls": "interstate", "ref": "I-95"}


def test_committed_meta_shape():
    if not os.path.exists(META):
        pytest.skip("tiles not built in this checkout")
    m = json.load(open(META))
    assert m["segments"] <= rb.MAX_FEATURES
    assert set(m["by_class"]) <= set(rb.F_SYSTEM.values())
    assert 0 <= m["lanes_reported_share"] <= 1
    assert m["license"].startswith("US federal government work")
    assert all(len(s) == 2 for s in m["states"])


def test_route_codes_are_not_names():
    assert rb.normalize(_props(routename="07~~YUMA~~~~RD~~"), "AZ")["name"] is None
    assert rb.normalize(_props(routename="12345"), "AZ")["name"] is None
    assert rb.normalize(_props(routename="S RAINBOW BLVD"), "NV")["name"] == "S RAINBOW BLVD"


def test_id_ranges_cover_every_id_once():
    ids = [1, 2, 3, 7, 8, 20, 21]
    assert rb.id_ranges(ids, 3) == [(1, 3), (7, 20), (21, 21)]
    assert rb.id_ranges([], 3) == []
