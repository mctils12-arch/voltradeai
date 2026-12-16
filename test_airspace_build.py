"""Pure-function tests for scripts/airspace_build.py (3D FAA Class B/C/D airspace)."""
import datetime as dt
import importlib.util
import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("airspace_build", os.path.join(_HERE, "scripts", "airspace_build.py"))
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)

SQUARE = {"type": "Polygon", "coordinates": [[[-74.0, 40.6], [-73.9, 40.6], [-73.9, 40.7], [-74.0, 40.7], [-74.0, 40.6]]]}


def _attrs(**kw):
    a = {"OBJECTID": 1, "IDENT": "JFK", "NAME": "NEW YORK CLASS B", "CLASS": "B", "LOCAL_TYPE": "CLASS_B",
         "LOWER_VAL": 0, "LOWER_UOM": "FT", "LOWER_CODE": "SFC", "LOWER_DESC": None,
         "UPPER_VAL": 7000, "UPPER_UOM": "FT", "UPPER_CODE": "MSL", "UPPER_DESC": "TI", "EXCLUSION": "0"}
    a.update(kw)
    return a


def test_altitude_msl_is_direct():
    assert ab.altitude_ft(7000, "FT", "MSL", None) == (7000.0, False, "msl")


def test_altitude_surface_zero_is_ground():
    assert ab.altitude_ft(0, "FT", "SFC", None) == (0.0, True, "surface")


def test_altitude_agl_uses_field_elevation_and_never_guesses():
    assert ab.altitude_ft(300, "FT", "SFC", 213) == (513.0, False, "agl+field")
    # no field elevation: no MSL value, never a silent 0
    assert ab.altitude_ft(300, "FT", "SFC", None) == (None, False, "unknown")


def test_altitude_flight_level_and_class_a_code():
    assert ab.altitude_ft(195, "FL", "STD", None) == (19500.0, False, "flight_level")
    assert ab.altitude_ft(-9998, None, None, None) == (18000.0, False, "below_class_a")
    assert ab.altitude_ft(None, "FT", "MSL", None)[0] is None
    assert ab.altitude_ft(100, "M", "XYZ", None)[2] == "unknown"


def test_raw_limit_keeps_the_faa_words():
    assert ab.raw_limit(7000, "FT", "MSL", "TI") == "7000 FT MSL (to and including)"
    assert ab.raw_limit(0, "FT", "SFC", None) == "SFC (surface)"
    assert ab.raw_limit(500, "FT", "MSL", "ANI") == "500 FT MSL (above but not including)"
    assert ab.raw_limit(195, "FL", "STD", None) == "FL 195"
    assert ab.raw_limit(None, None, None, None) == "not published"


def test_cycles():
    # the service's own last edit 2026-10-29 is a 56-day chart date and AIRAC 2611
    assert ab.airac_cycle(dt.date(2026, 10, 29)) == ("2611", dt.date(2026, 10, 29))
    assert ab.airac_cycle(dt.date(2026, 12, 16)) == ("2612", dt.date(2026, 11, 26))
    assert ab.airac_cycle(dt.date(2026, 1, 22)) == ("2601", dt.date(2026, 1, 22))
    assert ab.airac_cycle(dt.date(2027, 1, 21))[0] == "2701"
    assert ab.chart_cycle(dt.date(2026, 12, 16)) == dt.date(2026, 10, 29)
    assert ab.chart_cycle(dt.date(2026, 12, 24)) == dt.date(2026, 12, 24)


def test_heights_two_datums():
    h = ab.heights(1500, 7000, 13)
    assert h["base_m"] == 457.2 and h["top_m"] == 2133.6
    assert h["base_ag_m"] == round((1500 - 13) * 0.3048, 1)
    # a surface floor stays on the ground in both datums
    assert ab.heights(0, 7000, 13)["base_ag_m"] == 0.0
    # a floor below the field elevation clamps to the ground, never underground
    assert ab.heights(5000, 12000, 5434)["base_ag_m"] == 0.0


def test_build_feature_keeps_raw_and_converted():
    f, why = ab.build_feature(_attrs(LOWER_VAL=1500, LOWER_CODE="MSL"), SQUARE, {"JFK": 13.0})
    assert why is None
    p = f["properties"]
    assert p["cls"] == "B" and p["floor_ft"] == 1500 and p["ceil_ft"] == 7000
    assert p["lo_raw"] == "1500 FT MSL" and p["hi_raw"].startswith("7000 FT MSL")
    assert p["ground_ft"] == 13 and p["floor_sfc"] is False
    assert f["geometry"]["type"] == "Polygon"


def test_build_feature_leaves_out_what_it_cannot_place_honestly():
    # a foreign shape the FAA tags with a class letter but no US LOCAL_TYPE
    assert ab.build_feature(_attrs(LOCAL_TYPE=None, NAME="VANCOUVER, BC TCA"), SQUARE, {})[1] == "not_us_class_bcd"
    # Class E is not this layer
    assert ab.build_feature(_attrs(LOCAL_TYPE="CLASS_E2", CLASS="E"), SQUARE, {})[1] == "not_us_class_bcd"
    # a VFR-corridor exclusion is NOT airspace of that class
    assert ab.build_feature(_attrs(EXCLUSION="1"), SQUARE, {})[1] == "exclusion_area"
    # AGL floor with no field elevation
    assert ab.build_feature(_attrs(LOWER_VAL=300, LOWER_CODE="SFC"), SQUARE, {})[1] == "limit_unconvertible"
    assert ab.build_feature(_attrs(UPPER_VAL=0, UPPER_CODE="SFC"), SQUARE, {})[1] == "ceiling_not_above_floor"
    assert ab.build_feature(_attrs(), {}, {})[1] == "no_geometry"


def test_clean_ident():
    assert ab.clean_ident("<Null>") is None
    assert ab.clean_ident(" JFK ") == "JFK"
    assert ab.clean_ident(None) is None


def test_committed_file_shape():
    """The committed bake: US B/C/D only, every shelf has a real floor < ceiling, cycle stated."""
    path = os.path.join(_HERE, "client", "public", "airspace", "class_bcd.json")
    d = json.load(open(path))
    m = d["meta"]
    assert m["airac"] and m["chart_cycle"] and m["data_last_edit"]
    assert set(m["counts"]) == {"B", "C", "D"} and all(v > 100 for v in m["counts"].values())
    assert len(d["features"]) == sum(m["counts"].values())
    for f in d["features"]:
        p = f["properties"]
        assert p["cls"] in ("B", "C", "D")
        assert p["top_m"] > p["base_m"] >= 0
        assert p["top_ag_m"] >= p["base_ag_m"] >= 0
        assert p["lo_raw"] and p["hi_raw"]
    # the New York Class B surface area tops out at 7,000 ft MSL (sectional chart "70/SFC")
    ny = [f["properties"] for f in d["features"] if f["properties"]["name"] == "NEW YORK CLASS B" and f["properties"]["floor_sfc"]]
    assert ny and all(p["ceil_ft"] == 7000 for p in ny)
