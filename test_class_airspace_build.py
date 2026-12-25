"""test_class_airspace_build.py: the US Class B/C/D airspace builder (scripts/class_airspace_build.py).
No network: which rows are kept (US classes only, exclusions out), how each limit is kept (exact heights only,
the not-including qualifiers), ring cleaning, the doc's counts, and the committed file's own shape."""
import importlib.util
import json
import os

_spec = importlib.util.spec_from_file_location(
    "class_airspace_build", os.path.join(os.path.dirname(__file__), "scripts", "class_airspace_build.py"))
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)

ROOT = os.path.dirname(os.path.abspath(__file__))
SQUARE = [[-71.1, 42.3], [-70.9, 42.3], [-70.9, 42.5], [-71.1, 42.5], [-71.1, 42.3]]


def feat(geom=None, **kw):
    a = {"OBJECTID": 38, "IDENT": "BOS", "ICAO_ID": "KBOS", "NAME": "BOSTON CLASS B", "CLASS": "B", "LOCAL_TYPE": "CLASS_B",
         "SECTOR": "AREA B", "CITY": "BOSTON", "STATE": "MA", "EXCLUSION": "0",
         "UPPER_VAL": 7000, "UPPER_UOM": "FT", "UPPER_CODE": "MSL", "UPPER_DESC": "TI",
         "LOWER_VAL": 2000, "LOWER_UOM": "FT", "LOWER_CODE": "MSL", "LOWER_DESC": None,
         "WKHR_CODE": "H24", "WKHR_RMK": None, "MIL_CODE": "CIV"}
    a.update(kw)
    return {"attributes": a, "geometry": geom if geom is not None else {"rings": [SQUARE]}}


def test_a_class_b_shelf_keeps_its_published_limits():
    r, why = cb.record_from_feature(feat())
    assert why is None
    assert r["c"] == "B" and r["id"] == "BOS" and r["icao"] == "KBOS" and r["s"] == "AREA B"
    assert r["lo"] == {"ref": "MSL", "ft": 2000} and r["hi"] == {"ref": "MSL", "ft": 7000}
    assert r["h"] == "H24" and r["r"] == [SQUARE] and "mil" not in r


def test_surface_floor_and_the_not_including_qualifiers():
    r, _ = cb.record_from_feature(feat(LOWER_VAL=0, LOWER_CODE="SFC", UPPER_DESC="TNI"))
    assert r["lo"] == {"ref": "SFC"} and r["hi"] == {"ref": "MSL", "ft": 7000, "tni": True}
    r, _ = cb.record_from_feature(feat(LOWER_VAL=1500, LOWER_DESC="ANI"))
    assert r["lo"] == {"ref": "MSL", "ft": 1500, "ani": True}
    # an MSL floor of 0 is the surface
    r, _ = cb.record_from_feature(feat(LOWER_VAL=0, LOWER_CODE="MSL"))
    assert r["lo"] == {"ref": "SFC"}


def test_only_us_class_b_c_d_and_never_an_exclusion():
    assert cb.record_from_feature(feat(LOCAL_TYPE=None, CLASS="D", NAME="TIJUANA TCA"))[1] == "not_us_class_bcd"
    assert cb.record_from_feature(feat(LOCAL_TYPE="CLASS_E2", CLASS="E"))[1] == "not_us_class_bcd"
    assert cb.record_from_feature(feat(EXCLUSION="1", NAME="SAN DIEGO CLASS B", SECTOR="VFR CORRIDOR EXCLUSION"))[1] == "exclusion_area"
    assert cb.record_from_feature(feat(LOCAL_TYPE="CLASS_C"))[0]["c"] == "C"
    assert cb.record_from_feature(feat(LOCAL_TYPE="CLASS_D", MIL_CODE="MIL"))[0]["mil"] is True


def test_a_limit_that_is_not_an_exact_height_drops_the_row_by_name():
    # Yuma's Class D: 300 ft above the SURFACE (ground-relative) is not drawn as a sea-level height
    assert cb.record_from_feature(feat(LOWER_VAL=300, LOWER_CODE="SFC"))[1] == "lower_not_stated_exactly"
    assert cb.record_from_feature(feat(UPPER_UOM="FL", UPPER_CODE="STD", UPPER_VAL=195))[1] == "upper_not_stated_exactly"
    assert cb.record_from_feature(feat(UPPER_CODE="SFC", UPPER_VAL=2500))[1] == "upper_not_stated_exactly"
    assert cb.record_from_feature(feat(UPPER_VAL=None))[1] == "upper_not_stated_exactly"
    assert cb.record_from_feature(feat(LOWER_VAL=8000))[1] == "ceiling_not_above_floor"
    assert cb.record_from_feature(feat(geom={"rings": [[[0, 0], [1, 1]]]}))[1] == "no_outline"


def test_rings_are_closed_rounded_and_keep_a_hole():
    hole = [[-71.05, 42.35], [-70.95, 42.35], [-70.95, 42.45], [-71.05, 42.45]]  # sent open
    rings = cb.clean_rings({"rings": [[[-71.1000004, 42.3], [-70.9, 42.3], [-70.9, 42.3], [-70.9, 42.5], [-71.1, 42.5]], hole, [[0, 0], [1, 1]]]})
    assert len(rings) == 2
    assert rings[0][0] == [-71.1, 42.3] and rings[0][0] == rings[0][-1] and len(rings[0]) == 5  # duplicate dropped, closed
    assert rings[1][0] == rings[1][-1] and len(rings[1]) == 5
    assert cb.clean_rings({"rings": [[[0, 95], [1, 1], [2, 2]]]}) == []


def test_the_doc_counts_what_it_kept_and_what_it_dropped():
    feats = [feat(), feat(OBJECTID=1, LOCAL_TYPE="CLASS_D", IDENT="ABC", LOWER_VAL=0, LOWER_CODE="SFC", WKHR_CODE="NOTAM"),
             feat(EXCLUSION="1"), feat(LOCAL_TYPE=None)]
    d = cb.build_doc(feats, 1798027473868, "2026-12-24T19:31:00Z")
    s = d["summary"]
    assert s["count"] == 2 and s["read"] == 4 and s["by_class"] == {"B": 1, "D": 1}
    assert s["raised_floor"] == 1 and s["part_time"] == 1 and s["airports"] == 2
    assert s["dropped"] == {"exclusion_area": 1, "not_us_class_bcd": 1}
    assert d["source_date"] == "2026-12-23T12:04:33Z"
    assert "built_at" not in d, "the build time lives in the manifest: identical FAA data must give identical bytes"
    assert cb.build_doc(feats, 1798027473868, "2027-01-01T00:00:00Z") == d
    assert [r["c"] for r in d["rows"]] == ["B", "D"]


def test_the_committed_file_matches_its_contract():
    with open(os.path.join(ROOT, cb.OUT_REL)) as f:
        d = json.load(f)
    rows = d["rows"]
    assert d["summary"]["count"] == len(rows) and 0 < len(rows) <= cb.MAX_FEATURES
    assert set(d["summary"]["by_class"]) == {"B", "C", "D"}
    for r in rows:
        assert r["c"] in ("B", "C", "D")
        assert r["hi"]["ref"] == "MSL" and r["hi"]["ft"] > 0
        assert r["lo"]["ref"] == "SFC" or (r["lo"]["ref"] == "MSL" and 0 < r["lo"]["ft"] < r["hi"]["ft"])
        for ring in r["r"]:
            assert len(ring) >= 4 and ring[0] == ring[-1]
    # the client's Law IV cap is the builder's
    with open(os.path.join(ROOT, "client", "src", "lib", "classAirspace", "classAirspaceModel.ts")) as f:
        assert f"export const maxFeatures = {cb.MAX_FEATURES};" in f.read()
