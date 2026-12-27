"""test_class_airspace_build.py: the US Class B/C/D (+ Class E surface areas) airspace builder (scripts/class_airspace_build.py).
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
    assert cb.record_from_feature(feat(LOCAL_TYPE=None, CLASS="D", NAME="TIJUANA TCA"))[1] == "not_kept_class"
    # en-route E6 is still not kept (E5 transition areas are, since 2026-12-26: their own tests below)
    assert cb.record_from_feature(feat(LOCAL_TYPE="CLASS_E6", CLASS="E"))[1] == "not_kept_class"
    assert cb.record_from_feature(feat(EXCLUSION="1", NAME="SAN DIEGO CLASS B", SECTOR="VFR CORRIDOR EXCLUSION"))[1] == "exclusion_area"
    assert cb.record_from_feature(feat(LOCAL_TYPE="CLASS_C"))[0]["c"] == "C"
    assert cb.record_from_feature(feat(LOCAL_TYPE="CLASS_D", MIL_CODE="MIL"))[0]["mil"] is True


def _e(**kw):
    base = dict(LOCAL_TYPE="CLASS_E2", CLASS="E", NAME="NANTUCKET CLASS E2", SECTOR=None, LOWER_VAL=0, LOWER_CODE="SFC",
                UPPER_VAL=-9998, UPPER_UOM=None, UPPER_CODE=None, UPPER_DESC="AA", WKHR_CODE="NOTAM")
    base.update(kw)
    return feat(**base)


def test_class_e_surface_areas_keep_the_overlying_ceiling_as_not_a_height():
    r, why = cb.record_from_feature(_e())
    assert why is None and r["c"] == "E" and r["et"] == "E2"
    assert r["lo"] == {"ref": "SFC"} and r["hi"] == {"ref": "OVL"}
    assert cb.record_from_feature(_e(LOCAL_TYPE="CLASS_E3"))[0]["et"] == "E3"
    assert cb.record_from_feature(_e(LOCAL_TYPE="CLASS_E4"))[0]["et"] == "E4"
    # an E2 with a published ceiling stands like any shelf
    r, _ = cb.record_from_feature(_e(UPPER_VAL=2500, UPPER_UOM="FT", UPPER_CODE="MSL", UPPER_DESC="TI"))
    assert r["hi"] == {"ref": "MSL", "ft": 2500}
    # a floor above the ground is still dropped by name; a B/C/D never takes the overlying ceiling
    assert cb.record_from_feature(_e(LOWER_VAL=700))[1] == "lower_not_stated_exactly"
    assert cb.record_from_feature(feat(UPPER_VAL=-9998, UPPER_UOM=None, UPPER_CODE=None, UPPER_DESC="AA"))[1] == "upper_not_stated_exactly"
    # "AA" with a stated value is not the overlying ceiling
    assert cb.record_from_feature(_e(UPPER_VAL=3000, UPPER_UOM="FT", UPPER_CODE="SFC"))[1] == "upper_not_stated_exactly"
    # B/C/D rows never carry the E type
    assert "et" not in cb.record_from_feature(feat())[0]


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
             feat(EXCLUSION="1"), feat(LOCAL_TYPE=None), _e(OBJECTID=2, IDENT="ACK")]
    d = cb.build_doc(feats, 1798027473868, "2026-12-24T19:31:00Z")
    s = d["summary"]
    assert s["count"] == 3 and s["read"] == 5 and s["by_class"] == {"B": 1, "D": 1, "E": 1}
    assert s["raised_floor"] == 1 and s["part_time"] == 2 and s["airports"] == 3 and s["to_overlying"] == 1
    assert s["dropped"] == {"exclusion_area": 1, "not_kept_class": 1}
    assert d["source_date"] == "2026-12-23T12:04:33Z"
    assert "built_at" not in d, "the build time lives in the manifest: identical FAA data must give identical bytes"
    assert cb.build_doc(feats, 1798027473868, "2027-01-01T00:00:00Z") == d
    assert [r["c"] for r in d["rows"]] == ["B", "D", "E"]


def test_the_committed_file_matches_its_contract():
    with open(os.path.join(ROOT, cb.OUT_REL)) as f:
        d = json.load(f)
    rows = d["rows"]
    assert d["summary"]["count"] == len(rows) and 0 < len(rows) <= cb.MAX_FEATURES
    assert set(d["summary"]["by_class"]) == {"B", "C", "D", "E"}
    assert d["summary"]["agl_floor"] == sum(1 for r in rows if r["lo"]["ref"] == "AGL") > 3000
    assert d["ground"]["zoom"] == cb.GROUND_TILE_Z == 9
    assert "ground_not_read" not in d["summary"]["dropped"], "every transition area's ground was read"
    assert d["summary"]["to_overlying"] == sum(1 for r in rows if r["hi"]["ref"] == "OVL") > 0
    for r in rows:
        assert r["c"] in ("B", "C", "D", "E")
        assert ("et" in r) == (r["c"] == "E") and r.get("et", "E2") in ("E2", "E3", "E4", "E5")
        if r["lo"]["ref"] == "AGL":
            lo = r["lo"]
            assert r.get("et") == "E5" and r["hi"]["ref"] == "OVL", "only an E5 floor is written above the ground"
            assert lo["ft"] > 0 and lo["gn"] >= 3 and 0 <= lo["gmin"] <= lo["g"] <= lo["gmax"] < 9000, lo
        if r["hi"]["ref"] == "OVL":
            assert r["c"] == "E" and "ft" not in r["hi"], "only Class E may rise to the overlying airspace"
            assert r["lo"]["ref"] in ("SFC", "AGL") or (r["lo"]["ref"] == "MSL" and r["lo"]["ft"] > 0)
            continue
        assert r["hi"]["ref"] == "MSL" and r["hi"]["ft"] > 0
        assert r["lo"]["ref"] == "SFC" or (r["lo"]["ref"] == "MSL" and 0 < r["lo"]["ft"] < r["hi"]["ft"])
        for ring in r["r"]:
            assert len(ring) >= 4 and ring[0] == ring[-1]
    # the client's Law IV cap is the builder's
    with open(os.path.join(ROOT, "client", "src", "lib", "classAirspace", "classAirspaceModel.ts")) as f:
        assert f"export const maxFeatures = {cb.MAX_FEATURES};" in f.read()


# ── E5 transition areas (open_questions ca2b) ──────────────────────────────────
def _e5(**kw):
    base = dict(LOCAL_TYPE="CLASS_E5", CLASS="E", NAME="ABERDEEN CLASS E5", IDENT=None, ICAO_ID=None, SECTOR=None,
                LOWER_VAL=700, LOWER_UOM="FT", LOWER_CODE="SFC", UPPER_VAL=-9998, UPPER_UOM=None, UPPER_CODE=None,
                UPPER_DESC="AA", WKHR_CODE="H24")
    base.update(kw)
    return feat(**base)


def test_e5_keeps_an_above_ground_floor_and_only_e5_may():
    r, why = cb.record_from_feature(_e5())
    assert why is None and r["et"] == "E5" and r["lo"] == {"ref": "AGL", "ft": 700} and r["hi"] == {"ref": "OVL"}
    assert cb.record_from_feature(_e5(LOWER_VAL=1200))[0]["lo"] == {"ref": "AGL", "ft": 1200}
    # an E5 floor written in feet above sea level is exact and needs no ground
    assert cb.record_from_feature(_e5(LOWER_VAL=13100, LOWER_CODE="MSL"))[0]["lo"] == {"ref": "MSL", "ft": 13100}
    # an above-ground floor is kept only under the overlying ceiling
    assert cb.record_from_feature(_e5(UPPER_VAL=14500, UPPER_UOM="FT", UPPER_CODE="MSL", UPPER_DESC="TNI"))[1] == "upper_not_stated_exactly"
    # every other type still drops an above-ground floor by name (Yuma's D, the E2 floors)
    assert cb.record_from_feature(feat(LOWER_VAL=300, LOWER_CODE="SFC"))[1] == "lower_not_stated_exactly"
    assert cb.record_from_feature(_e(LOWER_VAL=700))[1] == "lower_not_stated_exactly"


def test_the_ground_read_mirrors_the_map_terrain_decode():
    # terrarium: (R * 256 + G + B / 256) - 32768, rounded (client/src/lib/elevationDecode.ts)
    assert cb.terrarium_m(128, 0, 0) == 0
    assert cb.terrarium_m(128, 100, 128) == 101  # 100.5 rounds half-up to 101
    assert cb.terrarium_m(127, 255, 0) == -1
    # tile coordinates (client/src/lib/elevation.ts tileCoord): z9, Null Island at the centre
    x, y = cb.tile_coord(0, 0, 9)
    assert (x, y) == (256.0, 256.0)
    x, y = cb.tile_coord(-180, 85.06, 9)
    assert x == 0.0 and y == 0.0
    # bilinear with the far neighbour clamped inside the grid (elevation.ts bilinearSample)
    grid = [0, 10, 20, 30]
    assert cb.bilinear(grid, 2, 0.5, 0.5) == 15
    assert cb.bilinear(grid, 2, 1.0, 1.0) == 30
    assert cb.bilinear(grid, 2, 5, -3) == 10


def test_add_ground_stores_median_and_range_and_drops_an_unread_area_by_name():
    big = [[-76.3, 39.3], [-76.0, 39.3], [-76.0, 39.6], [-76.3, 39.6], [-76.3, 39.3]]
    r, _ = cb.record_from_feature(_e5(geometry=None) if False else _e5())
    r["r"] = [big]
    pts = cb.ground_points(r)
    assert len(pts) >= 1 + 49 + 4 - 1 and all(-76.3 <= p[0] <= -76.0 for p in pts)
    # ground rises west to east 0..300 m; a point below sea level reads as sea level
    ground = lambda lon, lat: (lon + 76.3) / 0.3 * 300 - 20  # noqa: E731
    kept, lost = cb.add_ground([dict(r)], lambda ps: {p: ground(*p) for p in ps})
    lo = kept[0]["lo"]
    assert lost == 0 and lo["ref"] == "AGL" and lo["ft"] == 700
    assert lo["gmin"] == 0.0, "below sea level is sea level"
    assert 100 < lo["g"] < 160 and lo["gmax"] == 280.0 and lo["gn"] == len(pts)
    # no ground read -> dropped, never drawn from sea level; a B/C/D row passes through untouched
    b = cb.record_from_feature(feat())[0]
    kept, lost = cb.add_ground([dict(r), b], lambda ps: {})
    assert lost == 1 and kept == [b]


def test_build_doc_without_a_ground_read_drops_e5_by_name():
    d = cb.build_doc([feat(), _e5(OBJECTID=7)], 1798027473868, "2026-12-26T00:00:00Z")
    assert d["summary"]["count"] == 1 and d["summary"]["dropped"] == {"ground_not_read": 1}
    flat = lambda ps: {p: 50.0 for p in ps}  # noqa: E731
    d = cb.build_doc([feat(), _e5(OBJECTID=7)], 1798027473868, "2026-12-26T00:00:00Z", flat)
    assert d["summary"]["agl_floor"] == 1 and d["rows"][1]["lo"]["g"] == 50.0 and d["ground"]["zoom"] == 9


def test_e5_outlines_are_simplified_and_stay_closed():
    circle = [[round(-76 + 0.2 * __import__("math").cos(k / 64 * 6.2832), 5), round(39 + 0.2 * __import__("math").sin(k / 64 * 6.2832), 5)] for k in range(64)]
    circle.append(list(circle[0]))
    out = cb.simplify_ring(circle, cb.E5_SIMPLIFY_DEG)
    assert 4 <= len(out) < len(circle) and out[0] == out[-1]
    assert cb.simplify_ring(circle, 0) == circle
    r, _ = cb.record_from_feature(_e5(geom={"rings": [circle]}))
    assert len(r["r"][0]) == len(out)
    # B/C/D keep the service's own outline
    assert len(cb.record_from_feature(feat(geom={"rings": [circle]}))[0]["r"][0]) == len(circle)
