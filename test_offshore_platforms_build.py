"""test_offshore_platforms_build.py: offshore oil and gas platforms builder
(scripts/offshore_platforms_build.py). No network: decode tables, filters,
coordinate conversion, dedupe on small inline fixtures, and the committed file."""
import importlib.util
import io
import json
import os
import zipfile

import pytest

_spec = importlib.util.spec_from_file_location(
    "offshore_platforms_build", os.path.join(os.path.dirname(__file__), "scripts", "offshore_platforms_build.py"))
plat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plat)


@pytest.mark.parametrize("kind,expected", [
    ("JACKET 4 LEGS", "fixed"), ("CONDEEP 3 SHAFTS", "fixed"), ("CONCRETE STRUCTURE", "fixed"), ("MONOTOWER", "fixed"),
    ("JACK-UP 3 LEGS", "fixed"), ("FPSO", "floating"), ("FSU", "floating"), ("SEMISUB STEEL", "floating"),
    ("TLP CONCRETE", "floating"), ("SPAR", "floating"), ("MOPUStor", "floating"), ("MULTI WELL TEMPLATE", "subsea"),
    ("SINGLE WELL TEMPLATE", "subsea"), ("SUBSEA STRUCTURE", "subsea"), ("LOADING SYSTEM", "loading"), ("SOMETHING", "unstated"),
])
def test_sodir_kind_decode(kind, expected):
    assert plat.sodir_kind(kind) == expected


def test_boem_type_codes_decode_and_words_come_from_boems_own_table():
    assert plat.BOEM_KIND["CAIS"] == "fixed" and plat.BOEM_KIND["SPAR"] == "floating" and plat.BOEM_KIND["SSTMP"] == "subsea"
    assert set(plat.BOEM_KIND.values()) <= set(plat.KINDS)
    assert plat.BOEM_TYPE_WORDS["WP"] == "Well protector"


def test_osm_filter_keeps_oil_gas_and_untagged_purpose_but_not_other_platforms():
    assert plat.osm_is_oil_gas_candidate({"man_made": "offshore_platform", "substance": "oil"})
    assert plat.osm_is_oil_gas_candidate({"man_made": "offshore_platform"})  # purpose not tagged: kept, card says so
    assert not plat.osm_is_oil_gas_candidate({"man_made": "offshore_platform", "power": "substation"})
    for cat in ("research", "observation", "windturbine", "substation", "artificial_island"):
        assert not plat.osm_is_oil_gas_candidate({"seamark:platform:category": cat})


def test_osm_kind_never_claims_a_structure_the_tags_do_not_state():
    assert plat.osm_kind({"seamark:platform:category": "fpso"}) == "floating"
    assert plat.osm_kind({"seamark:platform:category": "mooring"}) == "loading"
    assert plat.osm_kind({"seamark:platform:category": "production"}) == "unstated"
    assert plat.osm_kind({"seamark:platform:category": "drilling"}) == "unstated"  # never relabelled a fixed "rig"


@pytest.mark.parametrize("tags,expected", [
    # 2026-12-08 (Map Master Prompt Part 4): the four legacy codes split into the shared six-class decode.
    # Each former case is kept and now asserts the finer class its tag decodes to.
    ({}, "unknown"), ({"disused": "yes"}, "shut_in"), ({"abandoned:man_made": "offshore_platform"}, "abandoned"),
    ({"construction": "yes"}, "construction"), ({"seamark:status": "preliminary"}, "proposed"),
    ({"disused:man_made": "offshore_platform"}, "shut_in"), ({"abandoned": "yes"}, "abandoned"),
    ({"abandoned": "yes", "disused": "yes"}, "abandoned"), ({"construction:man_made": "offshore_platform"}, "construction"),
    ({"proposed:man_made": "offshore_platform"}, "proposed"), ({"proposed": "yes"}, "proposed"),
    ({"construction": "bridge"}, "unknown"),
])
def test_osm_status(tags, expected):
    assert plat.osm_status(tags) == expected


def test_osm_product_ignores_bare_yes():
    assert plat.osm_product({"substance": "oil;gas"}) == "oil and gas"
    assert plat.osm_product({"production": "yes"}) is None
    assert plat.osm_product({"seamark:platform:category": "gas"}) == "gas"
    assert plat.osm_product({}) is None


def test_ed50_to_wgs84_shift_is_the_expected_size_and_direction():
    lat, lon = plat.ed50_to_wgs84(56.9, 2.45)
    d = plat.metres_between((2.45, 56.9), (lon, lat))
    assert 50 < d < 200            # ED50 sits ~100 m off WGS84 in the North Sea
    assert lat < 56.9 and lon < 2.45
    assert plat.dms(56, 54, 30, "N") == pytest.approx(56.90833, abs=1e-4)
    assert plat.dms(2, 27, 15, "W") < 0


def _boem_zip(rows):
    head = ["AREA_CODE", "BLOCK_NUMBER", "FIELD_NAME_CODE", "STRUCTURE_NAME", "STRUCTURE_NUMBER", "STRUC_TYPE_CODE",
            "BUS_ASC_NAME", "COMPLEX_ID_NUM", "MAJ_STRUC_FLAG", "INSTALL_DATE", "REMOVAL_DATE", "HELIPORT_FLAG",
            "LEASE_NUMBER", "WATER_DEPTH", "LATITUDE", "LONGITUDE", "MANNED_24_HR_FL"]
    out = io.StringIO()
    out.write(",".join(f'"{h}"' for h in head) + "\n")
    for r in rows:
        out.write(",".join(f'"{r.get(h, "")}"' for h in head) + "\n")
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("PlatStrucRawData/mv_platstruc_structures.txt", out.getvalue())
    return b.getvalue()


def test_boem_one_feature_per_standing_complex_removed_left_out():
    z = _boem_zip([
        {"COMPLEX_ID_NUM": "10", "STRUCTURE_NUMBER": "1", "STRUC_TYPE_CODE": "FIXED", "AREA_CODE": "SS", "BLOCK_NUMBER": "28",
         "STRUCTURE_NAME": "A", "BUS_ASC_NAME": "Op LLC", "INSTALL_DATE": "1/1/1990", "WATER_DEPTH": "100",
         "LATITUDE": "28.5", "LONGITUDE": "-91.0", "MANNED_24_HR_FL": "Y"},
        {"COMPLEX_ID_NUM": "10", "STRUCTURE_NUMBER": "2", "STRUC_TYPE_CODE": "CAIS", "INSTALL_DATE": "1/1/1985",
         "LATITUDE": "28.5001", "LONGITUDE": "-91.0001"},
        {"COMPLEX_ID_NUM": "11", "STRUCTURE_NUMBER": "1", "STRUC_TYPE_CODE": "FIXED", "REMOVAL_DATE": "1/1/2000",
         "LATITUDE": "28.6", "LONGITUDE": "-91.1"},
    ])
    recs, meta = plat.boem_complexes(z)
    assert meta["removed_dropped"] == 1 and meta["complexes"] == 1
    r = recs[0]
    assert r["kind"] == "fixed" and r["status"] == "unknown" and r["n_struct"] == 2
    assert r["types"] == ["Fixed leg platform", "Caisson"]
    assert r["installed"] == "1985-01-01"          # the complex's earliest install
    assert r["depth_m"] == 30                       # 100 ft
    assert r["manned"] == "yes" and r["name"] == "SS 28 A"
    assert meta["_removed_pts"] == [(-91.1, 28.6)]


def test_osm_platform_on_a_boem_removed_structure_is_dropped_but_not_one_beside_a_standing_one():
    osm = [{"lon": -91.1, "lat": 28.6, "osm": "node/1"}, {"lon": -91.0, "lat": 28.5, "osm": "node/2"},
           {"lon": -80.0, "lat": 20.0, "osm": "node/3"}]
    standing = [{"lon": -91.0, "lat": 28.5}]
    kept, dropped = plat.drop_removed(osm, [(-91.1, 28.6), (-91.0, 28.5)], standing)
    assert dropped == 1 and [o["osm"] for o in kept] == ["node/2", "node/3"]


def test_merge_folds_nearby_osm_into_the_authority_record():
    auth = [{"src": "sodir", "lon": 2.0, "lat": 57.0, "name": "X", "op": "A"}]
    osm = [{"src": "osm", "lon": 2.0005, "lat": 57.0, "osm": "node/5", "product": "oil", "name": "X platform"},
           {"src": "osm", "lon": 3.0, "lat": 57.0, "osm": "node/6"}]
    recs, merged = plat.merge(auth, osm)
    assert merged == 1 and len(recs) == 2
    assert recs[0]["osm"] == "node/5" and recs[0]["product"] == "oil" and recs[0]["op"] == "A"
    assert recs[0]["osm_name"] == "X platform"


def test_committed_file_and_registry_agree():
    with open(plat.OUT) as f:
        doc = json.load(f)
    assert doc["count"] == len(doc["features"]) <= plat.MAX_FEATURES
    assert doc["kind_order"] == list(plat.KINDS) and doc["status_order"] == list(plat.STATUSES)
    assert sum(doc["counts"]["by_kind"].values()) == doc["count"]
    with open(plat.LAYERS_JSON) as f:
        entry = next(e for e in json.load(f)["layers"] if e["id"] == "offshore_platforms")
    assert entry["description"] == plat.registry_description(doc)
    assert entry["kind"] == "raw"


def test_sodir_phase_decode_and_status_order_match_the_shared_client_table():
    """The builder's status classes and Sodir phase table are the ones the map draws
    (client/src/lib/assetStatus.ts ASSET_STATUS_ORDER and SODIR_PHASE_STATUS)."""
    import re
    with open(os.path.join(plat.ROOT, "client", "src", "lib", "assetStatus.ts")) as f:
        ts = f.read()
    order = re.search(r"ASSET_STATUS_ORDER: readonly AssetStatus\[\] = \[([^\]]+)\]", ts).group(1)
    assert list(plat.STATUSES) == re.findall(r'"([a-z_]+)"', order)
    block = re.search(r"SODIR_PHASE_STATUS: Readonly<Record<string, AssetStatus>> = \{([^}]+)\}", ts).group(1)
    ts_table = {k.strip('"'): v for k, v in re.findall(r'("[A-Z ]+"|[A-Z]+): "([a-z_]+)"', block)}
    assert ts_table == plat.SODIR_STATUS
    assert plat.SODIR_STATUS["SHUT DOWN"] == "shut_in" and plat.SODIR_STATUS["FUTURE"] == "proposed"


def test_committed_file_carries_only_the_six_status_classes():
    with open(plat.OUT) as f:
        doc = json.load(f)
    assert {f["properties"]["st"] for f in doc["features"]} <= set(plat.STATUSES)
    assert sum(doc["counts"]["by_status"].values()) == doc["count"]
    # BOEM's register has no producing / idle field: every BOEM complex is "unknown", never "operating"
    assert {f["properties"]["st"] for f in doc["features"] if f["properties"]["s"] == "boem"} == {"unknown"}
