"""test_dams_build.py: US dams builder (scripts/dams_build.py, USACE National Inventory of Dams).
No network: decode tables, placeholder handling, the public-fields-only rule (no owner names),
condition "not published" handling, zoom gates, position confidence, the Law IV cap, and the
committed tiles' meta."""
import importlib.util
import json
import os

import pytest

_spec = importlib.util.spec_from_file_location(
    "dams_build", os.path.join(os.path.dirname(__file__), "scripts", "dams_build.py"))
db = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(db)

ROOT = os.path.dirname(os.path.abspath(__file__))


def row(**kw):
    base = {"nidId": "TX00001", "name": "Test Dam", "otherNames": None, "latitude": "31.12345", "longitude": "-97.54321",
            "state": "Texas", "stateKey": "TX", "county": "Bell", "city": "Belton", "riverName": "Leon River",
            "ownerNames": "JOHN Q PRIVATE", "primaryOwnerTypeId": "Private", "primaryPurposeId": "Recreation",
            "purposeIds": "Recreation", "primaryDamTypeId": "Earth", "yearCompleted": "1962", "damHeight": "30",
            "nidHeight": "32", "nidStorage": "120", "maxDischarge": "450", "publicHazardId": "Low",
            "conditionAssessId": "Fair", "conditionAssessDate": "2024-05-01", "inspectionDate": "2024-05-01",
            "fedRegulatedId": "No", "dataUpdated": "2026-10-06"}
    base.update(kw)
    return base


def test_owner_names_never_reach_the_tiles():
    p = db.record_from_row(row())["p"]
    assert "JOHN Q PRIVATE" not in json.dumps(p)
    assert p["ow"] == "Private"


@pytest.mark.parametrize("ty,kind", [
    ("Earth", "embankment"), ("Rockfill", "embankment"), ("Gravity", "concrete"), ("Concrete", "concrete"),
    ("Buttress", "concrete"), ("Masonry", "concrete"), ("Stone", "concrete"), ("Roller-Compacted Concrete", "concrete"),
    ("Arch", "arch"), ("Multi-Arch", "arch"), ("Timber Crib", "other"), ("Other", "other"), (None, "other"), ("", "other"),
])
def test_kind_only_from_the_primary_dam_type(ty, kind):
    assert db.dam_kind(ty) == kind
    assert set(db.KIND_OF_TYPE.values()) <= set(db.KINDS)


@pytest.mark.parametrize("src,code", [("High", "H"), ("Significant", "S"), ("Low", "L"), ("Undetermined", "U"), ("", "U"), (None, "U")])
def test_hazard_decode(src, code):
    assert db.record_from_row(row(publicHazardId=src))["p"]["hz"] == code


@pytest.mark.parametrize("src,code", [("Satisfactory", "S"), ("Fair", "F"), ("Poor", "P"), ("Unsatisfactory", "U"),
                                      ("Not Rated", "N"), ("Not Available", None), ("", None), (None, None)])
def test_condition_not_available_is_not_a_rating(src, code):
    p = db.record_from_row(row(conditionAssessId=src))["p"]
    assert p.get("ca") == code
    if code is None:
        assert "cad" not in p   # no date for a rating that was not published


@pytest.mark.parametrize("val", ["None", "N/A", " n/a ", "Unknown", "none", "-"])
def test_placeholder_names_become_not_stated(val):
    p = db.record_from_row(row(city=val, riverName=val, otherNames=val))["p"]
    assert "ci" not in p and "rv" not in p and "on" not in p


def test_hydroelectric_flag_only_from_the_purposes_field():
    assert db.record_from_row(row(purposeIds="Hydroelectric;Recreation", primaryPurposeId="Recreation"))["p"]["hy"] == 1
    assert "hy" not in db.record_from_row(row())["p"]


@pytest.mark.parametrize("h,s,hz,gate", [
    (120, 5, "L", 0), (10, 150000, "U", 0), (60, 5, "L", 4), (10, 20000, "L", 4),
    (20, 100, "H", 6), (20, 100, "S", 6), (20, 100, "L", 9), (None, None, "U", 9),
])
def test_zoom_gates(h, s, hz, gate):
    assert db.zoom_gate(h, s, hz) == gate
    assert gate in db.GATES


def test_zoom_gate_filter_has_one_branch_per_gate():
    f = db.zoom_gate_filter()["*"]
    assert f[0] == "any" and len(f) == 1 + len(db.GATES)


@pytest.mark.parametrize("lat,lon,ok", [("0", "-90", False), ("35", "0", False), ("", "-90", False), (None, None, False),
                                        ("95", "-90", False), ("13.4", "144.7", True), ("35.1", "-95.2", True)])
def test_unusable_positions_are_dropped(lat, lon, ok):
    assert (db.record_from_row(row(latitude=lat, longitude=lon)) is not None) == ok


@pytest.mark.parametrize("lat,lon,q", [("43.43", "-91.45", 2), ("41.5172", "-93.7921", 4), ("44.9007", "-95.71268", 4),
                                       ("35.1", "-95.12345", 1), ("35.100", "-95.20", 1), ("36", "-95.2", 0)])
def test_position_confidence_from_published_decimals(lat, lon, q):
    assert db.record_from_row(row(latitude=lat, longitude=lon))["p"]["pq"] == q


def test_zero_and_missing_numbers_are_not_stated():
    p = db.record_from_row(row(yearCompleted="0", damHeight="", nidStorage="0", maxDischarge=None))["p"]
    for k in ("yc", "dh", "sto", "md"):
        assert k not in p


def test_cap_downsamples_by_priority_and_counts():
    recs = [{"p": {"zg": g, "sto": s, "id": i}} for i, (g, s) in enumerate([(9, 1), (0, 5), (6, 3), (9, 100), (4, 2)])]
    kept, dropped = db.downsample(recs, cap=3)
    assert dropped == 2
    assert [r["p"]["zg"] for r in kept] == [0, 4, 6]
    assert db.downsample(recs, cap=10) == (recs, 0)


def test_committed_meta_matches_the_build_tables():
    with open(os.path.join(ROOT, "client/public/tiles/dams.meta.json")) as f:
        meta = json.load(f)
    s = meta["summary"]
    assert meta["kind_order"] == list(db.KINDS)
    assert meta["hazard_order"] == list(db.HAZARDS.values())
    assert s["count"] <= db.MAX_FEATURES
    assert s["count"] + s["dropped_no_position"] + s["dropped_over_cap"] == s["source_rows"]
    assert sum(s["by_hazard"].values()) == s["count"]
    assert sum(s["by_kind"].values()) == s["count"]
    assert sum(s["by_gate"].values()) == s["count"]
    assert meta["zoom"]["max"] == db.MAX_ZOOM
    assert os.path.getsize(os.path.join(ROOT, "client/public/tiles/dams.pmtiles")) < 16_000_000


def test_client_cap_mirrors_the_build():
    with open(os.path.join(ROOT, "client/src/lib/dams.ts")) as f:
        src = f.read()
    assert f"DAM_MAX_FEATURES = {db.MAX_FEATURES}" in src
