"""test_asset_events_build.py: events on oil and gas assets (scripts/asset_events_build.py).
No network: PHMSA rows to RAW incident features (only the listed columns are read, never the
forms' personal names), the lod rule, status changes between two builds, the spec."""
import importlib.util
import io
import json
import os
import zipfile

_spec = importlib.util.spec_from_file_location(
    "asset_events_build", os.path.join(os.path.dirname(__file__), "scripts", "asset_events_build.py"))
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

HEAD = ["REPORT_NUMBER", "NAME", "LOCAL_DATETIME", "LOCATION_LATITUDE", "LOCATION_LONGITUDE", "COMMODITY_RELEASED_TYPE",
        "FATAL", "INJURE", "SYSTEM_PART_INVOLVED", "ON_OFF_SHORE", "ONSHORE_STATE_ABBREVIATION", "ONSHORE_COUNTY_NAME",
        "OFFSHORE_STATE_ABBREVIATION", "OFF_INSTATE_AREA", "PIPE_FAC_NAME", "CAUSE", "CAUSE_DETAILS", "EST_COST_PROP_DAMAGE",
        "ADDITIONAL_NRC_REPORT_NUMBERS", "UNINTENTIONAL_RELEASE_BBLS", "PREPARER_NAME", "LOCAL_CONTACT_NAME"]


def zip_of(rows):
    text = "\t".join(HEAD) + "\n" + "\n".join("\t".join(r.get(h, "") for h in HEAD) for r in rows) + "\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("accident_hazardous_liquid_jan2010_present.txt", text)
    return buf.getvalue()


ROW = {"REPORT_NUMBER": "20260030", "NAME": "PHILLIPS 66 PIPELINE LLC", "LOCAL_DATETIME": "1/31/2026 15:05",
       "LOCATION_LATITUDE": "35.686801", "LOCATION_LONGITUDE": "-101.362486", "COMMODITY_RELEASED_TYPE": "CRUDE OIL",
       "FATAL": "0", "INJURE": "0", "ON_OFF_SHORE": "ONSHORE", "ONSHORE_STATE_ABBREVIATION": "TX",
       "ONSHORE_COUNTY_NAME": "HUTCHINSON", "CAUSE": "NATURAL FORCE DAMAGE", "UNINTENTIONAL_RELEASE_BBLS": "3",
       "EST_COST_PROP_DAMAGE": "12000", "PREPARER_NAME": "A PERSON", "LOCAL_CONTACT_NAME": "ANOTHER PERSON"}


def test_incident_is_a_raw_record_without_personal_names():
    feats, meta = ev.incident_features("hl", ev.phmsa_rows(zip_of([ROW])))
    assert meta == {"rows": 1, "no_position": 0, "no_date": 0}
    p = feats[0]["properties"]
    assert p["source"] == "phmsa" and p["confidence"] == "source" and p["zg"] == 4 and p["serious"] is False
    assert p["when"] == "2026-01-31 15:05" and p["year"] == 2026 and p["release"] == 3.0 and p["unit"] == "bbl"
    assert p["place"] == "HUTCHINSON, TX" and p["prop_usd"] == 12000.0 and p["sid"] == "20260030"
    assert "A PERSON" not in json.dumps(feats) and "ANOTHER PERSON" not in json.dumps(feats)
    assert all(v not in (None, "") for v in p.values())
    assert set(p) - {"source", "confidence", "zg"} <= set(ev.INCIDENT_FIELDS)


def test_a_death_or_injury_enters_at_z0_and_bad_rows_are_counted_not_guessed():
    rows = [{**ROW, "REPORT_NUMBER": "1", "INJURE": "2"}, {**ROW, "REPORT_NUMBER": "2", "LOCATION_LATITUDE": ""},
            {**ROW, "REPORT_NUMBER": "3", "LOCAL_DATETIME": "sometime"}, {**ROW, "REPORT_NUMBER": "4", "LOCATION_LATITUDE": "0",
                                                                          "LOCATION_LONGITUDE": "0"}]
    feats, meta = ev.incident_features("hl", ev.phmsa_rows(zip_of(rows)))
    assert len(feats) == 1 and feats[0]["properties"]["zg"] == 0 and feats[0]["properties"]["serious"] is True
    assert meta["no_position"] == 2 and meta["no_date"] == 1


def _layer(path, feats):
    with open(path, "w") as f:
        for i, st in feats:
            f.write(json.dumps({"type": "Feature", "id": i, "properties": {"status": st, "n": f"W{i}", "sid": str(i)},
                                "geometry": {"type": "Point", "coordinates": [1.0, 2.0]}}) + "\n")


def test_status_changes_between_two_builds(tmp_path):
    _layer(tmp_path / "a.geojsonl", [(1, "completed"), (2, "shut_in"), (3, "unknown")])
    _layer(tmp_path / "b.geojsonl", [(1, "completed"), (2, "abandoned"), (4, "construction")])
    ch = ev.status_changes("wells", str(tmp_path / "a.geojsonl"), str(tmp_path / "b.geojsonl"), "2026-11-08", "2026-12-08")
    got = {(f["properties"]["asset_id"], f["properties"]["change"], f["properties"].get("from_status"), f["properties"].get("to_status"))
           for f in ch}
    assert got == {("2", "status_changed", "shut_in", "abandoned"), ("3", "removed", "unknown", None), ("4", "added", None, "construction")}
    for f in ch:
        assert f["properties"]["confidence"] == "derived" and f["properties"]["source"] == "own_builds"
        assert set(f["properties"]) - {"source", "confidence", "zg"} <= set(ev.CHANGE_FIELDS)


def test_spec_and_files(tmp_path):
    feats, _ = ev.incident_features("hl", ev.phmsa_rows(zip_of([ROW])))
    counts = ev.write(str(tmp_path), feats, None, "2026-12-08")
    spec = json.load(open(tmp_path / "spec.json"))
    assert counts == {"phmsa": 1, "own_builds": 0}
    assert [s["id"] for s in spec["sublayers"]] == ["pipeline_incidents"] and [s["id"] for s in spec["sources"]] == ["phmsa"]
    assert all(s["commercial_use"] is True for s in spec["sources"])
    assert os.path.exists(tmp_path / "pipeline_incidents.geojsonl") and not os.path.exists(tmp_path / "status_changes.geojsonl")
    ev.write(str(tmp_path / "b"), feats, [], "2026-12-08")
    assert [s["id"] for s in json.load(open(tmp_path / "b" / "spec.json"))["sublayers"]] == ["pipeline_incidents", "status_changes"]


def test_a_longitude_filed_without_its_minus_sign_is_restored_and_said():
    rows = [{**ROW, "REPORT_NUMBER": "1", "LOCATION_LATITUDE": "29.03909", "LOCATION_LONGITUDE": "90.90337"},
            {**ROW, "REPORT_NUMBER": "2", "LOCATION_LATITUDE": "13.45", "LOCATION_LONGITUDE": "144.7"}, {**ROW, "REPORT_NUMBER": "3"}]
    feats, meta = ev.incident_features("hl", ev.phmsa_rows(zip_of(rows)))
    fixed, guam, plain = feats
    assert fixed["geometry"]["coordinates"] == [-90.90337, 29.03909] and meta["longitude_sign_restored"] == 1
    assert fixed["properties"]["lonfix"] is True and fixed["properties"]["confidence"] == "derived"
    assert guam["geometry"]["coordinates"][0] == 144.7
    assert all("lonfix" not in f["properties"] and f["properties"]["confidence"] == "source" for f in (guam, plain))


def test_the_source_date_is_the_files_own_not_the_download_day():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(zipfile.ZipInfo("form.pdf", (2023, 7, 10, 0, 0, 0)), "x")
        z.writestr(zipfile.ZipInfo("incident_x.txt", (2026, 2, 27, 13, 9, 0)), "x")
    assert ev.file_date(buf.getvalue()) == "2026-02-27"


def test_committed_meta_file_agrees_with_the_served_archive():
    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, ev.META_REL)) as f:
        meta = json.load(f)
    s = meta["summary"]
    assert s["count"] == sum(s["by_system"].values()) == meta["sources"][0]["feature_count"]
    assert {x["id"]: x["feature_count"] for x in meta["tileset"]["sublayers"]}["pipeline_incidents"] == s["count"]
    assert s["newest"] <= meta["source_date"]
    assert os.path.getsize(os.path.join(root, ev.TILES_REL)) > 1_000_000
