"""test_wells_build.py: oil and gas wells tileset builder (scripts/wells_build.py).
No network: status/purpose decode per register, the left-out rows, the contract
feature shape (stable id, source, confidence, zg, no empty values), per-row ids,
the spec's licences and lod, and the tables equal to the client registry."""
import importlib.util
import io
import json
import os
import re
import zipfile

import pytest

_spec = importlib.util.spec_from_file_location(
    "wells_build", os.path.join(os.path.dirname(__file__), "scripts", "wells_build.py"))
wb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wb)

BOEM_HEAD = ('"API_WELL_NUMBER","WELL_NAME","WELL_NAME_SUFFIX","BOTM_LEASE_NUMBER","BOTM_AREA_CODE","BOTM_BLOCK_NUMBER",'
             '"COMPANY_NAME","WELL_SPUD_DATE","BH_TOTAL_MD","WELL_BORE_TVD","WELL_TD_SS","RKB_ELEVATION",'
             '"WELL_BP_ST_KICKOFF_MD","TOTAL_DEPTH_DATE","BOREHOLE_STAT_DT","WELL_TYPE_CODE","BOREHOLE_STAT_CD",'
             '"CASING_CUT_CODE","WATER_DEPTH","UNDWTR_COMP_STUB","SURF_LEASE_NUMBER","SURF_LATITUDE","SURF_LONGITUDE",'
             '"BOTM_LATITUDE","BOTM_LONGITUDE","REGION_CODE"')


def boem_zip(rows):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("BoreholeRawData/mv_boreholes_all.txt", BOEM_HEAD + "\n" + "\n".join(rows) + "\n")
    return buf.getvalue()


def boem_row(api, code, ty="D", lat="28.9", lon="-89.6"):
    return (f'"{api}","  001","ST00BP00","G01589","WD","   76","Humble Oil",11/20/1968,"10000","9000","9910","90","",'
            f'11/25/1968,12/1/1968,"{ty}","{code}","Y","180","N","G01589","{lat}","{lon}","{lat}","{lon}","G"')


@pytest.mark.parametrize("code,expected", [
    ("COM", "completed"), ("DRL", "construction"), ("APD", "proposed"), ("AST", "proposed"), ("DSI", "shut_in"),
    ("TA", "shut_in"), ("PA", "abandoned"), ("ST", "unknown"), ("VCW", "unknown"), ("XYZ", "unknown"),
])
def test_boem_status_decode(code, expected):
    recs, _ = wb.boem_records(boem_zip([boem_row("177190131200", code)]))
    assert recs[0]["status"] == expected


def test_boem_completed_is_never_operating_and_cancelled_is_left_out_and_counted():
    recs, meta = wb.boem_records(boem_zip([boem_row("1", "COM"), boem_row("2", "CNL"), boem_row("3", "PA", lat="")]))
    assert len(recs) == 1 and recs[0]["status"] == "completed" and "operating" not in {r["status"] for r in recs}
    assert meta["dropped_cancelled"] == 1 and meta["no_position"] == 1
    r = recs[0]
    assert r["code"] == "Borehole completed (BOEM COM)" and r["since"] == "1968-12-01" and r["spud"] == "1968-11-20"
    assert r["td_m"] == round(10000 * 0.3048, 1) and r["wd_m"] == round(180 * 0.3048, 1) and r["kind"] == "development"


@pytest.mark.parametrize("status,expected", [
    ("PRODUCING", "operating"), ("INJECTING", "operating"), ("ONLINE/OPERATIONAL", "operating"), ("DRILLING", "construction"),
    ("SUSPENDED", "shut_in"), ("CLOSED", "shut_in"), ("P&A", "abandoned"), ("PLUGGED", "abandoned"), ("JUNKED", "abandoned"),
    ("RE-CLASS TO DEV", "unknown"), ("BLOWOUT", "unknown"), (None, "unknown"),
])
def test_sodir_status_decode(status, expected):
    recs, _ = wb.sodir_records({"features": [{"attributes": {"wlbStatus": status, "wlbNpdidWellbore": 2, "wlbPurpose": "WILDCAT"},
                                              "geometry": {"x": 2.7, "y": 56.9}}]})
    assert recs[0]["status"] == expected and recs[0]["kind"] == "exploration"


def test_sodir_never_drilled_left_out_and_rig_named():
    doc = {"features": [
        {"attributes": {"wlbStatus": "WILL NEVER BE DRILLED", "wlbNpdidWellbore": 1}, "geometry": {"x": 2.0, "y": 56.0}},
        {"attributes": {"wlbStatus": "DRILLING", "wlbNpdidWellbore": 2, "wlbPurpose": "PRODUCTION", "wlbDrillingFacility": "DEEPSEA X",
                        "wlbFacilityTypeDrilling": "SEMISUB STEEL", "wlbDrillingFacilityFixedOrMove": "MOVEABLE",
                        "wlbEntryDate": 1764547200000}, "geometry": {"x": 2.0, "y": 56.0}}]}
    recs, meta = wb.sodir_records(doc)
    assert meta["dropped_never_drilled"] == 1 and len(recs) == 1
    assert recs[0]["rig"] == "DEEPSEA X" and recs[0]["rigtype"] == "SEMISUB STEEL, moveable" and recs[0]["spud"] == "2025-12-01"


@pytest.mark.parametrize("status,expected", [
    ("Constructed", "completed"), ("Constructing", "construction"), ("Suspended", "shut_in"), ("Decomissioned", "abandoned"),
    ("Something", "unknown"),
])
def test_nsta_status_decode(status, expected):
    recs, _ = wb.nsta_records({"features": [{"attributes": {"WELLOPSTAT": status, "WELLREGNO": "1/04- 1", "CURRWELLIN": "Exploration",
                                                            "FACILITY": "No Data Available"}, "geometry": {"x": -0.3, "y": 60.9}}]})
    assert recs[0]["status"] == expected and recs[0]["kind"] == "exploration" and recs[0]["rig"] is None


def test_feature_shape_and_per_row_ids(tmp_path):
    recs, _ = wb.boem_records(boem_zip([boem_row("9", "DRL"), boem_row("9", "PA")]))
    counts = wb.write_contract(recs, str(tmp_path), {"boem": "2026-12-08", "sodir": "2026-12-08", "nsta": "2026-12-08"})
    feats = [json.loads(line) for line in open(tmp_path / "wells.geojsonl")]
    assert counts == {"boem": 2, "registers_agg": 4} and len({f["id"] for f in feats}) == 2
    p = feats[0]["properties"]
    assert p["source"] == "boem" and p["confidence"] == "source" and p["zg"] == 0 and "tippecanoe" not in feats[0]
    assert feats[1]["properties"]["zg"] == 8 and feats[1]["properties"]["sid"] == "9#2"
    assert feats[0]["id"] == wb.stable_id("boem", "9") and 0 <= feats[0]["id"] < 2 ** 53
    for f in feats:
        assert all(v not in (None, "") for v in f["properties"].values())
        assert set(f["properties"]) - {"source", "confidence", "zg"} <= set(wb.FIELDS)
    spec = json.load(open(tmp_path / "spec.json"))
    assert spec["contract"] == 1 and spec["id"] == "wells"
    assert all(s["commercial_use"] is True and s["licence_clause"] for s in spec["sources"])
    sub = next(s for s in spec["sublayers"] if s["id"] == "wells")
    assert sub["fields"]["status"]["enum"] == list(wb.STATUSES)
    assert sorted({r["minzoom"] for r in sub["lod"]}) == sorted(set(wb.GATE.values()))


def test_tables_equal_the_client_registry():
    root = os.path.dirname(os.path.abspath(__file__))
    ts = open(os.path.join(root, "client", "src", "lib", "assetStatus.ts")).read()
    order = re.search(r"WELL_STATUS_ORDER: readonly WellStatus\[\] = \[([^\]]+)\]", ts).group(1)
    assert list(wb.STATUSES) == re.findall(r'"([a-z_]+)"', order)
    wells = open(os.path.join(root, "client", "src", "lib", "wells.ts")).read()
    kinds = re.search(r"WELL_KIND_ORDER: readonly WellKind\[\] = \[([^\]]+)\]", wells).group(1)
    assert list(wb.KINDS) == re.findall(r'"([a-z_]+)"', kinds)
    assert re.search(r"WELL_MAX_FEATURES = (\d+)", wells).group(1) == str(wb.MAX_FEATURES)
    assert set(wb.GATE) == set(wb.STATUSES)
    levels = re.search(r"WELL_AGG_LEVELS: [^=]+= \[(.+?)\];", wells).group(1)
    assert [(int(a), float(b)) for a, b in re.findall(r"\[(\d+), (\d+(?:\.\d+)?)\]", levels)] == list(wb.AGG_LEVELS)


def test_aggregate_counts_exactly_the_wells_not_drawn_individually_at_each_zoom():
    import random
    rnd = random.Random(7)
    recs = [{"source": "boem", "sid": str(i), "lon": rnd.uniform(-98, 10), "lat": rnd.uniform(20, 62),
             "status": rnd.choice(wb.STATUSES), "code": "x", "kind": "development"} for i in range(3000)]
    agg = wb.aggregate_features(recs)
    for z in range(0, 6):
        level = wb.level_for_zoom(z)
        total = sum(f["properties"]["point_count"] for f in agg if f["properties"]["zl"] == level)
        individual = sum(1 for r in recs if wb.GATE[r["status"]] <= z)
        assert total + individual == len(recs), f"z{z}: {total} + {individual}"
    for f in agg:
        p = f["properties"]
        assert p["confidence"] == "derived" and p["source"] == wb.AGG_SOURCE and p["zg"] == p["zl"]
        assert p["point_count"] == sum(p.get(f"c_{s}", 0) for s in wb.STATUSES)
        assert "c_construction" not in p and "c_proposed" not in p      # drawn individually from z0, never counted
        deg = p["cell_deg"]
        lon, lat = f["geometry"]["coordinates"]
        assert abs(((lon + 180) / deg) % 1 - 0.5) < 1e-6 and abs(((lat + 90) / deg) % 1 - 0.5) < 1e-6   # the cell centre
    assert len({f["id"] for f in agg}) == len(agg)


def gis_row(api, code, x=-90.2, y=27.8, **kw):
    a = {"API_NUMBER": api, "STATUS": code, "TYPE_CODE": "D", "WELL_NAME": " A003", "OPERATOR": "02957",
         "SPUD_DATE": "5/8/1984", "DEPTH": "2315", **kw}
    return {"attributes": a, "geometry": {"x": x, "y": y}}


def test_boem_map_service_rows_have_the_register_shape_and_say_what_they_lack():
    recs, meta = wb.boem_gis_records({"features": [
        gis_row("608115007000", "PA"), gis_row("2", "CNL"), gis_row("3", "COM", x=0, y=0), gis_row("4", "DRL", x=None),
        gis_row("5", "COM", x=-119.6, y=34.3), gis_row("6", "ZZ", x=-150.0, y=70.5), gis_row("7", "TA", x=-72.0, y=39.0)]})
    assert meta["rows"] == 7 and meta["dropped_cancelled"] == 1 and meta["no_position"] == 2
    r = recs[0]
    assert (r["status"], r["spud"], r["wd_m"], r["n"]) == ("abandoned", "1984-05-08", round(2315 * 0.3048, 1), "A003")
    assert r["op"] == "BOEM company number 02957" and r["datum"] == "wgs84" and "since" not in r and "lease" not in r
    assert [x["region"] for x in recs] == ["Gulf of America", "Pacific", "Alaska", "Atlantic"]
    assert recs[2]["status"] == "unknown"
    assert set(wb.to_feature(r)["properties"]) <= set(wb.FIELDS) | {"source", "confidence", "zg"}


def test_committed_meta_file_agrees_with_the_served_archive():
    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, wb.META_REL)) as f:
        meta = json.load(f)
    s = meta["summary"]
    assert s["count"] == sum(s["by_source"].values()) == sum(s["by_status"].values()) == sum(x["feature_count"] for x in meta["sources"])
    assert {x["id"]: x["feature_count"] for x in meta["tileset"]["sublayers"]}["wells"] == s["count"]
    assert os.path.getsize(os.path.join(root, wb.TILES_REL)) > 1_000_000
