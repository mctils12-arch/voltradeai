"""test_wind_turbines_build.py: wind turbines builder (scripts/wind_turbines_build.py).
No network: decode tables, record shaping, release parsing, summary, and the committed meta file."""
import importlib.util
import json
import os

import pytest

HERE = os.path.dirname(__file__)
_spec = importlib.util.spec_from_file_location("wind_turbines_build", os.path.join(HERE, "scripts", "wind_turbines_build.py"))
wt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wt)

ROW = {"case_id": 3123493, "faa_ors": "40-097555", "t_state": "OK", "t_county": "Ellis County", "p_name": "25 Mile Creek",
       "p_year": 2022, "p_tnum": 60, "p_cap": 250.00, "t_manu": "Vestas", "t_model": "V150-4.2", "t_cap": 4200, "t_hh": 105.00,
       "t_rd": 150.00, "t_ttlh": 180.10, "t_conf_atr": 3, "t_conf_loc": 3, "t_img_date": "1/4/2023", "t_img_src": "Vantor",
       "xlong": -99.75696, "ylat": 36.49125, "eia_id": 65511, "t_retrofit": 0, "t_retro_yr": None, "t_offshore": 0}


@pytest.mark.parametrize("kw,cls", [(None, "unk"), (-9999, "unk"), (660, "lt1"), (999, "lt1"), (1000, "1to2"), (2300, "2to3"),
                                    (3000, "3to4"), (4200, "4to6"), (6000, "ge6"), (14000, "ge6")])
def test_capacity_classes(kw, cls):
    assert wt.cap_class(wt.num(kw)) == cls
    assert cls in wt.CAP_CLASSES


def test_kind_decode_puts_position_honesty_first():
    assert wt.kind(ROW) == "onshore"
    assert wt.kind({**ROW, "t_offshore": 1}) == "offshore"
    assert wt.kind({**ROW, "t_conf_loc": 2}) == "unconfirmed"
    assert wt.kind({**ROW, "t_conf_loc": 1, "t_offshore": 1}) == "unconfirmed"


def test_missing_values_and_sentinels_are_dropped_never_zero():
    assert wt.num(None) is None and wt.num("") is None and wt.num(-9999) is None and wt.num("x") is None
    f = wt.record({**ROW, "t_hh": -9999, "t_cap": None, "t_manu": "missing", "t_img_date": ""})
    p = f["properties"]
    assert "hh" not in p and "kw" not in p and "mf" not in p and "im" not in p
    assert p["c"] == "unk"


def test_record_keeps_the_fields_the_card_needs_in_short_keys():
    f = wt.record(ROW)
    assert f["geometry"]["coordinates"] == [-99.75696, 36.49125]
    p = f["properties"]
    assert p == {"id": 3123493, "n": "25 Mile Creek", "y": 2022, "mf": "Vestas", "md": "V150-4.2", "kw": 4200, "hh": 105,
                 "rd": 150, "th": 180.1, "st": "OK", "co": "Ellis County", "ca": 3, "cl": 3, "im": "2023-01-04", "is": "Vantor",
                 "pn": 60, "pc": 250, "eia": 65511, "faa": "40-097555", "k": "onshore", "c": "4to6"}
    assert wt.record({**ROW, "t_retrofit": 1, "t_retro_yr": 2019})["properties"]["rf"] == 1


@pytest.mark.parametrize("lon,lat", [(None, 36.0), (-99.0, None), (0, 0), (200, 10), (-99, 95)])
def test_bad_positions_are_dropped(lon, lat):
    assert wt.record({**ROW, "xlong": lon, "ylat": lat}) is None


def test_federal_waters_have_no_state():
    p = wt.record({**ROW, "t_state": "NA", "t_county": "NA", "t_offshore": 1})["properties"]
    assert "st" not in p and "co" not in p and p["of"] == 1


def test_image_dates():
    assert wt.iso_date("1/4/2023") == "2023-01-04"
    assert wt.iso_date("12/31/2019") == "2019-12-31"
    assert wt.iso_date("2021-07-11") == "2021-07-11"
    assert wt.iso_date(None) is None and wt.iso_date("soon") is None


def test_release_is_read_from_the_metadata_link():
    assert wt.release_from_page('<a href="../assets/data/uswtdb_V9_1_20260928.xml">') == ("V9.1", "2026-09-28")
    assert wt.release_from_page("no link") == (None, None)


def test_summary_counts():
    feats = [wt.record(ROW), wt.record({**ROW, "t_conf_loc": 1, "t_cap": None}), wt.record({**ROW, "t_offshore": 1, "t_state": "RI"})]
    s = wt.summarize(feats)
    assert s["count"] == 3 and s["by_kind"] == {"onshore": 1, "offshore": 1, "unconfirmed": 1}
    assert s["by_location_confidence"]["1"] == 1 and s["states"] == 2 and s["rated_capacity_mw"] == 8


def test_committed_meta_is_consistent():
    with open(os.path.join(HERE, "client", "public", "tiles", "wind_turbines.meta.json")) as f:
        meta = json.load(f)
    s = meta["summary"]
    assert 50000 < s["count"] <= wt.MAX_FEATURES == meta["max_features"]
    assert sum(s["by_kind"].values()) == s["count"] == sum(s["by_capacity_class"].values())
    assert meta["kind_order"] == list(wt.KINDS) and meta["capacity_class_order"] == list(wt.CAP_CLASSES)
    assert meta["release"] and meta["as_of"]
    assert os.path.getsize(os.path.join(HERE, "client", "public", "tiles", "wind_turbines.pmtiles")) < 15 * 1024 * 1024
