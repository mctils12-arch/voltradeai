"""test_refineries_build.py: US refineries builder (scripts/refineries_build.py).
No network: workbook parsing, kind/capacity-class rules, the location join
(aliases, overrides, GHGRP extras, not-placed), pipeline distance, and the
committed file."""
import importlib.util
import json
import os

_spec = importlib.util.spec_from_file_location(
    "refineries_build", os.path.join(os.path.dirname(__file__), "scripts", "refineries_build.py"))
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)

OUT = os.path.join(os.path.dirname(__file__), "client", "public", "refineries", "refineries.json")

AD_CD = "Atmospheric Crude Distillation Capacity (barrels per calendar day)"
AD_SD = "Atmospheric Crude Distillation Capacity (barrels per stream day)"
DS_CD = "Downstream Charge Capacity, Current Year (barrels per calendar day)"
DS_SD = "Downstream Charge Capacity, Current Year (barrels per stream day)"
DS_NEXT = "Downstream Charge Capacity, Next Year (barrels per stream day)"
PROD = "Production Capacity, Current Year (barrels per steam day except sulfur and hydrogen)"


def row(co, site, state, product, supply, q):
    return ("CORP", "820", "26", co, "District", state, site, "3", product, supply, q)


ROWS = [
    row("A CO", "TOWN", "Texas", "TOTAL OPERABLE CAPACITY", AD_CD, 100000),
    row("A CO", "TOWN", "Texas", "TOTAL OPERABLE CAPACITY", AD_SD, 105000),
    row("A CO", "TOWN", "Texas", "OPERATING CAPACITY", AD_CD, 100000),
    row("A CO", "TOWN", "Texas", "CAT CRACKING: FRESH FEED", DS_CD, 40000),
    row("A CO", "TOWN", "Texas", "CAT CRACKING: FRESH FEED", DS_SD, 42000),
    row("A CO", "TOWN", "Texas", "CAT CRACKING: FRESH FEED", DS_NEXT, 99999),   # next-year rows are not current capacity
    row("A CO", "TOWN", "Texas", "SULFUR (SHORT TONS/DAY)", PROD, 120),
    row("B CO", "VILLE", "Ohio", "TOTAL OPERABLE CAPACITY", AD_CD, 30000),
    row("B CO", "VILLE", "Ohio", "OPERATING CAPACITY", AD_CD, 0),
    row("B CO", "VILLE", "Ohio", "IDLE CAPACITY", AD_CD, 30000),
    row("C CO", "PLANT", "Texas", "ALKYLATES", PROD, 20000),
]


def test_workbook_rows_parse_into_per_refinery_records_current_year_only():
    refs = rb.parse_refcap(ROWS)
    a = refs[("A CO", "TOWN", "Texas")]
    assert a["ad"][("TOTAL OPERABLE CAPACITY", "cd")] == 100000 and a["ad"][("TOTAL OPERABLE CAPACITY", "sd")] == 105000
    assert a["units"]["CAT CRACKING: FRESH FEED"] == {"cd": 40000, "sd": 42000}
    assert a["prod"]["SULFUR (SHORT TONS/DAY)"] == 120


def test_kind_and_capacity_class_come_only_from_published_values():
    refs = rb.parse_refcap(ROWS)
    a, b, c = refs[("A CO", "TOWN", "Texas")], refs[("B CO", "VILLE", "Ohio")], refs[("C CO", "PLANT", "Texas")]
    assert rb.refinery_kind(a["units"], a["ad"]) == "conversion"
    assert rb.refinery_kind(b["units"], b["ad"]) == "simple"
    assert rb.refinery_kind(c["units"], c["ad"]) == "downstream"
    assert rb.cap_class(100000, 100000, None) == "50to150"
    assert rb.cap_class(30000, 0, 30000) == "idle"
    assert rb.cap_class(None, None, None) == "none"
    assert rb.cap_class(None, None, None, 320000) == "ge300"      # stream day only when no calendar-day value
    assert set(rb.CAP_CLASSES) >= {"idle", "lt50", "50to150", "150to300", "ge300", "none"}


def test_location_join_uses_site_state_then_company_aliases_and_never_guesses():
    refs = {k: {} for k in [("A CO", "TOWN", "Texas"), ("PAR MONTANA LLC", "BILLINGS", "Montana"),
                            ("X CO", "TWIN", "Ohio"), ("NOWHERE CO", "LOST", "Utah"),
                            ("TEXAS INTERNATIONAL TERMINALS", "GALVESTON", "Texas")]}
    atlas = [
        {"Company": "A CO", "Site": "Town", "State": "Texas", "Latitude": 30.0, "Longitude": -95.0, "site_id": 1},
        {"Company": "EXXONMOBIL REFINING & SUPPLY CO", "Site": "Billings", "State": "Montana", "Latitude": 45.8, "Longitude": -108.4, "site_id": 2},
        {"Company": "PHILLIPS 66 COMPANY", "Site": "Billings", "State": "Montana", "Latitude": 45.77, "Longitude": -108.48, "site_id": 3},
        {"Company": "Y CO", "Site": "Twin", "State": "Ohio", "Latitude": 41.0, "Longitude": -83.0, "site_id": 4},
        {"Company": "Z CO", "Site": "Twin", "State": "Ohio", "Latitude": 41.1, "Longitude": -83.1, "site_id": 5},
    ]
    placed, not_placed = rb.join_locations(refs, atlas)
    assert placed[("A CO", "TOWN", "Texas")]["lat"] == 30.0
    assert placed[("PAR MONTANA LLC", "BILLINGS", "Montana")]["lat"] == 45.8          # ALIASES: ex-ExxonMobil Billings
    assert placed[("TEXAS INTERNATIONAL TERMINALS", "GALVESTON", "Texas")]["src"] == "epa_ghgrp"
    missing = {(x["company"], x["site"]) for x in not_placed}
    assert ("X CO", "TWIN") in missing          # two candidates, neither the same company: not guessed
    assert ("NOWHERE CO", "LOST") in missing


def test_imagery_overrides_win_over_the_atlas_point():
    key = ("EXXONMOBIL REFINING & SUPPLY CO", "BAYTOWN", "Texas")
    atlas = [{"Company": key[0], "Site": "Baytown", "State": "Texas", "Latitude": 29.761431, "Longitude": -94.976798, "site_id": 9}]
    placed, _ = rb.join_locations({key: {}}, atlas)
    assert placed[key]["src"] == "epa_ghgrp" and abs(placed[key]["lat"] - 29.73934) < 1e-6


def test_nearest_line_distance_is_point_to_segment():
    # a line running east-west 0.01 deg north of the point: ~1.1 km
    feats = [{"attributes": {"opername": "OP", "pipename": "LINE"}, "geometry": {"paths": [[[-95.1, 30.01], [-94.9, 30.01]]]}}]
    km, attrs = rb.nearest_line(30.0, -95.0, feats)
    assert 1.0 < km < 1.2 and attrs["pipename"] == "LINE"
    assert rb.nearest_line(30.0, -95.0, []) is None


def test_committed_file_shape_and_honesty():
    with open(OUT) as f:
        doc = json.load(f)
    meta = doc["meta"]
    assert meta["counts"]["placed"] == len(doc["features"]) <= rb.MAX_FEATURES
    assert meta["counts"]["placed"] + meta["counts"]["not_placed"] == meta["counts"]["refineries_in_report"]
    for f in doc["features"]:
        p = f["properties"]
        assert p["k"] in rb.KINDS and p["cc"] in rb.CAP_CLASSES
        assert p["ls"] in ("eia_atlas", "epa_ghgrp") and p.get("lr")
        for t in p.get("pipes", []):
            assert t["c"] in rb.PIPE_LAYERS.values() and 0 <= t["km"] <= rb.PIPE_SEARCH_KM
