"""test_critical_minerals_build.py: USGS critical-mineral deposits builder
(scripts/critical_minerals_build.py). No network: class rule, year extraction,
row parsing, and the committed file."""
import importlib.util
import json
import os

_spec = importlib.util.spec_from_file_location(
    "critical_minerals_build", os.path.join(os.path.dirname(__file__), "scripts", "critical_minerals_build.py"))
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)
OUT = os.path.join(os.path.dirname(__file__), "client", "public", "minerals", "critical_minerals.json")


def test_class_is_presence_priority_over_the_release_list():
    assert cm.commodity_class(["copper", "REE"]) == "ree"
    assert cm.commodity_class(["copper", "cobalt", "nickel", "palladium"]) == "battery"
    assert cm.commodity_class(["PGE"]) == "pgm"
    assert cm.commodity_class(["uranium", "vanadium"]) == "uranium"
    assert cm.commodity_class(["tungsten"]) == "alloy"
    assert cm.commodity_class(["potash"]) == "industrial"
    assert cm.commodity_class(["lead", "silver", "zinc"]) == "base"
    assert cm.commodity_class(["unobtainium"]) == "other"


def test_split_keeps_the_release_words_and_splits_its_space_joined_pairs():
    assert cm.split_minerals("copper, lead, silver") == ["copper", "lead", "silver"]
    assert cm.split_minerals("tantalum tin") == ["tantalum", "tin"]
    assert cm.split_minerals(None) == []


def test_latest_year_ignores_projected_years():
    assert cm.latest_year("Production (1893-1944)", "Reserves (1995)") == 1995
    assert cm.latest_year("Mining started 2008; projected closure 2028.", now_year=2026) == 2008
    assert cm.latest_year("None.") is None


def row(**kw):
    base = dict(zip(cm.HEADER, [None] * len(cm.HEADER)))
    base.update(kw)
    return tuple(base[h] for h in cm.HEADER)


def test_rows_parse_with_category_codes_and_none_production_dropped():
    rows = [tuple(cm.HEADER),
            row(Deposit_na="X", Lat_WGS84=40.0, Long_WGS84=-110.0, State="UT", CritMin="lithium", DepCat="CM resources", Rank=3,
                Prduction1="None.", Resources1="Resources (2020): 1 Mt", Resources2=" @1% Li."),
            row(Deposit_na="NoLoc", Lat_WGS84=None, Long_WGS84=None, DepCat="CM-past producer")]
    feats, dropped = cm.parse_table(rows)
    assert dropped == ["NoLoc"] and len(feats) == 1
    p = feats[0]["properties"]
    assert p["cat"] == "resources" and p["cls"] == "battery" and "pr" not in p
    assert p["rs"] == "Resources (2020): 1 Mt @1% Li." and p["yr"] == 2020


def test_committed_file():
    with open(OUT) as f:
        doc = json.load(f)
    assert doc["meta"]["licence"] == "CC0 1.0" and doc["meta"]["counts"]["deposits"] == len(doc["features"]) <= cm.MAX_FEATURES
    for f in doc["features"]:
        p = f["properties"]
        assert p["cls"] in cm.CLASSES and p["cat"] in set(cm.CATEGORIES.values())
