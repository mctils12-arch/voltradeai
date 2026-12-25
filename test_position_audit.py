"""The map-position gate: a rebuilt tileset or GEM release cannot ship without scripts/position_audit.py
being re-run, and a GEM plant standing in the wrong country must be fixed. Offline, no map libraries."""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import geo_consistency as gc  # noqa: E402
import position_audit as pa  # noqa: E402


def _json(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


def _sq(x0, y0, x1, y1):
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


BND = gc.Boundaries(
    admin0={"features": [{"properties": {"ISO_A2": "US", "ADM0_A3": "USA", "NAME": "United States"}, "geometry": _sq(-120, 31, -109, 42)}]},
    admin1={"features": [{"properties": {"iso_a2": "US", "name": "Nevada", "postal": "NV"}, "geometry": _sq(-120, 35, -114, 42)},
                         {"properties": {"iso_a2": "US", "name": "Arizona", "postal": "AZ"}, "geometry": _sq(-114, 31, -109, 35)}]})


def test_the_audit_was_run_on_the_files_the_map_serves():
    doc = _json(pa.OUT)
    rels = [r for r, _ in pa.TILES.values()] + [g[0] for g in pa.GEM.values()]
    assert set(doc["inputs"]) == set(rels)
    stale = [r for r in rels if doc["inputs"][r] != pa.sha(r)]
    assert not stale, f"rebuilt since the last audit, run python3 scripts/position_audit.py: {stale}"


def test_every_gem_plant_in_the_wrong_country_has_a_live_fix():
    doc, fixes = _json(pa.OUT), _json(pa.FIXES)["fixes"]
    published = {r["GEM plant ID"]: r["Coordinates"] for r in _json("datacore/gem/iron_steel_plants.json")["plants"]}
    for pid, name in doc["gem"]["iron_steel_plants"].items():
        assert pid in fixes and fixes[pid]["from"] == published[pid], f"{name} stands in the wrong country with no fix"


def test_only_a_point_on_land_in_another_state_is_doubted():
    pts = [(38, -117, {"id": "home", "st": "NV"}), (33, -111, {"id": "wrong", "st": "NV"}), (30.0, -125, {"id": "sea", "st": "AZ"}),
           (38, -117, {"id": "levee", "st": "NV"}), (33, -111, {"id": "levee", "st": "NV"}), (34.95, -114, {"id": "border", "st": "NV"})]
    assert pa.us_doubts(pts, "id", BND) == {"wrong": "NV"}
