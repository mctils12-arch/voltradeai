"""Tests for scripts/data_centers_build.py (OpenStreetMap data centers layer)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import data_centers_build as D  # noqa: E402

# a 100 m x 60 m rectangle near Ashburn, VA (lat, lon)
RECT = [(39.0000, -77.4800), (39.0000, -77.47884), (39.00054, -77.47884), (39.00054, -77.4800)]
# an L-shaped hall whose area centroid falls outside the outline
ELL = [(0.0, 0.0), (0.0, 0.003), (0.0005, 0.003), (0.0005, 0.0005), (0.003, 0.0005), (0.003, 0.0)]


def test_area_and_centroid_of_a_rectangle():
    area, (la, lo) = D.ring_area_centroid(RECT)
    assert 5500 < area < 6500  # ~100 m x ~60 m
    assert abs(la - 39.00027) < 1e-5 and abs(lo - -77.47942) < 1e-5


def test_interior_point_stays_inside_an_l_shaped_outline():
    _, (la, lo) = D.ring_area_centroid(ELL)
    assert not D.point_in_ring(la, lo, ELL), "the fixture's centroid is outside (the case under test)"
    _, (la2, lo2) = D.interior_point(ELL)
    assert D.point_in_ring(la2, lo2, ELL)


def test_web_domain_keeps_the_host_only():
    assert D.web_domain({"website": "https://www.equinix.com/data-centers/americas/dc11?x=1"}) == "equinix.com"
    assert D.web_domain({"contact:website": "digitalrealty.com/path"}) == "digitalrealty.com"
    assert D.web_domain({"website": "mailto:noc@example.com"}) is None
    assert D.web_domain({}) is None


def test_power_tags_are_kept_raw_and_bare_power_is_not():
    t = {"power": "substation", "telecom:power": "60 MW", "capacity": "2000 racks", "name": "X", "addr:power": "no", "parking:capacity": "30"}
    assert D.power_tags(t) == ["capacity=2000 racks", "telecom:power=60 MW"]
    assert D.power_tags({"name": "X"}) is None


def _doc():
    return {"osm3s": {"timestamp_osm_base": "2026-12-15T00:00:00Z"}, "elements": [
        {"type": "way", "id": 10, "timestamp": "2025-03-04T10:00:00Z",
         "tags": {"building": "data_center", "operator": "Equinix"},
         "geometry": [{"lat": a, "lon": b} for a, b in RECT + [RECT[0]]]},
        # a point inside the way, carrying the name the way lacks: merged, the name kept
        {"type": "node", "id": 20, "lat": 39.0003, "lon": -77.4794, "timestamp": "2026-01-01T00:00:00Z",
         "user": "someone", "tags": {"telecom": "data_center", "name": "DC11", "website": "https://www.equinix.com/"}},
        # a point 2 km away: its own facility
        {"type": "node", "id": 21, "lat": 39.018, "lon": -77.48, "tags": {"telecom": "data_centre"}},
        {"type": "relation", "id": 30, "center": {"lat": 50.1, "lon": 8.6}, "tags": {"building": "data_center", "name": "FRA"}},
        {"type": "node", "id": 31, "lat": 50.1005, "lon": 8.6, "tags": {"telecom": "data_center"}},
    ]}


def test_parse_and_dedupe_keep_one_row_per_site():
    outlines, points = D.parse_elements(_doc())
    assert len(outlines) == 2 and len(points) == 3
    rows, merged = D.dedupe(outlines, points)
    assert merged == 2
    by = {r["o"]: r for r in rows}
    assert set(by) == {"n21", "w10", "r30"}
    w = by["w10"]
    assert w["k"] == "outline" and w["n"] == "DC11" and w["op"] == "Equinix" and w["web"] == "equinix.com"
    assert w["m"] == ["n20"] and w["ed"] == "2026-01-01" and 5500 < w["a"] < 6500
    assert set(w["tg"]) == {"building=data_center", "telecom=data_center"}
    assert D.point_in_ring(w["lat"], w["lon"], RECT)
    assert by["n21"]["k"] == "point" and "n" not in by["n21"]
    assert "user" not in json.dumps(rows), "editor user names are never kept"


def test_nearest_substation_is_within_radius_and_nearest():
    rows = [{"lat": 39.0, "lon": -77.48}, {"lat": 10.0, "lon": 10.0}]
    sub = {"elements": [
        {"type": "way", "id": 1, "center": {"lat": 39.01, "lon": -77.48}, "tags": {"power": "substation", "name": "Far", "voltage": "230000"}},
        {"type": "node", "id": 2, "lat": 39.002, "lon": -77.48, "tags": {"power": "substation", "name": "Near", "voltage": "34500"}},
        {"type": "node", "id": 3, "lat": 39.2, "lon": -77.48, "tags": {"power": "substation", "name": "Outside"}},
    ]}
    assert D.nearest_substations(rows, sub) == (1, 1)
    s = rows[0]["sub"]
    assert s["n"] == "Near" and s["o"] == "n2" and s["v"] == "34500" and 200 < s["d"] < 250
    hv = rows[0]["subhv"]
    assert hv["n"] == "Far" and hv["v"] == "230000" and 1000 < hv["d"] < 1200, "the nearest >= 100 kV one, not the kiosk"
    assert "sub" not in rows[1] and "subhv" not in rows[1]


def test_high_voltage_rule():
    assert D.max_voltage("230000;34500") == 230000 and D.max_voltage("medium") is None
    assert D.is_high_voltage({"v": "110000"}) and D.is_high_voltage({"t": "transmission"})
    assert not D.is_high_voltage({"v": "20000", "t": "distribution"}) and not D.is_high_voltage({})


def test_nearest_substation_at_high_latitude_looks_far_enough_east_and_west():
    rows = [{"lat": 65.6, "lon": 22.10}]
    sub = {"elements": [{"type": "node", "id": 9, "lat": 65.6, "lon": 22.19, "tags": {"power": "substation"}}]}  # ~4.1 km east
    assert D.nearest_substations(rows, sub) == (1, 0) and 4000 < rows[0]["sub"]["d"] < 4300


def test_queries_cover_both_keys_and_both_spellings():
    for k in ('"telecom"="data_center"', '"telecom"="data_centre"', '"building"="data_center"', '"building"="data_centre"'):
        assert k in D.DC_QUERY
    assert "out geom meta" in D.DC_QUERY


def test_substation_boxes_cover_the_radius_around_every_facility():
    rows = [{"lat": 39.0, "lon": -77.48}, {"lat": 39.03, "lon": -77.46}, {"lat": 65.6, "lon": 22.1}]
    qs = D.substation_queries(rows, chunk=1)
    assert len(qs) == 2, "two facilities in one 0.1-degree cell share a box"
    import math
    import re
    boxes = [tuple(map(float, re.search(r"\(([-0-9.,]+)\)", q).group(1).split(","))) for q in qs]
    for q in qs:
        assert '"power"="substation"' in q and "out center tags" in q
    # the 5 km radius around every facility fits inside one box on every side, also at 65 degrees north
    for r in rows:
        dlon = 5000 / (111320 * math.cos(math.radians(r["lat"])))
        probes = ((r["lat"] + 0.0452, r["lon"]), (r["lat"] - 0.0452, r["lon"]), (r["lat"], r["lon"] + dlon), (r["lat"], r["lon"] - dlon))
        assert any(all(s <= la <= n and w <= lo <= e for la, lo in probes) for s, w, n, e in boxes), r
    assert len(D.substation_queries(rows)) == 1


def test_committed_snapshot_shape():
    with open(D.OUT) as f:
        d = json.load(f)
    assert d["count"] == len(d["rows"]) <= D.MAX_FEATURES
    assert d["attribution"] == "© OpenStreetMap contributors, ODbL"
    assert set(d["counts"]) == set(D.KINDS)
    assert len({r["o"] for r in d["rows"]}) == d["count"], "one row per OSM element"
    assert all(r["k"] in D.KINDS and -90 <= r["lat"] <= 90 and -180 <= r["lon"] <= 180 for r in d["rows"])
    assert all(r[k]["d"] <= D.SUBSTATION_RADIUS_M for r in d["rows"] for k in ("sub", "subhv") if k in r)
    assert all(r["sub"]["d"] <= r["subhv"]["d"] for r in d["rows"] if "subhv" in r)
    assert all("/" not in r.get("web", "") for r in d["rows"]), "website domain only"
