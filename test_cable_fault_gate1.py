"""test_cable_fault_gate1.py — cable fault signal, ladder gate 1 (scripts/cable_fault_gate1.py). No network."""
import datetime
import importlib.util
import json
import os

_spec = importlib.util.spec_from_file_location(
    "cable_fault_gate1", os.path.join(os.path.dirname(__file__), "scripts", "cable_fault_gate1.py"))
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)
NOW = datetime.datetime(2026, 12, 8, 21, tzinfo=datetime.timezone.utc)


def test_ship_names_normalise_prefixes_and_aliases():
    idx = G.ship_index(["CS Recorder", "MV Rebecca", "KDD Ocean Link", "Seven Phoenix (formerly Pertinacia)"], {"KDDI Ocean Link": "KDD Ocean Link"})
    assert idx[G.norm_ship("CS RECORDER")] == "CS Recorder" and idx[G.norm_ship("C.S. Recorder")] == "CS Recorder"
    assert idx[G.norm_ship("REBECCA")] == "MV Rebecca"
    assert idx[G.norm_ship("KDDI OCEAN LINK")] == "KDD Ocean Link"
    assert idx[G.norm_ship("SEVEN PHOENIX")] == "Seven Phoenix (formerly Pertinacia)"


def test_sample_hours_spread_and_never_read_the_hour_being_written():
    h = G.sample_hours("2026-11-18", "2026-11-28", NOW, 4)
    assert len(h) == 4 and h[0] == int(datetime.datetime(2026, 11, 18, tzinfo=datetime.timezone.utc).timestamp())
    assert h[-1] == int(datetime.datetime(2026, 11, 28, tzinfo=datetime.timezone.utc).timestamp())
    open_ended = G.sample_hours("2026-12-01", None, NOW, 3)
    assert max(open_ended) <= int(NOW.timestamp()) - 7200


def test_bbox_widens_with_latitude():
    w, s, e, n = G.bbox(0, 60, 111)
    assert round(n - s, 2) == 2.0 and round(e - w, 1) == 4.0


FAULTS = [{"cable": "A", "start": "2026-11-20", "end": "2026-11-22", "lon": 0, "lat": 50, "box_km": 20},
          {"cable": "B", "start": "2026-07-01", "end": "2026-07-03", "lon": 10, "lat": 10, "box_km": 20},
          {"cable": "C", "start": "2026-11-25", "end": None, "lon": 60, "lat": 20, "box_km": 20}]


def fake_fetch(bb, t0, t1):
    if bb[0] < 1 and bb[2] > -1:            # fault A's box: a cable ship and a namesake
        return {"hexes_seen": 2, "hexes": [{"c": "CS RECORDER"}, {"c": "EVER GIVEN"}], "coldTier": {"hoursExpired": 0}}
    if bb[0] > 5 and bb[0] < 15:            # fault B: rolled off the archive
        return {"hexes_seen": 0, "hexes": [], "coldTier": {"hoursExpired": 1}}
    return {"hexes_seen": 0, "hexes": [], "coldTier": {"hoursExpired": 0}}   # fault C: no AIS coverage


def test_evaluate_separates_detected_rolled_off_and_uncovered():
    rows, s = G.evaluate(FAULTS, G.ship_index(["CS Recorder"]), fake_fetch, NOW, 3)
    a, b, c = rows
    assert a["detected"] and a["covered"] and a["hours"][0]["cable_ships"] == ["CS Recorder"]
    assert b["readable_hours"] == 0 and not b["detected"]
    assert c["readable_hours"] > 0 and not c["covered"]
    assert s == {"faults": 3, "with_readable_hours": 2, "covered_by_our_ais": 1, "detected": 1, "recall": 0.333,
                 "gate1": "NOT PASSED"}


def test_gate1_says_not_measurable_when_nothing_is_covered():
    _, s = G.evaluate(FAULTS[1:], G.ship_index(["CS Recorder"]), fake_fetch, NOW, 2)
    assert s["gate1"].startswith("NOT PASSED: not measurable")


def test_committed_ground_truth_rows_name_their_sources():
    with open(G.GROUND_TRUTH) as f:
        gt = json.load(f)
    assert len(gt["cable_ships"]["names"]) >= 60
    for r in gt["faults"]:
        assert r["read_at"].startswith("https://") and r["primary"]
        datetime.date.fromisoformat(r["start"])
        q = r["query"]
        assert -180 <= q["lon"] <= 180 and -90 <= q["lat"] <= 90 and 0 < q["box_km"] <= 300
        assert r["what"] and r["where"] and r["source"]
        if r["anchor"]:
            assert r["anchor"]["wd"].startswith("Q") and -180 <= r["anchor"]["lon"] <= 180
