"""Tests for scripts/plate_readers_build.py (license plate readers layer, OpenStreetMap ALPR nodes)."""
import json
import os
import sys
from datetime import datetime, timezone

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import plate_readers_build as P  # noqa: E402


def node(i=1, lat=35.2, lon=-80.8, ts="2026-08-18T10:11:12Z", **tags):
    t = {"man_made": "surveillance", "surveillance:type": "ALPR"}
    t.update({k.replace("__", ":"): v for k, v in tags.items()})
    return {"type": "node", "id": i, "lat": lat, "lon": lon, "timestamp": ts, "user": "someone", "uid": 7, "tags": t}


@pytest.mark.parametrize("tags,want", [
    ({"direction": "140"}, (140.0, None, "one")),
    ({"direction": "360"}, (0.0, None, "one")),
    ({"direction": "-90"}, (270.0, None, "one")),
    ({"direction": "SSW"}, (202.5, None, "one")),
    ({"camera:direction": "90°"}, (90.0, None, "one")),
    ({"direction": "10", "camera:direction": "200"}, (10.0, None, "one")),       # the wiki prefers direction
    ({"direction": "forward", "camera:direction": "200"}, (200.0, None, "one")),
    ({"direction": "90;270"}, (None, "90;270", "several")),
    ({"direction": "90;90"}, (90.0, None, "one")),
    ({"direction": "45-90"}, (67.5, "45-90", "arc")),
    ({"direction": "338-23"}, (0.5, "338-23", "arc")),                            # clockwise through north
    ({"direction": "0-0"}, (0.0, None, "one")),
    ({"direction": "10-300"}, (None, "10-300", "arc")),                           # wider than half a turn: no arrow
    ({"direction": "both"}, (None, None, "unreadable")),
    ({"direction": "90100"}, (None, None, "unreadable")),
    ({}, (None, None, "none")),
])
def test_facing(tags, want):
    assert P.facing(tags) == want


@pytest.mark.parametrize("tags,want", [
    ({"manufacturer": "Flock Safety"}, ("Flock Safety", "flock")),
    ({"brand": "Flock Group Inc."}, ("Flock Group Inc.", "flock")),
    ({"manufacturer": "Vigilant Solutions"}, ("Vigilant Solutions", "motorola")),
    ({"manufacturer": "Genetec", "brand": "Flock Safety"}, ("Genetec", "other")),
    ({"manufacturer": "unknown"}, (None, "none")),
    ({"operator": "Flock Safety"}, (None, "none")),    # an operator is never read as a maker
])
def test_maker(tags, want):
    assert P.maker(tags) == want


def test_record_keeps_the_card_fields_and_no_editor_name():
    f, state = P.record(node(5, manufacturer="Flock Safety", model="Falcon", operator="  Example  PD ", direction="140",
                             note="call 555"))
    assert state == "one"
    assert f["geometry"]["coordinates"] == [-80.8, 35.2]
    assert f["properties"] == {"id": 5, "mf": "Flock Safety", "mk": "flock", "md": "Falcon", "op": "Example PD",
                               "d": 140, "ed": "2026-08-18"}


def test_other_nodes_are_not_readers():
    assert P.record(node(surveillance__type="camera")) is None
    assert P.record(node(man_made="mast")) is None
    assert P.record({**node(), "lat": None}) is None


def test_a_node_on_a_shared_box_edge_counts_once():
    feats, s = P.collect([("t", [node(2), node(1, direction="90;270")]), ("t", [node(2)])])
    assert [f["properties"]["id"] for f in feats] == [1, 2]
    assert s["count"] == 2 and s["facing"]["several"] == 1 and s["by_maker"]["none"] == 2 and s["us48_box"] == 2


def test_boxes_cover_the_world_and_quarters_cover_a_box():
    for la in range(-89, 90, 2):
        for lo in range(-179, 180, 2):
            assert any(s <= la <= n and w <= lo <= e for s, w, n, e in P.BOXES), (la, lo)
    q = P.quarter((0, 0, 10, 20))
    assert sum((n - s) * (e - w) for s, w, n, e in q) == 200


def test_partial_or_old_answers_are_refused():
    now = datetime(2026, 12, 25, tzinfo=timezone.utc)
    ok = {"elements": [], "osm3s": {"timestamp_osm_base": "2026-12-24T00:00:00Z"}}
    assert P.check_answer(ok, now) == "2026-12-24T00:00:00Z"
    with pytest.raises(ValueError, match="timed out"):
        P.check_answer({**ok, "remark": "runtime error: Query timed out"}, now)
    with pytest.raises(ValueError, match="days old"):
        P.check_answer({"elements": [], "osm3s": {"timestamp_osm_base": "2026-11-01T00:00:00Z"}}, now)
    with pytest.raises(ValueError):
        P.check_answer({"osm3s": {}}, now)


def test_a_box_that_never_answers_stops_the_build(tmp_path, monkeypatch):
    calls = []

    def dead(url, query):
        calls.append(query)
        raise OSError("504")
    monkeypatch.setattr(P, "ask", dead)
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit, match="nothing published"):
        P.fetch_box((0, 0, 1, 1), str(tmp_path))
    assert len(calls) == (P.MAX_SPLITS + 1) * P.TRIES * len(P.OVERPASS_MIRRORS)
    assert not list(tmp_path.iterdir())


def test_no_editor_name_reaches_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ask", lambda url, q: {"elements": [node()], "osm3s": {"timestamp_osm_base": "2026-12-24T00:00:00Z"}})
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    P.fetch_box((0, 0, 1, 1), str(tmp_path))
    assert "someone" not in next(tmp_path.iterdir()).read_text()


def test_user_agent_is_generic():
    assert P.USER_AGENT == "voltrade-map/1.0"


def test_committed_meta_is_consistent():
    with open(P.OUT_META) as f:
        meta = json.load(f)
    s = meta["summary"]
    assert P.MIN_FEATURES < s["count"] <= P.MAX_FEATURES
    assert sum(s["by_maker"].values()) == s["count"]
    assert sum(s["facing"].values()) == s["count"]
    assert meta["maker_order"] == list(P.MAKERS)
    assert os.path.getsize(P.OUT_TILES) == meta["tiles_bytes"] < 20_000_000


def test_registry_refresh_touches_only_this_layers_description(tmp_path):
    with open(P.OUT_META) as f:
        meta = json.load(f)
    with open(P.LAYERS_JSON) as f:
        text = f.read()
    out = tmp_path / "layers.json"
    out.write_text(text)
    P.write_registry(meta, str(out))
    assert out.read_text() == text                       # the committed registry already carries this build's counts
    meta["summary"]["count"] = 170001
    P.write_registry(meta, str(out))
    a, b = json.loads(text)["layers"], json.loads(out.read_text())["layers"]
    changed = [(x["id"], [k for k in x if x[k] != y[k]]) for x, y in zip(a, b) if x != y]
    assert changed == [("plate_readers", ["description"])] and "170,001" in out.read_text()
