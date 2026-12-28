"""test_infra_events_build.py: historic infrastructure events for the /data map (scripts/infra_events_build.py,
map work order Part 5). No network. The record's honesty rules are enforced by the builder: every claim cites a
listed source, blame is never stated as fact, official positions cite their notice, named-area points carry their
Wikidata id and are labelled approximate, and asset states use the five Part 4.2 buckets."""
import copy
import importlib.util
import json
import os

import pytest

_spec = importlib.util.spec_from_file_location(
    "infra_events_build", os.path.join(os.path.dirname(__file__), "scripts", "infra_events_build.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

SRC = {"s1": {"publisher": "P", "title": "T", "url": "https://e.org/a", "published": "2024-01-02", "read_at": "2026-12-28"}}
EV = {"id": "e1", "name": "N", "kind": "cable_cut", "date": "2024-11-17", "where": "w", "what": "x",
      "attribution": "Not attributed: investigators said nothing yet.", "primary_asset": "telecom_cable",
      "assets": [{"name": "C", "type": "telecom_cable", "state_after": "damaged", "source": "s1"}],
      "sites": [{"label": "L", "lat": 56.7, "lon": 16.6, "basis": "named_area", "wd": "Q239276", "source": "s1"},
                {"label": "O", "lat": 55.5, "lon": 15.7, "basis": "official", "notice": "NAV WARN 1/22", "source": "s1"}],
      "timeline": [{"date": "2024-11-28", "text": "repaired", "source": "s1"},
                   {"date": "2024-11-17", "text": "cut", "source": "s1"}],
      "sources": ["s1"]}


def rec(**ev):
    return {"compiled": "2026-12-28", "reviewed": "2026-12-28", "sources": copy.deepcopy(SRC),
            "events": [dict(copy.deepcopy(EV), **ev)]}


def test_sites_carry_basis_and_confidence_and_the_event_time():
    doc = B.build(rec())
    assert doc["count"] == 1 and doc["site_count"] == 2 and doc["official_sites"] == 1
    p = [f["properties"] for f in doc["sites"]["features"]]
    assert {x["basis"]: x["confidence"] for x in p} == {"named_area": "approximate", "official": "official"}
    assert all(x["t"] == B.date_ms("2024-11-17") for x in p)
    card = doc["events"][0]
    assert [s["date"] for s in card["timeline"]] == ["2024-11-17", "2024-11-28"], "timeline sorted by date"
    assert card["sources"]["s1"]["url"] == "https://e.org/a"
    ids = [f["id"] for f in doc["sites"]["features"]]
    assert len(set(ids)) == 2 and all(B.SITE_ID_BASE <= i < 2 ** 53 for i in ids)


def test_month_dates_mean_the_first_of_the_month():
    assert B.date_ms("2024-02") == B.date_ms("2024-02-01")


@pytest.mark.parametrize("change, why", [
    ({"attribution": "Russia did it."}, "blame stated as fact"),
    ({"sources": ["nope"]}, "unlisted source"),
    ({"kind": "accident"}, "unknown kind"),
    ({"date": "Nov 2024"}, "non-ISO date"),
    ({"assets": [{"name": "C", "type": "telecom_cable", "state_after": "broken", "source": "s1"}]}, "state not a Part 4.2 bucket"),
    ({"sites": [{"label": "O", "lat": 55.5, "lon": 15.7, "basis": "official", "source": "s1"}]}, "official site without its notice"),
    ({"sites": [{"label": "L", "lat": 56.7, "lon": 16.6, "basis": "named_area", "source": "s1"}]}, "named area without Wikidata id"),
    ({"timeline": [{"date": "2024-11-17", "text": "cut", "source": "other"}]}, "timeline step without listed source"),
    ({"assets": []}, "no asset"),
])
def test_record_rules_refuse_the_build(change, why):
    with pytest.raises(SystemExit):
        B.build(rec(**change))


def test_a_source_must_be_a_readable_page():
    r = rec()
    r["sources"]["s1"]["url"] = "e.org"
    with pytest.raises(SystemExit):
        B.build(r)


def test_committed_record_builds_and_matches_the_served_file():
    """The served file is exactly what the committed record builds to (no hand edits), and the Nord Stream seed
    carries the three positions the Danish and Swedish navigational warnings published."""
    with open(B.SRC) as f:
        src = json.load(f)
    doc = B.build(src)
    with open(B.OUT) as f:
        served = json.load(f)
    assert served == json.loads(json.dumps(doc, ensure_ascii=False))
    ns = next(e for e in doc["events"] if e["id"] == "nord-stream-2022")
    assert sum(1 for s in ns["sites"] if s["basis"] == "official") == 3
    states = {a["name"]: a["state_after"] for a in ns["assets"]}
    assert states["Nord Stream 2, line B"] == "idle" and list(states.values()).count("damaged") == 3
    assert doc["reviewed"] == src["reviewed"]
    # every named-area point is labelled as such, never as a damage position
    for f in doc["sites"]["features"]:
        if f["properties"]["basis"] == "named_area":
            assert f["properties"]["confidence"] == "approximate"
