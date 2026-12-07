"""test_submarine_cables_build.py — submarine telecom cables layer builder
(scripts/submarine_cables_build.py). No network: pure tag-classification +
geometry math on small inline Overpass-shaped fixtures. Deterministic.
"""
import importlib.util
import json
import os

import pytest

_spec = importlib.util.spec_from_file_location(
    "submarine_cables_build", os.path.join(os.path.dirname(__file__), "scripts", "submarine_cables_build.py"))
cables = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cables)


def _way(way_id=1, tags=None, coords=None):
    tags = tags or {}
    coords = coords or [(-10.0, 50.0), (-9.5, 50.2)]
    return {
        "type": "way",
        "id": way_id,
        "tags": tags,
        "geometry": [{"lon": lon, "lat": lat} for lon, lat in coords],
    }


def test_telecom_cable_accepted():
    el = _way(way_id=101, tags={
        "seamark:type": "cable_submarine",
        "name": "TAT-8",
        "operator": "AT&T",
        "communication": "line",
    })
    feat, reason = cables.way_to_feature(el)
    assert reason is None
    assert feat["type"] == "Feature"
    assert feat["properties"]["name"] == "TAT-8"
    assert feat["properties"]["operator"] == "AT&T"
    assert feat["properties"]["osm_id"] == 101
    assert feat["properties"]["source_url"] == "https://www.openstreetmap.org/way/101"
    assert feat["geometry"]["type"] == "LineString"


def test_power_tagged_cable_is_power_class_never_telecom():
    # v1 dropped every power-tagged way so an interconnector (NorNed, Baltic
    # Cable) could never be drawn as a telecom cable. v2 (owner's ask,
    # 2026-12-07: show power interconnectors as their own type) keeps that
    # guarantee — a power-tagged way is NEVER a telecom class — and draws it
    # as the power class instead of discarding it.
    el = _way(way_id=202, tags={
        "seamark:type": "cable_submarine",
        "power": "cable",
        "voltage": "450000",
    })
    feat, reason = cables.way_to_feature(el)
    assert reason is None
    assert feat["properties"]["cable_type"] == "power"
    assert feat["properties"]["cable_type"] not in ("fibre", "telephone", "telecom")
    assert feat["properties"]["tags"]["voltage"] == "450000"


def test_disused_flag_carried_as_boolean():
    el = _way(way_id=303, tags={"seamark:type": "cable_submarine", "disused": "yes", "name": "STRATOS 1"})
    feat, _ = cables.way_to_feature(el)
    assert feat["properties"]["disused"] is True

    el2 = _way(way_id=304, tags={"seamark:type": "cable_submarine", "name": "MAREA"})
    feat2, _ = cables.way_to_feature(el2)
    assert feat2["properties"]["disused"] is False


def test_missing_optional_tags_stay_none_never_fabricated():
    el = _way(way_id=404, tags={"seamark:type": "cable_submarine"})
    feat, _ = cables.way_to_feature(el)
    p = feat["properties"]
    assert p["name"] is None
    assert p["operator"] is None
    assert p["category"] is None
    assert p["start_date"] is None
    assert p["wikipedia"] is None


def test_start_date_prefers_start_date_over_opening_date():
    el = _way(way_id=505, tags={"start_date": "2018", "opening_date": "2017"})
    feat, _ = cables.way_to_feature(el)
    assert feat["properties"]["start_date"] == "2018"
    el2 = _way(way_id=506, tags={"opening_date": "2017"})
    feat2, _ = cables.way_to_feature(el2)
    assert feat2["properties"]["start_date"] == "2017"


def test_non_way_element_rejected():
    node = {"type": "node", "id": 1, "tags": {}, "lat": 0, "lon": 0}
    feat, reason = cables.way_to_feature(node)
    assert feat is None
    assert reason == "not_a_way"


def test_way_without_geometry_rejected():
    el = {"type": "way", "id": 606, "tags": {"seamark:type": "cable_submarine"}}
    feat, reason = cables.way_to_feature(el)
    assert feat is None
    assert reason == "no_geometry"


def test_way_with_single_point_geometry_rejected():
    # a LineString needs >=2 points — a degenerate 1-point "way" must not
    # silently become a zero-length line
    el = {"type": "way", "id": 607, "tags": {"seamark:type": "cable_submarine"},
          "geometry": [{"lon": 1.0, "lat": 2.0}]}
    feat, reason = cables.way_to_feature(el)
    assert feat is None
    assert reason == "no_geometry"


def test_coords_rounded_to_4dp():
    el = _way(way_id=707, coords=[(-10.123456789, 50.987654321), (-9.111111, 50.222222)])
    feat, _ = cables.way_to_feature(el)
    coords = feat["geometry"]["coordinates"]
    assert coords[0] == [-10.1235, 50.9877]
    assert coords[1] == [-9.1111, 50.2222]


def test_build_secondary_stays_unactivated_and_honest():
    # v1 ships primary-tag-only; build_secondary must return empty and say
    # why (never silently return nothing with no explanation, and never
    # fabricate ways to pad the count).
    feats, meta = cables.build_secondary()
    assert feats == []
    assert meta["activated"] is False
    assert meta["count"] == 0
    assert "reason" in meta and len(meta["reason"]) > 20


# ── v2 (2026-12-07): cable type decode table, status, systems, Wikidata ─────

@pytest.mark.parametrize("category,expected", [
    ("optical", "fibre"), ("fibre_optic", "fibre"), ("fiber_optic", "fibre"),
    ("telephone", "telephone"), ("telegraph", "telephone"), ("telefon", "telephone"),
    ("power", "power"), ("transmission", "power"),
    ("mooring", "other"), ("ferry", "other"),
    ("communication", "telecom"),
    ("Power", "power"),  # case-insensitive, still an exact table value
])
def test_category_decode_table(category, expected):
    t, basis = cables.classify_cable_type({"seamark:cable_submarine:category": category})
    assert t == expected
    assert basis == "seamark:cable_submarine:category"


def test_untagged_is_its_own_class_never_guessed():
    # a name that sounds like a telecom cable decides nothing: only tags do
    for tags in ({}, {"seamark:type": "cable_submarine"}, {"name": "TAT-14 fibre optic"},
                 {"operator": "Orange Marine"}, {"seamark:cable_submarine:category": "mystery"},
                 {"seamark:cable_submarine:category": "power;telephone"}):
        assert cables.classify_cable_type(tags) == ("untagged", None), tags


def test_rule_order_category_then_power_then_medium_then_communication():
    assert cables.classify_cable_type({"seamark:cable_submarine:category": "telephone", "power": "cable"})[0] == "telephone"
    assert cables.classify_cable_type({"power": "cable", "communication": "line"}) == ("power", "power")
    assert cables.classify_cable_type({"disused:power": "cable"}) == ("power", "disused:power")
    assert cables.classify_cable_type({"telecom:medium": "fibre", "communication": "line"}) == ("fibre", "telecom:medium")
    assert cables.classify_cable_type({"communication": "line"}) == ("telecom", "communication")
    # an unknown category falls through to the later rules
    assert cables.classify_cable_type({"seamark:cable_submarine:category": "mystery", "power": "cable"})[0] == "power"


def test_decode_table_values_are_all_known_types():
    assert set(cables.CATEGORY_DECODE.values()) <= set(cables.CABLE_TYPES)
    assert cables.CABLE_TYPES[-1] == "untagged"


@pytest.mark.parametrize("tags,expected", [
    ({"disused": "yes"}, "disused"),
    ({"abandoned": "yes"}, "disused"),
    ({"seamark:status": "disused"}, "disused"),
    ({"seamark:cable_submarine:category": "disused"}, "disused"),
    ({"disused:communication": "line"}, "disused"),
    ({"disused:power": "cable", "power": "cable"}, None),  # live key present: no disused claim
    ({"construction:power": "cable"}, "planned"),
    ({"proposed:power": "cable"}, "planned"),
    ({"proposed": "yes"}, "planned"),
    ({}, None),
    ({"disused": "no"}, None),
])
def test_status_from_lifecycle_tags_only(tags, expected):
    assert cables.cable_status(tags) == expected


def test_name_falls_back_through_seamark_name_tags():
    assert cables.way_name({"seamark:cable_submarine:name": "Kattegat 2"}) == "Kattegat 2"
    assert cables.way_name({"name": "A", "seamark:name": "B"}) == "A"
    assert cables.way_name({}) is None


def test_compact_feature_drops_nulls_and_derivable_url():
    feat, _ = cables.way_to_feature(_way(way_id=9, tags={"power": "cable", "voltage": "320000", "operator": "X"}))
    c = cables.compact_feature(feat, system_index=3)
    assert c["properties"] == {"t": "power", "id": 9, "tb": "power", "op": "X", "v": "320000", "s": 3}
    assert c["geometry"] == feat["geometry"]


def test_relation_system_and_way_index():
    rel = {"type": "relation", "id": 50, "tags": {"type": "route", "route": "power", "name": "NorNed", "voltage": "450000",
                                                  "from": "Feda", "to": "Eemshaven", "wikidata": "Q1"},
           "members": [{"type": "way", "ref": 9, "role": ""}, {"type": "node", "ref": 1, "role": ""}]}
    s = cables.relation_system(rel)
    assert s == {"rel": 50, "name": "NorNed", "voltage": "450000", "from": "Feda", "to": "Eemshaven", "wikidata": "Q1"}
    assert cables.relation_system({"id": 51, "tags": {"type": "power", "voltage": "60000"}}) is None
    # a charted cable AREA a way sits in is not its system: its name never becomes the cable's
    assert cables.relation_system({"id": 52, "tags": {"type": "multipolygon", "name": "Anker- und Angelverbot",
                                                      "seamark:type": "cable_area"}}) is None
    assert cables.way_relations({50: rel}) == {9: [50]}


def test_wikidata_join_reads_only_explicit_identifier_tags_never_name():
    # the name of a famous cable is NOT a join key
    assert cables.explicit_wikidata_refs({"name": "MAREA", "operator": "Telxius"}) == ([], [])
    assert cables.explicit_wikidata_refs({"wikidata": "Q123;Q45", "name": "X"}) == (["Q123", "Q45"], [])
    assert cables.explicit_wikidata_refs({"wikidata": "MAREA"}) == ([], [])
    assert cables.explicit_wikidata_refs({"wikipedia": "en:HVDC_BorWin1"}) == ([], [("enwiki", "HVDC BorWin1")])
    assert cables.explicit_wikidata_refs({"wikipedia": "MAREA"}) == ([], [])  # no language prefix: no identifier


def test_build_never_asks_wikidata_about_untagged_ways(monkeypatch):
    seen = []
    monkeypatch.setattr(cables, "resolve_wikipedia_titles",
                        lambda pages, cache_dir=None: seen.append(("t", sorted(pages))) or {})
    monkeypatch.setattr(cables, "fetch_entities",
                        lambda qids, props, cache_dir=None, tag="": seen.append(("e", sorted(qids))) or {})
    ways = {1: _way(way_id=1, tags={"name": "MAREA", "communication": "line"}),
            2: _way(way_id=2, tags={"wikidata": "Q7"})}
    feats, systems, wd, meta = cables.build(ways, {}, {}, None, True)
    assert ("t", []) in seen
    assert ("e", ["Q7"]) in seen  # only the explicitly tagged item
    assert [f["properties"]["id"] for f in feats] == [1, 2]
    assert [f["properties"]["t"] for f in feats] == ["telecom", "untagged"]


def _ent(qid, claims, label=None):
    return {"id": qid, "labels": {"en": {"value": label}} if label else {}, "claims": {
        pid: [{"rank": "normal", "mainsnak": {"datavalue": {"value": v}}} for v in vals]
        for pid, vals in claims.items()}}


def test_wikidata_facts_units_and_items():
    ent = _ent("Q631037", {
        "P2043": [{"amount": "+200", "unit": "http://www.wikidata.org/entity/Q828224"}],
        "P729": [{"time": "+2010-04-00T00:00:00Z"}],
        "P2436": [{"amount": "+150", "unit": "http://www.wikidata.org/entity/Q3241121"}],
        "P137": [{"id": "Q1662830"}],
        "P2789": [{"id": "Q823183"}],
    }, "BorWin1")
    f = cables.wikidata_facts(ent)
    assert f == {"qid": "Q631037", "label": "BorWin1", "length_km": 200.0, "service_year": 2010,
                 "voltage_v": 150000.0, "operators": ["Q1662830"], "connects": ["Q823183"]}
    lab = cables.label_facts(f, {"Q1662830": "TenneT"})
    assert lab["operators"] == ["TenneT"]
    assert "connects" not in lab  # unlabeled item dropped, never shown as a bare Q-number
    # metres and miles normalise to km; an unknown unit or a zero is no claim
    assert cables.wikidata_facts(_ent("Q1", {"P2043": [{"amount": "+12000", "unit": "x/Q11573"}]}))["length_km"] == 12.0
    assert cables.wikidata_facts(_ent("Q1", {"P2043": [{"amount": "+10", "unit": "x/Q253276"}]}))["length_km"] == 16.1
    assert "length_km" not in cables.wikidata_facts(_ent("Q1", {"P2043": [{"amount": "+10", "unit": "x/Q99"}]}))
    assert "length_km" not in cables.wikidata_facts(_ent("Q1", {"P2043": [{"amount": "+0", "unit": "x/Q828224"}]}))


def test_registry_rewrite_touches_only_the_cable_entry():
    with open(cables.LAYERS_JSON) as f:
        text = f.read()
    stats = {"count": 3, "approx_total_km": 10, "named_segments": 1, "segments_with_wikidata_facts": 0,
             "by_type": {t: {"segments": 0, "km": 0} for t in cables.CABLE_TYPES}}
    out = cables.rewrite_registry_text(text, cables.registry_fields(stats))
    before = {e["id"]: e for e in json.loads(text)["layers"]}
    after = {e["id"]: e for e in json.loads(out)["layers"]}
    assert before.keys() == after.keys()
    for k in before:
        if k != "submarine_cables":
            assert before[k] == after[k]
    assert after["submarine_cables"]["description"] == cables.registry_description(stats)
    assert out.count("\n") == text.count("\n")  # one-line string replacements only


def test_committed_registry_counts_match_the_committed_file():
    with open(cables.OUT) as f:
        doc = json.load(f)
    with open(cables.LAYERS_JSON) as f:
        entry = next(e for e in json.load(f)["layers"] if e.get("id") == "submarine_cables")
    stats = {k: doc[k] for k in ("count", "approx_total_km", "by_type", "named_segments",
                                 "segments_with_wikidata_facts")}
    assert entry["description"] == cables.registry_description(stats)
    assert doc["count"] == len(doc["features"]) <= cables.MAX_FEATURES
    assert doc["type_order"] == list(cables.CABLE_TYPES)
    assert sum(b["segments"] for b in doc["by_type"].values()) == doc["count"]
