"""test_submarine_cables_build.py — submarine telecom cables layer builder
(scripts/submarine_cables_build.py). No network: pure tag-classification +
geometry math on small inline Overpass-shaped fixtures. Deterministic.
"""
import importlib.util
import json
import re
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
        "P2436": [{"amount": "+150", "unit": "http://www.wikidata.org/entity/Q2554092"}],  # kilovolt (v2 read Q3241121, which is milligram)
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
                                 "segments_with_wikidata_facts", "ways_with_open_end", "share_km_with_open_end")}
    assert entry["description"] == cables.registry_description(stats)
    assert doc["count"] == len(doc["features"]) <= cables.MAX_FEATURES
    assert doc["type_order"] == list(cables.CABLE_TYPES)
    assert sum(b["segments"] for b in doc["by_type"].values()) == doc["count"]


# ── section ends and cable systems (2026-12-07, owner's bug report) ─────────

def _island(x0=0.0, y0=0.0, size=1.0, name=None):
    ring = [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size], [x0, y0]]
    return {"type": "Feature", "properties": {"NAME_EN": name} if name else {},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def _fc(*feats):
    return {"type": "FeatureCollection", "features": list(feats)}


def _cfeat(fid, coords, **props):
    return {"type": "Feature", "properties": {"t": "fibre", "id": fid, **props},
            "geometry": {"type": "LineString", "coordinates": [list(c) for c in coords]}}


def test_land_index_inside_near_and_far():
    land = cables.LandIndex([_fc(_island())], _fc(_island(name="Testland")))
    assert land.is_land((0.5, 0.5))                 # inside
    assert land.is_land((1.03, 0.5))                # ~3.3 km off the east coast
    assert not land.is_land((1.3, 0.5))             # ~33 km out
    assert land.country((0.5, 0.5)) == "Testland"
    assert land.country((1.1, 0.5)) == "Testland"   # landed end just offshore: nearest country within 25 km
    assert land.country((3.0, 3.0)) is None


def test_classify_ends_land_joined_open():
    land = cables.LandIndex([_fc(_island())])
    a = _cfeat(1, [(0.9, 0.5), (3.0, 0.5)])         # leaves the island, stops at (3, 0.5)
    b = _cfeat(2, [(3.0, 0.5), (5.0, 0.5)])         # picks up there, stops at sea at (5, 0.5)
    ends = cables.classify_ends([a, b], land)
    assert ends == [("land", "joined"), ("joined", "open")]


def test_open_end_at_a_turbine_is_a_real_end_not_a_source_gap():
    doc = {"elements": [{"type": "node", "id": 10, "lat": 0.5, "lon": 5.0, "tags": {"power": "generator"}}]}
    assert cables.classify_open_end(10, (5.0, 0.5), doc, {1, 2}) == ("structure", "generator")


def test_open_end_shared_with_a_non_charted_power_cable_continues():
    doc = {"elements": [{"type": "node", "id": 10, "lat": 0.5, "lon": 5.0},
                        {"type": "way", "id": 99, "nodes": [10, 11], "tags": {"power": "cable"}},
                        {"type": "way", "id": 2, "nodes": [9, 10], "tags": {"seamark:type": "cable_submarine"}}]}
    assert cables.classify_open_end(10, (5.0, 0.5), doc, {1, 2}) == ("continues", "power=cable")


def test_open_end_near_a_platform_and_a_bare_end():
    near = {"elements": [{"type": "node", "id": 10, "lat": 0.5, "lon": 5.0},
                         {"type": "way", "id": 7, "center": {"lat": 0.5015, "lon": 5.0}, "tags": {"man_made": "offshore_platform"}}]}
    assert cables.classify_open_end(10, (5.0, 0.5), near, set()) == ("structure", "offshore_platform")
    far = {"elements": [{"type": "node", "id": 10, "lat": 0.5, "lon": 5.0},
                        {"type": "way", "id": 7, "center": {"lat": 0.52, "lon": 5.0}, "tags": {"man_made": "offshore_platform"}}]}
    assert cables.classify_open_end(10, (5.0, 0.5), far, set()) == ("source_stops", None)
    bare = {"elements": [{"type": "node", "id": 10, "lat": 0.5, "lon": 5.0}]}
    assert cables.classify_open_end(10, (5.0, 0.5), bare, set()) == ("source_stops", None)


def test_refine_open_ends_records_the_structure_and_keeps_true_gaps():
    a = _cfeat(1, [(0.9, 0.5), (3.0, 0.5)])
    b = _cfeat(2, [(7.0, 0.5), (9.0, 0.5)])
    ways = {1: {"nodes": [100, 101]}, 2: {"nodes": [200, 201]}}
    doc = {"elements": [{"type": "node", "id": 101, "lat": 0.5, "lon": 3.0, "tags": {"power": "generator"}},
                        {"type": "node", "id": 201, "lat": 0.5, "lon": 9.0}]}
    ends = cables.refine_open_ends([a, b], [("land", "open"), ("open", "open")], ways, doc)
    assert ends == [("land", "structure"), ("open", "open")]
    assert a["properties"]["se"] == ["generator"]
    assert cables.open_end_nodes([a, b], ends, ways) == {(1, 0): 200, (1, 1): 201}


def test_group_systems_by_relation_wikidata_or_touching_name():
    systems = [{"rel": 5, "name": "NorNed"}]
    f = [_cfeat(1, [(0, 0), (1, 0)], s=0), _cfeat(2, [(5, 5), (6, 5)], s=0),            # same relation, apart
         _cfeat(3, [(10, 0), (11, 0)], wd="Q9"), _cfeat(4, [(20, 0), (21, 0)], wd="Q9"),  # same item, apart
         _cfeat(5, [(30, 0), (31, 0)], n="AAE-1"), _cfeat(6, [(31.005, 0), (32, 0)], n="AAE-1"),  # same name, touching
         _cfeat(7, [(50, 0), (51, 0)], n="AAE-1"),                                        # same name, far away
         _cfeat(8, [(60, 0), (61, 0)])]
    g = cables.group_systems(f, systems)
    assert g[0] == g[1] and g[2] == g[3] and g[4] == g[5]
    assert g[6] != g[4]          # a shared name alone never joins two distant cables
    assert len({g[0], g[2], g[4], g[6], g[7]}) == 5


def test_outward_bearing():
    assert cables.outward_bearing((0, 0), (1, 0)) == 90
    assert cables.outward_bearing((0, 0), (0, 1)) == 0
    assert cables.outward_bearing((0, 1), (0, 0)) == 180


def test_build_groups_marks_open_ends_and_summarises_systems():
    land = cables.LandIndex([_fc(_island())], _fc(_island(name="Testland")))
    a = _cfeat(1, [(0.9, 0.5), (3.0, 0.5)], n="X")
    b = _cfeat(2, [(3.0, 0.5), (5.0, 0.5)], n="X")
    feats = [a, b]
    ends = cables.classify_ends(feats, land)
    roots = cables.group_systems(feats, [])
    groups, pts = cables.build_groups(feats, [], {}, ends, roots, land)
    assert groups == [{"sec": 2, "km": round(a["properties"]["km"] + b["properties"]["km"]), "land": 1,
                       "open": 1, "n": "X", "cc": ["Testland"]}]
    assert a["properties"]["g"] == b["properties"]["g"] == 0
    assert b["properties"]["oe"] == 1 and "oe" not in a["properties"]
    assert pts == [[5.0, 0.5, 2, 90]]   # the dots point onward, east
    st = cables.end_stats(feats, ends, groups)
    assert st["ways_with_open_end"] == 1 and st["ends"]["open"] == 1 and st["group_count"] == 1


def test_committed_file_open_ends_point_at_real_open_ends():
    with open(cables.OUT) as f:
        doc = json.load(f)
    by_id = {f["properties"]["id"]: f for f in doc["features"]}
    assert len(doc["open_ends"]) == doc["ends"]["open"]
    for lon, lat, wid, bearing in doc["open_ends"]:
        c = by_id[wid]["geometry"]["coordinates"]
        assert [lon, lat] in (c[0], c[-1])
        assert by_id[wid]["properties"]["oe"] >= 1
        assert 0 <= bearing < 360
    assert doc["ways_with_open_end"] == sum(1 for f in doc["features"] if f["properties"].get("oe"))


# ── chart sources on open-water ends (2026-12-08, Part 3 audit) ─────────────

def test_chart_source_is_trimmed_at_a_word_and_never_invented():
    assert cables.chart_source("  China MSA Notice\nNo. 931/2021 ") == "China MSA Notice No. 931/2021"
    long = "Kingfisher Information Service, February 2021, " + "word " * 60
    s = cables.chart_source(long)
    assert len(s) <= cables.SRC_MAX_CHARS + 1 and s.endswith("…") and not s.endswith(" …")
    assert cables.chart_source("") is None and cables.chart_source(None) is None


def test_build_groups_keeps_the_way_source_only_where_the_section_stops_at_sea():
    land = cables.LandIndex([_fc(_island())], _fc(_island(name="Testland")))
    a = _cfeat(1, [(0.9, 0.5), (3.0, 0.5)], n="X")
    b = _cfeat(2, [(3.0, 0.5), (5.0, 0.5)], n="X")
    a["properties"]["_src"] = "Bing aerial"
    b["properties"]["_src"] = "LINZ;Tonga Chart"
    feats = [a, b]
    cables.build_groups(feats, [], {}, cables.classify_ends(feats, land), cables.group_systems(feats, []), land)
    assert "src" not in a["properties"] and "_src" not in a["properties"]   # landed + joined: no claim
    assert b["properties"]["src"] == "LINZ;Tonga Chart" and "_src" not in b["properties"]


def test_compact_feature_carries_the_source_tag_for_the_end_stage_only():
    feat, _ = cables.way_to_feature(_way(9, tags={"seamark:type": "cable_submarine", "source": "China MSA Notice No. 1"}))
    assert cables.compact_feature(feat)["properties"]["_src"] == "China MSA Notice No. 1"
    feat2, _ = cables.way_to_feature(_way(10, tags={"seamark:type": "cable_submarine", "seamark:source": "Admiralty NtM"}))
    assert cables.compact_feature(feat2)["properties"]["_src"] == "Admiralty NtM"


def test_apply_chart_sources_only_on_open_end_ways_and_clears_stale_ones():
    doc = {"features": [{"properties": {"id": 1, "oe": 1}}, {"properties": {"id": 2, "src": "stale"}},
                        {"properties": {"id": 3, "oe": 2}}]}
    n = cables.apply_chart_sources(doc, {1: {"source": "China MSA Notice No. 931/2021"}, 2: {"source": "x"}, 3: {}})
    assert n == 1
    assert [f["properties"].get("src") for f in doc["features"]] == ["China MSA Notice No. 931/2021", None, None]
    assert "way(id:3,5);out tags;" in cables.chart_source_query({5, 3})


def test_committed_file_chart_sources_sit_only_on_open_end_ways():
    with open(cables.OUT) as f:
        doc = json.load(f)
    with_src = [f["properties"] for f in doc["features"] if "src" in f["properties"]]
    assert with_src, "the committed file names the chart for its open-water sections"
    assert all(p.get("oe") for p in with_src)
    assert not any("_src" in f["properties"] for f in doc["features"])
    assert all(len(p["src"]) <= cables.SRC_MAX_CHARS + 1 for p in with_src)
    e = doc["sources"]["enrichment"]["chart_sources"]
    assert e["ways_naming_a_source"] == len(with_src) and e["ways_with_open_end"] == doc["ways_with_open_end"]


# ── enrichment join (2026-12-08, Part 3 item 2) ─────────────────────────────

def test_stamp_provenance_marks_osm_ways_and_never_overwrites():
    doc = {"features": [{"properties": {"id": 1}}, {"properties": {"id": 2, "source": "x", "confidence": "derived"}}]}
    cables.stamp_provenance(doc)
    assert doc["features"][0]["properties"]["source"] == "osm" and doc["features"][0]["properties"]["confidence"] == "source"
    assert doc["features"][1]["properties"]["source"] == "x" and doc["features"][1]["properties"]["confidence"] == "derived"
    assert doc["source_ids"]["osm"]


def test_committed_file_every_feature_carries_source_and_confidence():
    with open(cables.OUT) as f:
        doc = json.load(f)
    for ft in doc["features"]:
        p = ft["properties"]
        assert p["source"] in doc["source_ids"], p
        assert p["confidence"] in ("source", "derived", "approximate"), p
    assert "Wikipedia" in doc["attribution"] and "FCC" in doc["attribution"]


def test_committed_file_joined_facts_keep_where_they_came_from():
    with open(cables.OUT) as f:
        doc = json.load(f)
    facts = doc["sources"]["enrichment"]["facts"]
    wp = [i for i in doc["wikidata"].values() if "wp" in i]
    fcc = [i for i in doc["wikidata"].values() if "fcc" in i]
    assert len(wp) == facts["wikipedia_facts"] > 0 and len(fcc) == facts["fcc"] > 0
    for i in wp:
        assert isinstance(i["wp"]["revid"], int) and i["wp"]["title"]
        assert len(i["wp"]) > 2, "an article that states nothing joins nothing"
        for o in i["wp"].get("owners", []):
            assert not re.fullmatch(r"(?i)consortium|\d+ companies", o)
    for i in fcc:
        assert i["fcc"]["report"].startswith("FCC DA 25-1072") and i["fcc"]["join"] == "name"


# 2026-12-09 (lead): the FCC report is published once a year. As an ordinary source its date (2025-12-17)
# made the whole cables dataset 357 days old against a 90 day limit: STALE the day the enrichment shipped.
def test_the_annual_fcc_report_carries_its_own_age_limit_and_does_not_age_the_dataset():
    import importlib.util as _u
    _s = _u.spec_from_file_location("dataset_manifest", os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "dataset_manifest.py"))
    dm = _u.module_from_spec(_s); _s.loader.exec_module(dm)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "client", "public", "cables", "submarine_cables.json"), encoding="utf-8") as fh:
        doc = json.load(fh)
    srcs = cables.manifest_inputs(doc)["sources"]
    fcc = [s for s in srcs if s.get("id") == "fcc"]
    assert len(fcc) == 1 and fcc[0]["as_of"] == "2025-12-17"
    assert fcc[0]["max_age_h"] == 13140 and fcc[0]["max_age_note"].strip()
    # the dataset's clock is the register read fresh, never the report
    clock = dm.oldest_as_of(srcs)
    assert clock is not None and not clock.startswith("2025-12-17") and clock >= "2026-12-07"
    # control: without the limit the report IS the oldest source
    plain = [{k: v for k, v in s.items() if not k.startswith("max_age")} for s in srcs]
    assert dm.oldest_as_of(plain) == "2025-12-17"
    # and the served manifest was recorded that way
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "datacore", "dataset_ages.json"), encoding="utf-8") as fh:
        row = json.load(fh)["datasets"]["submarine_cables"]
    assert row["source_limits"] == [{"id": "fcc", "as_of": "2025-12-17", "max_age_h": 13140}]
    assert not row["source_date"].startswith("2025")


# ── proxies (2026-12-08, Part 3 item 5) ──────────────────────────────────────

def test_country_iso_table_only_for_reached_countries_and_eh_code_first():
    doc = {"features": [{"properties": {"lc": ["France", "Norway"]}}], "groups": [{"cc": ["Somaliland"]}]}
    fc = {"features": [
        {"properties": {"NAME_EN": "France", "ISO_A2": "-99", "ISO_A2_EH": "FR"}},
        {"properties": {"NAME_EN": "Norway", "ISO_A2": "-99", "ISO_A2_EH": "NO"}},
        {"properties": {"NAME_EN": "Somaliland", "ISO_A2": "-99", "ISO_A2_EH": "-99"}},
        {"properties": {"NAME_EN": "Chad", "ISO_A2": "TD", "ISO_A2_EH": "TD"}}]}
    assert cables.country_iso_table(doc, fc) == {"France": "FR", "Norway": "NO"}


def test_committed_file_country_codes_are_two_letters_for_reached_countries():
    with open(cables.OUT) as f:
        doc = json.load(f)
    names = {c for f in doc["features"] for c in f["properties"].get("lc", [])} | {c for g in doc["groups"] for c in g.get("cc", [])}
    assert set(doc["country_iso"]) <= names and len(doc["country_iso"]) >= 0.9 * len(names)
    assert all(re.fullmatch(r"[A-Z]{2}", v) for v in doc["country_iso"].values())
