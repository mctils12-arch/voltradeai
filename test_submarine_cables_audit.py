"""test_submarine_cables_audit.py — the cable layer audit (scripts/submarine_cables_audit.py).
No network: inline fixtures shaped like the committed file, Wikipedia wikitext and Wikidata entities."""
import importlib.util
import json
import os

_spec = importlib.util.spec_from_file_location(
    "submarine_cables_audit", os.path.join(os.path.dirname(__file__), "scripts", "submarine_cables_audit.py"))
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


def _f(wid, t, coords=((0, 0), (1, 0)), **p):
    return {"type": "Feature", "properties": {"id": wid, "t": t, "km": 10.0, **p},
            "geometry": {"type": "LineString", "coordinates": [list(c) for c in coords]}}


DOC = {
    "by_type": {"fibre": {"km": 30.0}, "telephone": {"km": 0.0}, "telecom": {"km": 10.0}},
    "systems": [{"rel": 1, "name": "NorNed", "from": "Feda", "to": "Eemshaven"}],
    "groups": [{"wd": "Q1"}],
    "wikidata": {"Q2": {"qid": "Q2", "label": "FARICE-1", "owners": ["Farice"], "length_km": 1205, "design_gbps": 11000}},
    "features": [
        _f(1, "fibre", g=0, n="SJC S12"),
        _f(2, "fibre", g=0),                     # same group: one cable
        _f(3, "fibre", wd="Q2"),
        _f(4, "telecom"),                        # unnamed: its own cable, no facts
        _f(5, "power", s=0, op="TenneT"),
        _f(6, "untagged"),
    ],
    "open_ends": [[0.5, 10.0, 3, 90], [5.0, 5.0, 4, 0]],
}


def test_cable_units_group_then_wikidata_then_name_then_way():
    keys = list(audit.cable_units(DOC))
    assert keys == [("g", 0), ("wd", "Q2"), ("w", 4), ("n", "NorNed", "power"), ("w", 6)]


def test_coverage_counts_facts_per_cable_never_per_section():
    c = audit.coverage(DOC)
    tel = c["telecom"]
    assert tel["cables"] == 3 and tel["km"] == 40
    assert tel["named"] == 2 and tel["owner"] == 1 and tel["length"] == 1 and tel["design_capacity"] == 1
    assert tel["landing_points"] == 0
    assert c["power"] == {"cables": 1, "km": 10, "named": 1, "owner": 0, "operator": 1, "length": 0,
                          "service_year": 0, "landing_points": 1, "design_capacity": 0}
    assert c["untagged_only"]["cables"] == 1 and c["all"]["cables"] == 5


WIKITEXT = """intro
==Alphabetic list==
===A===
*[[AAE-1]] – Asia Africa Europe; France, Egypt<ref>{{cite web|x}}</ref>
*[[Atlantic Crossing 1|AC-1]] – US, UK
* Banjoewangi – Broome (Australia, Indonesia) (decommissioned)
*[[SJC (cable system)|SJC]] – planned extension
==See also==
*[[Not a cable]]
"""


def test_wikipedia_list_rows_stop_at_the_next_section_and_keep_unlinked_rows():
    rows = audit.parse_wikipedia_list(WIKITEXT)
    assert [r["name"] for r in rows] == ["AAE-1", "AC-1", "Banjoewangi", "SJC"]
    assert rows[1]["title"] == "Atlantic Crossing 1"
    assert rows[2]["title"] is None
    assert "ref" not in rows[0]["desc"]
    assert [audit.row_status(r["desc"]) for r in rows] == ["listed", "listed", "decommissioned", "planned"]


def _ent(label, aliases=(), **claims):
    return {"labels": {"en": {"value": label}}, "aliases": {"en": [{"value": a} for a in aliases]},
            "claims": {pid: [{"mainsnak": {"snaktype": "value", "datavalue": {"value": v}}}] for pid, v in claims.items()},
            "sitelinks": {"enwiki": {"title": label}}}


def test_reference_match_by_identifier_first_and_name_only_as_an_audit_figure():
    rows = audit.parse_wikipedia_list(WIKITEXT)
    title_qid = {"AAE-1": "Q9", "Atlantic Crossing 1": "Q2", "SJC (cable system)": "Q7"}
    ents = {"Q9": _ent("AAE-1"), "Q2": _ent("FARICE-1"), "Q7": _ent("Southeast Asia Japan Cable", aliases=["SJC"])}
    out, detail = audit.compare_list(DOC, rows, title_qid, ents)
    by = {d["name"]: d["match"] for d in detail}
    assert by == {"AAE-1": "none", "AC-1": "wikidata", "Banjoewangi": "none", "SJC": "name (audit only)"}
    assert out["rows"] == 4 and out["with_wikidata_item"] == 3


def test_class_coverage_reads_only_stated_claims():
    ents = {"Q1": _ent("NorNed", P127={"id": "Q5"}, P2043={"amount": "+580"}), "Q8": _ent("X", P625={"latitude": 1})}
    ents["Q8"]["claims"]["P127"] = [{"mainsnak": {"snaktype": "novalue"}}]  # "no value" is not an owner
    c = audit.compare_class(DOC, ents, ["Q1", "Q3"])
    assert c["items"] == 2 and c["in_file"] == 1 and c["owner"] == 1 and c["length"] == 1 and c["coordinates"] == 1
    assert c["also_in_wikipedia_list"] == 1 and c["union_of_references"] == 3 and c["union_in_file"] == 1
    assert c["file_qids_in_neither_reference"] == 1  # Q2


def test_source_tag_families():
    f = audit.source_family
    assert f("Kingfisher Information Service, February 2021, http://www.kisca.org.uk") == "KIS-ORCA (UK fishing-awareness charts)"
    assert f("China MSA Notice No. 931/2021") == "China MSA navigational notice"
    assert f("LINZ;Tonga Chart") == "LINZ nautical chart (NZ / Pacific)"
    assert f("https://www.hydro.gov.hk/ntm/notice/N-8.pdf") == "Notice to mariners"
    assert f(None) == "no source tag" and f("Bing") == "other"


def test_open_end_profile_bins_and_counts():
    flat = lambda a, b: ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 * 100.0
    grid = audit.CableGrid(DOC, flat)
    coast = {(0.5, 10.0): 7.0, (5.0, 5.0): None}
    prof = audit.open_end_profile(DOC, lambda p: coast[p], grid, {3: "China MSA Notice No. 1"})
    assert prof["open_ends"] == 2 and prof["ways"] == 2
    assert prof["coast_km"]["5-12"] == 1 and prof["coast_km"]["none"] == 1
    assert prof["way_source_family"] == {"China MSA navigational notice": 1, "no source tag": 1}
    assert prof["by_type"] == {"fibre": 1, "telecom": 1}
    # nearest OTHER cable: never the way itself
    assert grid.nearest_other((0.0, 0.0), 1) == 0.0  # way 2 shares the vertex
    assert grid.nearest_other((0.5, 10.0), 3, rmax_km=60) is None


def test_bin_counts_edges():
    assert audit.bin_counts([5, 11.9, 12, None, 500], ((5, 12), (12, None))) == {"5-12": 2, "12-inf": 2, "none": 1}


def test_an_api_error_served_with_http_200_is_never_cached_as_data():
    busy = b'{"error":{"code":"cirrussearch-too-busy-error","info":"Search is currently too busy."}}'
    assert audit.api_error(busy)
    assert not audit.api_error(b'{"batchcomplete":true,"query":{"search":[]}}')
    assert not audit.api_error(b'{"elements":[]}') and not audit.api_error(b'<html>')
