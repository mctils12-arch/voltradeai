"""test_submarine_cables_enrich.py — Part 3 items 2-3: Wikipedia infobox facts, FCC records, and cables our
OSM source lacks drawn as approximate paths (scripts/submarine_cables_enrich.py). No network."""
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "submarine_cables_enrich", os.path.join(os.path.dirname(__file__), "scripts", "submarine_cables_enrich.py"))
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

ARTICLE = """{{Short description|x}}
{{Infobox submarine communications cable
| cable_name = FARICE-1
| owners = [[Farice]]<ref>{{cite web|x}}</ref>
| landing_points = {{ordered list
| item1_value=1 | 1 = [[Seyðisfjörður]], [[Iceland]]
| item2_value=3 | 2 = [[Funningsfjørður]], [[Faroe Islands]]
}}
| design_capacity = {{nowrap|720 Gbit/s}}
| length = {{convert|1205|km|mi}}
| first_use_date = {{Start date and age|2004|1|1}}
}}
'''FARICE-1''' is a cable. Prose is never read."""


def test_infobox_fields_and_facts_only():
    ib = E.parse_infobox(ARTICLE)
    assert ib["cable_name"] == "FARICE-1" and "landing_points" in ib
    f = E.wikipedia_facts(ib, 123, "FARICE-1")
    assert f == {"title": "FARICE-1", "revid": 123, "owners": ["Farice"],
                 "landing": [{"name": "Seyðisfjörður, Iceland"}, {"name": "Funningsfjørður, Faroe Islands"}],
                 "design_gbps": 720.0, "length_km": 1205.0, "rfs_year": 2004}
    assert E.parse_infobox("no infobox here") is None
    assert E.wikipedia_facts({"cable_name": "X"}, 1, "X") is None  # nothing stated -> nothing joined


def test_landing_point_list_formats():
    numbered = E.landing_items("1. [[Melkbosstrand]], [[South Africa]]\n2. [[Mtunzini, KwaZulu-Natal]], South Africa (branch)")
    assert [x["name"] for x in numbered] == ["Melkbosstrand, South Africa", "Mtunzini, KwaZulu-Natal, South Africa (branch)"]
    assert numbered[0]["links"] == ["Melkbosstrand", "South Africa"]
    ubl = E.landing_items("{{unbulleted list | '''1.''' [[Bude]], [[Cornwall]] ({{Coord|50|50|7.8|N|4|33|9|W}}) | '''2.''' [[Lannion]]}}")
    assert ubl[0] == {"name": "Bude, Cornwall", "links": ["Bude", "Cornwall"], "coord": [-4.5525, 50.8355]}
    assert ubl[1]["name"] == "Lannion" and ubl[1]["coord"] is None
    bullets = E.landing_items("*[[Wall Township, New Jersey|Wall Township]], United States\n*[[Highbridge, Somerset|Highbridge]]")
    assert [x["name"] for x in bullets] == ["Wall Township, United States", "Highbridge"]
    assert E.landing_items("{{ubl|ULYSSES-1:|[[Calais]]}}") == [{"name": "Calais", "links": ["Calais"], "coord": None}]


def test_coordinates_need_a_hemisphere_or_decimal_pair():
    assert E.coord_template("{{Coord|50|50|7.8|N|4|33|9|W}}") == [-4.5525, 50.8355]
    assert E.coord_template("{{coord|-33.9|18.4|display=inline}}") == [18.4, -33.9]
    assert E.coord_template("{{coord|50|50|7.8|4|33|9}}") is None   # d/m/s with no hemisphere: not read
    assert E.coord_template("no template") is None


def test_numbers_are_read_only_when_unambiguous():
    assert E.parse_bitrate_gbps("7.68 Tbit/s") == 7680.0
    assert E.parse_bitrate_gbps("2.88 Tbit/s (US–Hawaii) and 1.92 Tbit/s (Hawaii–HK)") is None  # two values: no claim
    assert E.parse_length_km("12.935 km<ref name=g/>") is None   # thousands dot or decimal point: not guessed
    assert E.parse_length_km("13,104 km") == 13104.0
    assert E.parse_length_km("{{convert|6400|mi|km}}") == 10299.8
    assert E.parse_year("{{Start date and age|2009|11|10|df=y}}") == 2009
    assert E.parse_year("2000 (phase 1), 2003 (phase 2)") is None


def test_owner_lists_drop_words_that_name_nobody():
    assert E.split_names("18 companies") == []
    assert E.split_names("Carrier consortium of 25") == []
    assert E.split_names("([[OPT (New Caledonia)|OPT-NC]])") == ["OPT-NC"]
    assert E.split_names("[[BT]], [[Orange S.A.|Orange]] and others") == ["BT", "Orange"]
    assert E.split_names("[[Cable & Wireless|Cable and Wireless]]") == ["Cable and Wireless"]
    assert E.split_names("{{ubl|[[Telstra]]|[[Optus]]}}") == ["Telstra", "Optus"]


FCC_TEXT = """
                                                Table 3
                          Submarine Cable Operator Reports (in Gbps) (2024/2026)
      Americas Region
 1    America Móvil Submarine Cable System (AMX1)                            90,000.0               112,000.0
 2    AmeriCan-1                                                                     *                        *
      Total Americas Region                                               4,991,862.0              5,262,206.0
      Atlantic Region
10    MAREA                                                                 178,000.0               178,000.0
 9    Japan-Guam-Australia (JGA) North System (JGA
      North)                                                                                       *                         *
                                                Table 4
                                                     Attachment A
1 Americas America Móvil Submarine Cable System (AMX1)    Brazil
2 Americas America Móvil Submarine Cable System (AMX1)    Colombia
3 Atlantic MAREA                                          Spain
                                                     Attachment B
1 Americas Argentina                                      South America-1 (SAm-1)
"""


def test_fcc_report_rows_capacity_withheld_and_landing_countries():
    r = E.parse_fcc_report(FCC_TEXT)
    assert r["America Móvil Submarine Cable System (AMX1)"] == {
        "region": "Americas", "available_gbps": 90000.0, "planned_gbps": 112000.0, "withheld": False,
        "foreign_landing": ["Brazil", "Colombia"]}
    assert r["AmeriCan-1"]["withheld"] is True and r["AmeriCan-1"]["available_gbps"] is None
    assert r["MAREA"]["foreign_landing"] == ["Spain"]
    assert not any(k.startswith("Total") for k in r)
    assert "Argentina" not in r  # Attachment B (country first) is not read as a cable


def test_fcc_join_is_exact_and_unique():
    fcc = {"Atlantic Crossing 1 (AC-1)": {"region": "Atlantic"}, "Yellow": {"region": "Atlantic"},
           "MAREA": {"region": "Atlantic"}, "Echo": {}, "Echo Cable": {}}
    items = {"Q1": ["Atlantic Crossing 1"], "Q2": ["AC-2", "Yellow"], "Q3": ["MAREA cable"], "Q4": ["Echo"], "Q5": ["Unrelated"]}
    j = E.fcc_join(fcc, items)
    assert j["Q1"][0] == "Atlantic Crossing 1 (AC-1)" and j["Q2"][0] == "Yellow" and j["Q3"][0] == "MAREA"
    assert "Q4" not in j    # two FCC rows normalise to the same item: no claim
    assert "Q5" not in j


def test_enrich_attaches_separately_sourced_facts():
    doc = {"wikidata": {"Q2477270": {"qid": "Q2477270", "label": "FARICE-1"}, "Q9": {"qid": "Q9", "label": "MAREA"}}}
    sl = {"Q2477270": {"enwiki": "FARICE-1", "names": ["FARICE-1"]}, "Q9": {"enwiki": None, "names": ["MAREA"]}}
    c = E.enrich(doc, sl, {"FARICE-1": (5, ARTICLE)}, {"MAREA": {"region": "Atlantic", "available_gbps": 178000.0, "withheld": False}})
    assert doc["wikidata"]["Q2477270"]["wp"]["revid"] == 5
    assert doc["wikidata"]["Q9"]["fcc"]["report"] == E.FCC_REPORT_ID and doc["wikidata"]["Q9"]["fcc"]["join"] == "name"
    assert c == {"items": 2, "with_enwiki": 1, "with_infobox": 1, "wikipedia_facts": 1, "fcc": 1}
    E.enrich(doc, sl, {}, {})   # a re-run with nothing found removes stale joins
    assert "wp" not in doc["wikidata"]["Q2477270"] and "fcc" not in doc["wikidata"]["Q9"]
