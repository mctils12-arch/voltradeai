"""test_pipelines_gem.py: owner and service status joined onto the drawn pipelines (scripts/pipelines_gem.py). No network."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import pipelines_gem as pg  # noqa: E402


def _row(name, status="operating", fuel="Gas", country="United States", **kw):
    return {"PipelineName": name, "Status": status, "Fuel": fuel, "CountriesOrAreas": country, "Owner": "A Co [60.00%]; B Co [40.%]",
            "Parent": "A Inc [unknown %]", "LastUpdated": "2025-01-02", "Wiki": "https://www.gem.wiki/X", **kw}


def _line(**kw):
    return {"s": "osm", "c": "gas", "st": "operating", **kw}


US = {"United States"}


@pytest.mark.parametrize("a,b", [
    ("Rockies Express Pipeline", "Rockies Express Gas Pipeline"), ("Columbia Gas Trans Co", "Columbia Gas Transmission"),
    ("Gasoducto San Martín", "San Martin Pipeline"), ("Tennessee Gas Pipeline - Line 100/2", "Tennessee Gas Pipeline"),
    ("ATEX", "Appalachia to Texas Express Ethane Pipeline (ATEX)"),
])
def test_same_pipeline_different_spelling(a, b):
    assert set(pg.name_variants(a)) & set(pg.name_variants(b))


@pytest.mark.parametrize("s", ["Texas", "Rocky", "North Gas Pipeline", "Main Line", "лупинг", "Pipeline 12", ""])
def test_a_place_or_a_direction_is_not_a_pipeline_name(s):
    if s == "Rocky":
        assert pg.name_key(s) == "rocky"   # a real word still identifies something
    else:
        assert pg.name_key(s) == ""


def test_match_needs_name_country_and_commodity():
    ix = pg.GemIndex({"gas": [_row("Bison Gas Pipeline")], "oil": [_row("EPIC NGL Pipeline", fuel="NGL")]})
    m = ix.match(_line(n="Bison Pipeline"), US)
    assert m["st"] == "operating" and m["ow"] == ["A Co (60%); B Co (40%)"] and m["pa"] == ["A Inc"] and m["by"] == "name"
    assert ix.match(_line(n="Bison Pipeline"), {"Canada"}) is None          # another country
    assert ix.match(_line(n="Bison Pipeline", c="crude"), US) is None       # another commodity
    assert ix.match(_line(n="EPIC Pipeline", c="crude"), US) is None        # crude never joins an NGL line
    assert ix.match(_line(n="EPIC Pipeline", c="ngl"), US)["n"] == "EPIC NGL Pipeline"
    assert ix.match(_line(op="Bison Pipeline"), US) is None                 # an operator is not a name, except EIA gas
    assert ix.match(_line(op="Bison Pipeline Co", s="eia"), US)["n"] == "Bison Gas Pipeline"


def test_two_candidates_make_no_match():
    ix = pg.GemIndex({"gas": [_row("Aurora Gas Pipeline"), _row("Aurora Pipeline System")]})
    assert ix.match(_line(n="Aurora Pipeline"), US) is None


def test_status_only_from_built_segments_and_never_split_by_guess():
    def st(*statuses):
        return pg.GemIndex({"gas": [_row("Bison", status=s) for s in statuses]}).match(_line(n="Bison"), US)
    assert st("operating", "proposed", "cancelled")["st"] == "operating"
    assert st("mothballed")["st"] == "shut_in"
    assert st("retired")["st"] == "abandoned"
    assert st("operating", "retired")["st"] == "mixed" and st("operating", "retired")["words"] == ["operating", "retired"]
    assert "st" not in st("proposed", "cancelled")


def test_the_drawn_sources_own_status_wins():
    gem = {"st": "operating"}
    assert pg.tile_status(_line(), gem) == "operating"
    assert pg.tile_status({"s": "eia", "st": "operating"}, gem) == "operating"
    assert pg.tile_status(_line(st="inactive"), gem) is None
    assert pg.tile_status({"s": "sodir", "st": "operating", "ph": "In Service"}, gem) is None
    assert pg.tile_status({"source": "bc", "status": "shut_in"}, gem) is None
    assert pg.tile_status({"source": "osm", "status": "unknown"}, gem) == "operating"
    assert pg.tile_status(_line(), {"st": "mixed"}) is None


def test_alias_table_names_exist_in_gem():
    ix = pg.load_index()
    for (fam, eia), gem in pg.EIA_ALIASES.items():
        assert (fam, gem) in ix.by_name, f"{eia} -> {gem}"


def test_country_lookup():
    cs = pg.load_countries()
    assert "United States" in pg.countries_of([(-96.5, 31.0)], cs)
    assert pg.countries_of([(-96.5, 31.0)], cs) <= {"United States", "Mexico"}


def test_enrich_records_sets_index_and_status():
    ix = pg.GemIndex({"gas": [_row("Bison Gas Pipeline")]})
    recs = [_line(n="Bison Pipeline", coords=[[-105, 45], [-104, 46]]), _line(n="Other", coords=[[-105, 45], [-104, 46]])]
    t = pg.enrich_records(recs, ix)
    assert recs[0]["gk"] == 0 and recs[0]["gs"] == "operating" and "gk" not in recs[1]
    assert t.rows[0]["n"] == "Bison Gas Pipeline"


def test_committed_side_file():
    d = json.load(open(pg.SIDE))
    meta = json.load(open(pg.META))
    assert d["commercial_ok"] is None and "non-commercial" in d["license"]
    assert len({r["n"] for r in d["facts"]}) == meta["gem"]["pipelines"] >= 380
    assert all(r.get("st") in (None, "mixed", *pg.BUILT.values()) for r in d["facts"])
    assert not any("unknown" in x.lower() for r in d["facts"] for x in r.get("ow", []) + r.get("pa", []))
    ns = [r for r in d["facts"] if r["n"] == "Nord Stream 2 Gas Pipeline"]
    assert ns and ns[0]["st"] == "shut_in"


def test_every_hand_checked_name_is_a_real_gem_pipeline():
    ix = pg.load_index()
    for table in (pg.EIA_ALIASES, pg.OSM_ALIASES):
        assert [k for k, v in table.items() if (k[0], v) not in ix.by_name] == []


def test_osm_names_in_the_local_language_or_with_a_line_number():
    ix = pg.load_index()
    ns1 = ix.match(_line(n="Nord Stream 1"), {"Russia", "Germany"})
    assert ns1["n"] == "Nord Stream Gas Pipeline" and ns1["st"] == "shut_in"
    assert ix.match(_line(n="ВСТО", c="oil"), {"Russia"})["n"] == "Eastern Siberia–Pacific Ocean Oil Pipeline"
    assert ix.match(_line(n="East-West Pipeline", c="oil"), {"Canada"}) is None   # the country still has to agree


def test_a_line_wholly_at_sea_needs_a_built_pipeline():
    ix = pg.GemIndex({"gas": [_row("Alpha Gas Pipeline"), _row("Beta Gas Pipeline", status="cancelled")]})
    assert ix.match(_line(n="Alpha Pipeline"), set())["st"] == "operating"
    assert ix.match(_line(n="Beta Pipeline"), set()) is None
    assert ix.match(_line(n="Alpha Pipeline"), {"Norway"}) is None
