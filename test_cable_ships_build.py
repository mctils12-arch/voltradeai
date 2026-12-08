"""test_cable_ships_build.py — the cable-ship list (scripts/cable_ships_build.py). No network."""
import importlib.util
import json
import os

_spec = importlib.util.spec_from_file_location(
    "cable_ships_build", os.path.join(os.path.dirname(__file__), "scripts", "cable_ships_build.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


def _ent(label, **claims):
    return {"labels": {"en": {"value": label}} if label else {},
            "claims": {pid: [{"mainsnak": {"snaktype": "value", "datavalue": {"value": v}}} for v in vs] for pid, vs in claims.items()}}


def test_one_mmsi_in_service_or_left_out_with_a_reason():
    ents = {
        "Q1": _ent("Pierre de Fermat", P587=["228041600"], P458=["9694505"]),
        "Q2": _ent("Old ship", P587=["111111111"], P576=[{"time": "+2010-01-01T00:00:00Z"}]),
        "Q3": _ent("No number"),
        "Q4": _ent("Two numbers", P587=["222222222", "333333333"]),
        "Q5": _ent(None, P587=["444444444"], P458=["8200278"]),
        "Q6": _ent("Bad number", P587=["12345"]),
    }
    ships, left = B.ship_rows(ents)
    assert ships == [
        {"qid": "Q1", "name": "Pierre de Fermat", "mmsi": "228041600", "source": "wikidata", "confidence": "source", "imo": "9694505"},
        {"qid": "Q5", "name": "IMO 8200278", "mmsi": "444444444", "source": "wikidata", "confidence": "source", "imo": "8200278"},
    ]
    why = {r["qid"]: r["why"] for r in left}
    assert why == {"Q2": "the item states the ship's end of service", "Q3": "no MMSI on the item",
                   "Q4": "more than one MMSI on the item", "Q6": "no MMSI on the item"}


def test_names_compare_without_prefixes_or_accents():
    assert B.norm("CS Île de Sein") == B.norm("Ile de Sein") == "ILEDESEIN"
    assert B.norm("Seven Phoenix (formerly Pertinacia)") == "SEVENPHOENIX"


def test_committed_list_is_well_formed():
    with open(B.OUT) as f:
        doc = json.load(f)
    mmsis = [s["mmsi"] for s in doc["ships"]]
    assert len(mmsis) == len(set(mmsis)) > 0
    assert all(s["source"] == "wikidata" and s["confidence"] == "source" and s["qid"].startswith("Q") for s in doc["ships"])
    assert doc["built"] and doc["source"].startswith("Wikidata")
