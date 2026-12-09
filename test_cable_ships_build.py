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


def test_the_clock_is_the_wikidata_read_and_the_hand_kept_icpc_names_carry_their_own_limit():
    """Stale-on-arrival (lead, 2026-12-09): the list the map draws is Wikidata read at every build, so the dataset's
    clock is `built`. The ICPC names are a hand-kept input dated by the cable-faults record's stated review; they
    carry their own 720 h limit (the review cycle of the record they live in) and never move the drawn list's clock."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scripts"))
    import dataset_manifest as dm
    with open(B.OUT) as f:
        doc = json.load(f)
    with open(B.FAULTS) as f:
        rec = json.load(f)
    srcs = B.manifest_inputs(doc)["sources"]
    wd = [s for s in srcs if s["id"] == "wikidata"][0]
    icpc = [s for s in srcs if s["id"] == "icpc"][0]
    assert "max_age_h" not in wd and wd["as_of"] == doc["built"], "Wikidata is read fresh: no limit of its own"
    assert icpc["as_of"] == doc["icpc_reviewed"] == rec["reviewed"]
    assert icpc["max_age_h"] == 720 and icpc["max_age_note"].strip()
    assert dm.oldest_as_of(srcs) == doc["built"]
    # control: a later build with an older ICPC review would age the drawn list without the limit
    s2 = B.manifest_inputs(dict(doc, built="2027-01-05", icpc_reviewed="2026-12-08"))["sources"]
    assert dm.oldest_as_of(s2) == "2027-01-05"
    assert dm.oldest_as_of([{k: v for k, v in s.items() if not k.startswith("max_age")} for s in s2]) == "2026-12-08"
