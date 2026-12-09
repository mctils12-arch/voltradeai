"""test_submarine_cables_approx_build.py — the approximate-cables file is its own dataset with its own builder
(scripts/submarine_cables_approx_build.py): the OSM build no longer writes it, the committed file says how many
reference cables were looked at and why each undrawn one was not drawn, and its manifest is read from the file.
No network."""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load("submarine_cables_approx_build")
B = _load("submarine_cables_build")


def _committed():
    with open(A.OUT) as f:
        return json.load(f)


def test_the_osm_build_no_longer_writes_the_approximate_file():
    assert not hasattr(B, "add_missing") and not hasattr(B, "OUT_APPROX")
    with open(B.OUT) as f:
        osm = json.load(f)
    assert "missing_cables" not in ((osm.get("sources") or {}).get("enrichment") or {})


def test_committed_counts_add_up_and_every_feature_is_approximate():
    doc = _committed()
    c = doc["counts"]
    assert c["added"] == doc["count"] == len(doc["features"]) > 0
    assert c["reference_items"] == c["already_in_file"] + c["no_landing_points"] + c["under_two_placed"] + c["added"]
    for f in doc["features"]:
        p = f["properties"]
        assert p["confidence"] == "approximate" and p["source"] in doc["source_ids"]
        assert p["wd"] in doc["wikidata"]
    assert A.BUILDER in doc["_doc"]


def test_manifest_inputs_are_read_from_the_file():
    doc = _committed()
    m = A.manifest_inputs(doc)
    assert m["feature_count"] == len(doc["features"])
    assert m["coverage"] == {"approx_total_km": doc["approx_total_km"], "reference_items": doc["counts"]["reference_items"]}
    assert sum(s["feature_count"] for s in m["sources"]) == len(doc["features"])
    assert {s["as_of"] for s in m["sources"]} == {doc["retrieved_date"]}


def test_every_source_is_read_fresh_so_none_carries_its_own_age_limit_and_the_clock_is_the_retrieved_date():
    """Stale-on-arrival check (lead, 2026-12-09): both sources (the Wikipedia infobox landing points and the
    Wikidata landing items) are read at build time, so neither may carry its own max_age_h: the dataset's clock
    is the retrieved date, and the served manifest's ages view says so."""
    dm = _load("dataset_manifest")
    doc = _committed()
    srcs = A.manifest_inputs(doc)["sources"]
    assert all("max_age_h" not in s and "max_age_note" not in s for s in srcs)
    assert dm.oldest_as_of(srcs) == doc["retrieved_date"]
    with open(os.path.join(HERE, "datacore", "dataset_ages.json"), encoding="utf-8") as fh:
        row = json.load(fh)["datasets"]["submarine_cables_approx"]
    assert row["source_date"] == doc["retrieved_date"] and not row.get("source_limits")
    reg = {d["id"]: d for d in dm.load_registry()["datasets"]}["submarine_cables_approx"]
    assert 0 < reg["rebuild_every_h"] < reg["max_age_h"] <= 24 * 30, "a weekly Wikidata read is stale after a month, not later"
