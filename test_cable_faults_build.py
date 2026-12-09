"""test_cable_faults_build.py — reported cable faults for the /data map (scripts/cable_faults_build.py). No network."""
import importlib.util
import json
import os

_spec = importlib.util.spec_from_file_location(
    "cable_faults_build", os.path.join(os.path.dirname(__file__), "scripts", "cable_faults_build.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

ROW = {"id": "x-1", "cable": "C", "wd": None, "what": "w", "where": "about 11 km off a coast", "start": "2026-11-18",
       "end": None, "repair_ships": [], "source": "S", "read_at": "https://e.org", "primary": "P",
       "query": {"lon": 1, "lat": 2, "box_km": 30}}


def test_marker_only_where_the_source_names_a_place():
    anchored = dict(ROW, id="x-2", anchor={"name": "Perth", "wd": "Q3183", "lon": 115.86, "lat": -31.96})
    doc = B.build({"compiled": "2026-12-08", "reviewed": "2026-12-08", "faults": [ROW, anchored]})
    assert doc["count"] == 2 and doc["with_marker"] == 1
    m = doc["markers"]["features"][0]
    assert m["geometry"]["coordinates"] == [115.86, -31.96]
    assert m["properties"] == {"fid": "x-2", "source": "reported", "confidence": "approximate", "open": True}
    assert "query" not in json.dumps(doc), "the gate-1 query box is never shipped (it is not a fault position)"
    assert doc["faults"][1]["anchor"] == {"name": "Perth", "wd": "Q3183"}
    assert "repair_ships" not in doc["faults"][0], "empty fields are absent, not empty"
    assert doc["detector"]["status"] == "not available"


def test_the_clock_is_the_stated_review_date_never_a_report_date_or_the_build_date():
    """Stale-on-arrival (lead, 2026-12-09): the dataset ages from the record's `reviewed` date (the day a session last
    checked every row and searched for new reports). The reports' own dates are facts about each fault: the oldest,
    2026-07-01, would make the list stale on arrival against its 30-day limit if it were the clock."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scripts"))
    import dataset_manifest as dm
    with open(B.SRC) as f:
        src = json.load(f)
    doc = B.build(src)
    srcs = B.manifest_inputs(doc)["sources"]
    assert doc["reviewed"] == src["reviewed"] and {s["as_of"] for s in srcs} == {src["reviewed"]}
    assert dm.oldest_as_of(srcs) == src["reviewed"]
    assert all("max_age_h" not in s for s in srcs), "no report gets its own limit to dodge the clock"
    starts = sorted(r["start"] for r in src["faults"])
    assert starts[0] < src["reviewed"] and dm.oldest_as_of(srcs) != starts[0]
    # a record nobody stated a review date for is refused, never given the build date
    no_review = {k: v for k, v in src.items() if k != "reviewed"}
    try:
        B.build(no_review)
        raise AssertionError("a record without `reviewed` must be refused")
    except SystemExit as e:
        assert "reviewed" in str(e)


def test_an_end_after_the_review_date_is_a_scheduled_end_and_the_fault_stays_open():
    src = {"compiled": "2026-12-08", "reviewed": "2026-12-08", "faults": [
        dict(ROW, id="s", start="2026-12-01", end="2026-12-10"),
        dict(ROW, id="d", start="2026-11-18", end="2026-11-28"),
        dict(ROW, id="o", start="2026-08-25", end=None)]}
    doc = B.build(src)
    assert [f["open"] for f in doc["faults"]] == [True, False, True]
    assert B.manifest_inputs(doc)["coverage"]["open"] == 2


def test_ids_are_stable_and_outside_the_cable_id_ranges():
    a, b = B.stable_id("sjc2-changi-2026-07"), B.stable_id("sjc2-changi-2026-07")
    assert a == b and 2 ** 51 <= a < 2 ** 53 and a != B.stable_id("other")


def test_committed_file_is_the_build_of_the_committed_record():
    with open(B.SRC) as f:
        src = json.load(f)
    with open(B.OUT) as f:
        out = json.load(f)
    assert out == json.loads(json.dumps(B.build(src)))


def test_manifest_inputs_are_read_from_the_file_and_a_dropped_fault_is_refused():
    """The faults list is its own dataset (DATASET_ID cable_faults); a rebuild that loses a reported fault is
    refused by the shrink guard unless --allow-shrink says why."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "scripts"))
    import dataset_manifest as dm
    assert B.DATASET_ID == "cable_faults" and B.OUT.endswith(B.OUT_REL)
    with open(B.OUT) as f:
        out = json.load(f)
    m = B.manifest_inputs(out)
    assert m["feature_count"] == out["count"] == len(out["faults"])
    assert m["coverage"]["with_marker"] == out["with_marker"] == len(out["markers"]["features"])
    assert {s["as_of"] for s in m["sources"]} == {out["compiled"]}
    lim = dm.shrink_limits("cable_faults")
    cand = B.manifest_inputs(dict(out, faults=out["faults"][:-1]))
    prev = {"feature_count": m["feature_count"], "coverage": m["coverage"]}
    assert dm.guard(prev, {"feature_count": cand["feature_count"], "coverage": cand["coverage"]}, lim)["verdict"] == "refused"
    assert dm.guard(prev, dict(prev), lim)["verdict"] == "passed"
