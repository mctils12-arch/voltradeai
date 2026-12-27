"""test_dataset_manifest.py: the dataset manifest (voltrade.dataset_manifest/1, scripts/dataset_manifest.py).
No network. Hashing, versions, the shape check, byte verification, the version log, and the committed
datasets' manifests against their committed bytes (the ratchet: changed data without a manifest fails)."""
import copy
import importlib.util
import json
import os
import re

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dm = _load("dataset_manifest")

SOURCES = [{"id": "osm", "name": "OpenStreetMap", "as_of": "2026-12-07T18:18:46Z", "licence": "ODbL 1.0",
            "commercial_use": True, "share_alike": True},
           {"name": "Wikidata", "as_of": "2026-12-01", "licence": "CC0 1.0"},
           {"name": "Natural Earth", "as_of": None, "licence": "public domain"}]


def _files(tmp_path, data=None):
    data = data or {"a.json": b'{"x":1}', "b.pmtiles": b"PMTiles\x03" + b"\0" * 200}
    out = []
    for name, body in data.items():
        p = tmp_path / name
        p.write_bytes(body)
        out.append((f"client/public/t/{name}", str(p)))
    return out


def _manifest(tmp_path, **kw):
    args = dict(built_at="2026-12-08T00:12:06Z", builder_script="scripts/x_build.py", git_sha="a" * 40,
                git_dirty=False, sources=SOURCES, licence="ODbL 1.0", attribution="© OpenStreetMap contributors",
                feature_count=120, coverage={"total_km": 5000.5, "sublayer.lines": 120})
    args.update(kw)
    return dm.build_manifest("cables_x", _files(tmp_path), **args)


def test_content_hash_is_independent_of_listing_order(tmp_path):
    arts = [{"path": "a", "sha256": "1" * 64}, {"path": "b", "sha256": "2" * 64}]
    assert dm.content_hash(arts) == dm.content_hash(list(reversed(arts)))
    assert dm.content_hash(arts) != dm.content_hash([{"path": "a", "sha256": "1" * 64}, {"path": "b", "sha256": "3" * 64}])


def test_file_digest_matches_hashlib(tmp_path):
    import hashlib
    p = tmp_path / "f"
    p.write_bytes(b"x" * (3 << 20))
    assert dm.file_digest(str(p)) == (hashlib.sha256(b"x" * (3 << 20)).hexdigest(), 3 << 20)


def test_version_and_archive_name(tmp_path):
    m = _manifest(tmp_path)
    assert re.fullmatch(r"20261208T001206Z-[0-9a-f]{8}", m["version"])
    assert m["version"].endswith(m["content_hash"][7:15])
    name = dm.archive_file_name("wells", "20261208T001206Z-3f2a9c1b")
    assert name == "wells_20261208t001206z_3f2a9c1b.pmtiles"
    assert re.fullmatch(r"^[a-z0-9_]+\.pmtiles$", name)  # the /tiles-r2/ proxy's allow-list (server/routes.ts)
    assert dm.make_version("2026-12-07", "sha256:" + "e" * 64) == "20261207-eeeeeeee"
    with pytest.raises(ValueError):
        dm.make_version("yesterday", "sha256:" + "e" * 64)


def test_built_manifest_is_valid_and_complete(tmp_path):
    m = _manifest(tmp_path)
    assert dm.validate_manifest(m) == []
    assert list(m)[:len(dm.KEYS)] == list(dm.KEYS)
    assert m["status"] == "candidate" and m["guard"]["verdict"] is None
    assert m["bytes"] == sum(a["bytes"] for a in m["artifacts"]) == 7 + 208
    # the oldest STATED as_of; a source with no date never moves it and is not given one
    assert m["source_date"] == "2026-12-01"
    assert m["sources"][2]["as_of"] is None
    # spec keys a source carries are kept
    assert m["sources"][0]["commercial_use"] is True and m["sources"][0]["id"] == "osm"


def _tileset_manifest(tmp_path, built_at="2026-12-08T00:12:06Z", **kw):
    """A tileset: the archive's name holds its version, and the version comes from the archive's own sha256."""
    body = b"PMTiles\x03" + b"\1" * 300
    sha, _ = dm.file_digest(str(_write(tmp_path / "arch.bin", body)))
    version = f"{dm.compact_time(built_at)}-{sha[:8]}"
    file = dm.archive_file_name("wells", version)
    ts = {"contract": 1, "file": file, "sublayers": [
        {"id": "lines", "feature_count": 120, "by_confidence": {"source": 100, "derived": 0, "approximate": 20}}]}
    args = dict(built_at=built_at, builder_script="scripts/wells_build.py", git_sha="a" * 40, git_dirty=False,
                sources=SOURCES, licence="ODbL 1.0", attribution="x", feature_count=120,
                coverage={"sublayer.lines": 120}, tileset=ts, version=version)
    args.update(kw)
    return dm.build_manifest("wells", [(f"r2:voltrade-tiles/tiles/{file}", str(tmp_path / "arch.bin"))], **args)


def _write(p, body):
    p.write_bytes(body)
    return p


def test_unknown_optional_keys_and_tileset_key_are_kept(tmp_path):
    m = _tileset_manifest(tmp_path, served_from="r2")
    assert m["served_from"] == "r2" and m["tileset"]["sublayers"][0]["id"] == "lines"
    assert dm.validate_manifest(m) == []
    with pytest.raises(ValueError):
        _manifest(tmp_path, schema="x")  # an extra key may never overwrite a schema key


def test_a_tileset_carries_the_version_its_archive_is_named_by(tmp_path):
    m = _tileset_manifest(tmp_path)
    sha = m["artifacts"][0]["sha256"]
    assert m["version"] == f"20261208T001206Z-{sha[:8]}"
    assert m["tileset"]["file"] == f"wells_20261208t001206z_{sha[:8]}.pmtiles"
    assert m["content_hash"] == dm.content_hash(m["artifacts"])  # still computed and recorded
    assert dm.validate_manifest(m) == []
    # a named version must be well formed and carry built_at's own time
    with pytest.raises(ValueError, match="not <YYYYMMDD"):
        _tileset_manifest(tmp_path, version="v20261208a")
    with pytest.raises(ValueError, match="does not carry built_at"):
        _tileset_manifest(tmp_path, version=f"20261209T001206Z-{sha[:8]}")
    # a repo dataset never takes a named version: its version comes from its content_hash
    with pytest.raises(ValueError, match="named version is for a tileset"):
        _manifest(tmp_path, version=f"20261208T001206Z-{sha[:8]}")


@pytest.mark.parametrize("breakit,needle", [
    (lambda m: m["tileset"].update(file="wells_other.pmtiles"), "tileset.file"),
    (lambda m: m["artifacts"][0].update(sha256="f" * 64) or m.update(content_hash=dm.content_hash(m["artifacts"])),
     "archive's sha256"),
    (lambda m: m.update(built_at="2026-12-09T00:00:00Z"), "time part is not built_at"),
    (lambda m: m["artifacts"].append({"path": "r2:voltrade-tiles/tiles/" + m["tileset"]["file"], "bytes": 1,
                                      "sha256": "0" * 64}) or m.update(bytes=m["bytes"] + 1,
                                                                       content_hash=dm.content_hash(m["artifacts"])),
     "exactly one artifact"),
])
def test_tileset_version_rule_faults_are_named(tmp_path, breakit, needle):
    m = _tileset_manifest(tmp_path)
    assert dm.validate_manifest(m) == []  # control
    bad = copy.deepcopy(m)
    breakit(bad)
    problems = dm.validate_manifest(bad)
    assert any(needle in p for p in problems), problems


def test_a_repo_dataset_keeps_the_content_hash_rule(tmp_path):
    m = _manifest(tmp_path)
    assert m["version"].endswith(m["content_hash"][7:15])
    # the archive rule does not apply without a tileset block: a version from one artifact's sha is refused
    bad = copy.deepcopy(m)
    bad["version"] = f"20261208T001206Z-{m['artifacts'][0]['sha256'][:8]}"
    assert any("content hash" in p for p in dm.validate_manifest(bad))


@pytest.mark.parametrize("breakit,needle", [
    (lambda m: m.pop("licence"), "missing key licence"),
    (lambda m: m.update(schema="voltrade.dataset_manifest/2"), "schema"),
    (lambda m: m.update(dataset_id="Cables-X"), "dataset_id"),
    (lambda m: m.update(version=m["version"][:-1] + ("0" if m["version"][-1] != "0" else "1")), "content hash"),
    (lambda m: m.update(status="live"), "status"),
    (lambda m: m.update(built_at="last tuesday"), "built_at"),
    (lambda m: m["sources"].append({"name": "late", "as_of": "2020-01-01", "licence": "x"}), "source_date"),
    (lambda m: m["sources"][0].pop("licence"), "source needs"),
    (lambda m: m.update(feature_count=-1), "feature_count"),
    (lambda m: m.update(feature_count=True), "feature_count"),
    (lambda m: m["coverage"].update(total_km="5000"), "coverage"),
    (lambda m: m.update(bytes=m["bytes"] + 1), "bytes"),
    (lambda m: m["artifacts"][0].update(sha256="0" * 64), "content_hash"),
    (lambda m: m.update(status="rejected"), "rejected"),
    (lambda m: m.update(status="published"), "published"),
    (lambda m: m.update(tileset={"sublayers": [{"id": "lines", "feature_count": 120, "by_confidence": {"source": 1}}]}),
     "by_confidence"),
    (lambda m: m.update(tileset={"sublayers": [{"id": "lines", "feature_count": 119, "by_confidence": {"source": 119}}]}),
     "coverage sublayer.lines"),
])
def test_each_shape_fault_is_named(tmp_path, breakit, needle):
    m = _manifest(tmp_path)
    assert dm.validate_manifest(m) == []  # control
    bad = copy.deepcopy(m)
    breakit(bad)
    problems = dm.validate_manifest(bad)
    assert problems and any(needle in p for p in problems), problems


def test_verify_recomputes_bytes_and_hash(tmp_path):
    m = _manifest(tmp_path)
    files = {a: p for a, p in _files(tmp_path)}  # rewrite the same bytes: still the same
    assert dm.verify(m, files) == []
    # one byte changed, same length
    p = files["client/public/t/a.json"]
    with open(p, "wb") as f:
        f.write(b'{"x":2}')
    probs = dm.verify(m, files)
    assert len(probs) == 1 and "sha256 on disk" in probs[0]
    # a missing local file is a problem, never assumed good
    assert any("no local file" in x for x in dm.verify(m, {}))
    os.remove(p)
    assert any("file missing" in x for x in dm.verify(m, files))


def test_count_features_never_assigns_a_confidence(tmp_path):
    feats = [{"geometry": {"type": "Point", "coordinates": [10, 50]}, "properties": {"source": "osm", "confidence": "source"}},
             {"geometry": {"type": "LineString", "coordinates": [[-5, 40], [20, 61]]}, "properties": {"source": "eia"}},
             {"geometry": {"type": "Point", "coordinates": [0, 0]}, "properties": {"source": "osm", "confidence": "approximate"}}]
    c = dm.count_features(feats)
    assert c["feature_count"] == 3
    assert c["by_confidence"] == {"source": 1, "derived": 0, "approximate": 1, "unlabeled": 1}
    assert c["by_source"] == {"eia": 1, "osm": 2}
    assert c["bounds"] == [-5, 0, 20, 61]
    p = tmp_path / "x.geojsonl"
    p.write_text("\n".join(json.dumps(f) for f in feats) + "\n\n")
    assert dm.count_geojsonl(str(p)) == c
    assert dm.count_features([])["bounds"] is None


def test_pmtiles_header_reads_the_committed_pipelines_archive(tmp_path):
    h = dm.pmtiles_header(os.path.join(HERE, "client", "public", "tiles", "pipelines.pmtiles"))
    assert h["minzoom"] == 0 and h["maxzoom"] == 9
    w, s, e, n = h["bounds"]
    assert -180 <= w < e <= 180 and -90 <= s < n <= 90
    p = tmp_path / "x.pmtiles"
    p.write_bytes(b"SQLite format 3\0" + b"\0" * 200)
    with pytest.raises(ValueError):
        dm.pmtiles_header(str(p))


def test_record_appends_every_manifest_and_serves_only_published(tmp_path):
    idx, log = str(tmp_path / "idx.json"), str(tmp_path / "log.jsonl")
    m = _manifest(tmp_path)
    m["guard"].update(verdict="refused", reason="feature_count fell 40%")
    m["status"] = "rejected"
    dm.record(m, idx, log)
    assert dm.load_index(idx)["datasets"] == {}
    ok = _manifest(tmp_path, built_at="2026-12-09T00:00:00Z")
    ok["guard"]["verdict"], ok["status"] = "passed", "published"
    dm.record(ok, idx, log)
    with open(log) as f:
        lines = [json.loads(x) for x in f]
    assert [x["status"] for x in lines] == ["rejected", "published"]
    assert dm.load_index(idx)["datasets"]["cables_x"]["version"] == ok["version"]
    bad = copy.deepcopy(ok)
    bad["bytes"] = 0
    with pytest.raises(ValueError):
        dm.record(bad, idx, log)
    with open(log) as f:
        assert len(f.readlines()) == 2  # an invalid manifest is never recorded


def test_manifest_for_committed_is_idempotent_and_refuses_changed_bytes(tmp_path):
    root = tmp_path / "repo"
    (root / "d").mkdir(parents=True)
    (root / "d" / "x.json").write_bytes(b"[1,2,3]")
    idx, log = str(tmp_path / "idx.json"), str(tmp_path / "log.jsonl")
    kw = dict(built_at="2026-12-07", builder_script="scripts/x_build.py", root=str(root), index_path=idx,
              sources=SOURCES, licence="x", attribution="y", feature_count=3, coverage={})
    m, changed = dm.manifest_for_committed("x", ["d/x.json"], **kw)
    assert changed and m["status"] == "published" and m["guard"]["verdict"] == "first"
    assert m["builder"]["git_sha"] is None  # not a git checkout: unknown, never invented
    dm.record(m, idx, log)
    m2, changed2 = dm.manifest_for_committed("x", ["d/x.json"], **kw)
    assert not changed2 and m2 == m
    # changed bytes go through the shrink guard: one of three features lost is refused, nothing recorded
    (root / "d" / "x.json").write_bytes(b"[1,2]")
    kw.update(feature_count=2, limits={"feature_count": 0.05})
    with pytest.raises(ValueError, match="shrink guard refused.*feature_count fell 33.3%"):
        dm.manifest_for_committed("x", ["d/x.json"], **kw)
    # a real upstream shrink, said in a sentence, publishes and is recorded on the manifest
    m3, changed3 = dm.manifest_for_committed("x", ["d/x.json"], override_reason="upstream retired one record", **kw)
    assert changed3 and m3["guard"]["verdict"] == "overridden" and m3["previous_version"] == m["version"]
    assert m3["guard"]["override_reason"] == "upstream retired one record"
    # growth passes on its own
    (root / "d" / "x.json").write_bytes(b"[1,2,3,4]")
    kw.update(feature_count=4)
    assert dm.manifest_for_committed("x", ["d/x.json"], **kw)[0]["guard"]["verdict"] == "passed"


# ── the shrink guard ─────────────────────────────────────────────────────────
def _pair(prev_n=1000, new_n=1000, prev_cov=None, new_cov=None):
    prev = {"feature_count": prev_n, "coverage": prev_cov if prev_cov is not None else {"total_km": 500.0}}
    new = {"feature_count": new_n, "coverage": new_cov if new_cov is not None else {"total_km": 500.0}}
    return prev, new


LIM = {"feature_count": 0.05, "total_km": 0.05}


def test_guard_control_same_and_growth_pass():
    for prev, new in (_pair(), _pair(new_n=1200, new_cov={"total_km": 900.0, "by_source.new": 4})):
        g = dm.guard(prev, new, LIM)
        assert g["verdict"] == "passed" and g["reason"] is None and all(c["ok"] for c in g["checks"])
    # a brand-new metric is recorded as growth with nothing to compare
    c = {x["metric"]: x for x in dm.guard(*_pair(new_cov={"total_km": 500.0, "by_source.new": 4}), LIM)["checks"]}
    assert c["by_source.new"]["previous"] is None and c["by_source.new"]["ok"]


def test_guard_refuses_a_feature_count_drop_past_the_limit_and_says_by_how_much():
    g = dm.guard(*_pair(new_n=940), LIM)
    assert g["verdict"] == "refused"
    assert g["reason"] == "feature_count fell 6.0% (1,000 -> 940), limit 5%"
    fc = g["checks"][0]
    assert fc == {"metric": "feature_count", "previous": 1000, "new": 940, "drop": 0.06, "limit": 0.05, "ok": False}


def test_guard_boundary_exactly_at_the_limit_passes():
    assert dm.guard(*_pair(new_n=950), LIM)["verdict"] == "passed"
    assert dm.guard(*_pair(new_n=949), LIM)["verdict"] == "refused"


def test_guard_refuses_a_coverage_drop_while_the_total_holds():
    g = dm.guard(*_pair(new_cov={"total_km": 400.0}), LIM)
    assert g["verdict"] == "refused" and g["reason"].startswith("total_km fell 20.0%")


def test_guard_sees_a_sublayer_vanish_even_when_the_total_holds():
    prev, new = _pair(prev_cov={"sublayer.wells": 600, "sublayer.rigs": 400},
                      new_cov={"sublayer.wells": 1000})
    g = dm.guard(prev, new, {"feature_count": 0.05})  # sublayer.* inherits the feature_count limit
    assert g["verdict"] == "refused"
    assert "sublayer.rigs fell 100.0% (400 -> absent), limit 5%" in g["reason"]
    # and a named sublayer limit wins over the inherited one
    assert dm.guard(prev, new, {"feature_count": 0.05, "sublayer.rigs": 1.0})["verdict"] == "passed"


def test_guard_wildcard_and_unjudged_metrics():
    prev, new = _pair(prev_cov={"by_type.fibre": 100, "by_type.power": 100}, new_cov={"by_type.fibre": 50, "by_type.power": 100})
    assert dm.guard(prev, new, {"feature_count": 0.05})["verdict"] == "passed"  # no limit: recorded, not judged
    c = {x["metric"]: x for x in dm.guard(prev, new, {"feature_count": 0.05})["checks"]}
    assert c["by_type.fibre"]["drop"] == 0.5 and c["by_type.fibre"]["limit"] is None and c["by_type.fibre"]["ok"]
    assert dm.guard(prev, new, {"feature_count": 0.05, "*": 0.2})["verdict"] == "refused"


def test_guard_refuses_an_empty_build_whatever_the_override():
    assert dm.guard(None, {"feature_count": 0, "coverage": {}}, LIM)["verdict"] == "refused"
    g = dm.guard(*_pair(new_n=0), LIM, override_reason="the upstream server returned nothing today")
    assert g["verdict"] == "refused" and g["reason"] == "the build has no features" and g["override_reason"] is None


def test_guard_first_build_and_documented_override():
    assert dm.guard(None, {"feature_count": 5, "coverage": {}}, LIM)["verdict"] == "first"
    with pytest.raises(ValueError):
        dm.guard(*_pair(new_n=500), LIM, override_reason="ok")  # an override must say what happened
    g = dm.guard(*_pair(new_n=500), LIM, override_reason="BOEM removed 500 decommissioned structures from its register")
    assert g["verdict"] == "overridden" and g["override_reason"].startswith("BOEM removed")
    assert g["reason"] == "feature_count fell 50.0% (1,000 -> 500), limit 5%"  # the numbers are kept beside the override
    assert dm.guard(*_pair(), LIM, override_reason="nothing actually shrank today")["verdict"] == "passed"


@pytest.mark.parametrize("bad", [{"feature_count": 1.5}, {"feature_count": -0.1}, {"feature_count": "5%"}, {"x": True}])
def test_guard_rejects_malformed_limits(bad):
    with pytest.raises(ValueError):
        dm.guard(*_pair(), bad)


def test_apply_guard_sets_status_and_the_result_validates(tmp_path):
    prev = _manifest(tmp_path)
    cand = _manifest(tmp_path, feature_count=60, previous=prev)
    rej = dm.apply_guard(cand, dm.guard(prev, cand, {"feature_count": 0.05}))
    assert rej["status"] == "rejected" and rej["guard"]["verdict"] == "refused"
    assert dm.validate_manifest(rej) == []
    assert cand["status"] == "candidate" and cand["guard"]["verdict"] is None  # the input is not mutated
    ok = dm.apply_guard(cand, dm.guard(prev, cand, {"feature_count": 0.5}))
    assert ok["status"] == "candidate" and ok["guard"]["verdict"] == "passed" and dm.validate_manifest(ok) == []


def _repo(tmp_path, body=b'{"features":[1,2,3]}'):
    root = tmp_path / "repo"
    (root / "d").mkdir(parents=True, exist_ok=True)
    (root / "d" / "x.json").write_bytes(body)
    return root


def _publish(tmp_path, root, body, n, **kw):
    tmp = tmp_path / "x.json.candidate"
    tmp.write_bytes(body)
    return dm.publish_repo_build("x", [("d/x.json", str(tmp))], built_at="2026-12-08T21:00:00Z",
                                 builder_script="scripts/x_build.py", root=str(root),
                                 index_path=str(tmp_path / "idx.json"), log_path=str(tmp_path / "log.jsonl"),
                                 reject_dir=str(tmp_path / "rejected"), limits={"feature_count": 0.05},
                                 sources=SOURCES, licence="x", attribution="y", feature_count=n, coverage={}, **kw)


def _log(tmp_path):
    with open(tmp_path / "log.jsonl") as f:
        return [json.loads(x) for x in f]


def test_publish_repo_build_publishes_a_passing_build(tmp_path):
    root = _repo(tmp_path)
    first = _publish(tmp_path, root, b'{"features":[1,2,3]}', 3)
    assert first["status"] == "published" and first["guard"]["verdict"] == "first"
    m = _publish(tmp_path, root, b'{"features":[1,2,3,4]}', 4)
    assert m["status"] == "published" and m["guard"]["verdict"] == "passed" and m["previous_version"] == first["version"]
    assert (root / "d" / "x.json").read_bytes() == b'{"features":[1,2,3,4]}'
    assert dm.load_index(str(tmp_path / "idx.json"))["datasets"]["x"]["version"] == m["version"]
    assert not (tmp_path / "x.json.candidate").exists()
    # identical bytes: nothing new is recorded
    assert _publish(tmp_path, root, b'{"features":[1,2,3,4]}', 4) == m and len(_log(tmp_path)) == 2


def test_publish_repo_build_refusal_keeps_the_served_file_and_the_candidate(tmp_path):
    root = _repo(tmp_path)
    first = _publish(tmp_path, root, b'{"features":[1,2,3]}', 3)
    served = (root / "d" / "x.json").read_bytes()
    m = _publish(tmp_path, root, b'{"features":[1]}', 1)
    assert m["status"] == "rejected" and m["guard"]["verdict"] == "refused"
    assert (root / "d" / "x.json").read_bytes() == served  # never published
    kept = os.path.join(m["rejected_candidate_dir"], "x.json.candidate")
    assert open(kept, "rb").read() == b'{"features":[1]}'
    assert json.load(open(os.path.join(m["rejected_candidate_dir"], "manifest.json")))["guard"]["reason"]
    assert [x["status"] for x in _log(tmp_path)] == ["published", "rejected"]
    idx = dm.load_index(str(tmp_path / "idx.json"))
    assert idx["datasets"]["x"]["version"] == first["version"]
    # the last refusal is kept beside the served version, for the freshness table
    assert idx["refused"]["x"] == {"version": m["version"], "built_at": m["built_at"], "reason": m["guard"]["reason"]}
    # the same shrink, with the documented override, publishes and says why
    m2 = _publish(tmp_path, root, b'{"features":[1]}', 1, override_reason="the source withdrew two records")
    assert m2["status"] == "published" and m2["guard"]["verdict"] == "overridden"
    assert (root / "d" / "x.json").read_bytes() == b'{"features":[1]}'
    assert dm.load_index(str(tmp_path / "idx.json"))["refused"] == {}  # a passing build clears it


def test_registry_declares_age_and_cadence_for_every_dataset():
    for d in dm.load_registry()["datasets"]:
        assert "max_age_h" in d and "rebuild_every_h" in d and "builder" in d, d["id"]
        # an unknown is stated with its reason, never left blank
        if d["max_age_h"] is None:
            assert d.get("max_age_note"), f"{d['id']}: not aged needs a max_age_note"
        if d["rebuild_every_h"] is None or d["builder"] is None:
            assert d.get("builder_note"), f"{d['id']}: not scheduled / no builder needs a builder_note"
        if d["builder"] is None:
            assert d["rebuild_every_h"] is None, f"{d['id']}: nothing can rebuild it on a cadence"
        if d["max_age_h"] is not None and d["rebuild_every_h"] is not None:
            assert 0 < d["rebuild_every_h"] < d["max_age_h"], f"{d['id']}: stale must come after the rebuild is due"


# ── the committed datasets ───────────────────────────────────────────────────
def test_every_repo_dataset_has_a_manifest_matching_its_committed_bytes():
    assert dm.check_repo() == []


def test_registry_and_builders_agree():
    reg = dm.load_registry()
    ids = [d["id"] for d in reg["datasets"]]
    assert len(ids) == len(set(ids))
    layers = {l["id"] for l in json.load(open(os.path.join(HERE, "datacore", "layers.json")))["layers"]}
    for d in reg["datasets"]:
        assert dm.ID_RE.match(d["id"]) and d["storage"] in ("repo", "bucket", "r2")
        assert d["layer"] in layers, d
        if d["builder"] is not None:
            assert os.path.exists(os.path.join(HERE, d["builder"])), d
        if d["storage"] == "repo":
            for a in d["artifacts"]:
                assert os.path.exists(os.path.join(HERE, a)), a
            if "manifest" not in d:  # a builder that records its own manifest names its dataset
                mod = _load(os.path.basename(d["builder"])[:-3])
                assert mod.DATASET_ID == d["id"]


def test_served_manifests_are_read_from_the_files_not_typed():
    """Each served manifest's counts equal what the builder's manifest_inputs reads from the committed file."""
    idx = dm.load_index()["datasets"]
    for d in dm.load_registry()["datasets"]:
        if d["storage"] != "repo" or "manifest" in d:
            continue
        mod = _load(os.path.basename(d["builder"])[:-3])
        src = os.path.join(HERE, d["artifacts"][0] if d["id"] != "pipelines" else "client/public/tiles/pipelines.meta.json")
        with open(src) as f:
            inputs = mod.manifest_inputs(json.load(f))
        m = idx[d["id"]]
        assert m["feature_count"] == inputs["feature_count"] > 0
        assert m["coverage"] == dict(sorted(inputs["coverage"].items()))
        assert [s["as_of"] for s in m["sources"]] == [s["as_of"] for s in inputs["sources"]]
        assert m["builder"]["script"] == d["builder"]


def test_every_repo_dataset_declares_shrink_limits_its_manifest_can_be_judged_by():
    idx = dm.load_index()["datasets"]
    for d in dm.load_registry()["datasets"]:
        lim = dm.shrink_limits(d["id"])
        assert 0 < lim["feature_count"] <= 0.25, d["id"]
        if d["storage"] == "repo":
            cov = idx[d["id"]]["coverage"]
            for k in lim:
                assert k in ("feature_count", "*") or k in cov, f"{d['id']}: limit on unknown metric {k}"
            # the served version judged against itself passes: the limits do not refuse a no-change rebuild
            assert dm.guard(idx[d["id"]], idx[d["id"]], lim)["verdict"] == "passed"


@pytest.mark.parametrize("script", ["submarine_cables_build", "offshore_platforms_build", "pipelines_build"])
def test_build_scripts_publish_only_through_the_guard(script):
    """The served file is never opened for writing by a build: candidates go to publish_repo_build."""
    src = open(os.path.join(HERE, "scripts", f"{script}.py")).read()
    assert "dm.publish_repo_build(" in src and "--allow-shrink" in src
    assert not re.search(r"open\(OUT(_META|_TILES)?, \"w\"\)", src)
    assert '"-o", OUT_TILES' not in src


def test_declared_readers_reproduce_every_served_manifest():
    """A row with a `manifest` reader: the served manifest's counts, sources and dates are what the reader gets
    from the committed files now (never typed); a prose date is copied with where it came from."""
    idx = dm.load_index()["datasets"]
    rows = [d for d in dm.load_registry()["datasets"] if d["storage"] == "repo" and "manifest" in d]
    assert len(rows) >= 20
    for d in rows:
        inputs, built_at = dm.inputs_from_decl(d)
        m = idx[d["id"]]
        assert m["feature_count"] == inputs["feature_count"] > 0, d["id"]
        assert m["coverage"] == dict(sorted(inputs["coverage"].items())), d["id"]
        assert [(s["name"], s["as_of"]) for s in m["sources"]] == [(s["name"], s["as_of"]) for s in inputs["sources"]]
        assert m["builder"]["script"] == d["builder"]
        if built_at is None:
            assert m["built_at_from"] == "commit", d["id"]
        else:
            assert m["built_at"] == built_at, d["id"]
        for s in m["sources"]:
            if s.get("as_of_from"):
                assert dm.parse_when(s["as_of"]) is not None


def test_a_shallow_boundary_commit_is_never_claimed_as_the_writer(tmp_path, monkeypatch):
    sha = dm.artifact_commit("client/public/cables/submarine_cables.json")
    if sha is None:
        pytest.skip("not a git checkout")
    monkeypatch.setattr(dm, "_shallow_roots", lambda cwd=dm.ROOT: {sha})
    assert dm.artifact_commit("client/public/cables/submarine_cables.json") is None
    assert dm.artifact_commit("client/public/cables/submarine_cables.json", with_time=True) == (None, None)


def test_reader_expressions(tmp_path):
    docs = [{"a": {"b": [1, 2, 3]}, "n": 7, "c": {"x": [1], "y": [1, 2]}}]
    assert dm.eval_expr("len:a.b", docs, [None]) == 3
    assert dm.eval_expr("value:n", docs, [None]) == 7
    assert dm.eval_expr("sumlen:c.x,c.y", docs, [None]) == 3
    assert dm.eval_expr("@0:value:n", docs, [None]) == 7
    pm = os.path.join(HERE, "client", "public", "tiles", "pipelines.pmtiles")
    assert dm.eval_expr("pmtiles:layer.pipelines", [None], [pm]) == 145793
    assert dm.eval_expr("pmtiles:addressed_tiles", [None], [pm]) > 0
    with pytest.raises(KeyError):
        dm.eval_expr("value:missing", docs, [None])
    with pytest.raises(ValueError):
        dm.eval_expr("guess:n", docs, [None])


def test_the_bundled_ages_view_is_the_index_s_own():
    """datacore/dataset_ages.json (what the server and the browser bundle) is generated from the index, never edited."""
    with open(os.path.join(HERE, "datacore", "dataset_ages.json")) as f:
        assert json.load(f) == json.loads(json.dumps(dm.ages_of(dm.load_index())))
    assert os.path.getsize(os.path.join(HERE, "datacore", "dataset_ages.json")) < 40_000  # the page carries this, not every artifact list


# 2026-12-09: a source with its own age limit (an annual report joined onto a register read fresh)
def test_a_source_with_its_own_limit_does_not_set_the_clock_and_travels_in_the_ages_view(tmp_path):
    fresh = {"id": "osm", "name": "OpenStreetMap", "as_of": "2026-12-07T18:18:46Z", "licence": "ODbL 1.0"}
    annual = {"id": "fcc", "name": "FCC DA 25-1072", "as_of": "2025-12-17", "licence": "public domain",
              "max_age_h": 13140, "max_age_note": "an annual report; the newest edition published"}
    # control: without its own limit the old report IS the oldest source and sets the clock
    plain = {k: v for k, v in annual.items() if not k.startswith("max_age")}
    assert dm.oldest_as_of([fresh, plain]) == "2025-12-17"
    assert dm.oldest_as_of([fresh, annual]) == "2026-12-07T18:18:46Z"
    m = _manifest(tmp_path, sources=[fresh, annual])
    assert m["source_date"] == "2026-12-07T18:18:46Z"
    assert dm.validate_manifest(m) == []
    assert dm.source_limits_of(m) == [{"id": "fcc", "as_of": "2025-12-17", "max_age_h": 13140}]
    ages = dm.ages_of({"datasets": {"cables_x": m}})
    assert ages["datasets"]["cables_x"]["source_limits"] == [{"id": "fcc", "as_of": "2025-12-17", "max_age_h": 13140}]
    # a manifest with no such source has no source_limits key at all
    assert "source_limits" not in dm.ages_of({"datasets": {"cables_x": _manifest(tmp_path, sources=[fresh])}})["datasets"]["cables_x"]


@pytest.mark.parametrize("breakit,needle", [
    (lambda s: s.update(max_age_h=0), "max_age_h must be a positive number"),
    (lambda s: s.update(max_age_h="13140"), "max_age_h must be a positive number"),
    (lambda s: s.pop("max_age_note"), "needs a max_age_note"),
    (lambda s: s.update(max_age_note="  "), "needs a max_age_note"),
    (lambda s: s.update(as_of=None), "needs a stated as_of"),
])
def test_a_source_limit_that_cannot_be_judged_is_refused(tmp_path, breakit, needle):
    fresh = {"id": "osm", "name": "OpenStreetMap", "as_of": "2026-12-07", "licence": "ODbL 1.0"}
    annual = {"id": "fcc", "name": "FCC DA 25-1072", "as_of": "2025-12-17", "licence": "public domain",
              "max_age_h": 13140, "max_age_note": "an annual report"}
    m = _manifest(tmp_path, sources=[fresh, annual])
    breakit(m["sources"][1])
    m["source_date"] = dm.oldest_as_of(m["sources"])
    problems = dm.validate_manifest(m)
    assert any(needle in p for p in problems), problems
