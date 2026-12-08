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


def test_unknown_optional_keys_and_tileset_key_are_kept(tmp_path):
    ts = {"contract": 1, "file": "x.pmtiles", "sublayers": [
        {"id": "lines", "feature_count": 120, "by_confidence": {"source": 100, "derived": 0, "approximate": 20}}]}
    m = _manifest(tmp_path, tileset=ts, served_from="r2")
    assert m["tileset"] == ts and m["served_from"] == "r2"
    assert dm.validate_manifest(m) == []
    with pytest.raises(ValueError):
        _manifest(tmp_path, version="x")  # an extra key may never overwrite a schema key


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
    (root / "d" / "x.json").write_bytes(b"[1,2]")
    with pytest.raises(ValueError, match="shrink guard"):
        dm.manifest_for_committed("x", ["d/x.json"], **kw)


# ── the committed datasets ───────────────────────────────────────────────────
def test_every_repo_dataset_has_a_manifest_matching_its_committed_bytes():
    assert dm.check_repo() == []


def test_registry_and_builders_agree():
    reg = dm.load_registry()
    ids = [d["id"] for d in reg["datasets"]]
    assert len(ids) == len(set(ids))
    layers = {l["id"] for l in json.load(open(os.path.join(HERE, "datacore", "layers.json")))["layers"]}
    for d in reg["datasets"]:
        assert dm.ID_RE.match(d["id"]) and d["storage"] in ("repo", "r2")
        assert d["layer"] in layers, d
        assert os.path.exists(os.path.join(HERE, d["builder"])), d
        if d["storage"] == "repo":
            for a in d["artifacts"]:
                assert os.path.exists(os.path.join(HERE, a)), a
            mod = _load(os.path.basename(d["builder"])[:-3])
            assert mod.DATASET_ID == d["id"]


def test_served_manifests_are_read_from_the_files_not_typed():
    """Each served manifest's counts equal what the builder's manifest_inputs reads from the committed file."""
    idx = dm.load_index()["datasets"]
    for d in dm.load_registry()["datasets"]:
        if d["storage"] != "repo":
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
