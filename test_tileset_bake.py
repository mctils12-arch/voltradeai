"""test_tileset_bake.py: the one bake for baked map layers (scripts/tileset_bake.py).
No network and no tippecanoe: the spec and feature checks, the house flags, the PMTiles
reader against an archive committed in the repo, and the size rule."""
import importlib.util
import json
import os
import shutil

import pytest

HERE = os.path.dirname(__file__)
_spec = importlib.util.spec_from_file_location("tileset_bake", os.path.join(HERE, "scripts", "tileset_bake.py"))
tb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tb)

COMMITTED = os.path.join(HERE, "client", "public", "tiles", "seafloor_tid_mariana.pmtiles")


def spec():
    return {
        "contract": 1, "id": "wells", "title": "Wells", "builder": "scripts/wells_build.py", "attribution": "A; B",
        "sources": [
            {"id": "a", "name": "A", "licence": "public domain", "as_of": "2026-12-01", "commercial_use": True, "share_alike": False},
            {"id": "b", "name": "B", "licence": "ODbL 1.0", "as_of": "2026-12-02", "commercial_use": True, "share_alike": True},
        ],
        "sublayers": [{
            "id": "wells", "geometry": "point", "minzoom": 0, "maxzoom": 8,
            "fields": {"status": {"type": "string", "enum": ["operating", "abandoned", "unknown"], "required": True},
                       "depth_m": {"type": "number"}, "offshore": {"type": "boolean"}},
            "lod": [{"minzoom": 0, "rule": "status operating"}, {"minzoom": 6, "rule": "all"}],
            "max_age_h": 1080,
        }],
    }


def feat(i=1, **props):
    p = {"source": "a", "confidence": "source", "zg": 0, "status": "operating"}
    p.update(props)
    return {"type": "Feature", "id": i, "properties": {k: v for k, v in p.items() if v is not ...},
            "geometry": {"type": "Point", "coordinates": [-95.0, 29.0]}}


def test_a_good_spec_passes():
    assert tb.check_spec(spec())["id"] == "wells"


@pytest.mark.parametrize("change,words", [
    (lambda s: s.update(contract=2), "contract must be 1"),
    (lambda s: s.update(id="Wells-1"), "id must match"),
    (lambda s: s.update(attribution=" "), "attribution is required"),
    (lambda s: s["sources"][0].update(commercial_use=False), "commercial_use must be true"),
    (lambda s: s["sources"][0].pop("commercial_use"), "commercial_use must be true"),      # unknown is not allowed either
    (lambda s: s["sources"][0].pop("licence"), "licence is required"),
    (lambda s: s["sources"][1].update(id="a"), "is repeated"),
    (lambda s: s["sources"][0].pop("share_alike"), "share_alike must be true or false"),
    (lambda s: s["sublayers"][0].update(geometry="circle"), "geometry must be one of"),
    (lambda s: s["sublayers"][0].update(maxzoom=16), "minzoom and maxzoom"),
    (lambda s: s["sublayers"][0].update(lod=[]), "lod must say what is in at each zoom"),
    (lambda s: s["sublayers"][0]["fields"].update(source={"type": "string"}), "is set by the contract"),
    (lambda s: s["sublayers"][0]["fields"].update(x={"type": "date"}), "type must be one of"),
    (lambda s: s.update(sublayers=[]), "sublayers must be a non-empty list"),
])
def test_a_spec_that_breaks_the_contract_is_refused(change, words):
    s = spec()
    change(s)
    with pytest.raises(tb.BakeError, match=words):
        tb.check_spec(s)


@pytest.mark.parametrize("f,words", [
    (feat(i=-1), "id must be an integer"),
    (feat(i=2 ** 53), "id must be an integer"),
    (feat(i="w1"), "id must be an integer"),
    (feat(i=True), "id must be an integer"),
    (feat(source="c"), "is not a source id"),
    (feat(source=...), "is not a source id"),
    (feat(confidence="guess"), "confidence must be one of"),
    (feat(confidence=...), "confidence must be one of"),
    (feat(zg=9), "zg must be an integer zoom"),
    (feat(zg=...), "zg must be an integer zoom"),
    (feat(zg=1.5), "zg must be an integer zoom"),
    (feat(operator="X"), "operator is not a declared field"),
    (feat(status="maybe"), "is not in its enum"),
    (feat(status=...), "status is required"),
    (feat(depth_m="deep"), "depth_m must be a number"),
    (feat(depth_m=True), "depth_m must be a number"),
    (feat(offshore=1), "offshore must be a boolean"),
    (feat(depth_m=None), "an unknown value must be absent"),
    (feat(status=""), "an unknown value must be absent"),
    ({**feat(), "tippecanoe": {"minzoom": 3}}, "drop-by-rate"),
    ({**feat(), "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]}}, "geometry must be Point or MultiPoint"),
    ({**feat(), "geometry": {"type": "Point", "coordinates": []}}, "no coordinates"),
])
def test_a_feature_that_breaks_the_contract_is_named(f, words):
    sub = spec()["sublayers"][0]
    errs = tb.check_feature(f, sub, {"a", "b"})
    assert any(words in e for e in errs), errs


def test_a_good_feature_has_no_errors():
    sub = spec()["sublayers"][0]
    assert tb.check_feature(feat(depth_m=1200.5, offshore=True), sub, {"a", "b"}) == []


def write_inputs(d, s, feats):
    with open(os.path.join(d, "spec.json"), "w") as fh:
        json.dump(s, fh)
    with open(os.path.join(d, "wells.geojsonl"), "w") as fh:
        for f in feats:
            fh.write(json.dumps(f) + "\n")
    return os.path.join(d, "spec.json")


def fake_tippecanoe(calls):
    """Stands in for tippecanoe: records its arguments and writes a real (committed) archive as the output."""
    def run(args, check):
        calls.append(args)
        shutil.copyfile(COMMITTED, args[args.index("-o") + 1])
    return run


def test_one_bad_feature_refuses_the_whole_bake_and_tippecanoe_never_runs(tmp_path):
    feats = [feat(1), feat(2, source="b", zg=6, status="abandoned"), feat(3, confidence="guess"), feat(2)]
    calls = []
    with pytest.raises(tb.BakeError) as e:
        tb.bake(write_inputs(str(tmp_path), spec(), feats), run=fake_tippecanoe(calls))
    msg = str(e.value)
    assert "2 of 4 features break the contract" in msg
    assert "line 3: properties.confidence" in msg and "line 4: id 2 is repeated" in msg
    assert calls == []


def test_an_empty_sublayer_or_an_unused_source_is_refused(tmp_path):
    with pytest.raises(tb.BakeError, match="no features"):
        tb.bake(write_inputs(str(tmp_path), spec(), []), run=fake_tippecanoe([]))
    with pytest.raises(tb.BakeError, match=r"used by no feature: \['b'\]"):
        tb.bake(write_inputs(str(tmp_path), spec(), [feat(1)]), run=fake_tippecanoe([]))


def test_the_bake_writes_the_facts_and_names_the_archive_by_its_content(tmp_path):
    feats = [feat(1), feat(2, source="b", zg=6, status="abandoned", confidence="approximate"), feat(3, zg=6, status="unknown")]
    calls = []
    r = tb.bake(write_inputs(str(tmp_path), spec(), feats), built_at="2026-12-08T20:14:00Z", run=fake_tippecanoe(calls))
    sha = tb.sha256_file(COMMITTED)
    assert r["version"] == f"20261208T201400Z-{sha[:8]}"
    assert r["file"] == f"wells_20261208t201400z_{sha[:8]}.pmtiles"
    # the /tiles-r2/ proxy passes only this alphabet
    assert __import__("re").match(r"^[a-z0-9_]+\.pmtiles$", r["file"])
    assert os.path.getsize(tmp_path / r["file"]) == r["bytes"] == os.path.getsize(COMMITTED)
    assert not (tmp_path / "wells.baking.pmtiles").exists()
    sub = r["sublayers"][0]
    assert sub["feature_count"] == 3 and r["validated_features"] == 3 and r["rejected_features"] == 0
    assert sub["by_confidence"] == {"source": 2, "derived": 0, "approximate": 1}
    assert sub["by_source"] == {"a": 2, "b": 1}
    assert [s["feature_count"] for s in r["sources"]] == [2, 1]
    assert sub["max_age_h"] == 1080
    # features per zoom follow the zoom gates: 1 below z6, all 3 from z6
    assert [row["features"] for row in sub["zoom_table"]] == [1, 1, 1, 1, 1, 1, 3, 3, 3]
    assert json.load(open(tmp_path / r["file"].replace(".pmtiles", ".bake.json")))["sha256"] == sha
    # the house flags: nothing thinned silently, zoom gates applied, full precision at the deepest zoom
    args = calls[0]
    for flag in ("-r1", "--no-feature-limit", "--no-tile-size-limit", "-pS", "-Z0", "-z8"):
        assert flag in args
    for banned in ("--drop-densest-as-needed", "--drop-fraction-as-needed", "--coalesce-densest-as-needed"):
        assert banned not in args
    gate = json.loads(args[args.index("-j") + 1])["wells"]
    assert gate[0] == "any" and ["all", ["==", "zg", 6], [">=", "$zoom", 6]] in gate and len(gate) == 10


def test_the_pmtiles_reader_agrees_with_a_committed_archive():
    a = tb.read_pmtiles(COMMITTED)
    assert 0 <= a["minzoom"] <= a["maxzoom"] <= 15
    w, s, e, n = a["bounds"]
    assert -180 <= w < e <= 180 and -90 <= s < n <= 90
    assert sorted(a["zooms"]) == list(range(a["minzoom"], a["maxzoom"] + 1)), "every zoom of the header has tiles"
    size = os.path.getsize(COMMITTED)
    for row in a["zooms"].values():
        assert row["tiles"] >= 1 and 0 < row["max_tile_bytes"] < size
    # tile ids: z0 is id 0, z1 is 1..4, z2 is 5..20
    assert [tb._zoom_of(i) for i in (0, 1, 4, 5, 20, 21)] == [0, 1, 1, 2, 2, 3]
    with pytest.raises(tb.BakeError, match="not a PMTiles v3 archive"):
        tb.read_pmtiles(os.path.join(HERE, "scripts", "tileset_bake.py"))


def test_the_size_rule_fails_the_bake_and_says_to_change_the_lod():
    s = spec()
    facts = {"wells": {"by_zoom_gate": {0: 250_000, 6: 10}}}
    archive = {"zooms": {z: {"tiles": 1, "max_tile_bytes": 600_000 if z == 3 else 1000} for z in range(9)}}
    with pytest.raises(tb.BakeError) as e:
        tb.check_sizes(s, facts, archive)
    msg = str(e.value)
    assert "change the lod, not the limit" in msg
    assert "z3: a tile is 600,000 bytes (limit 500,000)" in msg
    assert "z0: 250,000 features in the one tile (limit 200,000)" in msg
    ok = tb.check_sizes(s, {"wells": {"by_zoom_gate": {0: 5}}}, {"zooms": {0: {"tiles": 1, "max_tile_bytes": 499_999}}})
    assert ok["wells"][0] == {"z": 0, "tiles": 1, "max_tile_bytes": 499_999, "features": 5}
    assert ok["wells"][8]["tiles"] == 0


def test_version_and_file_name_are_the_manifest_library_s_one_implementation():
    import sys
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    import dataset_manifest as dm
    sha = "87353fb2" + "0" * 56
    v = tb.version_for("2026-12-08T20:14:00Z", sha)
    assert v == "20261208T201400Z-87353fb2" == dm.make_version("2026-12-08T20:14:00Z", sha)
    assert dm.VERSION_RE.match(v)
    assert tb.archive_file_name("wells", v) == dm.archive_file_name("wells", v) == "wells_20261208t201400z_87353fb2.pmtiles"
    with pytest.raises(ValueError):
        tb.version_for("yesterday", sha)


def test_cli_prints_refusal_and_returns_1(tmp_path, capsys):
    p = write_inputs(str(tmp_path), {**spec(), "contract": 3}, [feat(1)])
    assert tb.main([p]) == 1
    assert "BAKE REFUSED: spec: contract must be 1" in capsys.readouterr().err
