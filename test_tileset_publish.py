"""test_tileset_publish.py: putting a baked tileset into the bucket (scripts/tileset_publish.py).
No network: a bucket held in a dict. The archive is one committed in the repo."""
import importlib.util
import io
import json
import os
import shutil
import urllib.error

import pytest

HERE = os.path.dirname(__file__)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tp = _load("tileset_publish")
tb = _load("tileset_bake")
dm = tp.dm
COMMITTED = os.path.join(HERE, "client", "public", "tiles", "seafloor_tid_mariana.pmtiles")
GIT = ("a" * 40, False)


class FakeBucket:
    """One dict is the bucket: the reader and the writer look at the same objects."""

    def __init__(self):
        self.objects, self.puts, self.fail_upload, self.unreadable = {}, [], False, False

    # reader side
    def get(self, key):
        if self.unreadable:
            raise tp.PublishError(f"the bucket answered 503 for {key}; not treated as 'never published'")
        return self.objects.get(key)

    # writer side
    def size(self, key):
        return len(self.objects[key]) if key in self.objects else None

    def put_file(self, key, path, content_type, cache):
        self.puts.append(key)
        with open(path, "rb") as fh:
            data = fh.read()
        self.objects[key] = data[:-1] if self.fail_upload else data

    def put_bytes(self, key, data, content_type, cache):
        self.puts.append(key)
        self.objects[key] = data


def make_bake(d, built_at, wells=1000, fields_n=10, tweak=b""):
    """A bake result beside a real archive (the committed one, plus optional bytes so two builds differ)."""
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, "x.pmtiles")
    shutil.copyfile(COMMITTED, tmp)
    if tweak:
        with open(tmp, "ab") as fh:
            fh.write(tweak)
    sha = tb.sha256_file(tmp)
    version = tb.version_for(built_at, sha)
    name = tb.archive_file_name("wells", version)
    os.replace(tmp, os.path.join(d, name))
    subs = [{"id": "wells", "geometry": "point", "feature_count": wells, "fields": {}, "by_confidence": {"source": wells, "derived": 0, "approximate": 0},
             "by_source": {"boem": wells}, "zoom_table": [], "max_age_h": 720, "shrink": {"feature_count": 0.05}}]
    if fields_n:
        subs.append({"id": "fields", "geometry": "polygon", "feature_count": fields_n, "fields": {},
                     "by_confidence": {"source": fields_n, "derived": 0, "approximate": 0}, "by_source": {"boem": fields_n}, "zoom_table": []})
    bake = {"contract": 1, "id": "wells", "version": version, "file": name, "built_at": built_at, "bytes": os.path.getsize(os.path.join(d, name)),
            "sha256": sha, "bounds": [-98, 25, -88, 31], "minzoom": 0, "maxzoom": 8, "attribution": "US BOEM", "builder": "scripts/wells_build.py",
            "sources": [{"id": "boem", "name": "US BOEM", "licence": "public domain", "as_of": "2026-12-01", "commercial_use": True,
                         "share_alike": False, "feature_count": wells + fields_n}],
            "sublayers": subs, "validated_features": wells + fields_n, "rejected_features": 0}
    path = os.path.join(d, name.replace(".pmtiles", ".bake.json"))
    with open(path, "w") as fh:
        json.dump(bake, fh)
    return path, bake


def test_the_bake_and_the_manifest_library_agree_on_version_and_file_name():
    sha = "87353fb2" + "0" * 56
    v = tb.version_for("2026-12-08T20:14:00Z", sha)
    assert tb.archive_file_name("wells", v) == dm.archive_file_name("wells", v) == "wells_20261208t201400z_87353fb2.pmtiles"
    assert dm.VERSION_RE.match(v)


def test_first_publication_uploads_the_archive_and_only_then_writes_the_pointer(tmp_path):
    b = FakeBucket()
    path, bake = make_bake(str(tmp_path), "2026-12-08T20:14:00Z")
    m, archive, previous = tp.plan(path, b, git=GIT)
    assert previous is None and m["status"] == "candidate" and m["guard"]["verdict"] == "first"
    assert m["version"] == bake["version"] and m["tileset"]["file"] == bake["file"]
    assert m["coverage"] == {"by_source.boem": 1010, "sublayer.fields": 10, "sublayer.wells": 1000}
    assert m["artifacts"][0]["path"] == f"r2:voltrade-tiles/tiles/{bake['file']}"
    assert b.objects == {}, "planning writes nothing"
    done = tp.publish(m, archive, previous, b, b)
    assert b.puts == [f"tiles/{bake['file']}", "tiles/wells.current.json"], "archive first, pointer last, no 'previous' on a first publication"
    served = json.loads(b.objects["tiles/wells.current.json"])
    assert served["status"] == "published" and served["version"] == bake["version"] == done["version"]
    assert dm.validate_manifest(served) == []
    assert len(b.objects[f"tiles/{bake['file']}"]) == bake["bytes"]


def test_a_shrunken_rebuild_is_refused_nothing_is_uploaded_and_the_served_version_stays(tmp_path, capsys):
    b = FakeBucket()
    p1, bake1 = make_bake(str(tmp_path / "v1"), "2026-12-08T20:14:00Z")
    tp.publish(*tp.plan(p1, b, git=GIT), b, b)
    before = dict(b.objects)
    # the next build lost 10% of the wells (limit 5%)
    p2, bake2 = make_bake(str(tmp_path / "v2"), "2026-12-09T20:14:00Z", wells=900, tweak=b"2")
    m, archive, previous = tp.plan(p2, b, git=GIT)
    assert previous["version"] == bake1["version"]
    assert m["status"] == "rejected" and m["guard"]["verdict"] == "refused"
    assert "sublayer.wells fell 10.0% (1,000 -> 900), limit 5%" in m["guard"]["reason"]
    with pytest.raises(tp.PublishError, match="status rejected is not published"):
        tp.publish(m, archive, previous, b, b)
    assert b.objects == before
    # a sublayer that vanished is a 100% fall of that sublayer, caught even though the total barely moved
    p3, _ = make_bake(str(tmp_path / "v3"), "2026-12-09T21:00:00Z", wells=1005, fields_n=0, tweak=b"3")
    m3, _, _ = tp.plan(p3, b, git=GIT)
    assert m3["status"] == "rejected" and "sublayer.fields fell 100.0%" in m3["guard"]["reason"]
    # the documented override for a real upstream shrink publishes, keeps the replaced pointer, and records the reason
    m4, archive4, prev4 = tp.plan(p2, b, override_reason="BOEM removed 100 duplicate borehole records on 2026-12-09", git=GIT)
    assert m4["status"] == "candidate" and m4["guard"]["verdict"] == "overridden"
    tp.publish(m4, archive4, prev4, b, b)
    assert json.loads(b.objects["tiles/wells.previous.json"])["version"] == bake1["version"]
    served = json.loads(b.objects["tiles/wells.current.json"])
    assert served["version"] == bake2["version"] and served["guard"]["override_reason"].startswith("BOEM removed")
    assert f"tiles/{bake1['file']}" in b.objects, "the replaced archive stays in the bucket: it is the rollback"


def test_the_cli_refuses_a_shrunken_build_and_keeps_the_rejected_manifest(tmp_path, monkeypatch, capsys):
    b = FakeBucket()
    p1, _ = make_bake(str(tmp_path / "v1"), "2026-12-08T20:14:00Z")
    tp.publish(*tp.plan(p1, b, git=GIT), b, b)
    p2, bake2 = make_bake(str(tmp_path / "v2"), "2026-12-09T20:14:00Z", wells=900, tweak=b"2")
    monkeypatch.setattr(tp, "PublicReader", lambda base: b)
    assert tp.main([p2, "--apply"], env={}) == 1
    err = capsys.readouterr().err
    assert "REFUSED by the shrink guard; nothing uploaded; the served version is unchanged" in err
    kept = json.load(open(str(tmp_path / "v2" / bake2["file"].replace(".pmtiles", ".rejected.json"))))
    assert kept["status"] == "rejected"
    # a dry run of a good build writes nothing and says so
    p3, _ = make_bake(str(tmp_path / "v3"), "2026-12-10T20:14:00Z", wells=1001, tweak=b"3")
    n = len(b.puts)
    assert tp.main([p3], env={}) == 0
    assert "dry run: nothing written" in capsys.readouterr().out and len(b.puts) == n
    # --apply without the bucket's keys is refused before anything is touched
    assert tp.main([p3, "--apply"], env={}) == 1
    assert "missing environment variable(s) R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY" in capsys.readouterr().err
    assert len(b.puts) == n


def test_refusals_before_anything_is_written(tmp_path):
    b = FakeBucket()
    path, bake = make_bake(str(tmp_path / "a"), "2026-12-08T20:14:00Z")
    # the archive is not the bytes the bake hashed
    with open(os.path.join(str(tmp_path / "a"), bake["file"]), "ab") as fh:
        fh.write(b"x")
    with pytest.raises(tp.PublishError, match="not the bytes the bake recorded"):
        tp.plan(path, b, git=GIT)
    path, bake = make_bake(str(tmp_path / "b"), "2026-12-08T20:14:00Z")
    # a pointer that cannot be read is not "never published": the guard would run with no baseline
    b.unreadable = True
    with pytest.raises(tp.PublishError, match="not treated as 'never published'"):
        tp.plan(path, b, git=GIT)
    b.unreadable = False
    for bad, words in ((b"<html>", "is not JSON"), (json.dumps({"dataset_id": "rigs", "status": "published"}).encode(), "not a published manifest of it"),
                       (json.dumps({"dataset_id": "wells", "status": "rejected"}).encode(), "not a published manifest of it")):
        b.objects["tiles/wells.current.json"] = bad
        with pytest.raises(tp.PublishError, match=words):
            tp.plan(path, b, git=GIT)
    del b.objects["tiles/wells.current.json"]
    tp.publish(*tp.plan(path, b, git=GIT), b, b)
    with pytest.raises(tp.PublishError, match="is already the served version"):
        tp.plan(path, b, git=GIT)


def test_an_upload_that_did_not_land_whole_leaves_the_pointer_alone_and_an_identical_archive_is_not_sent_twice(tmp_path):
    b = FakeBucket()
    p1, bake1 = make_bake(str(tmp_path / "v1"), "2026-12-08T20:14:00Z")
    b.fail_upload = True
    with pytest.raises(tp.PublishError, match="the pointer was NOT changed"):
        tp.publish(*tp.plan(p1, b, git=GIT), b, b)
    assert "tiles/wells.current.json" not in b.objects
    # the retry sends it again (the short object is not the right size), then flips
    b.fail_upload = False
    tp.publish(*tp.plan(p1, b, git=GIT), b, b)
    assert b.puts.count(f"tiles/{bake1['file']}") == 2 and "tiles/wells.current.json" in b.objects
    # bytes already in the bucket are not uploaded again
    del b.objects["tiles/wells.current.json"]
    b.puts.clear()
    tp.publish(*tp.plan(p1, b, git=GIT), b, b)
    assert b.puts == ["tiles/wells.current.json"]


def test_rollback_serves_the_previous_version_and_keeps_the_one_rolled_away_from(tmp_path):
    b = FakeBucket()
    with pytest.raises(tp.PublishError, match="no previous version"):
        tp.rollback("wells", b, b)
    p1, bake1 = make_bake(str(tmp_path / "v1"), "2026-12-08T20:14:00Z")
    p2, bake2 = make_bake(str(tmp_path / "v2"), "2026-12-09T20:14:00Z", wells=1010, tweak=b"2")
    tp.publish(*tp.plan(p1, b, git=GIT), b, b)
    tp.publish(*tp.plan(p2, b, git=GIT), b, b)
    assert tp.rollback("wells", b, b)["version"] == bake1["version"]
    assert json.loads(b.objects["tiles/wells.current.json"])["version"] == bake1["version"]
    assert json.loads(b.objects["tiles/wells.previous.json"])["version"] == bake2["version"]
    # an archive that is gone cannot be rolled back to
    tp.rollback("wells", b, b)
    del b.objects[f"tiles/{bake1['file']}"]
    with pytest.raises(tp.PublishError, match="no longer in the bucket"):
        tp.rollback("wells", b, b)


def test_public_reader_a_404_is_never_published_anything_else_is_an_error_and_it_names_itself():
    seen = []

    def opener(status, body=b"{}"):
        def f(req, timeout):
            seen.append((req.full_url, req.get_header("User-agent")))
            if status != 200:
                raise urllib.error.HTTPError(req.full_url, status, "x", {}, io.BytesIO(b""))
            return io.BytesIO(body)
        return f

    assert tp.PublicReader("https://pub.example/", opener(200, b"abc")).get("tiles/a.json") == b"abc"
    assert seen[-1] == ("https://pub.example/tiles/a.json", tp.USER_AGENT), "the bucket's public address refuses urllib's default agent"
    assert tp.PublicReader("https://pub.example", opener(404)).get("tiles/a.json") is None
    for status in (403, 500, 503):
        with pytest.raises(tp.PublishError, match=f"answered {status}"):
            tp.PublicReader("https://pub.example", opener(status)).get("tiles/a.json")

    def down(req, timeout):
        raise urllib.error.URLError("no route")
    with pytest.raises(tp.PublishError, match="could not be reached"):
        tp.PublicReader("https://pub.example", down).get("tiles/a.json")
