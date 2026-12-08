"""test_grid_archive_manifest.py: manifests for the power-grid archives that live only in the R2 bucket
(scripts/grid_archive_manifest.py). No network: header/metadata parsing on a committed PMTiles archive,
the archive list datamap.tsx asks for against the registry, and header-verified vs hashed manifests."""
import copy
import importlib.util
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
_spec = importlib.util.spec_from_file_location("grid_archive_manifest", os.path.join(HERE, "scripts", "grid_archive_manifest.py"))
gm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gm)
dm = gm.dm
PIPES = os.path.join(HERE, "client", "public", "tiles", "pipelines.pmtiles")


def test_header_and_metadata_parse_a_real_archive():
    with open(PIPES, "rb") as f:
        h = f.read(127)
        hdr = gm.parse_header(h)
        f.seek(hdr["metadata_offset"])
        meta = gm.parse_metadata(f.read(hdr["metadata_length"]), hdr["internal_compression"])
    assert hdr["minzoom"] == 0 and hdr["maxzoom"] == 9 and hdr["addressed_tiles"] > 0
    assert gm.layer_counts(meta) == {"pipelines": 145793}  # the archive's own tilestats, as the meta.json says
    with pytest.raises(ValueError):
        gm.parse_header(b"SQLite format 3\0" + b"\0" * 120)


def test_every_archive_datamap_asks_for_is_declared():
    """A new state or country toggle must arrive with its registry artifact, or this fails."""
    by_region = gm.archives_by_region()
    assert sum(len(v) for v in by_region.values()) >= 171
    reg = {d["id"]: d for d in dm.load_registry()["datasets"] if d["storage"] == "bucket"}
    assert set(reg) == set(by_region)
    for ds, files in by_region.items():
        assert sorted(reg[ds]["artifacts"]) == sorted(files), ds
    # no archive is claimed by two datasets
    allf = [f for v in by_region.values() for f in v]
    assert len(allf) == len(set(allf))


def _probes(files, n=100):
    return {f: {"file": f, "bytes": 1000 + i, "etag": f"{i:032x}", "last_modified": f"2026-07-31T18:{i % 60:02d}:00Z",
                "minzoom": 0, "maxzoom": 9, "bounds": [-1, -1, 1, 1], "addressed_tiles": 10, "layers": {"power": n + i},
                "generator": "tippecanoe v2.49.0"} for i, f in enumerate(files)}


DECL = {"id": "powergrid_xx", "artifacts": ["power_a.pmtiles", "power_b.pmtiles"], "builder": "scripts/build_power_tiles.sh",
        "manifest": {"licence": "ODbL 1.0", "attribution": "© OpenStreetMap contributors",
                     "sources": [{"name": "OpenStreetMap", "as_of": None, "licence": "ODbL 1.0"}]}}


def test_header_verified_manifest_is_valid_and_says_so():
    m = gm.grid_manifest(DECL, _probes(DECL["artifacts"]))
    assert m["verification"] == "header"
    assert [a["sha256"] for a in m["artifacts"]] == [None, None] and all(a["etag"] for a in m["artifacts"])
    assert m["feature_count"] == 100 + 101 and m["coverage"] == {"archive.power_a": 100, "archive.power_b": 101}
    assert m["built_at"] == "2026-07-31T18:01:00Z" and "upload" in m["built_at_from"]
    assert m["source_date"] is None  # the OSM extract date is not in the archive: never guessed
    assert m["builder"]["git_sha"] is None
    m["guard"]["verdict"] = "first"
    assert dm.validate_manifest(m) == []
    # control: sha256 null WITHOUT an etag is refused
    bad = copy.deepcopy(m)
    bad["artifacts"][0]["etag"] = None
    bad["content_hash"] = dm.content_hash(bad["artifacts"])
    assert any("header-verified" in p for p in dm.validate_manifest(bad))


def test_hashing_completes_the_manifest_and_the_guard_passes_it():
    pr = _probes(DECL["artifacts"])
    head = gm.grid_manifest(DECL, pr)
    head["guard"]["verdict"], head["status"] = "first", "published"
    half = gm.grid_manifest(DECL, pr, head, {"power_a.pmtiles": "a" * 64})
    assert half["verification"] == "header" and half["content_hash"] != head["content_hash"]
    full = gm.grid_manifest(DECL, pr, head, {"power_a.pmtiles": "a" * 64, "power_b.pmtiles": "b" * 64})
    assert full["verification"] == "sha256" and full["previous_version"] == head["version"]
    assert dm.guard(head, full, {"feature_count": 0.05})["verdict"] == "passed"
    # a vanished archive is a 100% drop of its own coverage key: refused while the total holds within 5%
    pr2 = _probes(DECL["artifacts"] + ["power_c.pmtiles"], n=10_000)
    big = gm.grid_manifest({**DECL, "artifacts": DECL["artifacts"] + ["power_c.pmtiles"]}, pr2)
    lost = gm.grid_manifest({**DECL, "artifacts": DECL["artifacts"]}, pr2)
    g = dm.guard(big, lost, {"feature_count": 0.5, "*": 0.10})
    assert g["verdict"] == "refused" and "archive.power_c fell 100.0%" in g["reason"]


def test_served_bucket_manifests_are_valid_and_add_up():
    idx = dm.load_index()["datasets"]
    for d in dm.load_registry()["datasets"]:
        if d["storage"] != "bucket":
            continue
        m = idx[d["id"]]
        assert dm.validate_manifest(m) == [], d["id"]
        assert m["status"] == "published" and m["verification"] in ("header", "sha256")
        assert sorted(a["path"] for a in m["artifacts"]) == sorted(gm.BUCKET_PREFIX + f for f in d["artifacts"])
        # the total is the archives' own tilestats, summed — read, never typed
        assert m["feature_count"] == sum(sum(v["layers"].values()) for v in m["archives"].values()) > 0
        if m["verification"] == "sha256":
            assert all(dm.SHA_RE.match(a["sha256"]) for a in m["artifacts"])
