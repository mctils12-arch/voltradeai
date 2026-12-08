#!/usr/bin/env python3
"""Merge one fixture bake into the harness's tilesets.json (the /api/data/tilesets answer).

usage: python3 scripts/fixtures/tiles/make_fixture.py <dir>/<id>_<version>.bake.json

The manifest is built by scripts/dataset_manifest.py's build_manifest from the bake's own record
(sources, sublayers, bounds, zooms) and the archive's bytes. It is a real manifest, not hand-typed.
It is marked "published", because the harness plays the server answering for a published version.
The archive is copied next to this script under the bake's own content-named file name. Other
tilesets already in tilesets.json are kept, so each layer's branch adds only its own entry.
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SCRIPTS)
import dataset_manifest as dm  # noqa: E402

TILESETS = os.path.join(HERE, "tilesets.json")
READ_AT = 1796760000000          # a fixed read time, so the file is stable across runs


def manifest_from_bake(bake_path):
    bake = json.load(open(bake_path))
    archive = os.path.join(os.path.dirname(os.path.abspath(bake_path)), bake["file"])
    sources = [{"name": s.get("name") or s["id"], "as_of": s.get("as_of"), "licence": s.get("licence"),
                **{k: v for k, v in s.items() if k not in ("name", "as_of", "licence")}} for s in bake["sources"]]
    feature_count = sum(int(s.get("feature_count") or 0) for s in bake["sublayers"])
    m = dm.build_manifest(
        bake["id"], [(f"scripts/fixtures/tiles/{bake['file']}", archive)], built_at=bake["built_at"],
        builder_script=bake.get("builder") or "scripts/tileset_bake.py", git_sha=None, git_dirty=False, sources=sources,
        licence="; ".join(sorted({s.get("licence") or "" for s in bake["sources"]} - {""})),
        attribution=bake.get("attribution"), feature_count=feature_count, version=bake["version"],
        coverage={f"features.{s['id']}": int(s.get("feature_count") or 0) for s in bake["sublayers"]},
        tileset={"contract": bake.get("contract", 1), "file": bake["file"], "minzoom": bake["minzoom"],
                 "maxzoom": bake["maxzoom"], "bounds": bake["bounds"],
                 "sublayers": [{"id": s["id"], "geometry": s["geometry"], "feature_count": s["feature_count"],
                                "by_confidence": s.get("by_confidence", {})} for s in bake["sublayers"]]})
    m["status"] = "published"
    m["guard"] = {"verdict": "first", "checks": [], "override_reason": None, "reason": "harness fixture"}
    return m, archive


def main(argv=None):
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        raise SystemExit(__doc__)
    m, archive = manifest_from_bake(args[0])
    problems = dm.validate_manifest(m)
    if problems:
        raise SystemExit("manifest invalid: " + "; ".join(problems))
    dest = os.path.join(HERE, m["tileset"]["file"])
    if os.path.abspath(archive) != os.path.abspath(dest):
        shutil.copyfile(archive, dest)
    doc = json.load(open(TILESETS)) if os.path.exists(TILESETS) else {"tilesets": {}, "unavailable": {}}
    doc.setdefault("tilesets", {})[m["dataset_id"]] = {"manifest": m, "read_at": READ_AT, "held": None}
    doc.setdefault("unavailable", {})
    doc["tilesets"] = dict(sorted(doc["tilesets"].items()))
    with open(TILESETS, "w") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{m['dataset_id']}: {m['tileset']['file']} -> tilesets.json ({m['version']})")


if __name__ == "__main__":
    main()
