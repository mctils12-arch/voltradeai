#!/usr/bin/env python3
"""
grid_archive_manifest.py — manifests for the power-grid PMTiles archives that live
ONLY in the R2 bucket (voltrade-tiles, tiles/power_*.pmtiles; served to the
browser through /tiles-r2/). /data map work order Part 2: every built dataset
carries a manifest; these ~171 archives (about 2 GB) are not in the repo.

Two passes, both reading the bucket DIRECTLY at its public address
(R2_PUBLIC_URL; never printed), never through the production web server:

  header  per archive, a 127-byte ranged GET (size from Content-Range, the ETag,
          Last-Modified) and a second ranged GET of the metadata section the
          header points to (tippecanoe's tilestats = per-layer feature counts).
          Honest claims: bytes, ETag, upload time, zooms, bounds, tile count,
          feature counts as the archive states them. NOT claimable: sha256, the
          OSM extract's date (not in the archive: as_of null), what tippecanoe
          dropped. The manifest says "header" verification.
  sha256  streams each archive once (no disk), one at a time, and completes the
          manifest: verification "sha256" when every archive is hashed.

R2's ETag is an MD5 of the object for a single-part upload ("<hex>-<n>" for a
multipart one): it identifies the bytes the bucket holds, it is NOT our sha256,
and the manifest keeps both names apart.

    python3 scripts/grid_archive_manifest.py header  [--only DATASET]
    python3 scripts/grid_archive_manifest.py sha256  [--only DATASET]
    python3 scripts/grid_archive_manifest.py archives      # the file names datamap.tsx asks for, by region

The datasets (one per region roll-up + its per-state/country archives, and HIFLD)
are declared in datacore/datasets.json with storage "bucket": the manifest lives in
datacore/dataset_manifests.json, the bytes in the bucket.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import struct
import sys
import urllib.request
from datetime import timezone
from email.utils import parsedate_to_datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import dataset_manifest as dm  # noqa: E402

DATAMAP = os.path.join(ROOT, "client", "src", "pages", "datamap.tsx")
BUCKET_PREFIX = "r2:voltrade-tiles/tiles/"
UA = "voltrade-dataset-audit/1.0 (manifest header probe)"
CHUNK = 1 << 20
# the arrays in datamap.tsx that name one archive per toggle, and the roll-up archive each region adds
REGIONS = {
    "powergrid_us": ("POWER_STATES", "power_us.pmtiles"),
    "powergrid_canada": ("CANADA_PROVINCES", "power_canada.pmtiles"),
    "powergrid_southamerica": ("SA_COUNTRIES", "power_southamerica.pmtiles"),
    "powergrid_europe": ("EU_COUNTRIES", "power_europe.pmtiles"),
    "powergrid_asia": ("AS_COUNTRIES", "power_asia.pmtiles"),
}
# in the bucket and in the dataset, but read by scripts/build_grid_overview.sh instead of by the map
BUILD_ONLY = {"powergrid_us": {"power_tn.pmtiles"}}
HIFLD = ["power_hifld.pmtiles", "power_hifld_sub.pmtiles", "power_hifld_plants.pmtiles"]


def archives_by_region(src=None):
    """{dataset id: [file, ...]} from the arrays datamap.tsx draws the toggles from."""
    text = src if src is not None else open(DATAMAP).read()
    out = {}
    for ds, (const, rollup) in REGIONS.items():
        m = re.search(r"const " + const + r"\b[^=]*=\s*\[(.*?)\n\]", text, re.S)
        if not m:
            raise ValueError(f"{const} not found in datamap.tsx")
        files = re.findall(r'file:\s*"(power_[a-z0-9_]+\.pmtiles)"', m.group(1))
        out[ds] = sorted(set(files) | {rollup} | BUILD_ONLY.get(ds, set()))
    out["powergrid_hifld"] = list(HIFLD)
    return out


# ── PMTiles bytes → facts (pure) ─────────────────────────────────────────────
def parse_header(h):
    if len(h) < 127 or h[:7] != b"PMTiles" or h[7] != 3:
        raise ValueError("not a PMTiles v3 archive")
    i32 = lambda o: int.from_bytes(h[o:o + 4], "little", signed=True) / 1e7  # noqa: E731
    mo, ml = struct.unpack("<QQ", h[24:40])
    return {"metadata_offset": mo, "metadata_length": ml, "addressed_tiles": struct.unpack("<Q", h[72:80])[0],
            "internal_compression": h[97], "tile_compression": h[98], "tile_type": h[99],
            "minzoom": h[100], "maxzoom": h[101], "bounds": [i32(102), i32(106), i32(110), i32(114)]}


def parse_metadata(raw, internal_compression):
    if not raw:
        return {}
    return json.loads(gzip.decompress(raw) if internal_compression == 2 else raw)


def layer_counts(meta):
    ts = meta.get("tilestats") or {}
    return {l["layer"]: l["count"] for l in ts.get("layers", []) if "layer" in l and "count" in l}


# ── the bucket (network) ─────────────────────────────────────────────────────
def _base():
    b = os.environ.get("R2_PUBLIC_URL", "").rstrip("/")
    if not b:
        raise SystemExit("R2_PUBLIC_URL is not set")
    return b


def _get(name, rng=None):
    headers = {"User-Agent": UA}
    if rng:
        headers["Range"] = f"bytes={rng[0]}-{rng[1]}"
    return urllib.request.urlopen(urllib.request.Request(f"{_base()}/tiles/{name}", headers=headers), timeout=120)


def probe(name):
    """Two ranged GETs: header, then metadata. Facts only; nothing estimated."""
    with _get(name, (0, 126)) as r:
        h = r.read()
        total = int(r.headers["Content-Range"].rsplit("/", 1)[1])
        etag = (r.headers.get("ETag") or "").strip('"') or None
        lm = r.headers.get("Last-Modified")
    hdr = parse_header(h)
    meta = {}
    if hdr["metadata_length"]:
        with _get(name, (hdr["metadata_offset"], hdr["metadata_offset"] + hdr["metadata_length"] - 1)) as r:
            meta = parse_metadata(r.read(), hdr["internal_compression"])
    return {"file": name, "bytes": total, "etag": etag,
            "last_modified": parsedate_to_datetime(lm).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if lm else None,
            "minzoom": hdr["minzoom"], "maxzoom": hdr["maxzoom"], "bounds": hdr["bounds"],
            "addressed_tiles": hdr["addressed_tiles"], "layers": layer_counts(meta),
            "generator": meta.get("generator")}


def stream_sha256(name, expect_bytes=None):
    h, n = hashlib.sha256(), 0
    with _get(name) as r:
        while True:
            b = r.read(CHUNK)
            if not b:
                break
            h.update(b)
            n += len(b)
    if expect_bytes is not None and n != expect_bytes:
        raise ValueError(f"{name}: read {n} bytes, the header said {expect_bytes}")
    return h.hexdigest(), n


# ── the manifest (pure) ──────────────────────────────────────────────────────
def grid_manifest(decl, probes, previous=None, sha=None):
    """voltrade.dataset_manifest/1 for a bucket dataset from its probes ({file: probe}); sha: {file: sha256}
    for archives already streamed. An archive with no sha256 carries its ETag instead (header-verified)."""
    sha = sha or {}
    arts, counts, archives = [], {}, {}
    for f in decl["artifacts"]:
        p = probes[f]
        a = {"path": BUCKET_PREFIX + f, "bytes": p["bytes"], "sha256": sha.get(f), "etag": p["etag"],
             "last_modified": p["last_modified"]}
        arts.append(a)
        stem = f[:-len(".pmtiles")]
        n = sum(p["layers"].values())
        if p["layers"]:
            counts[f"archive.{stem}"] = n
        archives[stem] = {k: p[k] for k in ("minzoom", "maxzoom", "bounds", "addressed_tiles", "layers", "generator")}
    chash = dm.content_hash(arts)
    built = max(a["last_modified"] for a in arts if a["last_modified"])
    spec = decl["manifest"]
    m = {
        "schema": dm.SCHEMA, "dataset_id": decl["id"], "version": dm.make_version(built, chash), "status": "candidate",
        "built_at": built,
        "builder": {"script": decl.get("builder"), "git_sha": None, "git_dirty": None},
        "sources": [dict(s) for s in spec["sources"]],
        "source_date": dm.oldest_as_of(spec["sources"]),
        "licence": spec["licence"], "attribution": spec["attribution"],
        "feature_count": sum(counts.values()), "coverage": dict(sorted(counts.items())),
        "artifacts": arts, "bytes": sum(a["bytes"] for a in arts), "content_hash": chash,
        "previous_version": previous.get("version") if previous else None,
        "guard": {"verdict": None, "checks": [], "override_reason": None, "reason": None},
        "built_at_from": "upload: the newest archive's Last-Modified in the bucket (the build time is not recorded)",
        "count_unit": "features summed over the dataset's archives, as each archive's tilestats state them "
                      "(a region roll-up repeats its states' features)",
        "verification": "sha256" if all(a["sha256"] for a in arts) else "header",
        "archives": archives,
    }
    return m


def run(kind, only=None):
    reg = dm.load_registry()
    idx = dm.load_index()
    for d in reg["datasets"]:
        if d.get("storage") != "bucket" or (only and d["id"] not in only):
            continue
        probes = {f: probe(f) for f in d["artifacts"]}
        prev = idx["datasets"].get(d["id"])
        sha = {}
        if prev:  # keep what an earlier pass already hashed, when the bucket still holds the same bytes
            for a in prev["artifacts"]:
                f = a["path"][len(BUCKET_PREFIX):]
                if a.get("sha256") and f in probes and probes[f]["etag"] == a.get("etag") and probes[f]["bytes"] == a["bytes"]:
                    sha[f] = a["sha256"]
        if kind == "sha256":
            for f in d["artifacts"]:
                if f not in sha:
                    sha[f], _ = stream_sha256(f, probes[f]["bytes"])
                    print(json.dumps({"dataset": d["id"], "file": f, "bytes": probes[f]["bytes"], "sha256": sha[f][:12]}), flush=True)
        m = grid_manifest(d, probes, prev, sha)
        if prev and prev["content_hash"] == m["content_hash"]:
            print(json.dumps({"dataset": d["id"], "version": prev["version"], "recorded": False}))
            continue
        lim = d.get("shrink") or {"feature_count": 0.05}
        g = dm.guard(prev, m, lim)
        if prev and prev.get("verification") == "header" and m["verification"] == "sha256" and g["verdict"] == "passed":
            g["reason"] = "the same archives, now hashed: header-verified manifest completed with sha256"
        m = dm.apply_guard(m, g)
        if m["status"] == "rejected":
            dm.record(m)
            raise SystemExit(f"{d['id']}: shrink guard refused: {g['reason']}")
        m["status"] = "published"
        dm.record(m)
        print(json.dumps({"dataset": d["id"], "version": m["version"], "verification": m["verification"],
                          "archives": len(d["artifacts"]), "features": m["feature_count"], "bytes": m["bytes"]}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["header", "sha256", "archives"])
    ap.add_argument("--only", action="append", default=[])
    a = ap.parse_args(argv)
    if a.cmd == "archives":
        print(json.dumps(archives_by_region(), indent=1))
        return 0
    run(a.cmd, a.only or None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
