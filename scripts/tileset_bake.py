#!/usr/bin/env python3
"""tileset_bake.py: one bake for every baked /data map layer (tileset sublayer contract v1).

A build script (scripts/<id>_build.py) fetches and normalizes its sources and writes, into
an output directory OUTSIDE the repo:

    spec.json               what the tileset is: sources and licences, sublayers, declared fields, lod rules
    <sublayer>.geojsonl     one GeoJSON Feature per line

This script then does the part that must be the same for every layer:

  1. checks the spec (every source licensed for commercial use, every field declared);
  2. checks EVERY feature against it (stable integer id, `source`, `confidence`, zoom gate `zg`,
     only declared fields, declared types and enums). One bad feature fails the bake: a tileset
     is published whole or not at all;
  3. runs tippecanoe with the house flags: nothing dropped by rate or density, each feature
     present from its own zoom gate on, no simplification at the deepest zoom;
  4. reads the archive back and fails if any tile breaks the size rule;
  5. writes the facts the manifest needs (counts by sublayer, source and confidence; the per-zoom
     table) next to the archive as <file>.bake.json.

It never fetches anything and never writes to the bucket. Publishing is a separate, later step.

    python3 scripts/tileset_bake.py <dir>/spec.json [--out DIR] [--built-at 2026-12-08T20:14:00Z]

The contract text lives in research/tileset_contract.md.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

CONTRACT = 1
ID_RE = re.compile(r"^[a-z0-9_]+$")
CONFIDENCE = ("source", "derived", "approximate")
GEOMETRY = {"point": ("Point", "MultiPoint"), "line": ("LineString", "MultiLineString"),
            "polygon": ("Polygon", "MultiPolygon")}
FIELD_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool}
# properties every feature carries besides the sublayer's declared fields
RESERVED = ("source", "confidence", "zg")
MAX_TILE_BYTES = 500_000          # compressed, any zoom (contract section 5)
MAX_TILE_FEATURES = 200_000
MAX_ZOOM_LIMIT = 15
MAX_SAFE_ID = 2 ** 53
MAX_ERRORS_SHOWN = 20


class BakeError(Exception):
    """The spec or the features break the contract; the message says where."""


# ── spec ────────────────────────────────────────────────────────────────────

def check_spec(spec):
    """Raise BakeError listing every way the spec breaks the contract. Returns the spec."""
    errs = []

    def need(cond, msg):
        if not cond:
            errs.append(msg)

    need(isinstance(spec, dict), "spec is not an object")
    if errs:
        raise BakeError("; ".join(errs))
    need(spec.get("contract") == CONTRACT, f"contract must be {CONTRACT}")
    need(isinstance(spec.get("id"), str) and ID_RE.match(spec.get("id", "")), "id must match [a-z0-9_]+")
    for k in ("title", "builder", "attribution"):
        need(isinstance(spec.get(k), str) and spec.get(k, "").strip(), f"{k} is required")
    sources = spec.get("sources")
    need(isinstance(sources, list) and sources, "sources must be a non-empty list")
    seen_src = set()
    for i, s in enumerate(sources if isinstance(sources, list) else []):
        where = f"sources[{i}]"
        if not isinstance(s, dict):
            errs.append(f"{where} is not an object")
            continue
        need(isinstance(s.get("id"), str) and ID_RE.match(s.get("id", "")), f"{where}.id must match [a-z0-9_]+")
        need(s.get("id") not in seen_src, f"{where}.id {s.get('id')!r} is repeated")
        seen_src.add(s.get("id"))
        for k in ("name", "licence", "as_of"):
            need(isinstance(s.get(k), str) and s.get(k, "").strip(), f"{where}.{k} is required")
        # LICENSING (owner's standing rule): a source is used only when its licence is known to allow commercial use
        need(s.get("commercial_use") is True,
             f"{where} ({s.get('id')}): commercial_use must be true; a source whose licence does not allow it, "
             "or is unknown, is not used (file it in research/wishlist.md)")
        need(isinstance(s.get("share_alike"), bool), f"{where}.share_alike must be true or false")
    subs = spec.get("sublayers")
    need(isinstance(subs, list) and subs, "sublayers must be a non-empty list")
    seen_sub = set()
    for i, sub in enumerate(subs if isinstance(subs, list) else []):
        where = f"sublayers[{i}]"
        if not isinstance(sub, dict):
            errs.append(f"{where} is not an object")
            continue
        need(isinstance(sub.get("id"), str) and ID_RE.match(sub.get("id", "")), f"{where}.id must match [a-z0-9_]+")
        need(sub.get("id") not in seen_sub, f"{where}.id {sub.get('id')!r} is repeated")
        seen_sub.add(sub.get("id"))
        need(sub.get("geometry") in GEOMETRY, f"{where}.geometry must be one of {sorted(GEOMETRY)}")
        zmin, zmax = sub.get("minzoom"), sub.get("maxzoom")
        need(isinstance(zmin, int) and isinstance(zmax, int) and 0 <= zmin <= zmax <= MAX_ZOOM_LIMIT,
             f"{where}: minzoom and maxzoom must be integers with 0 <= minzoom <= maxzoom <= {MAX_ZOOM_LIMIT}")
        fields = sub.get("fields")
        need(isinstance(fields, dict), f"{where}.fields must be an object (it may be empty)")
        for name, f in (fields.items() if isinstance(fields, dict) else []):
            fw = f"{where}.fields.{name}"
            need(name not in RESERVED, f"{fw}: {name} is set by the contract, not declared")
            if not isinstance(f, dict):
                errs.append(f"{fw} is not an object")
                continue
            need(f.get("type") in FIELD_TYPES, f"{fw}.type must be one of {sorted(FIELD_TYPES)}")
            if "enum" in f:
                need(isinstance(f["enum"], list) and f["enum"], f"{fw}.enum must be a non-empty list")
        lod = sub.get("lod")
        need(isinstance(lod, list) and lod, f"{where}.lod must say what is in at each zoom (at least one rule)")
        for j, rule in enumerate(lod if isinstance(lod, list) else []):
            need(isinstance(rule, dict) and isinstance(rule.get("minzoom"), int)
                 and isinstance(rule.get("rule"), str) and rule.get("rule", "").strip(),
                 f"{where}.lod[{j}] needs an integer minzoom and a rule in words")
    if errs:
        raise BakeError("spec: " + "; ".join(errs))
    return spec


# ── features ────────────────────────────────────────────────────────────────

def check_feature(feat, sub, source_ids):
    """Return the list of ways one feature breaks the contract (empty = fine)."""
    errs = []
    if not isinstance(feat, dict) or feat.get("type") != "Feature":
        return ["not a GeoJSON Feature"]
    fid = feat.get("id")
    if isinstance(fid, bool) or not isinstance(fid, int) or not 0 <= fid < MAX_SAFE_ID:
        errs.append("id must be an integer in [0, 2^53)")
    if "tippecanoe" in feat:
        errs.append('a "tippecanoe" key is not allowed (it switches on drop-by-rate); use properties.zg')
    geom = feat.get("geometry")
    if not isinstance(geom, dict) or geom.get("type") not in GEOMETRY[sub["geometry"]]:
        errs.append(f"geometry must be {' or '.join(GEOMETRY[sub['geometry']])}")
    elif not geom.get("coordinates"):
        errs.append("geometry has no coordinates")
    props = feat.get("properties")
    if not isinstance(props, dict):
        return errs + ["properties is not an object"]
    if props.get("source") not in source_ids:
        errs.append(f"properties.source {props.get('source')!r} is not a source id of the spec")
    if props.get("confidence") not in CONFIDENCE:
        errs.append(f"properties.confidence must be one of {list(CONFIDENCE)}")
    zg = props.get("zg")
    if isinstance(zg, bool) or not isinstance(zg, int) or not sub["minzoom"] <= zg <= sub["maxzoom"]:
        errs.append(f"properties.zg must be an integer zoom in [{sub['minzoom']}, {sub['maxzoom']}]")
    fields = sub["fields"]
    for name, value in props.items():
        if name in RESERVED:
            continue
        f = fields.get(name)
        if f is None:
            errs.append(f"properties.{name} is not a declared field")
            continue
        # an unknown value is ABSENT (contract section 3): null and "" are how unknowns get guessed at later
        if value is None or value == "":
            errs.append(f"properties.{name} is empty; an unknown value must be absent")
            continue
        want = FIELD_TYPES[f["type"]]
        if isinstance(value, bool) != (f["type"] == "boolean") or not isinstance(value, want):
            errs.append(f"properties.{name} must be a {f['type']}")
        elif "enum" in f and value not in f["enum"]:
            errs.append(f"properties.{name} {value!r} is not in its enum")
    for name, f in fields.items():
        if f.get("required") and name not in props:
            errs.append(f"properties.{name} is required")
    return errs


def scan_sublayer(path, sub, source_ids):
    """Check every line of one .geojsonl. Returns the sublayer's facts; raises BakeError on any bad feature."""
    by_source, by_conf, by_gate = {}, {c: 0 for c in CONFIDENCE}, {}
    seen_ids, errors, n = set(), [], 0
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            n += 1
            try:
                feat = json.loads(line)
            except ValueError:
                errors.append((lineno, ["not JSON"]))
                continue
            errs = check_feature(feat, sub, source_ids)
            fid = feat.get("id") if isinstance(feat, dict) else None
            if not errs and fid in seen_ids:
                errs = [f"id {fid} is repeated in this sublayer"]
            if errs:
                errors.append((lineno, errs))
                continue
            seen_ids.add(fid)
            p = feat["properties"]
            by_source[p["source"]] = by_source.get(p["source"], 0) + 1
            by_conf[p["confidence"]] += 1
            by_gate[p["zg"]] = by_gate.get(p["zg"], 0) + 1
    if errors:
        shown = "\n".join(f"  {os.path.basename(path)} line {ln}: {'; '.join(e)}" for ln, e in errors[:MAX_ERRORS_SHOWN])
        more = f"\n  ... and {len(errors) - MAX_ERRORS_SHOWN} more" if len(errors) > MAX_ERRORS_SHOWN else ""
        raise BakeError(f"sublayer {sub['id']}: {len(errors)} of {n} features break the contract\n{shown}{more}")
    if n == 0:
        raise BakeError(f"sublayer {sub['id']}: no features (an empty sublayer is never published)")
    return {"feature_count": n, "by_source": by_source, "by_confidence": by_conf, "by_zoom_gate": by_gate}


def features_at_zoom(by_gate, z):
    """How many features a zoom holds: every feature whose gate is at or below it."""
    return sum(c for g, c in by_gate.items() if g <= z)


# ── tippecanoe ──────────────────────────────────────────────────────────────

def zoom_gate_filter(sublayers):
    """tippecanoe -j filter: per sublayer, a feature is in a tile from its zoom gate (`zg`) on."""
    out = {}
    for sub in sublayers:
        gates = range(sub["minzoom"], sub["maxzoom"] + 1)
        out[sub["id"]] = ["any", *[["all", ["==", "zg", g], [">=", "$zoom", g]] for g in gates]]
    return out


def tippecanoe_args(spec, in_dir, out_path):
    """The house flags. Every one is here for a contract rule:
       -r1                          no dropping of points by rate
       --no-feature-limit/-tile-size-limit   tippecanoe must not thin silently; WE check the size rule and fail
       -pS (--simplify-only-low-zooms)       full source precision at the deepest zoom
       -j                           each feature present from its own zoom gate on"""
    subs = spec["sublayers"]
    args = ["tippecanoe", "-o", out_path, "--force", "-P",
            f"-Z{min(s['minzoom'] for s in subs)}", f"-z{max(s['maxzoom'] for s in subs)}",
            "-r1", "--no-feature-limit", "--no-tile-size-limit", "-pS",
            "-j", json.dumps(zoom_gate_filter(subs)),
            "-n", spec["title"], "-A", spec["attribution"]]
    for s in subs:
        args += ["-L", json.dumps({"file": os.path.join(in_dir, f"{s['id']}.geojsonl"), "layer": s["id"]})]
    return args


# ── reading the archive back (PMTiles v3) ───────────────────────────────────

def _varint(buf, pos):
    shift = result = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def _directory(raw):
    """One PMTiles v3 directory -> [(tile_id, offset, length, run_length)]."""
    n, pos = _varint(raw, 0)
    ids, last = [], 0
    for _ in range(n):
        d, pos = _varint(raw, pos)
        last += d
        ids.append(last)
    runs = []
    for _ in range(n):
        v, pos = _varint(raw, pos)
        runs.append(v)
    lengths = []
    for _ in range(n):
        v, pos = _varint(raw, pos)
        lengths.append(v)
    out = []
    for i in range(n):
        v, pos = _varint(raw, pos)
        off = out[i - 1][1] + out[i - 1][2] if v == 0 and i > 0 else v - 1
        out.append((ids[i], off, lengths[i], runs[i]))
    return out


def _zoom_of(tile_id):
    z, acc = 0, 0
    while True:
        n = 1 << (2 * z)
        if tile_id < acc + n:
            return z
        acc += n
        z += 1


def read_pmtiles(path):
    """Header facts and the per-zoom table {z: {"tiles", "max_tile_bytes"}} of a PMTiles v3 archive."""
    with open(path, "rb") as fh:
        head = fh.read(127)
        if head[:7] != b"PMTiles" or head[7] != 3:
            raise BakeError(f"{path} is not a PMTiles v3 archive")
        u64 = lambda o: int.from_bytes(head[o:o + 8], "little")
        i32 = lambda o: int.from_bytes(head[o:o + 4], "little", signed=True)
        root_off, root_len, leaf_off = u64(8), u64(16), u64(40)
        internal_gzip = head[97] == 2

        def load(off, length):
            fh.seek(off)
            raw = fh.read(length)
            return _directory(gzip.decompress(raw) if internal_gzip else raw)

        table = {}
        stack = [load(root_off, root_len)]
        while stack:
            for tile_id, off, length, run in stack.pop():
                if run == 0:                       # a pointer to a leaf directory
                    stack.append(load(leaf_off + off, length))
                    continue
                for k in range(run):               # a run of identical tiles (e.g. empty ocean)
                    row = table.setdefault(_zoom_of(tile_id + k), {"tiles": 0, "max_tile_bytes": 0})
                    row["tiles"] += 1
                    row["max_tile_bytes"] = max(row["max_tile_bytes"], length)
        return {
            "minzoom": head[100], "maxzoom": head[101],
            "bounds": [i32(102) / 1e7, i32(106) / 1e7, i32(110) / 1e7, i32(114) / 1e7],
            "zooms": table,
        }


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_file_name(tileset_id, version):
    """`<id>_<version>.pmtiles`, in the only alphabet the /tiles-r2/ proxy passes ([a-z0-9_]).
    One implementation, the manifest library's (scripts/dataset_manifest.py)."""
    return _manifest_lib().archive_file_name(tileset_id, version)


def version_for(built_at, sha256_hex):
    """`<built_at compact>-<first 8 hex of the ARCHIVE's sha256>`: the dataset manifest's version format.
    A tileset's version comes from the archive's own hash (not the manifest's content hash), because the
    archive's file name contains the version and the manifest's content hash covers the file name."""
    return _manifest_lib().make_version(built_at, sha256_hex)


def _manifest_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import dataset_manifest  # noqa: PLC0415
    return dataset_manifest


# ── the bake ────────────────────────────────────────────────────────────────

def check_sizes(spec, facts, archive):
    """The size rule, read from the built archive. Returns the per-sublayer zoom tables; raises BakeError."""
    over = [f"z{z}: a tile is {row['max_tile_bytes']:,} bytes (limit {MAX_TILE_BYTES:,})"
            for z, row in sorted(archive["zooms"].items()) if row["max_tile_bytes"] > MAX_TILE_BYTES]
    tables = {}
    for sub in spec["sublayers"]:
        gate = facts[sub["id"]]["by_zoom_gate"]
        rows = []
        for z in range(sub["minzoom"], sub["maxzoom"] + 1):
            a = archive["zooms"].get(z, {"tiles": 0, "max_tile_bytes": 0})
            n = features_at_zoom(gate, z)
            rows.append({"z": z, "tiles": a["tiles"], "max_tile_bytes": a["max_tile_bytes"], "features": n})
            # the whole sublayer at a zoom is an upper bound on any one tile; only z0 holds it all in one tile
            if z == 0 and n > MAX_TILE_FEATURES:
                over.append(f"sublayer {sub['id']} z0: {n:,} features in the one tile (limit {MAX_TILE_FEATURES:,})")
        tables[sub["id"]] = rows
    if over:
        raise BakeError("size rule broken; change the lod, not the limit:\n  " + "\n  ".join(over))
    return tables


def bake(spec_path, out_dir=None, built_at=None, run=subprocess.run):
    with open(spec_path, encoding="utf-8") as fh:
        spec = check_spec(json.load(fh))
    in_dir = os.path.dirname(os.path.abspath(spec_path))
    out_dir = os.path.abspath(out_dir or in_dir)
    os.makedirs(out_dir, exist_ok=True)
    source_ids = {s["id"] for s in spec["sources"]}
    facts = {}
    for sub in spec["sublayers"]:
        path = os.path.join(in_dir, f"{sub['id']}.geojsonl")
        if not os.path.exists(path):
            raise BakeError(f"sublayer {sub['id']}: {path} is missing")
        facts[sub["id"]] = scan_sublayer(path, sub, source_ids)
    # every source the spec names must be used, and say how much of the tileset it is
    used = {}
    for f in facts.values():
        for sid, c in f["by_source"].items():
            used[sid] = used.get(sid, 0) + c
    unused = sorted(source_ids - set(used))
    if unused:
        raise BakeError(f"sources named in the spec but used by no feature: {unused}")
    tmp = os.path.join(out_dir, f"{spec['id']}.baking.pmtiles")
    run(tippecanoe_args(spec, in_dir, tmp), check=True)
    archive = read_pmtiles(tmp)
    zoom_tables = check_sizes(spec, facts, archive)
    built_at = built_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    digest = sha256_file(tmp)
    version = version_for(built_at, digest)
    name = archive_file_name(spec["id"], version)
    final = os.path.join(out_dir, name)
    os.replace(tmp, final)
    result = {
        "contract": CONTRACT, "id": spec["id"], "version": version, "file": name, "built_at": built_at,
        "bytes": os.path.getsize(final), "sha256": digest,
        "bounds": archive["bounds"], "minzoom": archive["minzoom"], "maxzoom": archive["maxzoom"],
        "attribution": spec["attribution"], "builder": spec["builder"],
        "sources": [{**s, "feature_count": used[s["id"]]} for s in spec["sources"]],
        "sublayers": [{
            "id": sub["id"], "geometry": sub["geometry"], "fields": sub["fields"], "lod": sub["lod"],
            "feature_count": facts[sub["id"]]["feature_count"],
            "by_confidence": facts[sub["id"]]["by_confidence"], "by_source": facts[sub["id"]]["by_source"],
            "zoom_table": zoom_tables[sub["id"]],
            **{k: sub[k] for k in ("max_age_h", "rebuild_every_h", "shrink") if k in sub},
        } for sub in spec["sublayers"]],
        "validated_features": sum(f["feature_count"] for f in facts.values()), "rejected_features": 0,
    }
    with open(os.path.join(out_dir, name.replace(".pmtiles", ".bake.json")), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bake one tileset to the tileset sublayer contract.")
    ap.add_argument("spec", help="path to spec.json; the .geojsonl files sit beside it")
    ap.add_argument("--out", help="output directory (default: the spec's directory)")
    ap.add_argument("--built-at", help="UTC build time, ISO 8601 (default: now)")
    args = ap.parse_args(argv)
    try:
        r = bake(args.spec, args.out, args.built_at)
    except BakeError as e:
        print(f"BAKE REFUSED: {e}", file=sys.stderr)
        return 1
    print(f"{r['file']}  {r['bytes']:,} bytes  z{r['minzoom']}-{r['maxzoom']}  {r['validated_features']:,} features")
    for sub in r["sublayers"]:
        print(f"  sublayer {sub['id']}: {sub['feature_count']:,} features, by confidence {sub['by_confidence']}")
        for row in sub["zoom_table"]:
            print(f"    z{row['z']:>2}  tiles {row['tiles']:>7,}  largest {row['max_tile_bytes']:>9,} B  features {row['features']:>9,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
