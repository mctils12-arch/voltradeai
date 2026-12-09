#!/usr/bin/env python3
"""
dataset_manifest.py — the manifest every BUILT map dataset carries
(schema "voltrade.dataset_manifest/1"; /data map work order, Part 2).

A built dataset is a file (or a few) a map layer loads that a script produced:
client/public/cables/submarine_cables.json, client/public/platforms/
offshore_platforms.json, client/public/tiles/pipelines.pmtiles (+ its
meta.json), and every baked tileset in the R2 bucket (tileset contract v1,
section 6: a tileset's manifest is THIS shape plus one optional `tileset` key).

The manifest says what the bytes are, where they came from and when:

    {
      "schema": "voltrade.dataset_manifest/1",
      "dataset_id": "pipelines",
      "version": "20261208T001206Z-3f2a9c1b",   # built_at compact + first 8 hex of content_hash
      "status": "candidate" | "published" | "rejected",
      "built_at": "2026-12-08T00:12:06Z",       # UTC; a bare date when only the date is known
      "builder": {"script": "scripts/pipelines_build.py", "git_sha": "<40 hex>|null", "git_dirty": false|null},
      "sources": [{"name": "...", "as_of": "...|null", "licence": "...", ...optional spec keys}],
      "source_date": "...|null",                # the OLDEST sources[].as_of: the stale alarm's clock
      "licence": "...", "attribution": "...",
      "feature_count": 145793,
      "coverage": {"km_by_source.osm": 980324, ...},   # flat numeric metrics the shrink guard compares
      "artifacts": [{"path": "client/public/tiles/pipelines.pmtiles", "bytes": n, "sha256": "<64 hex>"}],
      "bytes": n,                               # sum of artifacts[].bytes
      "content_hash": "sha256:<64 hex>",        # sha256 over the sorted "path\\tsha256\\n" lines
      "previous_version": "...|null",
      "guard": {"verdict": null|"first"|"passed"|"overridden"|"refused",
                "checks": [{"metric", "previous", "new", "drop", "limit", "ok"}],
                "override_reason": null|"...", "reason": null|"..."}
      # optional, tilesets only (filled by the lead's scripts/tileset_bake.py):
      "tileset": {"contract": 1, "file": "...", "bounds": [...], "minzoom", "maxzoom",
                  "sublayers": [...], "validated_features", "rejected_features"}
    }

Nothing is guessed: a value the builder cannot source is null (a source with
no stated date has "as_of": null and does not move source_date).

A SOURCE WITH ITS OWN LIMIT (2026-12-09): a source published on its own slow
cadence (an annual report joined onto a register that is read fresh) may carry
"max_age_h": <hours> and "max_age_note": "<why>". Such a source does not move
source_date, because its newest edition is as new as that source gets; it is
judged against its OWN limit instead, and the dataset is stale when ANY such
source is past its limit. Without this an annual report made the whole dataset
"stale" on the day it was joined. The limits travel to the server and the page
in the ages view as `source_limits`.

Where manifests live:
  * datacore/dataset_manifests.json — {"datasets": {<id>: <manifest of the version served>}} for
    datasets shipped in the repo (one JSON so the server bundle and the client can import it).
  * datacore/dataset_versions.jsonl — APPEND-ONLY: every manifest ever recorded, published and
    rejected, so a bad build can be found and rolled back (a repo dataset's old bytes are in git at
    the manifest's builder.git_sha; a tileset's are the immutable bucket key in artifacts[].path).
  * a tileset's served truth is the bucket POINTER tiles/<id>.current.json (the lead's publish).

The library is pure: it is handed file paths and dicts and touches no network
and no bucket. git_state() / artifact_commit() shell out to the local git only.

CLI:
  python3 scripts/dataset_manifest.py verify <manifest.json> [--file PATH=LOCAL ...]
  python3 scripts/dataset_manifest.py check-repo            # every repo dataset's manifest vs its bytes
"""
import argparse
import copy
import hashlib
import shutil
import tempfile
import json
import os
import re
import subprocess
import sys
from datetime import date, datetime, timezone

SCHEMA = "voltrade.dataset_manifest/1"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INDEX_PATH = os.path.join(ROOT, "datacore", "dataset_manifests.json")
LOG_PATH = os.path.join(ROOT, "datacore", "dataset_versions.jsonl")
REGISTRY_PATH = os.path.join(ROOT, "datacore", "datasets.json")

ID_RE = re.compile(r"^[a-z0-9_]+$")
VERSION_RE = re.compile(r"^\d{8}(T\d{6}Z)?-[0-9a-f]{8}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
STATUSES = ("candidate", "published", "rejected")
VERDICTS = (None, "first", "passed", "overridden", "refused")
CONFIDENCE = ("source", "derived", "approximate")
KEYS = ("schema", "dataset_id", "version", "status", "built_at", "builder", "sources", "source_date", "licence",
        "attribution", "feature_count", "coverage", "artifacts", "bytes", "content_hash", "previous_version", "guard")
_CHUNK = 1 << 20


# ── bytes ────────────────────────────────────────────────────────────────────
def file_digest(path):
    """(sha256 hex, byte count) of one file, streamed."""
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(_CHUNK)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def content_hash(artifacts):
    """sha256 over the sorted "path\\tsha256\\n" lines of the artifacts: one hash for the set,
    independent of the order the builder listed them in."""
    # an artifact not hashed yet (a bucket archive verified by its header) contributes its ETag, marked as such
    lines = sorted(f"{a['path']}\t{a['sha256'] if a.get('sha256') else 'etag:' + str(a.get('etag'))}\n" for a in artifacts)
    return "sha256:" + hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


# ── time ─────────────────────────────────────────────────────────────────────
def parse_when(s):
    """An ISO date or datetime -> aware UTC datetime (a bare date is its 00:00 UTC). None if unparseable."""
    if s is None:
        return None
    if isinstance(s, datetime):
        return s if s.tzinfo else s.replace(tzinfo=timezone.utc)
    if isinstance(s, date):
        return datetime(s.year, s.month, s.day, tzinfo=timezone.utc)
    t = str(s).strip()
    if not t:
        return None
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
            return datetime.fromisoformat(t).replace(tzinfo=timezone.utc)
        d = datetime.fromisoformat(t.replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compact_time(built_at):
    """"2026-12-08T00:12:06Z" -> "20261208T001206Z"; a bare date "2026-12-07" -> "20261207"."""
    t = str(built_at)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
        return t.replace("-", "")
    d = parse_when(t)
    if d is None:
        raise ValueError(f"built_at is not an ISO date or UTC datetime: {built_at!r}")
    return d.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def make_version(built_at, chash):
    return f"{compact_time(built_at)}-{chash.split(':', 1)[-1][:8]}"


def archive_file_name(dataset_id, version, ext="pmtiles"):
    """Tileset contract section 2: <id>_<version, lower case, "-" as "_">.<ext>."""
    return f"{dataset_id}_{version.lower().replace('-', '_')}.{ext}"


def has_own_limit(source):
    """True for a source judged against its own max_age_h (see the module docstring)."""
    v = source.get("max_age_h") if isinstance(source, dict) else None
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def oldest_as_of(sources):
    """The oldest stated sources[].as_of among the sources that set the dataset's clock, as the source
    wrote it (None when none states one). A source with its own max_age_h does not set the clock."""
    best, best_s = None, None
    for s in sources:
        if has_own_limit(s):
            continue
        d = parse_when(s.get("as_of"))
        if d is not None and (best is None or d < best):
            best, best_s = d, s.get("as_of")
    return best_s


# ── features ─────────────────────────────────────────────────────────────────
def _walk_coords(c, box):
    if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
        x, y = float(c[0]), float(c[1])
        box[0] = min(box[0], x); box[1] = min(box[1], y); box[2] = max(box[2], x); box[3] = max(box[3], y)
    elif isinstance(c, (list, tuple)):
        for p in c:
            _walk_coords(p, box)


def count_features(features, source_key="source"):
    """feature_count, by_confidence (the three contract values; features with no `confidence` are counted
    under "unlabeled", never assigned one), by_source (from properties[source_key]) and bounds."""
    n = 0
    conf = {k: 0 for k in CONFIDENCE}
    unlabeled = 0
    by_src = {}
    box = [float("inf"), float("inf"), float("-inf"), float("-inf")]
    for f in features:
        n += 1
        p = f.get("properties") or {}
        c = p.get("confidence")
        if c in conf:
            conf[c] += 1
        else:
            unlabeled += 1
        s = p.get(source_key)
        if s is not None:
            by_src[str(s)] = by_src.get(str(s), 0) + 1
        g = f.get("geometry") or {}
        if g.get("type") == "GeometryCollection":
            for gg in g.get("geometries") or []:
                _walk_coords(gg.get("coordinates"), box)
        else:
            _walk_coords(g.get("coordinates"), box)
    if unlabeled:
        conf["unlabeled"] = unlabeled
    bounds = [round(v, 6) for v in box] if n and box[0] != float("inf") else None
    return {"feature_count": n, "by_confidence": conf, "by_source": dict(sorted(by_src.items())), "bounds": bounds}


def iter_geojsonl(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def count_geojsonl(path, source_key="source"):
    return count_features(iter_geojsonl(path), source_key)


def pmtiles_header(path):
    """min/max zoom and bounds from a PMTiles v3 header (127 bytes). Raises ValueError if not PMTiles v3."""
    with open(path, "rb") as f:
        h = f.read(127)
    if len(h) < 127 or h[:7] != b"PMTiles" or h[7] != 3:
        raise ValueError(f"{path}: not a PMTiles v3 archive")
    i32 = lambda o: int.from_bytes(h[o:o + 4], "little", signed=True) / 1e7  # noqa: E731
    return {"minzoom": h[100], "maxzoom": h[101], "bounds": [i32(102), i32(106), i32(110), i32(114)]}


def pmtiles_counts(path):
    """What a PMTiles v3 archive says about itself: addressed tile count (header) and, for a tippecanoe
    vector archive, each layer's feature count from the metadata's tilestats. Raster archives have no
    tilestats: `layers` is empty, never estimated."""
    import gzip as _gz
    import struct
    with open(path, "rb") as f:
        h = f.read(127)
        if len(h) < 127 or h[:7] != b"PMTiles" or h[7] != 3:
            raise ValueError(f"{path}: not a PMTiles v3 archive")
        mo, ml = struct.unpack("<QQ", h[24:40])
        f.seek(mo)
        raw = f.read(ml)
    meta = json.loads(_gz.decompress(raw) if h[97] == 2 else raw) if ml else {}
    ts = meta.get("tilestats") or {}
    return {"addressed_tiles": struct.unpack("<Q", h[72:80])[0],
            "layers": {l["layer"]: l["count"] for l in ts.get("layers", []) if "layer" in l and "count" in l}}


def read_doc(path):
    import gzip as _gz
    if path.endswith(".gz"):
        with _gz.open(path, "rt") as f:
            return json.load(f)
    with open(path) as f:
        return json.load(f)


def _dig(doc, path):
    cur = doc
    for part in path.split(".") if path else []:
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"no {path!r} in the file")
        cur = cur[part]
    return cur


def eval_expr(expr, docs, files):
    """The registry's small reader language (datacore/datasets.json `manifest`), so a count is always READ
    from the committed file, never typed:  len:<path>  value:<path>  sumlen:<path>,<path>,...
    pmtiles:addressed_tiles  pmtiles:layer.<name>   — docs/files are per-artifact; "@N:" picks artifact N."""
    i = 0
    if expr.startswith("@"):
        i, expr = int(expr[1:expr.index(":")]), expr[expr.index(":") + 1:]
    kind, _, arg = expr.partition(":")
    if kind == "len":
        return len(_dig(docs[i], arg))
    if kind == "value":
        return _dig(docs[i], arg)
    if kind == "sumlen":
        return sum(len(_dig(docs[i], p)) for p in arg.split(","))
    if kind == "pmtiles":
        c = pmtiles_counts(files[i])
        return c["addressed_tiles"] if arg == "addressed_tiles" else c["layers"][arg.split(".", 1)[1]]
    raise ValueError(f"unknown reader expression {expr!r}")


def inputs_from_decl(decl, root=ROOT):
    """build_manifest inputs for a declared dataset, read from its committed files by the row's `manifest`
    reader spec. Returns (inputs, built_at_or_None): None = take the commit time (the caller's job)."""
    spec = decl["manifest"]
    files = [os.path.join(root, a) for a in decl["artifacts"]]
    docs = [read_doc(f) if f.endswith((".json", ".json.gz", ".geojson.gz")) else None for f in files]
    srcs = []
    for s in spec["sources"]:
        s = dict(s)
        a = s.get("as_of")
        if _is_expr(a):
            s["as_of"] = eval_expr(a, docs, files)
        elif isinstance(a, dict):  # a date the file states only in prose: copied with where it came from
            s["as_of"], s["as_of_from"] = a["value"], a["from"]
        srcs.append(s)
    attr = spec.get("attribution")
    if _is_expr(attr):
        attr = eval_expr(attr, docs, files)
    inputs = {"sources": srcs, "licence": spec["licence"], "attribution": attr,
              "feature_count": int(eval_expr(spec["count"], docs, files)),
              "coverage": {k: eval_expr(v, docs, files) for k, v in (spec.get("coverage") or {}).items()}}
    if spec.get("count_unit"):
        inputs["count_unit"] = spec["count_unit"]
    b = spec.get("built_at", "commit")
    return inputs, (None if b == "commit" else str(eval_expr(b, docs, files)))


_EXPR_RE = re.compile(r"^(@\d+:)?(len|value|sumlen|pmtiles):")


def _is_expr(x):
    return isinstance(x, str) and bool(_EXPR_RE.match(x))


# ── the manifest ─────────────────────────────────────────────────────────────
def _given_version(version, built_at):
    """A version the caller named (a tileset: its archive file name holds the version, and the artifact's
    path label holds the file name, so the version cannot come from content_hash, which hashes the label).
    It must be well formed and carry built_at's own time."""
    if not isinstance(version, str) or not VERSION_RE.match(version):
        raise ValueError(f"version {version!r} is not <YYYYMMDD[THHMMSSZ]>-<8 hex>")
    if version.split("-", 1)[0] != compact_time(built_at):
        raise ValueError(f"version {version!r} does not carry built_at {built_at!r} ({compact_time(built_at)})")
    return version


def _no_version_without_tileset():
    raise ValueError("a named version is for a tileset (its archive's own sha256); a repo dataset's version "
                     "comes from its content_hash")


def build_manifest(dataset_id, artifacts, *, built_at, builder_script, git_sha, git_dirty, sources, licence,
                   attribution, feature_count, coverage, previous=None, tileset=None, version=None, **extra):
    """A candidate manifest (status "candidate", guard not yet run).

    artifacts: list of (path_label, local_file): the label is what the manifest records (a repo path,
    or a bucket key such as "r2:voltrade-tiles/tiles/<file>"), the local file is hashed.
    sources: list of dicts, each at least {"name", "as_of", "licence"}; extra spec keys are kept.
    coverage: flat {metric: number}. previous: the manifest of the version now served, or None."""
    if not ID_RE.match(dataset_id or ""):
        raise ValueError(f"dataset id must match [a-z0-9_]+: {dataset_id!r}")
    arts = []
    for label, local in artifacts:
        sha, n = file_digest(local)
        arts.append({"path": label, "bytes": n, "sha256": sha})
    if not arts:
        raise ValueError("a manifest needs at least one artifact")
    chash = content_hash(arts)
    srcs = []
    for s in sources:
        if "name" not in s:
            raise ValueError(f"source without a name: {s!r}")
        srcs.append({"name": s["name"], "as_of": s.get("as_of"), "licence": s.get("licence"),
                     **{k: v for k, v in s.items() if k not in ("name", "as_of", "licence")}})
    cov = {}
    for k, v in (coverage or {}).items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"coverage metric {k!r} is not a number: {v!r}")
        cov[str(k)] = v
    m = {
        "schema": SCHEMA,
        "dataset_id": dataset_id,
        "version": (_given_version(version, built_at) if tileset is not None else _no_version_without_tileset())
        if version is not None else make_version(built_at, chash),
        "status": "candidate",
        "built_at": built_at,
        "builder": {"script": builder_script, "git_sha": git_sha, "git_dirty": git_dirty},
        "sources": srcs,
        "source_date": oldest_as_of(srcs),
        "licence": licence,
        "attribution": attribution,
        "feature_count": int(feature_count),
        "coverage": dict(sorted(cov.items())),
        "artifacts": arts,
        "bytes": sum(a["bytes"] for a in arts),
        "content_hash": chash,
        "previous_version": previous.get("version") if previous else None,
        "guard": {"verdict": None, "checks": [], "override_reason": None, "reason": None},
    }
    if tileset is not None:
        m["tileset"] = tileset
    for k, v in extra.items():
        if k in m:
            raise ValueError(f"extra key {k!r} would overwrite a schema key")
        m[k] = v
    return m


def _header_verified(a):
    """sha256 null is allowed only with the bucket's ETag in its place (a header-verified bucket archive)."""
    return a.get("sha256") is None and isinstance(a.get("etag"), str) and bool(a["etag"].strip())


def validate_manifest(m):
    """Shape problems (empty list = valid). Checks every key and type; never reads files."""
    p = []
    if not isinstance(m, dict):
        return ["manifest is not an object"]
    for k in KEYS:
        if k not in m:
            p.append(f"missing key {k}")
    if p:
        return p
    if m["schema"] != SCHEMA:
        p.append(f"schema is {m['schema']!r}, expected {SCHEMA}")
    if not isinstance(m["dataset_id"], str) or not ID_RE.match(m["dataset_id"]):
        p.append("dataset_id must match [a-z0-9_]+")
    if not isinstance(m["version"], str) or not VERSION_RE.match(m["version"]):
        p.append(f"version {m['version']!r} is not <YYYYMMDD[THHMMSSZ]>-<8 hex>")
    if m["status"] not in STATUSES:
        p.append(f"status {m['status']!r} not in {STATUSES}")
    if parse_when(m["built_at"]) is None:
        p.append("built_at is not an ISO date/datetime")
    b = m["builder"]
    if not isinstance(b, dict) or not (b.get("script") is None or isinstance(b.get("script"), str)) \
            or "script" not in b or "git_sha" not in b or "git_dirty" not in b:
        p.append("builder must be {script, git_sha, git_dirty}")
    if not isinstance(m["sources"], list) or not m["sources"]:
        p.append("sources must be a non-empty list")
    else:
        for s in m["sources"]:
            if not isinstance(s, dict) or not s.get("name") or "as_of" not in s or "licence" not in s:
                p.append(f"source needs name, as_of, licence: {s!r}"[:200])
            elif "max_age_h" in s:
                if not has_own_limit(s) or s["max_age_h"] <= 0:
                    p.append(f"source {s['name']!r}: max_age_h must be a positive number"[:200])
                elif not isinstance(s.get("max_age_note"), str) or not s["max_age_note"].strip():
                    p.append(f"source {s['name']!r}: a source with its own max_age_h needs a max_age_note saying why"[:200])
                elif parse_when(s.get("as_of")) is None:
                    p.append(f"source {s['name']!r}: a source with its own max_age_h needs a stated as_of"[:200])
        if m["source_date"] != oldest_as_of(m["sources"]):
            p.append("source_date is not the oldest sources[].as_of")
    if not isinstance(m["feature_count"], int) or isinstance(m["feature_count"], bool) or m["feature_count"] < 0:
        p.append("feature_count must be a non-negative integer")
    if not isinstance(m["coverage"], dict) or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                                  for v in m["coverage"].values()):
        p.append("coverage must be a flat object of numbers")
    arts = m["artifacts"]
    if not isinstance(arts, list) or not arts:
        p.append("artifacts must be a non-empty list")
    else:
        for a in arts:
            if not isinstance(a, dict) or not isinstance(a.get("path"), str) or not isinstance(a.get("bytes"), int) \
                    or not (SHA_RE.match(str(a.get("sha256", ""))) or _header_verified(a)):
                p.append(f"artifact needs path, bytes, sha256 (or, header-verified, sha256 null with an etag): {a!r}"[:200])
        if not p:
            if m["bytes"] != sum(a["bytes"] for a in arts):
                p.append("bytes is not the sum of artifacts[].bytes")
            if m["content_hash"] != content_hash(arts):
                p.append("content_hash does not match the artifacts")
            elif isinstance(m.get("tileset"), dict):
                # a tileset's version names its archive, so it comes from the archive file's own sha256
                ts = m["tileset"]
                want = archive_file_name(m["dataset_id"], m["version"]) if VERSION_RE.match(str(m["version"])) else None
                if ts.get("file") != want:
                    p.append(f"tileset.file {ts.get('file')!r} is not archive_file_name(dataset_id, version) {want!r}")
                hits = [a for a in arts if a["path"] == ts.get("file") or a["path"].endswith("/" + str(ts.get("file")))]
                if len(hits) != 1:
                    p.append(f"expected exactly one artifact for the archive {ts.get('file')!r}, found {len(hits)}")
                elif not m["version"].endswith("-" + hits[0]["sha256"][:8]):
                    p.append("version does not end with the archive's sha256 first 8 hex")
            elif not m["version"].endswith("-" + m["content_hash"].split(":", 1)[1][:8]):
                p.append("version does not end with the content hash's first 8 hex")
            if VERSION_RE.match(str(m["version"])) and parse_when(m["built_at"]) is not None \
                    and m["version"].split("-", 1)[0] != compact_time(m["built_at"]):
                p.append("version's time part is not built_at")
    g = m["guard"]
    if not isinstance(g, dict) or g.get("verdict") not in VERDICTS or not isinstance(g.get("checks"), list):
        p.append("guard must be {verdict, checks[], override_reason, reason}")
    elif m["status"] == "rejected" and g.get("verdict") != "refused":
        p.append("a rejected manifest must carry the refused guard verdict")
    elif m["status"] == "published" and g.get("verdict") not in ("first", "passed", "overridden"):
        p.append("a published manifest must carry a passing guard verdict")
    ts = m.get("tileset")
    if ts is not None:
        if not isinstance(ts, dict) or not isinstance(ts.get("sublayers"), list):
            p.append("tileset must be an object with sublayers[]")
        else:
            for sl in ts["sublayers"]:
                bc = sl.get("by_confidence") or {}
                if sum(bc.values()) != sl.get("feature_count"):
                    p.append(f"tileset sublayer {sl.get('id')}: by_confidence does not sum to feature_count")
                key = f"sublayer.{sl.get('id')}"
                if key in m["coverage"] and m["coverage"][key] != sl.get("feature_count"):
                    p.append(f"coverage {key} differs from the sublayer's feature_count")
    return p


def verify_manifest(m, files):
    """Shape problems plus: each artifact's bytes and sha256 recomputed from `files` {path_label: local_file}.
    An artifact with no local file is reported, never assumed good."""
    p = validate_manifest(m)
    if p:
        return p
    for a in m["artifacts"]:
        local = files.get(a["path"])
        if local is None:
            p.append(f"{a['path']}: no local file given to verify")
            continue
        if not os.path.exists(local):
            p.append(f"{a['path']}: file missing ({local})")
            continue
        sha, n = file_digest(local)
        if a.get("sha256") is None:
            p.append(f"{a['path']}: header-verified only (no sha256 recorded to compare)")
            continue
        if n != a["bytes"]:
            p.append(f"{a['path']}: {n} bytes on disk, manifest says {a['bytes']}")
        if sha != a["sha256"]:
            p.append(f"{a['path']}: sha256 on disk {sha[:12]}…, manifest says {a['sha256'][:12]}…")
    return p


def verify(manifest, files):
    """The name the tileset bake calls; same as verify_manifest."""
    return verify_manifest(manifest, files)


# ── the shrink guard ─────────────────────────────────────────────────────────
MIN_OVERRIDE_CHARS = 12


def _limit_for(metric, limits):
    if metric in limits:
        return limits[metric]
    if metric.startswith("sublayer.") and "feature_count" in limits:
        return limits["feature_count"]  # a sublayer is judged like the whole unless named
    return limits.get("*") if metric != "feature_count" else None


def _metric(m, metric):
    return m.get("feature_count") if metric == "feature_count" else (m.get("coverage") or {}).get(metric)


def guard(previous, candidate, limits, *, override_reason=None):
    """The shrink guard: compare a candidate build with the version now served.

    limits: {metric: max fraction it may fall}, metric = "feature_count" or a coverage key; "*" applies to
    every coverage key not named; a "sublayer.<id>" key not named takes the feature_count limit. A metric
    with no limit is recorded and not judged. A metric the previous version had and the candidate lacks
    has fallen 100%. A candidate with no features is always refused (an empty build is a broken build,
    whatever the override says).
    Returns {"verdict": "first"|"passed"|"overridden"|"refused", "checks": [...], "override_reason", "reason"}.
    override_reason: the documented override for a REAL upstream shrink — a sentence (>= 12 characters)
    saying what happened upstream; recorded in the manifest. Pure: reads only its arguments."""
    for k, v in (limits or {}).items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
            raise ValueError(f"shrink limit {k!r} must be a fraction in [0, 1]: {v!r}")
    limits = limits or {}
    ov = (override_reason or "").strip() or None
    if ov is not None and len(ov) < MIN_OVERRIDE_CHARS:
        raise ValueError("an override must say what happened upstream (one sentence)")
    if not candidate.get("feature_count"):
        prev_n = previous.get("feature_count") if previous else None
        return {"verdict": "refused", "checks": [{"metric": "feature_count", "previous": prev_n, "new": 0,
                                                  "drop": 1.0 if prev_n else None, "limit": 0.0, "ok": False}],
                "override_reason": None, "reason": "the build has no features"}
    if previous is None:
        return {"verdict": "first", "checks": [], "override_reason": None,
                "reason": "no earlier manifest: the first recorded version is the baseline"}
    metrics = ["feature_count"] + sorted(set(previous.get("coverage") or {}) | set(candidate.get("coverage") or {}))
    checks = []
    for metric in metrics:
        prev, new = _metric(previous, metric), _metric(candidate, metric)
        lim = _limit_for(metric, limits)
        if prev is None:  # a new metric: growth, nothing to compare
            checks.append({"metric": metric, "previous": None, "new": new, "drop": None, "limit": lim, "ok": True})
            continue
        new_v = 0 if new is None else new
        drop = round((prev - new_v) / prev, 4) if prev > 0 else 0.0
        checks.append({"metric": metric, "previous": prev, "new": new, "drop": drop, "limit": lim,
                       "ok": lim is None or drop <= lim})
    failed = [c for c in checks if not c["ok"]]
    if not failed:
        return {"verdict": "passed", "checks": checks, "override_reason": None, "reason": None}
    reason = "; ".join(
        f"{c['metric']} fell {c['drop']:.1%} ({c['previous']:,} -> {'absent' if c['new'] is None else format(c['new'], ',')}), "
        f"limit {c['limit']:.0%}" for c in failed)
    if ov is not None:
        return {"verdict": "overridden", "checks": checks, "override_reason": ov, "reason": reason}
    return {"verdict": "refused", "checks": checks, "override_reason": None, "reason": reason}


def apply_guard(candidate, guard_result):
    """A copy of the candidate carrying the guard's result: status "rejected" when refused, else "candidate"
    (the publisher sets "published")."""
    m = copy.deepcopy(candidate)
    m["guard"] = copy.deepcopy(guard_result)
    m["status"] = "rejected" if guard_result["verdict"] == "refused" else "candidate"
    return m


# ── git (local only) ─────────────────────────────────────────────────────────
def _git(args, cwd=ROOT):
    try:
        r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_state(cwd=ROOT):
    """(HEAD sha, working tree dirty?) — (None, None) outside a git checkout."""
    sha = _git(["rev-parse", "HEAD"], cwd)
    if not sha:
        return None, None
    st = _git(["status", "--porcelain", "--untracked-files=no"], cwd)
    return sha, (bool(st) if st is not None else None)


def _shallow_roots(cwd=ROOT):
    p = _git(["rev-parse", "--git-path", "shallow"], cwd)
    if not p:
        return set()
    p = p if os.path.isabs(p) else os.path.join(cwd, p)
    try:
        with open(p) as f:
            return {x.strip() for x in f if x.strip()}
    except OSError:
        return set()


def artifact_commit(path, cwd=ROOT, with_time=False):
    """The commit that last wrote a committed artifact (its builder's state at build time), or None.
    In a shallow clone the boundary commit looks as if it wrote every older file: it is NOT reported
    (None = unknown here; record-committed then asks the remote, see remote_commit)."""
    out = _git(["log", "-1", "--format=%H %cI", "--", path], cwd)
    if not out:
        return (None, None) if with_time else None
    sha, when = out.split(" ", 1)
    if sha in _shallow_roots(cwd):
        return (None, None) if with_time else None
    return (sha, when) if with_time else sha


def remote_commit(path, repo="mctils12-arch/voltradeai", ref="main"):
    """(sha, committed-at) of the last commit on the remote that touched `path`, through the GitHub API
    (gh). For a file older than this clone's shallow boundary. (None, None) when it cannot be asked."""
    try:
        r = subprocess.run(["gh", "api", f"repos/{repo}/commits?path={path}&sha={ref}&per_page=1",
                            "--jq", ".[0] | [.sha, .commit.committer.date] | @tsv"],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None, None
    parts = r.stdout.strip().split("\t")
    return (parts[0], parts[1]) if r.returncode == 0 and len(parts) == 2 and parts[0] else (None, None)


# ── the repo's records ───────────────────────────────────────────────────────
def load_index(path=INDEX_PATH):
    if not os.path.exists(path):
        return {"datasets": {}, "refused": {}}
    with open(path) as f:
        return json.load(f)


def load_registry(path=REGISTRY_PATH):
    with open(path) as f:
        return json.load(f)


def registry_entry(dataset_id, registry=None):
    reg = registry if registry is not None else load_registry()
    for d in reg.get("datasets", []):
        if d.get("id") == dataset_id:
            return d
    raise KeyError(f"{dataset_id} is not declared in datacore/datasets.json")


def record(manifest, index_path=INDEX_PATH, log_path=LOG_PATH):
    """Append the manifest to the version log; when it is published, make it the index's served version.
    A manifest with shape problems is refused (ValueError), never recorded."""
    p = validate_manifest(manifest)
    if p:
        raise ValueError("manifest invalid: " + "; ".join(p))
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(manifest, separators=(",", ":"), ensure_ascii=False) + "\n")
    if manifest["status"] not in ("published", "rejected"):
        return
    idx = load_index(index_path)
    did = manifest["dataset_id"]
    refused = idx.setdefault("refused", {})
    if manifest["status"] == "published":
        idx.setdefault("datasets", {})[did] = manifest
        refused.pop(did, None)  # a later published version supersedes the last refusal
    else:
        # the last refused rebuild, so the freshness table can say so until a build passes
        refused[did] = {"version": manifest["version"], "built_at": manifest["built_at"],
                        "reason": manifest["guard"].get("reason")}
    idx["datasets"] = dict(sorted(idx.get("datasets", {}).items()))
    idx["refused"] = dict(sorted(refused.items()))
    idx["_doc"] = ("The manifest (voltrade.dataset_manifest/1) of the version served for every built dataset shipped "
                   "in the repo, and the last refused rebuild of each that has one (cleared when a build passes). "
                   "Written by scripts/dataset_manifest.py record(); never hand-edited. Every manifest ever recorded, "
                   "published or rejected, is in datacore/dataset_versions.jsonl.")
    tmp = index_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(sorted(idx.items())), f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, index_path)
    write_ages(index_path)


AGE_FIELDS = ("dataset_id", "version", "built_at", "source_date", "feature_count", "count_unit", "verification")


def source_limits_of(manifest):
    """[{id, as_of, max_age_h}] for the manifest's sources that carry their own limit."""
    return [{"id": s.get("id") or s["name"], "as_of": s["as_of"], "max_age_h": s["max_age_h"]}
            for s in manifest.get("sources") or [] if has_own_limit(s)]


def _age_row(m):
    row = {f: m[f] for f in AGE_FIELDS if f in m}
    limits = source_limits_of(m)
    if limits:
        row["source_limits"] = limits
    return row


def ages_of(idx):
    """The slim view the server and the browser bundle (datacore/dataset_ages.json): only what the stale
    alarm and the status lines read, so the page does not carry every manifest's artifact list."""
    return {
        "_doc": ("Generated from datacore/dataset_manifests.json by scripts/dataset_manifest.py write_ages(); never "
                 "hand-edited. The fields shared/datasetFreshness.ts reads, per served dataset."),
        "datasets": {k: _age_row(m) for k, m in sorted((idx.get("datasets") or {}).items())},
        "refused": dict(sorted((idx.get("refused") or {}).items())),
        "last_run": dict(sorted((idx.get("last_run") or {}).items())),
    }


def write_ages(index_path=INDEX_PATH):
    path = os.path.join(os.path.dirname(index_path), "dataset_ages.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ages_of(load_index(index_path)), f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def shrink_limits(dataset_id, registry=None):
    """The dataset's declared limits (datacore/datasets.json `shrink`); a dataset without them is refused."""
    lim = registry_entry(dataset_id, registry).get("shrink")
    if not lim:
        raise KeyError(f"{dataset_id}: no `shrink` limits declared in datacore/datasets.json")
    return lim


def manifest_for_committed(dataset_id, rel_paths, *, built_at, builder_script, root=ROOT, index_path=INDEX_PATH,
                           limits=None, override_reason=None, git_sha=None, **inputs):
    """The manifest of a dataset's files AS COMMITTED (no fetch): builder.git_sha is the commit that last
    wrote the first artifact, git_dirty False (None outside git). Returns (manifest, changed): changed False
    when the served manifest already describes these exact bytes. Files that differ from the served version
    go through the shrink guard like a build; a refusal raises ValueError with the reason and records
    nothing (the bytes are already in the tree: revert them, or pass override_reason for a real shrink)."""
    prev = load_index(index_path)["datasets"].get(dataset_id)
    sha = git_sha or artifact_commit(rel_paths[0], root)
    m = build_manifest(dataset_id, [(p, os.path.join(root, p)) for p in rel_paths], built_at=built_at,
                       builder_script=builder_script, git_sha=sha, git_dirty=False if sha else None,
                       previous=prev, **inputs)
    if prev is not None and prev["content_hash"] == m["content_hash"]:
        return prev, False
    g = guard(prev, m, limits if limits is not None else ({} if prev is None else shrink_limits(dataset_id)),
              override_reason=override_reason)
    if g["verdict"] == "refused":
        raise ValueError(f"{dataset_id}: shrink guard refused the committed files: {g['reason']}")
    m = apply_guard(m, g)
    m["status"] = "published"
    return m, True


def publish_repo_build(dataset_id, candidates, *, built_at, builder_script, root=ROOT, index_path=INDEX_PATH,
                       log_path=LOG_PATH, reject_dir=None, limits=None, override_reason=None, **inputs):
    """Publish a REBUILD of a repo dataset through the shrink guard.

    candidates: [(repo_rel_path, freshly_written_tmp_file)]. The served files are untouched until the guard
    passes; then each tmp file replaces its repo path and the manifest is recorded as published. When the
    guard refuses, the candidate files are moved into reject_dir (kept, never published), the rejected
    manifest is appended to the version log with its reason, and the result says so. Returns the recorded
    manifest (its status says which happened); identical bytes return the served manifest unchanged."""
    prev = load_index(index_path)["datasets"].get(dataset_id)
    sha, dirty = git_state(root)
    m = build_manifest(dataset_id, candidates, built_at=built_at, builder_script=builder_script, git_sha=sha,
                       git_dirty=dirty, previous=prev, **inputs)
    if prev is not None and prev["content_hash"] == m["content_hash"]:
        for _, tmp in candidates:
            os.remove(tmp)
        return prev
    lim = limits if limits is not None else ({} if prev is None else shrink_limits(dataset_id))
    m = apply_guard(m, guard(prev, m, lim, override_reason=override_reason))
    if m["status"] == "rejected":
        rd = reject_dir or os.path.join(tempfile.gettempdir(), "voltrade_rejected_builds")
        dest = os.path.join(rd, dataset_id, m["version"])
        os.makedirs(dest, exist_ok=True)
        for _, tmp in candidates:
            shutil.move(tmp, os.path.join(dest, os.path.basename(tmp)))
        with open(os.path.join(dest, "manifest.json"), "w") as f:
            json.dump(m, f, indent=1, ensure_ascii=False)
        m["rejected_candidate_dir"] = dest
        record(m, index_path, log_path)
        return m
    for rel, tmp in candidates:
        os.replace(tmp, os.path.join(root, rel))
    m["status"] = "published"
    record(m, index_path, log_path)
    return m


def _iso_z(when):
    d = parse_when(when)
    return d.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if d else None


def record_committed(only=None, root=ROOT, index_path=INDEX_PATH, log_path=LOG_PATH, registry=None, ask_remote=True):
    """Record the manifest of every repo dataset whose row declares a `manifest` reader, from its files AS
    COMMITTED (no fetch, no data change). built_at "commit" = the commit that last wrote the first artifact
    (asked of the remote when this clone is too shallow to know); the manifest says so (built_at_from).
    Returns [(id, version, recorded?)]."""
    reg = registry if registry is not None else load_registry()
    out = []
    for d in reg["datasets"]:
        if d.get("storage") != "repo" or "manifest" not in d or (only and d["id"] not in only):
            continue
        inputs, built_at = inputs_from_decl(d, root)
        sha, when = artifact_commit(d["artifacts"][0], root, with_time=True)
        if sha is None and ask_remote:
            sha, when = remote_commit(d["artifacts"][0])
        if built_at is None:
            if when is None:
                raise ValueError(f"{d['id']}: built_at is 'commit' and the commit that wrote it is unknown")
            built_at, inputs["built_at_from"] = _iso_z(when), "commit"
        m, changed = manifest_for_committed(d["id"], d["artifacts"], built_at=built_at, builder_script=d.get("builder"),
                                            root=root, index_path=index_path, git_sha=sha, **inputs)
        if changed:
            record(m, index_path, log_path)
        out.append((d["id"], m["version"], changed))
    return out


def check_repo(index_path=INDEX_PATH, registry_path=REGISTRY_PATH, root=ROOT):
    """Every repo-stored dataset in the registry has a served manifest that matches the committed bytes."""
    problems = []
    idx = load_index(index_path)["datasets"]
    for d in load_registry(registry_path)["datasets"]:
        if d.get("storage") != "repo":
            continue
        m = idx.get(d["id"])
        if m is None:
            problems.append(f"{d['id']}: no manifest in {os.path.relpath(index_path, root)}")
            continue
        files = {a["path"]: os.path.join(root, a["path"]) for a in m["artifacts"]}
        problems += [f"{d['id']}: {x}" for x in verify_manifest(m, files)]
        if sorted(a["path"] for a in m["artifacts"]) != sorted(d.get("artifacts", [])):
            problems.append(f"{d['id']}: manifest artifacts differ from the registry's")
        if m["status"] != "published":
            problems.append(f"{d['id']}: the served manifest has status {m['status']}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="check a manifest's shape and its artifacts' bytes")
    v.add_argument("manifest")
    v.add_argument("--file", action="append", default=[], help="PATH_LABEL=LOCAL_FILE (default: repo path)")
    sub.add_parser("check-repo", help="every repo dataset's served manifest against its committed bytes")
    rc = sub.add_parser("record-committed", help="record manifests for declared datasets from their committed files")
    rc.add_argument("--only", action="append", default=[])
    a = ap.parse_args(argv)
    if a.cmd == "record-committed":
        for row in record_committed(only=a.only or None):
            print(json.dumps({"id": row[0], "version": row[1], "recorded": row[2]}))
        return 0
    if a.cmd == "verify":
        with open(a.manifest) as f:
            m = json.load(f)
        files = {x["path"]: os.path.join(ROOT, x["path"]) for x in m.get("artifacts", []) if isinstance(x, dict)}
        for kv in a.file:
            k, _, val = kv.partition("=")
            files[k] = val
        problems = verify_manifest(m, files)
    else:
        problems = check_repo()
    for x in problems:
        print("PROBLEM:", x)
    print("ok" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
