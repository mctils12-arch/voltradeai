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
import hashlib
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
    lines = sorted(f"{a['path']}\t{a['sha256']}\n" for a in artifacts)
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


def oldest_as_of(sources):
    """The oldest stated sources[].as_of, as the source wrote it (None when no source states one)."""
    best, best_s = None, None
    for s in sources:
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


# ── the manifest ─────────────────────────────────────────────────────────────
def build_manifest(dataset_id, artifacts, *, built_at, builder_script, git_sha, git_dirty, sources, licence,
                   attribution, feature_count, coverage, previous=None, tileset=None, **extra):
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
        "version": make_version(built_at, chash),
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
    if not isinstance(b, dict) or not isinstance(b.get("script"), str) or "git_sha" not in b or "git_dirty" not in b:
        p.append("builder must be {script, git_sha, git_dirty}")
    if not isinstance(m["sources"], list) or not m["sources"]:
        p.append("sources must be a non-empty list")
    else:
        for s in m["sources"]:
            if not isinstance(s, dict) or not s.get("name") or "as_of" not in s or "licence" not in s:
                p.append(f"source needs name, as_of, licence: {s!r}"[:200])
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
                    or not SHA_RE.match(str(a.get("sha256", ""))):
                p.append(f"artifact needs path, bytes, sha256: {a!r}"[:200])
        if not p:
            if m["bytes"] != sum(a["bytes"] for a in arts):
                p.append("bytes is not the sum of artifacts[].bytes")
            if m["content_hash"] != content_hash(arts):
                p.append("content_hash does not match the artifacts")
            elif not m["version"].endswith("-" + m["content_hash"].split(":", 1)[1][:8]):
                p.append("version does not end with the content hash's first 8 hex")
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
        if n != a["bytes"]:
            p.append(f"{a['path']}: {n} bytes on disk, manifest says {a['bytes']}")
        if sha != a["sha256"]:
            p.append(f"{a['path']}: sha256 on disk {sha[:12]}…, manifest says {a['sha256'][:12]}…")
    return p


def verify(manifest, files):
    """The name the tileset bake calls; same as verify_manifest."""
    return verify_manifest(manifest, files)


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


def artifact_commit(path, cwd=ROOT):
    """The commit that last wrote a committed artifact (its builder's state at build time), or None."""
    return _git(["log", "-1", "--format=%H", "--", path], cwd) or None


# ── the repo's records ───────────────────────────────────────────────────────
def load_index(path=INDEX_PATH):
    if not os.path.exists(path):
        return {"datasets": {}}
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
    if manifest["status"] == "published":
        idx = load_index(index_path)
        idx.setdefault("datasets", {})[manifest["dataset_id"]] = manifest
        idx["datasets"] = dict(sorted(idx["datasets"].items()))
        idx["_doc"] = ("The manifest (voltrade.dataset_manifest/1) of the version served for every built dataset shipped "
                       "in the repo. Written by scripts/dataset_manifest.py record(); never hand-edited. Every manifest "
                       "ever recorded, published or rejected, is in datacore/dataset_versions.jsonl.")
        tmp = index_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(dict(sorted(idx.items())), f, indent=1, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, index_path)


def manifest_for_committed(dataset_id, rel_paths, *, built_at, builder_script, root=ROOT, index_path=INDEX_PATH, **inputs):
    """The manifest of a dataset's files AS COMMITTED (no rebuild, no data change): builder.git_sha is the
    commit that last wrote the first artifact (the build's own state), git_dirty False. Returns
    (manifest, changed): changed False when the served manifest already describes these exact bytes.
    The first manifest a dataset ever gets carries guard verdict "first" (nothing to compare with); a
    later one that differs is NOT published here — a changed artifact must come through the build's guard."""
    prev = load_index(index_path)["datasets"].get(dataset_id)
    m = build_manifest(dataset_id, [(p, os.path.join(root, p)) for p in rel_paths], built_at=built_at,
                       builder_script=builder_script, git_sha=artifact_commit(rel_paths[0], root), git_dirty=False,
                       previous=prev, **inputs)
    if prev is not None and prev["content_hash"] == m["content_hash"]:
        return prev, False
    if prev is not None:
        raise ValueError(f"{dataset_id}: the committed bytes differ from the served manifest "
                         f"({prev['version']}); rebuild through the build script so the shrink guard runs")
    m["guard"] = {"verdict": "first", "checks": [], "override_reason": None,
                  "reason": "no earlier manifest: the first recorded version is the baseline"}
    m["status"] = "published"
    return m, True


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
    a = ap.parse_args(argv)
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
