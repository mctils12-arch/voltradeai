#!/usr/bin/env python3
"""tileset_publish.py: put a baked tileset into the tiles bucket and make it the served version
(tileset sublayer contract, research/tileset_contract.md, sections 2 and 6).

    python3 scripts/tileset_publish.py <dir>/<file>.bake.json            # dry run: says what would happen
    python3 scripts/tileset_publish.py <dir>/<file>.bake.json --apply    # upload, then flip the pointer
    python3 scripts/tileset_publish.py --rollback <id> --apply           # serve the previous version again

Order of work, each step refusing rather than guessing:
  1. the archive beside the .bake.json must be the bytes the bake hashed;
  2. the manifest of the version being served (the bucket's pointer, read over its public url) is the
     "previous" the shrink guard compares against; a pointer that cannot be read is NOT "no previous":
     only a 404 is;
  3. the candidate manifest is built (scripts/dataset_manifest.py) and the shrink guard run. A refused
     candidate is written beside the archive as <file>.rejected.json and nothing is uploaded;
  4. with --apply: the archive is uploaded under its content-named key (skipped when the bucket already
     holds those exact bytes), its size is read back, the pointer being replaced is kept as
     tiles/<id>.previous.json, and only then is tiles/<id>.current.json written. The archive is in
     place before anything points at it, so a page never reads a pointer to a missing file.

A data refresh published this way needs no deploy and so no bot restart.

Bucket access (only for --apply): R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, and the bucket
name in R2_TILES_BUCKET (default voltrade-tiles). The dry run needs only R2_PUBLIC_URL, or nothing.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dataset_manifest as dm  # noqa: E402

DEFAULT_BUCKET = "voltrade-tiles"
DEFAULT_PUBLIC_BASE = "https://pub-4d65a892936747ada1c67a1f00e286c8.r2.dev"  # same default as /tiles-r2 (server/routes.ts)
USER_AGENT = "tileset-publish/1"
POINTER_CACHE = "public, max-age=60"
ARCHIVE_CACHE = "public, max-age=31536000, immutable"   # a content-named file never changes


class PublishError(Exception):
    """Publishing was refused; the message says why. Nothing was changed unless it says so."""


def pointer_key(tileset_id):
    return f"tiles/{tileset_id}.current.json"


def previous_key(tileset_id):
    return f"tiles/{tileset_id}.previous.json"


# ── the bucket, as the four calls this needs ────────────────────────────────

class PublicReader:
    """Reads the bucket over its public url (no keys). get() -> bytes, or None for a 404; anything else raises."""

    def __init__(self, base, opener=urllib.request.urlopen):
        self.base = base.rstrip("/")
        self.opener = opener

    def get(self, key):
        # the bucket's public address refuses a request with urllib's default User-Agent (403), which
        # would read as "pointer unreadable" for a tileset that was simply never published
        req = urllib.request.Request(f"{self.base}/{key}", headers={"User-Agent": USER_AGENT})
        try:
            with self.opener(req, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise PublishError(f"the bucket answered {e.code} for {key}; not treated as 'never published'") from e
        except (urllib.error.URLError, OSError) as e:
            raise PublishError(f"the bucket could not be reached for {key}: {e}") from e


class S3Bucket:
    """The write side, through boto3 (imported only when --apply runs)."""

    def __init__(self, env=os.environ):
        missing = [k for k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY") if not env.get(k)]
        if missing:
            raise PublishError(f"cannot publish: missing environment variable(s) {', '.join(missing)}")
        import boto3  # noqa: PLC0415
        from botocore.config import Config  # noqa: PLC0415
        self.bucket = env.get("R2_TILES_BUCKET") or DEFAULT_BUCKET
        self.s3 = boto3.client(
            "s3", endpoint_url=f"https://{env['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
            aws_access_key_id=env["R2_ACCESS_KEY_ID"], aws_secret_access_key=env["R2_SECRET_ACCESS_KEY"],
            region_name="auto", config=Config(retries={"max_attempts": 4, "mode": "standard"}))

    def size(self, key):
        from botocore.exceptions import ClientError  # noqa: PLC0415
        try:
            return self.s3.head_object(Bucket=self.bucket, Key=key)["ContentLength"]
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return None
            raise

    def put_file(self, key, path, content_type, cache):
        self.s3.upload_file(path, self.bucket, key, ExtraArgs={"ContentType": content_type, "CacheControl": cache})

    def put_bytes(self, key, data, content_type, cache):
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type, CacheControl=cache)


# ── the manifest ────────────────────────────────────────────────────────────

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bake(bake_json_path):
    """The bake's facts and the archive beside them, checked against each other."""
    with open(bake_json_path, encoding="utf-8") as fh:
        bake = json.load(fh)
    archive = os.path.join(os.path.dirname(os.path.abspath(bake_json_path)), bake["file"])
    if not os.path.exists(archive):
        raise PublishError(f"{archive} is missing")
    if os.path.getsize(archive) != bake["bytes"] or sha256_file(archive) != bake["sha256"]:
        raise PublishError(f"{bake['file']} is not the bytes the bake recorded; bake again")
    if bake["file"] != dm.archive_file_name(bake["id"], bake["version"]):
        raise PublishError(f"{bake['file']} is not the file name of version {bake['version']}")
    return bake, archive


def shrink_limits(bake):
    """{metric: fraction} for the guard: each sublayer's own `shrink`, its feature_count limit also guarding that sublayer."""
    limits = {}
    for sub in bake["sublayers"]:
        for metric, frac in (sub.get("shrink") or {}).items():
            if metric == "feature_count":
                limits[f"sublayer.{sub['id']}"] = frac
                limits["feature_count"] = min(frac, limits.get("feature_count", 1.0))
            else:
                limits[metric] = frac
    return limits


def candidate_manifest(bake, archive, previous, bucket_name, git=None):
    """The candidate (status "candidate", guard not yet run) for a baked tileset."""
    sha, dirty = git if git is not None else dm.git_state()
    coverage = {}
    for sub in bake["sublayers"]:
        coverage[f"sublayer.{sub['id']}"] = sub["feature_count"]
    for s in bake["sources"]:
        coverage[f"by_source.{s['id']}"] = s["feature_count"]
    tileset = {
        "contract": bake["contract"], "file": bake["file"], "bounds": bake["bounds"],
        "minzoom": bake["minzoom"], "maxzoom": bake["maxzoom"],
        "sublayers": [{k: sub[k] for k in ("id", "geometry", "feature_count", "fields", "by_confidence", "by_source",
                                            "zoom_table", "max_age_h", "rebuild_every_h") if k in sub}
                      for sub in bake["sublayers"]],
        "validated_features": bake["validated_features"], "rejected_features": bake["rejected_features"],
    }
    licences = []
    for s in bake["sources"]:
        if s["licence"] not in licences:
            licences.append(s["licence"])
    return dm.build_manifest(
        bake["id"], [(f"r2:{bucket_name}/tiles/{bake['file']}", archive)],
        built_at=bake["built_at"], builder_script=bake["builder"], git_sha=sha, git_dirty=dirty,
        sources=bake["sources"], licence="; ".join(licences), attribution=bake["attribution"],
        feature_count=bake["validated_features"], coverage=coverage, previous=previous,
        tileset=tileset, version=bake["version"])


def read_previous(reader, tileset_id):
    """The manifest being served, or None when the tileset was never published. A pointer that is not a
    manifest for this tileset is refused: the guard must not run against the wrong baseline."""
    raw = reader.get(pointer_key(tileset_id))
    if raw is None:
        return None
    try:
        m = json.loads(raw)
    except ValueError as e:
        raise PublishError(f"the served pointer for {tileset_id} is not JSON; fix or remove it by hand first") from e
    if not isinstance(m, dict) or m.get("dataset_id") != tileset_id or m.get("status") != "published":
        raise PublishError(f"the served pointer for {tileset_id} is not a published manifest of it")
    return m


def plan(bake_json_path, reader, bucket_name=DEFAULT_BUCKET, override_reason=None, git=None):
    """Everything short of writing: returns (manifest, archive path, previous manifest).
    The manifest's status is "candidate" (may be published) or "rejected" (the guard refused it)."""
    bake, archive = load_bake(bake_json_path)
    previous = read_previous(reader, bake["id"])
    if previous is not None and previous.get("version") == bake["version"]:
        raise PublishError(f"version {bake['version']} is already the served version")
    cand = candidate_manifest(bake, archive, previous, bucket_name, git=git)
    result = dm.guard(previous, cand, shrink_limits(bake), override_reason=override_reason)
    return dm.apply_guard(cand, result), archive, previous


def publish(manifest, archive, previous, bucket, reader):
    """Upload, keep the replaced pointer, flip. Returns the published manifest."""
    if manifest["status"] != "candidate":
        raise PublishError(f"a manifest with status {manifest['status']} is not published")
    key = f"tiles/{manifest['tileset']['file']}"
    size = os.path.getsize(archive)
    if bucket.size(key) != size:
        bucket.put_file(key, archive, "application/octet-stream", ARCHIVE_CACHE)
    if bucket.size(key) != size:
        raise PublishError(f"{key} is not {size:,} bytes in the bucket after the upload; the pointer was NOT changed")
    out = dict(manifest, status="published")
    problems = dm.validate_manifest(out)
    if problems:
        raise PublishError("manifest invalid, pointer NOT changed: " + "; ".join(problems))
    if previous is not None:
        bucket.put_bytes(previous_key(out["dataset_id"]), json.dumps(previous, indent=1).encode(), "application/json", POINTER_CACHE)
    bucket.put_bytes(pointer_key(out["dataset_id"]), json.dumps(out, indent=1).encode(), "application/json", POINTER_CACHE)
    back = read_previous(reader, out["dataset_id"])
    if not back or back.get("version") != out["version"]:
        raise PublishError(f"the pointer was written but reads back as {back and back.get('version')}; check the bucket")
    return out


def rollback(tileset_id, bucket, reader):
    """Serve the previous version again. The version rolled away from becomes the new 'previous'."""
    raw = reader.get(previous_key(tileset_id))
    if raw is None:
        raise PublishError(f"{tileset_id} has no previous version in the bucket")
    prev = json.loads(raw)
    if prev.get("dataset_id") != tileset_id or prev.get("status") != "published":
        raise PublishError("the kept previous pointer is not a published manifest of this tileset")
    key = f"tiles/{prev['tileset']['file']}"
    if bucket.size(key) is None:
        raise PublishError(f"{key} is no longer in the bucket; cannot roll back to it")
    current = read_previous(reader, tileset_id)
    bucket.put_bytes(pointer_key(tileset_id), json.dumps(prev, indent=1).encode(), "application/json", POINTER_CACHE)
    if current is not None:
        bucket.put_bytes(previous_key(tileset_id), json.dumps(current, indent=1).encode(), "application/json", POINTER_CACHE)
    return prev


def guard_words(manifest):
    g = manifest["guard"]
    lines = [f"shrink guard: {g['verdict']}" + (f" ({g['reason']})" if g.get("reason") else "")]
    for c in g.get("checks") or []:
        if c.get("previous") is not None:
            lines.append(f"  {c['metric']}: {c['previous']:,} -> {'absent' if c['new'] is None else format(c['new'], ',')}"
                         + ("" if c["ok"] else "  REFUSED"))
    return "\n".join(lines)


def main(argv=None, env=os.environ):
    ap = argparse.ArgumentParser(description="Publish a baked tileset, or roll one back.")
    ap.add_argument("bake_json", nargs="?", help="the <file>.bake.json written by scripts/tileset_bake.py")
    ap.add_argument("--apply", action="store_true", help="write to the bucket (without it: a dry run)")
    ap.add_argument("--allow-shrink", metavar="REASON", help="publish although the guard's limit is exceeded: one sentence saying what happened upstream")
    ap.add_argument("--rollback", metavar="ID", help="serve the previous version of this tileset again")
    args = ap.parse_args(argv)
    reader = PublicReader(env.get("R2_PUBLIC_URL") or DEFAULT_PUBLIC_BASE)
    try:
        if args.rollback:
            if not args.apply:
                print(f"dry run: would point {pointer_key(args.rollback)} back at the kept previous version")
                return 0
            m = rollback(args.rollback, S3Bucket(env), reader)
            print(f"rolled back: {args.rollback} now serves {m['version']}")
            return 0
        if not args.bake_json:
            ap.error("give a .bake.json, or --rollback ID")
        manifest, archive, previous = plan(args.bake_json, reader, env.get("R2_TILES_BUCKET") or DEFAULT_BUCKET, args.allow_shrink)
        print(f"{manifest['dataset_id']} {manifest['version']}: {manifest['feature_count']:,} features, {manifest['bytes']:,} bytes")
        print(f"served now: {previous['version'] if previous else 'nothing (first publication)'}")
        print(guard_words(manifest))
        if manifest["status"] == "rejected":
            out = archive.replace(".pmtiles", ".rejected.json")
            with open(out, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, indent=1)
            print(f"REFUSED by the shrink guard; nothing uploaded; the served version is unchanged. Kept: {out}", file=sys.stderr)
            return 1
        if not args.apply:
            print("dry run: nothing written. Re-run with --apply to upload and flip the pointer.")
            return 0
        done = publish(manifest, archive, previous, S3Bucket(env), reader)
        print(f"published: {pointer_key(done['dataset_id'])} -> {done['tileset']['file']}")
        return 0
    except PublishError as e:
        print(f"PUBLISH REFUSED: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
