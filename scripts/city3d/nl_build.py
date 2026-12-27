#!/usr/bin/env python3
"""The Netherlands as 3D map tiles. Normally started by run_country.sh. Safe to stop and start again: finished work is kept.
  nl_build.py plan|run --work DIR [--box W,S,E,N] [--workers N] [--kinds brt] [--to r2|folder:DIR]
Order: list of sources -> shapes (one job per 3DBAG file) -> tiles (one job per map tile, uploaded as soon as it is done) -> index, last."""
import argparse, collections, hashlib, json, math, os, pickle, resource, shutil, sys, time, traceback
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("GDAL_NUM_THREADS", "1")
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl_shapes, nl_sources as src, nl_tiles

ZN = 2 ** 15; PREFIX = "city3d/nl/"
R2_NAMES = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_TILES_BUCKET")
TYPES = dict(bin="application/octet-stream", webp="image/webp", json="application/json")


class Folder:
    """stands in for R2 in tests"""
    def __init__(self, d): self.d = d
    def put(self, name, data, fixed=False):
        p = os.path.join(self.d, name); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".part", "wb") as f: f.write(data)
        os.replace(p + ".part", p)


class R2:
    def __init__(self):
        import boto3
        from botocore.config import Config
        v = {k: os.environ.get(k, "").strip() for k in R2_NAMES}; miss = [k for k in R2_NAMES if not v[k]]
        if miss: raise SystemExit("missing in the environment file: " + ", ".join(miss))
        self.bucket = v["R2_TILES_BUCKET"]
        self.s3 = boto3.client("s3", endpoint_url=f"https://{v['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com", aws_access_key_id=v["R2_ACCESS_KEY_ID"], aws_secret_access_key=v["R2_SECRET_ACCESS_KEY"], region_name="auto",
                               config=Config(retries=dict(max_attempts=10, mode="adaptive"), user_agent="city-splats/1.0", request_checksum_calculation="when_required", response_checksum_validation="when_required"))
    def put(self, name, data, fixed=False):
        """content-named files may be kept for ever by browsers; the index has a fixed name and is re-read"""
        self.s3.put_object(Bucket=self.bucket, Key=PREFIX + name, Body=data, ContentType=TYPES[name.rsplit(".", 1)[1]], CacheControl="public, max-age=300" if fixed else "public, max-age=31536000, immutable")


def target(to): return R2() if to == "r2" else Folder(to.split(":", 1)[1])
def used(): r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_utime + r.ru_stime
def write_json(p, d):
    with open(p + ".part", "w") as f: json.dump(d, f, separators=(",", ":"))
    os.replace(p + ".part", p)


def shapes_job(work, t):
    c0, w0, b0 = used(), time.time(), src.bytes_in; name = t["id"].replace("/", "-"); raw = src.fetch(t["url"], sha=t.get("sha"))
    got, tally = nl_shapes.shapes(raw)
    for (x, y), d in got.items():
        p = f"{work}/shapes/{x}_{y}"; os.makedirs(p, exist_ok=True)
        with open(f"{p}/{name}.part", "wb") as f: pickle.dump(d, f, 5)
        os.replace(f"{p}/{name}.part", f"{p}/{name}.pkl")
    r = dict(tally, tiles=[f"{x}_{y}" for x, y in got], cpu=round(used() - c0, 2), wall=round(time.time() - w0, 2), down=src.bytes_in - b0); write_json(f"{work}/done/shapes/{name}.json", r); return r


_inv = None
def tiles_job(work, done, x, y, kinds, to, cap):
    global _inv
    if _inv is None: _inv = json.load(open(f"{work}/inventory.json"))
    c0, w0, b0 = used(), time.time(), src.bytes_in; cache = src.Cache(f"{work}/cache", cap); near = dict(ahn=_near(_inv, x, y))
    files, notes = nl_tiles.build(x, y, f"{work}/shapes", near, cache, kinds); out = _target(to)
    for n, _, v in files.values(): out.put(n, v)
    r = dict(files={k: [n, c, len(v)] for k, (n, c, v) in files.items()}, notes=notes, cpu=round(used() - c0, 2), wall=round(time.time() - w0, 2), down=src.bytes_in - b0, mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3))
    write_json(f"{done}/{x}_{y}.json", r); return r
_out = {}
def _target(to):
    if to not in _out: _out[to] = target(to)
    return _out[to]
def _near(inv, x, y):
    mx, my = -nl_shapes.RR + (x + .5) * nl_shapes.TW, nl_shapes.RR - (y + .5) * nl_shapes.TW; a, b = nl_tiles._R.transform(mx, my); m = 1000
    return [s for s in inv["ahn"] if s["b"][0] < a + m and s["b"][2] > a - m and s["b"][1] < b + m and s["b"][3] > b - m]


def run_all(jobs, workers, label, what):
    """jobs: [(name, fn, args)] -> failures. One bad job never stops the others."""
    bad = {}; t0 = time.time(); n = 0
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=60) as p:
        fs = {p.submit(f, *a): name for name, f, a in jobs}
        for f in as_completed(fs):
            n += 1
            try: f.result()
            except Exception as e: bad[fs[f]] = f"{type(e).__name__}: {e}"[:300]
            if n % 20 == 0 or n == len(jobs):
                s = time.time() - t0; print(f"{time.strftime('%H:%M:%S')} {label}: {n} of {len(jobs)} {what}, {len(bad)} failed, about {(len(jobs) - n) * s / n / 3600:.1f} h left", flush=True)
    return bad


def boxes(a):
    if not a.box: return None
    w, s, e, n = map(float, a.box.split(",")); X = lambda lo: int((lo + 180) / 360 * ZN); Y = lambda la: int((1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * ZN); return X(w), Y(n), X(e), Y(s)


def main():
    q = argparse.ArgumentParser(); q.add_argument("do", choices=["plan", "run"]); q.add_argument("--work", required=True); q.add_argument("--box"); q.add_argument("--workers", type=int, default=0); q.add_argument("--kinds", default="brt"); q.add_argument("--to", default="r2"); q.add_argument("--cache-gb", type=float, default=60); q.add_argument("--forgive", type=int, default=0, help="publish the index even if this many jobs failed")
    a = q.parse_args(); W = a.work
    # finished tiles are remembered per destination, so a test into a folder never makes the real run skip an upload
    where = os.environ.get("R2_TILES_BUCKET", "") if a.to == "r2" else a.to; D = f"{W}/done/tiles-{hashlib.sha1((where + a.kinds).encode()).hexdigest()[:8]}"
    for d in ("done/shapes", "shapes", "cache"): os.makedirs(f"{W}/{d}", exist_ok=True)
    os.makedirs(D, exist_ok=True)
    if not os.path.exists(f"{W}/inventory.json"): print("reading the source lists ...", flush=True); print("3DBAG files, AHN sheets:", src.inventory(f"{W}/inventory.json"), flush=True)
    a.workers = a.workers or min(48, int(os.cpu_count() * 1.5), max(1, int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1.2e9)))      # half as many again as cores: jobs often wait for downloads; at most 48, out of respect for the free services
    inv = json.load(open(f"{W}/inventory.json")); box = boxes(a); bag = inv["bag"]
    if inv["edition"] != src.BAG: raise SystemExit(f"{W} was started with 3DBAG {inv['edition']}; use an empty work folder for {src.BAG}")
    if box:
        ex = nl_shapes.TW; xs, ys = nl_tiles._R.transform([-nl_shapes.RR + x * ex for x in (box[0], box[2] + 1, box[0], box[2] + 1)], [nl_shapes.RR - y * ex for y in (box[1], box[1], box[3] + 1, box[3] + 1)])
        m = 400; bag = [t for t in bag if t["b"][0] < max(xs) + m and t["b"][2] > min(xs) - m and t["b"][1] < max(ys) + m and t["b"][3] > min(ys) - m]
    left = [t for t in bag if not os.path.exists(f"{W}/done/shapes/{t['id'].replace('/', '-')}.json")]; free = shutil.disk_usage(W).free / 1e9
    print(f"3DBAG {inv['edition']}: {len(bag)} files, {len(left)} still to do; {a.workers} workers; {free:.0f} GB free disk; writing to {a.to if a.to != 'r2' else 'R2 bucket ' + (os.environ.get('R2_TILES_BUCKET') or '(not set)')}")
    if a.do == "plan":
        miss = [k for k in R2_NAMES if a.to == "r2" and not os.environ.get(k)]
        if miss: print("not ready to upload, missing in the environment file: " + ", ".join(miss))
        need = 150 if not box else 10
        if free < need: print(f"not enough disk: {need} GB wanted")
        print("dry run: nothing was built or uploaded"); return
    out = target(a.to); out.put("write_test.json", b"{}", True)      # fail now, not after hours, when the key cannot write
    if left:
        left.sort(key=lambda t: t["id"]); bad = run_all([(t["id"], shapes_job, (W, t)) for t in left], a.workers, "step 1 of 2", "3DBAG files")
        if bad: write_json(f"{W}/failed_shapes.json", bad); print("failed:", dict(list(bad.items())[:5]))
        if len(bad) > a.forgive: raise SystemExit(3)
    ready = [p for p in (f"{W}/done/shapes/{t['id'].replace('/', '-')}.json" for t in bag) if os.path.exists(p)]; want = sorted({k for p in ready for k in json.load(open(p))["tiles"]})
    want = [tuple(map(int, k.split("_"))) for k in want]
    if box: want = [(x, y) for x, y in want if box[0] <= x <= box[2] and box[1] <= y <= box[3]]
    todo = [(x, y) for x, y in want if not os.path.exists(f"{D}/{x}_{y}.json")]; todo.sort(key=lambda t: (t[1] // 8, t[0], t[1]))    # neighbours together: they share height sheets
    if todo:
        bad = run_all([(f"{x}/{y}", tiles_job, (W, D, x, y, a.kinds, a.to, a.cache_gb * 1e9)) for x, y in todo], a.workers, "step 2 of 2", "map tiles")
        if bad: write_json(f"{W}/failed_tiles.json", bad); print("failed:", dict(list(bad.items())[:5]))
        if len(bad) > a.forgive: raise SystemExit(3)
    R = {f"{x}/{y}": json.load(open(f"{D}/{x}_{y}.json"))["files"] for x, y in want if os.path.exists(f"{D}/{x}_{y}.json")}; R = {k: v for k, v in R.items() if v}
    cells = collections.defaultdict(dict)
    for k, v in R.items(): x, y = map(int, k.split("/")); cells[f"{x >> 6}_{y >> 6}"][k] = v
    parts = {}
    for k, v in cells.items():       # the same index in pieces of zoom 9, for a viewer that should not load a whole country's list
        b = json.dumps(dict(tiles=v), separators=(",", ":")).encode(); n = f"index_{k}-{hashlib.sha256(b).hexdigest()[:10]}.json"; out.put(n, b); parts[k] = [n, len(v), len(b)]
    head = dict(base="", credit=src.CREDIT, edition=inv["edition"], photo=src.PHOTO_YEAR, built=time.strftime("%Y-%m-%d"))
    test = "test_" if box and a.to == "r2" else ""      # a trial area never replaces the country's list
    out.put(test + "index_parts.json", json.dumps(dict(head, z=9, parts=parts), separators=(",", ":")).encode(), True)
    out.put(test + "index_part.json", json.dumps(dict(tiles=R), separators=(",", ":")).encode(), True); write_json(f"{W}/index_part.json", dict(tiles=R))
    print(f"finished: {len(R)} map tiles; MB", {k: round(sum(v[k][2] for v in R.values() if k in v) / 1e6, 1) for k in "brt"}, "; buildings", sum(v["b"][1] for v in R.values() if "b" in v))


if __name__ == "__main__": main()
