#!/usr/bin/env python3
"""Trees for a place built by open_buildings.py, measured by a public laser scan.

    python3 scan_trees.py PLACE --cache FOLDER [--out ../../client/public/city3d] [--only x/y,x/y]

A tree is what the scan saw standing 2.5 to 40 m above its own ground, outside every building's outline, where a good
share of the light pulses came back more than once: they pass through leaves, not through walls, cars or awnings. Raised
tracks and bridges are open work too, so what stands on a bridge of Overture's transportation theme is left out: the
cache needs PLACE_segment_RELEASE.jsonl, its segments with an is_bridge flag, as GeoJSON lines.
Writes "t" files (read by treeTile.ts, same format as build.py) and adds them to index.json. Scans are streamed from the
USGS 3D Elevation Program's public bucket (public domain); --cache holds the outlines open_buildings.py reads.
"""
import argparse
import concurrent.futures as cf
import gzip
import hashlib
import io
import json
import os
import struct
import time
import urllib.request

import numpy as np
import shapely
import shapely.ops
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from shapely.geometry import shape

from open_buildings import NG, PLACES, RELEASE, RR, ZN, ground_grid, mx, my, polys, read_rows

SCANS = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/"
# ground: ground classes (18 is ground where two flight lines overlap); other: everything not sorted further
SCAN = {"new-york": {"ept": SCANS + "NY_NewYorkCity/", "depth": 7, "ground": (2, 18), "other": (1, 17, 3, 4, 5)}}
CELLS = 500
LOW_M, HIGH_M, MARGIN_M = 2.5, 40.0, 1.6
THROUGH = 0.28  # of the pulses around a spot, this share has to come back more than once
NONE = -32000
# half the width of a bridge that carries one of these, metres; two carriageways are two lines
DECK_M = {"motorway": 15, "trunk": 14, "primary": 13, "secondary": 11, "tertiary": 9, "motorway_link": 8, "footway": 4, "path": 4, "cycleway": 4, "steps": 4}


def fetch(url):
    for turn in range(6):
        try:
            return urllib.request.urlopen(url, timeout=90).read()
        except Exception:
            if turn == 5:
                raise
            time.sleep(1 + turn)


def flat(a):
    """degrees to mercator metres"""
    return np.column_stack([RR * a[:, 0] / 180, RR / np.pi * np.log(np.tan(np.pi / 4 + np.radians(a[:, 1]) / 2))])


def corner(tx, ty):
    """west and south edge of a z15 tile, mercator metres"""
    return tx * 2 * RR / ZN - RR, RR - (ty + 1) * 2 * RR / ZN


def blocks(scan, box):
    """names of the scan's blocks that touch box, down to the wanted depth"""
    b = json.loads(fetch(scan["ept"] + "ept.json"))["bounds"]
    side = b[3] - b[0]

    def hit(key):
        d, i, j = key[:3]
        s = side / 2 ** d
        x, y = b[0] + i * s, b[1] + j * s
        return d <= scan["depth"] and x < box[2] and x + s > box[0] and y < box[3] and y + s > box[1]

    keys, todo, seen = {}, ["0-0-0-0"], set()
    while todo:
        with cf.ThreadPoolExecutor(16) as ex:
            pages = list(ex.map(lambda h: json.loads(fetch(scan["ept"] + f"ept-hierarchy/{h}.json")), todo))
        seen.update(todo)
        todo = []
        for page in pages:
            for name, n in page.items():
                if hit(tuple(map(int, name.split("-")))):
                    if n == -1 and name not in seen:
                        todo.append(name)
                    elif n > 0:
                        keys[name] = n
    return keys


def read_block(args):
    """one block as what it says about each cell: lowest ground, highest other, pulses, pulses that came back more than once"""
    import laspy
    url, grid, ground, other = args
    x0, y0, cell, nx, ny = grid
    p = laspy.read(io.BytesIO(fetch(url)))
    i, j = np.floor((np.asarray(p.x) - x0) / cell).astype("i8"), np.floor((np.asarray(p.y) - y0) / cell).astype("i8")
    z, c, r = np.asarray(p.z), np.asarray(p.classification), np.asarray(p.number_of_returns)
    ok = (i >= 0) & (j >= 0) & (i < nx) & (j < ny) & (z > -20) & (z < 600)
    at, z = (j * nx + i)[ok], np.round(z[ok] * 10).astype("i2")
    g, o, many = np.isin(c[ok], ground), np.isin(c[ok], other), r[ok] > 1
    ids, inv = np.unique(at, return_inverse=True)
    low, high = np.full(len(ids), 32000, "i2"), np.full(len(ids), NONE, "i2")
    np.minimum.at(low, inv[g], z[g])
    np.maximum.at(high, inv[o], z[o])
    return ids, low, high, np.bincount(inv, minlength=len(ids)).astype("u2"), np.bincount(inv, many, len(ids)).astype("u2")


def canopy(ground, high, pulses, many, built):
    """heights of trees above the ground in metres, 0 where there is none (decimetre grids in, `built` true on and beside buildings)"""
    known = ground < 32000
    g = ground.astype("f4")
    if known.any() and not known.all():
        g = g[tuple(ndi.distance_transform_edt(~known, return_distances=False, return_indices=True))]
    g = ndi.minimum_filter(g, 3)
    up = (high - g) / 10
    through = ndi.uniform_filter(many.astype("f4"), 5) / np.maximum(ndi.uniform_filter(pulses.astype("f4"), 5), 1e-3)
    t = np.where((high > NONE) & ~built & (up > LOW_M) & (up < HIGH_M) & (through > THROUGH), up, 0).astype("f4")
    t[~ndi.binary_opening(t > 0, np.ones((2, 2)))] = 0  # one cell wide along a building: its own edge, where the outline is a little off
    near = ndi.uniform_filter((t > 0).astype("f4"), 3)
    t[near < 0.3] = 0  # a post, a wire, a sign
    t = np.where((t == 0) & ~built & (near > 0.6), ndi.maximum_filter(t, 3) * 0.9, t)  # a gap the scan skipped inside a crown
    # one hit far over its neighbours is a bird or a crane
    return np.minimum(t, ndi.median_filter(ndi.maximum_filter(t, 3), 5) + 3)


def bridges(place, cache):
    """outlines (mercator metres) of every raised track and bridge deck"""
    out = []
    with open(os.path.join(cache, f"{place}_segment_{RELEASE}.jsonl"), encoding="utf-8") as f:
        for r in map(json.loads, f):
            p, line = r["properties"], shape(r["geometry"])
            k = 1 / np.cos(np.radians(line.centroid.y))
            line = shapely.transform(line, flat)
            for flag in (p.get("road_flags") or []) + (p.get("rail_flags") or []):
                if "is_bridge" in (flag["values"] or []):
                    a, b = flag.get("between") or (0, 1)
                    part = shapely.ops.substring(line, a, b, normalized=True)
                    out += polys(part.buffer(k * (7 if p["subtype"] == "rail" else DECK_M.get(p["class"], 7)), cap_style="flat"))
    return out


def built_mask(outlines, tree, tx, ty, edge_m):
    """cells on a building or within MARGIN_M of one"""
    x, y = corner(tx, ty)
    size, k = 2 * RR / ZN, 2
    im = Image.new("1", (CELLS * k, CELLS * k))
    d = ImageDraw.Draw(im)
    for i in tree.query(shapely.box(x - 60, y - 60, x + size + 60, y + size + 60)):
        d.polygon([((a - x) / size * CELLS * k, (b - y) / size * CELLS * k) for a, b in outlines[i].exterior.coords], fill=1, outline=1)
    return ndi.binary_dilation(np.asarray(im), iterations=max(1, round(MARGIN_M * CELLS * k / edge_m))).reshape(CELLS, k, CELLS, k).any(axis=(1, 3))


def pack_trees(height, ground, units_per_m):
    """a "t" file, or None when there is next to nothing in it; ground: metres, NG x NG, south row first"""
    q = (np.clip(np.round(height), 0, 51) * 5).astype("u1")
    n = int((q > 0).sum())
    if n <= 20:
        return None, 0
    return gzip.compress(struct.pack("<4sHHd", b"VTT1", NG, CELLS, units_per_m) + np.round(np.asarray(ground) * 10).astype("<i2").tobytes() + q.tobytes(), 9, mtime=0), n


def main():
    a = argparse.ArgumentParser()
    a.add_argument("place", choices=sorted(SCAN))
    a.add_argument("--cache", required=True)
    a.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../client/public/city3d"))
    a.add_argument("--only", default="")
    a = a.parse_args()
    scan, index = SCAN[a.place], json.load(open(f"{a.out}/index.json"))
    w, s, e, n = PLACES[a.place]["box"]
    inside = lambda t: mx(w) - 2000 < corner(*t)[0] < mx(e) + 2000 and my(s) - 2000 < corner(*t)[1] < my(n) + 2000
    tiles = [tuple(map(int, t.split("/"))) for t in (a.only.split(",") if a.only else index["tiles"])]
    tiles = sorted(t for t in tiles if inside(t))
    x_lo, x_hi, y_lo, y_hi = min(t[0] for t in tiles), max(t[0] for t in tiles), min(t[1] for t in tiles), max(t[1] for t in tiles)
    x0, y0 = corner(x_lo, y_hi)
    nx, ny = (x_hi - x_lo + 1) * CELLS, (y_hi - y_lo + 1) * CELLS
    cell = 2 * RR / ZN / CELLS
    keys = blocks(scan, (x0, y0, x0 + nx * cell, y0 + ny * cell))
    print(len(tiles), "tiles,", len(keys), "blocks,", round(sum(keys.values()) / 1e6), "M points", flush=True)
    low, high = np.full(nx * ny, 32000, "i2"), np.full(nx * ny, NONE, "i2")
    pulses, many = np.zeros(nx * ny, "u2"), np.zeros(nx * ny, "u2")
    t0, jobs = time.time(), [(f"{scan['ept']}ept-data/{k}.laz", (x0, y0, cell, nx, ny), scan["ground"], scan["other"]) for k in keys]
    with cf.ProcessPoolExecutor(int(os.environ.get("JOBS", 3 * (os.cpu_count() or 2)))) as ex:
        for i, (ids, lo, hi, p, m) in enumerate(ex.map(read_block, jobs, chunksize=4), 1):
            low[ids], high[ids] = np.minimum(low[ids], lo), np.maximum(high[ids], hi)
            pulses[ids] += p
            many[ids] += m
            if i % 500 == 0:
                print(i, round(time.time() - t0), "s", flush=True)
    low, high, pulses, many = (v.reshape(ny, nx) for v in (low, high, pulses, many))
    outlines = []
    for r in read_rows(a.place, a.cache)[0]:
        outlines += polys(shapely.transform(shapely.make_valid(shape(r["geometry"])), flat))
    outlines += bridges(a.place, a.cache)
    tree, size, total = shapely.STRtree(outlines), 0, 0

    def one(tile):
        tx, ty = tile
        i, j = (tx - x_lo) * CELLS, (y_hi - ty) * CELLS
        cut = (slice(j, j + CELLS), slice(i, i + CELLS))
        k = np.cos(np.arctan(np.sinh(np.pi * (1 - 2 * (ty + 0.5) / ZN))))
        built = built_mask(outlines, tree, tx, ty, 2 * RR / ZN * k)
        return pack_trees(canopy(low[cut], high[cut], pulses[cut], many[cut], built), ground_grid(a.cache, tx, ty), 1 / (2 * RR * k))

    with cf.ThreadPoolExecutor(os.cpu_count()) as ex:
        made = dict(zip(tiles, ex.map(one, tiles)))
    for (tx, ty), (data, count) in made.items():
        kept = index["tiles"].setdefault(f"{tx}/{ty}", {})
        old = kept.pop("t", None)
        name = data and f"{tx}_{ty}_t-{hashlib.sha256(data).hexdigest()[:10]}.bin"
        if old and old[0] != name and os.path.exists(f"{a.out}/{old[0]}"):
            os.remove(f"{a.out}/{old[0]}")
        if data:
            with open(f"{a.out}/{name}", "wb") as f:
                f.write(data)
            kept["t"] = [name, count, len(data)]
            size, total = size + len(data), total + count
    json.dump(index, open(f"{a.out}/index.json", "w"), separators=(",", ":"))
    print(round(size / 1e6, 1), "MB,", total, "tree cells,", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
