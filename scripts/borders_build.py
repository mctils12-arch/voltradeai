#!/usr/bin/env python3
"""
World borders and coastlines: vector-tile builder (RAW reference geography, no
predictive claim) for the /data layers "Country borders" and "State / province
borders".

WHY (owner 2026-12-27, with a photo of south-east Sweden at z6: the line "does
not follow the country or state exactly"): the country layer drew Natural
Earth 1:110m, a world outline of ~10,600 points meant for a map the size of a
postcard, so at z6 a border was one straight stroke across 100+ km of coast.
The state layer drew 1:50m and only nine countries. A sharper single file would
have been downloaded and tiled whole on every visit, so the detail ships as
zoomed vector tiles instead: the map reads only the tiles on screen.

SOURCES (Overture Maps, one monthly release). The drawn lines are OpenStreetMap
under ODbL 1.0 (commercial use allowed, credit required, and a public derived
database stays under ODbL), plus 18 state lines from geoBoundaries (CC BY 4.0,
credit required). borders.meta.json lists what the source rows themselves name:
  * divisions/division_boundary, subtype country + region, class "land": the
    border lines themselves, each once, with the ids of the two divisions and
    the source's own is_disputed flag.
  * divisions/division_area, subtype country + dependency: names, and which
    country a piece of coast belongs to. Its own coast is generalised (a node
    every ~2 km), so it is NOT drawn.
  * base/land, class "land": the OSM coastline, full detail. It comes cut into
    one-degree pieces that overlap by ~100 m; each piece is trimmed to its own
    cell here and the cut edges are dropped, so only coast is left.

NOT DRAWN: "maritime" boundary lines (12-mile limits, sea legs). The layer never
drew them, and most are straight construction lines, not something visible.

HONESTY
  * Nothing is smoothed, curved or snapped. A line is only ever THINNED
    (Douglas-Peucker: a subset of the source's own points), by at most half a
    screen pixel at every zoom (0.75 at z2 and z3, WORLD_VIEW_UNITS), and by at most ~20 m at the deepest tile (z9,
    reused for every closer zoom). Islets under ~60 m across are left out.
  * A border that really is straight (the 49th parallel, the Western Sahara
    line) stays straight.
  * A border the source marks disputed carries dis=1 and is drawn dashed. Where
    two sides claim different lines the source has both, and both are drawn.

OUTPUT
  client/public/tiles/borders_country.pmtiles  source-layer "borders":
      k "b" land border   props a, b (country names), ca, cb (ISO alpha-2), dis
      k "c" coastline     props a, ca
  client/public/tiles/borders_admin1.pmtiles   source-layer "admin1":
      props adm0 (country name), iso (alpha-2)
  client/public/tiles/borders.meta.json

ZOOM: coast and country borders from z0. State lines appear per country at the
zoom where that country's average state is ~28 px across (Texas-sized states at
z2, Slovenia's 200 municipalities at z8), so small ones never pile up as noise.

Build (about 10 min, most of it reading ~26 GB of the land theme by range):
  python3 scripts/borders_build.py [--release 2026-12-16.0] [--cache DIR]
(needs numpy, pyarrow, shapely, pmtiles: requirements-dev.txt)
"""
import argparse
import gzip
import io
import json
import math
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TILES = os.path.join(ROOT, "client", "public", "tiles")
OUT_COUNTRY = os.path.join(TILES, "borders_country.pmtiles")
OUT_ADMIN1 = os.path.join(TILES, "borders_admin1.pmtiles")
OUT_META = os.path.join(TILES, "borders.meta.json")
BUCKET = "https://overturemaps-us-west-2.s3.us-west-2.amazonaws.com"
EXTENT = 4096                # grid steps across a tile
EXTENT_DEEPEST = 8192        # the deepest tile, which every closer zoom reuses (8192 is MapLibre's own grid)
MIN_ZOOM = 0
MAX_ZOOM = 9
LAT_LIMIT = 85.0
# thinning in tile units (4096 per tile, a tile is 512 screen px): 4 = half a px
TOL_UNITS = 4.0
TOL_UNITS_DEEPEST = 2.0      # deepest tile (8192 grid): 2 = 19 m at the equator, 11 m at 55 degrees
MIN_RING_UNITS = 24.0        # an island under 3 px across at a zoom is left out of that zoom
# The whole-Earth views, where half a px gave the graphics chip more corners than the coarse outline this
# replaced (2026-12-29): {zoom: (thinning, smallest island)} = 0.6 and 0.75 px, islands from 4 px.
WORLD_VIEW_UNITS = {2: (5.0, 32.0), 3: (6.0, 32.0)}
MIN_RING_UNITS_DEEPEST = 6.0 # deepest tile (8192 grid): 57 m at the equator
BUFFER = 1 / 64              # of a tile, so a line's round caps meet across tile edges
STATE_PX = 28.0              # a state must average this many px across before its lines draw
ATTRIBUTION = "© OpenStreetMap contributors, geoBoundaries, Overture Maps Foundation"
LICENCE = "ODbL 1.0"


# ---------------------------------------------------------------- pure geometry (tested)

def to_unit(xy):
    """lon/lat (n,2) -> Web Mercator unit square, y down."""
    import numpy as np
    lat = np.clip(xy[:, 1], -LAT_LIMIT, LAT_LIMIT)
    s = np.sin(np.radians(lat))
    return np.column_stack([(xy[:, 0] + 180.0) / 360.0, 0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)])


CUT_LAT = 0.0005      # how far Overture's one-degree land pieces reach past their cell (longitude: / cos of the cell's middle)


def piece_cell(b):
    """Bounds (n,4) of land pieces -> the exact cell each was cut from, as clip limits (n,4).

    A side that does not reach the cut has no limit (+-inf): nothing was cut there. A piece reaches the
    cut when its bound sits CUT_LAT past a whole degree, which no real coast does to seven decimals on
    a side that is a straight cut."""
    import numpy as np
    out = np.tile([-np.inf, -np.inf, np.inf, np.inf], (len(b), 1))
    top, bot = np.round(b[:, 3]), np.round(b[:, 1])
    at_top, at_bot = np.abs(b[:, 3] - top - CUT_LAT) < 1e-7, np.abs(bot - b[:, 1] - CUT_LAT) < 1e-7
    out[at_top, 3], out[at_bot, 1] = top[at_top], bot[at_bot]
    row = np.where(at_top, top - 1, np.where(at_bot, bot, np.floor((b[:, 1] + b[:, 3]) / 2)))
    eps = CUT_LAT / np.cos(np.radians(np.clip(row + 0.5, -89.5, 89.5)))
    right, left = np.round(b[:, 2] - eps), np.round(b[:, 0] + eps)
    at_r, at_l = np.abs(b[:, 2] - right - eps) < 1e-6, np.abs(left - b[:, 0] - eps) < 1e-6
    out[at_r, 2], out[at_l, 0] = right[at_r], left[at_l]
    return out


def on_degree_cut(p, q):
    """Segments that lie exactly on a whole-degree meridian or parallel: the edge of a cell, not coast."""
    import numpy as np
    same_x = (p[:, 0] == q[:, 0]) & (np.round(p[:, 0]) == p[:, 0])
    same_y = (p[:, 1] == q[:, 1]) & (np.round(p[:, 1]) == p[:, 1])
    return same_x | same_y


def land_outlines(polys):
    """Land pieces (lon/lat polygons) -> coast lines: each piece's outline inside its own cell, cut edges dropped."""
    import numpy as np
    import shapely
    lim = piece_cell(shapely.bounds(polys))
    rings, pi = shapely.get_rings(polys, return_index=True)
    c, i = shapely.get_coordinates(rings, return_index=True)
    lines = shapely.linestrings(c, indices=i)
    lim = lim[pi]
    cut = np.isfinite(lim).any(axis=1)
    whole = lines[~cut]
    # an island inside the overlap of two cells is in both: keep one
    _, first = np.unique(shapely.bounds(whole).round(7), axis=0, return_index=True)
    out = [whole[np.sort(first)]]
    lines, lim = lines[cut], lim[cut]
    cells, which = np.unique(lim, axis=0, return_inverse=True)
    order = np.argsort(which.ravel(), kind="stable")
    for cell, idx in zip(cells, np.split(order, np.cumsum(np.bincount(which.ravel()))[:-1])):
        r = np.clip(cell, [-180, -90, -180, -90], [180, 90, 180, 90])
        if r[0] >= r[2] or r[1] >= r[3]:
            continue  # only the overlap past the antimeridian: the neighbouring cell has it
        part = shapely.get_parts(shapely.clip_by_rect(lines[idx], *r))
        out.append(part[shapely.get_type_id(part) == 1])
    lines = np.concatenate(out)
    c, i = shapely.get_coordinates(lines, return_index=True)
    c, i = drop_cut_edges(c.round(9), i)
    return shapely.linestrings(c, indices=i) if len(c) else np.array([], dtype=object)


def drop_cut_edges(coords, idx):
    """Lines (concatenated coords + line index) split wherever a cell edge runs. Returns (coords, line index)."""
    import numpy as np
    n = len(coords)
    if n < 2:
        return coords[:0], idx[:0]
    link = idx[1:] == idx[:-1]
    keep = link & ~on_degree_cut(coords[:-1], coords[1:])
    # a new line starts at every point whose link to the previous point is not kept
    start = np.ones(n, bool)
    start[1:] = ~keep
    line = np.cumsum(start) - 1
    ok = np.bincount(line)[line] >= 2
    _, renum = np.unique(line[ok], return_inverse=True)
    return coords[ok], renum


def state_min_zoom(area_km2, n_states):
    """First zoom at which a country's average state is STATE_PX across (512 px tiles, at 45 degrees)."""
    if not n_states or not area_km2:
        return 6
    s_km = math.sqrt(area_km2 / n_states)
    px_per_km_z0 = 512 / (40075.0 * math.cos(math.radians(45)))
    return int(min(9, max(2, math.ceil(math.log2(STATE_PX / (s_km * px_per_km_z0))))))


# ---------------------------------------------------------------- MVT (LineString only)

def _varint(v):
    out = bytearray()
    while v > 0x7F:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def _field(num, wire, payload):
    head = _varint(num << 3 | wire)
    return head + (_varint(len(payload)) + payload if wire == 2 else payload)


def _packed(vals):
    """numpy uint32 array -> packed varint bytes, vectorised."""
    import numpy as np
    v = vals.astype(np.uint64)
    cols = np.empty((len(v), 5), np.uint8)
    for i in range(5):
        cols[:, i] = (v >> np.uint64(7 * i)) & np.uint64(0x7F)
    n = np.ones(len(v), int)
    for i in range(1, 5):
        n[v >= (np.uint64(1) << np.uint64(7 * i))] = i + 1
    pos = np.arange(5)[None, :]
    cols |= ((pos < (n[:, None] - 1)).astype(np.uint8) << 7)
    return cols[pos < n[:, None]].tobytes()


def line_commands(parts):
    """MVT geometry for a multi-line: parts = list of int (n,2) arrays in tile units, no repeated points."""
    import numpy as np
    out = []
    cur = np.zeros(2, np.int64)
    for p in parts:
        d = np.diff(np.vstack([cur[None, :], p]), axis=0)
        z = ((d << 1) ^ (d >> 63)).astype(np.uint32).ravel()
        out.append(np.concatenate([[np.uint32(9)], z[:2], [np.uint32((len(p) - 1) << 3 | 2)], z[2:]]).astype(np.uint32))
        cur = p[-1]
    return np.concatenate(out)


def encode_tile(layer, feats, extent=EXTENT):
    """feats = [(props dict, [int (n,2) arrays])] -> MVT bytes (one layer, spec v2)."""
    keys, vals, body = {}, {}, b""
    for props, parts in feats:
        tags = b""
        for k, v in props.items():
            tags += _varint(keys.setdefault(k, len(keys))) + _varint(vals.setdefault((type(v).__name__, v), len(vals)))
        f = _field(2, 2, tags) + _field(3, 0, _varint(2)) + _field(4, 2, _packed(line_commands(parts)))
        body += _field(2, 2, f)
    out = _field(15, 0, _varint(2)) + _field(1, 2, layer.encode()) + body
    for k in keys:
        out += _field(3, 2, k.encode())
    for (t, v) in vals:
        out += _field(4, 2, _field(1, 2, v.encode()) if t == "str" else _field(5, 0, _varint(int(v))))
    return _field(3, 2, out + _field(5, 0, _varint(extent)))


# ---------------------------------------------------------------- tiling

def thin_units(z, deepest):
    """(grid steps across a tile, thinning, smallest island), the last two in grid steps."""
    if z == deepest:
        return EXTENT_DEEPEST, TOL_UNITS_DEEPEST, MIN_RING_UNITS_DEEPEST
    return (EXTENT, *WORLD_VIEW_UNITS.get(z, (TOL_UNITS, MIN_RING_UNITS)))


def thin(lines, z, deepest):
    """Drop what is under a pixel at zoom z and thin the rest (subset of the source's own points)."""
    import numpy as np
    import shapely
    extent, tol, ring = thin_units(z, deepest)
    unit = 1.0 / ((1 << z) * extent)
    b = shapely.bounds(lines)
    big = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) >= ring * unit
    keep = big | ~shapely.is_closed(lines)
    out = shapely.simplify(lines[keep], tol * unit, preserve_topology=False)
    return out, keep


def merged(lines, group):
    """Join touching lines of the same group, so thinning sees whole coasts, not one-degree stubs."""
    import numpy as np
    import shapely
    out, og = [], []
    order = np.argsort(group, kind="stable")
    cuts = np.flatnonzero(np.diff(group[order])) + 1
    for part in np.split(order, cuts):
        if not len(part):
            continue
        g = lines[part]
        closed = shapely.is_closed(g)
        res = [g[closed]]
        if (~closed).any():
            res.append(shapely.get_parts(shapely.line_merge(shapely.multilinestrings(g[~closed]))))
        r = np.concatenate(res)
        out.append(r)
        og.append(np.full(len(r), group[part[0]]))
    return np.concatenate(out), np.concatenate(og)


def _tile_feats(lines, group, props, z, x, y, extent):
    import numpy as np
    import shapely
    c, i = shapely.get_coordinates(lines, return_index=True)
    n = 1 << z
    q = np.empty(c.shape, np.int64)
    q[:, 0] = np.round((c[:, 0] * n - x) * extent)
    q[:, 1] = np.round((c[:, 1] * n - y) * extent)
    dup = np.zeros(len(q), bool)
    dup[1:] = (i[1:] == i[:-1]) & (q[1:] == q[:-1]).all(axis=1)
    q, i = q[~dup], i[~dup]
    by = {}
    if len(q):
        cuts = np.flatnonzero(np.diff(i)) + 1
        for a, b in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(i)]])):
            if b - a >= 2:
                by.setdefault(int(group[i[a]]), []).append(q[a:b])
    return [(props[g], parts) for g, parts in sorted(by.items())]


def cut_tiles(layer, lines, group, props, z, sink, extent=EXTENT):
    """Recursive quarter-by-quarter clip from the world down to zoom z; sink(tileid, bytes)."""
    import numpy as np
    import shapely
    from pmtiles.tile import zxy_to_tileid

    def walk(ls, gr, d, x, y):
        if not len(ls):
            return
        if d == z:
            f = _tile_feats(ls, gr, props, z, x, y, extent)
            if f:
                sink(zxy_to_tileid(z, x, y), gzip.compress(encode_tile(layer, f, extent), 9, mtime=0))
            return
        m = 1 << (d + 1)
        pad = BUFFER / (1 << z)
        b = shapely.bounds(ls)
        for cx in (2 * x, 2 * x + 1):
            for cy in (2 * y, 2 * y + 1):
                r = (cx / m - pad, cy / m - pad, (cx + 1) / m + pad, (cy + 1) / m + pad)
                hit = (b[:, 0] <= r[2]) & (b[:, 2] >= r[0]) & (b[:, 1] <= r[3]) & (b[:, 3] >= r[1])
                if not hit.any():
                    continue
                sub, sg, sb = ls[hit], gr[hit], b[hit]
                inside = (sb[:, 0] >= r[0]) & (sb[:, 2] <= r[2]) & (sb[:, 1] >= r[1]) & (sb[:, 3] <= r[3])
                part, pi = shapely.get_parts(shapely.clip_by_rect(sub[~inside], *r), return_index=True)
                lin = shapely.get_type_id(part) == 1
                walk(np.concatenate([sub[inside], part[lin]]), np.concatenate([sg[inside], sg[~inside][pi[lin]]]), d + 1, cx, cy)

    walk(lines, group, 0, 0, 0)


def write_archive(path, tiles, layer, maxzoom):
    from pmtiles.writer import Writer
    from pmtiles.tile import TileType, Compression
    with open(path, "wb") as fh:
        w = Writer(fh)
        for tid in sorted(tiles):
            w.write_tile(tid, tiles[tid])
        w.finalize(
            {"tile_type": TileType.MVT, "tile_compression": Compression.GZIP, "min_zoom": MIN_ZOOM, "max_zoom": maxzoom,
             "min_lon_e7": int(-180e7), "min_lat_e7": int(-85e7), "max_lon_e7": int(180e7), "max_lat_e7": int(85e7),
             "center_zoom": 2, "center_lon_e7": 0, "center_lat_e7": int(20e7)},
            {"vector_layers": [{"id": layer, "fields": {}}], "attribution": ATTRIBUTION})


def bake(layer, lines, group, props, minz, maxzoom, path):
    """Deepest zoom first; each shallower zoom thins the one below it. minz = first zoom per group."""
    import numpy as np
    tiles = {}
    minz = np.asarray(minz)
    for z in range(maxzoom, MIN_ZOOM - 1, -1):
        t0 = time.time()
        on = minz[group] <= z
        lines, group = lines[on], group[on]
        if not len(lines):
            break
        if z < maxzoom:
            lines, group = merged(lines, group)
        lines, keep = thin(lines, z, maxzoom)
        group = group[keep]
        n0 = len(tiles)
        cut_tiles(layer, lines, group, props, z, tiles.__setitem__, EXTENT_DEEPEST if z == maxzoom else EXTENT)
        size = sum(len(v) for v in tiles.values())
        print(f"[borders] {layer} z{z}: {len(tiles) - n0} tiles, {size / 1e6:.1f} MB so far, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    write_archive(path, tiles, layer, maxzoom)
    return len(tiles)


# ---------------------------------------------------------------- reading Overture

class _Range(io.RawIOBase):
    """A seekable read-only file over HTTP range reads."""
    def __init__(self, url, size):
        self.url, self.n, self.p = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.p

    def size(self):
        return self.n

    def seek(self, off, whence=0):
        self.p = off + (0, self.p, self.n)[whence]
        return self.p

    def read(self, n=-1):
        n = self.n - self.p if n < 0 else min(n, self.n - self.p)
        if n <= 0:
            return b""
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.p}-{self.p + n - 1}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        self.p += len(data)
        return data


def list_files(release, theme, typ):
    url = f"{BUCKET}/?list-type=2&prefix=release/{release}/theme={theme}/type={typ}/"
    with urllib.request.urlopen(url, timeout=60) as r:
        x = r.read().decode()
    return list(zip(re.findall("<Key>([^<]+)", x), map(int, re.findall("<Size>([0-9]+)", x))))


def fetch(release, theme, typ, where, columns, cache, tag):
    """Rows matching `where` {column: allowed values}, one cached parquet per source file."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    files = list_files(release, theme, typ)
    if not files:
        raise SystemExit(f"no files for {theme}/{typ} in release {release}")

    def one(job):
        i, (key, size) = job
        out = os.path.join(cache, f"{tag}_{i:03d}.parquet")
        if os.path.exists(out):
            return out
        url = f"{BUCKET}/{key}"
        md = pq.ParquetFile(_Range(url, size)).metadata
        got = []
        for g in range(md.num_row_groups):
            p = pq.ParquetFile(_Range(url, size), metadata=md)
            t = p.read_row_group(g, columns=list(where))
            m = None
            for c, vals in where.items():
                hit = pc.is_in(t[c], pa.array(vals))
                m = hit if m is None else pc.and_(m, hit)
            if pc.any(m).as_py():
                got.append(p.read_row_group(g, columns=columns).filter(m))
        if not got:
            return None
        pq.write_table(pa.concat_tables(got), out + ".tmp", compression="zstd")
        os.replace(out + ".tmp", out)
        return out

    with ThreadPoolExecutor(16) as ex:
        return [p for p in ex.map(one, enumerate(files)) if p]


def _wkb(col):
    import shapely
    return shapely.from_wkb(col.to_numpy(zero_copy_only=False))


def load_countries(paths):
    """-> list of {id, name, iso}, polygons, areas km2."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import shapely
    t = pa.concat_tables([pq.read_table(p) for p in paths])
    rows = []
    for r in t.select(["division_id", "country", "names"]).to_pylist():
        nm = r["names"] or {}
        common = nm.get("common") or []
        common = dict(common) if not isinstance(common, dict) else common
        rows.append({"id": r["division_id"], "iso": r["country"], "name": common.get("en") or nm.get("primary") or r["country"]})
    g = _wkb(t["geometry"])
    c = shapely.get_coordinates(g)
    rad = np.column_stack([np.radians(c[:, 0]) * 6371.0, np.sin(np.radians(c[:, 1])) * 6371.0])  # equal-area
    return rows, g, shapely.area(shapely.set_coordinates(g.copy(), rad))


def coast_lines(paths, countries, polys):
    """Coast in lon/lat, split into one-country runs. -> lines, country index (-1 = none within 0.5 deg)."""
    import numpy as np
    import pyarrow.parquet as pq
    import shapely
    out, own = [], []
    parts, pi = shapely.get_parts(polys, return_index=True)
    ptree = shapely.STRtree(parts)
    edges, ei = [], []
    for k, ring in zip(pi, shapely.get_exterior_ring(parts)):
        c = shapely.get_coordinates(ring)
        for a in range(0, len(c) - 1, 256):
            edges.append(shapely.linestrings(c[a:a + 257]))
            ei.append(k)
    etree, ei = shapely.STRtree(np.array(edges)), np.array(ei)
    for p in paths:
        lines = land_outlines(shapely.get_parts(_wkb(pq.read_table(p, columns=["geometry"])["geometry"])))
        if not len(lines):
            continue
        c, i = shapely.get_coordinates(lines, return_index=True)
        # where more than one country's box meets a line, cut it into short runs so each run is named on its own
        li, pj = ptree.query(lines)
        hits = np.bincount(np.unique(np.stack([li, pi[pj]]), axis=1)[0], minlength=len(lines))
        size = np.bincount(i)
        long = (hits > 1) & (size > 120)
        if long.any():
            first = np.concatenate([[0], np.cumsum(size)[:-1]])
            extra = []
            for j in np.flatnonzero(long):
                seg = c[first[j]:first[j] + size[j]]
                extra += [shapely.linestrings(seg[a:a + 101]) for a in range(0, len(seg) - 1, 100)]
            lines = np.concatenate([lines[~long], np.array(extra)])
        mid = shapely.line_interpolate_point(lines, 0.5, normalized=True)
        who = np.full(len(lines), -1)
        ptreep = shapely.STRtree(mid)
        a, b = ptreep.query(parts, predicate="intersects")
        who[b] = pi[a]
        miss = np.flatnonzero(who < 0)
        if len(miss):
            a, b = etree.query_nearest(mid[miss], max_distance=0.5, all_matches=False)
            who[miss[a]] = ei[b]
        out.append(lines)
        own.append(who)
        print(f"[borders] coast {os.path.basename(p)}: {len(lines)} lines", file=sys.stderr, flush=True)
    return np.concatenate(out), np.concatenate(own)


def project(lines):
    import shapely
    c, i = shapely.get_coordinates(lines, return_index=True)
    return shapely.linestrings(to_unit(c), indices=i)


def build(release, cache, maxzoom):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import shapely
    os.makedirs(cache, exist_ok=True)
    areas = fetch(release, "divisions", "division_area", {"subtype": ["country", "dependency"], "class": ["land"]},
                  ["division_id", "country", "names", "geometry"], cache, "area")
    bounds = fetch(release, "divisions", "division_boundary", {"subtype": ["country", "region"], "class": ["land"]},
                   ["subtype", "division_ids", "country", "is_disputed", "sources", "geometry"], cache, "bound")
    land = fetch(release, "base", "land", {"subtype": ["land"], "class": ["land"]}, ["geometry"], cache, "land")
    print("[borders] sources read", file=sys.stderr, flush=True)

    rows, polys, km2 = load_countries(areas)
    by_id = {r["id"]: r for r in rows}
    name_of = {}
    area_of = {}
    for r, a in zip(rows, km2):
        name_of.setdefault(r["iso"], r["name"])
        area_of[r["iso"]] = area_of.get(r["iso"], 0.0) + float(a)

    t = pa.concat_tables([pq.read_table(p) for p in bounds])
    geom, meta_rows = _wkb(t["geometry"]), t.drop(["geometry"]).to_pylist()

    drawn_from = {}
    for r in meta_rows:
        for x in r["sources"] or []:
            k = f"{x['dataset']} ({x['license']})"
            drawn_from[k] = drawn_from.get(k, 0) + 1

    props, index, lines, group = [], {}, [], []

    def gid(p):
        k = json.dumps(p, sort_keys=True)
        if k not in index:
            index[k] = len(props)
            props.append(p)
        return index[k]

    n_border = n_disputed = 0
    st_props, st_index, st_lines, st_group, st_ids = [], {}, [], [], {}
    for r, g in zip(meta_rows, geom):
        if r["subtype"] == "country":
            p = {"k": "b"}
            sides = [by_id.get(d) for d in (r["division_ids"] or [])]
            for s, (n, c) in zip([s for s in sides if s], (("a", "ca"), ("b", "cb"))):
                p[n], p[c] = s["name"], s["iso"]
            if r["is_disputed"]:
                p["dis"] = 1
                n_disputed += 1
            n_border += 1
            for q in shapely.get_parts(g):
                lines.append(q)
                group.append(gid(p))
        else:
            iso = r["country"]
            st_ids.setdefault(iso, set()).update(r["division_ids"] or [])
            if iso not in st_index:
                st_index[iso] = len(st_props)
                st_props.append({"adm0": name_of.get(iso) or iso or "", "iso": iso or ""})
            for q in shapely.get_parts(g):
                st_lines.append(q)
                st_group.append(st_index[iso])

    coast, own = coast_lines(land, rows, polys)
    cg = {k: gid({"k": "c", "a": rows[k]["name"], "ca": rows[k]["iso"]} if k >= 0 else {"k": "c"}) for k in np.unique(own)}
    all_lines = np.concatenate([np.array(lines), coast])
    all_group = np.concatenate([np.array(group), np.vectorize(cg.get)(own)])
    src_points = int(shapely.get_num_coordinates(all_lines).sum())
    all_lines, all_group = merged(project(all_lines), all_group)
    n1 = bake("borders", all_lines, all_group, props, np.zeros(len(props), int), maxzoom, OUT_COUNTRY)

    st_min = [state_min_zoom(area_of.get(p["iso"]), len(st_ids[p["iso"] or None])) for p in st_props]
    sl, sg = merged(project(np.array(st_lines)), np.array(st_group))
    n2 = bake("admin1", sl, sg, st_props, st_min, maxzoom, OUT_ADMIN1)

    meta = {
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "release": release, "source": "Overture Maps (OpenStreetMap)", "licence": LICENCE, "attribution": ATTRIBUTION,
        "countries": len(rows), "border_lines": n_border, "disputed_lines": n_disputed,
        "border_and_state_sources": drawn_from, "state_lines": len(st_lines), "state_countries": len(st_props), "source_points": src_points,
        "minzoom": MIN_ZOOM, "maxzoom": maxzoom, "tiles_country": n1, "tiles_admin1": n2,
        "state_minzoom": dict(sorted((p["iso"], z) for p, z in zip(st_props, st_min))),
    }
    with open(OUT_META, "w") as f:
        json.dump(meta, f, indent=1, sort_keys=False)
        f.write("\n")
    return meta


# ---------------------------------------------------------------- manifest

DATASET_ID = "borders_world"
OUT_RELS = ["client/public/tiles/borders.meta.json", "client/public/tiles/borders_admin1.pmtiles",
            "client/public/tiles/borders_country.pmtiles"]


def manifest_inputs(meta):
    """What the dataset manifest (scripts/dataset_manifest.py) records: read only from borders.meta.json."""
    as_of = str(meta["release"]).split(".")[0]
    sources = [{"id": "overture", "name": f"Overture Maps {meta['release']}: divisions and base/land (OpenStreetMap)",
                "url": "https://overturemaps.org", "as_of": as_of, "licence": LICENCE,
                "commercial_use": True, "share_alike": True, "feature_count": meta["border_lines"] + meta["state_lines"]}]
    return {"sources": sources, "licence": LICENCE, "attribution": ATTRIBUTION,
            "feature_count": meta["border_lines"] + meta["state_lines"],
            "coverage": {"countries": meta["countries"], "border_lines": meta["border_lines"],
                         "state_countries": meta["state_countries"], "state_lines": meta["state_lines"]}}


def write_committed_manifest(override_reason=None):
    """--manifest-only: record the manifest of the committed tiles + meta (no fetch, no data change)."""
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    with open(OUT_META) as f:
        meta = json.load(f)
    m, changed = dm.manifest_for_committed(DATASET_ID, OUT_RELS, built_at=meta["built_at"],
                                           builder_script="scripts/borders_build.py", override_reason=override_reason,
                                           **manifest_inputs(meta))
    if changed:
        dm.record(m)
    return m, changed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="2026-12-16.0")
    ap.add_argument("--cache", default=os.path.join(ROOT, ".cache", "borders"))
    ap.add_argument("--maxzoom", type=int, default=MAX_ZOOM)
    ap.add_argument("--manifest-only", action="store_true")
    a = ap.parse_args(argv)
    if a.manifest_only:
        m, changed = write_committed_manifest()
        print(json.dumps({"version": m["version"], "changed": changed}))
        return 0
    meta = build(a.release, a.cache, a.maxzoom)
    print(json.dumps({k: v for k, v in meta.items() if k != "state_minzoom"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
