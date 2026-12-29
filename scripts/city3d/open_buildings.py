#!/usr/bin/env python3
"""3D city tiles for a place with no laser scan or roof photo of its own: the Overture Maps buildings.

    python3 open_buildings.py PLACE --cache FOLDER [--out ../../client/public/city3d]

Outlines, parts (setbacks, spires) and heights come from Overture's buildings theme, which is mostly OpenStreetMap
(ODbL, share-alike), so every building goes into the "o" files, apart from other areas' own data. No roof photos and
no trees (scan_trees.py adds those where there is a scan): roofs are drawn plain. Ground: Terrain Tiles on AWS. Same file format as build.py (read by meshTile.ts).
Needs numpy, scipy, pillow, shapely, and the outlines from Overture's downloader (it prints the two commands).
"""
import argparse
import collections
import colorsys
import gzip
import hashlib
import json
import math
import os
import struct
import urllib.request

import numpy as np
import shapely
import shapely.affinity
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, shape

import landmarks
import solid_tile

RELEASE = "2026-12-16.0"
DEM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
RR, ZN, NG = 20037508.342789244, 2 ** 15, 33
FLOOR_M, BURY_M, PODIUM_M = 3.3, 3.0, 20
# Towers at Canary Wharf whose height is missing or wrong in the source, metres over the street: published by the Council on Vertical
# Urbanism ("published"), else read off Matt Brown's aerial photos of July 8, 2026 (within about 3 m of the published ones).
HEIGHTS = {
    "48368bf5-55ba-41c3-a258-75d51b54dc60": 233.2,  # Landmark Pinnacle, published
    "b0939932-881e-4c5c-8797-8a0a91c38f5c": 219.8,  # Newfoundland, published
    "892661e0-dc5c-4c0f-b70f-d590a1f41377": 215.8,  # Aspen, published
    "e18d7e8a-1633-4c46-abd3-bcdb5e9aab29": 214.5,  # Valiant Tower, published, and its two parts
    "3c35398a-daef-3b2e-8893-3e4dd713c70a": 214.5,
    "9df1696d-ac87-3a2f-8832-82e95f4248f7": 208,
    "926104a9-6e3c-4c0e-847e-4ce89ca1005e": 187.2,  # Wardian, published, and the lower of the pair
    "c1aa1eca-62fe-49cc-86ac-ca2f06d625ec": 169,
    "0f1d8bfa-654a-40b3-a4a1-624eec65d071": 194,
    "207561e0-862a-4afb-9e96-615ffffec8ba": 145,
    "df7ce21f-41f6-4c43-8338-0361af031f86": 121,
    "55529b60-0de4-477d-957f-8278f55a225f": 119,
    "abbf168e-bd47-4658-80c5-cb0f5d2da0e2": 104,
    "362eb072-7da0-4b30-a066-b34b7036398f": 83,
    "44d6fcce-172b-4d76-a1c9-013d90c0a0fa": 20,  # the foot of 8 Canada Square, whose tower is an outline of its own
    "3fd45293-7399-325f-96b3-64c1646046be": 328.9,  # 3 World Trade Center's top, published: the source counts masts that were never built
    "162a9010-f6fe-3ff8-80ff-83ab6b320221": 297.7,  # 4 World Trade Center, published
    # New York towers still going up, listed at their finished height: about how high they stood in December 2026. Look again each release of the source.
    "6b866d52-0bec-433a-b189-aa300a8b8426": 25,  # 2 World Trade Center (373.7 when done, 2031)
    "a1f728b8-882a-4323-8845-5a9001a0472f": 165,  # 740 Eighth Avenue (314 when done, 2028)
    "ffec60a8-2077-431d-ae3b-56758ef8f776": 60,  # 343 Madison Avenue (257 when done)
}
# Towers drawn in the source as wide as their whole block: where the tower itself stands (lng, lat), and how high the rest is, off the same photos.
WINGS = {
    "12b707fc-a45c-4558-98fc-88e1146fd0ad": ([(-0.018194, 51.503688), (-0.017661, 51.503631), (-0.017466, 51.504339), (-0.018, 51.504396)], 113),  # 25 Canada Square
    "25c810fb-17d0-4331-9c9a-6cc5f5bb8042": ([(-0.021221, 51.503022), (-0.020201, 51.502915), (-0.020085, 51.503341), (-0.021106, 51.503448)], 42),  # 25 Bank Street
}
GUESS_MAX = 30  # what stands taller is nearly always listed: a guess taken from the towers next door makes a tower that is not there
# west, south, east, north; pal: wall colours by height class
PLACES = {
    "new-york": {
        "box": (-74.03, 40.68, -73.90, 40.88),
        "low": ["#7d4a3a", "#8a5a47", "#6e4537", "#9a7259", "#a08468", "#8b7460", "#b09a7c", "#76604f", "#a99a86", "#93664e", "#5f4a40", "#bdb09a", "#9c8a75", "#84503f"],
        "mid": ["#8c6049", "#a3876a", "#97755a", "#b3a085", "#7c5646", "#a8977f", "#bcae96", "#8e7a66", "#9b6b52", "#c4b8a3", "#867262", "#ad9272"],
        "tall": ["#b5a88f", "#56707f", "#a38a6c", "#5f7c83", "#bdb29c", "#43586a", "#8f6b55", "#5f5246", "#7d92a0", "#33393e", "#aa9a7e", "#6b8583"],
        "glass": ["#6f8ea3", "#4f7391", "#7c9aa0", "#55656f", "#8fa9b6", "#3d4a54", "#64888a"],
    },
    "london": {
        "box": (-0.21, 51.465, 0.02, 51.55),
        "low": ["#b59a72", "#a98c66", "#c4ae8a", "#9a5f4a", "#8f5946", "#e2dccf", "#d8cfbd", "#a67d60"],
        "mid": ["#b8a285", "#a06a54", "#cfc4b0", "#d9d2c4", "#a8a49c", "#b39271", "#c5bcae", "#8f8a84"],
        "tall": ["#9fb0bd", "#b4c0c8", "#8a9cab", "#c3c4c0", "#a7aeb2", "#7f94a6", "#cbc7bd", "#93a7b5"],
        "glass": ["#7f97a6", "#5f7f95", "#8ba3a6", "#66757e", "#97adb8"],
    },
}
NAMED = {"white": "#ffffff", "black": "#222222", "grey": "#8c8c8c", "gray": "#8c8c8c", "red": "#a04438", "brown": "#7a5540", "beige": "#d9ccb0",
         "yellow": "#c8b070", "blue": "#6f8ca8", "green": "#6f8a74", "silver": "#b8bec2", "tan": "#c8b08c", "orange": "#b87848"}
MADE = {"brick": 1, "cement_block": 3, "glass": 2, "concrete": 3, "metal": 4, "stone": 5, "limestone": 5, "sandstone": 5, "marble": 5, "plaster": 6}
BARE = 4  # style bit: no aerial photo on this roof
KNOWN = 8  # style bit: the bytes after the glass share are wall type + 1, material, and whether the colour is the source's own
MATERIAL = {"brick": "#9b5f4a", "stone": "#c9bfa9", "limestone": "#cdc3ae", "sandstone": "#c2a47c", "concrete": "#b0aca4", "plaster": "#dcd5c6",
            "metal": "#a9b2b8", "wood": "#a98b66", "glass": "#8ea6b8", "marble": "#e0dcd2"}


def mx(lng):
    return RR * lng / 180


def my(lat):
    return RR / math.pi * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def rgb(s):
    """'#a04438' or a plain colour name as three numbers, else None; pulled in from pure white, black and neon."""
    s = NAMED.get((s or "").strip().lower(), (s or "").strip())
    if len(s) == 4 and s[0] == "#":
        s = "#" + "".join(c * 2 for c in s[1:])
    try:
        c = [int(s[i:i + 2], 16) for i in (1, 3, 5)] if s[:1] == "#" and len(s) == 7 else None
    except ValueError:
        return None
    if not c:
        return None
    h, l, a = colorsys.rgb_to_hls(*[v / 255 for v in c])
    return [round(v * 255) for v in colorsys.hls_to_rgb(h, min(max(l, .22), .88), min(a, .5))]


def misread(r, h, n):
    """A height nobody measured on the spot, against floors somebody counted. Heights a program read off a satellite picture come
    out far too low for towers (27 m for the 75 floors of Landmark Pinnacle); a scan can be older than what stands there now."""
    by = next((s.get("dataset") for s in r.get("sources") or [] if s.get("property") == "/properties/height"), None)
    return bool(by) and 6 <= n <= 200 and (by == "Microsoft ML Buildings" or h < 2 * n)


def height_of(r):
    """(metres, how it is known) of one row: its height, else its floors, else (None, 'guess')."""
    h, n = r.get("height"), r.get("num_floors")
    if r.get("id") in HEIGHTS:
        return HEIGHTS[r["id"]], "height"
    if h and 1.5 <= h <= 900 and not misread(r, h, n or 0):
        return float(h), "height"
    if n and 0 < n <= 200:
        return n * FLOOR_M + 1.0, "floors"
    return None, "guess"


def size_class(area):
    return 0 if area < 40 else 1 if area < 160 else 2 if area < 700 else 3


def guess_heights(xy, area, known):
    """The typical height of the eight nearest known buildings of the same size class (within 400 m), else of that class."""
    out, cls = np.array([math.nan if k is None else k for k in known], float), np.array([size_class(a) for a in area])
    for c in range(4):
        have, want = (cls == c) & ~np.isnan(out), (cls == c) & np.isnan(out)
        if not want.any():
            continue
        plain = float(np.median(out[have])) if have.any() else (2.8, 7.0, 9.0, 10.0)[c]
        if have.sum() < 8:
            out[want] = plain
            continue
        d, i = cKDTree(xy[have]).query(xy[want], k=8, distance_upper_bound=400)
        v = np.append(out[have], math.nan)[i]
        n = (~np.isnan(v)).sum(1)
        with np.errstate(all="ignore"):
            near = np.array([np.nanmedian(q) if k >= 3 else plain for q, k in zip(v, n)])
        out[want] = np.minimum(near, GUESS_MAX)
    return out


def polys(g):
    return [p for p in (g.geoms if g.geom_type == "MultiPolygon" else [g] if g.geom_type == "Polygon" else []) if p.area > 4]


def slices(p, z0, z1, shape, roof_h):
    """[(outline, bottom, top, ridge)]: a pointed or round roof as a stack of shrinking steps, a gable as a ridge, the rest flat."""
    n = len(p.exterior.coords) - 1
    if shape in ("pyramidal", "dome", "round", "onion", "cone") and not p.interiors:
        b = p.bounds
        r = roof_h or min((b[2] - b[0] + b[3] - b[1]) / 4, (z1 - z0) * .5)
        r = min(r, z1 - z0)
        if r > 1.2:
            steps, e, c, out = min(8, max(3, int(r / 2.5))), z1 - r, p.centroid, []
            if e - z0 > .3:
                out.append((p, z0, e, 0))
            for k in range(steps):
                t = (k + .5) / steps
                s = 1 - t if shape in ("pyramidal", "cone") else math.sqrt(1 - t * t)
                out.append((shapely.affinity.scale(p, s, s, origin=c), max(z0, e + r * k / steps), e + r * (k + 1) / steps, 0))
            return out
    if shape == "gabled" and n == 4 and not p.interiors and z1 < 40:
        r = min(roof_h or 2.5, z1 - z0 - 1.5)
        c = np.asarray(p.exterior.coords)[:-1]
        if r > .8 and p.area / max(p.minimum_rotated_rectangle.area, 1) > .9:
            if math.dist(c[0], c[1]) < math.dist(c[1], c[2]):
                c = np.roll(c, -1, 0)
            return [(Polygon(c), z0, z1 - r, z1)]
    return [(p, z0, z1, 0)]


def smooth_roof(p, z0, z1, r, mid):
    """(height the upright walls end at, faces, is it a roof) of a tall pointed roof or of a tower's side that leans in; None for
    the rest. The source gives no direction for a lean, so it falls away from `mid`, the middle of the whole building."""
    kind, h = r.get("roof_shape"), min(r.get("roof_height") or 0, z1 - z0)
    if p.interiors or not p.is_valid or h < 6:
        return None
    ring, c, e = np.asarray(p.exterior.coords)[:-1], p.centroid, z1 - h
    up = lambda pts, x, y, z: landmarks.facing([tuple(map(float, q)) for q in pts], (x, y, z))  # noqa: E731
    if kind in ("pyramidal", "cone", "dome", "onion"):
        if len(ring) > 40 or p.area < .8 * p.convex_hull.area:
            return None
        rings = [(1.0, e)] if kind in ("pyramidal", "cone") else [(math.cos(t * math.pi / 14), e + h * math.sin(t * math.pi / 14)) for t in range(7)]
        faces, n = [], len(ring)
        at = lambda i, s, z: (c.x + (ring[i % n][0] - c.x) * s, c.y + (ring[i % n][1] - c.y) * s, z)  # noqa: E731
        for (s0, a), (s1, b) in zip(rings, [*rings[1:], (0, z1)]):
            for i in range(n):
                m = (ring[i] + ring[(i + 1) % n]) / 2 - (c.x, c.y)
                if s1 == 0:
                    faces.append((0, up([at(i, s0, a), at(i + 1, s0, a), (c.x, c.y, b)], *m, .1)))
                else:
                    faces += [(0, up([at(i, s0, a), at(i + 1, s0, a), at(i + 1, s1, b)], *m, .1)), (0, up([at(i, s0, a), at(i + 1, s1, b), at(i, s1, b)], *m, .1))]
        return e, faces, True
    away = np.array([c.x - mid[0], c.y - mid[1]])
    if kind != "skillion" or h < 60 or np.hypot(*away) < 3 or p.area < .6 * p.convex_hull.area:
        return None
    side = np.roll(ring, -1, 0) - ring
    side = side[np.hypot(*side.T) > 4]
    if not len(side):
        return None
    side = np.array([[y, -x] for x, y in side] + [[-y, x] for x, y in side]) / np.tile(np.hypot(*side.T), 2)[:, None]
    d = side[np.argmax(side @ away)]
    t = ring @ d
    z = np.maximum(z1 - h * (t - t.min()) / (t.max() - t.min()), max(e, z0))
    faces = [(0, up([(*a, z) for a, z in zip(ring, z)], *d, .1))]
    for i in range(len(ring)):
        j, a, b = (i + 1) % len(ring), max(e, z0), []
        for q, top in ((i, z[i]), (j, z[j])):
            b.append((*ring[q], a))
        b += [(*ring[q], z[q]) for q in (j, i) if z[q] > a + .05]
        if len(b) > 2:
            m = (ring[i] + ring[j]) / 2 - (c.x, c.y)
            faces.append((0, up(b, *m, 0)))
    return e, faces, False


def look(pal, r, h, area, q):
    """Wall colour, glass share, glass colour and window style: the source's own colour or material when it has one, else estimated."""
    mat = (r.get("facade_material") or "").lower()
    black = mat == "glass" and str(r.get("facade_color")).lower() in ("#000000", "black")  # how mappers write "dark glass"
    own = (None if black else rgb(r.get("facade_color"))) or rgb(MATERIAL.get(mat))
    old = r.get("subtype") in ("religious", "civic") or r.get("class") in ("castle", "palace", "monument", "museum", "library")
    era = 0 if h < 24 or (old and mat != "glass") else 1 if h < 80 or q % 3 == 0 else 2
    if mat == "glass":
        era = 2
    if size_class(area) == 0 and h < 5:
        era = 3
    if r.get("subtype") in ("industrial", "transportation") and h < 20:
        era = 3
    if own and mat != "glass":  # listed colours are picked by eye and come out stronger than weathered walls are
        hue, light, sat = colorsys.rgb_to_hls(*[v / 255 for v in own])
        own = [round(v * 255) for v in colorsys.hls_to_rgb(hue, light * .94, min(sat * .66, .20 if .09 < hue < .5 else .26))]
    near = pal["low" if h < 24 else "mid" if h < 80 or old else "tall"]
    if not own and h > 150 and not old and q % 5:  # what stands that tall and has no colour listed is mostly glass
        near, mat, era = pal["glass"], "glass", 2
    c = np.array(own or rgb(near[q % len(near)]), float)
    c = np.clip(c + (0 if own else (q >> 8) % 17 - 8), 0, 255)
    share = {0: .28, 1: .42, 2: .78 if mat == "glass" or q % 2 else .58, 3: 0}[era]
    known = [r.get("wall_kit", 0), MADE.get(mat, 0), int(bool(r.get("facade_color") and own))]
    return c, share, known, era | KNOWN | (BARE if r.get("bare_roof") else 0), (q >> 16) % 256


def pack(rec, ground, units_per_m):
    n = len(rec)
    z, u, lens, pts = np.zeros((4, n), "<i2"), np.zeros((n, 10), "u1"), [], []
    for i, (z0, z1, zr, g, (c, share, glass, style, seed), rings) in enumerate(rec):
        z[:, i] = [round(v * 10) for v in (z0, z1, zr, g)]
        u[i] = [*c.astype(int), round(share * 255), *glass, style, seed, len(rings)]
        for r in rings:
            lens.append(len(r))
            pts.append(r)
    q = np.vstack(pts).astype("<i2")
    return gzip.compress(struct.pack("<4sHHdIII", b"VTB2", NG, 0, units_per_m, n, len(lens), len(q)) + np.round(ground * 10).astype("<i2").tobytes()
                         + z.tobytes() + u.T.tobytes() + np.array(lens, "<u2").tobytes() + q[:, 0].tobytes() + q[:, 1].tobytes(), 9, mtime=0)


def pack_solid(parts, ground, units_per_m, per=32):
    """landmark shapes [(ground, look, [(kind, corners)])] as a VTM1 tile"""
    b, xyz, face, ringlen = [], [], [], []
    for i, (_, _, faces) in enumerate(parts):
        for kind, pts in faces:
            face.append(kind)
            ringlen.append(len(pts))
            b += [i] * len(pts)
            xyz += [[round(v * per) for v in p] for p in pts]
    b, xyz = np.array(b), np.array(xyz)
    pts, _, local = solid_tile.number_points(b, xyz)
    look_ = np.array([[*c.astype(int), round(share * 255), *known, style, seed] for _, (c, share, known, style, seed), _ in parts])
    return solid_tile.pack(units_per_m, per, ground, np.array([g for g, _, _ in parts]), np.array([len(f) for _, _, f in parts]), look_, np.array(face), np.ones(len(face), int), np.array(ringlen), local, b, pts)


def read_rows(place, cache):
    """(buildings, parts) of the place's box, as lists of dicts, from the files Overture's own downloader writes into `cache`."""
    west, south, east, north = PLACES[place]["box"]
    out, get = [], []
    for kind in ("building", "building_part"):
        path = os.path.join(cache, f"{place}_{kind}_{RELEASE}.jsonl")
        if not os.path.exists(path):
            get.append(f"overturemaps download --bbox={west},{south},{east},{north} -f geojsonseq -t {kind} -r {RELEASE} -o {path}")
            continue
        with open(path, encoding="utf-8") as f:
            out.append([{"id": r["id"], "geometry": r["geometry"], **r["properties"]} for r in map(json.loads, f)])
    if get:
        raise SystemExit("Get the outlines first (pip install overturemaps, in an environment of its own):\n  " + "\n  ".join(get))
    return out


def dem(cache, x, y, z=14):
    path = os.path.join(cache, f"dem_{z}_{x}_{y}.png")
    if not os.path.exists(path):
        with urllib.request.urlopen(DEM.format(z=z, x=x, y=y), timeout=60) as r:
            data = r.read()
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB"), float)
    return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def ground_grid(cache, tx, ty):
    """The tile's NG x NG ground, south row first, from the z14 tiles around it, smoothed over about 25 m."""
    x, y = tx // 2, ty // 2
    m = np.block([[dem(cache, x + i, y + j) for i in (-1, 0, 1)] for j in (-1, 0, 1)])
    m = ndi.gaussian_filter(ndi.median_filter(m, 5), 1.5)
    u = np.linspace(0, 128, NG)
    gx, gy = np.meshgrid(256 + (tx % 2) * 128 + u - .5, 256 + (ty % 2) * 128 + (128 - u) - .5)
    return ndi.map_coordinates(m, [gy, gx], order=1)


def shapes(buildings, parts):
    """One entry per building: its row, its outline and what to draw [(row, outline, bottom, top)], with heights filled in."""
    by = collections.defaultdict(list)
    for p in parts:
        if not p.get("is_underground"):
            by[p["building_id"]].append(p)
    rows = [b for b in buildings if not b.get("is_underground")]
    geo = [shapely.make_valid(shape(b["geometry"])) for b in rows]
    to_m = lambda a: np.column_stack([RR * a[:, 0] / 180, RR / math.pi * np.log(np.tan(np.pi / 4 + np.radians(a[:, 1]) / 2))])  # noqa: E731
    out, how = [], collections.Counter()
    k = math.cos(math.radians(float(np.median([g.centroid.y for g in geo[:2000]]))))
    flat = [shapely.transform(g, to_m) for g in geo]
    known = [height_of(b) for b in rows]
    for i, b in enumerate(rows):  # a building known only by its parts is as tall as the tallest
        tops = [h for h, _ in map(height_of, by.get(b["id"], [])) if h]
        if known[i][0] is None and tops:
            known[i] = (max(tops), "height")
    h = guess_heights(np.array([[g.centroid.x * k, g.centroid.y * k] for g in flat]), [g.area * k * k for g in flat], [a for a, _ in known])
    for i, b in enumerate(rows):
        how[known[i][1]] += 1
        ps, draw, low = by.get(b["id"], []), [], []
        have = [(height_of(p)[0], shape(p["geometry"]).area) for p in ps if height_of(p)[0]]
        for p in ps:
            top = height_of(p)[0]
            if not top:  # the building's own height may be its mast's: a part without one is as tall as the largest pieces beside it
                size = shape(p["geometry"]).area
                top = min([h[i], max([t for t, a in have if a > .15 * size], default=h[i])])
            z0 = p.get("min_height") or (p.get("min_floor") or 0) * FLOOR_M
            if top - z0 > .3:
                g = shapely.transform(shapely.make_valid(shape(p["geometry"])), to_m)
                draw.append(({**b, **{q: v for q, v in p.items() if v is not None}}, g, z0, top))
                if z0 < 1:
                    low.append((g, top))
        covered = shapely.union_all([g for g, _ in low]).intersection(flat[i]).area / max(flat[i].area, 1) if low else 0
        if covered < .75:  # the parts leave a gap: the whole outline fills it, up to the lowest part (a wheel or a gantry stays open)
            top = min([h[i]] + ([t for _, t in low] or [z for _, _, z, _ in draw]))
            if low and top > 40 and covered > .3:
                top = PODIUM_M  # a tower is drawn and its foot is not: a typical podium, never the tower's height
            if top > .5:
                draw.append((b, flat[i], 0 if draw else b.get("min_height") or 0, top))
        if b["id"] in WINGS:
            at, low = WINGS[b["id"]]
            tower = shapely.transform(Polygon(at), to_m)
            draw = [(b, flat[i].intersection(tower), 0, h[i]), (b, flat[i].difference(tower), 0, low)]
        out.append((b, flat[i], draw))
    return out, how, k


def build(place, cache, only=None):
    """{tile key: (file bytes, buildings)} and how the heights are known."""
    cfg = PLACES[place]
    west, south, east, north = cfg["box"]
    tw = 2 * RR / ZN
    x0, x1 = int((mx(west) + RR) // tw), int((mx(east) + RR) // tw)
    y0, y1 = int((RR - my(north)) // tw), int((RR - my(south)) // tw)
    rows, parts = read_rows(place, cache)
    landmarks.walls(rows)
    items, how, _ = shapes(rows, parts)
    tiles, counts = collections.defaultdict(list), collections.Counter()
    for it in items:
        c = it[1].centroid
        key = (int((c.x + RR) // tw), int((RR - c.y) // tw))
        if x0 <= key[0] <= x1 and y0 <= key[1] <= y1 and (not only or key in only):
            tiles[key].append(it)
    out = {}
    for (tx, ty), its in sorted(tiles.items()):
        midx, midy = -RR + (tx + .5) * tw, RR - (ty + .5) * tw
        k = 1 / math.cos(math.atan(math.sinh(midy * math.pi / RR)))  # mercator metres in one real metre here
        g = ground_grid(cache, tx, ty)
        rec, solid = [], []
        at = lambda x, y: float(ndi.map_coordinates(g, [[min(max((y - midy) / tw + .5, 0), 1) * (NG - 1)], [min(max((x - midx) / tw + .5, 0), 1) * (NG - 1)]], order=1)[0])  # noqa: E731,B023
        for b, whole, draw in its:
            q = int(hashlib.md5(b["id"].encode()).hexdigest()[:8], 16)
            c, bb = whole.centroid, whole.bounds
            gr = at(c.x, c.y)
            relief = min(15, max(0, gr - min(at(bb[i], bb[j]) for i in (0, 2) for j in (1, 3))))
            if b["id"] in landmarks.SHAPES:
                draw = landmarks.SHAPES[b["id"]](b, whole, draw, k)
                if isinstance(draw, tuple):
                    draw, mid, shapes_ = draw
                    for r, faces in shapes_:
                        solid.append((gr, look(cfg, r, 300, 1000, q), [(kind, [((mid.x - midx) / k + x, (mid.y - midy) / k + y, z) for x, y, z in pts]) for kind, pts in faces]))
            top = max(d[3] for d in draw)
            middle = ((c.x - midx) / k, (c.y - midy) / k)
            for r, geom, z0, z1 in draw:
                face = look(cfg, r, top, whole.area / k / k, q)
                for p in polys(shapely.affinity.affine_transform(geom, [1 / k, 0, 0, 1 / k, -midx / k, -midy / k])):
                    p = shapely.geometry.polygon.orient(p.simplify(.25))
                    pointed = None if r.get("bare_roof") else smooth_roof(p, z0, z1, r, middle)
                    if pointed:
                        up_to, faces, roof = pointed
                        own = {**r, "facade_color": landmarks.COPPER.get(b["id"]) or r.get("roof_color") or (r.get("facade_color") if r.get("wall_kit") else None) or "#6d757b", "facade_material": "metal", "wall_kit": landmarks.KIT["shed"]}
                        solid.append((gr, look(cfg, own, 300, 1000, q) if roof and (r.get("facade_material") or "").lower() != "glass" else face, faces))
                    for s, a, e, ridge in slices(p, z0, up_to, None, None) if pointed else slices(p, z0, z1, r.get("roof_shape"), r.get("roof_height")):
                        rings = [np.round(np.asarray(o.coords)[:-1] * 32).astype(int) for o in [s.exterior, *[o for o in s.interiors if Polygon(o).area > 6]]]
                        if e - a > .2 and len(rings) < 256 and all(3 <= len(o) < 65536 and abs(o).max() < 32000 for o in rings):
                            rec.append((a if a > .5 else -BURY_M - relief, e, ridge, gr, face, rings))
        if rec:
            out[f"{tx}/{ty}"] = (pack(rec, g, k / (2 * RR)), len(rec), pack_solid(solid, g, k / (2 * RR)) if solid else None)
            counts["buildings"] += len(its)
    return out, how, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("place", choices=sorted(PLACES))
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "client", "public", "city3d"))
    args = ap.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    tiles, how, counts = build(args.place, args.cache)
    path = os.path.join(args.out, "index.json")
    with open(path) as f:
        index = json.load(f)
    for key, (data, n, solid) in tiles.items():
        kept = index["tiles"].setdefault(key, {})
        if set(kept) - {"o", "s"}:
            raise SystemExit(f"{key} already holds another area's files")
        for kind, blob, size in (("o", data, n), ("s", solid, 1)):  # s: the landmarks' own shapes, where there are any
            name = blob and f"{key.replace('/', '_')}_{kind}-{hashlib.sha256(blob).hexdigest()[:10]}.bin"
            if kept.get(kind) and kept[kind][0] != name and os.path.exists(os.path.join(args.out, kept[kind][0])):
                os.remove(os.path.join(args.out, kept[kind][0]))
            if not blob:
                kept.pop(kind, None)
                continue
            with open(os.path.join(args.out, name), "wb") as f:
                f.write(blob)
            kept[kind] = [name, size, len(blob)]
    with open(path, "w") as f:
        json.dump(index, f, separators=(",", ":"))
    print(json.dumps({"place": args.place, "tiles": len(tiles), "buildings": counts["buildings"], "shapes": sum(t[1] for t in tiles.values()),
                      "bytes": sum(len(t[0]) + len(t[2] or b"") for t in tiles.values()), "heights_in_box": how}))


if __name__ == "__main__":
    main()
