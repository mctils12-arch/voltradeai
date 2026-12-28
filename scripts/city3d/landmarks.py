"""Famous buildings, one function each: the source's own outlines and setbacks, plus what it leaves out.

A function gets the building's row, its outline and its parts [(row, outline, bottom, top)] in web mercator, and `k`, the
mercator metres in one real metre there. It returns the parts to draw, and for shapes no upright
block can give also a middle point and [(row, faces)]: a face is (solid_tile.py's kind, its corners in metres from that middle
and above the ground). `wall_kit` names a wall type of client/src/lib/city3d/kits.ts
made for that building; `bare_roof` keeps the aerial photo off a roof. Heights and shapes are from published descriptions of
each building; nothing here is measured from, or a copy of, anyone's photo or model.
"""
import math
import os
import re

import shapely
from shapely.geometry import Point, Polygon, shape

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "..", "client", "src", "lib", "city3d", "kits.ts")) as _f:
    KIT = {name: i + 1 for i, name in enumerate(re.findall(r'K\("(\w+)"', _f.read()))}


def ring(c, r, n=16, turn=0.0):
    return Polygon([(c.x + r * math.cos(turn + i * 2 * math.pi / n), c.y + r * math.sin(turn + i * 2 * math.pi / n)) for i in range(n)])


def bar(c, a, r0, r1, w):
    """a wall standing out from the middle at angle `a`, from r0 to r1, w thick"""
    x, y = math.cos(a), math.sin(a)
    return Polygon([(c.x + x * r - y * s * w / 2, c.y + y * r + x * s * w / 2) for r, s in ((r0, -1), (r1, -1), (r1, 1), (r0, 1))])


def empire_state(b, whole, parts, k):
    """Limestone with dark metal strips up to the 86th floor (320 m), then the steel and glass mast: a round shaft with four
    stepped wings, the 102nd floor drum at 373 m, a dome, and the antenna up to 443 m."""
    stone = {**b, "facade_color": "#a99d88", "facade_material": "stone", "wall_kit": KIT["empire"]}
    steel = {**b, "facade_color": "#5e656a", "facade_material": "metal", "wall_kit": KIT["steel_mast"], "bare_roof": True, "roof_shape": None, "subtype": None}
    plain = {**steel, "wall_kit": KIT["shed"]}
    out, mast = [], min((p for p in parts if p[3] > 430), key=lambda p: p[1].area)
    for r, g, z0, z1 in parts:
        if z1 <= 325:
            wall = {**r, **{q: stone[q] for q in ("facade_color", "facade_material", "wall_kit")}}
            if z0 < 1:  # the five-storey base has taller windows
                out.append(({**wall, "wall_kit": KIT["empire_base"]}, g, z0, 22.4))
            out.append((wall, g, 22.4 if z0 < 1 else z0, z1))
    c = mast[1].centroid
    box = whole.minimum_rotated_rectangle.exterior.coords
    a = math.atan2(box[1][1] - box[0][1], box[1][0] - box[0][0])
    out += [(stone, ring(c, 13.5 * k, 8, a + math.pi / 8), 320, 326), (steel, ring(c, 11.5 * k, 8, a + math.pi / 8), 326, 331)]
    out.append((steel, ring(c, 5.3 * k, 16, a), 331, 373))
    for i in range(4):
        for reach, top in ((8.9, 342), (7.6, 353), (6.4, 363)):
            out.append((plain, bar(c, a + i * math.pi / 2, 4.6 * k, reach * k, 2.3 * k), 331, top))
    dome = [(5.3, 373), (6.1, 373), (6.1, 374), (5.6, 374.2), (5.6, 377), (5.9, 377.2), (5.9, 377.8), (5.2, 378.8), (4.5, 380.6), (3.6, 382.2), (2.4, 383.5), (1.5, 384.2)]
    rail = [(5.3, 368.4), (6.3, 368.6), (6.3, 369.5), (5.3, 369.7)]
    antenna = [(1.3, 384), (1.2, 390), (1.75, 390.2), (1.75, 390.9), (1.1, 391.1), (1.0, 398), (.75, 398.2), (.75, 404), (1.3, 404.2), (1.3, 404.8), (.7, 405), (.65, 414), (.4, 414.3), (.38, 430), (.2, 430.3), (.12, 443.2)]
    return out, c, [(plain, spire(rail, 16, a) + spire(dome, 16, a)), ({**plain, "facade_color": "#4a5054"}, spire(antenna, 8, a))]


def upright(u, d, sz):
    """points (to the right, up) on an upright plane facing `u`, `d` metres out from the middle"""
    return [(math.cos(u) * d - math.sin(u) * s, math.sin(u) * d + math.cos(u) * s, z) for s, z in sz]


def facing(pts, out):
    """the same polygon, turned so that it is seen from the side `out` points to"""
    n = [0.0, 0.0, 0.0]
    for (x, y, z), (X, Y, Z) in zip(pts, pts[1:] + pts[:1]):
        n[0] += (y - Y) * (z + Z)
        n[1] += (z - Z) * (x + X)
        n[2] += (x - X) * (y + Y)
    return pts if sum(p * q for p, q in zip(n, out)) >= 0 else pts[::-1]


def spire(steps, n=8, turn=0.0):
    """faces of a round mast from its (radius, height) steps, bottom to top"""
    out = []
    for (r0, h0), (r1, h1) in zip(steps, steps[1:]):
        for q in range(n):
            t0, t1 = turn + q * 2 * math.pi / n, turn + (q + 1) * 2 * math.pi / n
            quad = [(r0 * math.cos(t0), r0 * math.sin(t0), h0), (r0 * math.cos(t1), r0 * math.sin(t1), h0), (r1 * math.cos(t1), r1 * math.sin(t1), h1), (r1 * math.cos(t0), r1 * math.sin(t0), h1)]
            mid = (t0 + t1) / 2
            out.append((0, facing(quad, (math.cos(mid), math.sin(mid), (r0 - r1) / max(h1 - h0, .01)))))
    return out


def chrysler(b, whole, parts, k):
    """Pale grey brick up to 199 m, then the crown: seven steel arches a side, each narrower and set further back, vaults
    crossing in the middle, three-cornered windows between the arches, eagles at the corners and the needle up to 319 m."""
    brick = {**b, "facade_color": "#d6d3c9", "facade_material": "brick", "wall_kit": KIT["limestone"], "roof_shape": None}
    steel = {**b, "facade_color": "#5b6166", "facade_material": "metal", "wall_kit": KIT["ribs"], "bare_roof": True, "roof_shape": None, "subtype": None}
    bright, dark, plain = {**steel, "facade_color": "#737a7f", "wall_kit": KIT["shed"]}, {**steel, "facade_color": "#1b2024", "wall_kit": KIT["shed"]}, {**steel, "wall_kit": KIT["shed"]}
    # the source cuts the building into 79 upright slivers; one outline per setback gives whole walls, that a photo can fit
    skin = {**b, **{q: brick[q] for q in ("facade_color", "facade_material", "wall_kit", "roof_shape")}}
    out, tops = [], sorted({min(round(p[3]), 199) for p in parts if p[2] < 199})
    for z0, z1 in zip([0, *tops], tops):
        level = shapely.union_all([g for _, g, low, top in parts if low < z1 and min(top, 199) >= z1 - .5]).buffer(2.6 * k, join_style=2).buffer(-2.6 * k, join_style=2)
        out.append((skin, max(getattr(level, "geoms", [level]), key=lambda g: g.area).simplify(1.0 * k), z0, z1))
    shaft = max((p for p in parts if p[2] < 1 and 190 < p[3] < 240), key=lambda p: p[3])[1]
    box = shaft.minimum_rotated_rectangle.exterior.coords
    c, a = shaft.centroid, math.atan2(box[1][1] - box[0][1], box[1][0] - box[0][0])
    # half width, how far out the face stands, where the curve starts, top: arch by arch
    arches = [(13.2, 14.7, 209, 225), (12.4, 13.2, 217, 234), (11.2, 11.5, 226, 242.5), (9.6, 9.7, 235, 250.5), (7.8, 7.9, 244, 258.5), (6.0, 6.1, 253, 266.5), (4.2, 4.4, 262, 274)]
    curve = lambda w, z0, z1, n=22: [(w * math.cos(t * math.pi / n), z0 + (z1 - z0) * math.sin(t * math.pi / n)) for t in range(n + 1)]  # noqa: E731
    walls, vaults, rims, panes, brickwork = [], [], [], [], []
    for side in range(4):
        u = a + side * math.pi / 2
        front = (math.cos(u), math.sin(u), 0)
        for i, (w, d, z0, z1) in enumerate(arches):
            foot, line, inner = (arches[i - 1][2] - 4 if i else 199), curve(w, z0, z1), curve(w - .75, z0, z1 - .8)
            (walls if i else brickwork).append((0, facing(upright(u, d, [(-w, foot), (w, foot), *line]), front)))
            for (s0, h0), (s1, h1), (q0, g0), (q1, g1) in zip(line, line[1:], inner, inner[1:]):
                x, y = -math.sin(u) * (s0 + s1), math.cos(u) * (s0 + s1)
                up = (x, y, h0 + h1 - 2 * z0 + .01)
                vaults.append((0, facing(upright(u, d + .5, [(s0, h0)]) + upright(u, 0, [(s0, h0), (s1, h1)]) + upright(u, d + .5, [(s1, h1)]), up)))
                rims.append((0, facing(upright(u, d + .5, [(s0, h0), (s1, h1), (q1, g1), (q0, g0)]), front)))
            for s in (-1, 1):  # the arch's legs and its sides
                rims.append((0, facing(upright(u, d + .5, [(s * w, foot), (s * w, z0), (s * (w - .75), z0), (s * (w - .75), foot)]), front)))
                walls.append((0, facing(upright(u, d + .5, [(s * w, foot), (s * w, z0)]) + upright(u, 0, [(s * w, z0), (s * w, foot)]), (-math.sin(u) * s, math.cos(u) * s, 0))))
            if i:  # windows in the band between this arch and the one in front
                W, _, Z0, Z1 = arches[i - 1]
                count = (0, 9, 9, 7, 7, 5, 5)[i]
                for q in range(count):
                    t = math.radians(24 + 132 * q / (count - 1))
                    x, y = math.cos(t), math.sin(t)
                    far = 1 / math.hypot(x / w, y / (z1 - z0))
                    near = next((r for r in (v * .1 for v in range(int(far * 10), 0, -1)) if (x * r / W) ** 2 + ((z0 + y * r - Z0) / (Z1 - Z0)) ** 2 < 1), 0)
                    band = far - near
                    if band > 1.6:
                        half, r0, r1 = min(.95, band * .2), near + band * .16, near + band * .84
                        panes.append((0, facing(upright(u, d + .07, [(x * r0 - y * half, z0 + y * r0 + x * half), (x * r0 + y * half, z0 + y * r0 - x * half), (x * r1, z0 + y * r1)]), front)))
    rims += spire([(3.1 * (1 - v / 14) ** 1.7 + .14, 271 + v * 48 / 14) for v in range(15)])
    for i in range(4):
        for turn in (-.07, .07):
            out.append((plain, bar(c, a + math.pi / 4 + i * math.pi / 2 + turn, 19.5 * k, 24.5 * k, 1.0 * k), 187.5, 189.2))
    return out, c, [(brick, brickwork), (steel, walls), (plain, vaults), (bright, rims), (dark, panes)]


def citigroup(b, whole, parts, k):
    """A white metal tower on a tall open base, its top cut off at a slant towards the south: from 242 m up to 279 m."""
    skin = {"facade_color": "#e2e6e8", "facade_material": "metal", "wall_kit": KIT["ribbon"], "roof_shape": None}
    out, c, faces = [], whole.centroid, []
    for r, g, z0, z1 in parts:
        out.append(({**r, **skin} if z1 > 100 else r, g, z0, min(z1, 242)))
        if z1 > 250 and g.area > 900 * k * k:
            p = [((x - c.x) / k, (y - c.y) / k) for x, y in g.minimum_rotated_rectangle.exterior.coords[:4]]
            mid = lambda i: (p[i][1] + p[(i + 1) % 4][1]) / 2  # noqa: E731,B023
            i = min(range(4), key=mid)
            low, high = [p[i], p[(i + 1) % 4]], [p[(i + 2) % 4], p[(i + 3) % 4]]
            back = (high[0][0] - low[1][0], high[0][1] - low[1][1])
            side = (low[1][0] - low[0][0], low[1][1] - low[0][1])
            faces += [(0, facing([(*low[0], 242), (*low[1], 242), (*high[0], z1), (*high[1], z1)], (0, 0, 1))),
                      (0, facing([(*high[0], 242), (*high[1], 242), (*high[1], z1), (*high[0], z1)], (*back, 0))),
                      (0, facing([(*low[1], 242), (*high[0], 242), (*high[0], z1)], (*side, 0))),
                      (0, facing([(*high[1], 242), (*low[0], 242), (*high[1], z1)], (-side[0], -side[1], 0)))]
    return out, c, [({**b, **skin, "facade_color": "#b9bfc2", "wall_kit": KIT["ribs"], "bare_roof": True}, faces)]


def moma_tower(b, whole, parts, k):
    """53 West 53rd: dark glass leaning in from every side above 40 m, to a narrow crest at 320 m. The source has one upright block."""
    skin = {**b, "facade_color": "#4b5459", "facade_material": "glass", "roof_shape": None}
    c = whole.centroid
    p = [((x - c.x) / k, (y - c.y) / k) for x, y in whole.minimum_rotated_rectangle.exterior.coords[:4]]
    lean = [(40, 1, 1), (150, .80, .80), (245, .50, .52), (320, .16, .24)]
    at = lambda z, a, d: [(x * a, y * d, z) for x, y in p]  # noqa: E731
    faces = []
    for (z0, a0, d0), (z1, a1, d1) in zip(lean, lean[1:]):
        lo, hi = at(z0, a0, d0), at(z1, a1, d1)
        for i in range(4):
            j = (i + 1) % 4
            quad = [lo[i], lo[j], hi[j], hi[i]]
            mid = [sum(q[n] for q in quad) / 4 for n in (0, 1)]
            faces.append((0, facing(quad, (*mid, 0))))
    faces.append((0, facing(at(*lean[-1]), (0, 0, 1))))
    return [(skin, whole, 0, 40)], c, [({**skin, "bare_roof": True}, faces)]


def one_vanderbilt(b, whole, parts, k):
    """Four tapering glass blocks grown into one another, each leaning in on its outer sides and cut off at a slant: 312, 334,
    356 and 399 m, with a needle to 427 m. The source has the outline and the tops, as upright boxes."""
    skin = {**b, "facade_color": "#a9b8c0", "facade_material": "glass", "wall_kit": KIT["pale_bands"], "roof_shape": None, "bare_roof": True}
    crown, needle = {**skin, "facade_color": "#ccd6db"}, {**skin, "facade_color": "#c9ced1", "facade_material": "metal", "wall_kit": KIT["shed"]}
    c = whole.centroid
    ux, uy = .8767, -.4810  # along 42nd Street
    # west, east, south, north on the ground and at `full` metres; the slanted top's west and east edge
    blocks = [((-30, 29, -30.5, 19.5), (-17.6, 12.5, -18, 15.6), 315, 312, 312), ((-6, 32.7, -21, 24.7), (2, 22.5, -15.3, 17.6), 330, 322, 334),
              ((-17.4, 16.5, -12, 25.8), (-12, 6, -8.2, 21), 350, 340, 356), ((-7, 17, -7, 17), (-2, 12.3, -2, 12.6), 397, 386, 399)]
    low, high = [], []
    for foot, head, full, west, east in blocks:
        def at(i, z, foot=foot, head=head, full=full):  # corner i, counter-clockwise from south-west, at height z
            q = [f + (h - f) * z / full for f, h in zip(foot, head)]
            u, v = q[(0, 1, 1, 0)[i]], q[(2, 2, 3, 3)[i]]
            return (u * ux - v * uy, u * uy + v * ux, z)
        tops = [west, east, east, west]
        for z0, z1, to in ((12, [312] * 4, low), (312, tops, high)):
            if max(z1) <= z0:
                continue
            for i in range(4):
                j = (i + 1) % 4
                quad = [at(i, z0), at(j, z0), at(j, z1[j]), at(i, z1[i])]
                mid = [sum(p[n] for p in quad) / 4 - sum(at(q, z0)[n] for q in range(4)) / 4 for n in (0, 1)]
                to.append((0, facing(quad, (*mid, 0))))
        (high if max(tops) > 312 else low).append((0, facing([at(i, tops[i]) for i in range(4)], (0, 0, 1))))
    u, v = 5.2, 5.3  # the needle stands on the highest block
    tip = spire([(1.5, 390), (1.3, 402), (.8, 412), (.12, 427)], 8)
    tip = [(kind, [(x + u * ux - v * uy, y + u * uy + v * ux, z) for x, y, z in pts]) for kind, pts in tip]
    return [(skin, whole, 0, 12)], c, [(skin, low), (crown, high), (needle, tip)]


def park_270(b, whole, parts, k):
    """Bronze fins over dark glass on the source's own nine steps"""
    skin = {"facade_color": "#6a5a4a", "facade_material": "glass", "wall_kit": KIT["bronze_fins"], "roof_shape": None, "bare_roof": True}
    return [({**r, **skin}, g, z0, z1) for r, g, z0, z1 in parts]


# Tall buildings whose wall the source leaves out: a point inside, the material, its colour in daylight. From common knowledge of
# each building, not measured from a picture. A colour the source gives always wins.
WALLS = [
    (-73.98445, 40.75555, "glass", "#a9bfc6", "Bank of America Tower"), (-73.98570, 40.75590, "glass", "#8b9da6", "4 Times Square"), (-73.99005, 40.75610, "metal", "#c3c6c2", "New York Times"),
    (-73.97535, 40.75162, "brick", "#cbc7bd", "Chrysler"), (-73.96795, 40.74895, "glass", "#6f9a93", "United Nations"), (-73.97265, 40.75965, "glass", "#6fa3a0", "Lever House"),
    (-73.98280, 40.75470, "stone", "#dcd7ca", "Grace Building"), (-73.97460, 40.76375, "glass", "#3a4247", "9 West 57th"), (-73.97260, 40.76390, "stone", "#dedad0", "General Motors"),
    (-73.98360, 40.76650, "glass", "#8ea5ae", "Hearst Tower"), (-73.98300, 40.76850, "glass", "#5a6871", "Columbus Circle towers"), (-74.00080, 40.75390, "glass", "#8fa8b5", "30 Hudson Yards"),
    (-74.00110, 40.75260, "glass", "#a0b2b8", "10 Hudson Yards"), (-73.99790, 40.75290, "glass", "#7f9bab", "One Manhattan West"), (-73.99360, 40.75270, "brick", "#c2ad8c", "New Yorker"),
    (-73.98725, 40.76230, "brick", "#b9856a", "Worldwide Plaza"), (-73.97725, 40.75265, "stone", "#cfc3a6", "Grand Central"),
    (-73.97595, 40.75855, "stone", "#dcd8cd", "St Patrick's"), (-73.98225, 40.75320, "stone", "#dfdac7", "Public Library"), (-73.97870, 40.76530, "glass", "#4e6b84", "Carnegie 57"),
    (-73.97665, 40.75335, "concrete", "#b3aa9a", "MetLife"), (-73.97185, 40.76160, "concrete", "#d8d6d0", "432 Park"), (-73.97215, 40.75850, "glass", "#4a3a2c", "Seagram"),
    (-73.97925, 40.75905, "limestone", "#cbbfa6", "30 Rockefeller Plaza"), (-73.97330, 40.74975, "brick", "#d9d4c8", "Daily News"), (-73.97395, 40.75645, "limestone", "#c4baa6", "Waldorf Astoria"),
    (-73.97255, 40.75715, "brick", "#a9765a", "570 Lexington"), (-73.97600, 40.75455, "limestone", "#cdc1a8", "Helmsley"), (-73.98735, 40.74140, "marble", "#dcd8ce", "Metropolitan Life Tower"),
    (-73.98970, 40.74110, "limestone", "#c6b79c", "Flatiron"), (-74.01340, 40.71300, "glass", "#9db6c4", "One World Trade Center"), (-74.00815, 40.71245, "stone", "#dbd4c4", "Woolworth"),
]


def walls(rows):
    """fills in WALLS on the buildings those points are in"""
    for b in rows:
        g = b["geometry"]["coordinates"]
        while isinstance(g[0][0], list):
            g = g[0]
        near = [w for w in WALLS if abs(g[0][0] - w[0]) < .003 and abs(g[0][1] - w[1]) < .003]
        if near and not b.get("facade_color"):
            p = shape(b["geometry"])
            for w in near:
                if p.contains(Point(w[0], w[1])):
                    b["facade_material"], b["facade_color"] = w[2], w[3]


# by the id of the outline in Overture Maps' release
SHAPES = {
    "0e8abfe5-a7f3-4e8e-b6f0-db1fb0bb5b0c": empire_state,
    "fe60f143-3e28-4128-838a-4288974ebb9b": chrysler,
    "c77ac43c-4f32-4dfe-bdfa-dd85e001bf67": citigroup,
    "48adbd06-e787-40ef-b0f4-8dacaa147f8c": moma_tower,
    "9db46552-ccf9-4f62-89eb-3e60fcdac5ca": one_vanderbilt,
    "e5eede9f-7aee-4ea8-8b8b-71840ddb232b": park_270,
}
