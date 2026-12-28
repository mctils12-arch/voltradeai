"""Tests for scripts/city3d/open_buildings.py (3D city tiles from Overture Maps buildings)."""
import gzip
import math
import os
import struct
import sys

import numpy as np
import pytest

shapely = pytest.importorskip("shapely")
pytest.importorskip("scipy")
from shapely.geometry import Polygon, box, mapping  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "city3d"))
import landmarks as L  # noqa: E402
import open_buildings as B  # noqa: E402

D = 1e-4  # about 11 m


def row(id, x0, y0, x1, y1, **k):
    return {"id": id, "geometry": mapping(box(x0 * D, y0 * D, x1 * D, y1 * D)), **k}


def drawn(buildings, parts):
    return {b["id"]: [(a, t) for _, _, a, t in draw] for b, _, draw in B.shapes(buildings, parts)[0]}


def test_height_then_floors_then_a_guess():
    assert B.height_of({"height": 50.0, "num_floors": 3}) == (50.0, "height")
    assert B.height_of({"height": None, "num_floors": 10}) == (34.0, "floors")
    assert B.height_of({"height": 0, "num_floors": 0}) == (None, "guess")


def test_floors_somebody_counted_beat_a_height_a_program_guessed():
    by = lambda d: {"sources": [{"property": "", "dataset": "OpenStreetMap"}, {"property": "/properties/height", "dataset": d}]}  # noqa: E731
    assert B.height_of({"height": 26.7, "num_floors": 75, **by("Microsoft ML Buildings")}) == (75 * B.FLOOR_M + 1, "floors")
    assert B.height_of({"height": 6.4, "num_floors": 2, **by("Microsoft ML Buildings")}) == (6.4, "height"), "a house: the two agree well enough"
    assert B.height_of({"height": 26.7, "num_floors": None, **by("Microsoft ML Buildings")}) == (26.7, "height"), "nothing better is known"
    assert B.height_of({"height": 5.9, "num_floors": 10, **by("USGS Lidar")})[1] == "floors", "built after the scan"
    assert B.height_of({"height": 142.2, "num_floors": 37, **by("USGS Lidar")}) == (142.2, "height")
    assert B.height_of({"height": 75.0, "num_floors": 80, "sources": [{"property": "", "dataset": "OpenStreetMap"}]}) == (75.0, "height"), "a mapper's own height stays"


def test_a_tower_the_source_has_wrong_gets_its_published_height():
    pinnacle = "48368bf5-55ba-41c3-a258-75d51b54dc60"
    assert B.height_of({"id": pinnacle, "height": 26.7, "num_floors": 75}) == (233.2, "height")
    assert drawn([row(pinnacle, 0, 0, 2, 2, height=26.7)], [])[pinnacle] == [(0, 233.2)]
    assert all(len(k) == 36 and 15 < v < 240 for k, v in B.HEIGHTS.items())


def test_a_guess_is_the_middle_of_the_near_known_ones_of_its_size():
    xy = np.array([[i * 20.0, 0] for i in range(12)] + [[9000.0, 0]])
    h = B.guess_heights(xy, [300] * 13, [10.0] * 5 + [None] + [12.0] * 6 + [None])
    assert 10 <= h[5] <= 12 and h[12] == 12.0, "nothing near: the middle of all of its size"


def test_a_guess_never_makes_a_tower_of_its_own():
    h = B.guess_heights(np.array([[i * 20.0, 0] for i in range(12)]), [300] * 12, [150.0] * 5 + [None] + [180.0] * 6)
    assert h[5] == B.GUESS_MAX and h[0] == 150


def test_a_tower_drawn_as_wide_as_its_block_is_cut_to_the_tower():
    for id, (at, low) in B.WINGS.items():
        x, y = np.mean([p[0] for p in at]), np.mean([p[1] for p in at])
        b = {"id": id, "geometry": mapping(box(x - .0006, y - .0006, x + .0006, y + .0006)), "height": 200.0}
        (_, _, tower), (_, _, rest) = [(0, 0, d) for d in B.shapes([b], [])[0][0][2]]
        assert (tower[2], tower[3], rest[3]) == (0, 200, low) and tower[1].area < rest[1].area and tower[1].intersection(rest[1]).area < 1


def test_parts_replace_the_outline_when_they_fill_it():
    b = row("a", 0, 0, 10, 10, height=100.0)
    got = drawn([b], [row("p", 0, 0, 10, 10, height=40.0, building_id="a"), row("q", 3, 3, 6, 6, height=100.0, min_height=40.0, building_id="a")])
    assert got["a"] == [(0, 40.0), (40.0, 100.0)]


def test_a_tower_whose_foot_is_not_drawn_gets_a_podium_not_a_block_of_its_own_height():
    got = drawn([row("a", 0, 0, 10, 10, height=200.0)], [row("p", 0, 0, 5, 10, height=200.0, building_id="a")])
    assert got["a"] == [(0, 200.0), (0, B.PODIUM_M)]


def test_a_wheel_on_legs_is_not_a_wall():
    got = drawn([row("eye", 0, 0, 10, 1, height=136.5, min_height=1.5)], [row("p", 0, 0, 1, 1, height=60.0, min_height=50.0, building_id="eye"),
                                                                            row("q", 0, 0, 1, 1, height=5.0, min_height=1.5, building_id="eye")])
    assert max(t for a, t in got["eye"] if a == 0) == 1.5


def test_a_spire_gets_narrower_and_ends_at_its_height():
    s = B.slices(box(0, 0, 10, 10), 20, 50, "pyramidal", 20)
    assert s[0][1:3] == (20, 30) and s[-1][2] == 50
    assert all(a[0].area >= b[0].area and a[2] == pytest.approx(b[1]) for a, b in zip(s, s[1:]))
    (p, lo, eave, ridge), = B.slices(box(0, 0, 5, 12), 0, 8, "gabled", 2)
    c = list(p.exterior.coords)
    assert (lo, eave, ridge) == (0, 6, 8) and abs(c[1][1] - c[0][1]) == 12, "the ridge runs along the long side"


def test_colours_are_read_and_kept_off_the_extremes():
    assert B.rgb("nonsense") is None and B.rgb("#12345g") is None
    assert max(B.rgb("#ffffff")) < 230 and min(B.rgb("black")) > 40 and B.rgb("#a04438") == B.rgb("red")


def test_a_tile_has_the_length_its_header_says():
    face = (np.array([200, 100, 50]), .5, (1, 2, 3), 1, 7)
    rings = [np.array([[0, 0], [320, 0], [320, 320], [0, 320]])]
    raw = gzip.decompress(B.pack([(-3, 12, 0, 5, face, rings)] * 2, np.zeros((B.NG, B.NG)), 1e-8))
    magic, n, _, _, parts, nr, pts = struct.unpack("<4sHHdIII", raw[:28])
    assert (magic, n, parts, nr, pts) == (b"VTB2", 33, 2, 2, 8)
    assert len(raw) == 28 + n * n * 2 + parts * 18 + nr * 2 + pts * 4


def outward(faces, up=False):
    """no face of a round or four-sided shape looks at its own middle line"""
    for _, p in faces:
        n = np.zeros(3)
        for a, b in zip(p, p[1:] + p[:1]):
            n += np.cross(a, b)
        mid = np.mean(p, 0) * [1, 1, 0]
        assert np.dot(n, mid) > -1e-6 or n[2] > 0


def test_the_famous_buildings_keep_their_height_and_their_place():
    k = 1.32
    sq = lambda r: box(-r * k, -r * k, r * k, r * k)  # noqa: E731
    base = {"id": "x", "height": None}
    parts = [(base, sq(30), 0, 200), (base, sq(17), 0, 209), (base, sq(2), 209, 443)]
    for name, top in (("chrysler", 319), ("empire_state", 443.2)):
        draw, mid, shapes = getattr(L, name)(base, sq(30), parts, k)
        faces = [f for _, fs in shapes for f in fs]
        assert abs(mid.x) < 1e-6 and abs(mid.y) < 1e-6
        assert max(p[2] for _, f in faces for p in f) == pytest.approx(top, abs=.5)
        assert all(len(f) >= 3 and max(abs(c) for p in f for c in p[:2]) < 30 for _, f in faces), "in metres, inside the outline"
        outward(faces)
        for r, *_ in [*draw, *[(r,) for r, _ in shapes]]:
            assert r.get("wall_kit", 1) in range(1, 32)


def test_the_slanted_top_rises_from_the_south_edge_to_the_north():
    draw, _, ((_, faces),) = L.citigroup({"id": "x"}, box(-24, -24, 24, 24), [({}, box(-24, -24, 24, 24), 35, 279), ({}, box(-30, -30, 30, 30), 0, 10)], 1)
    assert [d[3] for d in draw] == [242, 10]
    low, high = (np.array([p for _, f in faces for p in f if p[2] == z]) for z in (242, 279))
    assert high[:, 1].min() == 24 and low[:, 1].min() == -24


def test_landmark_shapes_are_packed_for_the_page():
    look = (np.array([90., 95., 100.]), 0.0, [23, 4, 1], 12, 9)
    raw = gzip.decompress(B.pack_solid([(2.0, look, [(0, [(0, 0, 0), (4, 0, 0), (4, 0, 9)])])], np.zeros((B.NG, B.NG)), 1e-8))
    assert raw[:4] == b"VTM1" and struct.unpack("<5I", raw[16:36]) == (1, 1, 1, 3, 3)
    assert raw[36 + B.NG ** 2 * 2 + 4:][:9] == bytes([90, 95, 100, 0, 23, 4, 1, 12, 9])


def test_listed_colours_are_calmed_and_an_unlisted_tower_is_mostly_glass():
    pal = next(iter(B.PLACES.values()))
    c, _, known, style, _ = B.look(pal, {"facade_color": "#c03a20", "facade_material": "brick"}, 30, 500, 5)
    assert (max(c) - min(c)) / max(c) < .5 and known == [0, 1, 1] and style & B.KNOWN
    assert B.look(pal, {}, 300, 2000, 1)[2][1] == B.MADE["glass"]


def test_a_part_without_a_height_is_as_tall_as_its_neighbours_not_as_the_mast():
    whole = row("t", 0, 0, 6, 6, height=366.0)
    parts = [row("a", 0, 0, 6, 3, building_id="t", height=240.0), row("b", 0, 3, 6, 6, building_id="t"), row("m", 3, 3, 3.3, 3.3, building_id="t", height=366.0)]
    assert sorted(drawn([whole], parts)["t"]) == [(0, 240.0), (0, 240.0), (0, 366.0)]
    assert drawn([whole], [row("b", 0, 0, 6, 6, building_id="t")])["t"] == [(0, 366.0)], "nothing beside it: the building's own height"


def test_the_tower_on_53rd_street_leans_in_all_the_way_up():
    g = box(0, 0, 60, 38)
    out, c, solid = L.moma_tower({"id": "x"}, g, [], 1.0)
    assert [(z0, z1) for _, _, z0, z1 in out] == [(0, 40)]
    pts = [p for _, faces in solid for _, f in faces for p in f]
    wide = lambda z: max(abs(x) for x, _, h in pts if h == z)  # noqa: E731
    assert max(p[2] for p in pts) == 320 and wide(40) > wide(150) > wide(245) > wide(320) > 3


def test_one_vanderbilt_is_four_leaning_blocks_with_flat_walls_and_a_needle():
    out, _, solid = L.one_vanderbilt({"id": "x"}, box(-30, -30, 30, 30), [], 1.0)
    assert [(z0, z1) for _, _, z0, z1 in out] == [(0, 12)]
    walls = [f for _, faces in solid[:2] for _, f in faces]
    assert max(p[2] for f in walls for p in f) == 399 and max(p[2] for _, faces in solid for _, f in faces for p in f) == 427
    for f in walls:  # a bent wall would open cracks at its corners
        a, b, c, d = (np.array(p) for p in f)
        n = np.cross(b - a, c - a)
        assert abs(n @ (d - a)) / np.linalg.norm(n) < .05
    wide = lambda z: max(abs(p[0]) for f in walls for p in f if abs(p[2] - z) < .5)  # noqa: E731
    assert wide(12) > wide(312) > 10


def test_the_chrysler_building_has_whole_walls_not_slivers():
    slivers = [({}, box(x, -14, x + 7, 14), 0, 230) for x in (-14, -7.2, -.4, 6.4)] + [({}, box(-30, -20, 30, 20), 0, 60)]
    out = L.chrysler({"id": "x"}, box(-30, -20, 30, 20), slivers, 1.0)[0]
    shaft = [g for _, g, z0, z1 in out if (z0, z1) == (60, 199)]
    assert len(shaft) == 1 and len(shaft[0].exterior.coords) == 5


def test_the_shard_and_big_ben_have_their_own_shape_and_faces_look_outwards():
    foot = box(-35, -35, 35, 35)
    _, _, sheets = L.shard({"id": "x"}, foot, [], 1.0)
    tops = sorted(max(p[2] for p in f) for _, f in sheets[0][1])
    assert len(tops) == 8 and tops[0] == 235 and tops[-1] == 310
    for _, f in sheets[0][1]:  # every sheet leans in: narrower at the top than at the foot
        assert np.hypot(f[0][0] - f[1][0], f[0][1] - f[1][1]) != np.hypot(f[2][0] - f[3][0], f[2][1] - f[3][1])
    low, _, solid = L.big_ben({"id": "x"}, box(-6, -6, 6, 6), [], 1.0)
    assert [(z0, z1) for _, _, z0, z1 in low] == [(0, 47.2)]
    assert max(p[2] for _, faces in solid for _, f in faces for p in f) == 96
    dials = next(faces for r, faces in solid if r["facade_color"] == "#f3f0e4")
    assert len(dials) == 4
    for _, f in dials:
        a, b, c = (np.array(p) for p in f[:3])
        assert np.cross(b - a, c - a) @ np.append(np.mean(f, 0)[:2], 0) > 0


def test_westminster_keeps_its_gilding_and_gets_gothic_walls():
    gold, stone = {"facade_color": "#DDBB55"}, {"facade_color": "#F0D0A0"}
    out = L.westminster({"id": "x"}, box(0, 0, 90, 40), [(stone, box(0, 0, 90, 40), 0, 25), (stone, box(0, 0, 2, 2), 0, 30), (gold, box(9, 9, 20, 20), 25, 40)], 1.0)
    kits = [r["wall_kit"] for r, *_ in out]
    assert kits[0] == L.KIT["gothic"] and kits[1] == kits[2] == L.KIT["shed"] and out[2][0]["facade_color"] == "#DDBB55"


def test_tall_pointed_roofs_and_leaning_sides_are_smooth_and_the_rest_stays_as_it_was():
    p = box(-10, -10, 10, 10)
    e, faces, roof = B.smooth_roof(p, 0, 60, {"roof_shape": "pyramidal", "roof_height": 20}, (0, 0))
    assert e == 40 and roof and len(faces) == 4 and max(q[2] for _, f in faces for q in f) == 60
    e, faces, roof = B.smooth_roof(p, 0, 60, {"roof_shape": "dome", "roof_height": 20}, (0, 0))
    assert e == 40 and all(40 <= q[2] <= 60 and math.hypot(q[0], q[1]) <= 14.2 for _, f in faces for q in f)
    # a corner of One World Trade Center: a triangle against the core, high along the core and down to a point outside
    e, faces, roof = B.smooth_roof(Polygon([(0, 0), (30, 0), (15, -20)]), 33, 417, {"roof_shape": "skillion", "roof_height": 362}, (15, 30))
    top = {q for q in faces[0][1]}
    assert not roof and (0, 0, 417) in top and (30, 0, 417) in top and (15, -20, 55) in top
    for r in ({"roof_shape": "skillion", "roof_height": 12}, {"roof_shape": "pyramidal", "roof_height": 4}, {"roof_shape": "flat", "roof_height": 90}, {}):
        assert B.smooth_roof(p, 0, 60, r, (50, 0)) is None


def test_glass_that_a_mapper_calls_black_keeps_an_ordinary_glass_color():
    say = lambda c, m: B.look(B.PLACES["new-york"], {"facade_color": c, "facade_material": m}, 200, 2000, 7)[0]  # noqa: E731
    assert list(say("#000000", "glass")) == list(say(None, "glass")) and sum(say("#000000", "brick")) < sum(say(None, "brick"))
