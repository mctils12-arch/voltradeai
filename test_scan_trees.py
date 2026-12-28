"""Tests for scripts/city3d/scan_trees.py (trees for the 3D city from a public laser scan)."""
import gzip
import json
import os
import struct
import sys

import numpy as np
import pytest

shapely = pytest.importorskip("shapely")
pytest.importorskip("scipy")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "city3d"))
import scan_trees as T  # noqa: E402

N = 60


def scene():
    """flat ground at 10 m, nothing on it; decimetres"""
    return np.full((N, N), 100, "i2"), np.full((N, N), 100, "i2"), np.full((N, N), 8, "u2"), np.zeros((N, N), "u2"), np.zeros((N, N), bool)


def test_a_crown_is_a_tree_and_a_roof_a_car_and_a_post_are_not():
    ground, high, pulses, many, built = scene()
    high[10:16, 10:16], many[10:16, 10:16] = 220, 6  # a crown 12 m up: most pulses come back twice
    high[30:40, 10:20] = 300  # a deck with no outline: every pulse comes back once
    high[10:12, 40:43], many[10:12, 40:43] = 116, 6  # a car
    high[45, 45], many[45, 45] = 200, 8  # a post
    high[30:36, 40:46], many[30:36, 40:46], built[30:36, 40:46] = 250, 6, True  # a glass roof inside an outline
    t = T.canopy(ground, high, pulses, many, built)
    assert t[11:15, 11:15] == pytest.approx(12)
    t[8:18, 8:18] = 0
    assert not t.any()


def test_ground_the_scan_never_reached_is_taken_from_beside_it_and_one_wild_hit_is_cut():
    ground, high, pulses, many, built = scene()
    ground[8:20, 8:20] = 32000  # leaves so thick that no pulse came down
    high[8:20, 8:20], many[8:20, 8:20] = 180, 6
    high[14, 14] = 480  # a bird over it
    t = T.canopy(ground, high, pulses, many, built)
    assert t[10:18, 10:18].min() == pytest.approx(8) and t.max() <= 11.01


def test_a_strip_one_cell_wide_along_a_wall_is_the_wall():
    ground, high, pulses, many, built = scene()
    built[20:40, 20:40] = True
    high[20:40, 40], many[20:40, 40] = 300, 6
    assert not T.canopy(ground, high, pulses, many, built).any()


def read(data):
    """a "t" file read cell by cell, as the page does"""
    raw = gzip.decompress(data)
    kind, n, cells, units = struct.unpack("<4sHHd", raw[:16])
    at = 16 + n * n * 2
    step, at = raw[at], at + 1
    there = np.unpackbits(np.frombuffer(raw[at:at + (cells * cells + 7) // 8], "u1"))[:cells * cells].reshape(cells, cells)
    rest, h = iter(raw[at + (cells * cells + 7) // 8:]), np.zeros((cells, cells), int)
    for j, k in np.argwhere(there):
        west, south, d = h[j, k - 1] if k else 0, h[j - 1, k] if j else 0, next(rest)
        h[j, k] = ((west + south) // 2 if west and south else west or south or 6) + (-(d + 1) // 2 if d & 1 else d // 2)
    assert next(rest, None) is None
    return kind, n, units, np.frombuffer(raw[16:at - 1], "<i2").reshape(n, n), h * step


def test_the_file_reads_back_as_the_page_reads_it():
    height = np.zeros((T.CELLS, T.CELLS), "f4")
    height[3, 5:30], height[4, 7:20], height[0, 0], height[499, 499] = 12.4, 5.2, 31, 3
    data, n = T.pack_trees(height, np.full((T.NG, T.NG), 7.25), 3e-8)
    kind, ng, units, ground, h = read(data)
    assert n == 40 and (kind, ng, units) == (b"VTT2", T.NG, 3e-8) and (ground == 72).all()
    assert (h[3, 5:30] == 12).all() and (h[4, 7:20] == 6).all() and h[0, 0] == 32 and h[499, 499] == 4 and (h > 0).sum() == 40
    assert T.pack_trees(np.zeros_like(height), np.zeros((T.NG, T.NG)), 3e-8) == (None, 0)


def test_only_the_part_of_a_line_that_is_a_bridge_is_a_bridge(tmp_path):
    line = {"type": "LineString", "coordinates": [[-74.0, 40.7], [-73.99, 40.7]]}
    rows = [{"geometry": line, "properties": {"subtype": "rail", "class": "subway", "rail_flags": [{"values": ["is_bridge"], "between": [0.5, 1.0]}]}},
            {"geometry": line, "properties": {"subtype": "road", "class": "primary", "road_flags": [{"values": ["is_tunnel"], "between": None}]}}]
    (tmp_path / f"new-york_segment_{T.RELEASE}.jsonl").write_text("\n".join(map(json.dumps, rows)))
    out = T.bridges("new-york", str(tmp_path))
    west, south, east, north = out[0].bounds
    k = np.cos(np.radians(40.7))
    assert len(out) == 1 and west == pytest.approx(T.mx(-73.995), abs=1) and (north - south) * k == pytest.approx(14, abs=0.1)
