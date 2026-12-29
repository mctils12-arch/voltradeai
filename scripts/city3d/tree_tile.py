"""The "t" files: a tile's trees as a height grid, read by client/src/lib/city3d/treeTile.ts.

gzip of: "VTT2", u16 n, u16 cells a side, f64 mercator units per metre, n*n i16 ground (0.1 m), a byte: how many metres
one step of height is, one bit a cell (a tree or not, first cell in the highest bit), then a byte for every cell with a tree:
its height in steps less a guess from the cells beside it (west and south, their mean; one of them; else 6), as 2d or -2d-1.
South row first. Nothing is lost, and the file is an eighth smaller than with the heights as they are.
"""
import gzip
import struct

import numpy as np


def guess(h):
    west, south = np.zeros_like(h), np.zeros_like(h)
    west[:, 1:], south[1:] = h[:, :-1], h[:-1]
    return np.where((west > 0) & (south > 0), (west + south) // 2, np.where(west > 0, west, np.where(south > 0, south, 6)))


def pack(height, ground, units_per_m, step=1):
    """height: in steps of `step` whole metres, 0 where there is no tree, cells x cells; ground: metres, n x n"""
    h, g = np.asarray(height).astype("i4"), np.round(np.asarray(ground) * 10).astype("<i2")
    d = (h - guess(h))[h > 0]
    return gzip.compress(struct.pack("<4sHHd", b"VTT2", len(g), len(h), units_per_m) + g.tobytes() + bytes([step]) + np.packbits(h > 0).tobytes() + np.where(d >= 0, 2 * d, -2 * d - 1).astype("u1").tobytes(), 9, mtime=0)
