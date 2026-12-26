"""VTM1: one map tile of buildings with real roof planes. The reader is client/src/lib/city3d/solidTile.ts.

gzip of: "VTM1", u16 n, u16 per (units per metre of x, y and z), f64 mercator units per metre,
u32 buildings, u32 faces, u32 rings, u32 corners, u32 points, n*n i16 ground (0.1 m), then
  per building (planar): ground i16 (0.1 m) | faces u16 | nine bytes: wall r g b, glass share, glass r g b, style, seed
  per face: u8 = 0 wall, 64 underside, 128 roof; then u16 rings (the outline first, then its holes)
  per ring: u16 corners
  per corner: u16 = (highest point used so far in this building + 1) - this corner's point; 0 brings in the next new point
  per point: x, y, z i16, each as the step from the point before it (wraps at 16 bits); z is above the building's ground
Every u16/i16 run is stored as all its low bytes, then all its high bytes: smaller after gzip, and nothing needs aligning.
x east, y north from the tile's middle. A face runs counter-clockwise seen from outside, its holes clockwise.
Glass share 0 means a wall without windows."""
import gzip, struct
import numpy as np

ROOF, UNDER, WALL = 128, 64, 0
NG = 33


def split16(a):
    a = np.asarray(a).astype(np.int64) & 0xFFFF
    return (a & 255).astype("u1").tobytes() + (a >> 8).astype("u1").tobytes()


def number_points(b, xyz):
    """corner list (building, x y z) -> points in order of first use, and each corner's point number inside its building"""
    key = np.column_stack([b, xyz])
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(first, kind="stable")      # corners are sorted by building, so this order is too
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    pts = xyz[first[order]]; pb = b[first[order]]
    start = np.searchsorted(pb, b)                # number of points in earlier buildings
    return pts, pb, rank[inv] - start


def pack(units_per_m, per, ground, gr, nf, look, face, nring, ringlen, local, corner_b, pts):
    """gr, nf, look: per building; face, nring: per face; local: corner -> point number in its building; pts: k x 3 ints"""
    B = len(gr)
    if nf.max(initial=0) > 65535 or nring.max(initial=0) > 65535 or len(ringlen) and ringlen.max() > 65535 or len(local) and local.max() > 65534:
        raise ValueError("a building has too many faces for one tile")
    # high-water coding: restart at every building
    big = local.astype(np.int64) + corner_b.astype(np.int64) * 65536
    hw = np.maximum.accumulate(np.concatenate([[-1], big[:-1]]))
    before = np.where(hw // 65536 == corner_b, hw % 65536, -1) if len(big) else hw[:0]
    before[0:1] = -1
    code = before + 1 - local
    if len(code) and code.min() < 0:
        raise ValueError("points are not numbered by first use")
    step = np.diff(pts, axis=0, prepend=np.zeros((1, 3), pts.dtype))
    return gzip.compress(b"".join([
        struct.pack("<4sHHdIIIII", b"VTM1", NG, per, units_per_m, B, len(face), len(ringlen), len(local), len(pts)),
        np.round(ground * 10).astype("<i2").tobytes(), split16(np.round(gr * 10)), split16(nf), look.astype("u1").T.tobytes(),
        face.astype("u1").tobytes(), split16(nring), split16(ringlen), split16(code), split16(step[:, 0]), split16(step[:, 1]), split16(step[:, 2])]), 9, mtime=0)      # no clock inside: the same buildings always give the same file name
