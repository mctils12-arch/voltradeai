"""Step 2 of the Netherlands: shapes + ground + roof photo + trees -> the finished files of one z15 map tile.
b buildings (VTM1, solid_tile.py) | r roof photo (webp) | t trees (VTT1, a grid of canopy heights, as in Charlotte)."""
import glob, gzip, hashlib, io, math, os, pickle, struct
import numpy as np, pyproj
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import nl_sources as src, solid_tile as st
from nl_shapes import PER, RR, TW, tile_scale

NG = st.NG
_R = pyproj.Transformer.from_crs(3857, 28992, always_xy=True)
C = lambda *a: np.array(a, float)
# Wall colours by age: what Dutch streets of that time are mostly built of. The data has no wall colours; these are typical, not measured.
OLD = C([98, 72, 62], [84, 64, 57], [118, 88, 74], [80, 68, 63], [128, 100, 84], [190, 178, 158], [214, 207, 193], [70, 65, 63], [106, 80, 68], [160, 142, 120])   # to 1900: dark brick, some painted
BRICK = C([128, 92, 76], [116, 82, 70], [142, 108, 90], [106, 78, 67], [154, 122, 102], [122, 94, 80], [172, 148, 122])                                             # 1900-1945
POST = C([168, 146, 124], [182, 166, 146], [154, 130, 112], [190, 183, 172], [142, 118, 103], [152, 116, 98])                                                       # 1945-1975
LATE = C([152, 116, 98], [174, 148, 126], [198, 189, 176], [136, 102, 88], [207, 200, 189], [152, 135, 121])                                                        # 1975-2000
NEW = C([116, 90, 80], [94, 87, 84], [200, 197, 191], [168, 155, 143], [218, 216, 211], [110, 106, 103], [136, 108, 94])                                            # 2000 on
SHED = C([196, 198, 200], [168, 176, 182], [184, 186, 184], [142, 152, 160], [206, 204, 198])
TOWER = C([176, 184, 190], [196, 190, 180], [158, 170, 180], [146, 122, 110], [206, 206, 204], [128, 138, 148])


def look(year, top, area, kas, seed):
    """nine bytes a building: wall r g b, glass share, glass r g b, style, seed"""
    n = len(year); q = seed.astype(np.int64); big = (area > 1200) & (top < 16) & (year >= 1950); tall = top > 40; small = (area < 32) & (top < 4.5); out = np.zeros((n, 9))
    for pal, m in ((OLD, year < 1900), (BRICK, (year >= 1900) & (year < 1945)), (POST, (year >= 1945) & (year < 1975)), (LATE, (year >= 1975) & (year < 2000)), (NEW, year >= 2000), (SHED, big), (TOWER, tall & (year >= 1950)), (C([206, 218, 220]), kas)):
        out[m, :3] = pal[q[m] % len(pal)]
    out[:, :3] += ((q >> 8) % 17 - 8)[:, None]
    era = np.where(tall & (year >= 1950), 2, np.where(year >= 1945, 1, 0)); era = np.where((year >= 2000) & (top > 18), 2, era); era = np.where(big, 3, era)     # as in meshTile.ts: 0 old, 1 plain, 2 modern, 3 big shed without windows
    share = np.where(era == 2, .55, np.where(era == 1, .36, .22)) + ((q >> 16) % 13 - 6) / 100
    share = np.where(big, .08, share); share = np.where(small, 0, share); share = np.where(kas, .9, share); era = np.where(kas, 2, era)
    out[:, 3] = np.round(share * 255); out[:, 4:7] = np.where(kas, 176, np.where(era == 2, 104, 78))[:, None] + C([0, 12, 20]) + ((q >> 20) % 19 - 9)[:, None]
    out[:, 7] = era; out[:, 8] = q & 255
    return np.clip(out, 0, 255).astype("u1")


def tone(c):
    """the same photo treatment as Charlotte, so cities match"""
    c = np.clip(c / 255 * .97, 0, 1) ** .95; c = c + 1.1 * (c - .5) * c * (1 - c); g = c.mean(-1, keepdims=True); return np.clip(g + (c - g) * 1.2, 0, 1) * 226


def fill(a):
    bad = np.isnan(a)
    if bad.all(): return np.zeros_like(a)
    return a[tuple(ndi.distance_transform_edt(bad, return_distances=False, return_indices=True))] if bad.any() else a


def build(tx, ty, shapes_dir, inv, cache, want="brt"):
    """-> ({kind: (name, count, bytes)}, notes)"""
    K = tile_scale(ty); ex = TW / K; mx, my = -RR + (tx + .5) * TW, RR - (ty + .5) * TW; notes = {}
    P = [pickle.load(open(p, "rb")) for p in sorted(glob.glob(f"{shapes_dir}/{tx}_{ty}/*.pkl"))]
    if not P: return {}, notes
    # ground: 33 x 33 heights over the tile, from the 5 m terrain model, evened out over some 25 m as in Charlotte
    u = np.linspace(-ex / 2, ex / 2, NG); gx, gy = np.meshgrid(u, u); rx, ry = _R.transform(mx + gx * K, my + gy * K)
    box = [math.floor(rx.min() / 10) * 10 - 60, math.floor(ry.min() / 10) * 10 - 60, math.ceil(rx.max() / 10) * 10 + 60, math.ceil(ry.max() / 10) * 10 + 60]
    dtm, years = src.height(inv, cache, box, "dtm", 5.); notes["ahn_dtm"] = sorted(years); known = ~np.isnan(dtm)
    if not known.any(): dtm[:] = float(np.median(np.concatenate([p["base"] for p in P])))      # no terrain sheet here: 3DBAG's own ground heights
    G = ndi.gaussian_filter(fill(dtm), 2)
    at = lambda a, x, y, c, o=1: ndi.map_coordinates(a, [(y - box[1]) / c - .5, (x - box[0]) / c - .5], order=o, mode="nearest")
    D = at(G, rx, ry, 5.); ground = lambda x, y: ndi.map_coordinates(D, [(y + ex / 2) / ex * (NG - 1), (x + ex / 2) / ex * (NG - 1)], order=1, mode="nearest"); units = K / (2 * RR); files = {}

    j = {k: np.concatenate([p[k] for p in P]) for k in P[0]}; nf = j["nf"].astype(np.int64); some = nf > 0
    face = j["face"]; nr = j["nring"].astype(np.int64); fb = np.repeat(np.arange(len(nf)), nf); rl = j["ringlen"].astype(np.int64); cb = np.repeat(np.repeat(fb, nr), rl)
    gr = np.round(ground(j["mid"][:, 0], j["mid"][:, 1]), 1); X = j["xyz"].astype(np.int64)
    low = X[:, 2] <= 2                                    # walls go 3 m into the ground, so a slope or a coarser terrain never shows a gap
    X[:, 2] += np.round((j["base"] - gr) * PER).astype(np.int64)[cb]; X[low, 2] -= 3 * PER
    lo = np.full((len(nf), 2), 1e9); hi = -lo; np.minimum.at(lo, cb, X[:, :2] / PER); np.maximum.at(hi, cb, X[:, :2] / PER); area = np.maximum(hi - lo, 0).prod(1) * .8
    X = np.clip(X, -32768, 32767); pts, pb, local = st.number_points(cb, X)
    b = st.pack(units, PER, D, gr[some], nf[some], look(j["year"], j["top"], area, j["kas"], j["seed"])[some], face, nr, rl, local, np.cumsum(some)[cb] - 1, pts)
    files["b"] = (b, int(some.sum()), "bin"); notes.update(buildings=int(some.sum()), faces=len(face), corners=len(cb), scan={str(a): int(n) for a, n in zip(*np.unique(j["scan"], return_counts=True))})

    if "r" in want:
        e = (np.arange(1024) + .5) / 1024 * ex - ex / 2; U, V = np.meshgrid(e, -e); photo = src.roof_photo(cache, *_R.transform(mx + U * K, my + V * K))
    else: photo = None
    if photo is not None:
        ph = tone(photo.astype(float)); dk = ph.mean(-1) < 58; ph = np.where(dk[..., None], ph * .65 + np.array([100, 103, 108]) * .35, ph)
        o = io.BytesIO(); Image.fromarray(ph.astype("u1")).save(o, "WEBP", quality=58, method=5); files["r"] = (o.getvalue(), 0, "webp")
    if "t" in want:
        t = trees(tx, ty, K, ex, mx, my, box, G, known, at, ground, D, units, shapes_dir, inv, cache, notes)
        if t: files["t"] = (*t, "bin")
    return {k: (f"{tx}_{ty}_{k}-{hashlib.sha256(v).hexdigest()[:10]}.{e}", c, v) for k, (v, c, e) in files.items()}, notes


def trees(tx, ty, K, ex, mx, my, box, G, known, at, ground, D, units, shapes_dir, inv, cache, notes):
    """tree crowns: what stands 2.5-42 m above the ground and is not a building (nor a boat, crane or bridge, as far as that shows)"""
    S, years = src.height(inv, cache, box, "dsm", 2.); notes["ahn_dsm"] = sorted(years)
    c = 2.; h, w = S.shape; X, Y = np.meshgrid(box[0] + (np.arange(w) + .5) * c, box[1] + (np.arange(h) + .5) * c); gl = at(G, X, Y, 5.)
    im = Image.new("1", (w * 2, h * 2)); d = ImageDraw.Draw(im)       # 1 m or so: buildings of this tile and its neighbours, 1.5 m wider
    for i in range(-1, 2):
        for k in range(-1, 2):
            for p in glob.glob(f"{shapes_dir}/{tx + i}_{ty + k}/*.pkl"):
                q = pickle.load(open(p, "rb")); K2 = tile_scale(ty + k); x, y = _R.transform(mx + i * TW + q["foot"][:, 0].astype(float) * K2, my - k * TW + q["foot"][:, 1].astype(float) * K2); xy = np.column_stack([(x - box[0]) / c * 2 - .5, (y - box[1]) / c * 2 - .5]); e = 0
                for m in q["footlen"]:
                    r = xy[e:e + m]; e += m
                    if m > 2 and r.max() > 0 and r[:, 0].min() < w * 2 and r[:, 1].min() < h * 2: d.polygon([tuple(a) for a in r], fill=1)
    built = ndi.binary_dilation(np.asarray(im), iterations=2).reshape(h, 2, w, 2).any((1, 3))
    # over water the terrain model is empty: boats and bridges there are not trees
    near = ndi.distance_transform_edt(~known) * 5 < 7; land = at(near.astype("f4"), X, Y, 5., 0) > .5; hgt = S - gl; t = (hgt > 2.5) & (hgt < 42) & ~built & land
    c2 = ex / round(ex / 2); n = round(ex / 2); e = -ex / 2 + (np.arange(n) + .5) * c2; U, V = np.meshgrid(e, e); x, y = _R.transform(mx + U * K, my + V * K)      # 2 m cells squared to the map tile, south row first
    H = np.where(t, hgt, 0)[((y - box[1]) / c).astype(int).clip(0, h - 1), ((x - box[0]) / c).astype(int).clip(0, w - 1)]
    H[ndi.uniform_filter((H > 0).astype("f4"), 3) < .3] = 0                     # lamp posts, wires
    q = (np.clip(np.round(H), 0, 51) * 5).astype("u1"); nt = int((q > 0).sum())
    if nt <= 20: return None
    return gzip.compress(struct.pack("<4sHHd", b"VTT1", NG, n, units) + np.round(D * 10).astype("<i2").tobytes() + q.tobytes(), 9, mtime=0), nt
