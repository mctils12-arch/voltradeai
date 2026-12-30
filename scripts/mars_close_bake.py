#!/usr/bin/env python3
"""mars_close_bake.py: the sharpest ground round Mars's rovers and landers (client/public/space/mars/close/).

    npx tsx scripts/mars_close_base.mts <work dir> http://localhost:5000/space/mars/     # the map as it is there
    python3 scripts/mars_close_bake.py <work dir> [site ...]                             # needs numpy scipy pillow rasterio

Inputs, all free, on AWS Open Data (bucket astrogeo-ard, put on maps by USGS): HiRISE pictures at 25 cm a pixel and, where
two of them were taken of the same ground, heights measured from the pair at 1 m. NASA/JPL-Caltech/University of Arizona,
public domain.

Outputs for each site, 1.3 km square, two by two tiles of level 14 (marsClose.ts reads them):
  <site>.webp            1024 px, the whole patch, 1.3 m a pixel
  <site>_<col><row>.webp 1024 px each, sixteen of them, 0.32 m a pixel
  <site>.bin             heights, 2.5 m a cell (only where they were measured)

How: a HiRISE picture lies 0 to 1.5 km off the planet-wide mosaic. The shift is found by correlating the two after both are
reduced to the detail they share (8 to 60 m), then again in 81 windows, which gives a move that varies over the patch; what
is left is 1.5 to 6 m. The picture takes the mosaic's contrast in the shared detail and its brightness beyond 55 m, and runs
out into the mosaic over the last 95 m. The heights get the same move, a level and a slight tilt to agree with the
planet-wide ones, and run out over 150 m.
"""
import io, json, math, os, sys, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform
from scipy import ndimage as nd

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MULTIPLEX="NO")
ARD = "/vsicurl/https://astrogeo-ard.s3.us-west-2.amazonaws.com/mars/mro/hirise/"
OUT = os.environ.get("MARS_OUT") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "client", "public", "space", "mars", "close")
WORK = sys.argv[1] if len(sys.argv) > 1 else "."
LONLAT = "+proj=longlat +R=3396190 +no_defs"
MARGIN = 64


# picture, and how far it lies off the mosaic (rows, columns of level 14, 2.54 m)
PICTURE = {
    "curiosity": ("controlled/dtm/ESP_019698_1750_ESP_019988_1750/ESP_019988_1750_RED_A_01_ORTHO.tif", -3, -48),
    "perseverance": ("uncontrolled/ESP_081956_1985_RED/ESP_081956_1985_RED.tif", -26, 5),
    "ingenuity": ("uncontrolled/ESP_036618_1985_RED/ESP_036618_1985_RED.tif", -22, -7),
    "insight": ("uncontrolled/ESP_061684_1845_RED/ESP_061684_1845_RED.tif", -53, 8),
    "zhurong": ("controlled/dtm/ESP_069665_2055_ESP_069731_2055/ESP_069731_2055_RED_A_01_ORTHO.tif", 17, -18),
    "opportunity": ("controlled/dtm/ESP_018701_1775_ESP_018846_1775/ESP_036753_1775_RED_A_01_ORTHO.tif", -30, -13),
    "spirit": ("controlled/dtm/PSP_001513_1655_PSP_001777_1650/PSP_001513_1655_RED_A_01_ORTHO.tif", 102, 60),
    "beagle2": ("uncontrolled/ESP_037145_1915_RED/ESP_037145_1915_RED.tif", -75, 3),
    "pathfinder": ("controlled/dtm/PSP_002391_1995_PSP_001890_1995/PSP_001890_1995_RED_A_01_ORTHO.tif", -602, 152),
    "viking1": ("controlled/dtm/PSP_001521_2025_PSP_001719_2025/PSP_001521_2025_RED_A_01_ORTHO.tif", 38, 47),
    "viking2": ("controlled/dtm/PSP_002055_2280_PSP_001976_2280/PSP_002055_2280_RED_A_01_ORTHO.tif", -59, -38),
}
# heights, and the picture of the same pair, which says how they lie
HEIGHTS = {
    "curiosity": ("controlled/dtm/ESP_019698_1750_ESP_019988_1750/DTEEC_019698_1750_019988_1750_U01.tif",
        "controlled/dtm/ESP_019698_1750_ESP_019988_1750/ESP_019988_1750_RED_A_01_ORTHO.tif", -3, -48),
    "insight": ("controlled/dtm/ESP_037262_1845_ESP_036761_1845/DTEEC_037262_1845_036761_1845_U01.tif",
        "controlled/dtm/ESP_037262_1845_ESP_036761_1845/ESP_036761_1845_RED_A_01_ORTHO.tif", 0, 0),
    "zhurong": ("controlled/dtm/ESP_069665_2055_ESP_069731_2055/DTEEC_069665_2055_069731_2055_A01.tif",
        "controlled/dtm/ESP_069665_2055_ESP_069731_2055/ESP_069731_2055_RED_A_01_ORTHO.tif", 17, -18),
    "opportunity": ("controlled/dtm/ESP_018701_1775_ESP_018846_1775/DTEEC_018701_1775_018846_1775_U01.tif",
        "controlled/dtm/ESP_018701_1775_ESP_018846_1775/ESP_018701_1775_RED_A_01_ORTHO.tif", -30, -13),
    "spirit": ("controlled/dtm/PSP_001513_1655_PSP_001777_1650/DTEEC_001513_1655_001777_1650_U01.tif",
        "controlled/dtm/PSP_001513_1655_PSP_001777_1650/PSP_001513_1655_RED_A_01_ORTHO.tif", 102, 60),
    "pathfinder": ("controlled/dtm/PSP_002391_1995_PSP_001890_1995/DTEEC_002391_1995_001890_1995_A01.tif",
        "controlled/dtm/PSP_002391_1995_PSP_001890_1995/PSP_001890_1995_RED_A_01_ORTHO.tif", -605, 151),
    "viking1": ("controlled/dtm/PSP_001521_2025_PSP_001719_2025/DTEEC_001521_2025_001719_2025_U01.tif",
        "controlled/dtm/PSP_001521_2025_PSP_001719_2025/PSP_001521_2025_RED_A_01_ORTHO.tif", 38, 47),
    "viking2": ("controlled/dtm/PSP_002055_2280_PSP_001976_2280/DTEEC_002055_2280_001976_2280_A01.tif",
        "controlled/dtm/PSP_002055_2280_PSP_001976_2280/PSP_002055_2280_RED_A_01_ORTHO.tif", -59, -38),
}


def base_map(site, z, margin, what):
    """The mosaic's grey ("p", level 13) or heights ("h", level 11) on the level-z grid of the patch, `margin` cells more all round."""
    j = json.load(open(f"{WORK}/{site}.json"))
    tiles, lv, pad, side, ty = (j["pics"], 13, 0, 256, np.uint8) if what == "p" else (j["h"], 11, 2, 260, np.float32)
    xs, ys = sorted({t[0] for t in tiles}), sorted({t[1] for t in tiles})
    m = np.zeros((256 * len(ys) + 2 * pad, 256 * len(xs) + 2 * pad), np.float32)
    for x, y in tiles:
        t = np.fromfile(f"{WORK}/{site}_{what}_{x}_{y}.bin", ty)
        t = t.reshape(256, 256, 2)[..., 0] if what == "p" else t.reshape(side, side)
        a, b = 256 * (y - ys[0]), 256 * (x - xs[0])
        m[a:a + side, b:b + side] = t
    k, one = 2 ** (z - lv), 2 ** (z - 14) * 256
    i = np.arange(2 * one + 2 * margin) + .5 - margin
    X = ((j["gx"] - 1) * one + i) / k - xs[0] * 256 - .5 + pad
    Y = ((j["gy"] - 1) * one + i) / k - ys[0] * 256 - .5 + pad
    return nd.map_coordinates(m, np.meshgrid(Y, X, indexing="ij"), order=1)


def frame_gap(b):
    """Zeros that reach the edge of what was read are outside the picture; any others are shadows or glints."""
    s = nd.binary_opening(b[::4, ::4], iterations=2)
    l, _ = nd.label(s)
    e = np.unique(np.r_[l[0], l[-1], l[:, 0], l[:, -1]])
    m = np.isin(l, e[e > 0])
    if m.any():
        m = nd.binary_dilation(m, iterations=2)
    return m.repeat(4, 0).repeat(4, 1)


def fill_specks(v, good):
    """A zero inside the frame is ground too dark or a craft too bright for the camera: what lies round it says which."""
    l, _ = nd.label((v <= 0) & good, np.ones((3, 3)))
    some = v[::16, ::16]
    typical = np.median(some[some > 0])
    for i, b in enumerate(nd.find_objects(l)):
        b = tuple(slice(max(0, q.start - 2), q.stop + 2) for q in b)
        m = l[b] == i + 1
        r = v[b][nd.binary_dilation(m, iterations=2) & ~m]
        r = r[r > 0]
        if r.size:
            v[b][m] = r.max() if r.mean() > 1.35 * np.median(v[b][v[b] > 0]) or r.mean() > 1.6 * typical else r.min()
    return v


def read(site, file, z, margin, dy, dx):
    """A HiRISE file on the level-z grid of the patch, of the ground that lies (dy, dx) of its cells away. NaN = nothing."""
    j = json.load(open(f"{WORK}/{site}.json"))
    one, d = 2 ** (z - 14) * 256, 180 / 2 ** z / 256
    n = 2 * one + 2 * margin
    west, north = -180 + ((j["gx"] - 1) * one - margin - dx) * d, 90 - ((j["gy"] - 1) * one - margin - dy) * d
    heights = "/DTE" in file
    with rasterio.open(ARD + file) as q:
        def px(lon, lat):
            x, y = transform(LONLAT, q.crs, [lon], [lat])
            return ~q.transform * (x[0], y[0])
        a, b = px(west, north), px(west + n * d, north - n * d)
        f, lv = (b[0] - a[0]) / n, 1
        while f / lv >= 2:
            lv *= 2
        c0, r0 = math.floor(a[0]) - 8 * lv, math.floor(a[1]) - 8 * lv
        cn, rn = math.ceil((b[0] - c0) / lv) + 16, math.ceil((b[1] - r0) / lv) + 16
        cn, rn = cn + -cn % 4, rn + -rn % 4
        none = q.nodata if q.nodata is not None else 0
        v = q.read(1, window=rasterio.windows.Window(c0, r0, cn * lv, rn * lv), boundless=True, fill_value=none, out_shape=(rn, cn),
                   resampling=rasterio.enums.Resampling.average if lv > 1 else rasterio.enums.Resampling.nearest).astype(np.float32)
    good = v != none
    if heights:
        good &= v > -1e5
    else:
        good = ~frame_gap(~(good & (v > 0)))
    v = np.where(good, v, 0)
    if not good.any():
        raise RuntimeError(f"{file} holds nothing at {site} (some of these files are empty at full size)")
    if not heights:
        v = fill_specks(v, good)
    sg = .5 * math.sqrt(max(0, (f / lv) ** 2 - 1))
    if sg > .2:
        v = nd.gaussian_filter(v, sg) / np.maximum(nd.gaussian_filter(good.astype(np.float32), sg), 1e-3)
    X = (a[0] - c0 + (np.arange(n) + .5) * f) / lv - .5
    Y = (a[1] - r0 + (np.arange(n) + .5) * (b[1] - a[1]) / n) / lv - .5
    G = np.meshgrid(Y, X, indexing="ij")
    out = nd.map_coordinates(v, G, order=1)
    out[nd.map_coordinates(good.astype(np.float32), G, order=1) < .999] = np.nan
    return out


def shared(a):
    a = np.where(np.isfinite(a), a, np.nanmean(a))
    return nd.gaussian_filter(a, 3) - nd.gaussian_filter(a, 24)


def shift(m, h, reach):
    """How far h must move to lie on m: rows, columns, and how alike they then are."""
    n = m.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    a, b = (m - m.mean()) * w, (h - h.mean()) * w
    c = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))))) / np.sqrt((a * a).sum() * (b * b).sum())
    k = n // 2
    q = c[k - reach:k + reach + 1, k - reach:k + reach + 1]
    i, j = np.unravel_index(q.argmax(), q.shape)
    return i - reach, j - reach, float(q.max())


def move(site, file, dy, dx):
    """How far the picture must still move at each level 14 cell of the patch: one affine move, then what is left, smoothed."""
    m, h = shared(base_map(site, 14, MARGIN, "p")), shared(read(site, file, 14, MARGIN, dy, dx))
    at = np.arange(64, m.shape[0] - 63, 64)
    L = np.array([(y, x, *shift(m[y - 64:y + 64, x - 64:x + 64], h[y - 64:y + 64, x - 64:x + 64], 24)) for y in at for x in at])
    y, x, my, mx, c = L.T
    A = lambda y, x: np.c_[np.ones(y.size), (y.ravel() - y0) / 256, (x.ravel() - x0) / 256]
    y0, x0 = y.mean(), x.mean()
    A0, want, g = A(y, x), np.c_[my, mx], c > max(.35, np.median(c) * .7)
    for _ in range(6):
        P = np.linalg.lstsq(A0[g] * c[g, None], want[g] * c[g, None], rcond=None)[0]
        r = np.hypot(*(A0 @ P - want).T)
        g = (r < max(1.2, 2 * np.median(r[g]))) & (c > .3)
    print(f"{site}: {g.sum()} of {len(L)} windows agree, {np.sqrt((r[g] ** 2).mean()) * 2.54:.1f} m left", flush=True)
    k = len(at)
    left, w = (want - A0 @ P).T.reshape(2, k, k), np.where((r < 6) & (c > .4), c, 0).reshape(k, k)
    sm = [nd.gaussian_filter(q * w, .8) / (nd.gaussian_filter(w, .8) + .15) for q in left]

    def of(Y, X):
        Y, X = Y + MARGIN, X + MARGIN
        u = [np.clip((Y - at[0]) / 64, 0, k - 1), np.clip((X - at[0]) / 64, 0, k - 1)]
        return (A(Y, X) @ P).T.reshape(2, *Y.shape) + np.stack([nd.map_coordinates(q, u, order=1) for q in sm])
    return of


def ramp(d, width):
    t = np.clip(d / width, 0, 1)
    return t * t * (3 - 2 * t)


def blur(a, s):
    g = np.isfinite(a)
    return nd.gaussian_filter(np.where(g, a, 0), s) / np.maximum(nd.gaussian_filter(g.astype(np.float32), s), 1e-3)


def picture(site):
    file, dy, dx = PICTURE[site]
    N, M = 4096, 160
    of, H = move(site, file, dy, dx), read(site, file, 17, M, dy * 8, dx * 8)
    g = np.arange(0, N, 16) + 7.5
    Y, X = np.meshgrid(g, g, indexing="ij")
    mv = of(Y / 8 - .4375, X / 8 - .4375) * 8
    I, J = np.meshgrid(np.arange(N, dtype=np.float32), np.arange(N, dtype=np.float32), indexing="ij")
    at = [q + M - nd.map_coordinates(v, [(I - 7.5) / 16, (J - 7.5) / 16], order=1, mode="nearest") for q, v in ((I, mv[0]), (J, mv[1]))]
    fin = np.isfinite(H)
    h, ok = nd.map_coordinates(np.where(fin, H, 0), at, order=1), nd.map_coordinates(fin.astype(np.float32), at, order=1) > .999
    m = base_map(site, 17, 0, "p")
    small = lambda a: a.reshape(512, 8, 512, 8).mean((1, 3))
    w = small(ok.astype(np.float32))
    hs, ms = small(np.where(ok, h, 0)) / np.maximum(w, 1e-3), small(m)
    hs[w < .5] = np.nan
    a, b = blur(hs, 2.5) - blur(hs, 14), blur(ms, 2.5) - blur(ms, 14)
    q = np.isfinite(a) & (w > .9)
    gain = (a[q] * b[q]).sum() / (a[q] ** 2).sum() / max(np.corrcoef(a[q], b[q])[0, 1], .6)
    out = gain * h + nd.zoom(blur(ms, 22) - gain * blur(hs, 22), 8, order=1, mode="nearest", grid_mode=True)
    out = np.where(out > 200, 200 + 55 * np.tanh((out - 200) / 55), out)
    out = np.where(out < 24, 24 * np.exp((out - 24) / 24), out)
    e = np.minimum(np.minimum(I, N - 1 - I), np.minimum(J, N - 1 - J))
    W = ramp(e, 300) * ramp(nd.distance_transform_edt(ok[::8, ::8]).repeat(8, 0).repeat(8, 1) * 8 - 16, 300)
    grey = np.uint8(np.clip(m * (1 - W) + np.nan_to_num(out) * W, 1, 255) + .5)
    size = 0

    def put(a, name):
        b = io.BytesIO()
        Image.fromarray(a).save(b, "webp", quality=82, method=6)
        open(f"{OUT}/{name}.webp", "wb").write(b.getvalue())
        return len(b.getvalue())
    for y in range(4):
        for x in range(4):
            size += put(grey[y * 1024:y * 1024 + 1024, x * 1024:x * 1024 + 1024], f"{site}_{x}{y}")
    return size + put(np.uint8(grey.reshape(1024, 4, 1024, 4).mean((1, 3)) + .5), site)


def heights(site):
    if site not in HEIGHTS:
        return 0
    file, pair, dy, dx = HEIGHTS[site]
    n, M = 518, 40
    of, h, m = move(site, pair, dy, dx), read(site, file, 14, M, dy, dx), base_map(site, 14, 3, "h")
    g = np.arange(n) - 3.
    Y, X = np.meshgrid(g, g, indexing="ij")
    mv, fin = of(Y, X), np.isfinite(h)
    at = [Y + M - mv[0], X + M - mv[1]]
    a, ok = nd.map_coordinates(np.where(fin, h, 0), at, order=1), nd.map_coordinates(fin.astype(np.float32), at, order=1) > .999
    q, A = nd.binary_erosion(ok, iterations=3).ravel(), np.c_[np.ones(n * n), (Y.ravel() - 256) / 256, (X.ravel() - 256) / 256]
    a = a + (A @ np.linalg.lstsq(A[q], (m - a).ravel()[q], rcond=None)[0]).reshape(n, n)
    print(f"{site}: the heights measured and the planet-wide ones differ by {(m - a).ravel()[q].std():.1f} m", flush=True)
    e = np.minimum(np.minimum(Y, 511 - Y), np.minimum(X, 511 - X))
    W = ramp(np.maximum(e, 0), 60) * ramp(nd.distance_transform_edt(ok) - 3, 50)
    out = np.where(ok, a, m) * W + m * (1 - W)
    base = round(float(np.median(out)))
    d = np.diff(np.int16(np.round((out - base) * 10)), axis=1, prepend=0).astype(np.int16).view(np.uint16)
    z = zlib.compress(np.int16([base]).tobytes() + (d & 255).astype(np.uint8).tobytes() + (d >> 8).astype(np.uint8).tobytes(), 9)
    open(f"{OUT}/{site}.bin", "wb").write(z)
    return len(z)


def one(site):
    return site, picture(site) + heights(site)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(3) as ex:
        for site, size in ex.map(one, sys.argv[2:] or list(PICTURE)):
            print(f"{site}: {size / 1e6:.2f} MB", flush=True)
