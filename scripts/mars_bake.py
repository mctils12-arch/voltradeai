#!/usr/bin/env python3
"""mars_bake.py: bake Mars's base maps and the levelling of its orbiter pictures (client/public/space/mars/).

    python3 scripts/mars_bake.py <work dir>      # reads ~14 GB, needs numpy scipy pillow rasterio; each step is kept
                                                 # in the work dir and skipped when it is already there

Inputs, all free, all on AWS Open Data:
  Mars_Viking_MDIM21_ClrMosaic_global_232m.tif   Viking Orbiter colour, 232 m/px (NASA/JPL/USGS), public domain
  mesa_ctx_image_6m_v1.tif                       MESA: 48,000 Context Camera pictures in one map, 5 m/px, CC BY 4.0
  mesa_mars_dem_18m_v1.tif                       MESA elevation, 18 m/px, CC BY 4.0. An ESTIMATE: worked out from single
                                                 pictures by a neural network and levelled to NASA's laser heights (MOLA)
  footprints/tiles/<t>/<t>_image_index.tif       MESA: which picture covers which pixel, 36 x 18 files of ten degrees

Outputs, all equirectangular, longitude -180 at the left edge, north at the top:
  color_4k.webp   4096x2048 RGB   Viking's colour with the Sun's shading taken out and graded to what an eye would see
  tone_4k.webp    4096x2048 RGB   colour for one unit of levelled grey, x 100: turns any orbiter picture into the map's tone
  slope_4k.webp   4096x4096 grey  dh/dEast above, dh/dSouth below; byte = 127.5 + 127.5 * sign(s) * sqrt(min(|s|, 1))
  height_2k.webp  2048x1024 RGB   lossless; metres = (R*256 + G) * 2 - 8800
  levels.bin      one gain and one offset a picture (read by parseLevels in marsTiles.ts)
  levels/<col>_<row>.bin          for each 2.3 km cell of a ten degree file: the picture that covers it and what is
                                  still to add there (read by parseLevelCells); only the files in view are loaded

Why the levels: the pictures were taken over twenty years, at every hour and through every amount of dust, so the raw
mosaic is a patchwork whose neighbours differ by 30 grey steps on average. Each picture gets a gain (so that the fine
contrast agrees with its neighbours') and every cell of it a correction to the brightness of the sunless Viking map,
averaged over that picture's own ground only. Both sides of a seam then sit on the same map.
"""
import csv, io, json, os, re, struct, subprocess, sys, urllib.request, zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", VSI_CACHE="TRUE")
VIKING = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/Mars_Viking_MDIM21_ClrMosaic_global_232m.tif"
MESA = "https://planetarydems.s3.us-west-2.amazonaws.com/mars/mesa/v1/"
CTX, DEM = MESA + "ctx_image/mesa_ctx_image_6m_v1.tif", MESA + "dem/mesa_mars_dem_18m_v1.tif"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("MARS_OUT") or os.path.join(ROOT, "client", "public", "space", "mars")
R_M = 3_396_190.0
N = 1029                  # the working grid: 1029 x 1029 a ten degree square, 576 m
CELL, CELLS = 4, 258      # one correction every 4 grid pixels (2.3 km), 258 a side: mirrored in marsTiles.ts (LEVEL_CELLS)
MORE_STEP = 3             # grey steps to one unit of a stored correction: mirrored in marsTiles.ts
STEP_M, BASE_M = 2, -8800
LUM = np.array([.30, .59, .11], np.float32)
WRAP = ("nearest", "wrap")
SQUARES = [(lon, lat) for lat in range(-90, 90, 10) for lon in range(-180, 180, 10)]


def name(lon, lat):
    return "E%s%03d_N%s%02d" % ("p" if lon >= 0 else "-", abs(lon), "p" if lat >= 0 else "-", abs(lat))


def square(r, c):
    return np.s_[r * N:(r + 1) * N, c * N:(c + 1) * N]


def fetch(url, path):
    """A big file in 64 MB parts, sixteen at a time."""
    if os.path.exists(path):
        return path
    head = subprocess.run(["curl", "-sfI", url], capture_output=True, text=True, check=True).stdout
    size = int([l.split(":")[1] for l in head.splitlines() if l.lower().startswith("content-length")][-1])
    part, step = path + ".part", 64 << 20
    with open(part, "wb") as f:
        f.truncate(size)
    fd = os.open(part, os.O_WRONLY)

    def one(a):
        b = min(size, a + step) - 1
        for _ in range(5):
            r = subprocess.run(["curl", "-sf", "--retry", "3", "-r", f"{a}-{b}", url], capture_output=True)
            if len(r.stdout) == b - a + 1:
                os.pwrite(fd, r.stdout, a)
                return
        raise SystemExit("short download: " + url)

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, range(0, size, step)))
    os.close(fd)
    os.replace(part, path)
    return path


# ── 1. everything on the 576 m grid ──
def pull(a):
    """One ten degree square of the picture index and the pictures, straight from the big files' own overviews."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    lon, lat, work = a
    t = name(lon, lat)
    out = f"{work}/grid/{t}.npz"
    if os.path.exists(out):
        return
    with rasterio.open(f"/vsicurl/{MESA}footprints/tiles/{t}/{t}_image_index.tif") as d:
        ix = d.read(1, out_shape=(N, N), resampling=Resampling.nearest)
    with rasterio.open("/vsicurl/" + CTX) as d:
        x0, x1 = round((lon + 180) / 360 * d.width), round((lon + 190) / 360 * d.width)
        y0, y1 = round((80 - lat) / 180 * d.height), round((90 - lat) / 180 * d.height)
        c = d.read(1, window=Window(x0, y0, x1 - x0, y1 - y0), out_shape=(N, N), resampling=Resampling.average)
    rows = urllib.request.urlopen(f"{MESA}footprints/tiles/{t}/{t}_frames.csv", timeout=60).read().decode()
    np.savez_compressed(out, ix=ix.astype(np.int16), c=c, n=len(list(csv.DictReader(io.StringIO(rows)))))


def viking_square(a):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    path, c, r = a
    with rasterio.open(path) as d:
        return c, r, d.read(window=Window(c * 2560, r * 2560, 2560, 2560), out_shape=(3, N, N), resampling=Resampling.average)


def grid(work):
    p = lambda f: os.path.join(work, f)
    if not os.path.exists(p("vik576.npy")):
        v = np.lib.format.open_memmap(p("vik576.tmp.npy"), "w+", np.uint8, (18 * N, 36 * N, 3))
        with ProcessPoolExecutor(4) as ex:
            for c, r, b in ex.map(viking_square, [(fetch(VIKING, p("viking.tif")), c, r) for r in range(18) for c in range(36)], chunksize=4):
                v[square(r, c)] = b.transpose(1, 2, 0)
        v.flush()
        os.replace(p("vik576.tmp.npy"), p("vik576.npy"))
    os.makedirs(p("grid"), exist_ok=True)
    with ProcessPoolExecutor(12) as ex:
        list(ex.map(pull, [(lon, lat, work) for lon, lat in SQUARES]))
    if os.path.exists(p("base.json")):
        return
    v = np.load(p("vik576.npy"), mmap_mode="r")
    ids, pic, vik = np.full((18 * N, 36 * N), -1, np.int32), np.zeros((18 * N, 36 * N), np.uint8), np.zeros((18 * N, 36 * N), np.uint8)
    base, total = {}, 0
    for r in range(18):
        for c in range(36):
            t, s = name(-180 + c * 10, 80 - r * 10), square(r, c)
            z = np.load(p(f"grid/{t}.npz"))
            n, ix = int(z["n"]), z["ix"]
            base[t] = (total, n)
            ids[s] = np.where((ix >= 0) & (z["c"] > 0), ix.astype(np.int32) + total, -1)
            pic[s] = z["c"]
            vik[s] = np.round(v[s].astype(np.float32) @ LUM)
            total += n
    for k, q in dict(ID=ids, X=pic, Y=vik).items():
        np.save(p(f"m_{k}.npy"), q)
    json.dump(base, open(p("base.json"), "w"))
    print("pictures", total)


# ── 2. the globe's own maps ──
def grade(c, lat):
    """The same sums as grade() in marsGlobe.ts: Viking's red and violet filters are not what an eye sees."""
    l = np.maximum(c @ LUM, 4)[..., None]
    ch, tone, keep = c / l, np.array([1.43, .90, .555], np.float32), np.array([.38, .40, .26], np.float32)
    ice = np.clip((np.abs(lat) - 58) / 8, 0, 1)[:, None, None] * np.clip((l - 105) / 60, 0, 1)
    ice = ice * ice * (3 - 2 * ice)
    return l * ((tone + (ch - tone) * keep) * (1 - ice) + (1 + (ch - 1) * .25) * ice)


def heights(work):
    import rasterio
    path = os.path.join(work, "dem8k.npy")
    if not os.path.exists(path):
        with rasterio.open("/vsicurl/" + DEM) as d:
            z = d.read(1, out_shape=(4096, 8192), resampling=rasterio.enums.Resampling.average, masked=True)
        z = np.where(np.ma.getmaskarray(z), np.nan, z.filled(np.nan)).astype(np.float32)
        bad = ~np.isfinite(z) | (z < -9000)
        for y in range(len(z)):            # the holes at the poles: the nearest good ring's mean, so there is no pit
            if bad[y].all():
                z[y] = np.nan
            elif bad[y].any():
                z[y, bad[y]] = np.nanmean(z[y])
        rows, m = np.arange(len(z)), np.array([np.nanmean(q) if np.isfinite(q).any() else np.nan for q in z], np.float32)
        ok = np.isfinite(m)
        z = np.where(np.isfinite(z), z, np.interp(rows, rows[ok], m[ok])[:, None])
        np.save(path, z)
    return np.load(path)


def maps(work):
    from PIL import Image
    from scipy.ndimage import gaussian_filter, uniform_filter
    save = lambda a, f, **k: Image.fromarray(a).save(os.path.join(OUT, f), method=6, **k)
    small = lambda q, w, h: np.stack([np.asarray(Image.fromarray(q[..., k].astype(np.float32)).resize((w, h), Image.BOX)) for k in range(q.shape[-1])], -1)
    z = heights(work)
    h, w = z.shape
    lat = np.radians(90 - (np.arange(h) + .5) * 180 / h)
    south = np.pi * R_M / h
    gx = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / (2 * south * np.maximum(np.cos(lat), .02)[:, None])
    gy = np.gradient(z, axis=0) / south
    v = np.load(os.path.join(work, "vik576.npy"), mmap_mode="r")
    c = np.asarray(Image.fromarray(np.asarray(v[::2, ::2])).resize((w, h), Image.LANCZOS)).astype(np.float32)
    # what the slopes explain of the brightness, fitted in windows of 61 px, is the Sun in the picture: most of it goes
    mean = lambda q: uniform_filter(q, 61, mode=WRAP)
    high = lambda q: q - mean(q)
    l, a, b = high(np.log(np.maximum(c @ LUM, 6))), high(np.clip(gx, -.6, .6)), high(np.clip(gy, -.6, .6))
    aa, bb, ab, la, lb = mean(a * a) + 2e-5, mean(b * b) + 2e-5, mean(a * b), mean(l * a), mean(l * b)
    det = aa * bb - ab * ab
    shade = (la * bb - lb * ab) / det * a + (lb * aa - la * ab) / det * b
    print("the slopes explain", (1 - np.var(l - shade) / np.var(l)).round(3), "of the fine brightness")
    col = np.clip(c * np.exp(-np.clip(shade, -.9, .9) * .85)[..., None], 0, 255)
    np.save(os.path.join(work, "flat8k.npy"), (col @ LUM).astype(np.float32))
    col = small(col, 4096, 2048)
    # colour fringes: the three filters' pictures are a pixel or two apart, so the colour is taken softer than the light
    soft = np.stack([gaussian_filter(col[..., k], 2.2, mode=WRAP) for k in range(3)], -1)
    soft /= np.maximum(soft @ LUM, 4)[..., None]
    col = np.clip(grade(soft * np.maximum(col @ LUM, 4)[..., None], 90 - (np.arange(2048) + .5) * 180 / 2048), 0, 255)
    save(np.round(col).astype(np.uint8), "color_4k.webp", quality=88)
    q = np.clip(np.round((small(z[..., None], 2048, 1024)[..., 0] - BASE_M) / STEP_M), 0, 65535).astype(np.int32)
    save(np.stack([q >> 8, q & 255, 0 * q], -1).astype(np.uint8), "height_2k.webp", lossless=True, quality=100)
    code = lambda s: np.round(127.5 + 127.5 * np.sign(s) * np.sqrt(np.minimum(np.abs(s), 1))).astype(np.uint8)
    save(np.vstack([code(small(g[..., None], 4096, 2048)[..., 0]) for g in (gx, gy)]), "slope_4k.webp", quality=86)
    b = np.stack([gaussian_filter(col[..., k], 1.6, mode=WRAP) for k in range(3)], -1)
    save(np.clip(np.round(b / np.maximum(b @ LUM, 8)[..., None] * 100), 0, 255).astype(np.uint8), "tone_4k.webp", quality=84)


# ── 3. one gain a picture ──
def statistics(work):
    """Means and spreads of each picture inside 9 km cells."""
    p = lambda f: os.path.join(work, f)
    if os.path.exists(p("cells.npz")):
        return np.load(p("cells.npz"))
    ids, pic, vik = (np.load(p(f"m_{k}.npy"), mmap_mode="r") for k in ("ID", "X", "Y"))
    h, w = ids.shape
    c, band, acc = 16, 512, []
    across = (w + c - 1) // c
    for y0 in range(0, h, band):
        i = np.asarray(ids[y0:y0 + band])
        cell = (((np.arange(len(i)) // c) + y0 // c)[:, None] * across + (np.arange(w) // c)[None, :]).ravel()
        i = i.ravel()
        x, y = (np.asarray(q[y0:y0 + band]).ravel().astype(np.float32) for q in (pic, vik))
        m = (i >= 0) & (x > 1) & (x < 254) & (y > 0)
        k, x, y = i[m].astype(np.int64) * (1 << 24) + cell[m], x[m], y[m]
        o = np.argsort(k, kind="stable")
        k = k[o]
        b = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
        acc.append([k[b]] + [np.add.reduceat(q[o].astype(np.float64), b) for q in (x, y, x * x, y * y, x * y, np.ones(len(x), np.float32))])
    k, sx, sy, sxx, syy, sxy, n = [np.concatenate(q) for q in zip(*acc)]
    ok = n >= 60
    k, sx, sy, sxx, syy, sxy, n = [q[ok] for q in (k, sx, sy, sxx, syy, sxy, n)]
    mx, my = sx / n, sy / n
    np.savez(p("cells.npz"), id=(k >> 24).astype(int), cell=(k & ((1 << 24) - 1)).astype(int), mx=mx, my=my, n=n, pictures=int(ids.max()) + 1,
             vx=np.maximum(sxx / n - mx ** 2, 0), vy=np.maximum(syy / n - my ** 2, 0), cv=sxy / n - mx * my)
    return np.load(p("cells.npz"))


def gains(work):
    """Where two pictures share a 9 km cell, gain x (their own fine contrast) should agree: hazy days get more, crisp ones
    less. What a picture's contrast should be at all comes from how it goes with Viking's."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import lsqr
    d = statistics(work)
    n, i, w = int(d["pictures"]), d["id"], d["n"]
    of = lambda v: np.bincount(i, v * w, n) / np.maximum(np.bincount(i, w, n), 1e-9)
    ex, ey = d["mx"] - of(d["mx"])[i], d["my"] - of(d["my"])[i]
    vx, vy, both = of(ex * ex) + of(d["vx"]), of(ey * ey) + of(d["vy"]), of(ex * ey) + of(d["cv"])
    ratio, corr = np.sqrt((vy + 1) / (vx + 1)), both / np.sqrt((vx + 1) * (vy + 1))
    good = np.bincount(i, w, n) > 500
    prior = np.where(good, np.clip(ratio * np.clip(.55 + .5 * corr, .4, 1), .10, .8), np.median(ratio[good]) * .7)
    want = np.log(np.clip(prior * 1.7, .12, 1.15))
    ok = (w > 50) & (d["vx"] > 1)
    o = np.argsort(d["cell"][ok], kind="stable")
    i, cell, w, ls = (q[ok][o] for q in (i, d["cell"], w, .5 * np.log(d["vx"] + 4)))
    a, b, diff, wt = [], [], [], []
    for k in (1, 2):
        s = np.where(cell[k:] == cell[:-k])[0]
        a.append(i[s]); b.append(i[s + k]); diff.append(ls[s + k] - ls[s]); wt.append(np.sqrt(np.minimum(w[s], w[s + k]) / 256))
    a, b, diff, wt = map(np.concatenate, (a, b, diff, wt))
    m, hold = len(a), .9
    rows, cols = np.r_[np.arange(m), np.arange(m), m + np.arange(n)], np.r_[a, b, np.arange(n)]
    x = lsqr(csr_matrix((np.r_[wt, -wt, np.full(n, hold)], (rows, cols)), (m + n, n)), np.r_[wt * diff, hold * want], iter_lim=300)[0]
    miss = lambda q: np.average(np.abs(q[a] - q[b] - diff), weights=wt).round(3)
    print("contrast of neighbours: off by", miss(np.zeros(n)), "raw,", miss(x), "levelled")
    return np.clip(np.exp(x), .10, 1.3).astype(np.float32)


# ── 4. a correction for every 2.3 km of every picture ──
def levels(work):
    from scipy.ndimage import gaussian_filter, map_coordinates
    p = lambda f: os.path.join(work, f)
    ids, pic, vik = (np.load(p(f"m_{k}.npy"), mmap_mode="r") for k in ("ID", "X", "Y"))
    g = gains(work)
    n = len(g)
    starts, counts = [0] * 648, [0] * 648
    for t, (first, k) in json.load(open(p("base.json"))).items():
        e = re.match(r"E(p|-)(\d+)_N(p|-)(\d+)", t)
        lon, lat = int(e[2]) * (1 if e[1] == "p" else -1), int(e[4]) * (1 if e[3] == "p" else -1)
        starts[(80 - lat) // 10 * 36 + (lon + 180) // 10], counts[(80 - lat) // 10 * 36 + (lon + 180) // 10] = first, k
    assert max(counts) < 255              # an id in a cell file is one byte, 255 = no picture

    def off(r):
        i = np.asarray(ids[r * N:(r + 1) * N]).ravel()
        ok = i >= 0
        i = i[ok]
        d = np.asarray(vik[r * N:(r + 1) * N]).ravel()[ok].astype(np.float32) - g[i] * np.asarray(pic[r * N:(r + 1) * N]).ravel()[ok]
        return np.bincount(i, d, n), np.bincount(i, minlength=n)

    with ThreadPoolExecutor(3) as ex:
        s, w = map(sum, zip(*ex.map(off, range(18))))
    o = np.where(w > 0, s / np.maximum(w, 1), 0)
    flat = np.load(p("flat8k.npy"))       # the sunless Viking map; what hard shadows are left in it are held down
    broad = gaussian_filter(flat, 8, mode=WRAP)
    flat = gaussian_filter(broad + 14 * np.tanh((flat - broad) / 14), 1.2, mode=WRAP)

    def wanted(r, c):
        y, x = (((np.arange(CELLS) + .5) * CELL / N + k) * 10 * 8192 / 360 - .5 for k in (r, c))
        y0, x0 = max(0, int(y[0]) - 3), int(x[0]) - 3
        rows, cols = np.arange(y0, min(4096, int(y[-1]) + 5)), np.arange(x0, int(x[-1]) + 5) % 8192
        return map_coordinates(flat[rows][:, cols], np.meshgrid(y - y0, x - x0, indexing="ij"), order=1, mode="nearest")

    def one(k):
        r, c = divmod(k, 36)
        cell = lambda q: np.pad(np.asarray(q[square(r, c)]), ((0, 3), (0, 3)), "edge").reshape(CELLS, CELL, CELLS, CELL).transpose(0, 2, 1, 3).reshape(CELLS, CELLS, CELL * CELL)
        i, x = cell(ids), cell(pic).astype(np.float32)
        dom = np.sort(i, 2)[..., CELL * CELL // 2]      # the picture in the middle of the sorted sixteen: the one covering most, or near it
        m = (i == dom[..., None]) & (dom[..., None] >= 0)
        w = m.sum(2).astype(np.float32)
        d = ((wanted(r, c)[..., None] - np.where(dom >= 0, g[dom], 0)[..., None] * x - np.where(dom >= 0, o[dom], 0)[..., None]) * m).sum(2)
        near, reach = [], 4
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                a = np.s_[max(0, -dy):CELLS - max(0, dy), max(0, -dx):CELLS - max(0, dx)]
                b = np.s_[max(0, dy):CELLS - max(0, -dy), max(0, dx):CELLS - max(0, -dx)]
                near.append((a, b, np.exp(-(dx * dx + dy * dy) / (2 * 1.9 ** 2)) * (dom[a] == dom[b])))
        den, more = np.zeros((CELLS, CELLS), np.float32), np.zeros((CELLS, CELLS), np.float32)
        for a, b, q in near:
            den[a] += q * w[b]
        for _ in range(4):                              # again on what is left: near a picture's edge an average looks to one side only
            e, num = d - more * w, np.zeros((CELLS, CELLS), np.float32)
            for a, b, q in near:
                num[a] += q * e[b]
            more += num / np.maximum(den, 1e-3)
        more[dom < 0] = 0
        idb = np.where(dom >= 0, dom - starts[k], 255).astype(np.int64)
        q = np.clip(np.round(more / MORE_STEP), -127, 127).astype(np.int64)
        left = lambda z: np.diff(z, axis=1, prepend=0)  # less the pixel to the left; the corrections also less the row above
        raw = (left(idb) % 256).astype(np.uint8).tobytes() + (np.diff(left(q), axis=0, prepend=0) % 256).astype(np.uint8).tobytes()
        z = zlib.compress(raw, 9)
        with open(os.path.join(OUT, "levels", f"{c}_{r}.bin"), "wb") as f:
            f.write(z)
        return len(z)

    os.makedirs(os.path.join(OUT, "levels"), exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        size = list(ex.map(one, range(648)))
    lim = [(float(g.min()), float(g.max())), (float(np.percentile(o, .02)), float(np.percentile(o, 99.98)))]
    code = lambda v, l: np.clip(np.round((v - l[0]) / (l[1] - l[0]) * 255), 0, 255).astype(np.uint8).tobytes()
    with open(os.path.join(OUT, "levels.bin"), "wb") as f:
        f.write(struct.pack("<649I", *starts, n) + struct.pack("<4f", *lim[0], *lim[1]) + code(g, lim[0]) + code(o, lim[1]))
    print("levels", round(sum(size) / 1e6, 1), "MB in 648 files, the largest", max(size))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    os.makedirs(sys.argv[1], exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    grid(sys.argv[1])
    maps(sys.argv[1])
    levels(sys.argv[1])
