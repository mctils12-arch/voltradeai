#!/usr/bin/env python3
"""moon_bake.py: bake the Moon's global base textures (client/public/space/moon/) from the official USGS mosaics.

    python3 scripts/moon_bake.py <work dir>            # downloads ~8.1 GB, needs numpy scipy pillow rasterio
    python3 scripts/moon_bake.py <work dir> --keep     # leave the source files in the work dir

Inputs, all free (USGS Astrogeology's public bucket, asc-pds-services on AWS Open Data):
  Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif   LROC WAC mosaic, 100 m/px (the mosaic Trek tiles), public domain
  Lunar_LRO_LOLA_DEM_Global_128ppd_v04.cub             LOLA laser altimetry, 237 m/px, public domain
plus client/public/space/moon_8k.jpg (LROC colour, nearly shadow free), already in the repo.

Outputs. All equirectangular, longitude -180 at the left edge, north at the top (the Trek tile frame):
  wac_4k.webp       4096x2048 grey  the WAC mosaic itself: what a view shows before any tile lands
  color_4k.webp     4096x2048 RGB   colour with the least baked-in shadow: the far view, lit by the relief
  slope_4k.webp     4096x4096 grey  two maps stacked: dh/dEast above, dh/dSouth below (encoding: SLOPE below)
  height_2k.webp    2048x1024 RGB   lossless; metres = (R*256 + G) * 4 - 9200
  relief/<x>_<y>.webp  1024x1024 RGB  lossless; metres = R*256 + G - 9200. Fine elevation, 333 m/px, for the 11.25 degree
                    squares listed in client/src/lib/celestial/moonRelief.ts; the outer 64 pixels ease into height_2k
  tone_1k.webp      1024x512  RGB   colour / WAC, both blurred: multiplies ANY WAC tile into the colour map's tone
That ratio map is why no loaded tile can show as a rectangle: every source lands on one tone by construction.
(Kaguya tiles sit a constant 1.13 below the WAC mosaic, measured on 60 Trek tiles; the renderer applies it.)

The LOLA cube stores longitude 0..360 although its header says -180..180. The bake checks the elevation against
the imagery (crater shading must correlate) and refuses to write if they do not line up.
"""
import os, re, subprocess, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np

BASE = "https://asc-pds-services.s3.us-west-2.amazonaws.com/mosaic/"
WAC = "Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif"
LOLA = "Lunar_LRO_LOLA_DEM_Global_128ppd_v04.cub"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "client", "public", "space", "moon")
R_M = 1_737_400.0
TREK_GAIN, TREK_OFFSET = 1.085, 8.8
HEIGHT_STEP_M, HEIGHT_BASE_M = 4, -9200   # mirrored in moonGlobeMath.ts (HEIGHT)
# SLOPE encoding, mirrored in the shader: byte = 127.5 + 127.5 * sign(s) * sqrt(min(|s|, 1))


def fetch(name, work):
    path = os.path.join(work, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    head = subprocess.run(["curl", "-sfI", BASE + name], capture_output=True, text=True, check=True).stdout
    size = int([l.split(":")[1] for l in head.splitlines() if l.lower().startswith("content-length")][0])
    n = 12
    step = (size + n - 1) // n

    def part(i):
        p = f"{path}.{i}"
        subprocess.run(["curl", "-sf", "--retry", "5", "-r", f"{i*step}-{min(size, (i+1)*step)-1}", "-o", p, BASE + name], check=True)
        return p

    with ThreadPoolExecutor(n) as ex:
        parts = list(ex.map(part, range(n)))
    with open(path + ".part", "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while chunk := f.read(1 << 24):
                    out.write(chunk)
            os.remove(p)
    if os.path.getsize(path + ".part") != size:
        raise SystemExit(f"{name}: short download")
    os.replace(path + ".part", path)
    return path


def _band(a):
    import rasterio
    path, w, h, j0, j1, lo = a
    with rasterio.open(path) as d:
        sw, sh = d.width, d.height
        xi = np.floor(np.linspace(0, sw, w + 1)).astype(int)
        out = np.zeros((j1 - j0, w), np.float32)
        for j in range(j0, j1):
            y0 = j * sh // h
            y1 = max(y0 + 1, (j + 1) * sh // h)
            v = d.read(1, window=((y0, y1), (0, sw))).astype(np.float64)
            ok = v > lo
            v[~ok] = 0
            s = np.concatenate([[0], np.cumsum(v.sum(0))])
            c = np.concatenate([[0], np.cumsum(ok.sum(0))])
            n = c[xi[1:]] - c[xi[:-1]]
            out[j - j0] = np.where(n > 0, (s[xi[1:]] - s[xi[:-1]]) / np.maximum(n, 1), np.nan)
    return j0, out


def area_average(path, w, lo=-1e9):
    """Area-average a big raster to w x w/2, ignoring samples at or below `lo` (each product's no-data values)."""
    h = w // 2
    edges = np.linspace(0, h, 33).astype(int)
    out = np.zeros((h, w), np.float32)
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for j0, b in ex.map(_band, [(path, w, h, edges[i], edges[i + 1], lo) for i in range(32)]):
            out[j0:j0 + len(b)] = b
    return out


def shrink(a, f):
    return a.reshape(a.shape[0] // f, f, a.shape[1] // f, f, *a.shape[2:]).mean((1, 3))


def blur(a, s):
    from scipy.ndimage import gaussian_filter
    sig = (s, s) + (0,) * (a.ndim - 2)
    return gaussian_filter(a, sig, mode=("nearest", "wrap") + ("nearest",) * (a.ndim - 2))


def blur_nan(a, s):
    m = np.isfinite(a)
    return blur(np.where(m, a, 0), s) / np.maximum(blur(m.astype(float), s), 1e-3)


def bake_relief(job):
    """One fine elevation square. x, y = its west/north corner on the 64 x 32 grid of 5.625 degrees."""
    import rasterio
    from PIL import Image
    from scipy.ndimage import map_coordinates
    x, y, lola = job
    n, edge = 1024, 64
    west, north = -180 + x * 5.625, 90 - y * 5.625
    lon, colat = west + (np.arange(n) + .5) * 11.25 / n, 90 - north + (np.arange(n) + .5) * 11.25 / n
    with rasterio.open(lola) as d:                       # 0..360, half metres
        r0, r1 = max(0, int((90 - north) * 128) - 4), min(d.height, int((101.25 - north) * 128) + 5)
        a = d.read(1, window=((r0, r1), (0, d.width))).astype(np.float32) * .5
    a = np.concatenate([a[:, -4:], a, a[:, :4]], 1)
    cols, rows = np.meshgrid((lon % 360) * 128 - .5 + 4, colat * 128 - .5 - r0)
    fine = map_coordinates(a, [rows, cols], order=1, mode="nearest")
    g = np.asarray(Image.open(os.path.join(OUT, "height_2k.webp")).convert("RGB")).astype(np.float32)
    g = (g[..., 0] * 256 + g[..., 1]) * HEIGHT_STEP_M + HEIGHT_BASE_M
    g = np.concatenate([g[:, -2:], g, g[:, :2]], 1)
    f = 2048 / 360
    cols, rows = np.meshgrid(((lon + 180) * f - .5) % 2048 + 2, colat * f - .5)
    coarse = map_coordinates(g, [rows, cols], order=1, mode="nearest")
    e = np.clip(np.minimum(np.arange(n) + .5, n - np.arange(n) - .5) / edge, 0, 1)
    e = e * e * (3 - 2 * e)
    w = np.minimum.outer(e, e)
    q = np.round(coarse * (1 - w) + fine * w - HEIGHT_BASE_M).astype(int)
    p = os.path.join(OUT, "relief", f"{x}_{y}.webp")
    Image.fromarray(np.dstack([q >> 8, q & 255, np.zeros_like(q)]).astype(np.uint8)).save(p, "WEBP", lossless=True, exact=True, quality=100, method=6)
    return f"relief/{x}_{y}.webp: {os.path.getsize(p)/1e6:.2f} MB"


def relief(lola):
    src = open(os.path.join(ROOT, "client/src/lib/celestial/moonRelief.ts")).read()
    src = src[src.index("RELIEF_PATCHES"):]
    squares = re.findall(r'\[(\d+), (\d+), "', src[:src.index("];")])
    os.makedirs(os.path.join(OUT, "relief"), exist_ok=True)
    with ProcessPoolExecutor(8) as ex:
        for line in ex.map(bake_relief, [(int(x), int(y), lola) for x, y in squares]):
            print(line)


def main():
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    work = sys.argv[1]
    os.makedirs(work, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    wac4 = area_average(fetch(WAC, work), 4096, 0)
    wac4 = np.nan_to_num(wac4, nan=0.0)
    # Trek serves this mosaic with a slightly lifted grey scale: fitted on 39 Trek z5 tiles (2026-12-27), worst error 3
    wac4 = np.where(wac4 > 0, wac4 * TREK_GAIN + TREK_OFFSET, 0)
    h4 = np.roll(area_average(fetch(LOLA, work), 4096, -32768) * 0.5, 2048, axis=1)   # 0..360 -> -180..180; 0.5 m units
    # registration check: west-lit imagery is brighter where the ground falls to the east
    wl, hl = shrink(wac4, 4), shrink(h4, 4)
    hp, gx = wl - blur(wl, 3), np.gradient(hl, axis=1)
    mid = slice(100, 412)
    r_ok, r_bad = (abs(np.corrcoef(g[mid].ravel(), hp[mid].ravel())[0, 1]) for g in (gx, np.roll(gx, 512, 1)))
    print(f"registration: |r| {r_ok:.3f} as placed, {r_bad:.3f} half a turn off")
    if r_ok < 0.1 or r_ok < 5 * r_bad:
        raise SystemExit("elevation and imagery do not line up; nothing written")

    def save(name, arr, **kw):
        p = os.path.join(OUT, name)
        Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8)).save(p, "WEBP", method=6, **kw)
        print(f"{name}: {os.path.getsize(p)/1e6:.2f} MB")

    save("wac_4k.webp", wac4, quality=66)
    col8 = np.asarray(Image.open(os.path.join(ROOT, "client/public/space/moon_8k.jpg")).convert("RGB")).astype(np.float32)
    col4 = shrink(col8, 2)
    save("color_4k.webp", col4, quality=72)

    d = np.pi / 2048 * R_M
    lat = (0.5 - (np.arange(2048) + 0.5) / 2048) * np.pi
    ge = (np.roll(h4, -1, 1) - np.roll(h4, 1, 1)) / (2 * d * np.maximum(np.cos(lat), 0.02))[:, None]
    gs = np.gradient(h4, d, axis=0)
    enc = lambda g: 127.5 + 127.5 * np.sign(g) * np.sqrt(np.minimum(np.abs(g), 1))
    save("slope_4k.webp", np.vstack([enc(ge), enc(gs)]), quality=66)

    q = np.round((shrink(h4, 2) - HEIGHT_BASE_M) / HEIGHT_STEP_M).astype(int)
    save("height_2k.webp", np.dstack([q >> 8, q & 255, np.zeros_like(q)]), lossless=True, exact=True)

    # tone: 0..2 mapped to 0..255. The WAC mosaic is near-terminator shadow poleward of ~70 deg; there the ratio is
    # held at its 66-deg ring so it never explodes (the shader fades to the colour map itself by then).
    c1, w1 = blur(shrink(col4, 4), 2.5), blur(shrink(wac4, 4), 2.5)
    tone = c1 / np.maximum(w1, 12)[..., None]
    ring = int(round((90 - 66) / 180 * 512))
    tone[:ring] = tone[ring]
    tone[-ring:] = tone[-ring - 1]
    print("tone p1/50/99", np.percentile(tone, [1, 50, 99]).round(2))
    save("tone_1k.webp", tone / 6 * 255, quality=90)

    relief(os.path.join(work, LOLA))

    if "--keep" not in sys.argv:
        for n in (WAC, LOLA):
            os.remove(os.path.join(work, n))


if __name__ == "__main__":
    main()
