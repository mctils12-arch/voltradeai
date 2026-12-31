#!/usr/bin/env python3
"""worlds_bake.py: bake the maps of the planets and moons that worlds/worldGlobe.ts draws (client/public/space/worlds/).

    python3 -I scripts/worlds_bake.py <source dir> [name ...]     # needs numpy scipy pillow rasterio

Every map is equirectangular, longitude -180 at the left edge (east to the right), north at the top.
  <id>_s.webp   1024 wide: what a planet far off is drawn with
  <id>_l.webp   up to 4096 wide: fetched when it fills a good part of the window
  <id>_rings.webp  1 row high, lossless: colour and how much light it stops, from the inner edge to the outer

Sources and licences (each may be used in a paid product; the credit lines are in worlds/*.ts):
  Jupiter, Saturn, Uranus, Neptune, Saturn's rings: solarsystemscope.com, CC BY 4.0, "based on NASA elevation and imagery
  data" (the Jupiter map is Cassini's of December 2000, its poles painted in). Changed here: colours of Saturn, Uranus and
  Neptune graded, ring colours warmed, maps turned so that longitude 0 is in the middle.
"""
import os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, gaussian_filter

Image.MAX_IMAGE_PIXELS = None
SRC = sys.argv[1]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "client", "public", "space", "worlds")
SSS = os.path.join(SRC, "sss")


def save(name, a, q=84, small=1024, large=4096):
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    for tag, w, quality in ((("l", min(large, im.width), q),) if large else ()) + (("s", small, 82),):
        im.resize((w, w // 2), Image.LANCZOS).save(os.path.join(OUT, f"{name}_{tag}.webp"), quality=quality, method=6)
    print(name, {f: os.path.getsize(os.path.join(OUT, f)) // 1000 for f in sorted(os.listdir(OUT)) if f.startswith(name + "_")}, "KB")


def load(f):
    return np.asarray(Image.open(os.path.join(SSS, f)).convert("RGB")).astype(np.float32)


def jupiter():
    a = load("8k_jupiter.jpg")
    # the white zones are clipped to a cold blue-white in the source: warmed to cream, as Juno and Hubble show them
    l = a.mean(2, keepdims=True)
    warm = np.array([1.035, 0.985, 0.905], np.float32)
    k = np.clip((l - 120) / 110, 0, 1)
    a = a * (1 + (warm - 1) * (0.35 + 0.65 * k))
    save("jupiter", a, 88)


def saturn():
    a = load("2k_saturn.jpg")
    l = a @ np.array([.3, .59, .11], np.float32)
    # one gold to cream family, with the source's own light and dark; the green cast of its north is not in Cassini's pictures
    gold = np.stack([np.interp(l, [90, 150, 200, 240], c) for c in ([128, 184, 224, 250], [108, 158, 196, 230], [82, 118, 146, 188])], 2)
    a = 0.3 * a + 0.7 * gold
    save("saturn", a, 90, large=2048)


def uranus():
    a = load("2k_uranus.jpg")
    H = a.shape[0]
    lat = 90 - (np.arange(H) + .5) / H * 180
    # pale blue-green, a brighter hood over the pole that now faces the Sun (north, since about 2014), a belt near 45
    base = np.array([163, 211, 218], np.float32)
    hood = 1 / (1 + np.exp(-(lat - 45) / 3.5))
    band = 1 + .07 * hood - .045 * np.exp(-((lat - 38) / 7) ** 2) - .03 * np.exp(-((lat + 8) / 14) ** 2) + .02 * np.exp(-((lat + 45) / 6) ** 2)
    out = base[None, None] * band[:, None, None] * np.ones((1, a.shape[1], 1), np.float32)
    save("uranus", out, 92, large=0)


def neptune():
    a = load("2k_neptune.jpg")
    l = a @ np.array([.25, .45, .30], np.float32)
    # the picture everybody knows was stretched to a deep blue; the 2024 reprocessing (Irwin et al.) found it nearly as pale
    # as Uranus and a little bluer. This keeps a touch more blue than an eye would see, so the clouds stand out
    d = (l - gaussian_filter(l, 60, mode=("nearest", "wrap"))) / 60
    z = gaussian_filter1d(l.mean(1), 12)[:, None]
    base = np.array([116, 172, 212], np.float32)
    zone = 1 + .16 * (z - z.mean()) / (np.ptp(z) + 1e-3)
    out = base[None, None] * zone[..., None] * (1 + .45 * np.clip(d, -1, 0)[..., None])
    white = np.clip(d * 1.5, 0, 1)[..., None]
    out = out * (1 - white) + np.array([238, 246, 252], np.float32) * white
    save("neptune", out, 90, large=2048)


def rings():
    r = np.asarray(Image.open(os.path.join(SSS, "2k_saturn_ring_alpha.png")).convert("RGBA")).astype(np.float32).mean(0)
    al, n = r[:, 3] / 255, len(r)
    # edges in the picture against the published radii (km): C ring inner 74,658, B outer 117,580, Encke gap 133,589, A outer 136,775
    g = np.abs(np.gradient(gaussian_filter1d(al, 1.5)))
    find = lambda lo, hi: lo + int(np.argmax(g[lo:hi]))
    px = np.array([find(1340, 1400), find(1890, 1960)], float)
    km = np.array([117_580., 136_775.])
    a, b = np.polyfit(px, km, 1)
    print(f"  {a:.2f} km a pixel, inner edge {b:.0f}; Encke at {b + a * (1780 + int(np.argmin(al[1780:1880]))):.0f} (133,589); C ring starts {b + a * int(np.argmax(al > .06)):.0f} (74,658)")
    R0, R1, N = 66_900., 140_500., 2048
    rk = R0 + (np.arange(N) + .5) / N * (R1 - R0)
    at = lambda v: np.interp(rk, b + a * np.arange(n), v, left=0, right=0)
    A = at(al)
    A[rk > 136_780] = 0
    A[(rk > 66_900) & (rk < 74_500)] = .012                                  # D ring
    A = np.maximum(A, .16 * np.exp(-((rk - 140_180) / 40) ** 2))              # F ring
    C = np.stack([at(r[:, c]) for c in range(3)], 1)
    lum = C.mean(1, keepdims=True)
    tone = np.array([1.13, 1.0, .84])
    C = lum * tone * 1.62 + 12
    C[rk > 136_780] = [190, 176, 158]
    out = np.concatenate([np.clip(C, 0, 255), A[:, None] * 255], 1)[None].round().astype(np.uint8)
    Image.fromarray(np.repeat(out, 1, 0), "RGBA").save(os.path.join(OUT, "saturn_rings.webp"), lossless=True, exact=True)
    print("rings", os.path.getsize(os.path.join(OUT, "saturn_rings.webp")), "bytes")


def thin_rings():
    """The narrow rings of Uranus and Neptune, from their measured radii and widths (km). Light stopped: spread over the
    pixels a ring falls on and raised, or a 5 km ring would be invisible from anywhere."""
    for name, r0, r1, tone, lines, dust in (
        ("uranus", 41_000, 52_000, (118, 122, 128), [(41_837, 2, .35), (42_234, 2.5, .4), (42_571, 2.5, .4), (44_718, 8, .5), (45_661, 9, .5), (47_176, 1.6, .4), (47_627, 3, .5), (48_300, 5, .5), (50_024, 2, .15), (51_149, 58, .85)], []),
        ("haumea", 2_210, 2_365, (176, 168, 160), [(2_287, 70, .55)], []),
        ("quaoar", 2_450, 4_130, (170, 150, 134), [(2_520, 12, .22), (4_057, 40, .5)], []),
        ("neptune", 40_500, 63_700, (150, 128, 116), [(53_200, 110, .22), (57_200, 90, .06), (62_932, 45, .55)], [(41_900, 2_000, .035), (55_200, 4_000, .03)])):
        N = 2048
        km = r0 + (np.arange(N * 8) + .5) / (N * 8) * (r1 - r0)
        px = (r1 - r0) / N
        a = np.zeros(N * 8)
        for r, w, o in lines:
            half = max(w, px * 1.1) / 2
            a = np.maximum(a, min(1, o * min(1, (w / (2 * half)) ** .45)) * np.clip((half - np.abs(km - r)) / (px / 4) + .5, 0, 1))
        for r, w, o in dust:
            a = np.maximum(a, o * np.exp(-((km - r) / (w / 2)) ** 4))
        a = a.reshape(N, 8).mean(1)
        out = np.concatenate([np.tile(np.array(tone, float), (N, 1)), a[:, None] * 255], 1)[None].round().astype(np.uint8)
        Image.fromarray(out, "RGBA").save(os.path.join(OUT, name + "_rings.webp"), lossless=True, exact=True)


# ── ground: the USGS and NASA mosaics (public domain) ───────────────────────

def read(f, w, floor=1):
    """A mosaic at `w` wide, longitude -180 at the left; and where it holds anything (0..1)."""
    import rasterio
    from rasterio.enums import Resampling
    from math import cos, pi, radians
    with rasterio.open(os.path.join(SRC, f)) as d:
        c = d.crs.to_dict() if d.crs else {}
        k = float(c.get("R", c.get("a", 1))) * pi / 180 * cos(radians(float(c.get("lat_ts", 0))))
        left = float(c.get("lon_0", 0)) + d.transform.c / k if abs(d.transform.c) > 400 else d.transform.c
        m = d.read(out_shape=(d.count, w // 2, w), resampling=Resampling.average, masked=True)
    a = np.moveaxis(np.ma.getdata(m).astype(np.float32), 0, 2)
    has = ~np.ma.getmaskarray(m).any(0) & np.isfinite(a).all(2)
    if a.max() <= 255 and a.min() >= 0:
        has &= a.max(2) > floor
    a[~has] = 0
    r = int(round((left + 180) / 360 * w)) % w
    return np.roll(a, r, 1), np.roll(has, r, 1)


def blur(a, s):
    k = int(s // 5)
    if k > 1:                       # a wide blur on a smaller copy: the same to the eye, a hundred times quicker
        b = a[..., None] if a.ndim == 2 else a
        H, W = b.shape[:2]
        h, w = max(8, H // k), max(16, W // k)
        g = np.stack([np.asarray(Image.fromarray(b[..., c]).resize((w, h), Image.BOX)) for c in range(b.shape[2])], 2)
        g = np.pad(blur(g, s * w / W), ((0, 0), (4, 4), (0, 0)), mode="wrap")
        out = np.stack([np.asarray(Image.fromarray(g[..., c]).resize((W, H), Image.BICUBIC, box=(4, 0, w + 4, h))) for c in range(g.shape[2])], 2)
        return out[..., 0] if a.ndim == 2 else out
    return gaussian_filter(a, (s, s) + (0,) * (a.ndim - 2), mode=("nearest", "wrap") + ("nearest",) * (a.ndim - 2))


def cloudy(h, w, seed, first=4, octaves=7, gain=.6):
    """smooth noise that meets itself at the sides, -1..1"""
    r, out, amp = np.random.default_rng(seed), np.zeros((h, w), np.float32), 1.
    for o in range(octaves):
        n = first * 2 ** o
        if n * 2 > w:
            break
        g = np.asarray(Image.fromarray(np.pad(r.standard_normal((n, 2 * n)).astype(np.float32), 2, mode="wrap")).resize((w + 4 * w // (2 * n), h + 4 * h // n), Image.BICUBIC))
        y, x = 2 * h // n, 2 * w // (2 * n)
        out += amp * g[y:y + h, x:x + w]
        amp *= gain
    return out / out.std() / 3


def fill(a, has, seed=1):
    """What no spacecraft saw: the tones around it, spread out, with made-up ground of the same roughness. The cards say so."""
    if has.all():
        return a
    a = a if a.ndim == 3 else a[..., None]
    H, W = has.shape
    k = has.astype(np.float32)[..., None]
    solid = np.clip((blur(k, W / 700) - .5) * 2, 0, 1) * k         # the mosaic's own ragged edge is trimmed off
    base = np.zeros_like(a)
    got = np.zeros_like(k)
    for s in (W / 12, W / 40, W / 130):
        m = blur(solid, s)
        v = blur(a * solid, s) / np.maximum(m, 1e-4)
        t = np.clip(m * 3, 0, 1)
        base = base * (1 - t) + v * t if s != W / 12 else v
        got = np.maximum(got, m)
    mean = (a * solid).sum((0, 1)) / solid.sum()
    t = np.clip(got * 12, 0, 1)
    base = base * t + mean * (1 - t)
    rough = np.sqrt((((a - blur(a * solid, W / 130) / np.maximum(blur(solid, W / 130), 1e-3)) ** 2) * solid).sum((0, 1)) / solid.sum())
    n = cloudy(H, W, seed, 8)[..., None]
    out = a * solid + (base + n * rough * 1.6) * (1 - solid)
    return out


def tint(l, stops):
    """grey 0..255 to colour: [(grey, (r, g, b)), ...]"""
    x = [s[0] for s in stops]
    return np.stack([np.interp(l, x, [s[1][c] for s in stops]) for c in range(3)], 2)


def level(a, lo=.5, hi=99.5, to=(20, 235)):
    p, q = np.percentile(a, [lo, hi])
    return np.clip((a - p) / (q - p), 0, 1.08) * (to[1] - to[0]) + to[0]


def lats(h):
    return (90 - (np.arange(h) + .5) / h * 180)[:, None]


def lons(w):
    return ((np.arange(w) + .5) / w * 360 - 180)[None]


def even(l, amount, wide=70, model=None):
    """Takes out `amount` of the slow light and dark of a mosaic (its pictures were taken under different lights), and puts
    the body's own in its place."""
    low = blur(l, l.shape[1] / wide)
    own = low.mean() if model is None else low.mean() * model
    return np.maximum(l + amount * (own - low), 0)


def relief(name, f, w, seed=1, metres=1):
    """<id>_h.webp: heights without the planet-wide shape, grey 0..255 = plus or minus the metres printed (worlds/*.ts holds them)."""
    a, has = read(f, w)
    a = fill(a, has, seed)[..., 0] if not has.all() else a[..., 0]
    a = a * metres
    a = a - blur(a, w / 24)
    m = float(np.percentile(np.abs(a), 99.8))
    p = os.path.join(OUT, name + "_h.webp")
    Image.fromarray(np.clip(a / m * 127 + 128, 0, 255).round().astype(np.uint8)).save(p, quality=86, method=6)
    print(name, "heights: +-%d m," % m, os.path.getsize(p) // 1000, "KB")


def mercury():
    a, has = read("Mercury_MESSENGER_ClrMosaic_global_665m_v3.tif", 4096)
    a = fill(a, has)
    l = level(a.mean(2), .3, 99.8, (28, 240))
    # the mosaic's false colour is MESSENGER's near infrared: kept as a faint tint over the grey-brown the eye would see
    hue = blur(a, 2) / np.maximum(blur(a, 2).mean(2, keepdims=True), 1)
    save("mercury", tint(l, [(0, (20, 18, 17)), (110, (112, 103, 94)), (255, (244, 236, 224))]) * (1 + .35 * (hue - hue.mean((0, 1)))), 82)
    relief("mercury", "Mercury_Messenger_USGS_DEM_Global_665m_v2.tif", 2048)


def venus():
    a, has = read("Venus_Magellan_C3-MDIR_Global_Mosaic_2025m.tif", 4096)
    l = level(fill(a, has)[..., 0], .5, 99.7, (18, 240))
    save("venus", tint(l, [(0, (38, 17, 8)), (90, (132, 68, 28)), (170, (214, 136, 62)), (255, (255, 226, 160))]), 80)
    relief("venus", "Venus_Magellan_Topography_Global_4641m_v02.tif", 2048)


def io():
    a, has = read("Io_GalileoSSI-Voyager_Global_Mosaic_ClrMerge_1km.tif", 4096)
    a = fill(a, has)
    l = a.mean(2, keepdims=True)
    # the mosaic mixes in near infrared, which turns its yellows green: back to the straw and rust Galileo's true colour shows
    a = l + (a - l) * np.array([.95, .55, 1.05], np.float32) + np.array([16, 2, -16], np.float32)
    save("io", 255 * (np.clip(a, 0, 255) / 255) ** .8, 84)


def europa():
    a, has = read("Europa_Voyager_GalileoSSI_global_mosaic_500m.tif", 4096)
    trailing = turn(lons(4096), 90) * np.cos(np.radians(lats(2048)))
    l = level(even(fill(a, has)[..., 0], .75, 40, 1 - .30 * np.clip(trailing + .1, 0, 1)), .3, 99.7, (15, 245))
    # brown where it is dark at large scale (salts from below), white-blue ice between
    k = np.clip((blur(l, 5) - 60) / 130, 0, 1)[..., None]
    c = tint(l, [(0, (58, 34, 22)), (90, (142, 104, 76)), (160, (206, 188, 164)), (255, (250, 249, 246))])
    save("europa", c * (1 - .10 * k) + .10 * k * np.stack([l * .96, l * 1.0, l * 1.05], 2), 82)


def ganymede():
    a, has = read("Ganymede_Voyager_GalileoSSI_Global_ClrMosaic_1435m.tif", 4096)
    a = fill(a, has)
    l = a.mean(2, keepdims=True)
    a = l + (a - l) * .30                              # its two spacecraft saw colour differently: most of it goes, a warm grey stays
    save("ganymede", a * np.array([1.05, 1.0, .93], np.float32), 82)


def callisto():
    a, has = read("Callisto_Voyager_GalileoSSI_global_mosaic_1km.tif", 4096)
    l = level(even(fill(a, has)[..., 0], .8, 30), .3, 99.8, (15, 245))
    save("callisto", tint(l, [(0, (22, 18, 15)), (100, (98, 84, 70)), (180, (170, 154, 134)), (255, (250, 246, 238))]), 82)


def titan():
    a, has = read("Titan_ISS_P19658_Mosaic_Global_4km.tif", 2048)
    l = level(even(fill(a, has)[..., 0], .35, 24), 1, 99, (20, 235))
    save("titan", tint(blur(l, .6), [(0, (62, 34, 14)), (128, (150, 98, 46)), (255, (232, 184, 112))]), 86, large=2048)


def triton():
    a, has = read("Triton_Voyager2_ClrMosaic_GlobalFill_600m.tif", 4096)
    l = level(fill(a, has).mean(2), .5, 99.7, (45, 245))      # its false colour goes; pink-white ice, greyer where it is dark
    save("triton", tint(l, [(0, (58, 54, 54)), (110, (150, 134, 126)), (190, (222, 204, 192)), (255, (252, 243, 236))]), 86, large=2048)


def pluto():
    a, has = read("Pluto_NewHorizons_Global_Mosaic_300m_Jul2017_8bit.tif", 4096)
    l = level(fill(a, has, 5)[..., 0], .3, 99.7, (22, 240))
    save("pluto", tint(l, [(0, (30, 16, 10)), (70, (92, 58, 40)), (140, (178, 144, 114)), (205, (226, 204, 176)), (255, (252, 244, 230))]), 82)
    relief("pluto", "Pluto_NewHorizons_Global_DEM_300m_Jul2017_16bit.tif", 2048)


def charon():
    a, has = read("Charon_NewHorizons_Global_Mosaic_300m_Jul2017_8bit.tif", 4096)
    l = level(fill(a, has, 6)[..., 0], .3, 99.8, (22, 236))
    c = tint(l, [(0, (24, 22, 21)), (120, (118, 112, 107)), (255, (240, 236, 232))])
    red = np.clip((lats(2048) - 58 + cloudy(2048, 4096, 9, 4) * 14) / 16, 0, 1)[..., None]        # Mordor Macula, tarred red by Pluto's air
    save("charon", c * (1 - .55 * red) + .55 * red * c * np.array([.98, .70, .55]), 82, large=2048)
    relief("charon", "Charon_NewHorizons_Global_DEM_300m_Jul2017_16bit.tif", 2048)


def ceres():
    a, has = read("Ceres_Dawn_FC_DLR_global_20ppd_Oct2015.tif", 4096)
    l = level(fill(a, has)[..., 0], .3, 99.95, (20, 250))
    save("ceres", tint(l, [(0, (18, 18, 19)), (120, (98, 97, 98)), (200, (170, 171, 174)), (255, (250, 252, 255))]), 82)
    relief("ceres", "Ceres_Dawn_FC_HAMO_DTM_DLR_Global_60ppd_Oct2016.tif", 2048)


def vesta():
    a, has = read("Vesta_Dawn_FC_HAMO_Mosaic_Global_74ppd.tif", 4096)
    l = level(even(fill(a, has)[..., 0], .8, 14), .3, 99.8, (18, 240))
    save("vesta", tint(l, [(0, (22, 20, 19)), (120, (118, 112, 104)), (255, (246, 240, 230))]), 82, large=2048)
    relief("vesta", "Vesta_Dawn_HAMO_DTM_DLR_Global_48ppd.tif", 2048)


def icy(name, f, stops, w=4096, own=None, seed=1, large=2048):
    a, has = read(f, w)
    l = fill(a, has, seed)[..., 0]
    k = np.abs(np.arange(w) - w / 2)[None] < w * .04                              # a seam where the source's two edges met
    j = l[:, w // 2 - 6:w // 2 + 6]
    step = gaussian_filter1d(j[:, 6:].mean(1) - j[:, :6].mean(1), w / 200)[:, None]
    x = (np.arange(w) - w / 2)[None]
    l = np.where(k, l - np.sign(x + .5) * step / 2 * np.clip(1 - np.abs(x) / (w * .04), 0, 1), l)
    l = level(even(l, .85, 20, own(lons(w), lats(w // 2)) if own else None), .3, 99.8, (20, 242))
    save(name, tint(l, stops), 82, large=large)


ICE = [(0, (24, 24, 25)), (128, (134, 133, 131)), (255, (252, 251, 248))]
turn = lambda lon, at: np.cos(np.radians(lon - at))          # 1 at that longitude, -1 opposite


def mimas():
    icy("mimas", "mimas/Cassini_DLR/MI_170630_DLR_basemap_degrees.tif", ICE)


def enceladus():
    icy("enceladus", "Enceladus_Cassini_mosaic_global_110m.tif", [(0, (52, 74, 84)), (128, (164, 176, 180)), (255, (254, 255, 255))])
    relief("enceladus", "Enceladus_Cassini_DEM_global_200m_schenk2024.tif", 2048, metres=1000)


def tethys():
    icy("tethys", "Tethys_Cassini_mosaic_global_293m.tif", ICE, own=lambda o, a: 1 + .07 * turn(o, -90) - .16 * np.clip(turn(o, -90), 0, 1) ** .5 * np.exp(-(a / 17) ** 2))


def dione():
    icy("dione", "Dione_Cassini_Voyager_mosaic_global_154m.tif", ICE, own=lambda o, a: 1 + .24 * turn(o, -90) * np.cos(np.radians(a)))


def rhea():
    icy("rhea", "Rhea_Cassini_Voyager_mosaic_global_417m.tif", [(0, (24, 23, 22)), (128, (130, 126, 120)), (255, (250, 247, 240))], own=lambda o, a: 1 + .14 * turn(o, -90) * np.cos(np.radians(a)))


def iapetus():
    a, has = read("Iapetus_Cassini_Voyager_mosaic_global_783m.tif", 4096)
    # here the light and dark is the moon's own: snow on one face, soot on the other
    l = level(fill(a, has)[..., 0], .3, 99.8, (14, 244))
    save("iapetus", tint(l, [(0, (12, 8, 6)), (70, (46, 32, 23)), (120, (128, 112, 98)), (170, (214, 206, 192)), (255, (252, 249, 242))]), 82, large=2048)


def phobos():
    icy("phobos", "Phobos_Viking_Mosaic_40ppd_DLRcontrol.tif", [(0, (18, 15, 13)), (128, (104, 92, 82)), (255, (206, 192, 176))])


# ── Uranus' moons and Deimos: NASA's 3D resources (free to use), 1440 wide ───

THREE_D = os.environ.get("NASA3D", "/home/claude/nasa3d/Images and Textures")


def half(name, folder, stops, seed, void=4, top=None):
    a = np.asarray(Image.open(os.path.join(THREE_D, folder, folder + ".jpg")).convert("L")).astype(np.float32)
    a = np.asarray(Image.fromarray(a).resize((2048, 1024), Image.BICUBIC))
    has = blur((a > void).astype(np.float32), 3) > .9 if top is None else (blur(a, 6) < top)
    l = fill(a, has, seed)[..., 0]
    save(name, tint(level(even(l, .5, 12), .3, 99.7, (24, 236)), stops), 84, large=2048)


WARM = [(0, (30, 27, 25)), (128, (134, 126, 118)), (255, (250, 244, 236))]


def miranda():
    half("miranda", "Uranus - Miranda", ICE, 11)


def ariel():
    half("ariel", "Uranus - Ariel", WARM, 12)


def umbriel():
    half("umbriel", "Uranus - Umbriel", [(0, (22, 22, 24)), (128, (104, 103, 104)), (255, (226, 226, 226))], 13)


def titania():
    half("titania", "Uranus - Titania", WARM, 14)


def oberon():
    half("oberon", "Uranus - Oberon", [(0, (28, 23, 21)), (128, (124, 112, 104)), (255, (246, 238, 230))], 15)


def deimos():
    half("deimos", "Mars - Deimos", [(0, (30, 26, 22)), (128, (124, 110, 97)), (255, (222, 206, 188))], 16, top=205)


# ── never visited: made up, in the colours telescopes measured ──────────────

def made(name, seed, tones, spot=None, first=3, soft=1.):
    W, H = 1024, 512
    n = cloudy(H, W, seed, first, 7, .55) + .35 * cloudy(H, W, seed + 50, 24, 4, .7)
    l = np.clip(.5 + n * .30 * soft, 0, 1) * 255
    c = tint(l, tones)
    if spot:
        lon, lat, size, rgb = spot
        d = np.hypot((np.mod(lons(W) - lon + 180, 360) - 180) * np.cos(np.radians(lats(H))), lats(H) - lat) / size + cloudy(H, W, seed + 9, 6) * .5
        k = np.clip(1.4 - d, 0, 1)[..., None]
        c = c * (1 - k) + k * c * np.array(rgb)
    save(name, c, 82, large=0)


def eris():
    made("eris", 21, [(0, (176, 172, 168)), (128, (222, 219, 214)), (255, (252, 251, 248))], soft=.8)


def haumea():
    made("haumea", 22, [(0, (150, 150, 152)), (128, (206, 206, 206)), (255, (246, 247, 248))], spot=(60, 12, 38, (.86, .62, .50)))


def makemake():
    made("makemake", 23, [(0, (128, 86, 60)), (128, (204, 164, 132)), (255, (244, 222, 198))])


def gonggong():
    made("gonggong", 24, [(0, (66, 32, 20)), (128, (136, 76, 50)), (255, (206, 146, 112))])


def quaoar():
    made("quaoar", 25, [(0, (62, 40, 30)), (128, (124, 92, 74)), (255, (204, 180, 160))])


def orcus():
    made("orcus", 26, [(0, (84, 84, 86)), (128, (142, 142, 143)), (255, (216, 217, 219))])


def sedna():
    made("sedna", 27, [(0, (88, 34, 18)), (128, (162, 78, 46)), (255, (220, 146, 106))])


ALL = {f.__name__: f for f in (jupiter, saturn, uranus, neptune, rings, thin_rings, mercury, venus, io, europa, ganymede, callisto, titan, triton, pluto, charon, ceres, vesta, mimas, enceladus, tethys, dione, rhea, iapetus, phobos, miranda, ariel, umbriel, titania, oberon, deimos, eris, haumea, makemake, gonggong, quaoar, orcus, sedna)}
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for n in sys.argv[2:] or ALL:
        ALL[n]()
