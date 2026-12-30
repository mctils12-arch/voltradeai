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


ALL = {f.__name__: f for f in (jupiter, saturn, uranus, neptune, rings, thin_rings)}
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for n in sys.argv[2:] or ALL:
        ALL[n]()
