#!/usr/bin/env python3
"""Packs the pictures facades.py rendered, and the sky, into client/public/city3d/looks/ and index.json.

    python3 pack_looks.py RENDERED_FOLDER     # needs numpy, pillow, rasterio

walls-*.webp: each wall type as seen under an overcast sky. relief-*.webp: red and green = how sun from the left and from
the right lands on it, blue = where the glass is. One 512 px square a wall type, in the order of kits.ts.
"""
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import rasterio
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CITY = os.path.join(HERE, "..", "..", "client", "public", "city3d")
PX = 512


def srgb(c):
    return np.where(c < .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-6) ** (1 / 2.4) - .055)


def rendered(path):
    with rasterio.open(path) as f:  # 16 bits a colour, which pillow would cut to 8
        a = np.moveaxis(f.read((1, 2, 3)), 0, -1).astype(float)
    a /= 65535 if a.max() > 255 else 255
    return np.stack([np.asarray(Image.fromarray(a[..., k].astype("float32")).resize((PX, PX), Image.LANCZOS)) for k in range(3)], -1).clip(0, 1)


def sky(w=1024, h=256):
    """A clear afternoon with fair weather clouds, as window panes see it: straight up at the top, the horizon at the bottom."""
    rng = np.random.default_rng(4)
    az, el = np.meshgrid((np.arange(w) + .5) / w * 2 * np.pi - np.pi, (1 - (np.arange(h) + .5) / h) * np.pi / 2)
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    sun = np.array([-.74, -.40, .60])
    g = np.clip(d @ (sun / np.linalg.norm(sun)), 0, 1)
    t = np.clip(d[..., 2:], 0, 1) ** .55
    out = np.array([.66, .76, .86]) * (1 - t) + np.array([.10, .23, .52]) * t + np.array([1, .9, .7]) * (g ** 8 * .18 + g ** 64 * .5)[..., None]
    q, n = d / np.maximum(d[..., 2:], .09) * np.array([1, 1, 0]) * 1.3 + 7, 0
    for k in range(6):
        grid, p = rng.random((64, 64, 64)), q * 2 ** k
        i = np.floor(p).astype(int)
        f = p - i
        f = f * f * (3 - 2 * f)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    n = n + grid[(i[..., 0] + a) % 64, (i[..., 1] + b) % 64, (i[..., 2] + c) % 64] * np.prod([f[..., j] if v else 1 - f[..., j] for j, v in enumerate((a, b, c))], 0) / 2 ** k
    n = n / 1.97
    c = (np.clip((n - .5) * 6, 0, 1) * np.clip(d[..., 2] * 7, 0, 1) * .9)[..., None]
    out = out * (1 - c) + c * np.array([.98, .97, .96]) * (.72 + .28 * np.clip((.75 - n) * 4, 0, 1))[..., None]
    return Image.fromarray((srgb(np.clip(out / 1.25, 0, 1)) * 255).round().astype("u1"))


def main():
    with open(os.path.join(HERE, "..", "..", "client", "src", "lib", "city3d", "kits.ts")) as f:
        ids = re.findall(r'K\("(\w+)"', f.read())
    walls, relief, mean = np.zeros((PX * len(ids), PX, 3), "u1"), np.zeros((PX * len(ids), PX, 3), "u1"), []
    for i, name in enumerate(ids):
        s, g, left, right = (rendered(os.path.join(sys.argv[1], f"{name}_{x}.png")) for x in ("sky", "glass", "sunl", "sunr"))
        solid = 1 - g[..., :1]
        walls[i * PX:(i + 1) * PX] = (srgb(s) * 255).round()
        relief[i * PX:(i + 1) * PX] = (np.stack([left[..., 0], right[..., 0], g[..., 0]], -1) * 255).round()
        mean.append([round(float(v), 3) for v in (s * solid).sum((0, 1)) / max(solid.sum(), 1)])
    out = os.path.join(CITY, "looks")
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(os.path.join(out, "*.webp")):
        os.remove(old)
    files = {"mean": mean}
    for name, im, quality in (("walls", Image.fromarray(walls), 88), ("relief", Image.fromarray(relief), 84), ("sky", sky(), 88)):
        path = os.path.join(out, name + ".webp")
        im.save(path, quality=quality, method=6)
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()[:10]
        os.replace(path, os.path.join(out, f"{name}-{digest}.webp"))
        files[name] = f"looks/{name}-{digest}.webp"
    path = os.path.join(CITY, "index.json")
    with open(path) as f:
        index = json.load(f)
    index["looks"] = files
    with open(path, "w") as f:
        json.dump(index, f, separators=(",", ":"))
    print(json.dumps({n: os.path.getsize(os.path.join(CITY, p)) for n, p in files.items() if n != "mean"}))


if __name__ == "__main__":
    main()
