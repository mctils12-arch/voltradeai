#!/usr/bin/env python3
"""Compile the sea mask the ocean-salinity layer is cut with (client/public/ocean/sea_mask.png).

Salinity comes on a 0.25 degree grid, far coarser than a coastline, so the map cuts the smooth field along the real
shore instead of showing square steps. The mask is how much of each 0.1 degree cell is open sea, in 16 steps
(4-bit greyscale, 15 = all sea), row 0 at 90 N, column 0 at 180 W.

Source: Natural Earth 1:10m land (PUBLIC DOMAIN), the family the borders layers already vendor. Lakes count as land.
The Caspian Sea is not land in that file; the server leaves it (and the Black Sea) without a value.

Usage: python3 scripts/sea_mask_build.py [ne_10m_land.geojson]   (downloads it from the mirror if no path is given).
Needs pillow and numpy (build time only).
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "client" / "public" / "ocean" / "sea_mask.png"
URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_land.geojson"
W, H, OVER = 3600, 1800, 4  # cells, and how many samples a cell side


def build(land: dict) -> Image.Image:
    im = Image.new("L", (W * OVER, H * OVER), 0)
    draw = ImageDraw.Draw(im)
    k = W * OVER / 360

    def ring(r):
        return [((x + 180) * k, (90 - y) * k) for x, y, *_ in r]

    for f in land["features"]:
        g = f["geometry"]
        for poly in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
            draw.polygon(ring(poly[0]), fill=1)
            for hole in poly[1:]:
                draw.polygon(ring(hole), fill=0)
    a = np.asarray(im, dtype=np.uint8).reshape(H, OVER, W, OVER).sum(axis=(1, 3))
    sea = np.round((1 - a / OVER**2) * 15).astype(np.uint8)
    out = Image.fromarray(sea, "P")
    out.putpalette([v * 17 for v in range(16) for _ in range(3)])
    return out


if __name__ == "__main__":
    raw = Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else urllib.request.urlopen(URL, timeout=120).read()
    img = build(json.loads(raw))
    img.save(OUT, optimize=True, bits=4)
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1024:.0f} KB, {W}x{H}")
