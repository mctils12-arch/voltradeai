#!/usr/bin/env python3
"""
Roads layer: imagery check of sampled sections (scripts/roads_build.py output).

For each sample, fetches Esri World Imagery tiles at z18 (the /data map's own
base imagery) around a point on the section, draws the section's geometry as a
thin outline (so the lanes underneath stay visible) and writes a PNG with the
section's reported class / route / lanes / facility in the caption. A human or
session then LOOKS at each image: does the line sit on the road, and does the
number of through lanes painted on the pavement match the reported count?
Results go to research/experiments.md; nothing here changes the data.

    python3 scripts/roads_verify_imagery.py --cache DIR --out DIR --pick "RI:8,CA:6,TX:4,..."
"""
import argparse
import gzip
import io
import json
import math
import os
import random
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import roads_build as rb  # noqa: E402

TILE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
Z = 18


def tile_xy(lng, lat, z):
    n = 1 << z
    x = (lng + 180) / 360 * n
    s = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


def fetch_tile(z, x, y):
    req = urllib.request.Request(TILE.format(z=z, x=x, y=y), headers={"User-Agent": rb.USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def render(seg, out_png, span=3):
    from PIL import Image, ImageDraw
    coords = seg["coords"]
    mid = coords[len(coords) // 2]
    if len(coords) >= 2:
        a, b = coords[len(coords) // 2 - 1], coords[len(coords) // 2]
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    cx, cy = tile_xy(mid[0], mid[1], Z)
    x0, y0 = int(cx) - span // 2, int(cy) - span // 2
    img = Image.new("RGB", (256 * span, 256 * span))
    for i in range(span):
        for j in range(span):
            img.paste(Image.open(io.BytesIO(fetch_tile(Z, x0 + i, y0 + j))).convert("RGB"), (i * 256, j * 256))
    d = ImageDraw.Draw(img)
    pts = []
    for lng, lat in coords:
        x, y = tile_xy(lng, lat, Z)
        pts.append(((x - x0) * 256, (y - y0) * 256))
    d.line(pts, fill=(251, 178, 76), width=2)
    p = seg["props"]
    cap = f"{p['st']} {p.get('ref') or ''} {p.get('name') or ''} | {p['cls']} | lanes={p.get('lanes')} | {p['fac']} | spd={p.get('spd')}"
    d.rectangle([0, 0, img.width, 18], fill=(5, 10, 19))
    d.text((4, 3), cap[:120], fill=(238, 243, 251))
    img.save(out_png)
    return {"id": p["id"], "lng": round(mid[0], 5), "lat": round(mid[1], 5), "caption": cap, "png": out_png}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pick", default="RI:8,CA:10,TX:6,NY:4,IL:2,FL:6,CO:4,GA:8,WA:3,AZ:2",
                    help="STATE:LANES pairs; one two-way section >= 300 m with that lane count per pair")
    ap.add_argument("--seed", type=int, default=21)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rnd = random.Random(a.seed)
    results = []
    for k, pair in enumerate(a.pick.split(",")):
        st, lanes = pair.split(":")
        path = os.path.join(a.cache, f"{st}.jsonl.gz")
        if not os.path.exists(path):
            continue
        feats = [f for f in rb.merge_runs(rb.read_state(path, st))
                 if f["props"].get("lanes") == int(lanes) and f["props"]["fac"] == "two-way" and rb.length_km(f["coords"]) > 0.3]
        if not feats:
            continue
        seg = rnd.choice(feats)
        results.append(render(seg, os.path.join(a.out, f"verify_{k:02d}_{st}_{lanes}.png")))
        print(json.dumps(results[-1]), flush=True)
    with open(os.path.join(a.out, "verify.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
