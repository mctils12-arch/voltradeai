"""Turns render.mjs's raw pictures into the two the sign-in page loads: halves the size, adds the glow of the lights,
fades the foot into the page, and lists the windows that nightCity.ts darkens. Needs numpy, scipy, pillow."""
import json, os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, gaussian_filter, label

RAW = sys.argv[1] if len(sys.argv) > 1 else "/tmp/night"
OUT = os.path.join(os.path.dirname(__file__), "../../../client/src/assets")
PAGE = np.array([5, 10, 19]) / 255 / 12.92  # --bg-primary, linear


def finish(path, w, h, fade):
    a = (np.asarray(Image.open(path).convert("RGB"), np.float32) / 255) ** 2.2
    k = a.shape[1] // w
    a = a[: h * k, : w * k].reshape(h, k, w, k, 3).mean((1, 3))
    bright = np.clip(a - 0.09, 0, None)
    glow = sum(m * np.stack([gaussian_filter(bright[..., c], s * w / 2880) for c in range(3)], -1) for s, m in ((2.5, 0.30), (10, 0.22), (50, 0.38)))
    a = a * 1.12 + glow * np.array([1.0, 0.93, 0.92])
    t = np.clip((np.linspace(0, 1, h)[:, None, None] - (1 - fade)) / fade, 0, 1)
    t = t * t * (3 - 2 * t)
    a = np.clip(a * (1 - t) + PAGE * t, 0, 1)
    a = np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)
    a += (np.random.default_rng(1).random(a.shape[:2])[..., None] - 0.5) / 255 * 1.4  # no bands in the sky
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


for name, w, h, fade, left in (("wide", 2560, 1600, 0.20, 0.36), ("narrow", 1170, 900, 0.36, 0.0)):
    lit, dark = (finish(f"{RAW}/{name}-{s}.png", w, h, fade) for s in ("lit", "dark"))
    Image.fromarray(lit).save(f"{OUT}/night-city-{name}.webp", quality=76, method=6)
    marks, _ = label((lit.astype(int) - dark).max(2) > 34)
    found = []
    for i, s in enumerate(find_objects(marks), 1):
        y, x = s
        bh, bw = y.stop - y.start, x.stop - x.start
        if bw * bh < 9 or bw > w / 60 or bh > h / 60 or (marks[s] == i).mean() < 0.7 or x.start < w * left:
            continue
        color = "#%02x%02x%02x" % tuple(int(v) for v in dark[s].reshape(-1, 3).mean(0))
        found.append((bw * bh, [round(x.start / w * 1e4), round(y.start / h * 1e4), max(1, round(bw / w * 1e4)), max(1, round(bh / h * 1e4)), color]))
    found = [f for _, f in sorted(found, key=lambda f: -f[0])[:160]]
    picks = [found[i] for i in sorted(np.random.default_rng(3).permutation(len(found))[:70])]
    print(name, json.dumps(picks, separators=(",", ":")))
