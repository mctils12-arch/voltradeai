#!/usr/bin/env python3
"""
cushing_tanks.py: how full each open-roof oil tank at Cushing, Oklahoma is, read from the shadow on
its floating roof in free Sentinel-2 pictures (Map layer "Oil tank levels").

THE READING. A floating roof lies on the oil, so the tank's wall throws a shadow on it. The lower the
roof, the longer the shadow. For every tank the picture is DRAWN for each possible roof height, from
  - the tank's own radius and wall height (measured by the USGS 3DEP laser survey of 2022-12-31),
  - where the sun stood, and the camera's blur (10 m pixels),
and the roof height whose drawing fits the real pixels best is the reading. Nothing in a tank's
reading is fitted to EIA's figures.

THE HUB TOTAL. Oil under the roofs of the tanks that can be read, median of the last three pictures
within 16 days, then a straight line (CAL_A + CAL_B x) fitted on EIA's weekly Cushing stocks of 2017
to 2022 ONLY. It covers the tanks the picture can't read (closed roofs, tanks missing from the list).

HOW GOOD IT IS (research/cushing_tank_levels_2026-12-29.md has the rules, written before scoring):
one day before the laser survey, half the tanks never used for tuning; and EIA's weekly figure from
2023 on, never used for tuning. What the site says of it: CUSHING_TANKS_ACCURACY in server/cushingTanks.ts.

NOT a trading signal: ladder gate 2 has not been run. Closed-roof tanks hide their level from above
and get no number. Tanks under READ_MIN_R_M are used in the total and shown without a number.

INPUTS, all free: Copernicus Sentinel-2 L2A (AWS open data "sentinel-cogs", no key), USGS 3DEP (public
domain), tank outlines first found in OpenStreetMap (ODbL), EIA weekly Cushing stocks (public domain).

RUN (server/cushingTanks.ts does it daily):  python3 cushing_tanks.py --run --out DIR
Rebuild of the bundled file (session, about 6 minutes on 4 cores): python3 cushing_tanks.py --backfill 2017
Needs numpy and scipy only: the small COG reader here stands in for rasterio, which the image lacks.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S3 = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
TILE = "sentinel-s2-l2a-cogs/14/S/PE"
EIA_XLS = "https://www.eia.gov/dnav/pet/hist_xls/W_EPC0_SAX_YCUOK_MBBLw.xls"
METHOD = 2

# the window, UTM 14N metres (north-west corner) and its size in 10 m pixels
E0, N1, NX, NY = 700900, 3982600, 570, 560
BANDS = ("B02", "B03", "B04", "B08")
SCL_BAD = (0, 1, 3, 8, 9, 10)      # nodata, saturated, cloud shadow, cloud, cloud, cirrus

# frozen before the test on 2023+ (research/cushing_tank_levels_2026-12-29.md)
BLUR_M = 5.0                       # sigma of the camera's blur, pixel included
SHADE = np.array([.08, .07, .06, .05])  # brightness of shade against sunlit ground, per band
APRON_M = 6.0                      # ring of gravel round a tank
STEP_M = 2.0                       # drawing grid
FIT_MAX = .03                      # a tank's fit error above this is no reading
TANK_CLOUD_MAX = .30
SCENE_CLOUD_MAX = .15
SCENE_FIT_MAX = .006
SCENE_READ_MIN = .70               # share of readable shell volume a picture must cover
HAZE_B02 = 1200                    # median blue above this is dust, haze or snow
HUB_PICTURES, HUB_DAYS = 3, 16
FLOOR_M = .4                       # tank floor and roof plate above the ground
# read this much too low at every level, on the half of the laser survey's tanks used for tuning; on the
# other half the typical error fell from 4.9 to 2.2 points (research/cushing_tank_accuracy_2026-12-30.md)
ROOF_LOW_M = .66
LEGS_M = 1.4                       # a floating roof stands on its legs no lower than this (the survey's lowest is about 1.6)
MIN_R_M = 12.0                     # smallest tank used in the total
READ_MIN_R_M = 20.0                # smallest tank shown with a number
BBL_PER_M3 = 6.28981
# scene position against the ground texture of the reference picture: model minus texture, by sun height
SHIFT_POLY = (-0.0009951, 0.1393776, 1.3292078)
SHIFT_X = 0.047
CAL_A, CAL_B, CAL_THROUGH = -3.214, 1.387, "2022-12-30"


# ── small HTTP and COG readers ─────────────────────────────────────────────────────────────────

def http(url: str, rng: tuple[int, int] | None = None, tries: int = 4) -> bytes:
    err: Exception | None = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)"})
            if rng:
                req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise
            err = e
        except Exception as e:  # noqa: BLE001 - a dropped connection of any kind is retried
            err = e
        time.sleep(1.5 * (i + 1))
    raise err  # type: ignore[misc]


_TYPES = {1: "B", 3: "H", 4: "I", 12: "d", 16: "Q"}


def cog_window(get, west: float, north: float, w: int, h: int) -> np.ndarray:
    """A w x h window of a one-band deflate COG, north-west corner at (west, north) in the file's own
    metres. `get(first, last)` returns those bytes. Only what Sentinel-2 L2A COGs use is supported."""
    head = get(0, 65535)
    en = {b"II": "<", b"MM": ">"}[head[:2]]
    if struct.unpack(en + "H", head[2:4])[0] != 42:
        raise ValueError("not a classic TIFF")
    at = struct.unpack(en + "I", head[4:8])[0]
    n = struct.unpack(en + "H", head[at:at + 2])[0]
    tags = {}
    for i in range(n):
        tag, typ, cnt, off = struct.unpack(en + "HHII", head[at + 2 + 12 * i:at + 14 + 12 * i])
        if typ not in _TYPES:
            continue
        size = struct.calcsize(_TYPES[typ]) * cnt
        p = at + 10 + 12 * i if size <= 4 else off
        raw = head[p:p + size] if p + size <= len(head) else get(p, p + size - 1)
        tags[tag] = struct.unpack(en + str(cnt) + _TYPES[typ], raw)
    if tags[259][0] not in (8, 32946) or tags.get(277, (1,))[0] != 1:
        raise ValueError(f"compression {tags[259][0]} not supported")
    dtype = np.dtype(en + {8: "u1", 16: "u2"}[tags[258][0]])
    px = tags[33550][0]
    c0, r0 = round((west - tags[33922][3]) / px), round((tags[33922][4] - north) / px)
    width, tw, th = tags[256][0], tags[322][0], tags[323][0]
    across = math.ceil(width / tw)
    out = np.zeros((h, w), dtype=dtype.newbyteorder("="))
    for tr in range(r0 // th, (r0 + h - 1) // th + 1):
        for tc in range(c0 // tw, (c0 + w - 1) // tw + 1):
            k = tr * across + tc
            if not tags[325][k]:
                continue
            a = np.frombuffer(zlib.decompress(get(tags[324][k], tags[324][k] + tags[325][k] - 1)), dtype=dtype).reshape(th, tw)
            a = a.astype(dtype.newbyteorder("="))
            if tags.get(317, (1,))[0] == 2:
                a = np.cumsum(a, axis=1, dtype=a.dtype)
            y0, x0 = tr * th, tc * tw
            ya, yb, xa, xb = max(r0, y0), min(r0 + h, y0 + th), max(c0, x0), min(c0 + w, x0 + tw)
            out[ya - r0:yb - r0, xa - c0:xb - c0] = a[ya - y0:yb - y0, xa - x0:xb - x0]
    return out


def list_scenes(year: int, month: int, fetch=http) -> list[str]:
    p = f"{TILE}/{year}/{month}/"
    xml = fetch(f"{S3}?list-type=2&prefix={p}&delimiter=/").decode()
    return re.findall(r"<Prefix>(" + re.escape(p) + r"[A-Z0-9_]+/)</Prefix>", xml)


def scene_date(prefix: str) -> str:
    d = prefix.rstrip("/").split("/")[-1].split("_")[2]
    return f"{d[:4]}-{d[4:6]}-{d[6:]}"


def sun_at_cushing(xml: str) -> tuple[float, float]:
    """(zenith, azimuth) in degrees from the granule's 5 km grid, at the middle of the window."""
    grid = re.search(r"<Sun_Angles_Grid>.*?</Sun_Angles_Grid>", xml, re.S)
    ul = re.search(r'<Geoposition resolution="10">.*?<ULX>(\d+)</ULX>.*?<ULY>(\d+)</ULY>', xml, re.S)
    if not grid or not ul:
        raise ValueError("no sun angles in the granule metadata")
    i = min(22, max(0, round((int(ul.group(2)) - (N1 - NY * 5)) / 5000)))
    j = min(22, max(0, round(((E0 + NX * 5) - int(ul.group(1))) / 5000)))
    out = []
    for name in ("Zenith", "Azimuth"):
        block = re.search(rf"<{name}(?: [^>]*)?>.*?</{name}>", grid.group(0), re.S).group(0)  # type: ignore[union-attr]
        rows = re.findall(r"<VALUES>(.*?)</VALUES>", block)
        out.append(float(rows[i].split()[j]))
    return out[0], out[1]


def load_scene(prefix: str, fetch=http) -> dict:
    """The window of one picture. {"skip": why} when cloud or haze hides the tanks."""
    name = prefix.rstrip("/").split("/")[-1]
    base = S3 + prefix
    meta = json.loads(fetch(f"{base}{name}.json"))["properties"]
    def win(band, px):
        url = f"{base}{band}.tif"
        return cog_window(lambda a, b: fetch(url, (a, b)), E0, N1, NX * 10 // px, NY * 10 // px)
    scl = win("SCL", 20)
    bad = np.isin(scl, SCL_BAD)
    if bad.mean() >= SCENE_CLOUD_MAX:
        return {"name": name, "skip": "cloud"}
    sz, sa = sun_at_cushing(fetch(f"{base}granule_metadata.xml").decode())
    b = np.stack([win(x, 10) for x in BANDS]).astype(float)
    if (b[2] == 0).mean() >= .01:
        return {"name": name, "skip": "edge of the pass"}
    # since processing baseline 04.00 the numbers carry +1000; the archive takes it off, but not in early 2022
    if meta.get("earthsearch:boa_offset_applied") is False and str(meta.get("s2:processing_baseline", "0")) >= "04.00":
        b = np.clip(b - 1000, 1, None)
    if np.median(b[0]) >= HAZE_B02:
        return {"name": name, "skip": "haze or snow"}
    return {"name": name, "date": scene_date(prefix), "b": b, "bad": bad, "sz": sz, "sa": sa}


# ── the drawing ────────────────────────────────────────────────────────────────────────────────

class Tanks:
    """The tank list with each tank's pixel window and weights."""

    def __init__(self, tanks: list[dict], everything: list[dict] | None = None):
        self.all = everything or tanks
        xy = np.array([[t["e"], t["n"], t["r"]] for t in self.all])
        self.tanks = tanks
        self.win = {t["id"]: self._window(t, xy) for t in tanks}
        ex, ny = E0 + (np.arange(NX) + .5) * 10, N1 - (np.arange(NY) + .5) * 10
        x, y = np.meshgrid(ex, ny)
        self.ground = np.ones((NY, NX), bool)
        for e, n, r in xy:
            self.ground &= ~(np.hypot(x - e, y - n) < r + 38)
        self.ground[:6] = self.ground[-6:] = False
        self.ground[:, :6] = self.ground[:, -6:] = False

    @staticmethod
    def _window(t: dict, xy: np.ndarray):
        r, pad = t["r"], 30
        c0, c1 = int((t["e"] - r - pad - E0) // 10), int((t["e"] + r + pad - E0) // 10) + 1
        r0, r1 = int((N1 - t["n"] - r - pad) // 10), int((N1 - t["n"] + r + pad) // 10) + 1
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, NX), min(r1, NY)
        x, y = np.meshgrid(E0 + (np.arange(c0, c1) + .5) * 10, N1 - (np.arange(r0, r1) + .5) * 10)
        d = np.hypot(x - t["e"], y - t["n"])
        w = np.where(d < r + 4, 1., np.where(d < r + 22, .5, np.where(d < r + 32, .15, 0)))
        for e, n, q in xy:  # a neighbour's roof is not this tank's ground
            if 1 < math.hypot(e - t["e"], n - t["n"]) < r + q + 60:
                w[np.hypot(x - e, y - n) < q + 14] = 0
        return (r0, r1, c0, c1), w


def draw(t: dict, win, sz: float, sa: float, depths, off):
    """How much of each pixel is roof in sun and in shade (one pair per depth), apron in sun and in
    shade, ground in sun and in shade. Depth = wall top down to the roof, metres."""
    r0, r1, c0, c1 = win
    r, s = t["r"], BLUR_M
    f = np.arange(-r - 50, r + 50.1, STEP_M)
    px = E0 + (np.arange(c0, c1) + .5) * 10 - t["e"] - off[0]
    py = N1 - (np.arange(r0, r1) + .5) * 10 - t["n"] - off[1]
    def g(p):
        return np.exp(-(p[:, None] - f[None]) ** 2 / 2 / s ** 2) * STEP_M / s / math.sqrt(2 * math.pi)
    gx, gy = g(px), g(py)
    x, y = np.meshgrid(f, f)
    d = np.hypot(x, y)
    def soft(v):
        return np.clip(.5 + v / STEP_M, 0, 1)
    disc = soft(r - d)
    apron = soft(r + APRON_M - d) - disc
    cot = math.tan(math.radians(sz))
    ux, uy = math.sin(math.radians(sa)), math.cos(math.radians(sa))
    along, across = x * ux + y * uy, np.abs(-x * uy + y * ux)
    back = np.clip(-along, 0, t["wall"] * cot)
    outer = np.clip(soft(r - np.hypot(along + back, across)) - disc, 0, 1)  # the wall's shadow on the ground
    def blur(m):
        return gy @ m @ gx.T
    full = blur(disc)
    ap, aps, gs = blur(apron * (1 - outer)), blur(apron * outer), blur((1 - disc - apron) * outer)
    roofs = []
    for q in depths:
        lit = blur(disc * soft(r - np.hypot(x + q * cot * ux, y + q * cot * uy)))
        roofs.append((lit, full - lit))
    return roofs, ap, aps, 1 - full - ap - aps - gs, gs


def fit(t: dict, win_w, b: np.ndarray, bands, sz: float, sa: float, off, depths) -> np.ndarray:
    """Misfit of the drawing to the picture for each depth, summed over bands."""
    (r0, r1, c0, c1), w = win_w
    roofs, ap, aps, g, gs = draw(t, (r0, r1, c0, c1), sz, sa, depths, off)
    m = w > 0
    sw = np.sqrt(w[m])
    err = np.zeros(len(depths))
    for bi in bands:
        k = SHADE[bi]
        y = b[bi, r0:r1, c0:c1][m] * sw
        base = np.c_[(ap + k * aps)[m], g[m], gs[m]] * sw[:, None]
        for j, (lit, shade) in enumerate(roofs):
            a = np.c_[(lit + k * shade)[m] * sw, base]
            q = np.linalg.solve(a.T @ a + np.eye(4) * 1e-6, a.T @ y)
            v = y - a @ q
            err[j] += (v @ v) / len(y) / max(q[0], 300) ** 2
    return err


def lowest(err: np.ndarray, x: np.ndarray) -> float:
    """The minimum of a sampled curve, between samples by a parabola."""
    j = int(np.argmin(err))
    if 0 < j < len(x) - 1:
        a, b, c = err[j - 1:j + 2]
        q = a - 2 * b + c
        if q > 0:
            return float(x[j] + (x[1] - x[0]) * .5 * (a - c) / q)
    return float(x[j])


# ── where the picture lies on the ground (a picture can sit up to about 10 m off) ──────────────

def shift_from_tanks(T: Tanks, anchors: list[dict], b, sz, sa) -> tuple[tuple[float, float], float]:
    def score(o, group):
        e = [fit(t, T.win[t["id"]], b, (2,), sz, sa, o, np.arange(1, t["wall"], 2.5) if t["roof"] == "floating" else np.zeros(1)).min() for t in group]
        return float(np.mean(np.clip(e, 0, .05)))
    o = np.zeros(2)
    c: dict = {}
    st = 1.25
    for st, group in ((5., anchors[::4]), (2.5, anchors[::2]), (1.25, anchors)):
        for _ in range(3):
            c = {k: score(o + st * np.array(k), group) for k in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))}
            k = min(c, key=c.get)  # type: ignore[arg-type]
            if k == (0, 0):
                break
            o = o + st * np.array(k)
    def part(a, m, z):
        q = a - 2 * m + z
        return float(np.clip(.5 * (a - z) / q, -1, 1)) if q > 0 else 0.
    return (float(o[0] + st * part(c[(-1, 0)], c[(0, 0)], c[(1, 0)])), float(o[1] + st * part(c[(0, -1)], c[(0, 0)], c[(0, 1)]))), c[(0, 0)]


def ground_texture(b: np.ndarray) -> list[np.ndarray]:
    from scipy.ndimage import gaussian_filter
    out = []
    for x in b[:3]:
        a = np.log(np.clip(gaussian_filter(x.astype(float), .7), 50, None))
        out.append(np.clip(a - gaussian_filter(a, 4), -.4, .4))
    return out


def shift_from_ground(T: Tanks, b: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    """(east, north, best correlation) of the picture against the reference picture, metres."""
    from scipy.ndimage import shift as moved
    m = T.ground
    xs, ys, cs = [], [], []
    for a, r in zip(ground_texture(b), ground_texture(ref)):
        gy, gx = np.gradient(r)
        g = np.c_[gx[m], gy[m]]
        inv = np.linalg.inv(g.T @ g)
        p = np.zeros(2)
        w = a
        for _ in range(6):
            w = moved(a, (-p[1], -p[0]), order=3, mode="nearest")
            k = (w[m] @ r[m]) / (w[m] @ w[m])
            q = inv @ (g.T @ (k * w - r)[m])
            p -= q
            if np.abs(q).max() < .002:
                break
        xs.append(p[0] * 10)
        ys.append(-p[1] * 10)
        cs.append(float(np.clip(np.corrcoef(w[m], r[m])[0, 1], .01, 1)))
    return float(np.average(xs, weights=cs)), float(np.average(ys, weights=cs)), max(cs)


# ── one picture ────────────────────────────────────────────────────────────────────────────────

def anchors_of(tanks: list[dict]) -> list[dict]:
    big = sorted((t for t in tanks if t["roof"] == "floating"), key=lambda t: -t["r"])[:36]
    return big + [t for t in tanks if t["roof"] == "fixed" and t["r"] > 18 and t["wall"] < 20]


def fill_of(wall: float, depth: float) -> float:
    """How full, 0 to 1, from how far the roof lies below the wall's top."""
    roof = max(wall - depth + ROOF_LOW_M, LEGS_M)
    return float(np.clip((roof - FLOOR_M) / wall, 0, 1))


def read_scene(T: Tanks, s: dict, ref: np.ndarray) -> dict:
    """{"date", "sun", "mbbl" (oil under the readable roofs), "fill": {tank: 0..1 or None}} or {"skip"}."""
    b, sz, sa = s["b"], s["sz"], s["sa"]
    el = 90 - sz
    off, misfit = shift_from_tanks(T, anchors_of(T.tanks), b, sz, sa)
    if misfit >= SCENE_FIT_MAX:
        return {"name": s["name"], "skip": "the picture is not clear enough"}
    if el < 50:  # under a low sun the ground's texture steadies the position
        gx, gy, corr = shift_from_ground(T, b, ref)
        if corr > .6:
            off = ((off[0] + gx + SHIFT_X) / 2, (off[1] + gy + float(np.polyval(SHIFT_POLY, el))) / 2)
    fill: dict = {}
    got = total = oil = 0.
    for t in T.tanks:
        if t["roof"] != "floating":
            continue
        shell = math.pi * t["r"] ** 2 * t["wall"] * BBL_PER_M3 / 1e6
        total += shell
        win, w = T.win[t["id"]]
        cloud = s["bad"][win[0] // 2:(win[1] + 1) // 2, win[2] // 2:(win[3] + 1) // 2].mean()
        d = np.arange(-1, t["wall"] + 1.01, 1.)
        err = fit(t, (win, w), b, range(4), sz, sa, off, d)
        if cloud >= TANK_CLOUD_MAX or err.min() >= FIT_MAX:
            fill[t["id"]] = None
            continue
        f = fill_of(t["wall"], lowest(err, d))
        fill[t["id"]] = f
        got += shell
        oil += shell * f
    if got < SCENE_READ_MIN * total:
        return {"name": s["name"], "skip": "too few tanks could be read"}
    return {"name": s["name"], "date": s["date"], "sun": round(el, 1), "mbbl": round(oil / got * total, 2), "fill": fill}


# ── the file ───────────────────────────────────────────────────────────────────────────────────

def data_dir() -> str:
    for p in (os.path.join(HERE, "datacore", "cushing_tanks"), os.path.join(HERE, "dist", "datacore", "cushing_tanks")):
        if os.path.exists(os.path.join(p, "tanks.json")):
            return p
    raise FileNotFoundError("cushing_tanks/tanks.json")


def load_tanks(root: str) -> tuple[list[dict], list[dict]]:
    with open(os.path.join(root, "tanks.json")) as fh:
        every = json.load(fh)["tanks"]
    return [t for t in every if t["r"] >= MIN_R_M and t["wall"] > 8 and t["roof"] in ("floating", "fixed")], every


def hub_series(pictures: list[dict]) -> list[dict]:
    """The hub's total after each picture: median of the last three within 16 days, scaled to the whole hub."""
    out = []
    day = [dt.date.fromisoformat(p["date"]).toordinal() for p in pictures]
    for j, p in enumerate(pictures):
        use = [k for k in range(max(0, j - HUB_PICTURES + 1), j + 1) if day[j] - day[k] <= HUB_DAYS]
        out.append({"date": p["date"], "mbbl": round(CAL_A + CAL_B * float(np.median([pictures[k]["mbbl"] for k in use])), 1), "pictures": len(use)})
    return out


def merge(doc: dict, new: list[dict]) -> dict:
    """Adds pictures to the file, one per day, oldest first. Tank rows are whole percents, one per picture."""
    have = {p["date"]: p for p in doc["pictures"]}
    col = {p["date"]: {k: v[i] for k, v in doc["tanks"].items()} for i, p in enumerate(doc["pictures"])}
    for r in new:
        have[r["date"]] = {k: r[k] for k in ("date", "name", "sun", "mbbl")}
        col[r["date"]] = {k: None if v is None else round(v * 100) for k, v in r["fill"].items()}
    days = sorted(have)
    ids = sorted({k for c in col.values() for k in c})
    pics = [have[d] for d in days]
    return {**doc, "pictures": pics, "tanks": {k: [col[d].get(k) for d in days] for k in ids}, "hub": hub_series(pics)}


def eia_rows(fetch=http) -> list[list]:
    import xlrd
    with tempfile.NamedTemporaryFile(suffix=".xls") as fh:
        fh.write(fetch(EIA_XLS))
        fh.flush()
        book = xlrd.open_workbook(fh.name)
        sheet = book.sheet_by_name("Data 1")
        rows = []
        for i in range(sheet.nrows):
            a, v = sheet.cell_value(i, 0), sheet.cell_value(i, 1)
            if isinstance(a, float) and isinstance(v, float) and a > 20000:
                rows.append([xlrd.xldate_as_datetime(a, book.datemode).date().isoformat(), round(v / 1000, 3)])
    if len(rows) < 500:
        raise ValueError(f"EIA's Cushing file holds only {len(rows)} weeks")
    return [r for r in rows if r[0] >= "2017-01-01"]


def write_json(path: str, doc: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, separators=(",", ":"))
    os.replace(tmp, path)


def newer(a: dict | None, b: dict) -> dict:
    """The file to go on from: the volume's while it is of this method and at least as far along."""
    if a and a.get("method") == METHOD and a["pictures"] and a["pictures"][-1]["date"] >= b["pictures"][-1]["date"]:
        return a
    return b


def run(out_dir: str, today: dt.date | None = None, max_scenes: int = 6, fetch=http) -> dict:
    root = data_dir()
    with open(os.path.join(root, "readings.json")) as fh:
        bundled = json.load(fh)
    path = os.path.join(out_dir, "readings.json")
    try:
        with open(path) as fh:
            mine = json.load(fh)
    except FileNotFoundError:
        mine = None
    doc = newer(mine, bundled)
    today = today or dt.datetime.now(dt.timezone.utc).date()
    last = doc["pictures"][-1]["date"]
    skipped = dict(doc.get("skipped", {}))
    months, m = [], dt.date.fromisoformat(last).replace(day=1)
    while m <= today:
        months.append((m.year, m.month))
        m = (m + dt.timedelta(days=32)).replace(day=1)
    found = [p for y, mo in months[-6:] for p in list_scenes(y, mo, fetch)]
    todo = sorted((p for p in found if scene_date(p) > last and p.rstrip("/").split("/")[-1] not in skipped), key=scene_date)
    new, notes = [], []
    if todo:
        tanks, every = load_tanks(root)
        T = Tanks(tanks, every)
        ref = np.load(os.path.join(root, "ref_ground.npz"))["b"]
        for p in todo[:max_scenes]:
            s = load_scene(p, fetch)
            r = s if "skip" in s else read_scene(T, s, ref)
            if "skip" in r:
                skipped[r["name"]] = r["skip"]
                notes.append(f"{scene_date(p)} skipped: {r['skip']}")
            else:
                new.append(r)
                notes.append(f"{r['date']} read")
    doc = merge(doc, new) if new else doc
    doc["skipped"] = dict(sorted(skipped.items(), key=lambda kv: kv[0].split("_")[2])[-60:])
    eia_note = ""
    try:
        doc["eia"] = eia_rows(fetch)
    except Exception as e:  # noqa: BLE001 - EIA's last copy stays; the note says so
        eia_note = f"; EIA not refreshed: {type(e).__name__}: {str(e)[:80]}"
    doc["checked"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    write_json(path, doc)
    return {"status": "error" if eia_note else "ok", "new": len(new), "left": max(0, len(todo) - max_scenes),
            "last_picture": doc["pictures"][-1]["date"], "last_eia": doc["eia"][-1][0],
            "detail": (", ".join(notes) or "no new picture") + eia_note}


# ── the bundled file (session) ─────────────────────────────────────────────────────────────────

_W: dict = {}


def _work(p: str) -> dict:
    if not _W:
        root = data_dir()
        _W["T"] = Tanks(*load_tanks(root))
        _W["ref"] = np.load(os.path.join(root, "ref_ground.npz"))["b"]
    try:
        s = load_scene(p)
        return s if "skip" in s else read_scene(_W["T"], s, _W["ref"])
    except Exception as e:  # noqa: BLE001 - reported per picture, the build goes on
        return {"name": p.rstrip("/").split("/")[-1], "skip": f"{type(e).__name__}: {str(e)[:80]}", "error": True}


def backfill(first: int, eia_file: str | None) -> None:
    import multiprocessing as mp
    root = data_dir()
    today = dt.date.today()
    best: dict = {}
    for y in range(first, today.year + 1):
        for m in range(1, 13):
            for p in list_scenes(y, m):
                if scene_date(p) not in best or p > best[scene_date(p)]:
                    best[scene_date(p)] = p
    with mp.Pool(3 * (os.cpu_count() or 2)) as pool:  # most of the time is the download
        res = pool.map(_work, [best[d] for d in sorted(best)], chunksize=1)
    ok = [r for r in res if "skip" not in r]
    for r in res:
        if r.get("error"):
            print("  !", r["name"], r["skip"])
    doc = merge({"schema": "cushing_tanks/1", "method": METHOD, "pictures": [], "tanks": {}, "hub": []}, ok)
    doc["skipped"] = dict([(r["name"], r["skip"]) for r in res if "skip" in r and not r.get("error")][-60:])
    doc["eia"] = json.load(open(eia_file)) if eia_file else eia_rows()
    doc["checked"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    write_json(os.path.join(root, "readings.json"), doc)
    print(len(res), "pictures,", len(ok), "read; last", doc["pictures"][-1]["date"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.environ.get("DATA_DIR") or ("/data/voltrade" if os.path.isdir("/data/voltrade") else "/tmp"), "cushing_tanks"))
    ap.add_argument("--backfill", type=int, metavar="YEAR")
    ap.add_argument("--eia-file", help="[[date, million barrels], ...] instead of a download")
    a = ap.parse_args()
    if a.backfill:
        backfill(a.backfill, a.eia_file)
        return 0
    if not a.run:
        ap.print_help()
        return 2
    try:
        res = run(a.out)
    except Exception as e:  # noqa: BLE001 - the last stdout line is the scheduler's summary
        res = {"status": "error", "detail": f"{type(e).__name__}: {str(e)[:160]}"}
    print(json.dumps(res))
    return 1 if res["status"] == "error" else 0


if __name__ == "__main__":
    sys.exit(main())
