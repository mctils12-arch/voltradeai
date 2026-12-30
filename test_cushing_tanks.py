"""cushing_tanks.py: the shadow reader, its picture reader and its file. No network."""
import json
import math
import os
import struct
import zlib

import numpy as np
import pytest

import cushing_tanks as C

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datacore", "cushing_tanks")


def tank(r=40., wall=15., e=None, n=None):
    return {"id": "t", "e": C.E0 + 2000 if e is None else e, "n": C.N1 - 2000 if n is None else n, "r": r, "wall": wall, "roof": "floating"}


def picture(t, depth, sz, sa, off=(0., 0.), noise=0., seed=1):
    """Four bands of the window, drawn: a bright roof at `depth`, gravel round the tank, darker ground."""
    T = C.Tanks([t])
    b = np.full((4, C.NY, C.NX), 1600., np.float32)
    win, _ = T.win["t"]
    roofs, ap, aps, g, gs = C.draw(t, win, sz, sa, np.array([float(depth)]), off)
    lit, shade = roofs[0]
    for k in range(4):
        dark = C.SHADE[k]
        b[k, win[0]:win[1], win[2]:win[3]] = 4500 * (lit + dark * shade) + 2600 * (ap + dark * aps) + 1600 * (g + dark * gs)
    return T, b + np.random.default_rng(seed).normal(0, noise, b.shape).astype(np.float32)


@pytest.mark.parametrize("sun_el", [30, 45, 62])
def test_a_drawn_roof_is_read_back(sun_el):
    t, sz, sa = tank(), 90. - sun_el, 165.
    d = np.arange(-1, t["wall"] + 1.01, 1.)
    for depth in (2., 7., 12.):
        T, b = picture(t, depth, sz, sa, noise=60.)
        got = C.lowest(C.fit(t, T.win["t"], b, range(4), sz, sa, (0., 0.), d), d)
        assert abs(got - depth) < .8, (sun_el, depth, got)


def test_lowest_finds_the_bottom_between_steps_and_stays_inside():
    x = np.arange(0, 10., 1.)
    assert C.lowest((x - 4.3) ** 2, x) == pytest.approx(4.3, abs=.05)
    assert C.lowest(x, x) == 0 and C.lowest(-x, x) == 9


# ── the picture reader, on a small tiled deflate file written here ──

def tiny_cog(img: np.ndarray, tile: int, west: float, north: float, px: float) -> bytes:
    h, w = img.shape
    tiles = []
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            t = np.zeros((tile, tile), np.uint16)
            c = img[y:y + tile, x:x + tile]
            t[:c.shape[0], :c.shape[1]] = c
            dif = t.copy()
            dif[:, 1:] = t[:, 1:] - t[:, :-1]
            tiles.append(zlib.compress(dif.astype("<u2").tobytes()))
    tags = [(256, 4, [w]), (257, 4, [h]), (258, 3, [16]), (259, 3, [8]), (262, 3, [1]), (277, 3, [1]), (317, 3, [2]), (322, 4, [tile]), (323, 4, [tile]),
            (324, 4, [0] * len(tiles)), (325, 4, [len(t) for t in tiles]), (339, 3, [1]),
            (33550, 12, [px, px, 0.]), (33922, 12, [0., 0., 0., west, north, 0.])]
    fmt = {3: "H", 4: "I", 12: "d"}
    ifd_len = 2 + 12 * len(tags) + 4
    extra, at = b"", 8 + ifd_len
    size = sum(struct.calcsize("<%d%s" % (len(v), fmt[k])) for _, k, v in tags if struct.calcsize("<%d%s" % (len(v), fmt[k])) > 4)
    start = at + size
    offs = []
    for t in tiles:
        offs.append(start)
        start += len(t)
    out = b"II*\0" + struct.pack("<I", 8) + struct.pack("<H", len(tags))
    for tag, k, v in tags:
        v = offs if tag == 324 else v
        raw = struct.pack("<%d%s" % (len(v), fmt[k]), *v)
        out += struct.pack("<HHI", tag, k, len(v))
        if len(raw) <= 4:
            out += raw.ljust(4, b"\0")
        else:
            out += struct.pack("<I", at + len(extra))
            extra += raw
    out += struct.pack("<I", 0) + extra + b"".join(tiles)
    return out


def test_the_window_read_is_the_same_pixels_and_only_the_tiles_it_needs():
    img = (np.arange(200 * 240) % 5000).reshape(200, 240).astype(np.uint16)
    blob = tiny_cog(img, 64, 600000., 4000000., 10.)
    asked = []

    def get(a, b):
        asked.append((a, b))
        return blob[a:b + 1]
    got = C.cog_window(get, 600000 + 700, 4000000 - 500, 90, 80)
    assert np.array_equal(got, img[50:130, 70:160])
    assert len(asked) <= 1 + 4 * 2 + 4, "the head, then the tiles under the window"


# ── the file ──

def doc(*days, fill=.5, mbbl=20.):
    d = {"schema": "cushing_tanks/1", "method": C.METHOD, "pictures": [], "tanks": {}, "hub": [], "eia": [["2026-12-18", 25.4]]}
    return C.merge(d, [{"date": x, "name": f"S2A_14SPE_{x.replace('-', '')}_0_L2A", "sun": 30., "mbbl": mbbl, "fill": {"a": fill, "b": None}} for x in days])


def test_merge_keeps_one_column_per_picture_oldest_first_and_whole_percents():
    d = doc("2026-12-10", "2026-12-01")
    d = C.merge(d, [{"date": "2026-12-05", "name": "x", "sun": 31., "mbbl": 22., "fill": {"a": .333, "c": 1.}}])
    assert [p["date"] for p in d["pictures"]] == ["2026-12-01", "2026-12-05", "2026-12-10"]
    assert d["tanks"] == {"a": [50, 33, 50], "b": [None, None, None], "c": [None, 100, None]}
    assert len(d["hub"]) == 3


def test_the_hub_total_is_the_median_of_three_near_pictures_on_the_fitted_line():
    pics = [{"date": d, "mbbl": v} for d, v in (("2026-11-01", 90.), ("2026-12-01", 10.), ("2026-12-05", 30.), ("2026-12-09", 12.))]
    h = C.hub_series(pics)
    assert [x["pictures"] for x in h] == [1, 1, 2, 3], "a picture over 16 days old does not count"
    assert h[-1]["mbbl"] == round(C.CAL_A + C.CAL_B * 12, 1)


def test_the_scale_is_fitted_on_2017_to_2022_only_and_is_the_one_in_the_code():
    import datetime as dt
    with open(os.path.join(ROOT, "readings.json")) as fh:
        d = json.load(fh)
    o = lambda s: dt.date.fromisoformat(s).toordinal()  # noqa: E731
    ex, ey = [o(a) for a, _ in d["eia"]], [b for _, b in d["eia"]]
    use = [(h["mbbl"] - C.CAL_A) / C.CAL_B for h in d["hub"] if h["date"] <= C.CAL_THROUGH and o(h["date"]) >= ex[0]]
    want = [np.interp(o(h["date"]), ex, ey) for h in d["hub"] if h["date"] <= C.CAL_THROUGH and o(h["date"]) >= ex[0]]
    b, a = np.polyfit(use, want, 1)
    assert C.CAL_THROUGH == "2022-12-30" and len(use) > 100
    assert (a, b) == (pytest.approx(C.CAL_A, abs=.1), pytest.approx(C.CAL_B, abs=.01))


def test_the_bundled_readings_still_hold_against_eia_on_the_years_never_used():
    """What the site says of the total (server/cushingTanks.ts CUSHING_TANKS_ACCURACY), from the shipped file."""
    import datetime as dt
    with open(os.path.join(ROOT, "readings.json")) as fh:
        d = json.load(fh)
    o = lambda s: dt.date.fromisoformat(s).toordinal()  # noqa: E731
    ex, ey = [o(a) for a, _ in d["eia"]], [b for _, b in d["eia"]]
    P = np.array([(h["mbbl"], np.interp(o(h["date"]), ex, ey)) for h in d["hub"] if "2023-01-01" <= h["date"] <= "2026-10-16"])
    assert len(P) == 129
    assert np.abs(P[:, 0] - P[:, 1]).mean() == pytest.approx(2.0, abs=.05)
    assert np.corrcoef(P.T)[0, 1] > .85
    ids = {t["id"]: t for t in json.load(open(os.path.join(ROOT, "tanks.json")))["tanks"]}
    assert set(d["tanks"]) == {k for k, t in ids.items() if t["roof"] == "floating" and t["r"] >= C.MIN_R_M}
    assert all(len(v) == len(d["pictures"]) for v in d["tanks"].values())


def test_the_volume_copy_is_used_only_while_it_is_as_far_along_and_of_this_method():
    b, ahead, behind = doc("2026-12-10"), doc("2026-12-10", "2026-12-20"), doc("2026-12-01")
    assert C.newer(None, b) is b and C.newer(ahead, b) is ahead and C.newer(behind, b) is b
    assert C.newer({**ahead, "method": C.METHOD + 1}, b) is b


def test_a_run_reads_only_new_pictures_remembers_a_cloudy_one_and_keeps_eia_when_it_fails(tmp_path, monkeypatch):
    import datetime as dt
    with open(os.path.join(ROOT, "readings.json")) as fh:
        last = json.load(fh)["pictures"][-1]["date"]
    names = [f"{C.TILE}/2027/1/S2A_14SPE_202701{d:02d}_0_L2A/" for d in (3, 8)]
    loaded = []
    monkeypatch.setattr(C, "list_scenes", lambda y, m, fetch=None: names if (y, m) == (2027, 1) else [f"{C.TILE}/x/S2A_14SPE_{last.replace('-', '')}_0_L2A/"])

    def load(p, fetch=None):
        loaded.append(p)
        return {"name": p.split("/")[-2], "date": C.scene_date(p)} if "20270108" in p else {"name": p.split("/")[-2], "skip": "cloud"}
    monkeypatch.setattr(C, "load_scene", load)
    monkeypatch.setattr(C, "read_scene", lambda T, s, ref: {**s, "sun": 28., "mbbl": 20., "fill": {k["id"]: .5 for k in T.tanks if k["roof"] == "floating"}})
    monkeypatch.setattr(C, "eia_rows", lambda fetch=None: (_ for _ in ()).throw(OSError("no answer")))
    res = C.run(str(tmp_path), today=dt.date(2027, 1, 9))
    assert res["new"] == 1 and res["status"] == "error" and "EIA not refreshed" in res["detail"] and res["last_picture"] == "2027-01-08"
    out = json.load(open(tmp_path / "readings.json"))
    assert out["pictures"][-1]["date"] == "2027-01-08" and out["eia"], "the pictures are kept and so is EIA's last copy"
    assert set(loaded) == set(names)
    loaded.clear()
    monkeypatch.setattr(C, "eia_rows", lambda fetch=None: [["2027-01-01", 26.]])
    res = C.run(str(tmp_path), today=dt.date(2027, 1, 9))
    assert loaded == [] and res["status"] == "ok" and res["detail"] == "no new picture"


def test_no_import_the_image_lacks():
    src = open(C.__file__).read()
    assert not any(f"import {m}" in src for m in ("rasterio", "pyproj", "tifffile", "requests", "pandas"))
    assert math.isclose(C.BBL_PER_M3, 6.28981)


def test_the_steady_offset_is_put_back_and_a_roof_never_lies_below_its_legs():
    assert C.fill_of(15., 7.) == pytest.approx((15 - 7 + C.ROOF_LOW_M - C.FLOOR_M) / 15)
    assert C.fill_of(15., 15.) == C.fill_of(15., 16.) == pytest.approx((C.LEGS_M - C.FLOOR_M) / 15)
    assert C.fill_of(15., -1.) == 1.
