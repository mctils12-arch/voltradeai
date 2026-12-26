"""Where the Netherlands' open data comes from, and a download cache shared by all workers. Nothing here writes to anyone's service."""
import fcntl, gzip, hashlib, io, json, os, random, re, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, urllib3

BAG = "v20261215"      # 3DBAG edition; https://docs.3dbag.nl/en/overview/release_notes/
BAG_INDEX = f"https://data.3dbag.nl/{BAG}/tile_index.fgb"
AHN = {6: ("0820faae-5240-499b-8486-cf406433cf71", "layerId_ea8b0597-57fe-4978-8ad7-a53cddb3940a", .2),
       5: ("65945b69-81df-4270-97f0-f029033154c1", "layerId_01170035-93d3-4a38-b04c-8e7be7a7ca78", 1.)}
PHOTO = "https://fsn1.your-objectstorage.com/bm-2026-ortho/Ortho/HR_mosaic/tif/rgb/2026_%06d_%06d_RGB_JPEG_hrl.tif"   # 1 km files, 5 or 8 cm, offered for bulk use on
PHOTO_YEAR = 2026      # https://www.beeldmateriaal.nl/dataroom (PDOK shows the same photos, but asks bulk users not to take them from its map service)
CREDIT = ["(c) 3DBAG by tudelft3d and 3DGI (CC BY 4.0), https://docs.3dbag.nl/en/copyright", "Aerial photo 2026: Beeldmateriaal.nl (CC BY 4.0)", "Heights: AHN (CC0)"]
_L = threading.local()
bytes_in = 0; _lock = threading.Lock()


class Missing(Exception):
    """the source says it has no such file"""


def fetch(url, params=None, tries=6, sha=None):
    """bytes as sent over the line (a gzip file stays a gzip file). sha: the publisher's checksum of the stored file. 3DBAG's server
    packs its largest files anew for every request and then names no length: those are guarded by gzip's own checksum instead"""
    global bytes_in
    if not hasattr(_L, "s"): _L.s = requests.Session(); _L.s.headers.update({"User-Agent": "city-splats/1.0", "Accept-Encoding": "gzip"})
    why = ""
    for i in range(tries):
        try:
            with _L.s.get(url, params=params, timeout=(20, 180), stream=True) as r:
                if r.status_code == 200:
                    b = r.raw.read(decode_content=False); want = r.headers.get("content-length")
                    if want and int(want) != len(b): raise OSError("cut short")
                    if sha and hashlib.sha256(b).hexdigest() != sha:
                        if want: raise OSError("does not match the publisher's checksum")
                        gzip.decompress(b)
                    with _lock: bytes_in += len(b)
                    return b
                if r.status_code in (404, 410): raise Missing(url)
                why = f"HTTP {r.status_code}"
        except (requests.RequestException, urllib3.exceptions.HTTPError, OSError, EOFError) as e: why = repr(e)[:200]
        time.sleep(min(60, 2 ** i))
    raise OSError(f"{url}: {why}")


class Cache:
    """files on disk, each fetched once even with many workers, the oldest dropped above `cap` bytes"""
    def __init__(self, folder, cap): self.d = folder; self.cap = cap; os.makedirs(folder, exist_ok=True)

    def path(self, url, make=None):
        """make: keeps make(bytes) instead of the file itself"""
        p = os.path.join(self.d, hashlib.sha1(url.encode()).hexdigest()[:16] + "_" + os.path.basename(url))
        with open(p + ".lock", "w") as k:
            fcntl.flock(k, fcntl.LOCK_EX)
            if not os.path.exists(p):
                b = make(fetch(url)) if make else fetch(url)
                with open(p + ".part", "wb") as f: f.write(b)
                os.replace(p + ".part", p)
                if random.random() < .03: self.trim(p)      # looking through the folder takes a while: now and then is enough
            os.utime(p)
        return p

    def trim(self, new):
        fs = []
        for e in os.scandir(self.d):
            if e.name.endswith((".lock", ".part")): continue
            try: s = e.stat(); fs.append((s.st_mtime, s.st_size, e.path))
            except FileNotFoundError: pass
        size = sum(f[1] for f in fs)
        for t, n, p in sorted(fs):
            if size <= self.cap: break
            if p == new or time.time() - t < 300: continue     # may be in use
            try: os.remove(p); size -= n
            except FileNotFoundError: pass


def inventory(out):
    """every 3DBAG file and every AHN sheet, once -> inventory.json"""
    import pyogrio, shapely, tempfile
    with tempfile.NamedTemporaryFile(suffix=".fgb") as f:
        f.write(fetch(BAG_INDEX)); f.flush(); m, _, g, c = pyogrio.raw.read(f.name)
    c = dict(zip(m["fields"], c)); b = shapely.bounds(shapely.from_wkb(g))
    bag = [dict(id=i, url=u, sha=s, b=[round(float(x), 1) for x in q]) for i, u, s, q, h in zip(c["tile_id"], c["cj_download"], c["cj_sha256"], b, c["has_cityjson"]) if str(h) == "True"]
    import pyproj
    T = pyproj.Transformer.from_crs(4326, 28992, always_xy=True); sheets = []
    for ver, (view, layer, cell) in AHN.items():
        def ask(c, view=view, layer=layer, cell=cell):
            return json.loads(_plain(fetch(f"https://api.ellipsis-drive.com/v3/ogc/wfs/{view}", dict(service="WFS", version="2.0.0", request="GetFeature", typeNames=layer, outputFormat="application/json", count=1000,
                                                                  bbox=f"{c[0]:.3f},{c[1]:.3f},{c[0] + cell:.3f},{c[1] + cell:.3f},urn:ogc:def:crs:EPSG::4326"))))["features"]
        seen = set(); J = [(a, o) for a in np.arange(50.6, 53.8, cell) for o in np.arange(3.2, 7.4, cell)]
        with ThreadPoolExecutor(4) as p:
            for fs in p.map(ask, J):
                if len(fs) >= 1000: raise SystemExit("AHN list answer was full: use a smaller cell")
                for f in fs:
                    q = f["properties"]; n = q["AHN"]
                    if n in seen: continue
                    seen.add(n)
                    if ver == 6: x, y = map(int, n.split("_")); box = [x, y, x + 1000, y + 1000]
                    else:
                        r = np.array(f["geometry"]["coordinates"][0]); x, y = T.transform(r[:, 0], r[:, 1]); x0, y0 = round(min(x) / 1000) * 1000, round(min(y) / 1250) * 1250; box = [x0, y0, x0 + 5000, y0 + 6250]
                    u = q["Oppervlaktemodel (DSM) ½m"]
                    if not u or not q["Maaiveldmodel (DTM) 5m"]: continue      # point cloud published, height maps not yet
                    sheets.append(dict(ahn=ver, year=int(re.search(r"(20\d\d)_", u)[1]), b=box, dtm=q["Maaiveldmodel (DTM) 5m"], dsm=u))
    json.dump(dict(edition=BAG, bag=bag, ahn=sheets), open(out + ".part", "w")); os.replace(out + ".part", out)
    return len(bag), len(sheets)


def _plain(b):
    return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b


def height(inv, cache, box, kind, cell):
    """AHN heights (m, NAP) on a square grid over box = x0,y0,x1,y1 in RD, row 0 in the south; nan where not measured.
    The newer survey wins. kind dtm: 5 m ground; dsm: 0.5 m tops, brought to `cell` by the highest value"""
    import rasterio
    from rasterio.windows import Window
    x0, y0, x1, y1 = box; w, h = round((x1 - x0) / cell), round((y1 - y0) / cell); out = np.full((h, w), np.nan, "f4"); years = set(); src = 5. if kind == "dtm" else .5; k = round(cell / src); newer = np.zeros((h, w), bool)
    for s in sorted((s for s in inv["ahn"] if s["b"][0] < x1 and s["b"][2] > x0 and s["b"][1] < y1 and s["b"][3] > y0), key=lambda s: -s["ahn"]):
        ax0, ay0, ax1, ay1 = max(x0, s["b"][0]), max(y0, s["b"][1]), min(x1, s["b"][2]), min(y1, s["b"][3]); sl = (slice(round((ay0 - y0) / cell), round((ay1 - y0) / cell)), slice(round((ax0 - x0) / cell), round((ax1 - x0) / cell)))
        # water and (in the terrain model) buildings are empty in every survey: an older sheet, 200 MB each, is only fetched where the newer one is absent or mostly blank
        if newer[sl].all() and np.isnan(out[sl]).mean() < .8: continue
        try: p = cache.path(s[kind])
        except Missing: continue
        with rasterio.open(p) as d:
            if abs(d.res[0] - src) > .01: raise ValueError(f"{p}: unexpected cell size {d.res}")
            a = d.read(1, window=Window(round((ax0 - d.bounds.left) / src), round((d.bounds.top - ay1) / src), round((ax1 - ax0) / src), round((ay1 - ay0) / src)))[::-1]
        a = np.where((a > -100) & (a < 1000), a, np.nan).astype("f4")
        if k > 1: a = np.fmax.reduce(np.fmax.reduce(a.reshape(a.shape[0] // k, k, a.shape[1] // k, k), 3), 1)
        hole = np.isnan(out[sl])
        if (hole & ~np.isnan(a)).any(): years.add((s["ahn"], s["year"]))
        out[sl] = np.where(hole, a, out[sl]); newer[sl] = True
    return out, years


def shrink(raw):
    """a 1 km photo of 5 or 8 cm -> 2000 x 2000 of 0.5 m, as a JPEG. The JPEG blocks inside the file are unpacked at an eighth or a quarter
    of their size, which is ten times quicker than unpacking them whole"""
    import tifffile
    from PIL import Image
    with tifffile.TiffFile(io.BytesIO(raw)) as t:
        g = t.pages[0]; tables = g.jpegtables; w, th, tw = g.imagewidth, g.tilelength, g.tilewidth
        if g.compression != 7 or w != g.imagelength: raise ValueError("not the kind of photo file expected")
        f = 8 if w >= 16000 else 4; n = tw // f; across = -(-w // tw); im = Image.new("RGB", (across * n, -(-g.imagelength // th) * n))
        for i, (o, k) in enumerate(zip(g.dataoffsets, g.databytecounts)):
            if not k: continue
            d = raw[o:o + k]; d = tables[:-2] + d[2:] if tables else d      # shared tables first, then the block
            q = Image.open(io.BytesIO(d)); q.draft("RGB", (n, n)); im.paste(q.convert("RGB"), (i % across * n, i // across * n))
    out = io.BytesIO(); im.crop((0, 0, w // f, w // f)).resize((2000, 2000), Image.BOX if w // f > 2400 else Image.BILINEAR).save(out, "JPEG", quality=93); return out.getvalue()


def roof_photo(cache, rx, ry):
    """colours at RD points (two square arrays, north row first), bilinear; grey where there is no photo"""
    from PIL import Image
    from scipy import ndimage as ndi
    x0, y0, x1, y1 = int(rx.min() // 1000), int(ry.min() // 1000), int(rx.max() // 1000), int(ry.max() // 1000); big = np.full(((y1 - y0 + 1) * 2000, (x1 - x0 + 1) * 2000, 3), 128, "u1"); found = False
    for i in range(x0, x1 + 1):
        for k in range(y0, y1 + 1):
            try: p = cache.path(PHOTO % (i * 1000, k * 1000), shrink)
            except Missing: continue
            big[(y1 - k) * 2000:(y1 - k + 1) * 2000, (i - x0) * 2000:(i - x0 + 1) * 2000] = np.asarray(Image.open(p)); found = True
    if not found: return None
    at = [((y1 + 1) * 1000 - ry) * 2 - .5, (rx - x0 * 1000) * 2 - .5]; return np.stack([ndi.map_coordinates(big[..., c], at, order=1, mode="nearest") for c in range(3)], -1)
