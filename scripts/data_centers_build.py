#!/usr/bin/env python3
"""
Data centers: every facility OpenStreetMap maps as a data center, worldwide
(static reference-geography layer builder; RAW overlay, no ladder gating, no
predictive claim).

SOURCE: OpenStreetMap through Overpass (© OpenStreetMap contributors, ODbL
1.0). Elements tagged telecom=data_center or building=data_center, plus the
British spelling data_centre on either key. Ways keep their outline long enough
to compute a centroid (area-weighted, and a point inside the outline when the
centroid falls outside an L- or U-shaped building) and the mapped footprint
area; relations use Overpass's own centre. Nothing is inferred: a facility
OSM has not mapped is not on the layer, and the card says so.

KEPT PER FACILITY: OSM type/id, name, operator, addr:city / addr:country,
start_date, any tag naming power or capacity as mapped (raw key=value), the
website's DOMAIN only (no paths, no e-mail, no phone), the element's last
edit date (OSM `timestamp`; editor user names are NOT kept), the footprint
area for a mapped outline.

DEDUPLICATION ("a node inside the building way of the same site: keep one"):
a point-only element that lies INSIDE a data-center outline is merged into
that outline (the outline wins; a name/operator only the point carries is
kept). A point within MERGE_M of a relation's centre is merged the same way.
Two outlines are never merged (a campus has several halls).

NEAREST MAPPED SUBSTATION (cross-system tie, a geometric fact): further
Overpass queries return every power=substation in a box around each occupied
0.1-degree cell, widened by SUBSTATION_RADIUS_M; each facility records the
nearest one within SUBSTATION_RADIUS_M (name, voltage, OSM id, distance from
the facility's point to the substation's centre). This is the nearest substation OSM maps, NOT a confirmed supply:
OSM does not say which substation feeds which building, and the card says so.

Output: client/public/datacenters/data_centers.json (committed snapshot).

    python3 scripts/data_centers_build.py [--cache DIR] [--allow-shrink REASON]
"""
import argparse
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_REL = "client/public/datacenters/data_centers.json"
OUT = os.path.join(ROOT, OUT_REL)
DATASET_ID = "data_centers"
BUILDER = "scripts/data_centers_build.py"
USER_AGENT = "voltradeai-reference-geography/1.0 (data centers layer build)"

OVERPASS_MIRRORS = [  # 2026-12-16: kumi and private.coffee answered "open64 ... osm3s_osm_base" for an hour; mail.ru served the build
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
DC_SET = ('(nwr["telecom"="data_center"];nwr["telecom"="data_centre"];'
          'nwr["building"="data_center"];nwr["building"="data_centre"];)')
# ways with their outline (centroid + footprint), nodes and relations as points
DC_QUERY = (f'[out:json][timeout:900];{DC_SET}->.dc;'
            'way.dc;out geom meta;node.dc;out meta;rel.dc;out center meta;')
SUBSTATION_RADIUS_M = 5000
SUB_CELL_DEG = 0.1      # data centers are grouped into 0.1-degree cells; each occupied cell asks for the
SUB_CHUNK = 60          # substations in its box widened by SUBSTATION_RADIUS_M, SUB_CHUNK boxes per query
# (2026-12-16: one `around.dc` query over all ~5,000 elements ran 5 minutes and died on both mirrors; the
# box form uses the tag index and a bbox per cell, and the exact 5 km test is done here, in nearest_substations)


def substation_queries(rows, radius_m=SUBSTATION_RADIUS_M, cell=SUB_CELL_DEG, chunk=SUB_CHUNK):
    """Overpass queries for power=substation in the box around every occupied cell (pure, tested)."""
    cells = sorted({(math.floor(r["lat"] / cell), math.floor(r["lon"] / cell)) for r in rows})
    boxes = []
    for ci, cj in cells:
        s, w = ci * cell, cj * cell
        n, e = s + cell, w + cell
        dlat = 1.05 * radius_m / 110574.0  # 5% margin: cell-edge rounding and the 4-decimal box text
        dlon = 1.05 * radius_m / (111320.0 * max(0.05, math.cos(math.radians(min(89.0, max(abs(s), abs(n)) + dlat)))))
        boxes.append(f"{max(-90, s - dlat):.4f},{w - dlon:.4f},{min(90, n + dlat):.4f},{e + dlon:.4f}")
    out = []
    for i in range(0, len(boxes), chunk):
        part = "".join(f'nwr["power"="substation"]({b});' for b in boxes[i:i + chunk])
        out.append(f"[out:json][timeout:600];({part});out center tags;")
    return out


MERGE_M = 150
MAX_FEATURES = 40000  # Law IV cap; the client mirrors it as DATA_CENTER_MAX_FEATURES
KINDS = ("outline", "point")  # how OSM maps it: a building/site outline, or a single point

POWER_KEY = re.compile(r"(^|:)(power|capacity|rating|it_load|mw|kw)($|:)|power_supply|generator:output", re.I)
POWER_KEY_SKIP = {"power"}  # a bare power=* names a power feature type, not a rating


def overpass(query, cache_dir, name):
    """First mirror that returns valid Overpass JSON; every failure reason is kept for the error."""
    cached = os.path.join(cache_dir, name) if cache_dir else None
    if cached and os.path.exists(cached):
        with open(cached, "rb") as f:
            return json.loads(f.read())
    errors = []
    for attempt in range(ROUNDS):
        if attempt:
            time.sleep(ROUND_WAIT_S)
        for url in OVERPASS_MIRRORS:
            doc = _try_mirror(url, query, errors)
            if doc is not None:
                if cached:
                    with open(cached, "w") as f:
                        json.dump(doc, f, separators=(",", ":"))
                return doc
    raise SystemExit("no Overpass mirror answered: " + "; ".join(errors[-len(OVERPASS_MIRRORS):]))


ROUNDS = 4          # public mirrors answer 504 / "open64" for minutes at a time (2026-12-16)
ROUND_WAIT_S = 45


def _try_mirror(url, query, errors):
    """The mirror's answer as Overpass JSON, or None (the reason appended to `errors`)."""
    try:
        data = urllib.parse.urlencode({"data": query}).encode()
        req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=1000) as r:
            doc = json.loads(r.read())
        if "elements" not in doc:
            raise ValueError("no elements in the answer")
        if doc.get("remark") and "error" in doc["remark"].lower():
            raise ValueError(doc["remark"][:200])  # a timed-out or killed query: partial, never used
        return doc
    except Exception as e:  # noqa: BLE001 - next mirror; the reason is kept
        errors.append(f"{urllib.parse.urlparse(url).netloc}: {type(e).__name__}: {str(e)[:160]}")
        return None


# ── geometry (pure, unit-tested) ────────────────────────────────────────────
def _xy(lat0):
    """Equirectangular metres per degree at lat0 (lon, lat)."""
    return 111320.0 * math.cos(math.radians(lat0)), 110574.0


def ring_area_centroid(ring):
    """(area_m2, (lat, lon)) of a closed ring of (lat, lon) pairs, by the shoelace formula on a local
    equirectangular projection (exact enough at building scale). Degenerate rings return (0, vertex mean)."""
    if len(ring) < 3:
        la = sum(p[0] for p in ring) / max(1, len(ring))
        lo = sum(p[1] for p in ring) / max(1, len(ring))
        return 0.0, (la, lo)
    lat0 = sum(p[0] for p in ring) / len(ring)
    lon0 = sum(p[1] for p in ring) / len(ring)
    kx, ky = _xy(lat0)
    pts = [((p[1] - lon0) * kx, (p[0] - lat0) * ky) for p in ring]
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    a = cx = cy = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        c = x1 * y2 - x2 * y1
        a += c
        cx += (x1 + x2) * c
        cy += (y1 + y2) * c
    if abs(a) < 1e-9:
        return 0.0, (lat0, lon0)
    a /= 2.0
    cx /= (6 * a)
    cy /= (6 * a)
    return abs(a), (lat0 + cy / ky, lon0 + cx / kx)


def point_in_ring(lat, lon, ring):
    inside = False
    n = len(ring)
    for i in range(n):
        y1, x1 = ring[i]
        y2, x2 = ring[(i + 1) % n]
        if (y1 > lat) != (y2 > lat):
            xi = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < xi:
                inside = not inside
    return inside


def interior_point(ring):
    """A point inside the outline: the area centroid when it is inside; otherwise the midpoint of the
    widest horizontal span through the ring's middle latitude (a U- or L-shaped hall)."""
    area, (la, lo) = ring_area_centroid(ring)
    if area == 0 or point_in_ring(la, lo, ring):
        return area, (la, lo)
    lats = sorted(p[0] for p in ring)
    for f in (0.5, 0.35, 0.65, 0.2, 0.8):
        y = lats[0] + (lats[-1] - lats[0]) * f
        xs = []
        n = len(ring)
        for i in range(n):
            y1, x1 = ring[i]
            y2, x2 = ring[(i + 1) % n]
            if (y1 > y) != (y2 > y):
                xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        xs.sort()
        spans = [(xs[i + 1] - xs[i], (xs[i] + xs[i + 1]) / 2) for i in range(0, len(xs) - 1, 2)]
        if spans:
            return area, (y, max(spans)[1])
    return area, (la, lo)


def haversine_m(la1, lo1, la2, lo2):
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371008.8 * math.asin(min(1.0, math.sqrt(h)))


# ── tag handling (pure, unit-tested) ────────────────────────────────────────
def web_domain(tags):
    """The website's host only ("www." dropped), from website / contact:website / url. None if absent or not a URL."""
    for k in ("website", "contact:website", "url"):
        v = (tags.get(k) or "").strip().split(";")[0].strip()
        if not v or "@" in v or v.lower().startswith(("mailto:", "tel:")):
            continue
        if "://" not in v:
            v = "http://" + v
        host = (urllib.parse.urlparse(v).hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        if "." in host and re.fullmatch(r"[a-z0-9.-]+", host):
            return host
    return None


def power_tags(tags):
    """Mapped power/capacity tags as 'key=value' strings (raw, as OSM has them)."""
    out = []
    for k, v in sorted(tags.items()):
        if k in POWER_KEY_SKIP or k.startswith(("addr:", "source", "parking", "bicycle_parking", "seats", "capacity:")):
            continue
        if POWER_KEY.search(k):
            out.append(f"{k}={v}"[:80])
    return out[:6] or None


def _clean(v, n=120):
    v = (v or "").strip()
    return v[:n] if v else None


def row_from(el, lat, lon, kind, area_m2=None):
    t = el.get("tags") or {}
    r = {"k": kind, "o": f"{el['type'][0]}{el['id']}", "lat": round(lat, 6), "lon": round(lon, 6)}
    for key, src in (("n", "name"), ("op", "operator"), ("city", "addr:city"), ("cc", "addr:country"),
                     ("sd", "start_date")):
        val = _clean(t.get(src) or (t.get("name:en") if src == "name" else None))
        if val:
            r[key] = val
    if t.get("operator:wikidata"):
        r["opwd"] = _clean(t["operator:wikidata"], 20)
    d = web_domain(t)
    if d:
        r["web"] = d
    p = power_tags(t)
    if p:
        r["pw"] = p
    if area_m2:
        r["a"] = int(round(area_m2))
    ts = el.get("timestamp")
    if ts:
        r["ed"] = ts[:10]
    tag_kinds = sorted({f"{k}={v}" for k, v in t.items() if (k, v) in {("telecom", "data_center"), ("telecom", "data_centre"),
                                                                       ("building", "data_center"), ("building", "data_centre")}})
    r["tg"] = tag_kinds
    return r


def parse_elements(doc):
    """(outlines, points) from the data-center query: outlines carry their ring for the dedupe."""
    outlines, points = [], []
    for el in doc.get("elements", []):
        typ = el.get("type")
        if typ == "way":
            g = el.get("geometry") or []
            ring = [(p["lat"], p["lon"]) for p in g if p and "lat" in p]
            if len(ring) < 3:
                if ring:
                    points.append(row_from(el, ring[0][0], ring[0][1], "point"))
                continue
            area, (la, lo) = interior_point(ring)
            r = row_from(el, la, lo, "outline", area)
            outlines.append((r, ring))
        elif typ == "node":
            if "lat" in el:
                points.append(row_from(el, el["lat"], el["lon"], "point"))
        elif typ == "relation":
            c = el.get("center")
            if c:
                r = row_from(el, c["lat"], c["lon"], "outline")
                outlines.append((r, None))
    return outlines, points


def _absorb(keep, drop):
    for key in ("n", "op", "city", "cc", "sd", "web", "opwd", "pw"):
        if key not in keep and key in drop:
            keep[key] = drop[key]
    keep.setdefault("m", []).append(drop["o"])
    keep["tg"] = sorted(set(keep["tg"]) | set(drop["tg"]))
    if drop.get("ed") and drop["ed"] > keep.get("ed", ""):
        keep["ed"] = drop["ed"]


def dedupe(outlines, points, merge_m=MERGE_M):
    """Merge every point that lies inside an outline (or within merge_m of a relation centre) into that
    outline. Returns (rows, merged_count)."""
    # coarse grid index of outlines by 0.01 degree cell
    grid = {}
    for idx, (r, ring) in enumerate(outlines):
        if ring:
            las = [p[0] for p in ring]
            los = [p[1] for p in ring]
            cells = [(i, j) for i in range(int(math.floor(min(las) * 100)), int(math.floor(max(las) * 100)) + 1)
                     for j in range(int(math.floor(min(los) * 100)), int(math.floor(max(los) * 100)) + 1)]
        else:
            cells = [(int(math.floor(r["lat"] * 100)) + di, int(math.floor(r["lon"] * 100)) + dj)
                     for di in (-1, 0, 1) for dj in (-1, 0, 1)]
        for c in cells[:400]:
            grid.setdefault(c, []).append(idx)
    kept_points, merged = [], 0
    for p in points:
        cell = (int(math.floor(p["lat"] * 100)), int(math.floor(p["lon"] * 100)))
        host = None
        for idx in grid.get(cell, []):
            r, ring = outlines[idx]
            if ring is not None:
                if point_in_ring(p["lat"], p["lon"], ring):
                    host = r
                    break
            elif haversine_m(p["lat"], p["lon"], r["lat"], r["lon"]) <= merge_m:
                host = r
                break
        if host is not None:
            _absorb(host, p)
            merged += 1
        else:
            kept_points.append(p)
    rows = [r for r, _ in outlines] + kept_points
    rows.sort(key=lambda r: (r["o"][0], int(r["o"][1:])))
    return rows, merged


HV_MIN_V = 100000  # "high voltage" on the card: a mapped voltage of at least 100 kV, or substation=transmission


def max_voltage(v):
    """Largest number in an OSM voltage tag ("230000;34500" -> 230000), None when none parses."""
    best = None
    for part in re.split(r"[;,]", v or ""):
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*", part)
        if not m:  # "medium", "", "11kV": not a number in volts, so it cannot be compared
            continue
        x = float(m.group(1))
        best = x if best is None or x > best else best
    return best


def is_high_voltage(info):
    return info.get("t") == "transmission" or (max_voltage(info.get("v")) or 0) >= HV_MIN_V


def nearest_substations(rows, sub_doc, radius_m=SUBSTATION_RADIUS_M):
    """Attach the nearest mapped power=substation within radius_m to each row (key `sub`, any kind: most are
    local distribution kiosks) and the nearest HIGH-VOLTAGE one (key `subhv`: >= 100 kV mapped, or tagged
    transmission). Returns (rows with any, rows with a high-voltage one)."""
    subs = []
    for el in sub_doc.get("elements", []):
        c = el.get("center") or ({"lat": el["lat"], "lon": el["lon"]} if "lat" in el else None)
        if not c:
            continue
        t = el.get("tags") or {}
        info = {"o": f"{el['type'][0]}{el['id']}", "n": _clean(t.get("name"), 80), "v": _clean(t.get("voltage"), 40),
                "op": _clean(t.get("operator"), 80), "t": _clean(t.get("substation"), 30)}
        subs.append((c["lat"], c["lon"], info))
    grid = {}
    for s in subs:
        grid.setdefault((int(math.floor(s[0] * 10)), int(math.floor(s[1] * 10))), []).append(s)
    hit = hit_hv = 0
    for r in rows:
        ci, cj = int(math.floor(r["lat"] * 10)), int(math.floor(r["lon"] * 10))
        span = 1 + int(radius_m / (11132.0 * max(0.05, math.cos(math.radians(min(89.0, abs(r["lat"]) + 0.1))))))
        best = best_hv = None
        for di in (-1, 0, 1):
            for dj in range(-span, span + 1):
                for la, lo, info in grid.get((ci + di, cj + dj), []):
                    d = haversine_m(r["lat"], r["lon"], la, lo)
                    if d > radius_m:
                        continue
                    if best is None or d < best[0]:
                        best = (d, info)
                    if is_high_voltage(info) and (best_hv is None or d < best_hv[0]):
                        best_hv = (d, info)
        for key, b in (("sub", best), ("subhv", best_hv)):
            if b:
                s = {k: v for k, v in b[1].items() if v}
                s["d"] = int(round(b[0]))
                r[key] = s
        hit += best is not None
        hit_hv += best_hv is not None
    return hit, hit_hv


def build(cache_dir=None, now=None):
    now = now or datetime.now(timezone.utc)
    dc = overpass(DC_QUERY, cache_dir, "osm_data_centers.json")
    outlines, points = parse_elements(dc)
    raw_counts = {"outlines": len(outlines), "points": len(points)}
    rows, merged = dedupe(outlines, points)
    sub_doc = {"elements": [], "osm3s": {}}
    seen = set()
    for qi, q in enumerate(substation_queries(rows)):
        part = overpass(q, cache_dir, f"osm_dc_substations_{qi:02d}.json")
        sub_doc["osm3s"] = part.get("osm3s") or sub_doc["osm3s"]
        for el in part.get("elements", []):
            if (el["type"], el["id"]) not in seen:
                seen.add((el["type"], el["id"]))
                sub_doc["elements"].append(el)
    with_sub, with_hv = nearest_substations(rows, sub_doc)
    if len(rows) > MAX_FEATURES:
        raise SystemExit(f"{len(rows)} facilities over the declared cap {MAX_FEATURES}")
    counts = {k: sum(1 for r in rows if r["k"] == k) for k in KINDS}
    return {
        "_doc": ("Data centers as OpenStreetMap maps them (RAW reference geography). Rows: k how mapped (outline | point), "
                 "o OSM element (n/w/r + id), lat/lon (outline: a point inside the mapped outline), n name, op operator, "
                 "opwd operator Wikidata id, city, cc country (addr:*), sd start_date, web website domain only, pw mapped "
                 "power/capacity tags, a mapped footprint m2 (ways), ed last edit date of the element, tg the data-center "
                 "tags it carries, m OSM elements merged into it, sub nearest mapped power=substation within "
                 f"{SUBSTATION_RADIUS_M} m (o, n, v voltage, op, t substation type, d distance m; nearest mapped, NOT a "
                 "confirmed feed), subhv the nearest HIGH-VOLTAGE one (>= 100 kV mapped or substation=transmission), same keys. "
                 "Built by " + BUILDER + "."),
        "built_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of": {"osm": (dc.get("osm3s") or {}).get("timestamp_osm_base"),
                  "osm_substations": (sub_doc.get("osm3s") or {}).get("timestamp_osm_base")},
        "attribution": "© OpenStreetMap contributors, ODbL",
        "licence": "ODbL 1.0 (a produced work of the OpenStreetMap database; share-alike applies to a derived database)",
        "substation_radius_m": SUBSTATION_RADIUS_M,
        "raw": raw_counts,
        "merged_points": merged,
        "with_substation": with_sub,
        "with_hv_substation": with_hv,
        "hv_min_v": HV_MIN_V,
        "with_operator": sum(1 for r in rows if r.get("op")),
        "counts": counts,
        "count": len(rows),
        "rows": rows,
    }


def manifest_inputs(doc):
    return {"sources": [{"id": "osm", "name": "OpenStreetMap (Overpass: telecom/building = data_center / data_centre; "
                                             "power=substation within 5 km, read by box around each 0.1-degree cell)",
                         "as_of": (doc["as_of"].get("osm") or doc["built_at"]), "licence": "ODbL 1.0",
                         "commercial_use": True, "share_alike": True, "feature_count": doc["count"]}],
            "licence": "ODbL 1.0", "attribution": "© OpenStreetMap contributors, ODbL",
            "feature_count": doc["count"],
            "coverage": {"outlines": doc["counts"]["outline"], "points": doc["counts"]["point"],
                         "with_operator": doc["with_operator"], "with_substation": doc["with_substation"],
                         "with_hv_substation": doc["with_hv_substation"]}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--allow-shrink", metavar="REASON")
    args = ap.parse_args(argv)
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
    doc = build(args.cache)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".candidate"
    with open(tmp, "w") as f:
        json.dump(doc, f, separators=(",", ":"), ensure_ascii=False)
    sys.path.insert(0, HERE)
    import dataset_manifest as dm
    m = dm.publish_repo_build(DATASET_ID, [(OUT_REL, tmp)], built_at=dm.utc_now_iso(), builder_script=BUILDER,
                              reject_dir=args.cache or None, override_reason=args.allow_shrink, **manifest_inputs(doc))
    if m["status"] == "rejected":
        raise SystemExit(f"shrink guard REFUSED this build ({m['guard']['reason']})")
    print(json.dumps({"written": OUT, "bytes": os.path.getsize(OUT), "counts": doc["counts"], "merged": doc["merged_points"],
                      "with_substation": doc["with_substation"], "with_operator": doc["with_operator"], "as_of": doc["as_of"]}))


if __name__ == "__main__":
    main()
