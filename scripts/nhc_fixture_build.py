#!/usr/bin/env python3
"""nhc_fixture_build.py — capture ONE real, archived National Hurricane Center
advisory as a test/harness fixture for the hurricanes layer (server/nhcStorms.ts).

Why a fixture: the live layer reads NHC's ArcGIS tropical service, which only
holds ACTIVE storms. In the off-season (it is December) there is nothing live to
render, so tests and the visual harness need a real past advisory to prove the
cone, tracks, forecast points and wind field draw correctly. Nothing here is
synthetic: every coordinate and attribute comes from NHC's own archived GIS
products, and the output uses the SAME lower-case field names the live ArcGIS
layers publish (the ArcGIS service is a re-serve of these shapefiles), so the
live parser reads the fixture unchanged.

Inputs (public domain, US Government work; downloaded beforehand):
  https://www.nhc.noaa.gov/gis/forecast/archive/al142024_5day_018.zip   (cone, track, points)
  https://www.nhc.noaa.gov/gis/forecast/archive/al142024_fcst_018.zip   (initial + forecast wind radii)
  https://www.nhc.noaa.gov/gis/best_track/al142024_best_track.zip       (past positions)

Past track: the post-season BEST TRACK positions up to the advisory's synoptic
time (the live service publishes the operational "past track" instead; the
fixture says which it carries).

Usage:
  python3 scripts/nhc_fixture_build.py <dir with the three unzipped archives> <out.json>

No third-party dependencies: a minimal ESRI shapefile + dBase reader is below
(points, polylines and polygons only — all NHC uses).
"""
from __future__ import annotations

import glob
import json
import os
import struct
import sys

ADVISORY = {"storm": "al142024", "adv": "018", "name": "Milton", "year": 2024}
SOURCES = [
    "https://www.nhc.noaa.gov/gis/forecast/archive/al142024_5day_018.zip",
    "https://www.nhc.noaa.gov/gis/forecast/archive/al142024_fcst_018.zip",
    "https://www.nhc.noaa.gov/gis/best_track/al142024_best_track.zip",
]


# ── minimal shapefile reader ────────────────────────────────────────────────

def read_dbf(path: str) -> list[dict]:
    with open(path, "rb") as f:
        data = f.read()
    n_rec = struct.unpack("<I", data[4:8])[0]
    hdr_len, rec_len = struct.unpack("<HH", data[8:12])
    fields = []
    off = 32
    while data[off] != 0x0D:
        name = data[off:off + 11].split(b"\x00")[0].decode("ascii")
        ftype = chr(data[off + 11])
        flen = data[off + 16]
        fields.append((name, ftype, flen))
        off += 32
    rows = []
    for i in range(n_rec):
        base = hdr_len + i * rec_len
        rec = data[base:base + rec_len]
        if rec[:1] == b"*":
            continue
        pos = 1
        row = {}
        for name, ftype, flen in fields:
            raw = rec[pos:pos + flen].decode("latin-1").strip()
            pos += flen
            if ftype in ("N", "F"):
                if raw == "":
                    row[name.lower()] = None
                else:
                    v = float(raw)
                    row[name.lower()] = int(v) if v.is_integer() else v
            else:
                row[name.lower()] = raw
        rows.append(row)
    return rows


def _ring_area(ring: list[list[float]]) -> float:
    a = 0.0
    for i in range(len(ring) - 1):
        a += ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1]
    return a / 2.0


def read_shp(path: str) -> list[dict | None]:
    """GeoJSON geometries, one per record (None for a null shape)."""
    with open(path, "rb") as f:
        data = f.read()
    out: list[dict | None] = []
    off = 100
    while off + 8 <= len(data):
        _num, clen = struct.unpack(">ii", data[off:off + 8])
        body = data[off + 8: off + 8 + clen * 2]
        off += 8 + clen * 2
        stype = struct.unpack("<i", body[:4])[0]
        if stype == 0:
            out.append(None)
        elif stype in (1, 11, 21):
            x, y = struct.unpack("<dd", body[4:20])
            out.append({"type": "Point", "coordinates": [round(x, 4), round(y, 4)]})
        elif stype in (3, 5, 13, 15, 23, 25):
            n_parts, n_pts = struct.unpack("<ii", body[36:44])
            parts = list(struct.unpack(f"<{n_parts}i", body[44:44 + 4 * n_parts]))
            p0 = 44 + 4 * n_parts
            pts = [list(struct.unpack("<dd", body[p0 + 16 * k: p0 + 16 * k + 16])) for k in range(n_pts)]
            pts = [[round(x, 4), round(y, 4)] for x, y in pts]
            bounds = parts + [n_pts]
            rings = [pts[bounds[k]:bounds[k + 1]] for k in range(n_parts)]
            if stype in (3, 13, 23):
                out.append({"type": "LineString", "coordinates": rings[0]} if len(rings) == 1
                           else {"type": "MultiLineString", "coordinates": rings})
            else:
                # ESRI: outer rings clockwise (negative shoelace area), holes counter-clockwise
                polys: list[list[list[list[float]]]] = []
                for r in rings:
                    if _ring_area(r) <= 0 or not polys:
                        polys.append([r])
                    else:
                        polys[-1].append(r)
                out.append({"type": "Polygon", "coordinates": polys[0]} if len(polys) == 1
                           else {"type": "MultiPolygon", "coordinates": polys})
        else:
            raise ValueError(f"unsupported shape type {stype} in {path}")
    return out


def read_layer(path_shp: str) -> dict:
    geoms = read_shp(path_shp)
    rows = read_dbf(path_shp[:-4] + ".dbf")
    if len(geoms) != len(rows):
        raise ValueError(f"{path_shp}: {len(geoms)} shapes vs {len(rows)} records")
    return {"type": "FeatureCollection",
            "features": [{"type": "Feature", "geometry": g, "properties": p} for g, p in zip(geoms, rows) if g]}


def one(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise SystemExit(f"expected one file for {pattern}, found {hits}")
    return hits[0]


def build(src_dir: str) -> dict:
    s, a = ADVISORY["storm"], ADVISORY["adv"]
    five = os.path.join(src_dir, f"{s}_5day_{a}")
    fcst = os.path.join(src_dir, f"{s}_fcst_{a}")
    best = os.path.join(src_dir, f"{s}_best_track")
    points = read_layer(one(os.path.join(five, "*_5day_pts.shp")))
    track = read_layer(one(os.path.join(five, "*_5day_lin.shp")))
    cone = read_layer(one(os.path.join(five, "*_5day_pgn.shp")))
    wind = read_layer(one(os.path.join(fcst, "*_initialradii.shp")))
    tau0 = [f for f in points["features"] if f["properties"].get("tau") == 0]
    if not tau0:
        raise SystemExit("no tau-0 forecast point")
    # the advisory's synoptic time, from the wind-radii product (YYYYMMDDHH, UTC)
    synop = str(wind["features"][0]["properties"]["synoptime"])
    best_pts = read_layer(one(os.path.join(best, "*_pts.shp")))
    past = [f for f in best_pts["features"] if str(f["properties"].get("dtg")) <= synop]
    past.sort(key=lambda f: str(f["properties"]["dtg"]))
    past_line = {"type": "FeatureCollection", "features": [{
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [f["geometry"]["coordinates"] for f in past]},
        "properties": {"stormnum": 14, "kind": "best_track_through_advisory"},
    }]} if len(past) >= 2 else {"type": "FeatureCollection", "features": []}
    return {
        "fixture": f"{s}_adv{a}",
        "note": ("Real archived NHC advisory (Hurricane Milton, advisory 18, 1100 AM EDT Wed Oct 09 2024), "
                 "for tests and the visual harness only. Field names lower-cased to match the live ArcGIS service. "
                 "Past track = post-season best-track positions through the advisory synoptic time."),
        "sources": SOURCES,
        "license": "US Government work (NOAA/NWS National Hurricane Center) — public domain",
        "bin": "AT1",
        "layers": {
            "forecastPoints": points,
            "forecastTrack": track,
            "forecastCone": cone,
            "pastTrack": past_line,
            "pastPoints": {"type": "FeatureCollection", "features": past},
            "windField": wind,
        },
    }


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    doc = build(argv[1])
    with open(argv[2], "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    n = {k: len(v["features"]) for k, v in doc["layers"].items()}
    print(f"wrote {argv[2]}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
