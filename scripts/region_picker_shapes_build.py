#!/usr/bin/env python3
"""Compile the region picker's mini-map shapes (client/src/lib/regionShapes.json).

The /data layers panel's REGION PICKER (2026-12-15, Mike: "you could just tap
North Carolina, South Carolina — click, click, click") draws a small tappable
map of the regions a layer family is split by. It needs a polygon per
country, US state and Canadian province — small, simplified, loaded only when
the picker opens.

Sources (all Natural Earth, PUBLIC DOMAIN — the same dataset family the
`boundaries` / `boundaries_admin1` layers already vendor):
  * countries: the VENDORED datacore/boundaries/ne_110m_admin0.json (the
    `boundaries` layer's own file), re-simplified. Its slim compile kept only
    name + iso3 (iso3 is -99 for France/Norway/Kosovo), so the ISO alpha-2
    key every region id uses is joined by NAME from the original
    ne_110m_admin_0_countries ISO_A2_EH column — a lookup table only, no
    geometry is taken from it.
  * US states + Canadian provinces: the vendored admin-1 file
    (ne_50m_admin1_lines.json) is LINES ONLY — a border line has no inside,
    so it cannot be tapped. The polygon form of the SAME Natural Earth 1:50m
    admin-1 dataset is read for the 64 US/CA subdivisions only and
    simplified hard (output is a few tens of KB).
  * countries too small for 1:110m (Andorra, Monaco, Malta, …) get a single
    point, drawn as a dot — never an invented outline.

Usage: python3 scripts/region_picker_shapes_build.py [admin1_50m.geojson admin0_110m.geojson]
  (downloads both from the nvkelso/natural-earth-vector mirror if no paths
  are given). Requires shapely (build-time only, not a runtime dependency).
"""
import json
import sys
import urllib.request
from pathlib import Path

from shapely.geometry import shape, MultiPolygon, Polygon

ROOT = Path(__file__).resolve().parent.parent
VENDORED_ADMIN0 = ROOT / "datacore" / "boundaries" / "ne_110m_admin0.json"
OUT = ROOT / "client" / "src" / "lib" / "regionShapes.json"
MIRROR = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"

# Simplification tolerances in degrees. The picker map is at most ~900px
# wide for the whole world (~0.4 deg/px) and ~600px for the US (~0.1 deg/px),
# so these are below a pixel where it matters.
TOL_COUNTRY = 0.15
TOL_SUBDIV = 0.05
# Coordinates are stored as integers in tenths (countries) / twentieths
# (subdivisions) of a degree, flattened [x0, y0, x1, y1, ...].
Q_COUNTRY = 10
Q_SUBDIV = 20
# parts smaller than this (deg^2) are dropped unless they are the only part
MIN_PART_AREA = 0.05
# subdivisions: the Arctic archipelago (Nunavut, NWT) and the Aleutians are
# hundreds of islands; anything under ~0.4 deg^2 is invisible at picker size
MIN_PART_AREA_SUBDIV = 0.4

# Countries/territories the region families name that 1:110m does not draw.
# Capital or centroid, lon/lat (public reference positions).
POINTS = {
    "ad": [1.52, 42.51],   # Andorra
    "mc": [7.42, 43.74],   # Monaco
    "li": [9.55, 47.15],   # Liechtenstein
    "mt": [14.44, 35.90],  # Malta
    "sm": [12.46, 43.94],  # San Marino
    "va": [12.45, 41.90],  # Vatican City
    "fo": [-6.90, 62.00],  # Faroe Islands
    "gg": [-2.58, 49.45],  # Guernsey
    "je": [-2.13, 49.21],  # Jersey
    "im": [-4.55, 54.23],  # Isle of Man
    "mv": [73.51, 4.17],   # Maldives
    "sg": [103.82, 1.35],  # Singapore
    "bh": [50.55, 26.07],  # Bahrain
    "mu": [57.55, -20.25],  # Mauritius
    "sc": [55.45, -4.62],  # Seychelles
    "cv": [-23.6, 15.1],   # Cabo Verde
    "km": [43.33, -11.7],  # Comoros
    "st": [6.61, 0.19],    # Sao Tome and Principe
    "ws": [-172.1, -13.76],  # Samoa
    "to": [-175.2, -21.18],  # Tonga
    "ki": [173.0, 1.42],   # Kiribati
    "fm": [158.2, 6.92],   # Micronesia
    "mh": [171.2, 7.10],   # Marshall Islands
    "pw": [134.5, 7.50],   # Palau
    "tv": [179.2, -8.52],  # Tuvalu
    "nr": [166.9, -0.53],  # Nauru
}


def load(path_or_name: str):
    p = Path(path_or_name)
    if p.exists():
        return json.loads(p.read_text())
    with urllib.request.urlopen(MIRROR + path_or_name, timeout=120) as r:
        return json.load(r)


def parts(geom):
    g = shape(geom)
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return []


def encode(polys, tol, q, min_area=MIN_PART_AREA):
    """Simplify, drop slivers, keep OUTER rings only, quantize + flatten."""
    polys = sorted(polys, key=lambda p: -p.area)
    out = []
    for i, p in enumerate(polys):
        if i > 0 and p.area < min_area:
            continue
        s = p.simplify(tol, preserve_topology=True)
        if s.is_empty:
            continue
        for sp in parts(s.__geo_interface__):
            ring = list(sp.exterior.coords)
            flat = []
            last = None
            for x, y in ring:
                pt = (round(x * q), round(y * q))
                if pt != last:
                    flat.extend(pt)
                    last = pt
            if len(flat) >= 8:  # at least a triangle + closing point
                out.append(flat)
    return out


def main() -> None:
    a1_src = sys.argv[1] if len(sys.argv) > 1 else "ne_50m_admin_1_states_provinces.geojson"
    a0_src = sys.argv[2] if len(sys.argv) > 2 else "ne_110m_admin_0_countries.geojson"
    admin1 = load(a1_src)
    admin0_full = load(a0_src)
    vendored = json.loads(VENDORED_ADMIN0.read_text())

    name_to_a2 = {}
    for f in admin0_full["features"]:
        p = f["properties"]
        a2 = (p.get("ISO_A2_EH") or p.get("ISO_A2") or "").lower()
        if a2 and a2 != "-99":
            name_to_a2[p["NAME"]] = a2

    countries = {}
    unmatched = []
    for f in vendored["features"]:
        name = f["properties"]["name"]
        a2 = name_to_a2.get(name)
        if not a2:
            unmatched.append(name)
            continue
        if a2 == "aq":  # Antarctica: no region family reaches it; dead weight
            continue
        ps = parts(f["geometry"])
        extra = {}
        if a2 == "fr":
            # 1:110m France carries French Guiana as a part; the grid families
            # list French Guiana as its own region
            extra["gf"] = [p for p in ps if p.centroid.x < -40]
            ps = [p for p in ps if p.centroid.x >= -40]
        if a2 == "gb":
            # Northern Ireland: the GB part west of the Irish Sea. The grid
            # family's "Ireland & Northern Ireland" region is one island.
            extra["xni"] = [p for p in ps if p.bounds[2] < -5.3 and p.bounds[1] > 53.9]
            ps = [p for p in ps if not (p.bounds[2] < -5.3 and p.bounds[1] > 53.9)]
        countries[a2] = {"n": name, "p": encode(ps, TOL_COUNTRY, Q_COUNTRY)}
        for k, v in extra.items():
            if v:
                countries[k] = {"n": "French Guiana" if k == "gf" else "Northern Ireland",
                                "p": encode(v, TOL_COUNTRY, Q_COUNTRY)}

    subdivs = {}
    for f in admin1["features"]:
        p = f["properties"]
        if p.get("adm0_a3") not in ("USA", "CAN"):
            continue
        code = (p.get("iso_3166_2") or "").lower()
        if not code:
            continue
        subdivs[code] = {"n": p.get("name"), "p": encode(parts(f["geometry"]), TOL_SUBDIV, Q_SUBDIV, MIN_PART_AREA_SUBDIV)}

    doc = {
        "_doc": ("Region picker mini-map shapes (scripts/region_picker_shapes_build.py). "
                 "Natural Earth, public domain: countries re-simplified from the vendored "
                 "1:110m admin-0 (boundaries layer), US states + Canadian provinces from "
                 "Natural Earth 1:50m admin-1 polygons. Rings are outer-only, flattened "
                 "[x0,y0,x1,y1,...] in degrees * q."),
        "qc": Q_COUNTRY,
        "qs": Q_SUBDIV,
        "c": dict(sorted(countries.items())),
        "s": dict(sorted(subdivs.items())),
        "pt": POINTS,
    }
    OUT.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {OUT} — {len(countries)} countries, {len(subdivs)} subdivisions, "
          f"{len(POINTS)} points, {OUT.stat().st_size} bytes; unmatched names: {unmatched}")


if __name__ == "__main__":
    main()
