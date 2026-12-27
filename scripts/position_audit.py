#!/usr/bin/env python3
"""position_audit.py — does every marker stand in the state or country its own record names?

Run after any rebuild of the dams, comm_towers or wind_turbines tiles, or a new GEM release:

    python3 scripts/position_audit.py            # needs shapely, pmtiles, mapbox-vector-tile (requirements-dev.txt)

Writes client/src/lib/positionDoubts.json: the markers to draw faded and call "location uncertain",
plus the hash of every file it read. test_position_audit.py fails when a file changed and this was not
re-run, or when a GEM plant contradicts its country and datacore/gem/position_fixes.json does not fix it.

A US marker is doubted only when it stands on land in ANOTHER state (or country), more than TOL_KM from
the state its record names. Not doubted, by design:
  * a point at sea (Gulf platforms carry registered towers and name the nearest state);
  * a structure whose NID ID also has a structure in the named state (the McNary and Kentucky Dam
    levees stand across the river from the dam they belong to).
A doubt says the record contradicts itself, not which half is wrong. Points are never moved here.
"""
import gzip
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
OUT = "client/src/lib/positionDoubts.json"
FIXES = "datacore/gem/position_fixes.json"
TOL_KM = 10.0
GEM_TOL_KM = 150.0      # coastal and border sites; a sign error is far larger
TILES = {"dams": ("client/public/tiles/dams.pmtiles", "id"), "comm_towers": ("client/public/tiles/comm_towers.pmtiles", "r"),
         "wind_turbines": ("client/public/tiles/wind_turbines.pmtiles", "id")}
GEM = {"iron_steel_plants": ("datacore/gem/iron_steel_plants.json", "plants", "Plant name (English)", "Country/area", "GEM plant ID")}


def sha(rel):
    with open(os.path.join(ROOT, rel), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def tile_points(rel):
    """[(lat, lon, properties)] of every point at the tileset's deepest zoom."""
    import mapbox_vector_tile
    from pmtiles.reader import MmapSource, Reader, all_tiles
    out = []
    with open(os.path.join(ROOT, rel), "rb") as f:
        src = MmapSource(f)
        deepest = Reader(src).header()["max_zoom"]
        for (z, x, y), data in all_tiles(src):
            if z != deepest:
                continue
            data = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
            for layer in mapbox_vector_tile.decode(data, default_options={"y_coord_down": True}).values():
                e = layer["extent"]
                for ft in layer["features"]:
                    if ft["geometry"]["type"] != "Point":
                        continue
                    px, py = ft["geometry"]["coordinates"]
                    if 0 <= px < e and 0 <= py < e:      # the tile's own points, not its buffer
                        lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + py / e) / 2 ** z))))
                        out.append((lat, (x + px / e) / 2 ** z * 360 - 180, ft["properties"]))
    return out


def us_doubts(points, key, bnd):
    """{record id: the state it names} for markers standing on land outside that state."""
    import geo_consistency as gc
    recs = [{"lat": a, "lon": o, "state": p.get("st"), "id": str(p.get(key))} for a, o, p in points]
    bad, _ = gc.check_admin1(recs, bnd, tol_km=TOL_KM)
    bad = {b["index"]: b for b in bad}
    at_home = {r["id"] for i, r in enumerate(recs) if i not in bad}
    return {recs[i]["id"]: b["claim"] for i, b in bad.items() if b["actually_in_country"] and recs[i]["id"] not in at_home}


def gem_contradictions(rows, name, country, pid, bnd):
    import geo_consistency as gc
    recs = []
    for r in rows:
        lat, _, lon = str(r.get("Coordinates") or "").partition(",")
        recs.append({"lat": lat, "lon": lon, "country": r.get(country), "name": r.get(name), "id": r.get(pid)})
    bad, _ = gc.check_country(recs, bnd, tol_km=GEM_TOL_KM)
    return {recs[b["index"]]["id"]: b["name"] for b in bad}


def main():
    import geo_consistency as gc
    bnd = gc.Boundaries()
    doc = {"_doc": "Written by scripts/position_audit.py; do not edit. A listed marker stands on land in a different state than "
                   "its own record names: drawn faded, card says the location is uncertain.",
           "inputs": {}, "checked": {}, "doubts": {}, "gem": {}}
    for layer, (rel, key) in TILES.items():
        pts = tile_points(rel)
        doc["inputs"][rel], doc["checked"][layer] = sha(rel), len(pts)
        doc["doubts"][layer] = dict(sorted(us_doubts(pts, key, bnd).items()))
    for ds, (rel, sheet, name, country, pid) in GEM.items():
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            rows = json.load(f)[sheet]
        doc["inputs"][rel], doc["checked"][ds] = sha(rel), len(rows)
        doc["gem"][ds] = gem_contradictions(rows, name, country, pid, bnd)
    with open(os.path.join(ROOT, OUT), "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps({"checked": doc["checked"], "doubts": {k: len(v) for k, v in doc["doubts"].items()}, "gem": doc["gem"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
