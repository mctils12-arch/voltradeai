#!/usr/bin/env python3
"""places_rebake.py: rebuild the place-names tileset to the tileset sublayer contract,
from the archive that is being served today.

WHY. The served places archive was baked with `--drop-densest-as-needed` and no zoom gate
(its own metadata says so: 345,245 of 372,788 places dropped from the zoom-0 tile). The
dropping is by density, not by rank, so a low-zoom tile is full of places that cannot be
drawn there (the style shows a place only when its rank `r` <= the zoom) and is MISSING
places that should be: at zoom 2 the tiles hold 84,707 features, of which 128 can be
drawn, while 235 places have rank <= 2.

WHAT. The deepest zoom of that archive (z10, largest tile 8.7 KB, nothing dropped there)
holds every place. This script reads it back, removes the repeats a decode produces along
tile edges, and writes spec.json + places.geojsonl for scripts/tileset_bake.py with each
place's zoom gate taken from its rank. No place is added, removed or changed: name, kind,
country code, population and rank are copied as stored; coordinates are the archive's own
(quantized to the z10 tile grid, about 10 m).

The original selection from GeoNames (which places, which rank) is not in this repo, so a
rebuild from GeoNames itself would change the dataset; that is a separate, later change.

    python3 scripts/places_rebake.py --archive <legacy places.pmtiles> --out <dir outside the repo>
    python3 scripts/tileset_bake.py <dir>/spec.json
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

KINDS = ("country", "state", "city", "island", "water")
SOURCE_ZOOM = 10
MAX_ZOOM = 10
# A tile at zoom z holds every place whose rank is <= z + GATE_MARGIN; the style draws a place when its
# rank <= the camera's zoom. MEASURED on the live page 2026-12-08 (six views, two of them tilted 60 and 75
# degrees, labels and dots drawn): a margin of 0 and a margin of 1 draw exactly the same places, and a
# margin of 1 costs 518 KB against 40 KB on a US view at zoom 4. So the gate is the rank itself.
GATE_MARGIN = 0
# what the served archive's metadata says it was built from (feature_count_desired)
EXPECTED_PLACES = 372_788
# indistinguishable repeats the decode cannot separate (same name, kind, country, population, rank and grid point)
MAX_UNRECOVERED = 50


def zoom_gate(rank, margin=GATE_MARGIN, max_zoom=MAX_ZOOM):
    """The lowest zoom whose tiles hold a place of this rank."""
    return max(0, min(max_zoom, int(rank) - margin))


def place_id(name, kind, cc, pop, rank, lon, lat):
    """A stable integer id < 2^53 from everything that identifies the place in the archive."""
    key = json.dumps([name, kind, cc, pop, rank, round(lon, 6), round(lat, 6)], ensure_ascii=False, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") >> 11


def iter_points(node):
    """Every (properties, lon, lat) in a tippecanoe-decode document, MultiPoints flattened."""
    if node.get("type") == "Feature":
        g = node.get("geometry") or {}
        coords = [g["coordinates"]] if g.get("type") == "Point" else g.get("coordinates") or []
        for c in coords:
            yield node.get("properties") or {}, c[0], c[1]
    else:
        for child in node.get("features") or []:
            yield from iter_points(child)


def places_from_decode(doc):
    """Unique places of a decoded archive -> list of contract features, and what was set aside."""
    seen, out, skipped = set(), [], {"outside_world": 0, "edge_repeats": 0, "unknown_kind": 0, "no_name": 0, "no_rank": 0}
    for p, lon, lat in iter_points(doc):
        if not -180 <= lon <= 180:          # the antimeridian copy of a point already present at its real longitude
            skipped["outside_world"] += 1
            continue
        name, kind, cc, pop, rank = p.get("name"), p.get("kind"), p.get("cc"), p.get("pop"), p.get("r")
        if not isinstance(name, str) or not name:
            skipped["no_name"] += 1
            continue
        if kind not in KINDS:
            skipped["unknown_kind"] += 1
            continue
        if isinstance(rank, bool) or not isinstance(rank, int):
            skipped["no_rank"] += 1
            continue
        key = (name, kind, cc, pop, rank, lon, lat)
        if key in seen:                     # the same point decoded from two tiles that share an edge
            skipped["edge_repeats"] += 1
            continue
        seen.add(key)
        props = {"source": "geonames", "confidence": "source", "zg": zoom_gate(rank), "name": name, "kind": kind, "r": rank}
        if isinstance(cc, str) and cc:
            props["cc"] = cc
        # GeoNames stores 0 where it has no population figure: absent here, never a zero that reads as "nobody"
        if isinstance(pop, (int, float)) and not isinstance(pop, bool) and pop > 0:
            props["pop"] = pop
        out.append({"type": "Feature", "id": place_id(name, kind, cc, pop, rank, lon, lat), "properties": props,
                    "geometry": {"type": "Point", "coordinates": [lon, lat]}})
    return out, skipped


def spec(as_of):
    return {
        "contract": 1, "id": "places", "title": "Place names", "builder": "scripts/places_rebake.py",
        "attribution": "Place data © GeoNames (CC BY 4.0)",
        "sources": [{
            "id": "geonames", "name": "GeoNames", "url": "https://www.geonames.org/",
            "licence": "CC BY 4.0", "licence_url": "https://creativecommons.org/licenses/by/4.0/",
            "commercial_use": True, "share_alike": False, "as_of": as_of,
        }],
        "sublayers": [{
            "id": "places", "geometry": "point", "minzoom": 0, "maxzoom": MAX_ZOOM,
            "fields": {
                "name": {"type": "string", "required": True},
                "kind": {"type": "string", "enum": list(KINDS), "required": True},
                "r": {"type": "integer", "required": True},
                "cc": {"type": "string"},
                "pop": {"type": "number"},
            },
            "lod": [{"minzoom": z, "rule": f"places of rank {z + GATE_MARGIN} or better (the style draws rank <= zoom)"}
                    for z in range(0, MAX_ZOOM)] + [{"minzoom": MAX_ZOOM, "rule": "all"}],
            "max_age_h": 24 * 365, "rebuild_every_h": 24 * 180, "shrink": {"feature_count": 0.01},
        }],
    }


def decode_archive(path, run=subprocess.run):
    r = run(["tippecanoe-decode", f"-Z{SOURCE_ZOOM}", f"-z{SOURCE_ZOOM}", path], check=True, capture_output=True)
    return json.loads(r.stdout)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rewrite the served places archive's features as bake inputs.")
    ap.add_argument("--archive", required=True, help="the places.pmtiles being served today")
    ap.add_argument("--out", required=True, help="output directory, outside the repo")
    ap.add_argument("--as-of", required=True, help="date of the GeoNames data in the archive (YYYY-MM-DD)")
    args = ap.parse_args(argv)
    feats, skipped = places_from_decode(decode_archive(args.archive))
    missing = EXPECTED_PLACES - len(feats)
    if not 0 <= missing <= MAX_UNRECOVERED:
        print(f"REFUSED: recovered {len(feats):,} places; the archive was built from {EXPECTED_PLACES:,}", file=sys.stderr)
        return 1
    if len({f["id"] for f in feats}) != len(feats):
        print("REFUSED: two places share an id", file=sys.stderr)
        return 1
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "spec.json"), "w", encoding="utf-8") as fh:
        json.dump(spec(args.as_of), fh, indent=1)
    with open(os.path.join(args.out, "places.geojsonl"), "w", encoding="utf-8") as fh:
        for f in feats:
            fh.write(json.dumps(f, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"places": len(feats), "not_recovered": missing, "set_aside": skipped}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
