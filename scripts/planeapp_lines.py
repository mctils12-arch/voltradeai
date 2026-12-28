#!/usr/bin/env python3
"""Borders fine enough to look at up close, for the plane page.

The site's own 1:50m state lines and 1:110m country outlines are drawn for the
whole world and cut corners by several miles once the map is close. This takes
Natural Earth's 1:10m lines (PUBLIC DOMAIN): every country border on land, and
the states and provinces of the US, Canada and Mexico. Points closer than about
200 m to the line they lie on are dropped and coordinates keep 3 decimals.

Usage: python3 scripts/planeapp_lines.py   ->   client/planeapp/public/lines.json
"""
import json
import urllib.request
from pathlib import Path

SRC = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
OUT = Path(__file__).resolve().parent.parent / "client" / "planeapp" / "public" / "lines.json"
STATES_OF = {"USA", "CAN", "MEX"}
KEEP_DEG = 0.002


def load(name: str) -> list:
    with urllib.request.urlopen(SRC + name + ".geojson", timeout=120) as r:
        return [f for f in json.load(r)["features"] if f.get("geometry")]


def parts(f: dict) -> list:
    g = f["geometry"]
    return [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]


def thin(line: list) -> list:
    """Douglas-Peucker, without recursion."""
    keep, todo = {0, len(line) - 1}, [(0, len(line) - 1)]
    while todo:
        a, b = todo.pop()
        (ax, ay), (bx, by) = line[a][:2], line[b][:2]
        dx, dy = bx - ax, by - ay
        n = dx * dx + dy * dy
        far, at = 0.0, None
        for i in range(a + 1, b):
            px, py = line[i][:2]
            u = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / n)) if n else 0.0
            d = (px - ax - u * dx) ** 2 + (py - ay - u * dy) ** 2
            if d > far:
                far, at = d, i
        if at is not None and far > KEEP_DEG ** 2:
            keep.add(at)
            todo += [(a, at), (at, b)]
    return [[round(line[i][0], 3), round(line[i][1], 3)] for i in sorted(keep)]


def main() -> None:
    borders = [thin(p) for f in load("ne_10m_admin_0_boundary_lines_land") for p in parts(f)]
    states = [thin(p) for f in load("ne_10m_admin_1_states_provinces_lines")
              if f["properties"].get("ADM0_A3") in STATES_OF for p in parts(f)]
    doc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"k": k}, "geometry": {"type": "MultiLineString", "coordinates": c}}
        for k, c in (("border", borders), ("state", states))]}
    OUT.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"{len(borders)} borders, {len(states)} state lines, {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
