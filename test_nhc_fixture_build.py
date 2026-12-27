"""scripts/nhc_fixture_build.py — the dependency-free shapefile reader that built
server/__fixtures__/nhc_al142024_adv018.json, checked on hand-made shapefiles,
plus the committed fixture's own invariants (real NHC numbers, ArcGIS-style
lower-case fields)."""
import importlib.util
import json
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("nhc_fixture_build", os.path.join(HERE, "scripts", "nhc_fixture_build.py"))
nfb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nfb)


def _write_shp(path, records):
    """records: list of (shape_type, payload bytes)."""
    body = b""
    for i, (stype, payload) in enumerate(records, 1):
        content = struct.pack("<i", stype) + payload
        body += struct.pack(">ii", i, len(content) // 2) + content
    header = struct.pack(">i", 9994) + b"\x00" * 20 + struct.pack(">i", (100 + len(body)) // 2) + struct.pack("<ii", 1000, 5) + b"\x00" * 64
    with open(path, "wb") as f:
        f.write(header + body)


def _write_dbf(path, fields, rows):
    n_fields = len(fields)
    hdr_len = 32 + 32 * n_fields + 1
    rec_len = 1 + sum(f[2] for f in fields)
    out = struct.pack("<BBBBIHH", 3, 124, 1, 1, len(rows), hdr_len, rec_len) + b"\x00" * 20
    for name, ftype, flen in fields:
        out += name.encode().ljust(11, b"\x00") + ftype.encode() + b"\x00" * 4 + bytes([flen, 0]) + b"\x00" * 14
    out += b"\x0d"
    for row in rows:
        out += b" " + b"".join(str(v).encode().ljust(fl)[:fl] for v, (_, _, fl) in zip(row, fields))
    with open(path, "wb") as f:
        f.write(out + b"\x1a")


def test_reader_points_and_polygon_with_hole(tmp_path):
    p = str(tmp_path / "pts.shp")
    _write_shp(p, [(1, struct.pack("<dd", -84.3, 25.8)), (1, struct.pack("<dd", -83.0, 27.0))])
    _write_dbf(p[:-4] + ".dbf", [("TAU", "N", 5), ("STORMTYPE", "C", 4)], [(0, "MH"), (12, "HU")])
    fc = nfb.read_layer(p)
    assert [f["geometry"]["coordinates"] for f in fc["features"]] == [[-84.3, 25.8], [-83.0, 27.0]]
    assert fc["features"][0]["properties"] == {"tau": 0, "stormtype": "MH"}
    # polygon: clockwise outer ring + counter-clockwise hole -> one Polygon with two rings
    outer = [(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)]
    hole = [(2, 2), (4, 2), (4, 4), (2, 4), (2, 2)]
    pts = outer + hole
    payload = struct.pack("<4d", 0, 0, 10, 10) + struct.pack("<ii", 2, len(pts)) + struct.pack("<2i", 0, len(outer))
    payload += b"".join(struct.pack("<dd", x, y) for x, y in pts)
    g = str(tmp_path / "pgn.shp")
    _write_shp(g, [(5, payload)])
    _write_dbf(g[:-4] + ".dbf", [("RADII", "N", 4)], [(34,)])
    poly = nfb.read_layer(g)["features"][0]
    assert poly["geometry"]["type"] == "Polygon"
    assert len(poly["geometry"]["coordinates"]) == 2
    assert poly["properties"] == {"radii": 34}


def test_committed_fixture_is_the_real_milton_advisory():
    with open(os.path.join(HERE, "server", "__fixtures__", "nhc_al142024_adv018.json")) as f:
        fx = json.load(f)
    L = fx["layers"]
    tau0 = [x for x in L["forecastPoints"]["features"] if x["properties"]["tau"] == 0][0]
    assert tau0["properties"]["maxwind"] == 125 and tau0["properties"]["mslp"] == 931
    assert tau0["properties"]["advdate"] == "1100 AM EDT Wed Oct 09 2024"
    assert tau0["geometry"]["coordinates"] == [-84.3, 25.8]
    radii = sorted((x["properties"]["radii"], x["properties"]["ne"], x["properties"]["nw"]) for x in L["windField"]["features"])
    assert radii == [(34, 140, 150), (50, 50, 40), (64, 30, 25)]
    # past positions never run past the advisory's synoptic time
    assert max(str(x["properties"]["dtg"]) for x in L["pastPoints"]["features"]) <= "2024100912"
    assert all(k == k.lower() for x in L["forecastPoints"]["features"] for k in x["properties"])
