"""test_borders_build.py: borders and coastline builder (scripts/borders_build.py).
No network: degree cuts removed, nothing smoothed, state zoom gates, the tile
encoder against an independent decoder, and the committed files' shape."""
import importlib.util
import json
import math
import os

import pytest

np = pytest.importorskip("numpy")

ROOT = os.path.dirname(__file__)
_spec = importlib.util.spec_from_file_location("borders_build", os.path.join(ROOT, "scripts", "borders_build.py"))
bb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bb)
TILES = os.path.join(ROOT, "client", "public", "tiles")


def _piece(cell_x, cell_y, coast):
    """A land piece the way Overture cuts it: a one-degree cell reaching CUT_LAT past each side."""
    shapely = pytest.importorskip("shapely")
    e = bb.CUT_LAT
    ex = e / math.cos(math.radians(cell_y + 0.5))
    cell = shapely.box(cell_x - ex, cell_y - e, cell_x + 1 + ex, cell_y + 1 + e)
    return shapely.intersection(shapely.polygons(coast), cell)


def test_cut_edges_are_dropped_and_the_coast_meets_across_cells():
    shapely = pytest.importorskip("shapely")
    # one land mass with a slanted coast in the south, solid land to the north, over two cells
    land = [(15.2, 56.3), (16.4, 56.1), (17.6, 56.35), (17.7, 58.5), (15.1, 58.5), (15.2, 56.3)]
    pieces = np.array([_piece(16, 56, land), _piece(17, 56, land), _piece(16, 57, land)])
    lines = bb.land_outlines(pieces)
    c = shapely.get_coordinates(lines)
    # the inland cell gives nothing; no edge along 16E/17E/57N/58N survives
    assert c[:, 1].max() <= 57.0 and len(lines) >= 2
    coast = shapely.linestrings(land[:-2])
    d = shapely.distance(coast, shapely.points(c))
    assert d.max() < 1e-7
    joined = shapely.get_parts(shapely.line_merge(shapely.multilinestrings(lines)))
    assert len(joined) == 1, "the two cells' coasts join into one line at 17E"


def test_an_island_in_the_overlap_of_two_cells_is_drawn_once():
    shapely = pytest.importorskip("shapely")
    isle = shapely.box(16.9999, 56.4, 17.0002, 56.4002)
    assert len(bb.land_outlines(np.array([isle, isle]))) == 1


def test_a_straight_coast_off_the_degree_grid_is_kept():
    shapely = pytest.importorskip("shapely")
    tri = [[1.25, 1.1], [1.25, 1.6], [1.4, 1.4], [1.25, 1.1]]
    assert shapely.get_coordinates(bb.land_outlines(np.array([shapely.polygons(tri)]))).tolist() == tri


def test_state_lines_wait_until_the_states_are_big_enough_to_read():
    us = bb.state_min_zoom(9.8e6, 51)
    slovenia = bb.state_min_zoom(20273, 212)
    assert us == 2 and slovenia == 8
    assert bb.state_min_zoom(9.8e6, 0) == 6  # unknown count: a middle zoom, not "always"


def test_mercator_square():
    u = bb.to_unit(np.array([[-180.0, 0.0], [0.0, 0.0], [17.2, 56.6]]))
    assert u[0].tolist() == [0.0, 0.5] and u[1].tolist() == [0.5, 0.5]
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * u[2][1]))))
    assert abs(lat - 56.6) < 1e-9


def test_encoder_round_trips_through_an_independent_decoder():
    mvt = pytest.importorskip("mapbox_vector_tile")
    a = np.array([[0, 0], [5000, -64], [8192, 8192]])
    b = np.array([[10, 20], [11, 20], [11, 300]])
    raw = bb.encode_tile("borders", [({"k": "b", "a": "Côte d'Ivoire", "dis": 1}, [a, b]), ({"k": "c"}, [b])], 8192)
    d = mvt.decode(raw, default_options={"y_coord_down": True})["borders"]
    assert d["extent"] == 8192 and d["version"] == 2
    f0, f1 = d["features"]
    assert f0["properties"] == {"k": "b", "a": "Côte d'Ivoire", "dis": 1} and f1["properties"] == {"k": "c"}
    assert [[list(p) for p in ln] for ln in f0["geometry"]["coordinates"]] == [a.tolist(), b.tolist()]


def test_thinning_keeps_only_the_sources_own_points():
    shapely = pytest.importorskip("shapely")
    rng = np.random.default_rng(1)
    pts = np.column_stack([np.linspace(0.2, 0.3, 400), 0.4 + np.cumsum(rng.normal(0, 2e-5, 400))])
    line = np.array([shapely.linestrings(pts)])
    for z, deepest in ((2, 9), (3, 9), (4, 9), (9, 9)):
        out, keep = bb.thin(line, z, deepest)
        got = {tuple(p) for p in shapely.get_coordinates(out).tolist()}
        assert keep.all() and got <= {tuple(p) for p in pts.tolist()}
        extent, tol, _ = bb.thin_units(z, deepest)
        assert shapely.hausdorff_distance(line[0], out[0]) <= tol / ((1 << z) * extent) * 1.0001


def test_no_zoom_is_thinned_by_more_than_three_quarters_of_a_pixel():
    for z in range(bb.MIN_ZOOM, bb.MAX_ZOOM + 1):
        extent, tol, ring = bb.thin_units(z, bb.MAX_ZOOM)
        assert tol / extent * 512 <= 0.75 and ring / extent * 512 <= 4


def test_committed_files_follow_the_coast_in_the_owners_photo():
    """South-east Sweden at z6: the old line had one point per ~100 km there."""
    pytest.importorskip("pmtiles")
    mvt = pytest.importorskip("mapbox_vector_tile")
    import gzip
    from pmtiles.reader import MmapSource, Reader
    with open(os.path.join(TILES, "borders_country.pmtiles"), "rb") as f:
        r = Reader(MmapSource(f))
        assert r.header()["max_zoom"] == bb.MAX_ZOOM
        d = mvt.decode(gzip.decompress(r.get(6, 35, 19)))["borders"]
    sweden = [f for f in d["features"] if f["properties"].get("a") == "Sweden" and f["properties"]["k"] == "c"]
    pts = sum(len(ln) for f in sweden for ln in (f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiLineString" else [f["geometry"]["coordinates"]]))
    assert pts > 300


def test_meta_states_source_and_licence():
    meta = json.load(open(os.path.join(TILES, "borders.meta.json")))
    assert meta["licence"] == "ODbL 1.0" and "OpenStreetMap" in meta["attribution"]
    assert meta["maxzoom"] == bb.MAX_ZOOM and meta["disputed_lines"] > 0
    assert meta["state_countries"] > 150
