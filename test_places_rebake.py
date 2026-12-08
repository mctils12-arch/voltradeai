"""test_places_rebake.py: the place-names rebuild (scripts/places_rebake.py).
No network, no tippecanoe: what a decoded archive becomes, and that the output is a
tileset the bake accepts."""
import importlib.util
import os

HERE = os.path.dirname(__file__)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pr = _load("places_rebake")
tb = _load("tileset_bake")


def pt(name, kind, r, lon, lat, cc="US", pop=0):
    return {"type": "Feature", "properties": {"name": name, "kind": kind, "cc": cc, "pop": pop, "r": r},
            "geometry": {"type": "Point", "coordinates": [lon, lat]}}


def doc(*tiles):
    """The shape tippecanoe-decode prints: a collection of tiles, each a collection of layers."""
    return {"type": "FeatureCollection", "features": [
        {"type": "FeatureCollection", "properties": {"zoom": 10}, "features": [
            {"type": "FeatureCollection", "properties": {"layer": "places"}, "features": list(feats)}]} for feats in tiles]}


def test_zoom_gate_is_the_rank_itself_and_never_outside_the_archive():
    assert pr.GATE_MARGIN == 0, "measured 2026-12-08: a margin draws nothing more and costs 13x the bytes at zoom 4"
    assert [pr.zoom_gate(r) for r in (-1, 0, 2, 3, 7, 9, 10, 11, 15)] == [0, 0, 2, 3, 7, 9, 10, 10, 10]
    assert pr.zoom_gate(5, margin=1) == 4


def test_every_place_once_with_its_stored_facts_and_an_unknown_value_absent():
    austin = pt("Austin", "city", 5, -97.7431, 30.2672, pop=961855)
    feats, skipped = pr.places_from_decode(doc(
        [austin, pt("Padre Island", "island", 7, -97.3, 26.9)],
        [austin,                                                    # the same point decoded from the tile next door
         pt("Lake Travis", "water", 8, -98.0, 30.4, cc=""),
         {**pt("Wrangel Island", "island", 7, 0, 0, cc="RU"), "geometry": {"type": "MultiPoint", "coordinates": [[-179.38, 71.24], [180.62, 71.24]]}},
         pt("", "city", 9, 1, 1), pt("X", "hamlet", 9, 2, 2), pt("Y", "city", None, 3, 3)],
    ))
    by = {f["properties"]["name"]: f for f in feats}
    assert sorted(by) == ["Austin", "Lake Travis", "Padre Island", "Wrangel Island"]
    assert skipped == {"outside_world": 1, "edge_repeats": 1, "unknown_kind": 1, "no_name": 1, "no_rank": 1}
    a = by["Austin"]
    assert a["properties"] == {"source": "geonames", "confidence": "source", "zg": 5, "name": "Austin", "kind": "city", "r": 5, "cc": "US", "pop": 961855}
    assert a["geometry"] == {"type": "Point", "coordinates": [-97.7431, 30.2672]}, "coordinates are the archive's own"
    # GeoNames' 0 population means "no figure"; an empty country code likewise: both absent, never a made-up value
    assert "pop" not in by["Padre Island"]["properties"] and "cc" not in by["Lake Travis"]["properties"]
    # the antimeridian copy at 180.62 is dropped, the real point kept
    assert by["Wrangel Island"]["geometry"]["coordinates"] == [-179.38, 71.24]


def test_two_places_with_the_same_name_are_two_places_with_two_stable_ids():
    feats, _ = pr.places_from_decode(doc([pt("San Antonio", "city", 7, -98.49, 29.42), pt("San Antonio", "city", 7, -106.87, 33.92)]))
    ids = [f["id"] for f in feats]
    assert len(set(ids)) == 2 and all(0 <= i < 2 ** 53 for i in ids)
    again, _ = pr.places_from_decode(doc([pt("San Antonio", "city", 7, -106.87, 33.92)], [pt("San Antonio", "city", 7, -98.49, 29.42)]))
    assert sorted(f["id"] for f in again) == sorted(ids), "the id does not depend on tile or order"


def test_the_spec_and_the_features_pass_the_bake_s_own_checks():
    s = tb.check_spec(pr.spec("2026-07-10"))
    sub = s["sublayers"][0]
    assert s["sources"][0]["commercial_use"] is True and s["sources"][0]["licence"] == "CC BY 4.0"
    assert sub["lod"][0]["minzoom"] == 0 and sub["lod"][-1] == {"minzoom": 10, "rule": "all"}
    feats, _ = pr.places_from_decode(doc([pt("Austin", "city", 5, -97.74, 30.27, pop=961855), pt("Gulf of Mexico", "water", 2, -90, 25, cc="")]))
    for f in feats:
        assert tb.check_feature(f, sub, {"geonames"}) == []


def test_a_decode_that_lost_places_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pr, "decode_archive", lambda path: doc([pt("Austin", "city", 5, -97.74, 30.27)]))
    assert pr.main(["--archive", "x.pmtiles", "--out", str(tmp_path), "--as-of", "2026-07-10"]) == 1
    assert "REFUSED: recovered 1 places; the archive was built from 372,788" in capsys.readouterr().err
    assert not (tmp_path / "spec.json").exists()
