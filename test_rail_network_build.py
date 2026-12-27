"""scripts/rail_network_build.py: tiers and drops from the NARN source's own codes, never guessed."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
import rail_network_build as rb  # noqa: E402


def feat(**a):
    base = {"FRAARCID": 1, "COUNTRY": "US", "STATEAB": "KS", "RROWNER1": "BNSF", "NET": "M", "TRACKS": 1, "KM": 1.0}
    base.update(a)
    return {"type": "Feature", "properties": base, "geometry": {"type": "LineString", "coordinates": [[-100, 40], [-100, 40.01]]}}


def test_tiers_from_source_fields():
    assert rb.tier("M", "S", 1) == 3        # STRACNET corridor
    assert rb.tier("M", None, 2) == 3       # multi-track main
    assert rb.tier("M", "C", 1) == 2        # connector is main, not trunk
    assert rb.tier("M", None, 0) == 2
    assert rb.tier("F", None, 0) == 2
    assert rb.tier("I", None, 0) == 1
    assert rb.tier("S", None, 0) == 1
    for n in ("Y", "O", "X"):
        assert rb.tier(n, "S", 3) == 0      # yard/other/out of service never promoted


def test_record_drops_non_track_and_keeps_codes():
    for n in ("A", "R", "T"):
        r, why = rb.record(feat(NET=n))
        assert r is None and why == f"net_{n}"
    r, why = rb.record(feat(NET="Q"))
    assert r is None and why == "net_unknown"
    r, _ = rb.record(feat(STRACNET="S", SUBDIV="TRANSCON", TRKRGHTS1="AMTK", TRKRGHTS2="UP", PASSNGR="A", DIVISION="#N\\A"))
    p = r["properties"]
    assert p["tr"] == 3 and p["zg"] == rb.MINZOOM[3] == 0
    assert p["o"] == "BNSF" and p["r"] == "AMTK, UP"
    assert p["ln"] == "BNSF · TRANSCON"
    assert "dv" not in p                    # FRA's "#N\A" means none
    assert p["net"] == "M" and "n" not in p  # "n" is a line NAME to the shared tap-to-trace
    r, _ = rb.record(feat(NET="Y", TRACKS=0))
    assert "ln" not in r["properties"] and r["properties"]["zg"] == 10


def test_zoom_filter_gates_every_tier():
    f = rb.zoom_gate_filter()["*"]
    gates = sorted(clause[1][2] for clause in f[1:])
    assert gates == sorted(set(rb.MINZOOM.values()))
    json.dumps(f)


def test_placeholder_names_are_not_line_names():
    for v in ("#N\\A", "NONE", "UNKNOWN", "EN PROCESO"):
        r, _ = rb.record(feat(SUBDIV=v, COUNTRY="MX"))
        assert "sd" not in r["properties"] and "ln" not in r["properties"], v
