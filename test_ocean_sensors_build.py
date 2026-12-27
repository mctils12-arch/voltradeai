"""Tests for scripts/ocean_sensors_build.py (underwater sensors layer)."""
import json
import os
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import ocean_sensors_build as O  # noqa: E402

NOW = datetime(2026, 12, 15, tzinfo=timezone.utc)


def test_argo_keeps_the_last_profile_of_each_recent_float():
    idx = "\n".join([
        "# Title : Profile directory file of the Argo GDAC",
        "# Date of update : 20261215232417",
        "file,date,latitude,longitude,ocean,profiler_type,institution,date_update",
        "aoml/1901514/profiles/R1901514_548.nc,20261127192320,1.5,44.6,I,846,AO,20261128",
        "aoml/1901514/profiles/R1901514_549.nc,20261207192320,1.627,44.637,I,846,AO,20261208",
        "coriolis/6901000/profiles/R6901000_010.nc,20250101000000,10,10,A,846,IF,20250102",   # stale: dropped
        "coriolis/6901001/profiles/R6901001_010.nc,20261210000000,,,A,846,IF,20261211",       # no position: dropped
    ])
    rows = O.argo_last_positions(idx, NOW)
    assert [r["id"] for r in rows] == ["1901514"]
    assert rows[0]["lat"] == 1.627 and rows[0]["t"] == "2026-12-07T19:23:20Z" and rows[0]["k"] == "float"
    assert rows[0]["org"] == "AOML (USA)"


def test_dart_stations_are_only_type_dart():
    xml = ('<stations><station id="21413" lat="33.1" lon="146.4" name="SE TOKYO" owner="NDBC" type="dart" dart="y"/>'
           '<station id="41001" lat="34.7" lon="-72.7" name="BUOY" owner="NDBC" type="buoy"/></stations>')
    rows = O.dart_stations(xml)
    assert [r["id"] for r in rows] == ["21413"] and rows[0]["feed"] == 1 and rows[0]["k"] == "pressure"


def test_ooi_sites_keep_cabled_nodes_and_recent_deep_moorings_only():
    csv_text = "\n".join([
        "datasetID,institution,title,minLatitude,minLongitude,maxTime",
        "ooi-rs03axbs-lj03a-x,OOI,Regional Cabled Array: Axial Base Seafloor: Low-Power JBox (LJ03A): Pressure,45.82,-129.73,2026-12-15T00:00:00Z",
        "ooi-ce07shsm-mfd35-x,OOI,Coastal Endurance: Washington Shelf Surface Mooring: Seafloor Multi-Function Node (MFN): CTD,46.98,-124.57,2026-12-15T00:00:00Z",
        "ooi-ga03flma-ris01-x,OOI,Global Argentine Basin: Flanking Subsurface Mooring A: Mooring Riser: CTD,-42.9,-42.5,2018-01-09T00:00:00Z",
        "ooi-ce01issp-sp001-x,OOI,Coastal Endurance: Oregon Inshore Surface Piercing Profiler Mooring: Surface Piercing Profiler: CTD,44.6,-124.1,2026-12-01T00:00:00Z",
    ])
    rows = {r["id"]: r for r in O.ooi_sites(csv_text, NOW)}
    assert rows["RS03AXBS"]["k"] == "observatory" and rows["RS03AXBS"]["n"] == "Axial Base Seafloor (Regional Cabled Array)"
    assert rows["CE07SHSM"]["k"] == "mooring"
    assert "GA03FLMA" not in rows, "a mooring silent for years is not drawn"
    assert "CE01ISSP" not in rows, "a surface profiler is not a sea-floor or sub-surface instrument"


def test_colocated_buoy_is_a_tie_within_two_km_only():
    buoys = O.latest_obs_positions("#STN LAT LON\n46099 46.988 -124.567 x\n46050 44.669 -124.546 y\n")
    assert O.colocated_buoy({"lat": 46.98, "lon": -124.57}, buoys) == "46099"
    assert O.colocated_buoy({"lat": 45.0, "lon": -125.0}, buoys) is None


def test_static_rows_respect_the_limit():
    rows = O.static_rows()
    sosus = [r for r in rows if r["k"] == "sosus"]
    assert sosus and all("navy.mil" in r["url"] and r["n"].startswith("NAVFAC ") for r in sosus)
    assert all("approximate" in r["approx"] and "no offshore array position was ever officially published" in r["approx"] for r in sosus)
    ha = [r for r in rows if r["k"] == "hydrophone"]
    assert len(ha) == 11 and all("nominal" in r["approx"] for r in ha)
    assert {r["sub"] for r in ha} == {"hydrophone", "t-phase"}
    # nothing leaked or inferred: no row of a kind the module does not document, no current-sensor wording
    assert {r["k"] for r in rows} <= set(O.KINDS)
    doc = O.__doc__.lower()
    assert "no leaked documents" in doc and "no current classified military sensors" in doc


def test_committed_snapshot_shape():
    with open(O.OUT) as f:
        d = json.load(f)
    assert d["count"] == len(d["rows"]) <= O.MAX_FEATURES
    assert set(d["counts"]) == set(O.KINDS)
    assert d["dart_in_buoys_feed"] == []
    assert all(r["src"] in d["sources"] for r in d["rows"])


def test_unreadable_rows_are_counted_not_silently_dropped():
    O.SKIPPED.clear()
    out = O.dart_stations('<stations><station id="1" type="dart" lat="x" lon="2"/>'
                          '<station id="2" type="dart" lat="10" lon="20" owner="NDBC"/></stations>')
    assert [r["id"] for r in out] == ["2"]
    assert O.SKIPPED["dart_unparsable_position"] == 1
    pos = O.latest_obs_positions("#STN LAT LON\n41001 34.7 -72.2\nbroken-line\n")
    assert "41001" in pos and O.SKIPPED["position_table_bad_line"] == 1
