"""Tests for scripts/comm_towers_build.py (communication towers layer, FCC ASR)."""
import io
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import comm_towers_build as T  # noqa: E402


def ra(reg, usi, status, typ="LTOWER", h="74.7", archive="C", ground="1094.5", amsl="1169.2", built="07/22/2026",
       study="2025-AEA-2220-OE", circular="70/7460-1M", spec="1", paint="4, 8, 15", state="VA"):
    f = [""] * 49
    f[0], f[1], f[2], f[3], f[4] = "RA", "REG", "A0000001", reg, usi
    f[8], f[12], f[15] = status, built, archive
    f[23], f[24], f[25] = "1 MAIN ST", "SOMEWHERE", state
    f[28], f[29], f[30], f[31], f[32] = "70.0", ground, h, amsl, typ
    f[34], f[35], f[36], f[37] = study, circular, spec, paint
    return "|".join(f)


def co(reg, usi, lat=(36, 36, 12.1, "N"), lon=(81, 26, 41.1, "W"), kind="T"):
    return "|".join(["CO", "REG", "A0000001", reg, usi, kind, str(lat[0]), str(lat[1]), str(lat[2]), lat[3], "0",
                     str(lon[0]), str(lon[1]), str(lon[2]), lon[3], "0", "", ""])


def en(reg, usi, etype, name, first="", last="", contact="O"):
    return "|".join(["EN", "REG", "A0000001", reg, usi, contact, etype, "", "L0000001", name, first, "", last, "",
                     "5555555555", "", "x@example.com", "1 ST", "", "", "CITY", "VA", "00000", "", "0000000000"])


def make_zip(ra_rows, co_rows, en_rows):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("counts", "File Creation Date: Sun Dec 13 06:21:25 EST 2026\n")
        z.writestr("RA.dat", "\n".join(ra_rows) + "\n")
        z.writestr("CO.dat", "\n".join(co_rows) + "\n")
        z.writestr("EN.dat", "\n".join(en_rows) + "\n")
    buf.seek(0)
    return zipfile.ZipFile(buf)


def test_keeps_only_current_built_or_granted_with_a_position():
    zf = make_zip(
        [ra("1000001", "11", "C"), ra("1000002", "12", "G"), ra("1000003", "13", "A"), ra("1000004", "14", "I"),
         ra("1000005", "15", "T"), ra("1000006", "16", "D"), ra("1000007", "17", "C", archive="A"), ra("1000008", "18", "C")],
        [co("1000001", "11"), co("1000002", "12"), co("1000003", "13"), co("1000008", "18", kind="A")],
        [en("1000001", "11", "L", "American Towers LLC")])
    recs, stats = T.parse(zf)
    assert [r["r"] for r in recs] == ["1000001", "1000002"]
    assert stats["dropped_status"] == {"cancelled": 1, "dismantled": 1, "terminated": 1, "dismissed": 1}
    assert stats["archived"] == 1 and stats["no_position"] == 1   # 1000008 has only an array-centre coordinate
    assert T.file_date(zf) == "2026-12-13"


def test_record_fields_heights_dms_and_marking():
    zf = make_zip([ra("1000001", "11", "C")], [co("1000001", "11")], [en("1000001", "11", "L", "American Towers LLC")])
    r = T.parse(zf)[0][0]
    assert abs(r["lat"] - (36 + 36 / 60 + 12.1 / 3600)) < 1e-6 and r["lon"] < 0
    assert (r["h"], r["a"], r["g"]) == (74.7, 1169.2, 1094.5)
    assert r["u"] == "11" and r["ty"] == "LTOWER" and r["c"] == T.CLASS_ORDER.index("tower")
    assert r["dc"] == "2026-07-22" and r["fs"] == "2025-AEA-2220-OE"
    assert r["ml"] == "FAA AC 70/7460-1M, chapters 4, 8, 15"
    assert r["hc"] == 1 and r["zg"] == 6 and r["o"] == "American Towers LLC"
    assert T.marking_words("1", "NONE", "") == "None required"
    assert T.marking_words("4", "1, 3, 11, 21", "") == "FCC paragraphs 1, 3, 11, 21"


def test_privacy_individuals_are_never_named():
    assert T.owner_display("I", "Huth Broadcasting", "Tom", "Huth") == (None, "individual")
    assert T.owner_display("", "", "Jerry", "Smith") == (None, "individual")
    assert T.owner_display("", "SANDRA HOLZHEIMER", "", "") == (None, "withheld")
    assert T.owner_display("", "VINCENT, PERRY D  DBA =  TELCOM RENTALS", "", "") == (None, "withheld")
    assert T.owner_display("", "Pasquotank County", "Pasquotank", "County") == (None, "withheld")
    assert T.owner_display("", "TOWN OF SARATOGA", "", "") == ("TOWN OF SARATOGA", "org")
    assert T.owner_display("C", "Joe's Radio", "", "") == ("Joe's Radio", "org")
    zf = make_zip([ra("1000001", "11", "C")], [co("1000001", "11")], [en("1000001", "11", "I", "", "John", "Doe")])
    recs, stats = T.parse(zf)
    line = T.to_geojsonseq_line(recs[0])
    assert "John" not in line and "Doe" not in line and "5555555555" not in line and "example.com" not in line
    assert json.loads(line)["properties"]["oc"] == 1 and stats["owner"]["individual"] == 1


def test_structure_classes():
    c = T.structure_class
    assert (c("TOWER"), c("LTOWER"), c("2TOWER"), c("GTOWER"), c("MTOWER"), c("UPOLE"), c("BANT"), c("2BTWR")) == \
        ("tower", "tower", "tower", "guyed", "mono", "mono", "building", "building")
    assert (c("3TA2"), c("2GTA1"), c("NNTANN"), c("TANK"), c("STACK"), c("TREE"), c("")) == \
        ("array", "array", "array", "tank", "tank", "other", "other")
    assert T.structure_words("4TA3") == "Tower 3 of a 4-tower antenna array"


def test_zoom_gates_heights_and_slim_low_zoom_properties():
    assert [T.zoom_gate(h) for h in (627.8, 304.8, 200, 61, 60.9, None)] == [0, 0, 3, 6, T.FULL_ZOOM, T.FULL_ZOOM]
    assert [T.height_class(h) for h in (10, 60.96, 152.4, 304.8)] == [0, 1, 2, 3]
    f = T.zoom_gate_filter()["*"]
    assert f[0] == "any" and all(g[1][2] < T.FULL_ZOOM for g in f[1:])
    rec = {"lon": 1, "lat": 2, "r": "1", "u": "2", "s": "C", "c": 0, "h": 400.0, "hc": 3, "zg": 0, "o": "X Inc", "fs": "S"}
    slim = json.loads(T.to_geojsonseq_line(rec, T.SLIM_KEYS))["properties"]
    assert set(slim) <= set(T.SLIM_KEYS) and "o" not in slim and "fs" not in slim


def test_cap_keeps_the_tallest():
    recs = [{"h": float(i)} for i in range(10)]
    kept, dropped = T.cap(recs, limit=3)
    assert dropped == 7 and [r["h"] for r in kept] == [9.0, 8.0, 7.0]
    assert T.cap(recs, limit=50) == (recs, 0)


def test_manifest_inputs_and_registry_description_read_the_meta():
    meta = {"source_date": "2026-12-13", "source_url": T.URLS[0], "attribution": "FCC Antenna Structure Registration (public domain)",
            "summary": {"count": 3, "by_class": {k: 0 for k in T.CLASS_ORDER} | {"tower": 3},
                        "by_status": {"constructed": 2, "granted": 1}}}
    m = T.manifest_inputs(meta)
    assert m["feature_count"] == 3 and m["coverage"]["by_class.tower"] == 3 and m["sources"][0]["commercial_use"] is True
    d = T.registry_description(meta)
    assert "3 antenna structures" in d and "2026-12-13" in d and "individual owner" in d


def test_missing_file_date_is_reported_not_hidden(capsys):
    import io as _io, zipfile as _zf
    buf = _io.BytesIO()
    with _zf.ZipFile(buf, "w") as z:
        z.writestr("RA.dat", "")
    assert T.file_date(_zf.ZipFile(buf)) is None
    assert "FCC file date unreadable" in capsys.readouterr().err
