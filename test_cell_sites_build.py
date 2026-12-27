"""Tests for scripts/cell_sites_build.py (cell sites in FCC cellular licences)."""
import json
import os
import sys
import urllib.parse

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import cell_sites_build as C  # noqa: E402


def row(**k):
    return {"Licensee": "Cellco Partnership", "Callsign": "KNKA1", "LocNum": 1, "LocCity": "SALT LAKE CITY", "LocState": "UT", "TowReg": 0,
            "AllStruc": 41.4, "StrucType": "BANT", "LicStatus": "A", "latdec": 40.1234567, "londec": -111.7654321, "UniqSysID": 7, **k}


def doc(rows):
    return C.build_doc(rows, "2025-08-25", "2026-12-27T00:00:00Z")


def test_two_licences_at_one_place_are_one_site_that_names_both():
    d = doc([row(), row(Licensee="AT&T Mobility Spectrum, LLC", Callsign="KNKB2", UniqSysID=8, TowReg=1002593, AllStruc=0)])
    assert d["count"] == 1 and d["filings"] == 2
    lat, lon, cls, h, asr, place, lic = d["rows"][0]
    assert (lat, lon) == (40.12346, -111.76543) and cls == "building" and h == 41.4 and asr == 1002593
    assert place == "Salt Lake City, UT" and [d["holders"][x[0]] for x in lic] == ["Cellco Partnership", "AT&T Mobility Spectrum, LLC"]


def test_one_company_in_two_spellings_is_one_holder():
    d = doc([row(Licensee="NEW CINGULAR WIRELESS PCS, LLC"), row(Licensee="New Cingular Wireless PCS, LLC", latdec=41.0)])
    assert len(d["holders"]) == 1


def test_not_stated_is_never_a_value():
    d = doc([row(AllStruc=0, StrucType=" "), row(AllStruc=6096.0, latdec=41.0)])
    assert d["rows"][0][2:5] == ["other", 0, 0] and d["rows"][1][3] == 0
    d = doc([row(latdec=None), row(LicStatus="E")])
    assert d["count"] == 0 and d["dropped"] == {"no position": 1, "not active": 1}


def test_the_street_address_is_never_asked_for_or_written():
    assert "LocAdd" not in C.FIELDS
    assert "FARM LANE" not in json.dumps(doc([row(LocAdd="12 FARM LANE")]))


def test_the_committed_file_is_this_builders_shape():
    d = json.load(open(C.OUT))
    assert d["count"] == len(d["rows"]) > 20000 and d["on_buildings"] > 400
    assert all(len(r) == 7 and r[6] and all(x[0] < len(d["holders"]) for x in r[6]) for r in d["rows"])


def test_an_interrupted_read_carries_on_from_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "PAGE", 2)
    asked = []

    def answer(req, timeout):
        import io
        off = int(urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)["resultOffset"][0])
        asked.append(off)
        if off == 2 and len(asked) == 2:
            raise OSError("cut off")
        rows = list(range(5))[off:off + 2]
        return io.BytesIO(json.dumps({"features": [{"attributes": {"n": n}} for n in rows]}).encode())

    monkeypatch.setattr(C.urllib.request, "urlopen", answer)
    with pytest.raises(OSError):
        C.fetch_rows(str(tmp_path))
    assert [r["n"] for r in C.fetch_rows(str(tmp_path))] == [0, 1, 2, 3, 4]
    assert asked == [0, 2, 2, 4], "the first page is not asked for twice"
