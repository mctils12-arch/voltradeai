"""
test_entity_spine.py — aircraft entity spine build script battery
(scripts/build_entity_spine.py). Fixture rows are copied VERBATIM from the
real FAA files downloaded 2026-07-05 (public domain), including the header
BOM, space-padded fields, and trailing comma — the parser is judged against
the actual format, not a cleaned-up one.
"""
import importlib.util
import os

import pytest

_spec = importlib.util.spec_from_file_location(
    "build_entity_spine", os.path.join(os.path.dirname(__file__), "scripts", "build_entity_spine.py"))
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

MASTER_HEADER = ("﻿N-NUMBER,SERIAL NUMBER,MFR MDL CODE,ENG MFR MDL,YEAR MFR,TYPE REGISTRANT,NAME,"
                 "STREET,STREET2,CITY,STATE,ZIP CODE,REGION,COUNTY,COUNTRY,LAST ACTION DATE,"
                 "CERT ISSUE DATE,CERTIFICATION,TYPE AIRCRAFT,TYPE ENGINE,STATUS CODE,MODE S CODE,"
                 "FRACT OWNER,AIR WORTH DATE,OTHER NAMES(1),OTHER NAMES(2),OTHER NAMES(3),"
                 "OTHER NAMES(4),OTHER NAMES(5),EXPIRATION DATE,UNIQUE ID,KIT MFR, KIT MODEL,"
                 "MODE S CODE HEX,")

SWA_ROW = ("1801U,60223                         ,13844FZ,13124,2022,3,"
           "SOUTHWEST AIRLINES CO                             ,2702 LOVE FIELD DR # HDQ-4GC     ,"
           "                                 ,DALLAS            ,TX,752351908 ,2,113,US,20230818,"
           "20220712,1T        ,5,5 ,V ,50241472, ,20220405,"
           "                                                  ,"
           "                                                  ,"
           "                                                  ,"
           "                                                  ,"
           "                                                  ,"
           "20290731,1355056,          ,                    ,A1433A    ,")

ACFTREF_TEXT = ("﻿CODE,MFR,MODEL,TYPE-ACFT,TYPE-ENG,AC-CAT,BUILD-CERT-IND,NO-ENG,NO-SEATS,AC-WEIGHT,SPEED,TC-DATA-SHEET,TC-DATA-HOLDER,\n"
                "13844FZ,BOEING                        ,737-8               ,5,5 ,1,0,02,175,CLASS 3,0000,               ,                                                  ,\n")


def test_parse_acftref_real_row():
    ref = sp.parse_acftref(ACFTREF_TEXT)
    assert ref["13844FZ"] == {"mfr": "BOEING", "model": "737-8"}


def test_parse_master_real_row_matched():
    ref = sp.parse_acftref(ACFTREF_TEXT)
    ents = sp.parse_master(MASTER_HEADER + "\n" + SWA_ROW + "\n", {"a1433a"}, ref)
    e = ents["a1433a"]
    assert e["n_number"] == "N1801U"
    assert e["owner"] == "SOUTHWEST AIRLINES CO"
    assert e["registrant_type"] == "corporation"
    assert e["mfr"] == "BOEING" and e["model"] == "737-8"
    assert e["year_mfr"] == 2022
    assert e["cert_issue"] == "2022-07-12"
    assert e["expiration"] == "2029-07-31"
    assert e["evidence"]["match"] == "exact Mode S hex"
    assert "public domain" in e["evidence"]["source"]


def test_parse_master_filters_to_wanted_hexes():
    ref = sp.parse_acftref(ACFTREF_TEXT)
    ents = sp.parse_master(MASTER_HEADER + "\n" + SWA_ROW + "\n", {"deadbe"}, ref)
    assert ents == {}


def test_parse_master_refuses_changed_format():
    with pytest.raises(SystemExit):
        sp.parse_master("N-NUMBER,NAME\n123,X\n", {"a1433a"}, {})


def test_date8_honesty():
    assert sp._date8("20220712") == "2022-07-12"
    assert sp._date8("") is None
    assert sp._date8("2022071") is None
    assert sp._date8("NONE    ") is None


# 2026-12-05: /api/data/aircraft/hexes holds only the archive's rolling window,
# so a rebuild from it alone dropped 3,311 of the July spine's 11,821 airframes
# (all still FAA-registered, e.g. a6faee N549SC). The spine now accumulates.
def test_previous_hexes_are_carried_into_the_next_build(tmp_path):
    spine = tmp_path / "entity_spine.json"
    spine.write_text('{"built":"2026-07-05","entities":{"A6FAEE":{"owner":"x"},"a1433a":{"owner":"y"}}}')
    assert sp.previous_hexes(str(spine)) == {"a6faee", "a1433a"}
    assert sp.previous_hexes(str(tmp_path / "missing.json")) == set()


def test_a_carried_hex_is_resolved_again_against_the_current_registry():
    # the carried hex A1433A is not in this run's window; the registry still has it -> it stays
    window = {"abcdef"}
    wanted = window | ({"a1433a"} - window)
    master = MASTER_HEADER + "\n" + SWA_ROW + "\n"
    out = sp.parse_master(master, wanted, sp.parse_acftref(ACFTREF_TEXT))
    assert set(out) == {"a1433a"}
    # a carried hex the registry no longer lists simply drops (never kept from the old file)
    assert sp.parse_master(MASTER_HEADER + "\n", {"a1433a"}, {}) == {}


# ── fetch_hexes on the route's warming answer (2026-12-09, cold-scan [REPAIR]) ──
# After a deploy /api/data/aircraft/hexes answers 503 + Retry-After until its
# first archive pass. The script waits as told (capped), a bounded number of
# times, and never mistakes the 503 for an empty list.

class _Resp:
    def __init__(self, body):
        self._b = body

    def read(self, *a):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_error(code, retry_after):
    import email.message
    import urllib.error
    h = email.message.Message()
    if retry_after is not None:
        h["Retry-After"] = retry_after
    return urllib.error.HTTPError("http://x/api/data/aircraft/hexes", code, "x", h, None)


def _script(monkeypatch, answers):
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return _Resp(a)
    monkeypatch.setattr(sp.urllib.request, "urlopen", fake_urlopen)
    return calls


def test_fetch_hexes_waits_out_the_warming_503_with_retry_after(monkeypatch):
    body = b'{"kind":"raw","count":2,"hexes":[{"i":"A1433A"},{"i":"abc123"}]}'
    calls = _script(monkeypatch, [_http_error(503, "45"), _http_error(503, "999"), _http_error(503, None), body])
    slept = []
    got = sp.fetch_hexes("http://x/api/data/aircraft/hexes", attempts=5, sleep=slept.append)
    assert got == {"a1433a", "abc123"}
    assert slept == [45, 300, 60], "Retry-After honoured, capped at 300 s, 60 s when absent"
    assert len(calls) == 4


def test_fetch_hexes_gives_up_after_the_bound_and_never_returns_an_empty_set(monkeypatch):
    import urllib.error
    _script(monkeypatch, [_http_error(503, "1")] * 3)
    slept = []
    with pytest.raises(urllib.error.HTTPError) as e:
        sp.fetch_hexes("http://x", attempts=3, sleep=slept.append)
    assert e.value.code == 503
    assert slept == [1, 1], "two waits between three asks"


def test_fetch_hexes_does_not_retry_other_errors(monkeypatch):
    import urllib.error
    _script(monkeypatch, [_http_error(500, "5")])
    slept = []
    with pytest.raises(urllib.error.HTTPError):
        sp.fetch_hexes("http://x", attempts=5, sleep=slept.append)
    assert slept == []

