"""nasr_refresh_job.py (2026-12-06): the nightly FAA NASR cycle refresh on the
volume. Synthetic bundles with the real NASR column names; the FAA is never
called (a fake opener serves the zip)."""
import csv
import datetime as dt
import io
import json
import os
import urllib.error
import zipfile

import nasr_refresh_job as job

TODAY = dt.date(2026, 12, 6)          # cycle in effect 2026-11-26, next 2026-12-24
CUR, NXT = "2026-11-26", "2026-12-24"


def _csv(rows, cols):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _bundle(eff="2026/11/26", n_fixes=10):
    fixes = [{"EFF_DATE": eff, "FIX_ID": f"FX{i:03d}", "LAT_DECIMAL": str(30 + i / 100), "LONG_DECIMAL": "-90"} for i in range(n_fixes)]
    files = {
        "FIX_BASE.csv": _csv(fixes, ["EFF_DATE", "FIX_ID", "LAT_DECIMAL", "LONG_DECIMAL"]),
        "NAV_BASE.csv": _csv([{"NAV_ID": "AUS", "LAT_DECIMAL": "30.2", "LONG_DECIMAL": "-97.7", "MAG_VARN": "4", "MAG_VARN_HEMIS": "E", "MAG_VARN_YEAR": "2020"}],
                             ["NAV_ID", "LAT_DECIMAL", "LONG_DECIMAL", "MAG_VARN", "MAG_VARN_HEMIS", "MAG_VARN_YEAR"]),
        "AWY_BASE.csv": _csv([{"EFF_DATE": eff, "AWY_ID": "J1", "AIRWAY_STRING": "FX000 FX001 AUS"}], ["EFF_DATE", "AWY_ID", "AIRWAY_STRING"]),
        "APT_BASE.csv": _csv([{"ARPT_ID": "AUS", "ICAO_ID": "KAUS", "LAT_DECIMAL": "30.19", "LONG_DECIMAL": "-97.67", "MAG_VARN": "4",
                               "MAG_HEMIS": "E", "TWR_TYPE_CODE": "ATCT-TRACON", "RESP_ARTCC_ID": "ZHU"}],
                             ["ARPT_ID", "ICAO_ID", "LAT_DECIMAL", "LONG_DECIMAL", "MAG_VARN", "MAG_HEMIS", "TWR_TYPE_CODE", "RESP_ARTCC_ID"]),
        "FRQ.csv": _csv([], ["EFF_DATE", "FACILITY", "FAC_NAME", "FACILITY_TYPE", "ARTCC_OR_FSS_ID", "CPDLC", "TOWER_HRS", "SERVICED_FACILITY",
                             "SERVICED_FAC_NAME", "SERVICED_SITE_TYPE", "LAT_DECIMAL", "LONG_DECIMAL", "SERVICED_CITY", "SERVICED_STATE",
                             "SERVICED_COUNTRY", "TOWER_OR_COMM_CALL", "PRIMARY_APPROACH_RADIO_CALL", "FREQ", "SECTORIZATION", "FREQ_USE", "REMARK"]),
        "ARB_SEG.csv": _csv([], ["LOCATION_ID", "LOCATION_NAME", "ALTITUDE", "TYPE", "POINT_SEQ", "LAT_DECIMAL", "LONG_DECIMAL", "BNDRY_PT_DESCRIP"]),
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
        z.writestr("README.txt", "not read")
    return out.getvalue()


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _opener(by_cycle, calls):
    def op(req, timeout=None):
        url = req.full_url
        calls.append(url)
        for c, body in by_cycle.items():
            if url == job.bundle_url(dt.date.fromisoformat(c)):
                if isinstance(body, int):
                    raise urllib.error.HTTPError(url, body, "x", {}, None)
                return _Resp(body)
        raise urllib.error.HTTPError(url, 404, "not found", {}, None)
    return op


def test_cycle_math_and_url():
    assert job.cycle_in_effect(TODAY).isoformat() == CUR
    assert job.cycle_in_effect(dt.date(2026, 12, 24)).isoformat() == NXT
    assert job.bundle_url(dt.date(2026, 11, 26)) == "https://nfdc.faa.gov/webContent/28DaySub/extra/26_Nov_2026_CSV.zip"


def test_builds_the_cycle_in_effect_marks_an_unposted_next_and_is_idempotent(tmp_path):
    calls = []
    out = job.run(str(tmp_path), TODAY, None, _opener({CUR: _bundle()}, calls), atc_check=False)
    assert out["status"] == "ok"
    assert out["cycles"][CUR]["status"] == "built"
    assert out["cycles"][CUR]["fixes"] == 11          # 10 fixes + the navaid
    assert out["cycles"][NXT]["status"] == "not_posted"
    for f in job.FILES + ("complete.json",):
        assert (tmp_path / CUR / f).exists(), f
    assert not (tmp_path / NXT).exists() and not (tmp_path / (NXT + ".part")).exists()
    meta = json.loads((tmp_path / CUR / "complete.json").read_text())
    assert meta["cycle"] == CUR and meta["fix_cycle"] == CUR
    assert json.loads((tmp_path / "last_run.json").read_text())["status"] == "ok"
    calls.clear()
    again = job.run(str(tmp_path), TODAY, None, _opener({CUR: _bundle()}, calls), atc_check=False)
    assert again["cycles"][CUR]["status"] == "present"
    assert calls == [job.bundle_url(dt.date(2026, 12, 24))], "the present cycle is not downloaded again"


def test_a_bundle_naming_another_cycle_or_too_small_is_rejected_and_leaves_nothing(tmp_path):
    out = job.run(str(tmp_path), TODAY, None, _opener({CUR: _bundle(eff="2026/10/29")}, []), atc_check=False)
    assert out["status"] == "error"
    assert out["cycles"][CUR]["status"] == "rejected"
    assert "names cycle 2026-10-29, not 2026-11-26" in out["cycles"][CUR]["reason"]
    assert not (tmp_path / CUR).exists() and not (tmp_path / (CUR + ".part")).exists()
    # against a bundled baseline of 100 fixes, a bundle of 11 is refused
    base = tmp_path / "bundled"
    base.mkdir()
    (base / "nasr_fixes.json").write_text(json.dumps({"cycle": "2026-10-29", "fixes": {f"F{i}": [0, 0] for i in range(100)}}))
    (base / "nasr_airways.json").write_text(json.dumps({"cycle": "2026-10-29", "airways": {"J1": [["A", "B"]]}}))
    (base / "nasr_atc.json").write_text(json.dumps({"cycle": "2026-10-29", "airports": [{}]}))
    out = job.run(str(tmp_path / "vol"), TODAY, str(base), _opener({CUR: _bundle()}, []), atc_check=False)
    assert out["cycles"][CUR]["status"] == "rejected"
    assert "fixes 11 < 90% of the bundled 100" in out["cycles"][CUR]["reason"]


def test_a_bundle_that_unpacks_past_the_limit_is_refused_and_leaves_nothing(tmp_path, monkeypatch):
    # The job unpacks on the volume that holds the archives. A bundle whose six
    # CSVs declare more than the limit is refused before a byte is unpacked
    # (Python's zipfile never yields more than an entry declares).
    monkeypatch.setattr(job, "MAX_CSV_BYTES", 600)
    out = job.run(str(tmp_path), TODAY, None, _opener({CUR: _bundle(n_fixes=40)}, []), atc_check=False)
    assert out["cycles"][CUR]["status"] == "rejected"
    assert "unpack to" in out["cycles"][CUR]["reason"] and "limit 600" in out["cycles"][CUR]["reason"]
    left = sorted(os.listdir(tmp_path))
    assert left == ["last_run.json"], left       # no cycle, no .part, no temporary directory
    # control: the same bundle under the real limit builds
    monkeypatch.undo()
    out = job.run(str(tmp_path), TODAY, None, _opener({CUR: _bundle(n_fixes=40)}, []), atc_check=False)
    assert out["cycles"][CUR]["status"] == "built"


def test_a_server_error_on_one_cycle_does_not_stop_the_other(tmp_path):
    out = job.run(str(tmp_path), TODAY, None, _opener({CUR: 503, NXT: _bundle(eff="2026/12/24")}, []), atc_check=False)
    assert out["status"] == "error"
    assert out["cycles"][CUR]["status"] == "error" and "HTTP 503" in out["cycles"][CUR]["reason"]
    assert out["cycles"][NXT]["status"] == "built", "the next cycle is staged even when the current one failed"


def test_prune_keeps_the_newest_three_complete_cycles_and_clears_part_dirs(tmp_path):
    for c in ("2026-09-03", "2026-10-01", "2026-10-29", "2026-11-26"):
        (tmp_path / c).mkdir()
        (tmp_path / c / "complete.json").write_text("{}")
    (tmp_path / "2026-12-24.part").mkdir()
    gone = job.prune(str(tmp_path))
    assert gone == ["2026-09-03"]
    assert sorted(os.listdir(tmp_path)) == ["2026-10-01", "2026-10-29", "2026-11-26"]


def test_the_builders_ship_at_the_repo_root_and_the_old_paths_still_work():
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("build_nasr_fixes", "build_nasr_airways", "build_nasr_atc"):
        assert os.path.exists(os.path.join(here, f"{name}.py")), "the image ships root *.py only"
        shim = open(os.path.join(here, "scripts", f"{name}.py")).read()
        assert f'"{name}.py"' in shim and "globals().update" in shim
