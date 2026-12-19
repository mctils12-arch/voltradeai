"""gtrends_archive_job.py — the nightly Google Trends archive (offline: a fake
client stands in for pytrends; no network). Run: python3 -m pytest -q test_gtrends_archive_job.py"""
import datetime as dt
import json
import os

import pandas as pd

import gtrends_archive_job as job

NOW = dt.datetime(2026, 12, 20, 2, 30, tzinfo=dt.timezone.utc)


class TooManyRequestsError(Exception):
    pass


class FakeClient:
    """Serves a 90-day frame per term; `fail` maps term -> exception to raise."""

    def __init__(self, fail=None):
        self.fail = fail or {}
        self.asked = []
        self._term = None

    def build_payload(self, kw, timeframe, geo):
        assert len(kw) == 1, "each term must be pulled on its own"
        assert timeframe == job.TIMEFRAME and geo == job.GEO
        self._term = kw[0]

    def interest_over_time(self):
        t = self._term
        self.asked.append(t)
        if t in self.fail:
            raise self.fail[t]
        idx = pd.date_range("2026-09-21", periods=90, freq="D")
        return pd.DataFrame({t: [i % 101 for i in range(90)], "isPartial": [False] * 89 + [True]}, index=idx)


def _run(tmp_path, client, **kw):
    return job.run(str(tmp_path), "1.0.test", client_factory=lambda: client, spacing_s=0, now=NOW, sleep=lambda s: None, **kw)


def test_full_night_writes_every_term_and_meets_the_bar(tmp_path):
    out = _run(tmp_path, FakeClient())
    assert out["status"] == "ok" and out["ok"] == 20 and out["of"] == 20 and out["met_bar"] is True
    doc = json.loads(open(tmp_path / "2026-12-20.jsonl").read())
    assert len(doc["terms"]) == 20 and doc["errors"] == {}
    pts = doc["terms"]["crocs"]["points"]
    assert pts[0] == ["2026-09-21", 0, False] and pts[-1][2] is True and len(pts) == 90
    assert doc["terms"]["crocs"]["ticker"] == "CROX"
    assert out["nights"] == 1 and out["nights_met_bar"] == 1


def test_stops_at_the_first_429_and_never_asks_again(tmp_path):
    c = FakeClient(fail={"groupon": TooManyRequestsError("The request failed: Google returned a response with code 429")})
    out = _run(tmp_path, c)
    assert c.asked[-1] == "groupon", "no request after the 429"
    assert len(c.asked) == 7
    assert out["ok"] == 6 and out["status"] == "error" and out["met_bar"] is False
    assert out["stopped_at_429"] == "groupon"
    assert "stopped at the first 429" in out["reason"] and "6/20" in out["reason"]
    doc = json.loads(open(tmp_path / "2026-12-20.jsonl").read())
    assert doc["errors"]["peloton"].startswith("not tried")
    assert len(doc["errors"]) == 14


def test_other_failures_do_not_stop_the_night(tmp_path):
    c = FakeClient(fail={"crocs": ValueError("empty response"), "chewy": RuntimeError("boom")})
    out = _run(tmp_path, c)
    assert len(c.asked) == 20 and out["ok"] == 18 and out["status"] == "ok" and out["met_bar"] is True
    assert out["stopped_at_429"] is None


def test_bar_is_sixteen_of_twenty(tmp_path):
    fails = {t: ValueError("empty response") for _, t in job.PANEL[:4]}
    assert _run(tmp_path / "a", FakeClient(fail=fails))["met_bar"] is True
    fails5 = {t: ValueError("empty response") for _, t in job.PANEL[:5]}
    assert _run(tmp_path / "b", FakeClient(fail=fails5))["met_bar"] is False


def test_a_night_on_file_is_not_pulled_again(tmp_path):
    _run(tmp_path, FakeClient())
    c = FakeClient()
    out = _run(tmp_path, c)
    assert out["status"] == "skipped" and c.asked == []
    assert out["nights"] == 1


def test_access_record_counts_nights_from_the_files(tmp_path):
    d = tmp_path / "arch"
    d.mkdir()
    (d / "_last_run.json").write_text(json.dumps({"status": "ok"}))
    (d / "2026-12-18.jsonl").write_text(json.dumps({"terms": {f"t{i}": {} for i in range(20)}}))
    (d / "2026-12-19.jsonl").write_text(json.dumps({"terms": {f"t{i}": {} for i in range(6)}}))
    (d / "2026-12-17.jsonl").write_text("{not json")
    assert job.access_record(str(d)) == {"nights": 2, "nights_met_bar": 1, "unreadable_files": 1}
    assert job.access_record(str(tmp_path / "missing")) == {"nights": 0, "nights_met_bar": 0, "unreadable_files": 0}


def test_main_prints_one_json_line_and_exit_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(job, "default_client", lambda: FakeClient(fail={t: TooManyRequestsError("429") for _, t in job.PANEL}))
    rc = job.main(["--run", "--out-root", str(tmp_path), "--spacing", "0"])
    line = capsys.readouterr().out.strip().splitlines()[-1]
    out = json.loads(line)
    assert rc == 1 and out["status"] == "error" and out["ok"] == 0
    assert os.path.exists(tmp_path / "_last_run.json")


def test_panel_is_the_probes_panel():
    import importlib.util
    spec = importlib.util.spec_from_file_location("probe", os.path.join(os.path.dirname(__file__), "scripts", "gtrends_probe.py"))
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    assert job.PANEL == probe.PANEL
