"""test_imagery_weekly_job.py — imagery_weekly_job.py (repo root) and its session
wrapper scripts/imagery_weekly_session.py (Map Master Prompt Part 18)."""
import importlib.util
import json
import os
from datetime import date, datetime, timezone

import imagery_weekly_job as job

REPO = os.path.dirname(os.path.abspath(__file__))
NOW = datetime(2026, 12, 19, 22, 0, tzinfo=timezone.utc)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rb = _load("runpod_budget", "scripts/runpod_budget.py")
lb = _load("gridvision_leaderboard", "scripts/gridvision_leaderboard.py")


def _sites(tmp_path, sites):
    p = tmp_path / "sites.json"
    p.write_text(json.dumps({"sites": sites}))
    return str(p)


def _feat(scene, dt, cc=10.0):
    return {"id": scene, "properties": {"datetime": dt, "eo:cloud_cover": cc, "platform": "sentinel-2b", "s2:mgrs_tile": "14SPE"}}


# ── sentinel2_captures ──────────────────────────────────────────────────────

def test_site_since_overlaps_newest_or_looks_back_for_a_new_site():
    caps = [{"site": "a", "date": "2026-12-10"}, {"site": "a", "date": "2026-12-15"}, {"site": "b", "date": "2026-11-01"}]
    assert job.site_since(caps, "a", date(2026, 12, 19)) == "2026-12-10"
    assert job.site_since(caps, "c", date(2026, 12, 19)) == "2026-12-05"


def test_stac_body_is_a_small_aoi_on_the_site():
    b = job.stac_body({"id": "x", "lat": 35.0, "lon": -96.0}, "2026-12-01", "2026-12-19")
    assert b["collections"] == ["sentinel-2-l2a"]
    assert b["bbox"] == [-96.012, 34.988, -95.988, 35.012]
    assert b["datetime"] == "2026-12-01T00:00:00Z/2026-12-19T23:59:59Z"


def test_new_captures_dedups_and_keeps_cloudy_scenes_with_their_cloud_cover():
    known = {("a", "S1")}
    got = job.new_captures([_feat("S1", "2026-12-10T17:00:00Z"), _feat("S2", "2026-12-15T17:01:02Z", 88.4),
                            {"id": "S3", "properties": {}}], "a", known, "now")
    assert [g["scene"] for g in got] == ["S2"]
    assert got[0]["date"] == "2026-12-15" and got[0]["cloud_pct"] == 88.4 and got[0]["tile"] == "14SPE"
    assert ("a", "S2") in known


def test_sentinel2_step_appends_new_captures_once_and_names_a_failed_site(tmp_path):
    sites = _sites(tmp_path, [{"id": "a", "lat": 35.0, "lon": -96.0}, {"id": "b", "lat": 1.0, "lon": 2.0}])
    calls = []

    def fetch(body):
        calls.append(body)
        if body["bbox"][1] < 10:
            raise OSError("unreachable")
        return [_feat("S1", "2026-12-15T17:00:00Z")]

    out = str(tmp_path / "out")
    r = job.sentinel2_step(out, NOW, fetch=fetch, sites_file=sites, sleep=lambda s: None)
    assert r["status"] == "error" and "b: OSError" in r["detail"] and r["new_captures"] == 1
    assert r["newest_by_site"] == {"a": "2026-12-15"}
    r2 = job.sentinel2_step(out, NOW, fetch=lambda b: [_feat("S1", "2026-12-15T17:00:00Z")], sites_file=sites, sleep=lambda s: None)
    assert r2["status"] == "ok" and r2["new_captures"] == 1, "b recovers; a's scene is not recorded twice"
    rows = job.read_jsonl(os.path.join(out, "captures.jsonl"))
    assert sorted((c["site"], c["scene"]) for c in rows) == [("a", "S1"), ("b", "S1")]


def test_watched_sites_resolve_in_a_checkout_and_build_stages_them_for_the_image():
    assert job.load_sites(job.sites_path())
    build = open(os.path.join(REPO, "script", "build.ts"), encoding="utf-8").read()
    assert '"datacore/sites/strategic_sites.json", "dist/datacore/sites/strategic_sites.json"' in build


# ── gibs_polar ──────────────────────────────────────────────────────────────

def test_polar_newest_needs_both_files_and_staleness_errors(tmp_path):
    names = ["north_map_2026-12-18.json", "north_map_2026-12-18.jpg", "north_map_2026-12-19.json",
             "south_daily_2026-12-17.json", "south_daily_2026-12-17.jpg"]
    assert job.polar_newest(names) == {"north_map": "2026-12-18", "south_daily": "2026-12-17"}
    d = tmp_path / "polar_imagery"
    d.mkdir()
    for n in names:
        (d / n).write_text("{}")
    assert job.gibs_polar_step(str(d), NOW)["status"] == "ok"
    assert job.gibs_polar_step(str(d), datetime(2026, 12, 25, tzinfo=timezone.utc))["status"] == "error"
    assert job.gibs_polar_step(str(tmp_path / "none"), NOW)["status"] == "skipped"


# ── gridvision_retrain: only through the cost-cap gate ──────────────────────

def test_retrain_skips_without_a_key_and_never_calls_the_gate():
    def gate(*a):
        raise AssertionError("the gate must not be asked without a key")
    r = job.retrain_step({}, authorize=gate, load_ledger=lambda: [])
    assert r == {"step": "gridvision_retrain", "status": "skipped", "detail": "skipped: no RunPod key in this runtime"}


def test_retrain_with_a_key_but_no_gate_or_ledger_never_authorizes():
    env = {"RUNPOD_API_KEY": "k"}
    assert "not in this runtime" in job.retrain_step(env)["detail"]
    r = job.retrain_step(env, authorize=rb.authorize_job, load_ledger=lambda: None)
    assert r["status"] == "skipped" and "unknown balance" in r["detail"] and "authorized" not in r


def test_retrain_goes_through_authorize_job_and_is_bounded_and_never_launched():
    env = {"RUNPOD_API_KEY": "k"}
    r = job.retrain_step(env, authorize=rb.authorize_job, load_ledger=lambda: [])
    assert r["authorized"] is True and r["status"] == "skipped"
    assert r["gate"]["worst_case"] == 1.36 and r["gate"]["max_runtime_seconds"] == 4 * 3600
    assert 1.0 <= r["gate"]["worst_case"] <= 2.0, "the owner's 'about $1-2 a run'"
    assert "launch not performed" in r["detail"]
    spent = [{"job_id": "x", "reserved_cost": 44.0, "actual_cost": 44.0}]
    r2 = job.retrain_step(env, authorize=rb.authorize_job, load_ledger=lambda: spent)
    assert r2["authorized"] is False and "insufficient" in r2["detail"]


# ── gridvision_keep: keep only if it beats the old on the held-out set ──────

BOARD = [
    {"version": "div-ks", "eval_key": "holdout:USA_KS_Colwich_Maize", "metrics": {"map50": 0.20}},
    {"version": "div-az", "eval_key": "holdout:USA_AZ_Tucson", "metrics": {"map50": 0.196}},
    {"version": "v2", "eval_key": "image_split", "metrics": {"map50": 0.642}},
]


def _cand(**m):
    return {"version": "wk51", "job": "gv-wk51", "metrics": {k: {"map50": v} for k, v in m.items()}}


def test_keep_only_when_every_comparable_holdout_key_improves():
    ks, az = "holdout:USA_KS_Colwich_Maize", "holdout:USA_AZ_Tucson"
    assert job.keep_decision(BOARD, _cand(**{ks: 0.23, az: 0.21}), lb.regression_check)["keep"] is True
    assert job.keep_decision(BOARD, _cand(**{ks: 0.23, az: 0.19}), lb.regression_check)["keep"] is False  # az within noise
    assert job.keep_decision(BOARD, _cand(**{ks: 0.20}), lb.regression_check)["keep"] is False  # a tie is not a win
    assert job.keep_decision(BOARD, _cand(**{ks: 0.10}), lb.regression_check)["keep"] is False  # regression
    jump = job.keep_decision(BOARD, _cand(**{ks: 0.60}), lb.regression_check)
    assert jump["keep"] is False and "suspicious_jump" in jump["reason"]


def test_keep_ignores_the_image_split_and_needs_a_prior_to_beat():
    assert job.keep_decision(BOARD, _cand(image_split=0.9), lb.regression_check)["keep"] is False
    r = job.keep_decision(BOARD, _cand(**{"holdout:USA_TX_New": 0.5}), lb.regression_check)
    assert r["keep"] is False and "no prior" in r["reason"]
    both = job.keep_decision(BOARD, _cand(**{"holdout:USA_TX_New": 0.5, "holdout:USA_AZ_Tucson": 0.25}), lb.regression_check)
    assert both["keep"] is True


def test_keep_step_writes_champion_only_when_kept(tmp_path):
    out = str(tmp_path)
    lose = job.keep_step(out, NOW, _cand(**{"holdout:USA_AZ_Tucson": 0.1}), BOARD, lb.regression_check)
    assert lose["keep"] is False and not os.path.exists(os.path.join(out, "champion.json"))
    win = job.keep_step(out, NOW, _cand(**{"holdout:USA_AZ_Tucson": 0.25}), BOARD, lb.regression_check)
    assert win["keep"] is True
    assert json.load(open(os.path.join(out, "champion.json")))["version"] == "wk51"
    assert job.keep_step(out, NOW, None, BOARD, lb.regression_check)["status"] == "skipped"
    assert job.keep_step(out, NOW, _cand(), None, None)["status"] == "error"


# ── run: one ledger line per run ────────────────────────────────────────────

def test_run_writes_one_ledger_line_and_the_server_runtime_retrain_skips_honestly(tmp_path):
    out = str(tmp_path / "data" / "imagery_weekly")
    sites = _sites(tmp_path, [{"id": "a", "lat": 35.0, "lon": -96.0}])
    line = job.run(out, env={}, now=NOW, fetch=lambda b: [_feat("S9", "2026-12-18T17:00:00Z")], sites_file=sites,
                   sleep=lambda s: None)
    steps = {s["step"]: s for s in line["steps"]}
    assert steps["gridvision_retrain"]["detail"] == "skipped: no RunPod key in this runtime"
    assert steps["cushing_tankfill"]["status"] == "skipped"
    assert steps["gibs_polar"]["status"] == "skipped"
    assert line["status"] == "ok" and line["week"] == "2026-W51"
    ledger = job.read_jsonl(os.path.join(out, "runs.jsonl"))
    assert len(ledger) == 1 and ledger[0]["schema"] == job.SCHEMA
    s = json.loads(job.summary_line(line))
    assert s["status"] == "ok" and [x["step"] for x in s["steps"]][0] == "sentinel2_captures"


def test_session_wrapper_refuses_a_missing_ledger(tmp_path):
    sess = _load("imagery_weekly_session", "scripts/imagery_weekly_session.py")
    assert sess.ledger_loader(str(tmp_path / "missing.jsonl"))() is None
    p = tmp_path / "ledger.jsonl"
    p.write_text(json.dumps({"job_id": "j", "reserved_cost": 1.0, "actual_cost": 0.5}) + "\n")
    assert sess.ledger_loader(str(p))() == [{"job_id": "j", "reserved_cost": 1.0, "actual_cost": 0.5}]
