"""test_dataset_scheduler.py: the cadence scheduler for built map datasets (scripts/dataset_scheduler.py).
No network: what is due and why, the outcome read from what a build recorded, the budget kill, and the
run log. Builders are stand-in scripts that write the index the way the real ones do."""
import importlib.util
import json
import os
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
_spec = importlib.util.spec_from_file_location("dataset_scheduler", os.path.join(HERE, "scripts", "dataset_scheduler.py"))
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)

H = 3_600_000
NOW = 1_800_000_000_000  # 2027-01-15T08:00:00Z
ISO = lambda ms: ds.dm.datetime.fromtimestamp(ms / 1000, ds.dm.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731


def _reg(*decls):
    return {"datasets": [dict({"storage": "repo", "builder": "scripts/x_build.py", "rebuild_every_h": 720, "max_age_h": 2160, "budget_s": 60}, **d)
                         for d in decls]}


def _m(built_ago_h, version="v1"):
    return {"version": version, "built_at": ISO(NOW - built_ago_h * H)}


def test_due_control_inside_cadence_is_not_due():
    p = ds.due(_reg({"id": "a"}), {"a": _m(100)}, {}, NOW)
    assert p == [{"id": "a", "storage": "repo", "due": False, "reason": "built 100.0 h ago; next due in 620.0 h",
                  "built_age_h": 100.0, "overdue_h": None}]


def test_due_past_cadence_never_built_and_order():
    p = ds.due(_reg({"id": "a"}, {"id": "b"}, {"id": "c"}), {"a": _m(800), "b": _m(1000)}, {}, NOW)
    assert [(x["id"], x["due"]) for x in p] == [("c", True), ("b", True), ("a", True)]  # never built, then most overdue
    assert p[0]["reason"] == "never built: no served manifest"
    assert p[1]["reason"] == "built 1000.0 h ago; rebuild every 720 h" and p[1]["overdue_h"] == 280.0


@pytest.mark.parametrize("outcome,ago,still_waiting", [
    ("failed", 5, True), ("failed", 7, False), ("timeout", 11, True), ("timeout", 13, False),
    ("refused", 23, True), ("refused", 25, False), ("published", 1, False), ("unchanged", 1, False)])
def test_due_backs_off_after_a_failed_run(outcome, ago, still_waiting):
    lr = {"a": {"outcome": outcome, "finished_at": ISO(NOW - ago * H)}}
    p = ds.due(_reg({"id": "a"}), {"a": _m(800)}, lr, NOW)[0]
    assert p["due"] is (not still_waiting)
    if still_waiting:
        assert p["reason"].startswith(f"last run {outcome}")


def test_due_never_runs_a_tileset_blind():
    reg = _reg({"id": "t", "storage": "r2"})
    assert ds.due(reg, {}, {}, NOW)[0]["due"] is False
    assert "never run blind" in ds.due(reg, {}, {}, NOW)[0]["reason"]
    assert ds.due(reg, {}, {}, NOW, tilesets={"t": _m(900)})[0]["due"] is True
    assert ds.due(reg, {}, {}, NOW, tilesets={"t": _m(9)})[0]["due"] is False


@pytest.mark.parametrize("before,after,refused_before,code,timed_out,expected", [
    ("v1", {"datasets": {"a": {"version": "v2"}}}, None, 0, False, "published"),
    ("v1", {"datasets": {"a": {"version": "v1"}}}, None, 0, False, "unchanged"),
    ("v1", {"datasets": {"a": {"version": "v1"}}, "refused": {"a": {"version": "r9"}}}, None, 1, False, "refused"),
    ("v1", {"datasets": {"a": {"version": "v1"}}, "refused": {"a": {"version": "r9"}}}, "r9", 1, False, "failed"),
    ("v1", {"datasets": {"a": {"version": "v1"}}}, None, 1, False, "failed"),
    ("v1", {"datasets": {"a": {"version": "v2"}}}, None, None, True, "timeout"),
    (None, {"datasets": {"a": {"version": "v1"}}}, None, 0, False, "published"),
])
def test_classify_reads_what_the_build_recorded(before, after, refused_before, code, timed_out, expected):
    assert ds.classify(before, after, "a", refused_before, code, timed_out) == expected


FAKE = textwrap.dedent('''
    import json, sys, time
    a = sys.argv[1:]
    mode, index = a[a.index("--mode") + 1], a[a.index("--index") + 1]
    assert "--cache" in a
    idx = json.load(open(index))
    if mode == "publish":
        idx["datasets"]["a"] = {"version": "v2", "built_at": "2027-01-15T08:00:00Z"}
    elif mode == "refuse":
        idx.setdefault("refused", {})["a"] = {"version": "r1", "built_at": "x", "reason": "feature_count fell 10.0%"}
        json.dump(idx, open(index, "w")); sys.exit("shrink guard REFUSED")
    elif mode == "fail":
        sys.exit("no Overpass mirror answered")
    elif mode == "slow":
        time.sleep(30)
    json.dump(idx, open(index, "w"))
''')


@pytest.mark.parametrize("mode,expected,reason_has", [
    ("publish", "published", None), ("same", "unchanged", None), ("refuse", "refused", "feature_count fell"),
    ("fail", "failed", "no Overpass mirror answered"), ("slow", "timeout", None)])
def test_run_one_within_budget_and_record(tmp_path, mode, expected, reason_has):
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "a_build.py").write_text(FAKE)
    index = tmp_path / "idx.json"
    index.write_text(json.dumps({"datasets": {"a": {"version": "v1", "built_at": "2026-01-01"}}, "refused": {}}))
    decl = {"id": "a", "builder": "scripts/a_build.py", "budget_s": 2, "builder_args": ["--mode", mode, "--index", str(index)]}
    rec = ds.run_one(decl, work_dir=str(tmp_path / "work"), root=str(root), index_path=str(index))
    assert rec["outcome"] == expected
    assert rec["budget_s"] == 2 and rec["duration_s"] < 10
    assert rec["previous_version"] == "v1"
    if reason_has:
        assert reason_has in rec["reason"]
    if expected == "published":
        assert rec["version"] == "v2"
    runs = tmp_path / "runs.jsonl"
    ds.record_run(rec, index_path=str(index), runs_path=str(runs))
    ds.record_run(rec, index_path=str(index), runs_path=str(runs))
    assert len(runs.read_text().splitlines()) == 2  # append-only
    lr = json.loads(index.read_text())["last_run"]["a"]
    assert lr["outcome"] == expected and set(lr) == {"started_at", "finished_at", "outcome", "version", "reason"}
    with pytest.raises(ValueError):
        ds.record_run({**rec, "outcome": "fine"}, index_path=str(index), runs_path=str(runs))


def test_every_declared_repo_dataset_can_be_scheduled():
    reg = ds.dm.load_registry()
    scheduled = [d for d in reg["datasets"] if d.get("builder") and d.get("rebuild_every_h") is not None]
    assert len(scheduled) >= 3
    for d in scheduled:
        assert isinstance(d["budget_s"], int) and 60 <= d["budget_s"] <= 4 * 3600, d["id"]
        assert d["rebuild_every_h"] * 3600 > d["budget_s"]
        if d["storage"] == "repo":
            src = open(os.path.join(HERE, d["builder"])).read()
            assert '"--cache"' in src, d["id"]  # the scheduler hands every builder a resumable cache
            for arg in d.get("builder_args", []):
                assert f'"{arg}"' in src, f"{d['id']}: {arg} is not a flag of {d['builder']}"


def test_the_server_never_runs_the_scheduler():
    """Heavy builds never run on the web server's event loop: no server module names the scheduler or a builder."""
    import glob
    import re
    spawn = re.compile(r"(spawn|exec|execFile|execSync|pythonCall|pythonRpc)\b[^\n]*(dataset_scheduler|_build\.py|tileset_bake)")
    for f in glob.glob(os.path.join(HERE, "server", "**", "*.ts"), recursive=True):
        if f.endswith(".test.ts"):
            continue
        src = open(f, errors="ignore").read()
        assert "dataset_scheduler" not in src, f
        assert not spawn.search(src), f


def test_plan_cli_changes_nothing(capsys):
    before = open(ds.dm.INDEX_PATH).read()
    assert ds.main(["plan"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert {x["id"] for x in out} == {d["id"] for d in ds.dm.load_registry()["datasets"]}
    assert open(ds.dm.INDEX_PATH).read() == before


def test_scrub_removes_credentials_from_a_recorded_reason():
    env = {"EIA_API_KEY": "abcd1234efgh5678", "HOME": "/root", "SHORT_TOKEN": "x1"}
    raw = ("urllib.error.HTTPError: https://api.example.gov/v2/series?api_key=abcd1234efgh5678&frequency=monthly "
           "403; header Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig and token=zzzzzzzzzzzz; "
           "value abcd1234efgh5678 again")
    out = ds.scrub(raw, env)
    assert "abcd1234efgh5678" not in out and "eyJhbGciOiJIUzI1NiJ9" not in out and "zzzzzzzzzzzz" not in out
    # what says WHY the build failed is kept
    assert "urllib.error.HTTPError: https://api.example.gov/v2/series?api_key=[removed]&frequency=monthly 403" in out
    assert "Bearer [removed]" in out and "token=[removed]" in out
    # control: an ordinary error line is untouched, and a short env value is never used as a pattern
    plain = "SystemExit: no Overpass mirror answered (x1 tries)"
    assert ds.scrub(plain, env) == plain
    assert ds.scrub(None) is None and ds.scrub("") == ""


def test_a_failed_run_records_a_scrubbed_reason(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SOURCE_TOKEN", "supersecretvalue123")
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "b.py").write_text(
        "import os, sys\nsys.stderr.write('GET https://x.example/a?token=' + os.environ['FAKE_SOURCE_TOKEN'] + ' -> 403\\n')\nsys.exit(3)\n")
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"datasets": {}, "refused": {}}))
    decl = {"id": "t", "storage": "repo", "builder": "scripts/b.py", "budget_s": 30, "rebuild_every_h": 1}
    rec = ds.run_one(decl, work_dir=str(tmp_path / "work"), root=str(root), index_path=str(index))
    assert rec["outcome"] == "failed" and rec["exit_code"] == 3
    assert "supersecretvalue123" not in json.dumps(rec)
    assert rec["reason"].endswith("GET https://x.example/a?token=[removed] -> 403")
