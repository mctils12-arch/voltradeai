"""test_test_data_dir.py — no test reads or writes the machine's real state (2026-12-09).

conftest.py imports storage_config and system_config first and repoints their path values at a throwaway directory
before any test module is imported (the bot's modules are not edited); scripts/testDataDir.mjs gives every node
process of scripts/gated_tests.sh its own DATA_DIR. Measured on main faee40d with DATA_DIR unset, 7 node and 34
pytest files wrote under /data/voltrade (the kill switch, the drawdown peak, the option fill ledger, heartbeats...).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Test files that name the production path as a STRING (an assertion about the resolver, a source check, a fake
# filesystem keyed by it). None of them reads or writes it. A new file needs a reason here, reviewed.
ALLOWED = {
    "conftest.py": "documents the rule this file enforces",
    "test_test_data_dir.py": "this ratchet",
    "server/testDataDir.test.ts": "asserts the gate's directory is not the production path",
    "server/dealerGamma.test.ts": "the resolver's production default, asserted as a string",
    "server/deployTimestampPersistence.test.ts": "bot.ts source names the volume path",
    "server/diag.test.ts": "diag's source checks the volume path first",
    "server/durability.test.ts": "the persistence convention, as an allowlist table",
    "server/eventStudy.test.ts": "a pure cache-plan function given the volume root as input",
    "server/nasrRefresh.test.ts": "a pure command-string builder given the volume path as input (merged 2026-12-09, after this ratchet was written)",
    "server/exitRecorder.test.ts": "an in-memory filesystem fake keyed by the production path",
    "server/fatalReport.test.ts": "the resolver's production default, with an injected exists()",
    "server/scanTimingHistory.test.ts": "the resolver's production default, asserted as a string",
    "server/snapshotRefresh.test.ts": "an error-message fixture quoting the production path",
    "server/streamSignals.test.ts": "a pure path join given the production root",
    "server/swimStoreKeep.test.ts": "a pure path join given the production root",
    "test_daemon_memory_maps.py": "a /proc/<pid>/maps fixture line",
    "test_durability.py": "the persistence convention, in a docstring",
    "test_fixes_pr8.py": "patches diagnostics' path constants with the production string (os.path.exists mocked)",
    "test_kill_latch.py": "bot.ts source names the kill-switch path",
    "test_kill_latch_residuals.py": "asserts its own directory is NOT the production path",
}


def _test_files():
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.test.ts", "test_*.py", "*/test_*.py", "conftest.py"],
                         cwd=HERE, capture_output=True, text=True, check=True).stdout.split()
    return [f for f in out if os.path.isfile(os.path.join(HERE, f))]


def test_no_test_file_names_the_production_data_dir_outside_the_allowlist():
    named = set()
    for f in _test_files():
        with open(os.path.join(HERE, f), encoding="utf-8", errors="replace") as fh:
            if "/data/voltrade" in fh.read():
                named.add(f)
    unexpected = sorted(named - set(ALLOWED))
    assert not unexpected, ("these test files name /data/voltrade: a test must use its own DATA_DIR (the gate gives "
                            f"every test one), or be added to ALLOWED with the reason it only asserts a string: {unexpected}")
    stale = sorted(set(ALLOWED) - named)
    assert not stale, f"ALLOWED lists files that no longer name the path: {stale}"


# NOT YET ISOLATED (printed by the ratchet, never failed, so the gap is not forgotten): python processes a NODE test
# spawns import storage_config without conftest.py, so they resolve the machine's real directory. Measured with the
# write tracer on this branch: their only writes were directory creations that already existed.
NOT_YET_ISOLATED = {
    "test_diagnostic_false_positives.py": "writes its own literal /tmp/voltrade_macro_cache.json and removes it when it "
                                          "was absent (a /tmp cache, not state)",
}


def test_not_yet_isolated_list_is_printed():
    print("\nNOT YET ISOLATED (tests that can still reach the machine's real dirs):")
    for k, why in NOT_YET_ISOLATED.items():
        print(f"  - {k}: {why}")
    assert NOT_YET_ISOLATED  # the list exists; it is shown, not judged


def test_storage_config_and_system_config_point_at_the_sessions_own_directory():
    import conftest
    import storage_config
    import system_config

    d = os.environ["VOLTRADE_TEST_DATA_DIR"]
    assert d != "/data/voltrade" and os.environ["DATA_DIR"] != "/data/voltrade"
    assert storage_config.DATA_DIR == d and system_config.DATA_DIR == d
    # every name conftest repointed, and nothing left on a real root
    assert "DATA_DIR" in conftest.REPOINTED_STORAGE_NAMES and "CACHE_DIR" in conftest.REPOINTED_STORAGE_NAMES
    # each repointed name is in the session's directory, or in a narrower per-test temp dir an older fixture set
    # (dealer gamma's state and decisions), never on a real root
    assert conftest.names_on_real_state() == {}
    leaked = {k: v for k, v in vars(storage_config).items()
              if isinstance(v, str) and k.isupper() and v.startswith(("/data/voltrade", "/tmp/voltrade_alt_cache"))}
    assert not leaked, leaked
    # the paths the measured run wrote on main
    for k in ("HEALTH_LOG_PATH", "INSIDER_CACHE_PATH", "FILLS_PATH", "TRADE_FEEDBACK_PATH", "POSITION_MGMT_LOG_PATH"):
        assert getattr(storage_config, k).startswith(d + os.sep), k


def test_real_state_is_told_from_a_temp_path_on_a_machine_whose_default_is_tmp():
    # CI, 2026-12-09 (#2048): the runner has no /data, so the default data directory is /tmp, which is also the
    # parent of the session's directory and of every pytest tmp_path. The first form of the check used a prefix
    # and called dealer gamma's own per-test file "real state".
    import conftest

    real = conftest.is_real_state
    ci = dict(real_dir="/tmp", session_dir="/tmp/voltrade-test-data-py-abc")
    orig = "/tmp/voltrade_dealer_gamma_decisions.jsonl"
    assert real("/tmp/pytest-of-runner/pytest-0/dealer_gamma0/decisions.jsonl", orig, **ci) is False
    assert real("/tmp/voltrade-test-data-py-abc/voltrade_dealer_gamma_decisions.jsonl", orig, **ci) is False
    assert real(orig, orig, **ci) is True                              # put back to what it was: real
    assert real("/tmp/voltrade_alt_cache/x.json", "/tmp/voltrade_alt_cache", **ci) is True
    # a machine with a volume: anything under it is real, a temp path is not
    vol = dict(real_dir="/data/voltrade", session_dir="/tmp/voltrade-test-data-py-abc")
    orig = "/data/voltrade/voltrade_fills.json"
    assert real(orig, orig, **vol) is True
    assert real("/data/voltrade/somewhere_else.json", orig, **vol) is True
    assert real("/tmp/pytest-of-x/pytest-0/t0/fills.json", orig, **vol) is False
    assert real("/tmp/voltrade-test-data-py-abc/voltrade_fills.json", orig, **vol) is False


def test_a_module_importing_a_name_after_conftest_gets_the_repointed_value(tmp_path):
    import importlib.util

    mod_file = tmp_path / "late_importer_probe.py"
    mod_file.write_text("from storage_config import FILLS_PATH, DATA_DIR\nfrom system_config import DATA_DIR as CFG_DIR\n")
    spec = importlib.util.spec_from_file_location("late_importer_probe", str(mod_file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = os.environ["VOLTRADE_TEST_DATA_DIR"]
    assert mod.DATA_DIR == d and mod.CFG_DIR == d and mod.FILLS_PATH.startswith(d + os.sep)


def test_config_overrides_are_read_from_the_throwaway_directory():
    # test_options_v134_fixes.py wrote and removed the VOLUME's config_overrides.json on main
    import system_config

    assert os.path.dirname(os.path.join(system_config.DATA_DIR, "config_overrides.json")) == os.environ["VOLTRADE_TEST_DATA_DIR"]


def test_fixed_tmp_caches_are_redirected_for_the_session():
    import macro_data
    import social_data

    d = os.environ["VOLTRADE_TEST_DATA_DIR"]
    assert macro_data.CACHE_PATH.startswith(d), macro_data.CACHE_PATH
    assert social_data.CACHE_DIR.startswith(d), social_data.CACHE_DIR


# ── the bot-module change (branch claude/loving-gauss-fvz23c-test-data-dir-bot, owner-reviewed) ──────────────────
# the child also reports its own view of /data: the production rule is judged by the interpreter that resolved it
# (a parent that simulates a machine without a volume does not change what the child sees)
_RESOLVE = ("import os; os.makedirs = lambda *a, **k: None; import storage_config as s; import system_config as c; "
            "print(s.DATA_DIR); print(s.CACHE_DIR); print(c.DATA_DIR); print(os.path.isdir('/data'))")


def _resolve(env):
    return subprocess.run([sys.executable, "-c", _RESOLVE], cwd=HERE, env=env, capture_output=True, text=True,
                          check=True)


def test_production_resolution_is_unchanged_without_the_test_variable():
    env = {k: v for k, v in os.environ.items() if k != "VOLTRADE_TEST_DATA_DIR"}
    data_dir, cache_dir, cfg_dir, has_data = _resolve(env).stdout.split()
    assert data_dir == cfg_dir == ("/data/voltrade" if has_data == "True" else "/tmp")
    assert cache_dir == "/tmp/voltrade_alt_cache"


def test_on_the_server_the_test_variable_is_ignored_and_said_loudly():
    env = dict(os.environ, VOLTRADE_TEST_DATA_DIR="/tmp/should-never-be-used", RAILWAY_ENVIRONMENT="production")
    out = _resolve(env)
    data_dir, cache_dir, cfg_dir, has_data = out.stdout.split()
    assert data_dir == cfg_dir == ("/data/voltrade" if has_data == "True" else "/tmp")
    assert cache_dir == "/tmp/voltrade_alt_cache"
    assert "[storage_config] VOLTRADE_TEST_DATA_DIR is set on the server" in out.stderr
    assert "[system_config] VOLTRADE_TEST_DATA_DIR is set on the server" in out.stderr


def test_a_python_process_a_test_starts_inherits_the_throwaway_directory():
    # what a node test's `python3 -c` child does: no conftest.py, the variable from its parent
    data_dir, cache_dir, cfg_dir, _has_data = _resolve(dict(os.environ)).stdout.split()
    d = os.environ["VOLTRADE_TEST_DATA_DIR"]
    assert data_dir == cfg_dir == d and cache_dir.startswith(d)
