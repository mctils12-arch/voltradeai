# pytest collection config — makes the constitutional local gate
# (`python3 -m pytest -q`, CLAUDE.md promotion rule 1) runnable repo-wide.
#
# Two root-level files carry the test_ prefix but are STANDALONE SCRIPTS
# with their own runners, not pytest suites. Collecting them breaks the
# entire gate (KNOWN BROKEN #6, resolved 2026-07-04):
#
# - test_auto_discovery.py: executes its whole discovery protocol at
#   import and ends with sys.exit() -> pytest INTERNALERROR that kills
#   collection for every other file. Run it directly:
#   `python3 test_auto_discovery.py`.
# - test_full_system.py: defines a module-level helper `def test(phase,
#   name, fn)` that pytest collects as a test and then fails to resolve
#   `phase` as a fixture. Run it directly: `python3 test_full_system.py`.
#
# Excluding them here removes NO assertions from the gate — neither file
# can execute under pytest at all; both remain runnable as scripts.
# test_collection_health.py is the regression guard that keeps future
# collection breakers out of the gate.
collect_ignore = [
    "test_auto_discovery.py",
    "test_full_system.py",
]

import os
import atexit
import shutil
import tempfile

# A TEST NEVER TOUCHES THE MACHINE'S REAL STATE (2026-12-09). Measured on main
# faee40d with DATA_DIR unset: 34 test files wrote under /data/voltrade (the kill
# switch, the drawdown peak, the option fill ledger, the health log...) because
# storage_config.py and system_config.py pick /data/voltrade whenever /data
# exists, and modules that read DATA_DIR from the environment fall back to the
# same. The per-module fixtures below each closed one such path; this closes the
# class WITHOUT editing the bot's modules: this file imports storage_config and
# system_config itself, first, and repoints their path values at a throwaway
# directory before pytest collects (imports) any test module.
#
# WHY HERE AND NOT IN A FIXTURE: both modules compute every path once, at import,
# and test modules import them (directly, by `from storage_config import X`, or
# through bot_engine & co.) while pytest COLLECTS them, before any fixture runs.
# This file is imported before any test module, so a module that imports a name
# afterwards gets the repointed value. The session fixture below asserts they
# still point there. A run that sets VOLTRADE_TEST_DATA_DIR itself keeps it.
if not os.environ.get("VOLTRADE_TEST_DATA_DIR"):
    _TEST_DATA_DIR = tempfile.mkdtemp(prefix="voltrade-test-data-py-")
    os.environ["VOLTRADE_TEST_DATA_DIR"] = _TEST_DATA_DIR
    atexit.register(shutil.rmtree, _TEST_DATA_DIR, True)
if not os.environ.get("DATA_DIR"):
    # modules that read DATA_DIR from the environment at call time (dtcc_trs_panel_job, lazy_prices_*, ...)
    os.environ["DATA_DIR"] = os.environ["VOLTRADE_TEST_DATA_DIR"]

import storage_config as _storage_config  # noqa: E402  (first import of the bot's path table)
import system_config as _system_config  # noqa: E402

# storage_config: every UPPER-case string that is DATA_DIR itself, under it, or the /tmp alt cache. All are
# computed at import (the module has no functions); none is read lazily from DATA_DIR. Listed by value, not by a
# hand-kept list, so a path added to storage_config later is covered too.
_SESSION_DIR = os.environ["VOLTRADE_TEST_DATA_DIR"]
# storage_config's own production rule, not the module's value: once storage_config honours VOLTRADE_TEST_DATA_DIR
# itself (the owner-reviewed bot-module change), its values are already in the session's directory and its DATA_DIR
# no longer says where the machine's real state is.
_REAL_DATA_DIR = "/data/voltrade" if os.path.isdir("/data") else "/tmp"
_REAL_ROOTS = (_REAL_DATA_DIR, "/tmp/voltrade_alt_cache")
_MODULE_HONOURS_VARIABLE = _storage_config.DATA_DIR == _SESSION_DIR


def _production_value(value):
    """What a storage_config value is on this machine in production (without VOLTRADE_TEST_DATA_DIR)."""
    if not _MODULE_HONOURS_VARIABLE:
        return value
    alt = os.path.join(_SESSION_DIR, "alt_cache")
    if value == alt or value.startswith(alt + "/"):
        return "/tmp/voltrade_alt_cache" + value[len(alt):]
    if value == _SESSION_DIR or value.startswith(_SESSION_DIR + "/"):
        return _REAL_DATA_DIR.rstrip("/") + value[len(_SESSION_DIR):]
    return value


def _rebased(value):
    d = os.environ["VOLTRADE_TEST_DATA_DIR"]
    if value == d or value.startswith(d.rstrip("/") + "/"):
        return value  # already in the session's directory (storage_config honoured the variable itself)
    if value == _REAL_DATA_DIR or value.startswith(_REAL_DATA_DIR.rstrip("/") + "/"):
        return d + value[len(_REAL_DATA_DIR.rstrip("/")):]
    if value.startswith("/tmp/voltrade_alt_cache"):
        return os.path.join(d, "alt_cache") + value[len("/tmp/voltrade_alt_cache"):]
    return value


REPOINTED_STORAGE_NAMES = sorted(
    k for k, v in vars(_storage_config).items()
    if k.isupper() and isinstance(v, str) and _production_value(v).startswith(_REAL_ROOTS))
# what each name is in production on this machine: the one sure description of "the machine's real state"
ORIGINAL_STORAGE_VALUES = {k: _production_value(getattr(_storage_config, k)) for k in REPOINTED_STORAGE_NAMES}


def is_real_state(value, original, real_dir, session_dir):
    """Is `value` (a repointed name's current value) back on the machine's real state?

    Its original value always is. Anything else under the real data directory is too, but only where that directory
    can be told from a temp directory. Where /data does not exist (a CI runner) the real directory is /tmp itself,
    the parent of the session's directory and of every pytest tmp_path, so a prefix test would call another test's
    own temp path "real" (CI on #2048, 2026-12-09: dealer gamma's per-test decisions file). There only the original
    value and the fixed /tmp alt cache count."""
    if value == original:
        return True
    if value == session_dir or value.startswith(session_dir.rstrip("/") + "/"):
        return False
    if value.startswith("/tmp/voltrade_alt_cache"):
        return True
    real = real_dir.rstrip("/")
    real_is_an_ancestor_of_temp = session_dir.startswith(real + "/")
    return (not real_is_an_ancestor_of_temp) and (value == real or value.startswith(real + "/"))


def names_on_real_state():
    """The repointed storage_config names that are on real state right now ({} when none)."""
    d = os.environ["VOLTRADE_TEST_DATA_DIR"]
    return {k: getattr(_storage_config, k) for k in REPOINTED_STORAGE_NAMES
            if is_real_state(getattr(_storage_config, k), ORIGINAL_STORAGE_VALUES[k], _REAL_DATA_DIR, d)}


for _k in REPOINTED_STORAGE_NAMES:
    setattr(_storage_config, _k, _rebased(getattr(_storage_config, _k)))
os.makedirs(_storage_config.DATA_DIR, exist_ok=True)
os.makedirs(_storage_config.CACHE_DIR, exist_ok=True)

# system_config: DATA_DIR is read lazily by load_config_overrides() (config_overrides.json). The module already
# applied that file once at import, so `cfg` is rebuilt in place (same dict object, so every module holding it
# sees the change) from BASE_CONFIG and the overrides in the throwaway directory (none).
_system_config.DATA_DIR = os.environ["VOLTRADE_TEST_DATA_DIR"]
_system_config.cfg.clear()
_system_config.cfg.update(_system_config.BASE_CONFIG.copy())
_system_config.cfg.update(_system_config.load_config_overrides())

import pytest
from unittest.mock import MagicMock, patch

# Module-level caches that name a fixed /tmp path (not storage_config) and are
# read at call time: redirected for the session by _hermetic_tmp_caches below.
_TMP_CACHE_ATTRS = {
    "macro_data": ("CACHE_PATH", "voltrade_macro_cache.json"),
    "etf_analyzer": ("CACHE_DIR", "voltrade_etf_cache"),
    "etf_data_sources": ("CACHE_DIR", "voltrade_etf_cache"),
    "social_data": ("CACHE_DIR", "alt_cache"),
}


@pytest.fixture(scope="session", autouse=True)
def _hermetic_data_dir():
    """Every test sees the session's throwaway data directory (set at the top of
    this file, before collection) and never the machine's /data/voltrade."""
    import storage_config
    import system_config

    d = os.environ["VOLTRADE_TEST_DATA_DIR"]
    assert storage_config.DATA_DIR == d and system_config.DATA_DIR == d, (storage_config.DATA_DIR, system_config.DATA_DIR)
    yield d
    # at session end: nothing put a repointed name back on a real root
    back = names_on_real_state()
    assert not back and system_config.DATA_DIR == d, f"a test put the real directory back: {back} {system_config.DATA_DIR}"


@pytest.fixture(scope="session", autouse=True)
def _hermetic_tmp_caches():
    """The four modules that keep a cache at a fixed /tmp path get one in the
    session's data directory instead (they read the attribute at call time).
    A module not yet imported is imported first, so the redirect holds for
    tests that import it later."""
    import contextlib
    import importlib

    d = os.environ["VOLTRADE_TEST_DATA_DIR"]
    # a `with` stack, not `.start()`, for the same patch.stopall() reason as the fixtures below
    with contextlib.ExitStack() as stack:
        for mod_name, (attr, leaf) in _TMP_CACHE_ATTRS.items():
            mod = importlib.import_module(mod_name)  # a module that fails to import fails the run, loudly
            stack.enter_context(patch.object(mod, attr, os.path.join(d, leaf)))
        yield


def _empty_yf_ticker(*_a, **_kw):
    fake = MagicMock()
    fake.history.return_value = MagicMock(empty=True)
    return fake


@pytest.fixture(scope="session", autouse=True)
def _hermetic_yfinance():
    """MASTER PROGRAM Q22: the gated suite is not hermetic — macro_data.py's
    get_macro_snapshot() calls yfinance live (^VIX, ^TNX, DX-Y.NYB) whenever
    its own 5-minute disk cache is cold, and every real call this session's
    diagnostic probe found reaches the network and fails there: 4 test files
    hit it WITHOUT mocking it themselves (test_deep_score_credit_spread_
    cache.py, test_gridvision_pod_run.py, test_tiered_strategy.py,
    test_voltrade_daemon.py — none import yfinance or patch it; they reach
    macro_data indirectly). All 1348 non-quarantined tests pass regardless,
    because every branch in macro_data.py already degrades to a documented
    default on a yfinance exception — so this fixture reproduces that exact
    same default-taking code path hermetically instead of via a live,
    always-failing network call. It changes reachability, not behavior.

    Session-scoped and a `with` context manager (not `.start()`), so a local
    test-level `patch("yfinance.Ticker", ...).start()` (e.g.
    test_macro_snapshot_spy_dedup.py) simply shadows this for its own
    duration; its `patch.stopall()` cleanup only unwinds patches started via
    `.start()` and cannot touch this one.
    """
    import yfinance as yf

    with patch.object(yf, "Ticker", side_effect=_empty_yf_ticker):
        yield


@pytest.fixture(scope="session", autouse=True)
def _hermetic_regime_files(tmp_path_factory):
    """2026-10-28 regime live flip: the regime flags now default ON, so any test
    that reaches a sizer / deep_score / Tier-1 reads the engine's persisted
    state and appends counterfactual rows. Point the four regime files at a
    session temp dir (same file names) so the suite never reads a state left in
    the real DATA_DIR by a CLI run and never appends to the real counterfactual
    log. Tests that need their own paths still patch regime_engine._paths or
    pass `path=` (they shadow this). A `with` stack, not `.start()`, for the
    same patch.stopall() reason as above. Changes reachability, not behavior."""
    import contextlib
    import os
    import storage_config

    d = str(tmp_path_factory.mktemp("regime_files"))
    names = {
        "REGIME_STATE_PATH": "voltrade_regime_state.json",
        "REGIME_HISTORY_PATH": "voltrade_regime_history.jsonl",
        "REGIME_SIZING_PATH": "voltrade_regime_sizing.json",
        "REGIME_COUNTERFACTUAL_PATH": "voltrade_regime_counterfactual.jsonl",
    }
    with contextlib.ExitStack() as stack:
        for attr, fname in names.items():
            stack.enter_context(patch.object(storage_config, attr, os.path.join(d, fname)))
        yield


@pytest.fixture(scope="session", autouse=True)
def _hermetic_decision_journal(tmp_path_factory):
    """2026-11-06 DECISION JOURNAL (decision_journal.py): scan_market's gates,
    the tier engine, options_manager and the floor append decision rows. Point
    the journal at a session temp dir so the suite never appends to the real
    DATA_DIR's voltrade_decisions.jsonl. Tests of the journal patch DATA_DIR
    themselves (they shadow this). Changes reachability, not behavior."""
    import decision_journal

    with patch.object(decision_journal, "DATA_DIR", str(tmp_path_factory.mktemp("decision_journal"))):
        yield


@pytest.fixture(scope="session", autouse=True)
def _hermetic_earnings_history(tmp_path_factory):
    """2026-11-06 EARNINGS HISTORY (earnings_history.py): every deep_score now
    reads the Tier-3 earnings cache and, on a miss, adds the name to a
    want-list, both under DATA_DIR. Point them at a session temp dir (no cache
    there: every candidate reads "not_cached", what a fresh CI runner sees) so
    the suite never reads a cache a CLI run left in the real DATA_DIR and never
    writes the real want-list. Tests of the module patch DATA_DIR themselves
    (they shadow this). Changes reachability, not behavior."""
    import earnings_history

    with patch.object(earnings_history, "DATA_DIR", str(tmp_path_factory.mktemp("earnings_history"))):
        yield


@pytest.fixture(autouse=True)
def _hermetic_broker_clock():
    """BROKER CLOCK ORDER GATE 2026-11-05 (broker_clock.py): every order POST
    now first asks Alpaca's clock whether the market is open. By default the
    suite has NO clock reading — the gate's "clock unknown" branch, which
    allows the order — so every existing test sees exactly the order path it
    saw before, makes no extra requests.get call (call counts unchanged) and
    never reaches the network. The cache is cold before and after every test,
    so no reading (above all a "closed" one) leaks between tests. Tests of the
    gate patch broker_clock._fetch_clock_body themselves, which shadows this.
    Function-scoped: the reset must run per test. Changes reachability, not
    behavior."""
    import broker_clock

    broker_clock.reset_cache()
    with patch.object(broker_clock, "_fetch_clock_body", return_value=None):
        yield
    broker_clock.reset_cache()


# The ordinary trading day every test sees as "today" through market_calendar
# (a Wednesday in a five-session week: no holiday, no half day, no long weekend
# after it). test_market_calendar_hermetic.py asserts each of those.
MARKET_CALENDAR_TEST_TODAY = (2026, 10, 14)


@pytest.fixture(autouse=True)
def _hermetic_market_calendar():
    """MARKET CALENDAR "TODAY" 2026-11-27: every market_calendar function
    defaults its day to date.today(), and options_scanner.get_options_trades()
    returns [] on a half day or before a long weekend. A test that calls it
    without naming the day therefore failed on those days and passed on every
    other: test_options_v134_fixes.py was patched for it test by test, and on
    2026-11-27 (the half day after Thanksgiving, by the CI runner's UTC date)
    test_mleg_resting_visible.py, written 2026-11-06, turned every PR's
    required suite red. By default the module's `date.today()` is now one fixed
    ordinary trading day. Only the default moves: a day passed in is used as
    given, the holiday tables are untouched, and market_calendar.py (a frozen
    file) is not edited. A test that needs another "today" patches
    market_calendar.date or should_skip_new_options itself, which shadows this.
    Changes reachability, not behavior."""
    import market_calendar

    real_date = market_calendar.date
    if getattr(real_date, "_pinned_for_tests", False):  # nested use: already pinned
        yield
        return

    class _PinnedDate(real_date):
        _pinned_for_tests = True

        @classmethod
        def today(cls):
            return real_date(*MARKET_CALENDAR_TEST_TODAY)

    with patch.object(market_calendar, "date", _PinnedDate):
        yield


@pytest.fixture(autouse=True)
def _hermetic_kill_latch(tmp_path_factory):
    """KILL LATCH 2026-11-12 (kill_latch.py, KNOWN BROKEN #51): every opening
    order path reads Node's kill-switch file from DATA_DIR and /tmp. The suite
    must never read the MACHINE's file — scripts/deploy_gate_smoke.mjs writes a
    LATCHED one there while it runs, and a local bot leaves its own — or every
    test that expects a buy fails for a reason outside the test. By default the
    reader looks in an empty directory: "not latched", the order path every
    existing test saw before. Tests of the latch patch kill_latch.DATA_DIR /
    FALLBACK_DIR themselves (test_kill_latch.py LatchDirs), which shadows
    this. Function-scoped. Changes reachability, not behavior."""
    import kill_latch

    empty = str(tmp_path_factory.getbasetemp() / "no_kill_latch")
    os.makedirs(empty, exist_ok=True)
    with patch.object(kill_latch, "DATA_DIR", empty), patch.object(kill_latch, "FALLBACK_DIR", empty):
        yield


@pytest.fixture(scope="session")
def _dealer_gamma_dir(tmp_path_factory):
    return str(tmp_path_factory.mktemp("dealer_gamma"))


@pytest.fixture(autouse=True)
def _hermetic_dealer_gamma(_dealer_gamma_dir):
    """EDGE P1 DEALER GAMMA 2026-11-06 (dealer_gamma.py): Tier 1 and the options
    scanner now read the server's squeeze_gex summary through
    dealer_gamma.get_state(). Point that read at an EMPTY data dir (the filter's
    inactive "no rows" branch, exactly what a fresh CI runner sees) and its two
    files at a session temp dir, and clear its per-process caches around every
    test — so no test sees a summary a local server wrote under /tmp, and none
    appends to the real decision log. Tests of the filter patch dealer_gamma
    themselves (they shadow this). Changes reachability, not behavior."""
    import os
    import dealer_gamma
    import storage_config

    dealer_gamma._reset_for_tests()
    with patch.object(dealer_gamma, "_data_dir", return_value=os.path.join(_dealer_gamma_dir, "data")), \
         patch.object(storage_config, "DEALER_GAMMA_STATE_PATH", os.path.join(_dealer_gamma_dir, "state.json")), \
         patch.object(storage_config, "DEALER_GAMMA_DECISIONS_PATH", os.path.join(_dealer_gamma_dir, "decisions.jsonl")):
        yield
    dealer_gamma._reset_for_tests()


@pytest.fixture(scope="session", autouse=True)
def _hermetic_tax_files(tmp_path_factory):
    """2026-11-06 tax filter (tax_filter.py): option contract selection, the
    scan's entry gates and the harvest review now write decision rows (and read
    harvest / realized-gains files) under DATA_DIR. Point tax_filter's data dir
    at a session temp dir so no test appends to the real decision log or reads
    a harvest window left there by a CLI run. Tests that need their own dir
    patch tax_filter._data_dir themselves (they shadow this). A `with`, not
    `.start()`, for the same patch.stopall() reason as above. Changes
    reachability, not behavior."""
    import tax_filter

    d = str(tmp_path_factory.mktemp("tax_files"))
    with patch.object(tax_filter, "_data_dir", lambda: d):
        yield
