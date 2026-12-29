"""
alpaca_feed.py — central Alpaca market-data FEED selection with
entitlement fallback ([REPAIR 2026-07-06]).

WHY THIS EXISTS: on 2026-07-06 every market-data request with feed=sip
began returning HTTP 403 (SIP entitlement rejected; the trading API and
/v2/account stayed fine). 44 call sites across the stack hardcoded
feed=sip, so the Tier2 scan — and everything else touching the data
plane — went blind at the open while /api/health read "active"
(surfaced by the v1.0.148 scanner check; named by /api/diag/scanner).

DESIGN: one probe, one switch, zero per-site error wiring.
  - data_feed() returns the feed every call site should use.
  - First use (and every PROBE_TTL_S thereafter) probes a single
    1-symbol snapshot with feed=sip. 403 => the process downgrades to
    "delayed_sip": the FULL consolidated tape at a 15-minute delay,
    free on every account tier. Anything else (200, timeouts, 5xx)
    keeps/restores "sip" — only an explicit entitlement rejection
    downgrades, and a restored subscription upgrades back automatically
    at the next probe.
  - HONESTY: delayed_sip preserves consolidated VOLUME semantics — the
    dollar-volume floors and change-% math stay correct, just 15 min
    stale. feed=iex was deliberately REJECTED as the fallback: IEX-only
    prints undercount volume ~30-50x and would silently poison every
    volume filter (measurement integrity beats freshness). Candidate
    DISCOVERY tolerates 15-min staleness; executions price off live
    quotes via the trading API as before.
  - ALPACA_DATA_FEED env forces a feed and disables probing (tests,
    emergencies).
  - The downgrade is logged loudly ONCE per switch; scan results carry
    data_feed so the audit trail shows which tape produced them.

Pure-ish module: stdlib + requests only; no imports from trading code.
"""
import os
import sys
import time
import threading

PROBE_TTL_S = 600  # re-probe at most every 10 minutes
_DELAYED = "delayed_sip"
_PREFERRED = "sip"
# The consolidated tape for bars that are FINISHED (their window ends at least
# 15 minutes ago), which every plan serves on the bars endpoint: the price panel
# reads it nightly. For measuring only (forecast.py scores). Unlike bars_feed()
# it never turns into "iex": a caller that is refused waits, it does not score
# on one exchange's last trade. Not for a live price.
FINISHED_BARS_FEED = _PREFERRED

_lock = threading.Lock()
_state = {"feed": _PREFERRED, "probed_at": 0.0, "downgraded_since": None}

_OPTIONS_DELAYED = "indicative"
_OPTIONS_PREFERRED = "opra"

_options_lock = threading.Lock()
_options_state = {"feed": _OPTIONS_PREFERRED, "probed_at": 0.0, "downgraded_since": None}


def _default_probe(timeout: float = 6.0) -> int:
    """One tiny snapshots request with feed=sip; returns the HTTP status
    (0 on transport error — treated as inconclusive, never a downgrade)."""
    try:
        import requests
        r = requests.get(
            "https://data.alpaca.markets/v2/stocks/snapshots",
            params={"symbols": "SPY", "feed": _PREFERRED},
            headers={
                "APCA-API-KEY-ID": os.environ.get("ALPACA_KEY", ""),
                "APCA-API-SECRET-KEY": os.environ.get("ALPACA_SECRET", ""),
            },
            timeout=timeout,
        )
        return r.status_code
    except Exception:
        return 0


def data_feed(now: float | None = None, probe=None) -> str:
    """The Alpaca data feed every call site should request. Cached;
    probes the SIP entitlement at most every PROBE_TTL_S. `probe` is
    injectable for tests (callable -> HTTP status int)."""
    forced = os.environ.get("ALPACA_DATA_FEED", "").strip()
    if forced:
        return forced
    t = now if now is not None else time.time()
    with _lock:
        if t - _state["probed_at"] < PROBE_TTL_S:
            return _state["feed"]
        _state["probed_at"] = t
    status = (probe or _default_probe)()
    with _lock:
        if status == 403 and _state["feed"] != _DELAYED:
            _state["feed"] = _DELAYED
            _state["downgraded_since"] = t
            # REPAIR 2026-07-07: this module is imported by one-shot
            # subprocesses whose ENTIRE stdout is JSON.parse'd by the caller
            # (ml_retrain_safe.py -> bot.ts tier3Strategic; manipulation_detect
            # scan). A fresh subprocess always starts with probed_at=0.0, so
            # while SIP stays 403 this branch fires on literally every
            # invocation, and a stdout print here breaks that JSON.parse every
            # time (confirmed live: TIER3-ML-ERROR "Unexpected token 'F',
            # \"[FEED] SIP \"... is not valid JSON" on 3/3 hourly retrains).
            # stderr is diagnostic output, not a caller-consumed contract —
            # Railway still captures it in logs — so log there instead.
            print(f"[FEED] SIP entitlement rejected (HTTP 403) — downgrading to "
                  f"{_DELAYED} (full consolidated tape, 15-min delay). Restore the "
                  f"Alpaca data subscription to return to real-time automatically.",
                  file=sys.stderr, flush=True)
        elif status == 200 and _state["feed"] != _PREFERRED:
            _state["feed"] = _PREFERRED
            _state["downgraded_since"] = None
            print("[FEED] SIP entitlement restored — back to real-time sip.",
                  file=sys.stderr, flush=True)
        # 0 / 5xx / 429: inconclusive — keep the current feed
        return _state["feed"]


def bars_feed() -> str:
    """The feed every /v2/stocks/bars (historical, single- or multi-symbol)
    call site should request. [REPAIR 2026-07-18]: live production evidence
    (TIER3-ML-ERROR, recurring every retrain cycle since ~2026-07-17T19:00Z)
    showed Alpaca's bars endpoint rejecting the resolved feed outright —
    HTTP 400 {"message":"invalid feed: delayed_sip"} — while the SAME
    account, in the SAME downgraded state, succeeds on every snapshot/quote/
    trade call using data_feed()'s identical "delayed_sip" value (Tier2
    scans keep completing normally). "delayed_sip" is Alpaca's real-time-tape
    delay concept (give me the consolidated tape 15 minutes stale) — it does
    not apply to already-historical daily bars, so the bars endpoint's own
    feed enum doesn't include it; requesting it there isn't an entitlement
    question (403), it's a bad request (400) regardless of subscription.
    "iex" is the free, always-accepted value for bars specifically (already
    used successfully for this exact endpoint by alphadesk/alphadesk/
    market.py). data_feed() itself is UNCHANGED — every snapshot/quote/trade
    call site keeps delayed_sip's superior consolidated-volume semantics
    (measurement integrity for the dollar-volume scan gate still matters
    there); this resolver only substitutes iex for the one feed value bars
    demonstrably rejects, and passes "sip"/any forced value straight through
    otherwise.
    """
    feed = data_feed()
    return "iex" if feed == _DELAYED else feed


def feed_status() -> dict:
    """For diagnostics/scan meta: current feed + downgrade info."""
    with _lock:
        return {
            "feed": os.environ.get("ALPACA_DATA_FEED", "").strip() or _state["feed"],
            "degraded": _state["feed"] == _DELAYED,
            "downgraded_since": _state["downgraded_since"],
        }


def _default_options_probe(timeout: float = 6.0) -> int:
    """One tiny options snapshot request for SPY (always listed, deep
    chain, never delisted) with feed=opra; returns the HTTP status (0 on
    transport error — inconclusive, never a downgrade)."""
    try:
        import requests
        r = requests.get(
            "https://data.alpaca.markets/v1beta1/options/snapshots/SPY",
            params={"feed": _OPTIONS_PREFERRED, "limit": 1},
            headers={
                "APCA-API-KEY-ID": os.environ.get("ALPACA_KEY", ""),
                "APCA-API-SECRET-KEY": os.environ.get("ALPACA_SECRET", ""),
            },
            timeout=timeout,
        )
        return r.status_code
    except Exception as e:
        # Narrowly logged, not silently swallowed (test_silent_except_ratchet.py
        # pins alpaca_feed.py at exactly 1 silent handler — _default_probe's
        # above; this one must stay out of that class). 0 is still returned
        # so the caller treats a transport failure as inconclusive.
        print(f"[FEED] options entitlement probe failed (inconclusive, no "
              f"downgrade): {e}", file=sys.stderr, flush=True)
        return 0


def options_feed(now: float | None = None, probe=None) -> str:
    """The Alpaca OPTIONS feed every options-chain call site should
    request. [REPAIR 2026-07-25]: KNOWN BROKEN #25's diagnosability fix
    (v1.0.481) surfaced the actual cause of options_execution.py's
    Tier1/2 CSP "no options contracts" failures — live audit trail
    (T2-FAIL, 2026-07-25T20:06:53Z) showed HTTP 403 "subscription does
    not permit querying OPRA data" for SPYM/UBER/HYG, the same
    entitlement-rejection shape as the 2026-07-06 SIP incident this
    module was built for (see the module docstring above). Mirrors
    data_feed()'s probe/cache/downgrade design exactly: "indicative" is
    Alpaca's free (no Algo Trader Plus needed) options quote feed,
    already used successfully elsewhere in this codebase for the same
    entitlement tier (options_scanner.py's HV/IV-rank estimator,
    bot_engine.py's ATM-IV lookup) — not a fabricated fallback. Only an
    explicit 403 downgrades; a restored subscription upgrades back
    automatically at the next probe (PROBE_TTL_S, shared with
    data_feed()). ALPACA_OPTIONS_FEED env forces a value and disables
    probing, same escape hatch shape as ALPACA_DATA_FEED. Scope: this
    resolver is currently wired into options_execution.py's
    _fetch_option_chain (the Tier1/2 CSP execution path KNOWN BROKEN #25
    diagnosed) only — options_scanner.py/options_manager.py/vol_surface.py
    still hardcode feed=opra and are each a separate follow-up PR per the
    one-logical-change rule (see open_questions.md KNOWN BROKEN #25).
    """
    forced = os.environ.get("ALPACA_OPTIONS_FEED", "").strip()
    if forced:
        return forced
    t = now if now is not None else time.time()
    with _options_lock:
        if t - _options_state["probed_at"] < PROBE_TTL_S:
            return _options_state["feed"]
        _options_state["probed_at"] = t
    status = (probe or _default_options_probe)()
    with _options_lock:
        if status == 403 and _options_state["feed"] != _OPTIONS_DELAYED:
            _options_state["feed"] = _OPTIONS_DELAYED
            _options_state["downgraded_since"] = t
            print(f"[FEED] OPRA entitlement rejected (HTTP 403) — downgrading "
                  f"options chain fetches to {_OPTIONS_DELAYED} (free delayed/"
                  f"computed options quotes). Restore the Algo Trader Plus "
                  f"options subscription to return to real-time automatically.",
                  file=sys.stderr, flush=True)
        elif status == 200 and _options_state["feed"] != _OPTIONS_PREFERRED:
            _options_state["feed"] = _OPTIONS_PREFERRED
            _options_state["downgraded_since"] = None
            print("[FEED] OPRA entitlement restored — back to real-time opra.",
                  file=sys.stderr, flush=True)
        # 0 / 5xx / 429: inconclusive — keep the current feed
        return _options_state["feed"]


def options_feed_status() -> dict:
    """For diagnostics/scan meta: current options feed + downgrade info."""
    with _options_lock:
        return {
            "feed": os.environ.get("ALPACA_OPTIONS_FEED", "").strip()
                    or _options_state["feed"],
            "degraded": _options_state["feed"] == _OPTIONS_DELAYED,
            "downgraded_since": _options_state["downgraded_since"],
        }


def _reset_for_tests() -> None:
    with _lock:
        _state["feed"] = _PREFERRED
        _state["probed_at"] = 0.0
        _state["downgraded_since"] = None
    with _options_lock:
        _options_state["feed"] = _OPTIONS_PREFERRED
        _options_state["probed_at"] = 0.0
        _options_state["downgraded_since"] = None
