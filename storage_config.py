"""
VolTradeAI Storage Configuration
Persistent data goes to DATA_DIR (Railway volume mount).
Temporary cache goes to CACHE_DIR (/tmp).
"""
import os

# Persistent data survives deploys (Railway volume at /data)
# Falls back to /tmp if /data doesn't exist (local dev)
#
# TESTS (2026-12-09, OWNER-REVIEWED CHANGE): VOLTRADE_TEST_DATA_DIR, set only by
# the test harnesses (conftest.py, scripts/testDataDir.mjs), puts every path below
# in a throwaway directory, so a python process a test starts never reads or writes
# the machine's real state. ON THE SERVER IT IS IGNORED: Railway sets RAILWAY_*
# variables in every deployed container (the marker bot_engine.py's survival-mode
# comment already uses), and there this module keeps the volume and says so on
# stderr, so the bot can never read an empty temp directory as its kill-switch or
# drawdown state.
def _on_server():
    return any(k.startswith("RAILWAY_") for k in os.environ)


_TEST_DATA_DIR = os.environ.get("VOLTRADE_TEST_DATA_DIR")
if _TEST_DATA_DIR and _on_server():
    import sys as _sys
    print("[storage_config] VOLTRADE_TEST_DATA_DIR is set on the server (RAILWAY_* present): IGNORED, "
          "the volume is used", file=_sys.stderr, flush=True)
    _TEST_DATA_DIR = None

if _TEST_DATA_DIR:
    DATA_DIR = _TEST_DATA_DIR
elif os.path.isdir("/data"):
    DATA_DIR = "/data/voltrade"
else:
    DATA_DIR = "/tmp"

os.makedirs(DATA_DIR, exist_ok=True)

# Temporary cache (fine to lose on redeploy)
CACHE_DIR = os.path.join(_TEST_DATA_DIR, "alt_cache") if _TEST_DATA_DIR else "/tmp/voltrade_alt_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# Persistent file paths (survive deploys)
ML_MODEL_PATH = os.path.join(DATA_DIR, "voltrade_ml_v2.pkl")   # v1.0.26: points to ml_model_v2 (was voltrade_ml_model.pkl)
TRADE_FEEDBACK_PATH = os.path.join(DATA_DIR, "voltrade_trade_feedback.json")
# REGIME ENGINE 2026-10-28 (docs/regime/FINDINGS.md step 2): latest state + append-only daily history
REGIME_STATE_PATH = os.path.join(DATA_DIR, "voltrade_regime_state.json")
REGIME_HISTORY_PATH = os.path.join(DATA_DIR, "voltrade_regime_history.jsonl")
REGIME_SIZING_PATH = os.path.join(DATA_DIR, "voltrade_regime_sizing.json")   # step 6: daily sizing-multiplier counters (regime_engine.flush_sizing_counts)
# 2026-10-28 live flip: append-only legacy-vs-engine counterfactual rows, one per decision (regime_engine.log_counterfactual; rotated to .1 above the size cap)
REGIME_COUNTERFACTUAL_PATH = os.path.join(DATA_DIR, "voltrade_regime_counterfactual.jsonl")
EVENT_MEMORY_PATH = os.path.join(DATA_DIR, "voltrade_event_memory.json")
EARNINGS_MEMORY_PATH = os.path.join(DATA_DIR, "voltrade_earnings_memory.json")
FILLS_PATH = os.path.join(DATA_DIR, "voltrade_fills.json")
# 2026-11-06 position management (position_mgmt.py + server/positionMgmt.ts): append-only
# JSONL of cash-reserve trims/blocks, drawdown-budget cuts and rotation decisions.
POSITION_MGMT_LOG_PATH = os.path.join(DATA_DIR, "voltrade_position_mgmt.jsonl")
# 2026-11-12 opening-window counterfactual (options_manager.py, measurement only):
# per ET day, every option exit a rule first fired on between 09:30 and 09:45 ET
# (the window that holds it), with the quote at that moment. Rewritten whole
# (write-then-rename), the last 30 days kept. Read back by the close paths (the
# fill-ledger row of the later order carries the record) and by the daily line
# (server/openingCounterfactual.ts). Not created here.
OPTION_OPENING_FIRST_FIRED_PATH = os.path.join(DATA_DIR, "voltrade_option_opening_first_fired.json")
WEIGHTS_PATH = os.path.join(DATA_DIR, "voltrade_weights.json")
HEALTH_LOG_PATH = os.path.join(DATA_DIR, "voltrade_health_log.json")
BLEND_TRACKER_PATH = os.path.join(DATA_DIR, "voltrade_blend_tracker.json")
INSIDER_CACHE_PATH = os.path.join(DATA_DIR, "voltrade_insider_cache.json")
COT_ARCHIVE_PATH = os.path.join(DATA_DIR, "voltrade_cot_archive.json")
COT_CHECKPOINT_PATH = os.path.join(DATA_DIR, "voltrade_cot_checkpoint.json")
FORM4_BULK_DIR = os.path.join(DATA_DIR, "form4_bulk")
os.makedirs(FORM4_BULK_DIR, exist_ok=True)
FORM4_BULK_CHECKPOINT_PATH = os.path.join(DATA_DIR, "voltrade_form4_bulk_checkpoint.json")
# 2026-10-28 price panel (server/pricePanel.ts writes it nightly; Python readers
# load <PRICE_PANEL_DIR>/current.json -> <build_id>/bars/*.jsonl.gz). Not created here.
PRICE_PANEL_DIR = os.path.join(DATA_DIR, "price_panel")
# 2026-10-29 long-term walk-forward of the stock score's price inputs over that
# panel (walkforward.py, weekly via server/walkforward.ts): latest.json (last
# success, read by the Brain page) + last_run.json (every run). Not created here.
WALKFORWARD_DIR = os.path.join(DATA_DIR, "walkforward")
# 2026-11-06 the pre-registered event-reaction study re-run on that panel
# (event_reaction_panel.py, Saturdays via server/eventStudy.ts): latest.json
# (last success, aggregate tables only) + last_run.json. Its SEC cache lives in
# the container tmp dir, never here. Not created here.
EVENT_STUDY_DIR = os.path.join(DATA_DIR, "event_study")

# Weekly forecast screen (forecast.py, 2026-10-27, SHADOW): append-only JSONL
# — the calls (+ one batch line per week) and, separately, their scores.
FORECASTS_PATH = os.path.join(DATA_DIR, "voltrade_forecasts.jsonl")
FORECAST_SCORES_PATH = os.path.join(DATA_DIR, "voltrade_forecast_scores.jsonl")
# The daily horizon (Part C, 2026-11-04) shares both files (horizon="daily");
# its display-only live band is one overwritten JSON — a cache, never a record.
FORECAST_DAILY_LIVE_PATH = os.path.join(DATA_DIR, "voltrade_forecast_daily_live.json")

# Ticker dossier calibration ledger (dossier_ranges.py, 2026-10-29): append-only
# JSONL — every served range band (ticker x base date x horizon) and trade plan
# (ticker x serve date), first served wins; scores go to their own file.
DOSSIER_LEDGER_PATH = os.path.join(DATA_DIR, "voltrade_dossier_ledger.jsonl")
DOSSIER_SCORES_PATH = os.path.join(DATA_DIR, "voltrade_dossier_scores.jsonl")

# v2 ML model (clean 25-feature, self-learning)
ML_MODEL_V2_PATH = os.path.join(DATA_DIR, "voltrade_ml_v2.pkl")

# Edge P1 dealer-gamma short-premium filter (dealer_gamma.py, 2026-11-06): the
# filter's latest state (overwritten; read by the `gamma` diag probe) and an
# append-only JSONL of every skip / would-skip it logged (once per ET day per
# ticker, setup and action). Not created here.
DEALER_GAMMA_STATE_PATH = os.path.join(DATA_DIR, "voltrade_dealer_gamma_state.json")
DEALER_GAMMA_DECISIONS_PATH = os.path.join(DATA_DIR, "voltrade_dealer_gamma_decisions.jsonl")

# Options earnings close (options_manager.py, 2026-11-12): the ET day on which
# a one-shot `python3 -c` process (bot.ts's subprocess fallback) last ran the
# earnings backfill pass, so the next one that day does not repeat its row.
# One overwritten JSON, {"backfill_day": "YYYY-MM-DD"}; the daemon never reads
# or writes it. Not created here.
OPTIONS_EARNINGS_RUN_PATH = os.path.join(DATA_DIR, "voltrade_options_earnings_run.json")
