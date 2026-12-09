#!/usr/bin/env python3
"""
VolTradeAI — System Configuration
===================================
Every parameter that was previously hardcoded is here as an adaptive variable.
Values change based on market regime (VXX ratio), time of day, and account size.

DESIGN PRINCIPLE: No magic numbers anywhere else in the codebase.
If you're tempted to hardcode a number, add it here with a comment explaining
what research or backtest result determined the value.

Usage:
    from system_config import cfg, get_adaptive_params
    params = get_adaptive_params(vxx_ratio=1.15, spy_trend="bull", time_of_day="open")
"""

import os
import json
import time
import math
from typing import Optional

# ── Paths ──────────────────────────────────────────────────────────────────────
# VOLTRADE_TEST_DATA_DIR (2026-12-09, OWNER-REVIEWED CHANGE) is set only by the test harnesses: a test then never
# reads or writes the volume's config_overrides.json. Ignored on the server (any RAILWAY_* variable), loudly, as in
# storage_config.py.
_TEST_DATA_DIR = os.environ.get("VOLTRADE_TEST_DATA_DIR")
if _TEST_DATA_DIR and any(k.startswith("RAILWAY_") for k in os.environ):
    import sys as _sys
    print("[system_config] VOLTRADE_TEST_DATA_DIR is set on the server (RAILWAY_* present): IGNORED, "
          "the volume is used", file=_sys.stderr, flush=True)
    _TEST_DATA_DIR = None
DATA_DIR = _TEST_DATA_DIR or ("/data/voltrade" if os.path.isdir("/data") else "/tmp")
os.makedirs(DATA_DIR, exist_ok=True)

# ── Base Configuration (research-backed defaults) ─────────────────────────────
# All values here are starting points. get_adaptive_params() returns regime-adjusted values.

BASE_CONFIG = {

    # ── TIMING ────────────────────────────────────────────────────────────────
    # Tier 1 (stop monitoring): every 30 seconds
    # Research: ATR stops need near-real-time. 45s was arbitrary — 30s is better.
    "TIER1_INTERVAL_MS": 30_000,

    # Tier 2 scan intervals by time of day (ms)
    # Research: Gao et al 2018 — 40% of daily volume in first 30min. Scan more aggressively.
    "TIER2_OPEN_MS":        60_000,   # 9:30-10:30 ET: every 60 seconds
    "TIER2_MIDMORNING_MS":  180_000,  # 10:30-12:00 ET: every 3 minutes
    "TIER2_MIDDAY_MS":      420_000,  # 12:00-14:00 ET: every 7 minutes
    "TIER2_POWER_HOUR_MS":  120_000,  # 14:00-16:00 ET: every 2 minutes (was 3min)
    "TIER2_AFTERHOURS_MS":  900_000,  # After close: every 15 minutes
    "TIER2_PREMARKET_MS":   300_000,  # Pre-market: every 5 minutes (was 10min)
    "TIER2_OVERNIGHT_MS":   1_800_000, # Overnight: every 30 minutes

    # Tier 3 strategic interval
    "TIER3_INTERVAL_MS": 3_600_000,  # 1 hour

    # ── STREAMING SIGNAL DETECTION ────────────────────────────────────────────
    # Volume spike threshold for real-time signal detection (Tier 0 WebSocket)
    # Research: Gervais et al 2001 — volume 2-3x average is statistically significant
    "STREAM_VOL_SPIKE_RATIO":  2.5,   # 2.5x average = signal
    "STREAM_BAR_CHANGE_PCT":   0.8,   # 0.8% move in a 1-min bar = directional
    "STREAM_MOMENTUM_PCT":     0.3,   # 5-bar trend confirmation
    "STREAM_COOLDOWN_MS":      600_000, # 10 minutes between signals per ticker

    # ── SIGNAL QUALITY ────────────────────────────────────────────────────────
    # v1.0.23: score=63 optimized (was 65). 324-combo backtest shows 63 adds
    # more true positives than false positives in bull/neutral regimes.
    # Bear/panic regimes use their own higher thresholds (75+) regardless.
    "MIN_SCORE":            63,    # Optimized: 63 (was 65)
    # COMPOSITE SCORE v2 2026-11-06 ([RULE-REVIEW], EXPLORATORY, kill date
    # 2027-02-05; human refocus spec section 7 "cut what does not work";
    # score_composite.py, evidence live on GET /api/bot/signals). The served
    # deep_score holds three terms at their neutral values — volume sub-score
    # 50, vol-premium bonus 0, relative-strength bonus 0: the 2017-2026
    # point-in-time walk-forward (513 weekly dates, ~2,060 names a week)
    # found each one's 5-day rank IC significantly negative after Bonferroni
    # (-0.015 / -0.017 / -0.020), the same sign at 20 days, top-10 picks
    # behind random entry. With ml_neutral the ML input of the blend is held
    # at 50 (the legacy "uncertain" value): no honest out-of-sample test of
    # these features shows skill (AUC 0.515 / 0.513) and the live v2 fit
    # trains on per-scan duplicates. Prior behaviour: the legacy composite,
    # still computed and logged as score_breakdown.composite_legacy.
    # Expected effect: hot names (volume surge, outperformance, vol premium)
    # lose up to ~20 points, so fewer clear MIN_SCORE; ranking among the
    # deep-scored few shifts to the remaining terms. ROLLBACK: enabled False
    # serves the legacy composite (v2 stays logged for comparison).
    "SCORE_COMPOSITE_V2": {
        "enabled": True,
        "neutralize": ["volume", "vol_premium", "rel_strength"],
        "ml_neutral": True,
        "since": "2026-11-06",
        "kill_date": "2027-02-05",
        # [RULE-REVIEW] 2026-11-06: the legacy-vs-v2 comparison (rollback trigger
        # 2, signal_attribution.composite_comparison) reads records from this ET
        # entry day on. The v2 training-honesty deploy (2026-11-11 evening;
        # queued for 11-06, it slipped with that night's ship queue) changed
        # the legacy arm's ML term (the honest model's near-constant view);
        # 2026-11-12 is the first session scored with the honest model.
        # Records before it (sessions 11-06..11-11) are counted, not
        # compared. score_composite.v2_config ignores this key (served score
        # unchanged).
        "comparison_since": "2026-11-12",
    },

    # ── STOCK QUALITY FILTERS ─────────────────────────────────────────────────
    # 3-year backtest: penny stocks (<$5) = 25% WR. Volume 500K = liquidity minimum.
    "MIN_PRICE":            5.0,   # Minimum stock price
    "MIN_VOLUME":           500_000,  # Minimum daily volume
    "OPEN_HOUR_MIN_VOLUME": 1_000_000, # First 30min: need even more volume
    # NOT a live trade-skip gate (KNOWN BROKEN #10, research/open_questions.md):
    # deep_score never hard-skips on this. bot_engine.py's _extreme_penalty
    # already soft-penalizes -15/-30 at >30%/>50% single-day moves instead.
    # This value is read live by shadow_portfolio.py's _change_pct_band_stats()
    # as the split point for its shadow-only win-rate diagnostic (KNOWN BROKEN
    # #10's evidence check, resolved 2026-08-17: taken-candidate max=29.9,
    # p99=29.12 over n=12,147 — the soft penalty already keeps takes well
    # under this threshold, so no hard gate is warranted). Kept live (not
    # deleted) because the diagnostic imports it; edit it and the diagnostic's
    # band split moves with it.
    "MAX_CHANGE_PCT":       35.0,
    "MAX_SPREAD_PCT":       0.5,   # Skip if bid-ask spread > 0.5% (execution risk)

    # ── POSITION SIZING (pro-level: quarter-Kelly) ───────────────────────────
    # Quarter-Kelly criterion determines optimal size. These are the hard limits.
    "MAX_POSITION_PCT":     0.08,  # Never more than 8% in one position (pro: tighter cap)
    "MIN_POSITION_PCT":     0.02,  # Never less than 2% (not worth friction)
    # MAX_TOTAL_EXPOSURE FIX 2026-05-18: 1.00 → 0.95 to leave 5% cushion for
    # the MIN_FREE_BP=0.10 target. Total deployment ceiling stays below buying
    # power. Stress regimes still reduce below this.
    "MAX_TOTAL_EXPOSURE":   0.95,  # 95% deployment ceiling (was 1.00)
    # EXPOSURE CAP vs THE FLOOR (2026-11-17, EXPLORATORY, kill date 2027-02-17;
    # human, 2026-11-17, on the cap question put to them on 11-16: "What best
    # for the bot figure that out").
    # Reason: the regime caps below (PANIC 0.30, BEAR 0.50, CAUTION 0.60) were
    # written when the floor itself shrank with the regime. Since 2026-11-05
    # the floor is the volatility-managed SPY/SSO sleeve with its own exposure
    # rule, and it alone is ~67% of equity, so in every regime but BULL/NEUTRAL
    # the tier engine's master switch read "invested 67.5% >= 50%" and refused
    # the whole engine on every scan (45 name-days of Tier-1 puts dropped
    # 10-29..11-17, none of them labelled yet), although the BEAR and NEUTRAL
    # notes below say the options engine keeps running there.
    # "exempt": the regime's haircut applies to the room ABOVE the floor only:
    #   cap = regime_cap + floor_share x (1 - regime_cap / MAX_TOTAL_EXPOSURE)
    # so the satellite room is (0.95 - floor) x regime_cap/0.95, then the
    # regime risk budget scales it as before. The total never exceeds
    # MAX_TOTAL_EXPOSURE (0.95): no margin is added. BULL/NEUTRAL: unchanged.
    # Prior value: "legacy" (the regime cap on the whole book). Expected
    # effect on 2026-11-17 (BEAR, floor 67.4%, budget 0.62): cap 50% -> 76.4%,
    # satellite room 0 -> about 9% of equity, before the cash reserve's own
    # bound. Rollback without a deploy: env VOLTRADE_EXPOSURE_CAP_FLOOR=legacy.
    "EXPOSURE_CAP_FLOOR_MODE": "exempt",   # "exempt" | "legacy"
    "MAX_TOTAL_CAPITAL_PCT": 0.95,  # Never deploy more than 95% of equity across all components
    "MAX_SECTOR_POSITIONS": 2,     # Max 2 from the same sector
    "MAX_POSITIONS":        6,     # Max total open STOCK positions (see below — do not reuse for options)
    # BUG FIX 2026-07-11: MAX_OPTIONS_POSITIONS is a SEPARATE cap from
    # MAX_POSITIONS. Regime blocks below zero out MAX_POSITIONS in
    # PANIC/BEAR/NEUTRAL to stop new STOCK longs (their own comments say so:
    # "Options engine takes over" / "Options engine continues running" /
    # "CSP/options trades still fire via the tier engine (separate code
    # path)"). tiered_strategy.py's tier1_csp_core() was reusing
    # caps["MAX_POSITIONS"] as its own slot cap, so it silently inherited
    # the 0 meant only for stock — CSP produced zero candidates in exactly
    # the three regimes it's supposed to be the active engine for. Live
    # evidence: zero options/CSP orders filled 2026-06-09 through
    # 2026-07-10 (~5 weeks) while 185 equity orders filled in the same
    # window. This key stays constant across ALL regimes (not zeroed in
    # PANIC/BEAR/NEUTRAL) so tier1_csp_core keeps its own cap independent of
    # the stock gate; tier1 already reduces per-position size in stress via
    # its own size_scalar logic. Value mirrors the MAX_POSITIONS default
    # (6) that tiered_strategy.py's own get_regime_caps() fallback already
    # assumed when this key didn't exist.
    "MAX_OPTIONS_POSITIONS": 6,    # Max total open OPTIONS (CSP) positions
    # 2026-11-23 [REPAIR] KNOWN BROKEN #18: seconds after a full scan starts
    # at which the options scanner's per-ticker stage starts no new ticker.
    # Reason: the daemon abandons run_full_scan at 300 s and the stage alone
    # ran about 200 s (4 of 23 scans returned nothing, 16:52-20:16Z). 240
    # leaves 60 s for what follows it (the tier engine's 45 s prefetch cap and
    # its 15 s shadow cap). Expected effect: no scan lost to the stage; on a
    # slow scan the smallest movers are not read (counted at
    # /api/diag/timings, phase options_stage_deadline). A resource bound, not
    # a trade rule. 0 or less turns it off.
    "SCAN_OPTIONS_STAGE_DEADLINE_SEC": 240.0,
    "MAX_OPTIONS_PCT":      0.08,  # Max 8% per options position (v1.0.34: was 10%)
    "OPTIONS_SCALE":        2.0,   # v1.0.23 optimized: 2x options sizing (was 1x)
    "KELLY_DIVISOR":        3.0,   # Third-Kelly: divide full Kelly by 3 — was 4.0 (quarter-Kelly)
    # EARNINGS CLOSE 2026-11-05 (human directive: "Existing short options into
    # earnings: add a rule that closes any already-open sold option before the
    # underlying's earnings (last session before the report, after 9:45 ET),
    # not just one that blocks new ones. Backfill a check against current
    # positions on deploy."). options_manager closes every open sold option (a
    # standalone short leg, or a whole strategy group with a short leg) on the
    # last regular session before its underlying reports, when the report
    # falls before the option's expiry. Prior behaviour: no such rule; only
    # entry gates refused NEW short premium into a report. Expected effect:
    # no sold option is held through a report by accident (deliberate
    # earnings structures: OPTIONS_EARNINGS_CLOSE_EXEMPT_SETUPS below).
    # Rollback: False stops the rule, its Finnhub lookups and its notices.
    "OPTIONS_EARNINGS_CLOSE_ENABLED": True,
    # EARNINGS CLOSE EXEMPTION 2026-11-05 (session scope decision on the
    # directive above: its concern is a sold option held into a report BY
    # ACCIDENT, the IREN CSP, and the standing directive is "as much on as
    # possible to see if it works"). A multi-leg group whose recorded setup is
    # listed here AND that is defined-risk (every sold contract covered by a
    # bought one of the same type on the same underlying: a condor or credit
    # spread with its wings) is NOT closed before its report. Setup 1
    # ("earnings_iv_crush") opens such condors 0-7 days before a report FOR
    # the report; closing one first would only pay the spread twice. A lone
    # short leg, an uncovered sold leg, and every other setup or strategy are
    # never exempt. () makes the rule literal: any sold option is closed.
    "OPTIONS_EARNINGS_CLOSE_EXEMPT_SETUPS": ("earnings_iv_crush",),
    # BOUGHT-OPTION PROFIT TAKING 2026-11-06 (human refocus spec §5: "hard
    # profit-taking rules (take gains when up)"; research/open_questions.md
    # "RULE-REVIEW CANDIDATE 2026-11-02 — bought options have no profit-taking
    # exit", candidate (a)). options_manager, for a bought option run as a
    # standalone leg and for a debit strategy group (judged on its combined
    # value against the net debit):
    #   scale-out: at +scale_out_gain (1.00: the mark at twice the premium
    #     paid) sell floor(qty x scale_out_fraction) contracts (half); a lot of
    #     1 cannot be halved, the trail manages it whole;
    #   trail: once the peak mark has been +trail_arm_gain (0.50), sell the
    #     rest when the mark is trail_giveback (0.35) below that peak.
    # The mark is the quote mid, read in regular hours after 09:45 ET from a
    # two-sided quote no wider than peak_max_spread of the mid. A scale-out
    # order still working after scale_out_work_seconds is canceled and the
    # rule re-armed. The 21-DTE exit, the -50% stop and the 5-DTE close are
    # unchanged. Prior behaviour: no profit-taking rule for a bought option.
    # The published evidence does not support premium targets (2026-11-05
    # update: prior 20%); the human decided to run it ON so its results can be
    # judged: trade_feedback exit_reason bought_scale_out / bought_trail_stop,
    # one line per event in voltrade_options_profit_taking_log.jsonl.
    # Rollback: "enabled": False.
    "OPTIONS_PROFIT_TAKING": {"enabled": True, "scale_out_gain": 1.00, "scale_out_fraction": 0.5,
                              "trail_arm_gain": 0.50, "trail_giveback": 0.35,
                              "peak_max_spread": 0.50, "scale_out_work_seconds": 600},
    # FAIR VALUE BEFORE PAYING 2026-11-06 (human refocus spec §5: "estimate
    # fair value before paying, do not overpay on IV"; option_fair_value.py).
    # select_contract judges every entry before it is returned to its caller:
    # fair vol = rv_short_weight x RV20 + (1 - rv_short_weight) x RV60 (the
    # underlying's realized vol, an estimate, not a smile model). A bought leg
    # whose IV is more than max_buy_premium over fair, or a sold leg whose IV
    # is under min_sell_ratio x fair, is refused in "enforce" mode (logged only
    # in "flag"; "off" skips the check). Judged legs: a single leg; a debit
    # structure's bought legs; a credit structure's sold legs (wings and
    # financing legs are not judged). No realized-vol history or no IV and no
    # quote: allowed and logged "unpriced". Prior behaviour: no fair-value
    # check (the limit was the mid walked 30% toward the natural side).
    # Every verdict: one line in voltrade_options_fair_value_log.jsonl.
    # Rollback: "mode": "flag" (record only) or "off".
    "OPTIONS_FAIR_VALUE": {"mode": "enforce", "max_buy_premium": 0.25, "min_sell_ratio": 1.00, "rv_short_weight": 0.5},

    # ── PASSIVE SPY FLOOR (v1.0.29) ────────────────────────────────────
    # Problem: in calm bull years (2017, 2019, 2023) momentum signals don't work.
    # The bot sat in cash while SPY gained 20-30%. Quiet markets = noise, not signal.
    # Fix: hold a passive SPY allocation in calm regimes to capture the market drift.
    # This is standard "beta + alpha" — passive floor + active overlay.
    #
    # 10-year backtest (8-config sweep):
    #   QQQ floor + VRP30/Sector25 = best: 18.7% CAGR vs SPY 12.3% (beats by +6.4%)
    #   QQQ outperforms SPY by ~5.6%/yr — captures tech/growth outperformance
    #   $100K → $578K in 10yr (SPY: $327K). Beats SPY in 7/11 years.
    #   2017: -27.7% → +20.2% | 2019: -32.5% → +49.1% | 2023: -46.7% → +52.4%
    "FLOOR_TICKER":         "QQQ", # Kept for legacy callers; see FLOOR_BASKET below
    # AUDIT NOTE 2026-05-18: I initially considered reducing this to 35% to
    # "open room for active alpha", but the backtest data (backtest_10yr_results.json)
    # shows the active system's best config (NEW_CSP_ONLY) returned only 5.68% CAGR
    # over the 10-year backtest period — well below SPY's 13.97% CAGR. So reducing
    # the floor would REDUCE total returns, not increase them, given current measured
    # edges. The 70% floor stays. To beat SPY meaningfully, the user needs to find
    # NEW alpha sources (per the user's own note: "need to find logic that beats this
    # significantly before porting"). Floor sizing is downstream of that work.
    "SPY_FLOOR_BULL":       0.70,  # 70% passive floor in BULL
    "SPY_FLOOR_NEUTRAL":    0.90,  # 90% passive floor in NEUTRAL (signals = noise)
    "SPY_FLOOR_CAUTION":    0.35,  # 35% passive floor in CAUTION
    "SPY_FLOOR_BEAR":       0.00,  # 0% in BEAR (defensive floor takes over)
    "SPY_FLOOR_PANIC":      0.00,  # 0% in PANIC (all defensive)

    # ── FLOOR BASKET 2026-04-22 ─────────────────────────────────────────
    # Multi-ETF floor replaces single QQQ exposure. Preserves user's
    # tech-dominance thesis (50% QQQ + 15% SMH = 65% tech exposure) while
    # diversifying geographically (10% KWEB for China tech, 15% VXUS for
    # developed intl). 10% CASH reserve is dynamic — can shift between
    # basket members based on probability engine signals.
    #
    # Allocations sum to 100% of the active floor amount. For example:
    # in NEUTRAL (90% floor), 45% of equity → QQQ, 13.5% → SMH, 9% → KWEB,
    # 13.5% → VXUS, 9% → reserved cash.
    "FLOOR_BASKET": {
        "QQQ":  0.50,   # Core US tech (primary thesis)
        "SMH":  0.15,   # Global semiconductors (TSMC, ASML, Samsung)
        "KWEB": 0.10,   # Chinese internet (hedge if China catches up)
        "VXUS": 0.15,   # Developed ex-US (EU, Japan, Asia-Pac)
        "CASH": 0.10,   # Tactical dry powder
    },
    "FLOOR_BASKET_ENABLED": True,  # Set False to revert to single-QQQ
    # Rebalance drift threshold — only rebalance when drift > this pct
    "FLOOR_BASKET_DRIFT_THRESHOLD": 0.03,  # 3% drift triggers rebalance

    # ── FLOOR MODE 2026-11-05 ───────────────────────────────────────────
    # Human 2026-11-05: "why have a floor like the QQQ could we not build our
    # own floor for the system with leverage like the qqq that is better?"
    # research/floor_study_2026-11-05.md (pre-registered, 1993-2026, after
    # financing and costs).
    # - "vol_managed_spy" is the study's V1, the ONLY design that passed:
    #   log growth 10.41% vs SPY 10.26%, Sharpe 0.573 vs 0.513, max DD -48.4%
    #   vs -55.2%; 2013+: max DD -19.5% vs -33.7%.
    # - Leverage alone (2x above the 200d SMA, or constant 1.25x) added return
    #   but not Sharpe.
    # - "basket" is the regime-gated QQQ/SMH/KWEB/VXUS basket + GLD floor
    #   above, unchanged. ROLLBACK = set "basket".
    # - EXPLORATORY (promotion rule 3): kill date 2027-02-05.
    # - Rollback trigger: live floor tracking vs its own rule > 3 pp over any
    #   20 sessions, or an account drawdown beyond the study's 95th-percentile
    #   3-month drawdown.
    # - Expected effect: the core moves from 65% tech/semis to SPY. Exposure is
    #   E* = min(1.5, 0.16 / sigma_20d) of FLOOR_VM_CAPITAL_PCT x equity (mean
    #   1.13x in the study, cut when markets turn volatile).
    # - Above 1x the extra exposure is held in SSO (2x), never on margin.
    # - The regime gate, trend caps and GLD floor no longer trade the core
    #   (they caused 2,916 floor fills since May).
    "FLOOR_MODE": "vol_managed_spy",
    "FLOOR_VM_TICKER": "SPY",
    "FLOOR_VM_LEVERED_TICKER": "SSO",
    "FLOOR_VM_TARGET_VOL": 0.16,   # pre-registered; the study's V1
    "FLOOR_VM_CAP": 1.5,           # pre-registered; max SPY-equivalent exposure
    "FLOOR_VM_BAND": 0.10,         # pre-registered; trade only on > 0.10 drift
    "FLOOR_VM_WINDOW": 20,         # pre-registered; 20 completed sessions
    # 85% of equity: E* x 85% averages ~0.96x equity in SPY terms (the old
    # NEUTRAL floor + GLD held ~89%), leaving room under the 95% invested cap
    # for options and satellites.
    "FLOOR_VM_CAPITAL_PCT": 0.85,
    # ── INSTITUTIONAL FLOWS 2026-11-06 (refocus spec steps 2-4; flows_model.py,
    # calendar_effects.py). A daily ESTIMATE of net buying/selling pressure on
    # US equities and each sector: month-/quarter-end and threshold rebalancing
    # (Harvey, Mazzoleni & Melone 2025), month-end cash needs (Etula et al.
    # 2020), tax-loss windows, sector momentum/crowding. ON by default (human
    # directive: paper, don't gate); every effect is logged. Expected effect
    # (scripts/flows_validation.py, SPY/IEF 2003-2026, weights set after the
    # component tests): the estimate's correlation with the next 5 sessions'
    # SPY return is +0.11 (t 3.2; 2014 on +0.12; since 2023-04 +0.04, not
    # significant). On a 1x SPY position the floor cut changed log growth by
    # -0.005 pp/yr and max drawdown by +0.1 pp (2014 on: -0.016 pp/yr,
    # +0.06 pp): about nothing either way. EXPLORATORY: kill date
    # 2027-02-06. Rollback: FLOWS_ENABLED False (or one hook's switch).
    # Rollback trigger: the logged estimates (voltrade_flows_history.jsonl)
    # show a negative correlation with the next 5 sessions' SPY return over
    # 60+ estimates.
    "FLOWS_ENABLED": True,
    "FLOWS_FLOOR_ENABLED": True,          # floor E* x [1 - MAX_CUT, 1.0]; never above 1, never leverage
    "FLOWS_SECTOR_SIZING_ENABLED": True,  # satellite shares x [1 - K, 1 + K], capped at the sizer's max
    "FLOWS_FLOOR_MAX_CUT": 0.10,          # at most -10% of the floor's target exposure (0.90x .. 1.00x)
    "FLOWS_FLOOR_DEADBAND": 0.10,         # equity pressure must be below -0.10 before any cut
    "FLOWS_SECTOR_SIZE_K": 0.10,          # +-10% of a satellite's size at full sector pressure
    "FLOWS_BOND_PROXY": "IEF",            # 7-10y Treasuries: the paper's 10-year note futures, as an ETF
    "FLOWS_HORIZON_SESSIONS": 5,
    "FLOWS_MAX_AGE_DAYS": 4,              # an older estimate is ignored (no adjustment)
    # Driver weights and scales, set from the component tests (out of sample =
    # 2014 on): threshold rebalancing next-day t -2.6; calendar rebalancing
    # t -1.0 (in sample -1.7); month-end cash windows t -0.8 (paper period
    # -2.5); sector momentum/crowding |t| < 1; tax-loss December t -2.25 and
    # January +1.4, but October the opposite sign (t +1.7), hence the quarter
    # weight. Scales ~1.5 standard deviations of each signal.
    "FLOWS_REBAL_SCALE": 0.03,            # 60/40 drift (points/100) that reads as full pressure
    "FLOWS_THRESHOLD_SCALE": 0.006,
    "FLOWS_W_REBALANCE": 0.45,
    "FLOWS_W_THRESHOLD": 0.35,
    "FLOWS_W_MONTH_END": 0.20,
    "FLOWS_W_ROTATION": 0.3,
    "FLOWS_W_TAX": 0.3,
    "FLOWS_W_BROAD": 0.5,                 # each sector's share of the broad-equity estimate
    "FLOWS_W_MOMENTUM": 1.0,
    "FLOWS_W_CROWDING": 0.25,
    "FLOWS_TAX_WINDOW_WEIGHTS": {"fund_tax_loss": 0.25, "fund_tax_loss_reversal": 0.25,
                                 "december_tax_loss": 1.0, "turn_of_year": 1.0},
    # FLOOR IDLE CASH IN A T-BILL FUND 2026-11-06 (refocus spec section 2,
    # "review previously removed features"; bot_engine._manage_floor_cash,
    # floor_vol_managed.cash_plan). When E* < 1 the floor holds
    # (1 - E*) x FLOOR_VM_CAPITAL_PCT x equity in cash. The floor study's V1
    # credited that cash with the 13-week T-bill rate
    # (scripts/floor_study.py lever_ret). Alpaca paper cash earns nothing.
    # Re-running V1 1993-02..2026-11 on the study's own data and code:
    # - idle cash at the T-bill rate (the study): log growth 10.38%
    #   (the study reported 10.41%), Sharpe 0.570, max DD -48.4%;
    # - idle cash at 0% (paper today): 10.16%, 0.557, -49.3%. That is below
    #   SPY's 10.25%: the rule loses its log-growth edge over SPY;
    # - idle cash in a fund at T-bill minus 0.19%/yr: 10.36%, 0.569, -48.5%.
    # Idle cash is 9.9% of the floor's capital on average (35.9% of days).
    # - The fund must pay its return in PRICE: the paper account credits no
    #   dividends (research/open_questions.md [DECIDED 2026-11-05]).
    #   SGOV/BIL return their yield as monthly distributions (price-only
    #   +0.04% / -0.05% a year, 2024-11..2026-11). BOXX (1-3 month box
    #   spreads, 0.19% fee) made one distribution in four years: price-only
    #   +4.2% a year over the same window.
    # - Target = min(the floor's idle capital, what the fund can hold while
    #   account cash stays >= (1 - FLOOR_VM_CAPITAL_PCT) x equity + every
    #   short put's strike collateral). The rest of the account never loses
    #   the cash it has today.
    # - Trades only when |target - held| > max(MIN_TRADE_DOLLARS,
    #   BAND x the floor's capital). Same window, broker clock and marketable
    #   limits as the floor. Buys only when the core did not trade this pass
    #   and no floor order is working; sells any time. Never in reduce-only
    #   (drawdown halt, kill switch).
    # - The fund is a floor ticker: no stops or POS-KILL. Tier caps, the
    #   third leg's sizing and position_sizing's heat count it as cash.
    # - Off switch: FLOOR_VM_CASH_ENABLED False sells the fund on the next
    #   in-window pass. Before FLOOR_MODE "basket", turn this off first:
    #   the basket floor does not trade the fund.
    # - EXPLORATORY: kill date 2027-02-05.
    # - Rollback trigger: the fund's realized return over 60 sessions below
    #   the 13-week T-bill yield minus 1 pp, or any fill more than 0.3% from
    #   the mid.
    "FLOOR_VM_CASH_ENABLED": True,
    # IDLE SATELLITE CASH 2026-11-19 (owner: "why hold that much cash on the
    # side why not sell out of positions"). The fund above held only the
    # FLOOR's idle capital; the satellites' whole sleeve (15% of equity) stayed
    # in plain cash for trades that were not there: $15,815 on 2026-11-19, 18%
    # of the account at 0%. True = the fund also holds that unused cash, and
    # cash keeps only FLOOR_VM_CASH_BUFFER_PCT of equity + every short put's
    # collateral; a trade that needs money gets it because the cash step
    # sells the fund when cash is short (floor_vol_managed.parking_inputs).
    # New keys; prior behaviour = PARK_SLEEVE False. Expected effect: about
    # $14,000 more in the fund today; at its ~4.2%/yr price return on ~16% of
    # equity, about +0.6-0.7%/yr against the same account with idle cash. The
    # satellites' budget does not change (the cash reserve reads the fund as
    # cash; the exposure caps leave it out). EXPLORATORY, kill date
    # 2027-02-19; rollback triggers in research/experiments.md. No-deploy
    # rollback: env VOLTRADE_PARK_SLEEVE=0.
    "FLOOR_VM_CASH_PARK_SLEEVE": True,
    "FLOOR_VM_CASH_BUFFER_PCT": 0.02,
    "FLOOR_VM_CASH_TICKER": "BOXX",
    "FLOOR_VM_CASH_BAND": 0.05,               # of the floor's capital
    "FLOOR_VM_CASH_MIN_TRADE_DOLLARS": 2000,
    "FLOOR_VM_CASH_MAX_SPREAD_PCT": 0.002,    # skip a quote wider than 0.2% of the mid
    # BROKER CLOCK ORDER GATE 2026-11-05 (human-directed; broker_clock.py):
    # every Python order POST first asks Alpaca's /v2/clock whether the market
    # is open. One cached reading serves every order path; it is re-read after
    # this many seconds, or at the reading's own next open/close if sooner (so
    # a 13:00 half-day close takes effect at 13:00). Expected effect: at most
    # 2 clock reads a minute per process; no order is sent while closed.
    "BROKER_CLOCK_TTL_SECONDS": 30,
    # FLOOR REGIME DWELL 2026-10-13: consecutive DISTINCT macro readings
    # (macro_data snapshot "timestamp"; the snapshot is cached 300s, so a
    # reading repeated on later 60-120s scans counts once) a non-risk-off
    # regime label must be seen before _manage_spy_floor /
    # _manage_defensive_floor act on it. Reason: vxx_ratio sat on the BULL
    # boundary (regime_util BULL_VXX_THRESHOLD 0.95) and the label flapped
    # BULL<->NEUTRAL scan to scan; SPY_FLOOR_BULL 0.70 vs SPY_FLOOR_NEUTRAL
    # 0.90 x QQQ weight 0.50 is a 10%-of-equity QQQ step (> the 3% drift
    # threshold above), so every flip bought/sold ~12 QQQ (live 2026-10-12:
    # 7 round trips). Escalations INTO CAUTION/BEAR/PANIC bypass this and
    # apply on the first call (de-risking never lags); a fallback macro (no
    # real VXX reading) holds the last confirmed regime. Expected effect: no
    # floor round trips from label flicker; a genuine calming regime change
    # is acted on after 3 distinct snapshots (~10-15 min) at any scan
    # cadence. 1 = no debounce.
    "FLOOR_REGIME_CONFIRM_CYCLES": 3,

    # TIER ENGINE: A FAILED VXX FETCH IS NOT A CALM MARKET (2026-11-20, REPAIR,
    # tier_macro_guard.py). Reason: macro_data writes vxx_ratio 1.0 when its VXX
    # fetch fails, and the tier engine and the kill switches read that as a
    # reading (NEUTRAL, 95% cap, no Tier 2-4 kill at 1.40). Live
    # 2026-11-17: the exposure cap blocked every scan of the day under
    # CAUTION / BEAR except two that carried "vxx=1.00", and both sold a put.
    # With the guard on, such a scan uses the last real reading while it is
    # no older than TIER_VXX_HOLD_MAX_AGE_S; past that it proposes no new tier
    # entry and logs a TIER-KILL row. Expected effect: no entry sized or
    # admitted on the substitute. Prior, not measured: fewer than 1 scan in
    # 20 held and almost none blocked (TIER-MACRO / TIER-KILL rows count
    # them). No regime threshold, cap or kill level is changed.
    # Off switch: False here, or env VOLTRADE_TIER_VXX_GUARD=off (no deploy).
    # ROLLBACK TRIGGER: more than 10% of market-hours scans blocked on any
    # day with Alpaca's bars reachable (the guard is then hiding a fetch
    # defect: fix the fetch, and turn this off meanwhile).
    "TIER_VXX_FALLBACK_GUARD": True,
    # Bounds 300-23400 (one macro cache life to one session). 3600: on the
    # two days read in the audit log the ratio moved 0.08 in 3 h 20 min
    # (1.14 -> 1.22, 2026-11-19) and 0.08 in 4 h 45 min (1.29 -> 1.37,
    # 2026-11-20); the steps it is compared with are 0.10 or more apart.
    "TIER_VXX_HOLD_MAX_AGE_S": 3600,

    # ── DEFENSIVE FLOOR: BEAR-REGIME ROTATION (P1-1) ──────────────────
    # User ask: "switch from qqq to something in bear — not hold permanently".
    # GLD is the only defensive asset we tested that has POSITIVE expected
    # return in BOTH bull (+0.117%/day) and bear (+0.072%/day) with near-zero
    # SPY correlation (+0.07). SQQQ/VIXY/SH/TLT all decay.
    #
    # This is a REGIME-GATED rotation, not a permanent hold. When VXX panic
    # or death cross fires (regime -> BEAR/PANIC), the QQQ floor goes to 0
    # and the GLD floor ramps up. When regime recovers, GLD unwinds back
    # into QQQ. The allocations below are total equity, not of-the-floor.
    "DEFENSIVE_FLOOR_ENABLED":  True,
    "DEFENSIVE_FLOOR_TICKER":   "GLD",
    # INFLATION-HEDGE 2026-04-22: GLD always-on.
    # Per user thesis (structural inflation, US fiscal pressure, geopolitical
    # fragmentation), GLD should be permanent ~5-8% allocation rather than
    # regime-triggered. Historically correlates near zero with SPY (+0.07)
    # and has positive expected return in both bull and bear regimes.
    "DEFENSIVE_FLOOR_BULL":     0.08,   # ALWAYS-ON 8% GLD in bull
    "DEFENSIVE_FLOOR_NEUTRAL":  0.08,   # ALWAYS-ON 8% GLD in neutral
    "DEFENSIVE_FLOOR_CAUTION":  0.15,   # 15% when regime tilts risk-off
    "DEFENSIVE_FLOOR_BEAR":     0.30,   # Heavy GLD in bear
    "DEFENSIVE_FLOOR_PANIC":    0.40,   # Crisis rotation
    "DEFENSIVE_FLOOR_DEATHCROSS_MIN": 0.25,

    # ── THIRD LEG (v1.0.25) ────────────────────────────────────────────
    # 64-combo backtest winner: VRP=15% + Sector=12%, TLT=0%
    # Result: CAGR +14.8%/yr (vs 2-leg +13.8%, SPY +12.3%)
    # Max DD improved: 74.4% -> 72.9%
    # ALL 64 combinations beat SPY -- third leg is additive regardless of sizing
    #
    # Leg 3A: TLT bond rotation -- disabled (0%) by backtest
    #   TLT hurt in 2022 (rate hikes crushed bonds at same time as stocks)
    #   TLT helped in 2020 but not enough to offset 2022 drag
    "LEG3_TLT_PCT":        0.00,  # % of equity into TLT in BEAR regime (0=disabled)
    #
    # Leg 3B: VRP Harvest -- 15% is the sweet spot
    #   Sell volatility when VXX ratio 1.05-1.25 (elevated but declining)
    #   Earns when fear bleeds out -- exactly the post-crash recovery window
    # LEG3 SIZE CAP 2026-10-27 (audit §6.8 N14, human-ordered risk-threshold
    # change): prior value 0.40. SVXY is a short-volatility ETF with no
    # websocket stop / POS-KILL (bot.ts FLOOR_AND_LEG_TICKERS) and was sized
    # at up to 40% of equity, contradicting this block's own "15% sweet spot"
    # (the 64-combo backtest winner). Expected effect: worst-case one-day
    # SVXY gap costs ~0.15x the move instead of ~0.40x. backtest_v2 does not
    # model the third leg, so there is no backtest delta to report.
    # ROLLBACK TRIGGER: none on risk grounds — revert only via a backtest
    # that models SVXY and shows 0.40 is not worse on max-drawdown.
    "LEG3_VRP_PCT":        0.15,  # % of equity for VRP harvest (was 0.40 until 2026-10-27)
    # LEG3 VRP PROTECTION 2026-10-27 (audit §6.8 N14 + N20, human-ordered).
    # Buy band: _run_third_leg buys SVXY only while VXX ratio is inside
    # [LOW, HIGH] (unchanged values; were hardcoded 1.05 / 1.25 in
    # bot_engine.py). SVXY is SHORT volatility and has no other stop
    # (bot.ts FLOOR_AND_LEG_TICKERS skips WS stop + POS-KILL; Python
    # manage_positions skips it), so two protective exits now apply, both
    # immediately (de-risking never lags, same rule as the floor dwell):
    #   * VOL SPIKE: VXX ratio rises ABOVE the buy band's top (HIGH) — the
    #     exact spike the position is short. New mechanism, no prior value.
    #   * STOP: SVXY unrealized loss from entry >= LEG3_VRP_STOP_PCT. New
    #     mechanism, no prior value. 10% x the 15% leg = <=1.5% of equity
    #     before gap risk.
    # After either protective exit, re-entry waits
    # LEG3_VRP_REENTRY_COOLDOWN_HOURS (stops a stop-out / re-buy loop).
    # DWELL (N20): the buy (band) and the take-profit exit (regime
    # NEUTRAL/BULL) shared the 1.05 boundary with no hysteresis. Both now
    # act on a debounced third-leg zone that must be seen on
    # LEG3_REGIME_CONFIRM_CYCLES consecutive DISTINCT macro readings — the
    # FLOOR_REGIME_CONFIRM_CYCLES pattern (F2). Expected effect: no SVXY
    # round trips from VXX-ratio flicker at 1.05; SVXY is cut within one
    # scan of a vol spike or a 10% loss.
    # ROLLBACK TRIGGER: >=3 protective exits in 30 days each followed by
    # SVXY +5% within 5 sessions (stop too tight) -> widen STOP_PCT one step.
    "LEG3_VRP_VXX_BAND_LOW":  1.05,
    "LEG3_VRP_VXX_BAND_HIGH": 1.25,
    "LEG3_VRP_STOP_PCT":      0.10,
    "LEG3_VRP_REENTRY_COOLDOWN_HOURS": 24,
    "LEG3_REGIME_CONFIRM_CYCLES": 3,
    #
    # Leg 3C: Sector Rotation -- 12% into XOM+LMT in BEAR/CAUTION
    #   XOM: -0.04 corr to SPY, +45% last 6mo, earns in geopolitical stress
    #   LMT: +0.12 corr, defense spending immune to tariff/rate cycles
    # Leg 3C: Regime-adaptive sector rotation (v1.0.30)
    #   During CRASHES (PANIC/BEAR): hold GLD (gold) — +0.122%/day in bear, near-zero SPY corr
    #   During RECOVERY (CAUTION): hold XOM+LMT — strong cyclical bounce-back
    #   Backtest: 19.8% CAGR, beats SPY by +7.5% (vs 18.4% with fixed XOM+LMT)
    # Sector rotation DISABLED — replaced by convexity overlay.
    # Backtest: sector rotation lost $92K over 10 years (20.7% WR, 124% max DD).
    # Legacy config kept for reference:
    "LEG3_CRASH_ASSETS":   [],      # DISABLED legacy leg — replaced by DEFENSIVE_FLOOR_* above.
    "LEG3_RECOVERY_ASSETS": [],     # DISABLED: was [("ITA", 0.20)]

    # ── EDGE P1 DEALER-GAMMA SHORT-PREMIUM FILTER (2026-11-06) ────────
    # dealer_gamma.py: SqueezeMetrics' published GEX estimate (the server's
    # squeeze_gex cache) and its pre-registered trailing-252 rank R. Gate 2
    # PASSED 2026-10-28 (low R -> SPY's next-5-day realized vol runs closer to
    # VIX). Gate 3 2026-11-06 (scripts/edge_p1_gate3_rule_sim.py, SPY model
    # replay 2012-05 -> 2026-10 with the live manager exits): "no new short
    # premium when R < 0.2" HURT the 30-delta CSP book (2019+ Sharpe 0.58 vs
    # 0.63, max DD 17.9% vs 15.9%; the skipped puts earned more on average)
    # and halved the 1-SD strangle book's max DD (2019+ 5.5% vs 12.5%, Sharpe
    # 0.79 vs 0.63). Human rule: ON unless the evidence says it hurts, so it
    # SKIPS new two-sided short premium (the scanner's iron condors) and only
    # LOGS "would skip" for one-sided short puts (Tier-1 CSPs, put credit
    # spreads). Expected effect: no new scanner condors while R < 0.2 (prod
    # 2026-11-05: R 0.09); CSP flow unchanged. Bought options never affected.
    # Missing or stale data -> inactive, never blocks.
    # ROLLBACK: DEALER_GAMMA_FILTER_ENABLED False (no check, no logging).
    "DEALER_GAMMA_FILTER_ENABLED": True,       # the one switch
    "DEALER_GAMMA_LOW_RANK": 0.20,             # pre-registered (edge_preregistration.md P1)
    "DEALER_GAMMA_MAX_STALE_SESSIONS": 3,      # latest GEX older than this many NYSE sessions -> inactive
    "DEALER_GAMMA_ENFORCE_SHORT_PUTS": False,  # True also skips CSPs / put spreads (gate 3: hurts)

    # ── CONVEXITY OVERLAY (pro-level: replaces sector rotation) ──────
    # Protective puts on QQQ — far OTM, 60 DTE, rolled at 21 DTE.
    # Defined-risk tail protection with convex crash payoff.
    # Annual drag: ~1-2% (cost of insurance). Payoff in crashes: 50-200%+.
    # Budget scales with regime: 2.0% normal, 4.0% in stress.
    "CONVEXITY_OVERLAY": {
        # Disabled 2026-04-17: 10yr backtest showed the QQQ put overlay bled
        # $307K-$508K in annual premium vs 1-2 crash payoffs that didn't fully
        # recoup. User directive: "we are not looking to loose money anywhere
        # that's just giving away CAGR". The DEFENSIVE_FLOOR (GLD rotation)
        # above replaces this as the primary bear hedge.
        "enabled":             False,
        "hedge_type":          "puts",           # QQQ protective puts (was SQQQ inverse ETF)
        "hedge_ticker":        "QQQ",            # Underlying for put contracts
        "normal_budget_pct":   0.020,            # 2.0% of equity normally (was 1.5%)
        "stress_budget_pct":   0.040,            # 4.0% in PANIC/BEAR (was 3.5%)
        "put_dte":             60,               # Target 60 DTE (was 35 default)
        "put_otm_pct":         0.20,             # 20% OTM strike (was 9%)
        "roll_dte":            21,               # Roll when ≤21 DTE remaining (was 7)
        "dte_search_min":      45,               # Min DTE for contract search
        "dte_search_max":      75,               # Max DTE for contract search
        "strike_range_low":    0.75,             # Strike search: 75% of QQQ price
        "strike_range_high":   0.90,             # Strike search: 90% of QQQ price
    },

    # ── TAX FILTER (2026-11-06, refocus spec §6 / pipeline step 8; tax_filter.py) ──
    # Before every NEW entry (stock/ETF scan trades, tier BUYs, option opens at
    # contract selection) the bot estimates the trade's after-tax expected
    # return over its expected holding period and compares it with holding SPY
    # for the same days after long-term tax; entries whose after-tax edge is not
    # above MIN_EDGE_ANNUAL_PCT (scaled to the holding period) are skipped. Every
    # decision is logged (DATA_DIR/voltrade_tax_decisions.jsonl, GET /api/bot/tax).
    # Estimates at assumed rates — the paper account pays no tax. Prior
    # behaviour: no tax filter. Rollback: "ENABLED": False keeps computing and
    # logging every decision but skips nothing (rows carry enforced=false).
    # Expected effect: marginal positive-expectancy entries (e.g. cheap-strike
    # CSPs where the per-contract fee eats the edge) and every negative-
    # expectancy entry the sizer would still size are skipped.
    "TAX_FILTER": {
        "ENABLED": True,
        # = server/taxLedger.ts DEFAULT_TAX_RATES (federal 24 % ordinary /
        # 15 % long-term; no state, no NIIT) — test_tax_filter.py pins parity
        "SHORT_TERM_RATE": 0.24,
        "LONG_TERM_RATE": 0.15,
        # ASSUMPTION, not a forecast: the long-run average nominal total return
        # of US large-cap stocks, ~10 %/yr 1926-2024 (Ibbotson SBBI large-cap
        # series). The paper account credits no dividends, so its SPY earns
        # about the dividend yield (~1.3 %/yr) less: at a ~6-day hold that is
        # ~0.02 pp, making this filter very slightly stricter than the paper
        # benchmark.
        "SPY_EXPECTED_RETURN_ANNUAL_PCT": 10.0,
        # the after-tax edge over SPY a trade must EXCEED, per year of holding,
        # scaled to its holding period (2 %/yr = 0.035 pp over 6.4 days)
        "MIN_EDGE_ANNUAL_PCT": 2.0,
        # subtract the repo's modeled round-trip cost. The bucket stats are
        # already net of the costs their own trades paid, so this counts costs
        # about twice: conservative by design (spec: costs first)
        "SUBTRACT_COSTS": True,
        # mean CALENDAR days held in the sample the Kelly priors were measured
        # on (backtest_10yr_results.json NEW_CSP_ONLY: options 1226 trades,
        # stocks 83, etfs 242; "vrp" has no trades there, so the whole
        # sample's mean). test_tax_filter.py recomputes them from the file.
        "HOLD_DAYS": {"stocks": 6.36, "etf": 6.76, "csp_options": 6.39, "vrp": 6.45},
        "LOG_MAX_BYTES": 4 * 1024 * 1024,   # rotate the decision log to .1 above this
        # HOLD WINNERS PAST ONE YEAR (2026-11-06, tax_filter.lt_deferral): a
        # winning stock/ETF position within LT_DEFER_WINDOW_DAYS of its
        # long-term date keeps its PROFIT-TAKING exits (scale-out, take-profit,
        # time stop, TIME-EXIT) on hold while the tax saving (gain × (24 % −
        # 15 %)) beats the expected give-back of waiting; stops and every risk
        # exit always run. Prior behaviour: no deferral. Rollback: False.
        "LT_DEFER_ENABLED": True,
        "LT_DEFER_WINDOW_DAYS": 45,
        # TAX-LOSS HARVESTING (2026-11-06, tax_filter.harvest_step): a losing
        # stock position whose loss would offset this year's realized gains is
        # sold and the proceeds put into its sector's SPDR ETF (a correlated,
        # not substantially identical replacement) when the tax saved beats
        # the swap's modeled cost by HARVEST_MIN_NET_USD; the sold symbol (and
        # options on it) cannot be bought back for 30 days (wash-sale window).
        # Floor tickers, symbols with an open option, and anything without a
        # replacement are only reported. Prior behaviour: no harvesting.
        # Rollback: "HARVEST_ENABLED": False (the review is still logged).
        "HARVEST_ENABLED": True,
        "HARVEST_MIN_NET_USD": 20.0,
        "HARVEST_MAX_PER_SCAN": 2,
        "REALIZED_MAX_AGE_H": 48,   # bot.ts's realized-gains snapshot older than this = unknown
    },

    # ── AGGRESSIVE TREND EXITS (pro-level) ────────────────────────────
    # Override QQQ floor allocation when trend signals fire.
    # Death cross (50d < 200d MA AND price < 200d): cap at 20%
    # Early warning (price < 200d, 50d still above): cap at 50%
    "TREND_EXIT_DEATH_CROSS_CAP":  0.20,  # Max 20% QQQ on death cross
    "TREND_EXIT_EARLY_WARNING_CAP": 0.50, # Max 50% QQQ on early warning

    # ── STOCK EXITS: the policy of record is the live R-ladder ─────────────────
    # KNOWN BROKEN #48 step 3 ([RULE-REVIEW] 2026-11-06): the stock exit policy
    # is the ladder server/bot.ts checkPositionOnTick executes, mirrored for
    # backtests and labels by live_exit_policy.py: 1R = 2x ATR% fixed at entry;
    # phase-1 stop clamp(2x ATR%, 1.5-8%); scale out 1/3 at 1R and 1/3 at
    # 3R/2R/1.5R (bullish/neutral/bearish regime); breakeven after the first;
    # phase trails; take-profit on the last third; flat time stop after 7
    # calendar days within +-2%. Its numbers live in those two files.
    # DELETED HERE (prior values, for the record): ATR_STOP_MULTIPLIER 1.5,
    # MIN_STOP_PCT 2.0, MAX_STOP_PCT 6.0, MIN_TP_PCT 12.0, MAX_TP_PCT 25.0,
    # ATR_TP_MULTIPLIER 4.0, TIME_STOP_DAYS 10, plus the get_adaptive_params
    # overrides (PANIC MAX_STOP_PCT 5 / TIME_STOP_DAYS 3, BEAR TIME_STOP_DAYS 5,
    # BULL ATR_STOP_MULTIPLIER 2.0 / TIME_STOP_DAYS 10). That block was the
    # v1.0.23 best-of-324 grid pick; no Python or TypeScript code read it, so it
    # never ran live, and its take-profit never ran in a backtest either
    # (backtest_v2's "legacy" arm keeps its own copy of the stop clamp and
    # uses a 2R target). Evidence: research/experiments.md 2026-11-06.

    # ── ML MODEL ──────────────────────────────────────────────────────────────
    # 34 features: 26 base + 3 intel re-added + 5 new professional features
    "ML_FEATURE_COUNT":     34,
    "ML_RETRAIN_TRADES":    20,    # Retrain after every 20 real trades
    "ML_MIN_SAMPLES":       300,   # Minimum samples to train (don't train on < 300)
    "ML_LOOKBACK_DAYS":     60,    # Training window: 60 days of history
    "ML_TARGET_HORIZON":    5,     # Predict outcome 5 trading days ahead
    "ML_TARGET_RETURN":     2.0,   # Label = 1 if stock returns 2%+ in horizon
    "ML_CONFIDENCE_THRESH": 0.60,  # Minimum ML confidence to trade
    "ML_MAX_AGE_HOURS":     24,    # Retrain if model is older than 24 hours
    # v3 CANDIDATE model (ml_model_v3.py) — SHADOW ONLY, never blended into the
    # score. 2026-10-27, human Phase 4 "Fix the model". Expected effect: none on
    # trading; a weekly honest OOS evaluation + a v3 probability on every shadow
    # record so promotion can be judged forward.
    "ML_V3_RETRAIN_DAYS":   7,     # refit/re-evaluate the candidate weekly
    "ML_V3_LOOKBACK_DAYS":  1400,  # calendar days of daily bars (~3.8y; 1y is feature warm-up)
    "ML_V3_CV_SPLITS":      5,     # date-block walk-forward folds (ml_cv)
    # v2 TRAINING HONESTY ([RULE-REVIEW] measurement, 2026-11-06). The live v2
    # fit's last-10,000-row window was all shadow rows, one per SCAN (~52
    # copies of each of 209 candidate-days), and its CV split rows by INDEX
    # (an embargo of 5 x n_tickers rows; early stopping on the test fold), so
    # its reported accuracy and isotonic calibration were in-sample.
    # enabled: shadow rows deduplicated to the first-seen record per (ticker,
    # ET day); every row carries its decision date and label end date; the
    # fast-mode window keeps the most recent whole dates (<= 10,000 rows)
    # instead of the last rows of a ticker-major stack; walk-forward folds and
    # the production early-stopping holdout are keyed on dates with an embargo
    # and a label purge; no fit ever sees its own test fold. False = the prior
    # row-index procedure, exactly. Measured effect (fixture, 3 seeds): the
    # reported accuracy falls from 56-63% to ~49.5% (always-majority 58%),
    # out-of-sample AUC ~0.49 with a CI containing 0.5. No live decision moves
    # while SCORE_COMPOSITE_V2.ml_neutral holds the ML input at 50; the honest
    # calibrator maps nearly every candidate to the generic label's base rate
    # (~0.41-0.43, at the edge of deep_score's 42-58 "uncertain" band), so the
    # logged legacy blend reads a near-constant ML view.
    "ML_V2_HONEST_TRAINING": {
        "enabled": True,
        "embargo_dates": 11,    # >= the longest label horizon (shadow +10 trading days) + 1
        "cv_splits": 5,         # date blocks = cv_splits + 1 (fold 1 is skipped while its window < 20 dates)
        "holdout_frac": 0.2,    # last 20% of a window's dates: early stopping + the LightGBM-vs-GB choice (was the last 20% of rows)
    },

    # ── MARKET REGIME ─────────────────────────────────────────────────────────
    # Regime detection uses VXX ratio + SPY MA + Markov state
    "REGIME_SPY_MA_PERIOD":   50,   # 50-day MA for trend
    "REGIME_BEAR_THRESHOLD":  0.96, # SPY < 96% of 50-day MA = bearish
    "REGIME_VXX_BULL":         0.90, # VXX below 90% of avg = bull confirmed (no Markov needed)
    "REGIME_VXX_CAUTION":     1.05, # VXX 5%+ above avg = caution zone
    "REGIME_VXX_ELEVATED":    1.15, # VXX 15%+ above 30-day avg = elevated fear (was 1.10)
    # REGIME RECONCILIATION 2026-05-03 (audit Finding #5):
    # Was 1.30. regime_util.PANIC_VXX_THRESHOLD is 1.40 and self-declares as
    # the canonical source. At VXX 1.30-1.40 the two files disagreed: this
    # module said PANIC (30% max exposure cap), regime_util said BEAR (50%
    # cap). System applied BEAR caps but tier_strategy + tests assumed
    # PANIC — silent risk-budget delta of ~20pp in moderate-vol regimes.
    # Aligned to 1.40 here. Tests in test_audit_critical / test_full_system
    # that hard-coded 1.30 will need their expected_regime updated.
    "REGIME_VXX_PANIC":       1.40, # VXX 40%+ above avg = panic mode (was 1.30)
    "MARKOV_STATES":          3,    # Bull / Neutral / Bear
    "MARKOV_LOOKBACK_DAYS":   3,    # Order-3 Markov (last 3 days)

    # ── RISK MANAGEMENT ────────────────────────────────────────────────────────
    "DAILY_LOSS_LIMIT_PCT":   5.0,  # Halt trading if down 5% on the day
    "DRAWDOWN_HALT_PCT":      18.0, # Halt new entries if equity drawdown from all-time peak > 18%
                                    # Walk-forward OOS 2023-2026 max DD was 15.3% — 18% leaves
                                    # headroom so halt doesn't fire on normal recoverable pullbacks.
    "DRAWDOWN_HALT_ENABLED":  True, # Master switch for portfolio-level DD halt
    "DRAWDOWN_HALT_RESUME_REGIMES": ["BULL", "NEUTRAL"], # One-way ratchet: halt resets only in these regimes
    "DRAWDOWN_HALT_RESUME_EQUITY_PCT": 5.0, # AND within 5% of all-time peak equity
    # 2026-10-06 (human-directed: "reset the halt and fix the issues"): a DD
    # trip is confirmed by the first reading >= this many seconds later; a
    # reading below CONFIRM_FRACTION x DRAWDOWN_HALT_PCT (9% at 18%) instead
    # releases it as a bad-data trip. New keys — no prior values. Expected
    # effect: a single anomalous equity snapshot (2026-09-09: $91k on a day
    # that lost ~$415) can no longer latch entries off for weeks; a real
    # >= 18% drawdown still halts instantly and confirms 3 min later.
    "DRAWDOWN_HALT_CONFIRM_MIN_SECONDS": 60,
    "DRAWDOWN_HALT_CONFIRM_FRACTION":    0.5,
    "DRAWDOWN_HEDGE_ESCALATE_PCT": 10.0,  # Bump convexity overlay to stress budget
                                          # whenever portfolio DD ≥ 10%, regardless of regime
    "POSITION_HARD_STOP_PCT": 20.0, # Absolute -20% floor per stock position (gap-down guard).
                                    # Fires only before first scale-out; chandelier handles post-1R.
                                    # Stocks only — options have their own 50%-of-max-loss exits.
    "POSITION_HARD_STOP_ENABLED": True,
    "STOP_COOLDOWN_SECONDS":  7200, # 2 hours: no re-entry after a stop fires
    "CIRCUIT_BREAKER_STOPS":  3,    # 3 consecutive stops = circuit breaker
    "CIRCUIT_BREAKER_HOURS":  1,    # Pause 1 hour after circuit breaker

    # ── POSITION MANAGEMENT 2026-11-06 (refocus spec section 4, human
    # 2026-11-05; position_mgmt.py) ─────────────────────────────────────────
    # CASH RESERVE: this share of equity stays in cash, rising as the regime
    # turns risk-off. Applied where new satellite capital is decided
    # (position_sizing.size_portfolio, the scan's stock/ETF loop, the third
    # leg, the tier engine's allocator, server/bot.ts executeTrades / morning
    # queue / SELL_CSP dispatch). It only blocks or trims NEW entries: it never
    # sells, and the floor (its own 85% sleeve) is never sold for it. New keys,
    # no prior values (prior behaviour: no reserve beyond the regime exposure
    # caps). Expected effect with the vol-managed floor near its sleeve: ~10%
    # of equity for satellites in BULL, ~7% in NEUTRAL; in risk-off regimes the
    # floor's own de-risked cash counts toward the reserve. Every trim/block is
    # logged (voltrade_position_mgmt.jsonl) and a blocked candidate's shadow
    # record moves to rejected_cash_reserve (its prevention P&L is measured).
    # Off switch: CASH_RESERVE_ENABLED False.
    "CASH_RESERVE_ENABLED":     True,
    # REPAIR 2026-11-18: the floor's idle cash is parked in FLOOR_VM_CASH_TICKER
    # (BOXX) since 2026-11-06 and the reserve counted that fund as a satellite
    # position, so the sentence above ("the floor's own de-risked cash counts
    # toward the reserve") stopped being true the day the park shipped. True =
    # the park is cash for the reserve (position_mgmt.satellite_headroom). New
    # key; prior behaviour = False. Reason: on 2026-11-18 (BEAR) $13,100 of
    # BOXX left $0 of room and the tier engine's three CSPs were refused.
    # Expected effect: room = cash + park - floor shortfall - reserve; that
    # day $6,637 (7.4% of equity) instead of $0. The exposure cap, the regime
    # risk budget, options buying power and the drawdown budget still apply.
    # EXPLORATORY, kill date 2027-02-18; rollback triggers in
    # research/experiments.md. No-deploy rollback: env
    # VOLTRADE_CASH_RESERVE_PARK=satellite.
    "CASH_RESERVE_PARK_IS_CASH": True,
    "CASH_RESERVE_PCT_BULL":    0.05,
    "CASH_RESERVE_PCT_NEUTRAL": 0.08,
    "CASH_RESERVE_PCT_CAUTION": 0.15,
    "CASH_RESERVE_PCT_BEAR":    0.25,
    "CASH_RESERVE_PCT_PANIC":   0.35,
    # A trim that would leave less than this share of equity is a block (the
    # sizer's own floor, position_sizing.ABSOLUTE_MIN_POSITION_PCT).
    "CASH_RESERVE_MIN_ENTRY_PCT": 0.01,
    # DRAWDOWN RISK BUDGET: from START to END (= DRAWDOWN_HALT_PCT, the entry
    # halt) satellite sizing scales linearly 1.0x -> MIN_SCALAR. Where a sizer
    # already had a stepped drawdown ladder (position_sizing 5/10/15% ->
    # 0.8/0.6/0.4; Tier 1 10/15% -> 0.75/0.5) the TIGHTER of the two applies,
    # so no sizer is looser than before (RULE REVIEW: no risk loosening without
    # evidence); the options sizers had no drawdown rule at all and get the
    # budget. REPLACES_LADDERS True = the linear budget alone (looser than the
    # ladders between 5% and 18%). The Node -20% kill and the 18% halt are
    # unchanged. Off switch: DD_RISK_BUDGET_ENABLED False.
    "DD_RISK_BUDGET_ENABLED":   True,
    "DD_RISK_BUDGET_START_PCT": 10.0,
    "DD_RISK_BUDGET_END_PCT":   18.0,
    "DD_RISK_BUDGET_MIN_SCALAR": 0.5,
    "DD_RISK_BUDGET_REPLACES_LADDERS": False,
    # CAPITAL ROTATION (server/bot.ts runUpgradeCandidates, revived): sell a
    # held stock/ETF satellite that has run its course (P&L >= NEAR_TARGET_FRAC
    # of its take-profit width or peak >= 2R, AND >= FADE_ATR_MULT x ATR off its
    # high) or is a loser, for a candidate that could not get capital, when the
    # after-tax value at the HORIZON beats holding by MIN_EDGE_PCT after costs.
    # Never the floor, options, a covered-call stock, or a position held under
    # MIN_HOLD_DAYS (the stop's dormant window: 1-3 day holds had 0-5% win
    # rate, position_sizing SHORT-HOLD FIX). Expected value per trade = the
    # bucket's realized average (position_sizing._get_historical_stats); a held
    # position that ran its course is assumed to have none left, a loser keeps
    # its bucket average scaled to the days left. Tax: tax_filter.estimate_tax
    # when present, else the rates below (= server/taxLedger.ts
    # DEFAULT_TAX_RATES). Off switch: ROTATION_ENABLED False.
    "ROTATION_ENABLED":           True,
    "ROTATION_MIN_HOLD_DAYS":     4,
    "ROTATION_HORIZON_DAYS":      10,     # the planned hold (value of the deleted TIME_STOP_DAYS config, KB #48)
    "ROTATION_COST_PCT_PER_SIDE": 0.10,   # % per side: SLIPPAGE_PCT 0.05 + ~half a 0.1% spread
    "ROTATION_MIN_EDGE_PCT":      0.25,   # % of the held position, after costs and tax
    "ROTATION_MAX_PER_SCAN":      1,      # one swap per scan keeps each one attributable
    "ROTATION_MAX_CANDIDATES":    3,      # capital-starved candidates carried per scan
    "ROTATION_NEAR_TARGET_FRAC":  0.8,
    "ROTATION_FADE_ATR_MULT":     1.0,
    "ROTATION_TAX_RATE_SHORT_TERM": 0.24,
    "ROTATION_TAX_RATE_LONG_TERM":  0.15,

    # ── BLOCKED TICKERS (backtest-confirmed underperformers) ──────────────────
    # 3-year backtest: these had 20-25% WR with consistent negative EV
    "BLOCKED_TICKERS": [
        "DKNG", "RBLX",                      # Gaming: 25% WR
        "SQQQ", "TQQQ", "SPXU", "UPRO",     # 3x leveraged ETFs: 22% WR
        "UVXY",                               # VIX products: decay kills them
        # NOTE: SVXY deliberately excluded from BLOCKED_TICKERS.
        # SVXY is used by the VRP harvest leg (Leg 3B) as the primary
        # instrument for selling volatility premium. Blocking it would
        # prevent the third leg from executing its core strategy.
        "ABNB", "DASH",                       # Travel: 20% WR
        "LYFT",                               # Ride-share: structural drag
    ],
    # 2026-10-27 [REPAIR] (audit §6.8 N6): the category the "3x leveraged
    # ETFs" entries above stand for, applied to the instrument selector's
    # substitute ETF (instrument_selector._etf_block_reason reads it with the
    # "leverage" annotation in analyze.LEVERAGED_ETFS). Not a new threshold:
    # it is the list's own stated 3x class. Expected effect: IWM→TNA/TZA and
    # XLF→FAS/FAZ substitutions are ruled out; those candidates trade as
    # stock (or options) instead.
    "BLOCKED_ETF_MIN_LEVERAGE": 3,

    # ── SLIPPAGE & COSTS ──────────────────────────────────────────────────────
    # Conservative estimates for realistic backtest
    "SLIPPAGE_PCT":      0.0005,  # 0.05% per side (liquid large caps)
    "SLIPPAGE_ILLIQUID": 0.002,   # 0.2% for names under 1M daily volume
    "OPTIONS_SLIPPAGE":  0.01,    # 1% on options mid price (wide spreads)
    # MID-FIRST EXIT LADDER (2026-11-05, human-directed; order_ladder.py). A
    # single-leg option exit whose price crosses the spread (a sell at the bid,
    # a buy at the ask) starts at the mid and steps to the touch: `steps`
    # prices, the last one the touch itself (a limit, never a market order),
    # at least `step_seconds` apart and at most one step per options-manager
    # tick (so 1-7 min apart at the Tier 2 cadence). Mid-priced exits, rolls
    # and multi-leg group closes are unchanged. mode: "on" | "off" | "auto"
    # (auto = on only against the live endpoint api.alpaca.markets); env
    # VOLTRADE_OPTIONS_EXIT_LADDER=on|off|auto wins when set. Prior behaviour:
    # one limit at the touch (no key). Human 2026-11-05: "as much on as
    # possible ... we have a paper account so use it" -> on in paper. Paper
    # fills a limit only once it is marketable at the NBBO, so there it tests
    # the mechanics and a laddered exit fills at the touch ~2 ticks later than
    # before; no fill-improvement claim until live. Rollback: env
    # VOLTRADE_OPTIONS_EXIT_LADDER=off (working ladders still finish).
    "OPTIONS_EXIT_LADDER": {"mode": "on", "steps": 3, "step_seconds": 60},
    # MID-FIRST MULTI-LEG CLOSES (2026-11-06, human refocus spec §5: "CBOE
    # complex order book for multi-leg fills, work limits near mid";
    # mleg_ladder.py). A strategy group's close (and a debit group's partial
    # scale-out) is first a LIMIT mleg at the combination's net mid, re-priced
    # one step toward the natural per options-manager tick (no sooner than
    # step_seconds; `steps` prices, the last the natural itself), regular hours
    # after 09:45 only. Once the natural has rested touch_seconds unfilled the
    # order is canceled and the next tick sends today's MARKET mleg (then the
    # per-leg fallback, as before). Alpaca's mleg limit is signed (a credit
    # negative). Prior behaviour: a market mleg at once. Paper fills a limit
    # only once marketable at the NBBO, so there it fills at the natural a few
    # ticks later; no fill-improvement claim until live. mode on | off | auto
    # (auto = on only against api.alpaca.markets); env
    # VOLTRADE_OPTIONS_MLEG_LADDER wins when set. Rollback: mode "off".
    "OPTIONS_MLEG_LADDER": {"mode": "on", "steps": 3, "step_seconds": 60, "touch_seconds": 120},

    # ── CACHE TTLs ────────────────────────────────────────────────────────────
    "CACHE_YF_SECONDS":     300,    # yfinance data: 5 min cache
    "CACHE_INTEL_SECONDS":  300,    # Intelligence data: 5 min cache
    "CACHE_MACRO_SECONDS":  300,    # Macro snapshot: 5 min cache
    "CACHE_SOCIAL_HOURS":   2,      # Social/Reddit: 2 hour cache
    "CACHE_ALT_DATA_HOURS": 4,      # Alt data: 4 hour cache
    "CACHE_INSIDER_HOURS":  1,      # Insider: 1 hour cache

    # ── SCAN UNIVERSE SIZE ────────────────────────────────────────────────────
    "SCREENER_TOP_N":       100,    # Top N from most-actives
    "SCREENER_MOVERS_N":    50,     # Top N movers
    "DEEP_SCORE_TOP_N":     5,      # HOTFIX 2026-04-22: was 20 — memory pressure, containers capped ~180MB
    "DEEP_SCORE_WORKERS":   1,      # HOTFIX 2026-04-22: was 4 — serial deep score in bot_engine
    "STREAM_TICKERS_N":     60,     # Tickers to subscribe in streaming feed

    # ── DYNAMIC T1 UNIVERSE 2026-04-22 ──────────────────────────────
    # Master switch for csp_universe module. If False, T1 reverts to
    # hardcoded T1_TICKERS_FALLBACK (17 liquid anchor names).
    "T1_DYNAMIC_UNIVERSE_ENABLED": True,
    # 2026-11-25, (am1) part (i), KNOWN BROKEN #60: in the daemon, the CSP
    # universe's two layers are recomputed on a background thread between
    # scans instead of inside the scan that finds them expired (that scan's
    # tier engine took 31-75 s instead of under 10, one scan in three).
    # Expected effect: no scan carries the recompute; the ranking a scan reads
    # is normally under 15 min old as before and at most SERVE_STALE_MAX old
    # when a refresh failed. False = the old in-scan recompute (rollback; the
    # env var VOLTRADE_CSP_BACKGROUND_REFRESH=0 does the same with no deploy).
    "CSP_SCORES_BACKGROUND_REFRESH": True,
    # A scan that reads caches older than this starts the refresh. 480 s: the
    # 900 s lifetime less the longest gap between two scans' reads measured
    # 2026-11-25 (about 7 min), so the next read finds the new ranking.
    "CSP_SCORES_REFRESH_AHEAD_SEC": 480,
    # Oldest ranking a scan may be answered with while a refresh is pending
    # (was 900, the cache lifetime). Past it the scan computes on its own clock.
    "CSP_SCORES_SERVE_STALE_MAX_SEC": 1200,

    # ── REGIME ENGINE 2026-10-28 (docs/regime/FINDINGS.md, Stage B step 2) ──
    # Defaults for the five regime flags. regime_engine.flag_raw reads the
    # env var when it is PRESENT (any value — "off"/"0"/"" included — wins)
    # and falls back to these ONLY when the env var is ABSENT, so a Railway
    # env var of `off` rolls any one flag back without a deploy.
    # 2026-10-28 HUMAN DIRECTIVE (paper account): engine ON live, all flags,
    # RUNBOOK §6 order, shadow-only wait skipped; no risk-limit changes.
    # Prior value of every default below: OFF (False / "").
    # Rollback: set the env var to `off` (one flag) or revert this block.
    # Expected effect: one RegimeState per scan; the engine's exposure_
    # multiplier replaces the VIX scalar + stress multiplier (stock), the VIX
    # scalar (options sizers) and the Tier-1 VXX ladder; the selection guards
    # knife/panic/rs/breadth block and dip neutralizes mean reversion; CSP
    # crisis/vrp/earnings block and inversion/elevated/ebp halve size; the
    # engine's legacy label replaces the Markov label on records. Drawdown
    # ladders, kill switches, halts and caps are untouched.
    "REGIME_ENGINE_ENABLED": True,       # VOLTRADE_REGIME_ENGINE (prior False)
    "REGIME_SELECTION_DEFAULT": "all",   # VOLTRADE_REGIME_SELECTION (prior "": shadow labels only)
    "REGIME_OPTIONS_DEFAULT": "all",     # VOLTRADE_REGIME_OPTIONS (prior "": shadow labels only)
    "REGIME_SIZING_DEFAULT": "all",      # VOLTRADE_REGIME_SIZING (prior "": legacy scalars)
    "REGIME_LABELS_DEFAULT": True,       # VOLTRADE_REGIME_LABELS (prior False: Markov label)
    # REGIME RISK BUDGET 2026-11-06 (human refocus spec section 3 step 1:
    # "market regime: VIX level + term structure, broad trend, breadth ->
    # overall risk budget/allowed exposure"). regime_engine.risk_budget_series
    # scores four drivers 0..1 and takes their weighted mean: VIX level vs its
    # own trailing 10-year median (anchor / VIX), VIX/VIX3M (1 at <= 0.90
    # contango, 0 at >= 1.10 backwardation), the engine's trend score, and
    # ETF-basket breadth (1 at >= 60% above the 200-day, 0 at <= 20%). The
    # budget falls at once and rises at most 0.10 a session. Weights and
    # breakpoints are ex-ante (docs/regime/RESEARCH.md 2.1, 2.3, 3.3), not
    # fitted. The labels and exposure_multiplier are unchanged.
    # Consumer: the tier engine's satellite headroom under MAX_TOTAL_EXPOSURE
    # (tiered_strategy.get_regime_caps; the floor itself is never scaled).
    # Prior behaviour: no budget, headroom unscaled. Expected effect: headroom
    # x budget (about 0.92 on 2026-11-04). Off without a deploy: env
    # VOLTRADE_REGIME_BUDGET=off (the budget is still computed and logged).
    "REGIME_BUDGET_DEFAULT": True,       # VOLTRADE_REGIME_BUDGET (new; no prior value)
    "REGIME_BUDGET_PARAMS": {
        "weights": {"trend": 0.30, "term_structure": 0.30, "vix_level": 0.25, "breadth": 0.15},
        "ts_full": 0.90, "ts_zero": 1.10,
        "breadth_full": 0.60, "breadth_zero": 0.20,
        "vix_anchor_window": 2520, "vix_anchor_min_obs": 504,
        "rise_per_session": 0.10,
    },
    # ENTRY SHADOW MODE (human directive 2026-10-28, paper account: "move the
    # options sleeve and stock entries to shadow mode. Keep the floor basket
    # and all exits live."). Sleeves named here compute and LOG every new
    # entry (shadow_portfolio decision "shadow_mode_entry") but place no
    # order; exits, rolls' closing legs, kill switches and the floor basket
    # (_manage_spy_floor / _manage_defensive_floor) are untouched. Values:
    # "stocks", "options", "stocks,options"; "off"/"0"/""/"none" = nothing
    # shadowed. Env VOLTRADE_SHADOW_ENTRIES wins whenever it is PRESENT
    # (entry_shadow.flag_raw; Node mirror server/entryShadow.ts).
    # Prior behaviour: every entry live (no key). Expected effect: no new
    # stock/ETF/option positions; buying power stays in cash + floor.
    # 2026-11-04 HUMAN DIRECTIVE (paper account; verbatim in research/
    # experiments.md this date): the human did not want trading stopped:
    # trade the sleeves live, see what works best, the goal is to beat SPY.
    # Entries are LIVE again for both sleeves. Prior value "stocks,options"
    # (2026-10-28 -> 2026-11-04). Expected effect: stock/ETF entries and
    # options opens order again (the pre-2026-10-28 behaviour, now with the
    # 2026-11-02 multi-leg close-as-a-unit and POS-KILL structure-hold fixes
    # live for the first time); in NEUTRAL the floor (SPY_FLOOR_NEUTRAL 0.90
    # + DEFENSIVE_FLOOR_NEUTRAL 0.08) still leaves little room under the 95%
    # exposure cap for new stock entries (unchanged here). Rollback without
    # a deploy: env VOLTRADE_SHADOW_ENTRIES=stocks,options (or =options).
    "SHADOW_ENTRY_SLEEVES": "off",
    # DECISION JOURNAL 2026-11-06 (human refocus spec §7 "log every signal,
    # decision, and outcome"; decision_journal.py, Node mirror
    # server/decisionJournal.ts): one row per entry / exit / skip with the
    # stages behind it (regime, sector, selection sub-scores, options,
    # instrument alternatives, sizing) in DATA_DIR/voltrade_decisions.jsonl,
    # rotated to .1 above max_bytes. Logging only — no order, size or gate
    # reads it. Prior behaviour: none (no key). Expected effect: a few dozen
    # rows a day (~50 KB). Off switch: enabled False, or env
    # VOLTRADE_DECISION_JOURNAL=off (wins whenever present, no deploy).
    "DECISION_JOURNAL": {"enabled": True, "max_bytes": 5_000_000},
    # INSTRUMENT COUNTERFACTUAL 2026-11-06 (human refocus spec §3 step 7
    # "instrument choice: stock vs options vs both; log why the rejected
    # instrument lost"; instrument_counterfactual.py, Node mirror
    # server/instrumentCounterfactual.ts): for every ENTERED trade the
    # instrument selector decided, the instrument it passed over (the option
    # alternative of a stock / ETF buy, the stock alternative of an options
    # entry) is written to DATA_DIR/voltrade_instrument_counterfactual.jsonl
    # (rotated to .1 above max_bytes) and to the decision journal row's
    # `rejected` entry as `would_be`; a nightly job prices both legs at +1 /
    # +5 / +20 trading days from daily bars. An option the selector never
    # built a contract for is priced as a bought ATM call (put for a bearish
    # idea) expiring proxy_dte_min..proxy_dte_max days after the entry — a
    # labelled proxy. Logging only — no order, size or gate reads it. Prior
    # behaviour: none (no key). Expected effect: a few rows per entry (~3 KB).
    # Off switch: enabled False, or env VOLTRADE_INSTRUMENT_COUNTERFACTUAL=off
    # (wins whenever present, no deploy).
    "INSTRUMENT_COUNTERFACTUAL": {"enabled": True, "max_bytes": 5_000_000,
                                  "proxy_dte_min": 30, "proxy_dte_max": 45},
    # EARNINGS HISTORY 2026-11-06 ([PIPELINE], human refocus spec §3 step 5
    # "earnings history (beats last 3 quarters)" + §7 "log every signal";
    # earnings_history.py). LOGGING ONLY — no score, size or gate reads it.
    # Tier 3 (hourly) fetches Finnhub's EPS actual vs estimate for the names
    # deep_score asked about in the last 24 h into a cache deep_score reads
    # with no network (a fetch inside deep_score would eat its 15 s budget);
    # each deep-scored shadow record / candidate / journal selection stage
    # carries {beats_last_3, surprise_pct_last_3, quarters_seen, cache_age_h}.
    # ttl_h: refresh age; max_age_h: older entries are logged as None
    # ("stale"); max_fetch_per_run x call_interval_s keeps this job at <= 30
    # calls/min (half of Finnhub's free 60/min); run_budget_s < the 60 s kill.
    # Prior behaviour: none (no key). Expected effect: one Finnhub call per
    # deep-scored name per 12 h (a failed one is retried hourly; <= 15 calls
    # an hour), ~170 bytes on each deep-scored shadow record. Off switch:
    # enabled False, or env VOLTRADE_EARNINGS_HISTORY=off (wins whenever present).
    "EARNINGS_HISTORY": {"enabled": True, "ttl_h": 12, "max_age_h": 48, "max_fetch_per_run": 15,
                         "call_interval_s": 2.0, "run_budget_s": 40},
    # Target universe size — top N scored candidates per cycle
    "T1_UNIVERSE_MAX_SIZE": 200,
    # REGIME-SPECIFIC STOP SCALARS 2026-04-22
    # Scale ATR-based stops by regime. Tighter stops in calm bull,
    # wider in bear (noise). PANIC = tightest (exit fast, no hope).
    "STOP_SCALAR_BULL":    0.90,
    "STOP_SCALAR_NEUTRAL": 1.00,
    "STOP_SCALAR_CAUTION": 1.10,
    "STOP_SCALAR_BEAR":    1.20,
    "STOP_SCALAR_PANIC":   0.70,
}

# ── Adaptive Parameter Logic ──────────────────────────────────────────────────

def get_market_regime(vxx_ratio: float, spy_vs_ma50: float,
                      markov_state: int = 1,
                      spy_below_200_days: int = 0,
                      spy_above_200d: bool = True) -> str:
    """
    Classify market regime from 0 (panic/bear) to 4 (euphoria/bull).
    vxx_ratio: VXX / 30-day average (>1 = fear)
    spy_vs_ma50: SPY / 50-day MA (>1 = above MA)
    markov_state: 0=bear, 1=neutral, 2=bull
    spy_below_200_days: consecutive trading days SPY has closed below its
        200-day MA. When >= 10, forces BEAR regardless of VXX level.
        This catches slow grinding bear markets (e.g. 2022) where VXX
        rises with its own 30d avg so the ratio stays near 1.0.
        Backtest result: +2.9% CAGR, no false positives over 10 years.
    """

    # FIX 2026-04-20 (Bug #7): delegate to regime_util for consistency.
    # Falls through to legacy logic on ImportError for backward compat.
    try:
        from regime_util import classify_regime_5level
        return classify_regime_5level(
            vxx_ratio=vxx_ratio,
            spy_vs_ma50=spy_vs_ma50,
            spy_below_200_days=spy_below_200_days,
            spy_above_200d=spy_above_200d,
        )
    except ImportError:
        pass  # fall through to legacy logic below
    # Fix B: 200-day MA slow-bear detector (v1.0.22)
    # If SPY has been below its 200d MA for 10+ consecutive days, force BEAR.
    # VXX panic can still upgrade to PANIC from here.
    if spy_below_200_days >= 10:
        if vxx_ratio >= BASE_CONFIG["REGIME_VXX_PANIC"]:
            return "PANIC"  # Full panic on top of slow bear
        return "BEAR"       # Slow bear — block new stock longs

    if vxx_ratio >= BASE_CONFIG["REGIME_VXX_PANIC"] or spy_vs_ma50 < 0.94:
        return "PANIC"      # VXX >30% above avg OR SPY >6% below 50d MA
    elif vxx_ratio >= BASE_CONFIG["REGIME_VXX_ELEVATED"] or spy_vs_ma50 < BASE_CONFIG["REGIME_BEAR_THRESHOLD"]:
        return "BEAR"       # VXX >15% above avg OR SPY below 96% of 50d MA
    elif vxx_ratio >= BASE_CONFIG["REGIME_VXX_CAUTION"]:
        return "CAUTION"    # VXX 5-15% above avg — elevated but not BEAR
    elif vxx_ratio <= 0.90 and spy_vs_ma50 > 1.01:
        return "BULL"       # VXX below 90% of avg AND SPY above MA
    # v1.0.29: Wider BULL — SPY above 200d MA + VXX calm = BULL
    # Previously this was NEUTRAL, causing bot to miss quiet bull markets.
    # Backtest: helps regime correctly classify 2017, 2019, 2023 bull years.
    elif spy_above_200d and vxx_ratio <= 1.02:
        return "BULL"       # Calm + uptrend = BULL (wider detection)
    elif spy_vs_ma50 > 1.0 and markov_state >= 1:
        return "NEUTRAL"    # Standard conditions
    else:
        return "CAUTION"    # SPY below MA but VXX not elevated — wait for clarity


def get_adaptive_params(
    vxx_ratio: float = 1.0,
    spy_vs_ma50: float = 1.0,
    markov_state: int = 1,
    time_of_day: str = "regular",   # "open" / "regular" / "power_hour" / "afterhours"
    account_equity: float = 100_000,
    spy_below_200_days: int = 0,    # Fix B: consecutive days SPY below 200d MA
) -> dict:
    """
    Return the full adaptive parameter set for current conditions.
    All callers should use this function, not hardcoded values.
    """
    regime = get_market_regime(vxx_ratio, spy_vs_ma50, markov_state, spy_below_200_days)
    p = BASE_CONFIG.copy()

    # ── Regime adjustments ────────────────────────────────────────────────────
    # (2026-11-06, KB #48 step 3: the stop / take-profit / time-stop overrides
    # that used to sit in these branches were deleted with the unread configured
    # exit block — see "STOCK EXITS" in BASE_CONFIG. Stock exits follow the live
    # R-ladder, which reads the regime from the stop state, not from here.)
    if regime == "PANIC":
        # No new stock longs in PANIC. Options engine takes over (VXX spike = prime time for puts).
        p["MAX_POSITIONS"]          = 0      # No new stock longs in PANIC
        p["MAX_POSITION_PCT"]       = 0.06
        p["MIN_SCORE"]              = 75     # Would need to be extremely high conviction
        p["MAX_TOTAL_EXPOSURE"]     = 0.30   # 70% cash in panic
        p["STREAM_VOL_SPIKE_RATIO"] = 3.0    # Higher bar for signals
        p["regime"]                 = "PANIC"

    elif regime == "BEAR":
        # Research: Faber 2007 — go to cash when market in downtrend (SPY < 10mo MA).
        # Backtest result: blocking new longs in BEAR +1.4% total return.
        # We still hold existing positions (don't panic-sell), just don't open new ones.
        # Options engine continues running — BEAR is prime time for premium selling.
        p["MAX_POSITIONS"]          = 0      # No new stock longs in BEAR
        p["MAX_POSITION_PCT"]       = 0.08
        p["MIN_SCORE"]              = 75     # Very high bar if we do enter
        p["MAX_TOTAL_EXPOSURE"]     = 0.50
        p["STREAM_VOL_SPIKE_RATIO"] = 2.8
        p["regime"]                 = "BEAR"

    elif regime == "BULL":
        # Aggressive: full size, momentum longs, buy calls
        p["MAX_POSITIONS"]          = 8
        p["MAX_POSITION_PCT"]       = 0.15
        p["MIN_SCORE"]              = 63     # More setups allowed in bull
        p["MAX_TOTAL_EXPOSURE"]     = 0.95   # FIX 2026-05-18: 1.00→0.95 (5% cash cushion, prevents margin calls)
        p["STREAM_VOL_SPIKE_RATIO"] = 2.2    # Lower bar — more signals
        p["regime"]                 = "BULL"

    elif regime == "NEUTRAL":
        # v1.0.29 (RESTORED 2026-05-18): NO active stock trades in NEUTRAL.
        # 10-year backtest data: momentum signals are noise in calm markets.
        # Backtest_10yr_results.json shows stock_win_rate=44.6%, -EV bucket.
        # Passive SPY floor (90%) captures the market drift instead.
        # IMPORTANT: this only blocks STOCK longs from scan_market.
        # CSP/options trades still fire via the tier engine (separate code
        # path) — and tastytrade research shows premium-selling thrives in
        # NEUTRAL regimes (IVR-based theta decay > realized vol).
        p["MAX_POSITIONS"]          = 0      # No stock trades in NEUTRAL
        p["MAX_TOTAL_EXPOSURE"]     = 0.95   # 5% cash cushion (the only change here)
        p["regime"] = "NEUTRAL"

    else:  # CAUTION
        p["MAX_POSITIONS"]          = 4
        p["MAX_POSITION_PCT"]       = 0.10
        p["MIN_SCORE"]              = 67
        p["MAX_TOTAL_EXPOSURE"]     = 0.60
        p["regime"]                 = "CAUTION"

    # ── Time-of-day adjustments ────────────────────────────────────────────────
    if time_of_day == "open":
        p["TIER2_INTERVAL_MS"]      = p["TIER2_OPEN_MS"]
        p["MIN_VOLUME"]             = p["OPEN_HOUR_MIN_VOLUME"]  # 1M at open
    elif time_of_day == "power_hour":
        p["TIER2_INTERVAL_MS"]      = p["TIER2_POWER_HOUR_MS"]
    elif time_of_day == "afterhours":
        p["TIER2_INTERVAL_MS"]      = p["TIER2_AFTERHOURS_MS"]
    elif time_of_day == "premarket":
        p["TIER2_INTERVAL_MS"]      = p["TIER2_PREMARKET_MS"]
    elif time_of_day == "overnight":
        p["TIER2_INTERVAL_MS"]      = p["TIER2_OVERNIGHT_MS"]
    else:
        p["TIER2_INTERVAL_MS"]      = p["TIER2_MIDMORNING_MS"]

    # ── Account size adjustments (BATCH 11 2026-05-06) ────────────────────────
    # Replaced ad-hoc thresholds (<$25K and >$500K only) with full size-tier
    # table from position_sizing.get_size_tier(). Now scales smoothly across
    # 10 equity tiers from $0 to $25M+. Each tier sets:
    #   - max_positions       : grows with $ but logarithmically
    #   - max_single_pct      : shrinks with $ to limit single-name risk
    #   - max_sector_positions: stays at 2 until $500K, then 3, then 4-5
    #   - max_volume_share    : NEW — prevents large accounts from buying
    #                           illiquid names that they can't exit cleanly
    #
    # The regime engine above already set strict caps for stress regimes
    # (PANIC=0, BEAR=0, NEUTRAL=0). Those WIN against size-tier — we never
    # let size-tier RAISE position limits when the regime says zero.
    # In ACTIVE regimes (BULL, CAUTION), size-tier wins and we use the full
    # account-appropriate count.
    try:
        from position_sizing import get_size_tier
        _tier = get_size_tier(account_equity)

        # Stash the size-tier metadata for the UI / diagnostics — never
        # consumed by trading logic, only displayed.
        p["SIZE_TIER"] = {
            "label":               _tier["tier_label"],
            "max_positions":       _tier["max_positions"],
            "max_single_pct":      _tier["max_single_pct"],
            "max_sector_positions":_tier["max_sector_positions"],
            "max_volume_share_pct":_tier["max_volume_share_pct"],
            "min_position_dollar": _tier["min_position_dollar"],
            "account_equity":      _tier["account_equity"],
            "next_tier_at":        _tier["next_tier_at"],
        }

        # Apply tier limits BUT respect regime stops.
        # Rule: in stress regimes (PANIC=0, BEAR=0, NEUTRAL=0) the regime
        # wins and we deploy zero new stock positions. In active regimes
        # (BULL, CAUTION) the size-tier wins and we use the full account-
        # appropriate count. This way, BULL at $1M = 15 positions, not 8.
        if p.get("MAX_POSITIONS", 0) == 0:
            # Regime forced 0 (PANIC/BEAR/NEUTRAL) — leave at 0
            pass
        else:
            # Active regime (BULL/CAUTION) — use tier's max_positions outright
            p["MAX_POSITIONS"] = _tier["max_positions"]

        # MAX_POSITION_PCT: take whichever is tighter (lower)
        p["MAX_POSITION_PCT"] = min(p.get("MAX_POSITION_PCT", 0.20), _tier["max_single_pct"])

        # MAX_SECTOR_POSITIONS: tier wins — small accounts get 2,
        # large get 3-5. Regime doesn't override this.
        p["MAX_SECTOR_POSITIONS"] = _tier["max_sector_positions"]

        # New keys exposed for downstream consumers
        p["MAX_VOLUME_SHARE_PCT"] = _tier["max_volume_share_pct"]
        p["MIN_POSITION_DOLLAR"]  = _tier["min_position_dollar"]
    except Exception as _e:
        # Defensive: if anything goes wrong, fall back to original ad-hoc rules
        # so the bot keeps trading even if position_sizing import breaks.
        import logging
        logging.getLogger("system_config").warning(
            f"size-tier integration failed, using legacy rules: {_e}"
        )
        if account_equity < 25_000:
            p["MAX_POSITIONS"]      = min(p["MAX_POSITIONS"], 3)
            p["MAX_POSITION_PCT"]   = min(p["MAX_POSITION_PCT"], 0.30)
        elif account_equity > 500_000:
            p["MAX_POSITION_PCT"]   = min(p["MAX_POSITION_PCT"], 0.08)
            p["MAX_POSITIONS"]      = min(p["MAX_POSITIONS"] + 2, 12)

    return p


# ── PROTECTED KEYS (v1.0.34) ────────────────────────────────────────────────
# These keys cannot be overridden by config_overrides.json on Railway.
# Without this guard, a stale /data/voltrade/config_overrides.json could
# silently raise MAX_OPTIONS_PCT back to 10-15%, defeating the 8% cap.
_PROTECTED_KEYS = {
    "MAX_OPTIONS_PCT",
    "MAX_TOTAL_OPTIONS_PCT",    # instrument_selector.py hard cap
    "MAX_OPTIONS_PCT_CEILING",  # instrument_selector.py ceiling
}


def load_config_overrides() -> dict:
    """Load any manual overrides from /data/voltrade/config_overrides.json.

    v1.0.34: Protected keys (options allocation caps) are stripped from
    overrides to prevent stale Railway config from defeating the fixes.
    If a protected key is found, it is logged and ignored.
    """
    override_path = os.path.join(DATA_DIR, "config_overrides.json")
    try:
        if os.path.exists(override_path):
            with open(override_path) as f:
                overrides = json.load(f)
            # Strip protected keys — log so we know if it happened
            stripped = {k: v for k, v in overrides.items() if k in _PROTECTED_KEYS}
            if stripped:
                import logging
                logging.getLogger("system_config").warning(
                    f"config_overrides.json tried to set protected keys (ignored): {stripped}"
                )
            return {k: v for k, v in overrides.items() if k not in _PROTECTED_KEYS}
    except Exception:
        pass
    return {}


# Default config (used when regime data isn't available)
cfg = BASE_CONFIG.copy()
cfg.update(load_config_overrides())
