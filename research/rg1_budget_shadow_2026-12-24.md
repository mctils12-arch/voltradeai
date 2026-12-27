# rg1: would the risk budget have re-entered the satellites sooner, and would it have paid? (pre-registration)

Written 2026-12-24 (edge routine, 21:37 ET), BEFORE any logging code exists. Committed on its own so
the prior is dated ahead of the build and of any data. Filed as rg1 in research/open_questions.md
(2026-12-23 regime-lag study, research/regime_lag_study_2026-12-23.md).

## The question (the owner's, 2026-12-15)

"How do you know how fast to react, versus staying in?" The 2026-12-23 study measured the stock
satellites' gate: the regime engine's `exposure_multiplier` went to 0 after about half of each fall
and, in five of six falls since 2018, stayed at or under 0.25 for most of the 60 sessions after the
bottom, while SPY rose a median 16.6%. A second regime signal, the risk budget (#1649: VIX level,
VIX/VIX3M, trend score, breadth; falls at once, rises at most 0.10 a session), already exists and
disagrees today (exposure 0, budget 0.81 on 2026-12-24).

rg1 asks: if the stock sizer had used min(1, risk_budget) in place of exposure_multiplier, which
entries would it have taken that the live rule blocked, and did those entries make money net of
costs?

## What is logged (logging only; no order changes)

At the one point where the stock sizer reads the regime multiplier
(`position_sizing.calculate_position` -> `regime_engine.counterfactual_sizing("stock", ...)`),
the existing counterfactual row gains a `budget_shadow` block:

- `multiplier` = min(1, max(0, risk_budget)) from the same persisted state the engine read;
- `budget`, `stale` (the budget view's own staleness rule), `would_block` (multiplier <= 0);
- `engine_blocks` (the live engine multiplier <= 0 and applied);
- `disagrees` = engine_blocks and not would_block: the rg1 entry. The row's `shadow_decision`
  is then `rejected_sizing`, the shadow-portfolio bucket the live block already writes, so the
  outcome join is ticker + UTC day + decision.

A stale budget is logged as stale and never counted as an rg1 entry. One setting turns the column
off (`COUNTERFACTUAL_PARAMS["budget_shadow"]` in regime_engine.py).

## Scope it cannot see

Only candidates that reach the sizer. Earlier gates (the old BEAR/PANIC "Fix B" block, cooldowns,
selection guards, the score threshold, correlation) still filter first. rg1 measures the sizer's
gate, nothing upstream. The size rg1 would have bought is not simulated beyond the multiplier: the
judge uses each entry's shadow return, equal-weighted.

## Window and judge

- Logging starts with the first trading session after deploy (2026-12-28).
- JUDGE DATE: 2027-03-24 (60 trading sessions); outcomes complete 2027-04-22 (+20 trading days).
  KILL DATE for the column: 2027-04-22, after which the judge runs and the column is removed or
  kept by that session's finding.
- Unit: one rg1 entry per (ticker, UTC day). Independence: entries are clustered by day, so the
  test statistic is the mean over DAYS of each day's equal-weighted mean (a day is one draw).
- Horizon: shadow `+20d` `return_pct` (the shadow book's path-dependent exit, the same label the
  rule counterfactuals use); `+5d` reported as secondary, not judged.
- Costs: 0.10% per round trip deducted from every entry (spread + slippage on liquid names;
  stated, not fitted).
- Base rate: SPY's return over the same 20 trading days from each entry day. rg1 entries must beat
  BOTH cash (net mean > 0) and SPY (net mean minus SPY > 0) to be credited. Beating cash alone is
  beta the floor already buys more cheaply.
- Minimum sample: 15 distinct entry days. Fewer = INSUFFICIENT (no verdict; most likely if the
  engine leaves CRISIS within weeks, which is itself an answer about how slow it is).
- Significance: one-sided day-block bootstrap (10,000 draws, seed 20261224) on the excess over
  SPY; credited only if the 5% lower bound is above 0. One hypothesis, no variants: this is the
  only alternative tried on this axis (discount 1).

## PRIORS (stated before any row exists)

- P1 (35%): rg1 entries beat cash net of costs at +20d.
- P2 (20%): rg1 entries beat SPY over the same windows (the satellites have no validated edge).
- P3 (55%): at least 15 distinct rg1 entry days in the window (needs CRISIS / exposure <= 0 with
  budget > 0 to persist about a quarter of the window).
- P4 (60%): if P2 fails, the conclusion "rebound participation is the floor's job, not the
  satellites'" is the filed answer, and nothing about the engine's speed changes.

## What a pass would and would not permit

A pass permits a pre-registered PARAMETER proposal for the stock sleeve's regime source (regime
engine settings, not a risk limit), shipped as an EXPLORATORY experiment with its own kill date.
It does not permit changing drawdown halts, kill-switch levels or exposure caps: those stay with
the owner (wishlist.md).
