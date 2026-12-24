# Regime engine lag study (2026-12-23): how fast did the satellites' gate react, and how slowly does it let them back?

Owner's question (2026-12-15): "it didn't seem like it reacted very fast ... how do you know how fast to react, versus staying in?"
The 2026-12-16 reaction speed study answered it for the FLOOR (85% of equity, `floor_vol_managed.py`) and
said in its Limits: "SPY only (the floor), not the satellites". This study covers the other half: the
regime engine (`regime_engine.py`), whose `exposure_multiplier` is the ONE regime multiplier every
satellite sizer applies (`REGIME_SIZING_DEFAULT "all"`; 0 = the stock sizer blocks every new entry,
`position_sizing.py`), and whose composite label gates options and selection.

## What was already seen before this was written (stated, so it is not mistaken for a test)

- Railway runtime log, 30 days (2026-11-24 → 12-24): the only REGIME-TRANSITION is
  `CALM_BULL -> CRISIS (as_of 2026-11-25; exposure 0, core 0.5, confidence 0.667)`.
- A replay of the live engine code on tonight's closes (Yahoo, via `regime_engine.build_inputs`)
  reproduces that transition date exactly, and shows the 2026 path: exposure 1.0 → 0.75 on 10-27
  (SPY −1.2% from its 10-06 high), 0.5 on 11-10 (−3.7%), 0.25 on 11-20 (−11.5%, the low),
  0 on 11-24; label CALM_BULL until 11-25; still CRISIS / exposure 0 on 12-23 with SPY −5.7% and
  VIX 15.7 (trend DOWN: SPY >1% under all four 120-240-day averages; realized-vol percentile 0.86,
  inside the CRISIS hold band). The risk budget (VIX level + term structure + trend + breadth)
  fell to 0.35 on 11-05 and is 0.75 on 12-23.
- No PAST fall has been looked at through the engine in this session.

## Pre-registration (written BEFORE scripts/regime_lag_study.py existed)

Data: the live code path — `regime_engine.build_inputs()` (SPY + 11 sector SPDRs + IWM, MDY, ^VIX,
^VIX3M), `signal_series`, `run_states`, `risk_budget_series`, default parameters, nothing changed.
Falls: every SPY fall of 10%+ close to close (the reaction study's `falls()` definition) whose peak
is on or after the engine's first day with a realized-vol percentile (`vol_pct` not None).
Timing: the state computed at the close of day i governs day i+1.

Per fall, measured (no parameter is chosen from them):
1. sessions from the peak, and SPY's drawdown, at the first exposure <= 0.5, the first = 0, and the
   first non-bull composite label;
2. exposure and composite at the trough;
3. after the trough: sessions until exposure is back >= 0.75, SPY's gain from the trough by then,
   and SPY's gain over trough → +60 sessions made while exposure was <= 0.25 ("rebound sat out");
4. an SPY OVERLAY (exposure x SPY daily return, 1-day lag) over peak → trough and trough → +60
   sessions, against SPY. The overlay is an upper bound on the engine's effect: the multiplier
   sizes NEW satellite risk, it does not sell held positions, and the satellites are not SPY.

Priors:
- P1 (70%): in the median fall the engine first reaches exposure 0 only after more than half of the
  peak-to-trough loss has happened.
- P2 (65%): in the median fall exposure stays <= 0.25 for 15+ sessions after the trough, during which
  SPY gains 5%+.
- P3 (60%): the overlay loses less than SPY peak → trough in every fall, and gives back at least half
  of that saving over trough → +60 sessions in the median fall.
- P4 (55%): the composite label lags the exposure multiplier's first cut by 10+ sessions in the
  median fall (the label is a slow 120-240-day ensemble; exposure also reads the fast legs).

Not done here, on purpose: no alternative engine design is run. The engine gates sleeves with no
validated edge (composite score v2 holds its measured anti-predictive terms neutral, 2026-11-06), so
faster re-entry cannot be judged on an SPY overlay, and nine alternatives have already been tried
against the floor on this history (Bonferroni 9). A candidate is filed as a testable form instead.
