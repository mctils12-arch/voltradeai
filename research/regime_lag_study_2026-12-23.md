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

## RESULT (run 2026-12-24 ~03:05Z, one look; engine PARAMS_VERSION 2026-11-23.1; Yahoo closes 2015-06-25 → 2026-12-23; `research/regime_lag_study_2026-12-23.json`)

Six SPY falls of 10%+ after the engine's first vol reading (2018 Jan, 2018 Q4, 2020, 2022, 2025, 2026). The 2026 rebound has only 6 sessions after the 12-15 close-to-close trough, so it is excluded from the rebound priors.

| fall | SPY | first exposure ≤ 0.5 | first exposure 0 (share of fall done) | first non-bull label | back ≥ 0.75 after trough (SPY from trough) | 60 sessions after trough: SPY / sat out ≤ 0.25 | overlay saved in fall / gave back in rebound |
|---|---|---|---|---|---|---|---|
| 2018 Jan-Apr | −10.2 | session 9, −10.1 | never (0.25 at trough) | CRISIS s10 | 36 sessions (+5.9) | +5.5 / 31 sessions | 0.0 / 4.7 pp |
| 2018 Q4 | −20.2 | s21, −5.9 | s27, −10.1 (0.50) | CRISIS s28 | 50 (+17.1) | +19.2 / 44 | 12.3 / 17.5 |
| 2020 Covid | −34.1 | s6, −12.1 | s15, −18.9 (0.55) | CRISIS s9 | 94 (+49.0) | +39.8 / 60 | 20.4 / 39.7 |
| 2022 | −25.4 | s18, −7.5 | s37, −8.4 (0.33) | BEAR s18 | 78 (+15.6) | +8.8 / 60 | 13.4 / 8.4 |
| 2025 Feb-Apr | −19.0 | s11, −6.6 | s17, −8.2 (0.43) | BEAR s16 | 42 (+20.8) | +25.0 / 32 | 12.0 / 21.1 |
| **2026 Oct-Dec** | **−11.6** | **s25, −3.7** | **s35, −7.7 (0.67)** | **CRISIS s36** | **not yet (still 0 on 12-23)** | +6.7 in 6 sessions, all sat out | 4.3 / 6.7 so far |

Priors, read mechanically by `judge()`:
- P1 HELD (70%): median share of the fall already done at the first exposure 0 = 0.53 (2026: 0.67, the latest of the six).
- P2 HELD (65%): median 44 sessions at ≤ 0.25 in the 60 after the trough; median SPY gain while sat out +16.6%.
- P3 FAILED (60%): the overlay did not save in every fall (2018 Jan: 0.0), and the give-back was LARGER than predicted, a median 1.59x the saving, not ≥ 0.5x. In 3 of the 4 falls where it saved, the 60-session give-back exceeded the saving (2018 Q4, 2020, 2025); only 2022, a slow bear with a weak first rebound, kept a net saving.
- P4 FAILED (55%): the label lags the first exposure cut by a median 8 sessions (not 10+); 2026 was the longest, 21.

What it means:
1. The engine is a slow-in gate, not a slow-out one. It starts trimming early (2026: 0.75 on 10-27 at SPY −1.2%, 0.5 at −3.7%) but reaches zero only after about half the fall is done, and then holds the satellites out for 2-4 months after the bottom. CRISIS is held by the realized-vol percentile's 20-day half-life (exit below the 0.85 percentile), and the trend label needs SPY back above its 120-240-day averages, so both sides of the add-back read the past.
2. As an SPY overlay over the full fall plus 60 sessions, that is a net LOSS in the median fall. The overlay overstates the effect (the multiplier sizes NEW satellite risk and sells nothing; the satellites are not SPY; and the satellites' score has no validated edge, 2026-11-06), so the honest reading is about beta, not alpha: while the engine is at 0, the book's only equity exposure is the floor.
3. Live check of that reading (no DIAG_TOKEN, so from /api/health's drawdown, $99,962 peak): 12-15 → 12-23 the account rose about +3.5% (−14.0% → −11.0%) vs SPY +6.7%, a ratio of about 0.52. That equals the floor's simulated 0.60x on 85% of equity (0.51) with the satellites contributing about nothing, as a blocked sizer predicts.
4. Two regime numbers disagree today: the risk budget (fast out, rises 0.1 a session) reads 0.75, and the engine's exposure multiplier reads 0. The satellite sizers apply the multiplier.

Not changed: nothing. The candidate (rg1 in open_questions.md) is a testable form for a later, separately pre-registered run. It is not tuned here on the history just looked at.
