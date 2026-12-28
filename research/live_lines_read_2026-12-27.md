# Live vs backtest from the bot's own log lines, 2026-11-30 → 2026-12-24 (edge routine, 2026-12-27)

## Prior (written before scripts/live_lines_read.py was first run on the saved rows)

I had already seen the raw lines in the connector's output, so this is not a blind test; it records what I expect the
summary to say before computing it.

- P1 (90%): the vol-managed floor tracks its own rule within ±0.5 pp over every 20-session window (the
  FLOOR-TRACKING line's own worst window). Live = backtest for the floor; no divergence to chase.
- P2 (75%): the account's beta to SPY over the window is 0.45-0.65, i.e. close to the floor's equity exposure
  (0.43-0.64x), because the satellites are blocked (regime CRISIS, exposure 0) and options logged $0.
- P3 (70%): up-capture and down-capture are both about the same number (≈ beta): the bot is not reacting
  asymmetrically inside this window; it just holds less SPY. The rebound shortfall is the exposure level, not timing.

## Result (scripts/live_lines_read.py on research/live_lines_2026-12-24.json; 19 sessions, 2026-11-30 → 2026-12-24)

Source: the bot's own `[BOT] DAILY-LINE` and `[BOT] FLOOR-TRACKING` lines in Railway's runtime log, read with the
Railway connector (RailQL, read-only, 30-day retention back to 2026-11-28). No DIAG_TOKEN, no variables read.

| | value |
|---|---|
| account, compounded | +1.18% |
| SPY (price), compounded | +1.55% |
| account − SPY | −0.37 pp |
| beta of account on SPY (daily OLS) | 0.49 |
| up-day capture (12 days) / down-day capture (7 days) | 0.51 / 0.48 |
| floor held / target, equity terms, mean | 0.50x / 0.49x |
| options P&L logged | $0 every session |
| floor vs its own rule: worst single session | 0.09 pp |
| floor vs rule: worst 20-session window (bot's own) | +0.42 pp (limit 3 pp) |
| floor drawdown leg | −5.99% with 34 of 63 sessions in the window (limit −14.64%) |
| rebalance sessions | 2 in 20 (study pace 1.9) |
| rollback trigger | undetermined (tracking leg not met; drawdown window fills ~2027-02-05) |
| regime engine | still CRISIS, exposure 0, since as_of 2026-11-25 (no REGIME-TRANSITION since 11-27) |
| since the 05-06 re-base (bot's line) | account −16.26% vs SPY +0.86% |

All three priors held. P1: the floor IS its backtest — live tracking error is a tenth of a point a session and
turnover is at the study's pace, so there is no live-vs-backtest divergence on the floor to chase (HONESTY METRIC
clean for #1634). P2/P3: the whole account behaved as half an SPY: beta 0.49, captures symmetric (0.51 up, 0.48 down).
The bot is not reacting late or early inside this window; it simply holds about half the market, which is the rule's
answer at sigma20 21-26%, with satellites blocked by the regime engine and options idle.

What this adds to the owner's question (no new decision): in the rebound since 12-15 the account gets about half of
each SPY day, both ways. The filed answers stand — the add-back speed is the vol rule's (rs4 cap study), the
satellites' 0 is the regime engine's slow re-entry (regime lag study 2026-12-23, rg1 shadow judged 2027-03-24), and
the −16% since May is the pre-REFOCUS book (rs1, 2026-12-25), not the current rule.

## Limits

- 19 sessions; a descriptive read of logged numbers, not a test. Captures over 12 / 7 days are noisy.
- DAILY-LINE's account return is Alpaca's equity change (it agrees with Alpaca's close within 0.04 pp on every line).
- The 30-day log retention means a session that wants a longer window must save these rows each month (this file is
  the first saved window).
