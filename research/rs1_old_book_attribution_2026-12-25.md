# rs1 answered from a filed read: the old book's −15% (10-06 → 11-05) by sleeve (2026-12-25, edge routine)

Open question rs1 (open_questions.md 2026-12-16, repeated every night since): split the account's
loss from SPY's 10-06 high to the 11-05 close, the part lost under the OLD book before the
vol-managed floor existed, by sleeve. Ten nights called it blocked on DIAG_TOKEN. It was not
fully blocked. The 2026-11-06 loss-attribution build (experiments.md, the [RULE-REVIEW] entry
"Loss attribution: where the window's P&L came from", LIVE PREVIEW paragraph) ran the new
attribution module on a live `lots` diag read taken at **2026-11-06 00:01Z** over a **30-day
window**, i.e. 10-07 → the 11-05 close. That is rs1's window less 10-06, the day of SPY's high.
This note does the arithmetic on that filed read. No new data was fetched and no code changed.

PRIOR (rs1, written 2026-12-16 before this read): floor basket about 40%, options about 35%, the
rest satellites and fills.

## The numbers

Account: about $105,850 on 10-06 (reaction_speed_study_2026-12-15.md table, from logged diag
reads) → $89,888.90 at the 11-05 close (experiments.md 2026-11-06, Alpaca equity after the
overnight roll). Loss −$15,961 (−15.1%).

| bucket (attribution module, 11-06 read) | P&L | share of the account's loss | share of the attributed P&L | points of equity |
|---|---|---|---|---|
| floor basket rebalancing (QQQ/SMH/KWEB/VXUS + GLD, 205 trades) | −$8,308 | 52% | 63% | −7.9 |
| iron condors (24 lots) | −$3,022 | 19% | 23% | −2.9 |
| cash-secured puts (54 lots) | −$1,622 | 10% | 12% | −1.5 |
| other closed lots (stocks, other options) | −$264 | 2% | 2% | −0.2 |
| **attributed total** (realized −$13,381, open +$165, 288 lots) | **−$13,216** | **83%** | 100% | −12.5 |
| not attributed (see limits) | −$2,745 | 17% | | −2.6 |

RESULT vs PRIOR: options came in as expected (35% of the attributed loss). The floor basket was
larger than expected: 63%, not 40%. Satellites (stocks) were close to nothing, as a sizer blocked
for most of the window predicts.

## What it says about "how fast it reacted"

The old floor was not slow. It was the regime-gated basket (`_resolve_floor_regime`: BULL /
NEUTRAL / CAUTION / BEAR / PANIC from macro readings, confirmed over 3 cycles), and it traded 205
times in about 21 sessions, roughly ten orders a session. 73% of its realized loss came from exits
between 10:00 and 15:30 ET. That is the live version of what the backtests found for every
fast-reacting design (F1-F5 in reaction_speed_study_2026-12-15.md): cutting into each down day and
buying back into each bounce. The 2026-10-27 basket memo (research/floor_basket_decision.md) had
already measured the regime gating at about 6 points of CAGR a year in simulation, at the same
Sharpe. This read cannot prove every round trip was a sell-low/buy-high (the fill-by-fill pairing
was not in the read), so "whipsaw" is the consistent reading, not a measured one.

So the answer to the owner's question has three parts, all now measured:
1. The old book lost most of its 15 points through a floor that reacted fast and churned (about 8
   points) and options that bled (about 4.4 points), while SPY was down less than 6%.
2. The new floor (from 11-06) reacts slowly on purpose. It fell about 0.7x SPY into the 12-15 low
   and has risen about 0.5x SPY since (12-15 → 12-24: account +4.0%, S&P +7.8%; /api/health
   drawdown −10.6% from the $99,962 re-baseline on 12-25).
3. Faster rules than the new floor lost money out of sample (F1-F5). The one that came close was
   the 200-day trend halving (rs2), which is a drawdown-for-growth trade and the owner's call.

## Limits

- The attribution ruler is realized P&L on lots CLOSED in the window plus the unrealized P&L of
  positions open at its end. It is not the change in mark-to-market value. A lot opened before
  10-07 and closed inside the window carries its whole gain or loss since purchase. Positions open
  at both ends count only their total open P&L. That mismatch, fees, and the 10-06 session are the
  likely sources of the unattributed −$2,745. It was not split further.
- The read ran "no sector cache, no fill ledger yet" (its own words): the bucket split by
  instrument is reliable, the execution and slippage split was not available.
- SVXY was a floor ticker then; the read does not separate it from the basket.
- A token read of `/api/diag/attribution?days=` with an explicit 10-06 → 11-05 window would
  refine the shares. It would not change the ranking: the basket's −$8.3k is larger than both
  options buckets together, with room to spare for the unattributed $2.7k.
