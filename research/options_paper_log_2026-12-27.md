# Log-only test of one sold-put rule, at real quotes (pre-registered 2026-12-27)

Written before the log exists, so before any of its data does. Asked for by the owner on 2026-12-27
("Draft it"), after the question why options lost money. It places no orders and changes no rule.

## Why

- Options lost $12,658 over the 376 closings read up to 2026-11-04. 78% of that was in trades closed within a
  day: exits in the first minutes, structures taken apart, double closes. Those causes have been repaired.
- What is left is whether the trade itself pays. A replay of 447 archived puts (Jul to Oct) says about even at
  the midpoint, and a loss at the full spread. Its best cell of 12 (no earnings report before expiry, no 21-day
  close) kept +$12 a contract at the midpoint once the stock's move was removed (95% -15 to 31), and +$1 at the
  bot's limit price.
- That replay had real quotes at entry only. The archive's names rotate, so every exit was a model price. The
  open question can only be settled forward.

## What is logged

Code: `server/optionsPaperLog.ts` (its header is the full rule). Each trading day after the chain archive has
published, up to 10 puts the bot's own selection would have sold that day (delta nearest -0.30, 30 to 50 days,
the live liquidity test). Names are drawn in an order fixed by the date and the name, never by price. One entry
per name per 5 days. Every open put is then marked once a day at its own closing bid and ask.

- `live`: today's exits (50% of the credit, a loss of 2x the credit, 21 days left, the close before a report).
- `hold`: 50% and 2x only, else held to expiry. This is the tested rule, on puts with no report listed before
  expiry. Puts with one are logged for comparison.
- Prices: midpoint, the bot's limit (30% of the half-spread worse than the midpoint, both ways), full spread.

## The one reading

Profit per contract of the tested rule at the LIMIT price with the stock's move removed, over puts whose expiry
has passed. Mean and 95% interval, resampling whole entry weeks.

- PASS: 900 or more such puts, and the interval is wholly above zero.
- Anything else is NOT PASSED, and the rule is dropped.
- Taken once, by the code, at 900 puts or on 2027-12-31, whichever is first. It then opens no new rows. Figures
  before that are interim and decide nothing.

900 comes from the replay's spread: about the number needed to tell $12 from zero.

A pass is permission to ask for a paper trial, not to trade. The rule was the best of 12 cells, so its replayed
$12 is likely too high.

## Prior, stated now

- 10% that it passes. Research on single-name puts finds little premium left after costs, and the replay's
  figure at this price was +$1.
- 85% that the midpoint beats the full spread by $20 or more a contract.
- 60% that `hold` beats `live` at the midpoint before the stock's move is removed; 35% after it is.

## Limits

- Alpaca's indicative quotes, not the consolidated best bid and offer. A quote is not a fill.
- One mark a day at the close: the live bot can act during the day. Rolls and the delta and gamma exits are not
  copied into `live`.
- The chain archive carries no open interest or volume, so a put passes the liquidity test on quote size.
- An earnings date the calendar does not list yet counts as no report.
- Dividends, interest, fees and early assignment are left out.
- A split or merger that ends the contract voids the row. Voids are counted.

## Data lifecycle

One file, `optionchains/paper_log/log.json`, rewritten once a trading day. About 400 bytes a put, at most 4,000
puts, so under 2 MB for the life of the test. Not compacted. It cannot be re-created, so it is kept.

## Off switch and rollback

`VOLTRADE_OPTIONS_PAPER_LOG=off` stops it at the next start. Reverting the pull request removes it; no trading code reads it.
