# Can direction be predicted on small stocks? Pre-registration (2026-12-29)

Tag: [RESEARCH]. Ladder gate 2 (SIGNAL) only. Nothing trades on it and no trading code changes.
Owner's question, verbatim: "but how does it know that it was the call and not how we do someing or are metrix are off". Asked whether to recheck the live calls and then test small stocks: "Yes, start both".
Written and committed before any result exists. The prices are only on the server (the 2016+ price panel), and the session that wrote this cannot read them.

## What the first study left open
`research/forecast_direction_study_2026-11-04.md` ran 13 of 14 registered tests on SPY, 15 ETFs and 20 large names. None beat the base rate. The live page mostly covers small, volatile names, which that universe does not contain. It also tried each signal alone and only in a straight line.

## Question
On US small stocks, delisted ones included, does anything known at decision time predict up or down better than how often such stocks rise anyway? If so, does it survive the cost of trading them?

## Data
The server's price panel: Alpaca consolidated daily bars from 2016-01-04, about 7,000 delisted symbols included, fewer than really delisted (survivorship-reduced, not free). Only derived statistics leave the server.

## Universes (decided each day from bars up to that day's close)
- **S, small stocks.** Raw close at least $1. Trailing 20-day dollar volume between $0.5 million and $20 million. At least 80 earlier bars. Daily volatility over the 20 earlier days at least 1%, which removes cash-like funds and shells. Symbol of 5 letters or fewer, no dot.
- **P, names like the page's.** The day's move at least 5% either way, raw close at least $5, at least 500,000 shares that day. Any dollar volume. Same history, volatility and symbol rules. This copies what puts a name on the forecast's candidate list.
- Funds, notes, warrants, units, rights and preferred shares are removed by the asset's name. A name that cannot be looked up is kept and counted.

## Targets
- **D1**: next close above this close. This is the page's own pre-open call.
- **D2**: next close above next open. This is the first move that can be traded, and it shares no price with the signals below except the gap.
- **W5**: close five sessions later above the next open.
A flat result counts as not up, as on the page. A stock that stops trading before the target counts as down 30% unless a merger or rename ended it (0%), the panel's standing rule.

## Signals (all known at the close of day t; the gap at the next open)
| id | signal | why it could work |
|---|---|---|
| F1 | today's return / its 20-day volatility | short-term reversal: people who need to sell pay for it |
| F2 | 5-day return, scaled the same way | slower reversal |
| F3 | F1 x log(today's volume / 20-day average) | big volume means news, which tends to continue; no volume means pressure, which reverts |
| F4 | largest daily gain of the last 20 days | lottery-like stocks are overpaid for |
| F5 | where the close sits in the day's range | end-of-day pressure |
| F6 | 20-day average overnight return minus intraday return | the two kinds of buyer persist |
| F7 | IWM's return today, scaled | small stocks react late to the market |
| G | the next opening gap, scaled (D2 only) | the first study's best idea: gaps fade |

Traits, not signals: log price, log volatility, log dollar volume.

## Models
Ridge logistic regression (penalty 1 on standardized inputs), and one gradient-boosted tree model with fixed settings: 150 trees, 15 leaves, learning rate 0.05, at least 2,000 rows a leaf, seed 7. No tuning. Refit once a year on everything whose outcome was known 10 sessions before January 1. Training rows are thinned to at most 500,000 by a fixed rule.

## Tests, 33 in all
| group | universe | tests | compared with |
|---|---|---|---|
| T0 traits | S | D1, D2, W5 (3) | constant up-rate |
| T1 to T7, each of F1 to F7 plus traits | S | D1 and D2 (14) | traits |
| T8 gap plus traits | S | D2 (1) | traits |
| T9 F1, F2, F4 plus traits | S | W5 (3) | traits |
| T10 all signals, logistic | S | D1, D2 with gap, W5 (3) | traits |
| T11 all signals, trees | S | D1, D2 with gap, W5 (3) | traits |
| T12 traits, all logistic, all trees | P | D1, D2 with gap (6) | constant up-rate for traits, traits for the rest |

"Constant up-rate" is the training years' own up-frequency of the same universe and target.

## Periods
Selection: decisions in 2018 to 2021. Holdout: 2022-01-01 to the panel's end. The holdout is not untouched: the weekly walk-forward has measured related scores over the same years. That is why a pass here is only provisional and must also hold on calls made after today.

## Pass marks, both fixed now
**Predicts**: on the holdout, a lower Brier score than the comparison, with a one-sided p under 0.05 / 33 = 0.0015, and also a lower Brier score in the selection years. The p comes from 10,000 resamples of 20-session blocks of whole days, so stocks that move together count once.

**Pays**: only looked at for a test that predicts. Each day buy the 5% of names with the highest predicted chance (at least 5 names), at the next open, and sell at the target close. After costs the average day must gain more than zero on the holdout with p under 0.0015, gain in the selection years, and beat buying the whole universe.

**Costs, per side**: the largest of the site's own volume-tier cost, half a cent over the price, and half the Abdi-Ranaldo spread over the last 60 days. There is no allowance for moving the price, so costs are on the low side. Selling short is reported but cannot pass, because borrowing small stocks is not priced here.

The verdict is one of: nothing predicts; something predicts but does not pay; something predicts and pays (provisional).

## What cannot be tested
- **News and social posts**: no archive of what was visible at the time before 2026.
- **Options flow**: the site's own chain archive starts in July 2026 and covers at most 120 names. Far too short.
- **Earnings dates and surprises**: past filing times exist at the SEC, but analyst estimates as of the day do not, for free. F3 stands in for news days. A filing-date test is a separate study.
- **Quotes**: daily bars only, so spreads are estimated, and prices within the day are not tested.
- **2010 to 2015**: not in the panel.

## Known weak points, stated before running
- D1 shares the close with F1, F2, F3 and F5. A last trade at the bid makes the next close look like a bounce. A D1 pass without a D2 pass is therefore read as bid-ask bounce, not skill.
- The gap test shares the open with D2 in the same way, so it needs the money test.
- Traits may well "predict" (small volatile stocks fall more often than they rise, with a few big gains making up for it). That can correct the page's "up" on every name. It is not a way to make money.

## Priors
- T0 traits beat a constant on D1: 85%. On D2: 85%. On W5: 80%.
- Any of F1 to F7 beats traits on D2 at the bar: 45%, most likely F1 or F3.
- Trees beat traits on D2: 55%.
- Anything pays after costs: 4%.
- The page's names (P) show a pass beyond traits: 25%.

## Afterwards
It runs once. A code change makes a new registered study; the result is not rerun until it looks better. A pass goes to a paper-only record on calls made after today before anyone relies on it.
