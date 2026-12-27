# Reaction speed study (2026-12-15): how fast should the floor cut, and when should it stay in?

Owner's question, 2026-12-15, by voice: "it didn't seem like it reacted very fast ... how do you know how fast to react, versus staying in? Sometimes you get crazy drawdowns and have to walk away."

Script: `scripts/reaction_speed_study.py` (test: `test_reaction_speed_study.py`). Results: `research/reaction_speed_study_2026-12-15.json`. Data: Yahoo chart API daily closes, the same source and format as `scripts/floor_study.py` (SPY adjusted close = total return, ^IRX T-bill yield). Not committed; the JSON records each input's sha256.

## Pre-registration (written 2026-12-16 ~02:55Z, BEFORE the script was run)

**What reacts.** The floor is 85% of equity and is the only part of the book with a reaction rule: `E* = min(1.5, 16% / sigma_20)`, traded when it drifts more than 0.10 from the held exposure (`floor_vol_managed.py`). The regime engine's CRISIS reading (exposure 0.25) scales the satellites, not the floor; the floor's only other input is the flows multiplier (at most a cut). So "how fast the bot reacts" is, to first order, how fast a 20-day realized-volatility estimate rises.

**Designs (fixed now; 4 alternatives to the live rule, all with the live target 16%, cap 1.5, band 0.10, 2 bp cost, T-bill + 1% financing above 1x):**
- **V1 (live):** sigma = sample stdev of the last 20 daily returns.
- **F1 faster estimate:** sigma = EWMA of squared returns, lambda 0.94 (the RiskMetrics constant, not fitted).
- **F2 cut fast, add back slow:** E* = the lower of the rule on sigma_20 and the rule on an EWMA with a 5-session half-life (lambda 0.5^(1/5)). It cuts as soon as the fast estimate rises and adds back only when the slow one also allows.
- **F3 trend:** V1 x 0.5 while SPY closes below its 200-day average (Faber's 10-month rule in days).
- **F4 walk away:** V1, but once the strategy's own wealth is 10% under its high, exposure is capped at 0.5 until it is back within 5% of that high.
- Benchmark **B0:** buy-and-hold SPY.

**Judged on:** max drawdown, Ulcer index, Sharpe, log growth before and after tax (FIFO lots, 40.8% short-term / 23.8% long-term, net losses carried forward, tax paid each 31 Dec; buy-and-hold pays none until sold), and whipsaw (a "cut" = exposure falls below 0.75; a false exit = SPY is higher on the day exposure is restored to 0.75 than on the day it was cut). Windows: 1993-2015 and **2016-2026 (the out-of-sample read; the window of the repo's price panel)**. Every SPY fall of 10% or more (close to close) is tabled: how many sessions after SPY's peak each design first held < 0.75, and what each lost peak to trough.

**Ship rule (a design "clearly wins" only if ALL hold):** in 2016-2026 its max drawdown is at least 3 pp better than V1's, its after-tax log growth is no more than 0.25 pp/yr worse, its Sharpe is no more than 0.02 lower; the same three directions hold in 1993-2015; and its after-tax log-growth difference vs V1 is not significantly negative under a 21-day block bootstrap at the Bonferroni level for 4 tries (one-sided 1.25%). Even then it changes floor parameters only; risk limits (halts, kill levels, exposure caps) are the owner's.

**PRIOR (stated before the run):**
1. This sell-off: V1 held its 1.5x cap at SPY's 2026-10-06 high (calm September, sigma_20 near 10%), so the floor carried about 1.27x SPY-equivalent of the account into the fall. Its first cut came only around 2026-11-05 (about 22 sessions and -6% into the fall) and it reached about 0.5-0.7 near the 11-20 low. 75%.
2. Most of the account's loss since SPY's peak is NOT the floor's reaction speed: the account was already about -10% from its 2026-09 high on 10-15 with SPY 1% off its high, and lost another 10% from the re-baselined peak by 11-05 under the pre-REFOCUS design (basket floor, short puts). 85%.
3. Out of sample, F1 improves max drawdown by 1-3 pp at roughly equal Sharpe; F2 improves max drawdown by 3-6 pp but costs 0.3-0.8 pp/yr of after-tax growth through whipsaw; F3 cuts the slow bear (2022) and loses in the V-shaped falls (2018 Q4, 2020) with the most false exits and the worst tax drag; F4 sells near lows and re-enters late, the worst growth. 60% that NO design passes the ship rule; 30% that F2 passes; 10% another.
4. The honest answer to "how fast": no rule knows in advance whether a fall is a V or a slide; the measurable trade-off is drawdown saved vs. false exits paid, and a faster volatility estimate is the cheapest place on that curve. 70% that is what the table shows.

## Results (run 2026-12-16 ~03:05Z; SPY 1993-02-01 → 2026-12-15, 8,500 sessions; 2.9 s)

### 1. This sell-off: where the account's loss came from

SPY (price) closed 779.09 at its 2026-10-06 high and 688.57 on 12-15: **−11.6%** (S&P 500 7,819 → 6,893). The account's real high-water mark is $111,041 (2026-08-08; wishlist.md 2026-11-22); the "−14%" on /api/health is measured from **$99,962, a paper re-baseline** (the auto-resume re-baselined Node's peak; experiments.md 2026-11-10 KNOWN BROKEN #49 trace). Against the real high the account is about −22.6%. Equity readings are the ones earlier sessions logged from the diag probes (this session had no DIAG_TOKEN; readings cited by date in experiments.md):

| leg | account | SPY | what was running |
|---|---|---|---|
| 10-06 → 10-15 (~$105.8-105.9k → ~$99.7k, −10% kill latch) | **−5.9%** | −0.9% | old design: regime-gated QQQ/SMH/KWEB/VXUS + GLD basket, short puts |
| 10-19 → 11-05 ($99,962 re-baseline → $89,848, −10% kill again) | **−10.1%** | −4.4% | old design (entries live again from 11-04) |
| 11-05 → 12-15 ($89,848 → ~$85,967) | **−4.3%** | −6.1% | REFOCUS: vol-managed SPY/SSO floor, regime budget, kill at −20% |
| **10-06 → 12-15** | **−18.9%** | **−11.6%** | |

PRIOR 2 HELD: about 15 of the 19 points were lost before the new floor existed, mostly while SPY was down less than 5%. That part is not reaction speed; it is the old book (the 2026-11-04 options-bleed study: 74% of option losses were fills and rule friction, no edge underneath; a 65% tech/semis basket on tech-led down days). Since the new design went live the account has fallen about 0.7x as much as SPY.

PRIOR 1 WAS ABOUT A FLOOR THAT DID NOT EXIST YET: the simulated live rule held 1.5x from September to 10-29 (sigma_20 near 10%), but the live floor only started on 11-06, at 0.80x. The simulation tracks the live floor: it reads 0.797 after the 11-05 close (live bought SPY at 0.80x on 11-06), 0.69 on 11-17 and 0.50 on 11-23 (live sold on 11-20 and 11-24, ending at 0.51x; open_questions.md 2026-11-25).

**How fast the live rule reacted (simulated on the real closes):** 1.50x until 10-29, 1.38x on 10-30 (SPY −3.0%), 1.25x on 11-04, **0.80x after the 11-05 −4.4% day** (SPY −5.9%), 0.69x on 11-17, **0.50x on 11-23** (after the 11-20 low, −11.5%), 0.60x from 12-08. Below 0.75x only on session 30 of the fall. A 20-day window needs about a week of large moves before it registers them, and on a sudden fall from calm the rule enters the fall leveraged.

### 2. Every SPY fall of 10%+ since 1993 (peak → trough, close to close)

| fall | SPY | live V1 | F1 EWMA | F2 fast/slow | F3 trend | F4 walk away | V1 first < 0.75x |
|---|---|---|---|---|---|---|---|
| 1998 Jul-Aug | −19.0 | −17.2 | −16.3 | −15.4 | −14.7 | −15.7 | session 20, SPY −8.6% |
| 2000-2002 | −47.5 | −46.6 | −42.7 | −43.3 | −33.3 | −28.3 | already 0.56x at the peak |
| 2007-2009 | −55.2 | −36.3 | −34.5 | −36.6 | −25.3 | −30.1 | session 25, −5.4% |
| 2015-2016 | −13.0 | −16.0 | −16.1 | −15.3 | −13.3 | −12.1 | session 27, −8.5% |
| 2018 Jan-Feb | −10.1 | −12.8 | −12.9 | −11.2 | −12.8 | −12.0 | never |
| 2018 Q4 | −19.3 | −17.5 | −19.0 | −18.2 | −14.9 | −9.8 | session 29, −7.4% |
| 2020 Covid | −33.7 | −19.2 | −19.2 | −16.0 | −16.6 | −19.2 | session 6, −12.1% |
| 2022 | −24.5 | −19.5 | −19.6 | −19.4 | −15.4 | −16.8 | session 28, −7.8% |
| 2025 Feb-Apr | −18.8 | −17.0 | −17.0 | −15.5 | −14.1 | −15.4 | session 31, −12.2% |
| **2026 Oct-Nov** | **−11.5** | **−11.9** | −12.6 | −11.1 | −10.7 | −11.9 | **session 30, −6.0%** |

(Four short falls in 1997, 1999 omitted: V1 never cut below 0.75x in them; full rows in the JSON.) Median V1 lag where it cut: **27 sessions, SPY about −8%**. The live rule loses LESS than SPY in long or violent falls (2008, 2020, 2022) and about the same or MORE in sudden falls from calm (2015, 2018 Jan, 2026), because calm markets put it at 1.5x.

### 3. Faster designs, judged whole (FIFO tax, the pre-registered reading)

| 2016-2026 (out of sample) | CAGR | Sharpe | max DD | Ulcer | after-tax growth | cuts / false exits |
|---|---|---|---|---|---|---|
| SPY | 13.70 | 0.682 | −33.7 | 6.93 | 12.84 (11.03 sold) | — |
| **V1 live** | **14.50** | **0.781** | −19.5 | 6.87 | **8.67** | 14 / 11 |
| F1 EWMA | 12.81 | 0.705 | −20.1 | 7.03 | 7.66 | 10 / 9 |
| F2 fast/slow | 13.01 | 0.736 | −20.1 | 6.75 | 7.75 | 23 / 19 |
| F3 trend | 13.55 | 0.782 | **−16.6** | 6.66 | 8.26 | 27 / 24 |
| F4 walk away | 10.56 | 0.630 | −19.2 | 6.65 | 6.68 | 9 / 9 |

| 1993-2015 | CAGR | Sharpe | max DD | after-tax |
|---|---|---|---|---|
| SPY | 8.95 | 0.411 | −55.2 | 8.57 |
| V1 live | 8.86 | 0.446 | −48.4 | 5.68 |
| F1 | 9.23 | 0.479 | −43.5 | 6.21 |
| F2 | 8.52 | 0.444 | −45.0 | 5.07 |
| F3 | 8.58 | 0.466 | **−33.7** | 5.45 |
| F4 | 6.96 | 0.387 | −30.6 | 4.62 |

Bootstrap, after-tax growth vs V1, 2016-2026 (21-day blocks, 2,000 draws): F1 −1.02 pp/yr (95% −2.45 to +0.14), F2 −0.92 (−2.48 to −0.19), F3 −0.42 (−2.78 to +0.95), F4 −2.00 (−5.79 to +0.60). None is significantly worse at the Bonferroni level; none is better.

**SHIP RULE: no design passes.** Every alternative fails the out-of-sample drawdown test (none is 3 pp better than V1; F3 is the closest at 2.9 pp) and the out-of-sample after-tax growth test. PRIOR 3: the "60% no design passes" branch held; F2 did not pass; F3 behaved as predicted on drawdown but its whipsaw and tax cost were smaller than predicted; F4 was the worst, as predicted.

### 4. Post-hoc sensitivities (not pre-registered; reported, not used to choose)

- **Lot choice matters more than design.** Selling highest-cost lots first (instead of first-in-first-out), 2016-2026 after-tax growth: V1 **11.20%** (10.55% if sold at the end) vs FIFO 8.67%; SPY 12.84% (11.03% sold). V1 stays the best design under either lot method (F1 10.19, F2 9.95, F3 9.93, F4 8.58). With tax-aware lots the live rule's after-tax shortfall to holding SPY is about 0.5 pp/yr if both are sold at the end, 1.6 pp/yr if neither is. That agrees with the 2026-11-19 base study (about 1.4-1.8 pp/yr).
- **Band width (live rule):** 2016-2026 after-tax FIFO 8.37 / 8.67 / 9.19 / 9.64% for bands 0.05 / 0.10 / 0.20 / 0.30 (trades a year 44 / 23 / 11 / 7); with highest-cost-first lots 10.89 / 11.20 / 11.20 / 11.34. Max drawdown −20.7 / −19.5 / −22.0 / −20.1. A wider band is mostly a FIFO-tax fix; with tax-aware lots it buys almost nothing, and it slows the cut the owner asked about.

### 5. The answer to "how fast to react vs. stay in"

- No rule knows on day 3 whether a fall is a V (2018 Jan, 2020's rebound, 2025) or a slide (2000, 2008, 2022). Reacting faster cuts the slides and pays for it in the Vs: F2 cut 23 times in 2016-2026 and 19 of those were bought back higher. Across all four alternatives, faster reaction lowered drawdowns in 1993-2015 and did not pay out of sample. PRIOR 4 held.
- The cheapest point on that curve is roughly where the live rule already sits. Its weak spot is the one this fall exposed: it is levered (1.5x) in calm markets, so a sudden fall from calm hits it harder than SPY for the first 4-6 weeks.
- "Walk away after a crazy drawdown" (F4) was the worst design: it sells near lows and comes back late (median false exit cost 11 points). The account already has this rule in another form, the −20% kill switch, which forces reduce-only at a low.
- What would have helped THIS fall most was not speed: about 15 of the 19 points were lost by the old book before the market fell 5%.

## Limits

Daily close-to-close simulation, no intraday stops; SPY only (the floor), not the satellites; financing T-bill + 1%, 2 bp costs; taxes federal top rate + NIIT, no state, dividends untaxed for all designs (paper receives none); tax lots are taxed only at band trades, not on the simulation's daily-constant exposure drift. The 2026 account legs use logged diag readings, not a fresh read (no DIAG_TOKEN this session); sleeve-level attribution (loss_attribution, signal_attribution, decision journal probes) was NOT read and is owed. Five designs tried: any edge quoted is discounted for N = 4 alternatives.

## Addendum 2026-12-17: one forward-looking design, F5 implied-volatility cut (pre-registered ~03:10Z, BEFORE the script ran)

**Why this one.** Section 5 named the live rule's weak spot: a sudden fall from calm, entered at the 1.5x cap, because a 20-day window needs a week of large moves to register them (2015, 2018 Jan, 2026: V1 lost more than SPY). Every F1-F4 design still reads only past returns. The VIX is the market's own forward 30-day volatility and jumps on day 1 of a shock, so it is the theory-motivated candidate for exactly that failure (Moreira-Muir vol management; Carr-Wu variance risk premium). One design only, fixed here; it makes 5 alternatives tried in total, so the bootstrap bar becomes Bonferroni 5 (one-sided 1.0%).

**F5:** E* = min(rule(sigma_20), rule(0.8 x VIX_close / 100)), the same rule, target 16%, cap 1.5, band 0.10, costs and financing as V1. It only ever CUTS relative to V1 (min); it adds back when both allow. The 0.8 is the textbook long-run ratio of S&P realized to implied volatility (VIX averages ~19.5, realized ~15.5), not fitted here. Decision at close t uses VIX at close t (published at the close; no lookahead), held over t -> t+1.

**Data (the only sources this routine could reach, 2026-12-17):** FRED SP500 (S&P 500 price index, no dividends, 2016-12-19 -> 2026-12-16; FRED serves only 10 years), FRED VIXCLS, FRED DTB3 (3-month T-bill). The study's Yahoo inputs were refused (HTTP 429) and the repo's Alpaca price panel needs keys this session does not hold. So this addendum has an OUT-OF-SAMPLE LEG ONLY (2017-2026); the ship rule's 1993-2015 direction checks CANNOT be run and F5 CANNOT pass the ship rule from this run, whatever it shows. V1 is re-simulated on the same FRED price series so the comparison is like for like (price return understates both designs' growth by the dividend yield equally; the after-tax model taxes no dividends for anyone, as before).

**Judged on (2017-01-01 -> 2026-12-16):** max drawdown, Ulcer, Sharpe, after-tax log growth (FIFO, same tax model), whipsaw (cuts below 0.75x and false exits), every 10%+ fall in the window (V1/F5 loss, sessions to first < 0.75x), the 2026 path, and the 21-day block bootstrap of after-tax growth F5 - V1.

**PRIOR (stated before the run):**
1. In this fall F5 goes below 0.75x weeks before V1: VIX was above 20 from about late October, so 0.8 x VIX >= 16% and F5 sat near or below 1.0x before the 11-05 day. 80%.
2. F5 lowers 2017-2026 max drawdown by 1-4 pp (the 2020 and 2026 falls) and lowers the 2018 Jan / 2026 "sudden fall from calm" losses. 65%.
3. F5 costs after-tax growth: VIX sits above realized most of the time (the variance risk premium), so F5 holds less than V1 in ordinary markets; -0.3 to -1.2 pp/yr vs V1. 75%. 
4. Out-of-sample ship conditions (3 pp drawdown AND after-tax within 0.25 pp AND Sharpe within 0.02): 75% that F5 fails at least one, most likely after-tax growth. Even if it meets all three, it is NOT shippable from this run (no in-sample leg).

### Addendum results (run 2026-12-17 ~03:20Z; S&P 500 price index 2017-01-03 -> 2026-12-16, FRED; `research/reaction_speed_vix_2026-12-17.json`)

| 2017-2026, price return | CAGR | Sharpe | max DD | Ulcer | after-tax (FIFO) | mean exposure | trades/yr | cuts / false exits |
|---|---|---|---|---|---|---|---|---|
| S&P 500 held | 12.12 | 0.579 | −33.9 | 7.70 | 11.44 | 1.00 | 0 | — |
| V1 live | 12.67 | 0.663 | −20.2 | 7.56 | 7.36 | 1.17 | 24 | 13 / 11 |
| F5 VIX cut | 10.49 | 0.590 | −20.7 | 7.39 | 5.89 | 1.06 | 38 | 24 / 19 |

Bootstrap, after-tax growth F5 − V1: **−1.47 pp/yr** (95% −3.33 to −0.23; one-sided p 0.067, above the Bonferroni-5 bar of 0.01, so "not significantly worse" by the study's own test, but every point estimate is worse).

| fall (S&P price) | S&P | V1 | F5 | first < 0.75x: V1 / F5 |
|---|---|---|---|---|
| 2018 Jan-Feb | −10.2 | −12.9 | −11.6 | never / session 6 |
| 2018 Q4 | −19.8 | −19.1 | −17.5 | 29 / 25 |
| 2020 | −33.9 | −19.1 | −18.8 | 6 / 6 |
| 2022 | −25.4 | −20.2 | −20.7 | 28 / 13 |
| 2025 | −18.9 | −17.0 | −15.8 | 31 / 31 |
| **2026 (10-06 → 12-15)** | **−11.8** | **−11.1** | **−11.7** | 29 / 22 |

**This fall, day by day:** F5 was already off the cap at the top (1.28x vs 1.50x, VIX 15 x 0.8 = 12% vol), dropped to 1.0x on 10-16 when the VIX hit 20, and held 1.0-1.2x through October while V1 sat at 1.5x. It still lost as much: the S&P bounced (10-20/21, 10-27/28, 11-04) and F5 added back into each bounce, then took the 11-05 −4.4% day at 1.2x against V1's 1.24x. Both ended at about 0.5x.

**Verdict against the prior:** (1) HELD — F5 cut about two weeks earlier in this fall; (2) FAILED — it did not lower the 2017-2026 max drawdown (−20.7 vs −20.2) and lost as much in this fall; (3) HELD in direction, worse than the range (−1.47 pp/yr vs the −0.3 to −1.2 predicted); (4) HELD — fails three of the out-of-sample ship conditions, and had no in-sample leg anyway. **F5 dies; no change.** Five designs have now been tried against the live rule; none beats it.

**What this adds to the answer.** The VIX is the fastest honest alarm there is, and in this fall it rang two weeks before the 20-day window did. Acting on it bought nothing, because a fall that moves in steps with rebounds between them (like this one) makes an early cutter buy back into each bounce: F5 traded 38 times a year and made 19 false exits in ten years. Reacting faster only pays in a fall that keeps going without bounces, and nothing seen on day 3 says which kind it is.
