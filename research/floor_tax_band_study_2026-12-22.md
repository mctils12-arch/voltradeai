# Floor tax band study (rs6) — pre-registration 2026-12-22, result below

Open question rs6 (open_questions.md 2026-12-21): the volatility-managed floor trails holding SPY after tax in every variant tried, and the drag is turnover. 2016-2026 (floor cap study, same simulator): live floor 8.97%/yr after tax with FIFO lots (11.47% highest-cost-first) vs SPY held 13.29% (11.45% if sold at the end); taxes paid = 43% of final wealth at 22.8 trades a year. This study asks whether a sell band that waits before realizing a short-term gain closes part of that gap without giving back the floor's drawdown control, which is the point of the floor (REFOCUS: beat the S&P after tax, risk-adjusted, drawdown control as the edge).

Written BEFORE the script existed. Nothing here changes anything live: paper pays no tax, so even a clear winner would ship only as a shadow log or with the owner's word that after-tax growth is the live objective.

## Designs (fixed here, not tuned later)

All use the live rule's target E* = min(1.5, 0.16 / sigma_20), the same costs (2 bp per unit traded), financing, timing (the exposure held over r[i] is decided from closes up to rdays[i-1]) and tax model (FIFO lots on the exposure, 40.8% short-term / 23.8% long-term, losses netted and carried forward, tax paid each 31 Dec), imported unchanged from `scripts/reaction_speed_study.py`.

- **V1_live** — band 0.10 on every trade (the live floor).
- **T1_defer25** — band 0.10, EXCEPT a cut (target below held) whose sale would realize a positive short-term gain on the lots it sells needs |target − held| > 0.25.
- **T2_defer40** — the same with 0.40.

"Would realize a positive short-term gain": the units the cut would sell (held·W/P − target·W/P, W the account's after-tax wealth, P the SPY total-return index at the decision close), taken from the decision book's lots in the book's order (FIFO), sum to a gain > 0 across the lots held under 365 days. The decision book is the same lot ledger the measurement keeps; it starts fresh at each window's first session (1993 window: the first decision after the 20-day warm-up; 2016 window: 2016-01-04), as the measurement does, so a decision never reads a lot the measured account does not hold. Buys, cuts that realize a loss, and cuts that sell only long-term lots keep the 0.10 band.

Why this and not a cost-benefit rule: the textbook rule (sell iff the quadratic risk cost 0.5·sigma²·(held − E*)² over a horizon exceeds the tax) needs a horizon and the fraction of tax that deferral really saves, two free numbers; a fixed wider band is one number and two values of it are tried. This is alternatives 8 and 9 against the live floor on this history (F1-F5, C125, C100 before): Bonferroni 0.05 / 9.

## Judged on

Exactly the floor cap study's metrics: CAGR, Sharpe, max drawdown, Ulcer, after-tax log growth (FIFO, and liquidated at the end), taxes / final wealth, trades a year, cuts below 0.75x and false exits, 1993-2015 and **2016-2026 (out of sample)**, every SPY fall of 10% or more, and this sell-off (10-06 → 12-15) and its rebound.

## Reading rule

A tax band "clearly wins" only if ALL hold:
1. 2016-2026 after-tax growth (FIFO) ≥ V1 + 0.50 pp/yr;
2. 2016-2026 max drawdown no more than 1.0 pp worse than V1;
3. 2016-2026 Sharpe no more than 0.02 below V1;
4. 1993-2015 after-tax growth ≥ V1;
5. 1993-2015 max drawdown no more than 1.0 pp worse than V1;
6. bootstrap (21-day blocks, 2,000 draws) after-tax difference vs V1 2016-2026 significantly positive at 0.05 / 9 (p_one_sided_better < 0.0056).

Anything short of that is reported as what it is. Post-hoc and NOT used to read: the same designs with the decision book and the measurement both highest-cost-first (rs3 is still open: which lot method a real taxable account would use).

## Priors

1. T1 raises 2016-2026 after-tax growth (FIFO) by 0.3 to 1.0 pp/yr: 50%.
2. T1's 2016-2026 max drawdown is within 1 pp of V1: 60%. T2's is more than 1 pp worse: 50%.
3. Either design closes a third of the FIFO gap to SPY held (about 1.4 pp/yr) at the same drawdown (the rs6 prior was 50%): 25%.
4. Neither design clearly wins on the rule above (the bootstrap condition is hard at 0.05/9): 75%.
5. In this sell-off T1 loses more than V1, by 0 to 2 pp, because the 11-05 cut sold lots bought in the late-summer climb at a short-term gain: 55%.
6. Under highest-cost-first lots the bands add less than under FIFO (fewer cuts realize a gain): 70%.

## Result

(written after the run, below this line)
