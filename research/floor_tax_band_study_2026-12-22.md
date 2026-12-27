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

Run 2026-12-23 ~02:55Z on Yahoo daily closes (SPY adjusted, ^IRX), fetched this session, window to 2026-12-21; sha256 in `research/floor_tax_band_study_2026-12-22.json`. Script `scripts/floor_tax_band_study.py`, 6 tests in `test_floor_tax_band_study.py` (the 0.10 design equals the live simulator bit for bit; the decision book equals the measurement's ledger under FIFO and highest-cost-first; no decision reads the return it is held over; Bonferroni counts nine).

| 2016-2026 (out of sample) | CAGR | Sharpe | max DD | after tax FIFO | taxes / final wealth | mean exposure | trades / yr | cuts / false exits |
|---|---|---|---|---|---|---|---|---|
| SPY held | 14.21 | 0.70 | −33.7 | 13.29 (11.45 sold) | 0 | 1.00 | — | — |
| V1 live | 14.80 | 0.80 | −19.5 | 8.97 | 43.4% | 1.17 | 22.8 | 14 / 11 |
| T1 defer 0.25 | 15.19 | 0.81 | −20.2 | 9.38 | 42.4% | 1.19 | 16.7 | 11 / 10 |
| T2 defer 0.40 | 15.72 | 0.82 | −20.0 | **10.27** | 36.6% | 1.21 | 13.9 | 10 / 8 |

| 1993-2015 | CAGR | Sharpe | max DD | after tax FIFO | trades / yr |
|---|---|---|---|---|---|
| SPY held | 8.95 | 0.41 | −55.2 | 8.57 | — |
| V1 live | 8.86 | 0.45 | −48.4 | 5.68 | 24.3 |
| T1 | 9.06 | 0.45 | −48.5 | 5.92 | 18.7 |
| T2 | 9.40 | 0.47 | −47.9 | 6.51 | 17.0 |

Bootstrap, after-tax growth vs V1, 2016-2026: T1 +0.42 pp/yr (95% −0.05 to +1.65, p(better) 0.39); T2 **+1.30 pp/yr (95% +0.16 to +2.54, p(better) 0.0195)**. The bar was p < 0.0056 (0.05/9): T2 misses it.

Reading: **neither clearly wins.** T2 passes five of the six conditions (after-tax +1.30 out of sample and +0.83 in sample; max drawdown 0.47 pp worse and 0.54 pp better; Sharpe higher) and fails only the significance condition. T1 fails the +0.5 pp condition and significance.

Post-hoc, decision book and measurement both highest-cost-first (not used to read): V1 11.47, T1 11.20, T2 12.50 (sold at the end: 10.77 / 10.50 / 11.82 vs SPY 11.45); max DD −19.5 / −20.8 / −20.4. T2 keeps about 1.0 pp/yr; T1's gain disappears.

Where T2's gain comes from: about 0.9 of its 1.3 pp/yr is PRE-tax (CAGR 15.72 vs 14.80): it skips small trims that the live rule later buys back higher (3 fewer false exits out of sample), and holds 0.04x more exposure on average in a decade that rose. The rest is tax: 36.6% of final wealth paid vs 43.4%. So it is partly a slower-cutting rule, not only a tax rule.

Falls of 10%+: T2 lost more than V1 in 10 of 13 (worst: 2018 Q4 −19.9 vs −17.5, 1997 Feb −12.0 vs −10.0, 1999 −14.1 vs −12.0, **this fall −12.6 vs −11.5**; the long ones only slightly: 2000-02 −46.9 vs −46.6, 2008 −36.7 vs −36.3, 2022 −20.0 vs −19.5) and less in 3 (2020 −18.5 vs −19.2, 1997 Oct −11.7 vs −12.3, 2018 Jan −12.6 vs −12.8). In this fall T2 skipped the trims into 11-02 (live 1.38x) and 11-05 (1.245x), held 1.5x, then cut to 0.80x on the same day as the live rule (into 11-06); its later steps lag by one or two sessions. The rebound since 12-15 is identical (+3.97%).

Priors: 1 HELD (T1 +0.41); 2 half (T1 within 1 pp: held; T2 more than 1 pp worse: failed, −0.47); 3 held as a "no" (T2 closes 30% of the 4.3 pp FIFO gap, just under a third); 4 HELD (neither clearly wins); 5 FAILED as worded (T1 lost slightly LESS; the mechanism showed up in T2, −1.1 pp); 6 HELD (under highest-cost-first the bands add less).

Discount: nine alternatives now tried against the live floor on this history. T2 is the better of two values on one axis; its raw p is 0.0195, 0.18 after Bonferroni 9. In its favour: the direction is the same in both windows and in both lot methods, and the effect is structural (taxes and fewer small round trips; nobody is on the other side of a tax deferral). Against it: it lost more than the live rule in most sell-offs, which is the floor's whole point.

**Verdict: nothing ships.** It misses the pre-registered bar, paper pays no tax, and it slows small cuts in sell-offs, which is the opposite of the owner's 2026-12-15 concern. Filed as the best after-tax candidate so far (open_questions rs6; wishlist 2026-12-16 entry UPDATE 2026-12-22): the owner's call whether after-tax growth is the live objective that would justify a shadow log.
