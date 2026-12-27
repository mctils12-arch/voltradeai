# Floor cap study (2026-12-21): what would a 1.25x or 1.0x cap on the floor have cost and saved?

Open question rs4 (open_questions.md 2026-12-16) and the owner's pending call (b) in wishlist.md ("floor: lower cap"). The 2026-12-16 reaction-speed study found the live floor rule loses LESS than SPY in long or violent falls and about the SAME or MORE in sudden falls from calm (2015, Jan 2018, Oct-Nov 2026), because a calm market puts it at its 1.5x cap. Five faster designs (F1-F5) were tried against the live rule and none beat it; this study does not re-test speed. It measures the other lever: how much leverage the rule is allowed to carry into a fall.

The cap is an EXPOSURE CAP: a risk limit under RULE REVIEW. Nothing in this study changes the live setting. The result is filed for the owner's decision.

Script: `scripts/floor_cap_study.py` (test: `test_floor_cap_study.py`). It reuses the reaction-speed study's simulator, tax model, whipsaw count, fall table and bootstrap unchanged, so the numbers are comparable row for row. Data: Yahoo chart API daily closes, SPY adjusted (total return) and ^IRX, the same source and format as `scripts/floor_study.py`, fetched 2026-12-22 ~02:40Z; inputs' sha256 in the JSON. Window ends 2026-12-21 (the 2026-12-16 study ended 12-15, so its V1 row is re-run here on the longer window, not copied).

## Pre-registration (written 2026-12-22 ~02:45Z, BEFORE the script was written or run)

**Designs (fixed now; 2 alternatives to the live rule, everything else identical: target 16%, 20-session sample sigma, band 0.10, 2 bp cost, T-bill + 1% financing above 1x):**
- **V1 (live):** E* = min(1.5, 0.16 / sigma_20).
- **C125:** E* = min(1.25, 0.16 / sigma_20).
- **C100:** E* = min(1.0, 0.16 / sigma_20). Never borrows.
- Benchmark **B0:** buy-and-hold SPY.

**Judged on:** exactly the reaction-speed study's metrics (max drawdown, Ulcer, Sharpe, log growth before and after tax with FIFO lots at 40.8% / 23.8%, losses carried forward, tax each 31 Dec; cuts below 0.75x and false exits), over 1993-2015 and **2016-2026 (out of sample)**, plus every SPY fall of 10% or more.

**Multiple testing:** these are the 6th and 7th alternatives tried against the live floor on this price history (F1-F5 before). The bootstrap's one-sided level is **0.05 / 7 = 0.71%**.

**Reading rule (NOT a ship rule; the decision is the owner's):** a cap "clearly wins" only on the reaction-speed study's own bar (OOS max drawdown ≥ 3 pp better, OOS after-tax growth ≤ 0.25 pp/yr worse, OOS Sharpe ≤ 0.02 lower, same three directions in 1993-2015, after-tax difference not significantly negative at 0.71%). Anything short of that is reported as a TRADE: X pp of drawdown for Y pp/yr of growth, which is a risk-appetite choice.

**PRIOR (stated before the run):**
1. Lower caps cut drawdown mainly in the sudden-from-calm falls: C100 loses about what SPY loses or less in 2015, Jan 2018 and 2026 (instead of more), C125 about halfway. In the long falls (2008, 2020, 2022) the cap barely matters because the rule is already below 1x there. 75%.
2. Out of sample, C125: max drawdown 1-3 pp better than V1, pre-tax CAGR 0.5-1.5 pp/yr lower; C100: max drawdown 3-6 pp better, pre-tax CAGR 1.5-3 pp/yr lower. 60%.
3. A lower cap binds more often, so exposure changes less often, so the after-tax cost is SMALLER than the pre-tax cost (fewer realised short-term gains). 60%.
4. Neither cap passes the reading rule's "clearly wins" bar: the 2016-2026 decade was mostly a calm bull market, where the cap is exactly what earns. 75%. The honest output is a price list: drawdown saved per pp/yr of growth given up.
5. In this sell-off (SPY 10-06 high → 12-15 low, −11.6%) the live rule loses about 12%, C125 about 10.5%, C100 about 9%. 55%.

## Results (run 2026-12-22 ~02:55Z; SPY 1993-02-01 → 2026-12-21, 8,531 sessions; 1.7 s)

Inputs: h_SPY.json sha256 687a688d…c0d2, h_IRX.json 35cd0cf0…1178 (full hashes in the JSON). The V1 row differs slightly from the 2026-12-16 table because the window now runs to 12-21 and the price file is a fresh pull.

### 1. Whole periods (FIFO tax, the pre-registered reading)

| 2016-2026 (out of sample) | CAGR | Sharpe | max DD | Ulcer | after tax | taxes / final wealth | mean exposure | trades / yr |
|---|---|---|---|---|---|---|---|---|
| SPY held | 14.21 | 0.705 | −33.7 | 6.93 | 13.29 (11.45 if sold) | 0 | 1.00 | — |
| **V1 live (1.5x)** | **14.80** | **0.797** | −19.5 | 6.88 | **8.97** | 43% | 1.17 | 22.8 |
| C125 | 13.73 | 0.787 | −19.5 | 6.51 | 9.57 | 28% | 1.05 | 14.6 |
| C100 | 12.41 | 0.773 | −19.2 | 6.02 | 9.44 | 18% | 0.90 | 7.9 |

| 1993-2015 | CAGR | Sharpe | max DD | Ulcer | after tax |
|---|---|---|---|---|---|
| SPY held | 8.95 | 0.411 | −55.2 | 16.83 | 8.57 |
| V1 live | 8.86 | 0.446 | −48.4 | 17.11 | 5.68 |
| C125 | 8.65 | 0.450 | −47.3 | 16.37 | 6.13 |
| C100 | 8.15 | 0.449 | −44.9 | 15.25 | 6.31 |

Bootstrap, after-tax growth vs V1, 2016-2026 (21-day blocks, 2,000 draws): C125 **+0.61 pp/yr** (95% −1.17 to +3.10, p(worse) 0.72); C100 **+0.47 pp/yr** (95% −3.14 to +4.05, p(worse) 0.69). Neither difference is distinguishable from zero.

**Post-hoc, highest-cost-first lots (reported, not used to read):** the ranking FLIPS. 2016-2026 after tax: V1 11.47, C125 10.88, C100 10.24 (SPY held 13.29; sold 11.45). 1993-2015: V1 7.08, C125 7.12, C100 6.94. So the lower caps' after-tax edge under FIFO is a lot-method effect: they trade less, and FIFO punishes trading most. A tax-aware seller keeps most of the live rule's extra pre-tax growth.

### 2. Every SPY fall of 10%+ (peak → trough, close to close; exposure at the peak in brackets)

| fall | SPY | V1 live | C125 | C100 |
|---|---|---|---|---|
| 1997 Oct | −11.2 | −12.3 (1.01) | −11.8 | −11.2 |
| 1998 Jul-Aug | −19.0 | −17.2 (1.50) | −16.7 | −15.5 |
| 1999 Jul-Oct | −11.7 | −12.0 (1.45) | −11.6 | −9.9 |
| 2000-2002 | −47.5 | −46.6 (0.56) | −45.6 | −43.2 |
| 2007-2009 | −55.2 | −36.3 (1.14) | −35.7 | −34.9 |
| 2015-2016 | −13.0 | −16.0 (1.21) | −14.8 | −12.4 |
| 2018 Jan-Feb | −10.1 | −12.8 (1.49) | −11.1 | −9.7 |
| 2018 Q4 | −19.3 | −17.5 (1.41) | −16.9 | −15.7 |
| 2020 Covid | −33.7 | −19.2 (1.22) | −19.0 | −18.3 |
| 2022 | −24.5 | −19.5 (0.94) | −19.5 | −19.2 |
| 2025 Feb-Apr | −18.8 | −17.0 (1.43) | −16.5 | −15.2 |
| **2026 Oct-Dec** | **−11.6** | **−11.5 (1.50)** | **−10.7** | **−9.2** |

The 2016-2026 maximum drawdown is the 2022 slide, where the rule was already below 1x at the peak (0.94), so no cap touches it. That is why neither cap moves the decade's max drawdown, while both lower every sudden-from-calm fall.

### 3. This sell-off and the rebound (simulated on the real closes; the live floor only existed from 11-06)

Exposure decided after each close: V1 1.50x through 10-29 (sigma_20 ~10%), 1.38x 10-30, 1.25x 11-04, **0.80x after the 11-05 close** (session 22 of the fall, SPY −5.9%), 0.69x 11-17, **0.50x 11-23**, 0.60x from 12-08 to today. C125 sat at 1.22x and C100 at 0.97x through October; from 11-05 on, all three are identical, because volatility was high enough that no cap bound.

| leg | SPY | V1 | C125 | C100 |
|---|---|---|---|---|
| 10-06 high → 12-15 low | −11.6 | −11.5 | −10.7 | −9.2 |
| 12-15 low → 12-21 | +6.6 | +4.0 | +4.0 | +4.0 |

**On "staying in":** the rule holds 0.60x through the rebound because the 20-day volatility still reads 26.7% (the large early-December days stay in the window). It adds back to about 0.7x only when sigma_20 falls under ~23%, i.e. once those days roll out of the window (early January if the market stays calm). Adding back slowly after a fall is built into the design, not a fault; it is the same property that made F1-F5 lose: every faster design paid for itself in false exits.

### 4. Reading against the pre-registered bar

Neither cap "clearly wins": both fail "OOS max drawdown ≥ 3 pp better" (C125 0.0 pp, C100 0.3 pp), and C100 also fails "Sharpe within 0.02" (−0.024). Every other condition holds for both, including after-tax growth (better, not worse, under FIFO).

**THE PRICE LIST (the decision is the owner's):**
- **C125:** gives up about **1.1 pp/yr pre-tax** (0.6 pp/yr after tax with tax-aware selling; FIFO: +0.6), same Sharpe (−0.01), same decade max drawdown; in sudden falls from calm it loses **1-2 pp less** (2015 −14.8 vs −16.0, Jan 2018 −11.1 vs −12.8, 2026 −10.7 vs −11.5); Ulcer 6.51 vs 6.88; a third fewer trades.
- **C100:** gives up about **2.4 pp/yr pre-tax** (1.2 pp/yr after tax with tax-aware selling; FIFO: +0.5); Sharpe −0.024; in sudden falls it loses about what SPY loses or less (2015 −12.4, Jan 2018 −9.7, 2026 −9.2), never more; Ulcer 6.02.

### 5. Priors

1. HELD. C100 at or under SPY in every sudden-from-calm fall; C125 about halfway; the long falls barely move.
2. HALF FAILED. The CAGR costs landed inside the stated ranges (C125 −1.07, C100 −2.39), but the OOS max-drawdown gains did not (0.0 and 0.3 pp, not 1-3 and 3-6): I did not check which fall set the decade's maximum. It was 2022, where no cap binds.
3. HELD, more strongly than stated under FIFO (a gain, not just a smaller cost); post-hoc, the effect depends on the lot method.
4. HELD (neither clearly wins), but for a different reason than stated: not because the cap costs after-tax growth, but because the decade's worst drawdown is a slow fall the cap never touches.
5. HELD (−11.5 / −10.7 / −9.2 vs predicted ~12 / ~10.5 / ~9).

### 6. What this does NOT change, and the bigger finding it repeats

Nothing live changed. The cap is an exposure cap (RULE REVIEW, the owner's). The finding the cap study repeats from 2026-12-16 matters more than the cap: **every floor variant trails simply holding SPY after tax by about 4 pp/yr under FIFO, and by about 0.7-2 pp/yr even with tax-aware selling and a final sale of the SPY position.** Under the REFOCUS goal ("beat the S&P after tax, risk-adjusted"), the floor buys a much better Sharpe and drawdown (−19.5 vs −33.7) and pays for it in tax. Paper pays no tax, so the bot's live line does not show this cost. That is rs3, which is measurement work with its own rules, not this session's.
