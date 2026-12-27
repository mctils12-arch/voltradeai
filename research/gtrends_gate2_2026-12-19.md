# Google Trends gate 2, data-proxy half: does brand search track reported revenue? (gt1)

Pre-registered 2026-12-20 ~02:45Z (Sat 2026-12-19 21:45 ET), BEFORE any Trends
or revenue number was pulled. Script: `scripts/gtrends_revenue_gate2.py`.
Routine: voltrade-edge, option (b) LADDER PUSH (open_questions.md 2026-12-19 gt1).

## Why this test, and what it can and cannot show

The Trends root is `gate1_pending` (30 production nights of access, judged
from 2027-01). Gate 1's *stability* half passed in July (cross-pull r 0.998).
gt1 asks the question that decides whether the root is worth those 30 nights:
does a brand's search interest move with the company's actual sales? That is a
check of the reading against an external ground truth (reported revenue), so it
is the DATA-vs-truth step that feeds gate 2. It makes NO return claim. The
return half of gt1 (pre-report search change vs post-report return) needs a
daily price panel this session cannot reach (Yahoo 429, no Alpaca keys) and is
not run.

## Data

- Search: Google Trends via pytrends, `today 5-y` (weekly), geo US, one term
  per request, the 20-brand panel of `gtrends_archive_job.PANEL` unchanged.
  Pulled after 23:00 ET (outside the nightly archive window). Spacing 5 s; stop
  at the first 429.
- Revenue: SEC XBRL companyfacts (us-gaap `Revenues`,
  `RevenueFromContractWithCustomerExcludingAssessedTax`, `SalesRevenueNet`,
  first concept with data wins, per company), 3-month duration facts
  (80-100 days) from 10-Q/10-K; fourth fiscal quarter derived as FY minus the
  three quarters inside the same FY when not reported directly. Deduplicated by
  (start, end), latest filing wins (restated values are later filings; this is a
  contemporaneous correlation, not a trade, so restatement lookahead does not
  bias it toward a trading claim).
- Join: a fiscal quarter's search level = mean of the weekly index for weeks
  whose start falls inside [period start, period end]; needs >= 10 weeks.
  YoY = log(level_q / level_{q-4 quarters}) for search and for revenue, where
  q-4 is the same fiscal quarter a year earlier (end dates 350-380 days apart).

## Statistics (two, so Bonferroni alpha = 0.05 / 2 = 0.025)

1. PRIMARY — pooled Spearman r of search YoY vs revenue YoY over every
   (company, quarter) point. Base rate: the same statistic with the search
   series of one company paired with the revenue of another, at matching
   calendar quarters (10,000 random derangements of the term-to-company map).
   This removes the claim that "everything went down together" (2022-23
   consumer slowdown) is brand signal.
2. SECONDARY — the same, after subtracting each calendar quarter's
   cross-sectional median from both YoY series (the version a stock-selection
   use needs: does the brand whose search grew faster than peers also grow
   revenue faster than peers?). Permutation as above.

Also reported (descriptive, not tested): per-company Spearman r for companies
with >= 8 points, and the share of them that are positive.

## Pass rule (gate-2 data-proxy half)

PASS iff primary r >= 0.30 AND its permutation p < 0.025 AND secondary r > 0
with permutation p < 0.025. Otherwise FAIL, with the layer of death logged
(DATA-vs-truth: the reading does not track the thing it is meant to proxy).
A FAIL on access (fewer than 16/20 terms pulled) is INCONCLUSIVE, not a death.

## Priors

- gt1's filed prior: 60% that pooled r >= 0.3 (consumer brands; Da, Engelberg
  and Gao 2011 found search volume leads sales-related news for retail names).
- Mine, before data: 55% primary r >= 0.3; 35% the secondary (peer-relative)
  r is positive at p < 0.025 — the panel is small (~20 firms x ~13 YoY
  quarters) and several brands are dominated by one-off events (Peloton's
  collapse, WW's bankruptcy) that move both series and will carry the pooled
  number but not necessarily the peer-relative one. Overall PASS prior: 30%.
- Known biases stated in advance: the panel was picked in 2026-07 from listed
  names (survivorship: brands that died are absent, which flatters fit if
  anything); brand words can collide with other meanings ("crocs", "chewy",
  "figs", "purple mattress" less so) — collisions add noise, biasing toward
  FAIL.

## Result

(appended below after the run; nothing above this line edited after data)

### Run 2026-12-20 02:47-02:52Z (search pulled 20/20 in 2 min, no 429; the
production archive night had already run 21:04-21:06 ET, status ok)

Pre-data amendments, made after the SEC pull and BEFORE any search number was
seen (stated so they cannot be mistaken for tuning): (1) revenue tags are merged
per period instead of "first tag with data wins" — FIGS, GRPN, WW and PTON
switched tags mid-sample and the first rule dropped years of their data;
(2) one row per quarter end, the period closest to 91 days (WW's 2025
fresh-start accounting filed a predecessor and a successor period ending
the same day); (3) SEC needs an e-mail user agent (403 otherwise).
Coverage: 19 of 20 (Olaplex has no current SEC ticker entry — a delisted
name, the survivorship the pre-registration named), 277 company-quarters.

| statistic | r | n | base rate (derangement) mean / 95th pct | p |
|---|---|---|---|---|
| PRIMARY pooled Spearman, search YoY vs revenue YoY | **0.430** | 277 | −0.006 / 0.171 | < 0.0001 (0 of 10,000) |
| SECONDARY peer-relative (quarter median removed) | **0.415** | 277 | −0.022 / 0.165 | < 0.0001 |

VERDICT: **PASS** by the pre-registered rule (r ≥ 0.30, p < 0.025, peer-relative
r > 0 at p < 0.025). 14 of 19 companies positive on their own (BARK 0.85,
REAL 0.84, PTON 0.65, SFIX 0.65 … LOVE −0.44, SG −0.20, BYND −0.14, FIGS −0.13,
WW −0.07). Priors: gt1's 60% (r ≥ 0.3) held; my 35% on the peer-relative
statistic was too low.

Post-hoc robustness (NOT part of the rule, run after seeing the verdict):
leaving out any one company, pooled r stays ≥ 0.382 (lowest without BARK);
quarters ending before 2025: 0.524 / 0.516 (n 145); from 2025: 0.340 / 0.284
(n 132) — weaker in the recent half, still positive.

What this does and does NOT mean: brand search tracks a company's sales growth
at the same time, also relative to peers. It does NOT show the market misses
it — sales are reported, and analysts may see the same search data. That is
the return half, and it needs prices.

## Addendum A — pre-registered 2026-12-20 ~02:55Z, BEFORE running: acceleration

A level match can be priced in: anyone extrapolating last quarter's growth gets
most of it. The question a trade needs is whether search tells you the
CHANGE in growth before the report. Search for a quarter is complete the day
the quarter ends; revenue is reported 4-8 weeks later.

- Statistic (one): for each company and consecutive fiscal quarters
  (end dates 80-100 days apart), Δs = search YoY(q) − search YoY(q−1) and
  Δr = revenue YoY(q) − revenue YoY(q−1); each calendar quarter's
  cross-sectional median removed from both (peer-relative); pooled Spearman;
  base rate = the same derangement permutation, 10,000.
- Rule: SUPPORT if r > 0 and p < 0.0167 (Bonferroni over the three
  statistics this file pre-registers). Otherwise the root's value is the level
  match only, and the return half becomes low priority.
- Prior: 40% SUPPORT. Quarter-to-quarter differences double the noise, and 15
  quarters per company is short.
- Known limit: today's 5-year pull is Google's sample as of today, not the
  sample available at each quarter's end (July's re-pull stability r 0.998
  says the difference is small, not zero).

### Addendum A result (run 2026-12-20 ~02:58Z)

| statistic | r | n | base rate mean / 95th pct | p |
|---|---|---|---|---|
| Δ search YoY vs Δ revenue YoY, peer-relative | **0.182** | 254 | −0.018 / 0.091 | 0.0007 (6 of 10,000) |

SUPPORT (r > 0, p < 0.0167). Prior 40% — the result is on the favourable
side. The effect is modest: r 0.18 explains roughly 3% of the rank variance
in growth changes. It is a hint that the market may not have all of it,
not evidence of a tradeable edge.

## What this means for the ladder

- Gate 2's data-proxy half: PASS. Brand search is a measurable, free,
  weekly-early read on consumer companies' sales growth — level and, more
  weakly, acceleration — at small/mid caps where sell-side coverage is thin
  (EDGE DOCTRINE 2).
- Status stays `gate1_pending`: gate 1's ACCESS half (30 production nights)
  is unresolved, and roots do not skip gates. First production night
  2026-12-20 02:04-02:06Z: ok.
- NEXT, pre-registration filed as (gt4) in open_questions.md: the return
  half — does Δ search growth, known at quarter end, predict the
  post-report [+1, +20] return net of SPY? It needs daily prices for 19
  names over 5 years: production's Alpaca data path, or any session with
  price access. Discount: 3 statistics tried in this file so far.
