# E4 (sudden CEO/CFO exit) held-out replication — pre-registration and result

Edge routine, 2026-12-26 (Sat night ET). Ladder push (b): the root closest to
its next gate. research/event_reaction_study.md §8 step 1 named this test on
2026-10-29; the 2026-12-05 delisting-inclusive panel re-run then read E4 as
"CANDIDATE SIGNAL (gate 2)" (open_questions.md a5-1), but nobody has read its
numbers (they sit on the server behind DIAG_TOKEN, which this routine does not
hold). This run is an independent replication that needs no token.

## 1. PRE-REGISTRATION (written 2026-12-27 ~02:50Z, before any SEC or price fetch this session)

What I had seen before writing this: the 2026-10-29 survivor-run tables in
event_reaction_study.md §3 (E4 pooled excess CAR[2,20] −1.00%, t −2.45,
n 3,155; small −1.96%, t −2.28; both halves negative; bull −1.34%, bear
+0.50%), the panel run's E4 verdict LABEL only (no numbers), and the frozen
code (event_reaction.py). No 5.02 document, price, or return was fetched or
computed this session before this section was committed to the working tree.

### 1.1 What is held out

The 10-29 run classified a seeded random 30,000 of 76,970 Item 5.02 rows
(`random.Random(20261029).sample(sorted(rows, key=acc), 30000)`, D3). Its
selected-accession list was cached in a temp dir and is gone. Which rows it
drew is a function of the exact row list, so:

- **Branch A (exact).** Rebuild the row list from today's SEC data with the
  frozen code: current NYSE/Nasdaq/CBOE CIKs, operating filter, original
  8-K rows listing 5.02 with filing date ≥ 2015-12-01, keeping only rows
  ACCEPTED before 2026-10-29T03:39Z (the D3 timestamp). If that list has
  exactly 76,970 rows, redraw the frozen sample; the HOLDOUT is the other
  46,970 rows. Universe drift since 10-29 (delistings, new listings) will
  almost certainly break the count; then:
- **Branch B (back-out).** Classify and measure EVERY row in the rebuilt list.
  About 39% of its events were in the 10-29 sample, whose result is known
  (n_in = 3,155, mean −1.00%). Holdout mean estimate
  m_hold = (n_all·m_all − 3,155·(−0.0100)) / (n_all − 3,155), with
  SE_hold = SE_all · sqrt(n_all / (n_all − 3,155)) (treats the two parts as
  independent draws; approximate, stated as such). The full-population result
  is reported beside it.

### 1.2 Measurement: frozen

event_reaction.py unchanged (MEASUREMENT INTEGRITY: no ruler change): same
classifier (`classify_departure`, the 68%-precision rule — the tightened v2 is
NOT run tonight), same day-0 alignment, SPY-adjusted CAR, 5 same-ticker
controls, 20-day dedup, $1 floor, winsorize 1/99, week-clustered SE. Prices:
Yahoo adjusted daily via backtest_v2._yahoo_bars (the 10-29 source; a
SURVIVOR panel — the bias makes negative drift conservative). Day-0 range:
2016-01-01 → the last day with a full [0,20] window (now about 2026-11-25:
October 2026 rows were in the population but had no window on 10-29, so they
are new data). E1–E3 are not run.

### 1.3 Bar (fixed now; from §8 step 1)

PASS = holdout pooled excess CAR[2,20] < 0 with t ≤ −2.0 (Branch A: the
holdout's own clustered t; Branch B: m_hold / SE_hold).

One test, one variant (counted as E4's 2nd look on the survivor panel; the
panel run was the 3rd look at E4 overall and its numbers were not seen).

Secondary, descriptive only (cannot pass or fail anything): [0,1], [2,5],
[2,60]; size buckets (breakpoints from all priced universe tickers, as 10-29);
halves 2016–20 / 2021+; bull/bear (SPY vs 200-day).

### 1.4 Prior

- P(PASS) = 0.55. The 10-29 pooled t was −2.45 on a 39% sample; a true
  effect of that size on a ~61% fresh sample would give an expected t of
  about −2.45·sqrt(0.61/0.39) ≈ −3.1, but the original is the winner of 4
  types × 3 buckets looked at and carries a winner's-curse discount (I expect
  the holdout mean at about −0.6%, which on n ≈ 4,900 gives t ≈ −1.9 to
  −2.3). Hence near a coin flip, slightly favoured.
- [0,1] holdout about −1.1% (the fast reaction replicates almost surely).
- The bull/bear split (bull more negative) does NOT replicate cleanly (P 0.6
  it is within noise).

### 1.5 What each outcome means for the ladder

- PASS: E4 stands at gate 2 on two independent survivor samples (plus the
  unread panel label). Next is gate 3 as a LONG-SIDE AVOID filter, not a
  short (no borrow data; paper shorts of small caps after a CEO exit are
  fiction on costs): ablation of "skip a satellite long entry within 20
  trading days after its issuer's sudden CEO/CFO exit" on the stock sleeve's
  counterfactual log. Nothing ships tonight either way — a gate-2 pass is not
  a gate-3 pass.
- FAIL: E4 dies at gate 2 (SIGNAL) on the held-out sample; the 10-29 t −2.45
  was the winner of a 12-cell look. The panel run's CANDIDATE label is then
  read as one more look on overlapping data, not independent evidence; a5-1
  closes with that disposition unless a token read shows the panel's
  standalone t ≤ −2.87 on its own.

## 2. RUN LOG

(written as it happens, below)
