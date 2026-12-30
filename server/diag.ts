/**
 * diag.ts — token-gated READ-ONLY diagnostics (wishlist option (d),
 * human-approved 2026-07-04). Lets autonomous sessions verify KNOWN
 * BROKEN items (fills firing? feedback accumulating? retrain green?)
 * without the owner cookie. auth.ts is deliberately untouched — this
 * routes around the owner gate ONLY with the human's explicit approval
 * and only for a HARD-WHITELISTED, sanitized read surface.
 *
 * Security posture: absent/short DIAG_TOKEN ⇒ the route 404s (closed by
 * default); token compare is timing-safe; every response passes
 * sanitizeDiag as defense-in-depth (whitelist shaping is the primary
 * control). Worst leak case: paper-account strategy telemetry — no
 * order placement, no Alpaca keys, no user data, no billing. Rotation =
 * change the env var.
 *
 * Pure module (node:test safe).
 */
import crypto from "crypto";

export const DIAG_PROBES = [
  "audit", "ml", "daemon", "positions", "scanner",
  // WHITELIST WIDENED 2026-07-07 by direct human instruction ("you need
  // to see the trades somehow so you can learn"): sessions get per-order
  // and per-position detail — symbols, quantities, prices. Same posture
  // otherwise: token-gated, READ-ONLY, sanitized; no keys, no user data,
  // no order placement. Paper-account book contents are the accepted
  // (and now explicitly authorized) exposure.
  "orders", "positions-detail",
  // ADDED 2026-10-20: the two measurements a session needs to judge the
  // account against its GOAL without owner cookies — the SPY benchmark and
  // P&L by sleeve. Both serve the owner routes' own bodies (bot.ts
  // benchmarkBody / sleevesBody); sleeves adds the options sleeve by
  // underlying root (symbols, per the 2026-07-07 widening), the non-trade
  // cash ledger and the equity reconciliation; no per-fill/activity rows.
  "benchmark", "sleeves",
  // ADDED 2026-11-06 (refocus spec §6, tax_filter.py): the tax filter's
  // entry decisions (allowed / skipped, the after-tax estimate vs SPY, the
  // plain-English reason) — the SAME body as the owner's /api/bot/tax
  // (server/taxAware.ts). Paper-account symbols only; read-only.
  // 2026-11-12: the body gained `cspCohort` (server/cspPriorCohort.ts), the
  // pre-registered re-measure of the csp prior: counts, win rate, its Wilson
  // 95 % interval and a verdict over the closed short-option lots opened from
  // 2026-11-06 (the "lots" probe's rows, aggregated). No symbol, no lot row.
  "tax",
  // ADDED 2026-10-28 (regime & volatility engine program, docs/regime/
  // FINDINGS.md step 3): the regime engine's daily report — the SAME body
  // the owner's /api/bot/regime serves (server/regimeReport.ts): latest
  // RegimeState, recent history, transitions, time at each exposure level.
  // Index-level inputs only (SPY/IWM/sector ETFs/VIX family); no account
  // values, no symbols beyond those ETFs, no keys.
  "regime",
  // ADDED 2026-11-10 (KNOWN BROKEN #49, server/engineKill.ts +
  // kill_state_probe.py): every drawdown latch on both sides — Node's
  // kill switch with its re-baselined peak, and the Python engine's three
  // persisted peaks (risk_kill_switch state + kill history, the shared
  // tiered peak, bot_engine's DD halt) with the equity each implies for the
  // -20% trip and the 95% resume gate. Found live: the engine latched on a
  // stale peak for 3 trading days while /api/health read "active". Paper
  // account values (the 2026-07-07 widening); read-only; writes nothing.
  "kill_state",
  // ADDED 2026-11-12 ([RULE-REVIEW] measurement, gate_counterfactuals_probe.py):
  // what the tier engine's gates blocked or cut, and what those dollars would
  // have made. Per gate (exposure cap, daily loss limit, drawdown kill, cash
  // reserve) and per tier: rows, name-days, the +5/+10/+20d outcome
  // distribution of the shadow records, the same-period base rate of the
  // scanner's `taken` candidates, and a dollar prevention-P&L ESTIMATE (the
  // stock-price proxy labels, never option P&L). Aggregates only: no ticker,
  // no price, no record timestamp. Read-only; no query parameters.
  "gate_counterfactuals",
  // ADDED 2026-11-06 (institutional flow model, flows_model.py): the daily
  // flow ESTIMATE — the SAME body the owner's /api/bot/flows serves
  // (server/flowsReport.ts): broad-equity and per-sector pressure with its
  // drivers, the calendar window, the floor multiplier in force. SPY, IEF and
  // sector ETFs only; no account values, no keys, no query parameters.
  "flows",
  // ADDED 2026-10-28 (regime engine live flip, human directive; [RULE-REVIEW]
  // measurement): per day per kind (selection / options / sizing / label)
  // AGGREGATES of the legacy-vs-engine counterfactual log
  // (server/regimeCounterfactual.ts over regime_engine.log_counterfactual's
  // JSONL) — counts, how many differ, mean legacy vs engine multiplier per
  // sizing sleeve, blocks by guard, label pairs. No ticker, no account value,
  // read-only; optional `days` (1..120, default 14).
  "regime_counterfactual",
  // ADDED 2026-07-18 (scheduled-routine session, REPAIR — KNOWN BROKEN #18
  // recurrence investigation): scan_market's daemon-thread path already
  // persists per-phase wall-clock timings to survive a 300s daemon-timeout
  // kill (TIMING-DISK 2026-04-23, bot_engine.py), but nothing exposed that
  // file outside the container. Read-only passthrough of the last scan's
  // phase breakdown — no trading/order data, same posture as the other
  // probes.
  "timings",
  // ADDED 2026-07-26 (scheduled-routine PRODUCT session): sessions doing
  // ladder-gate-2 statistical work (e.g. USAspending award/mcap ratio vs.
  // forward returns) had no way to read a datacore stream's historical
  // JSONL archive from outside the Railway volume — every other read
  // surface (/api/data/*) serves only an in-memory recent-cache window.
  // Read-only, token-gated, one-day-per-call passthrough of an existing
  // archive directory; see readArchiveDay in datacoreArchive.ts and the
  // "archive" case in bot.ts for the stream/day validation. ADDED
  // 2026-09-01: optional `fileRanges=1` reports each file's own embedded
  // `t` min/max next to its filename (archiveFileTimestampRanges in
  // datacoreArchive.ts) — a filename/content mismatch detector, filed to
  // close KNOWN BROKEN #37's own NEXT step for a sandbox with no Railway
  // volume access.
  "archive",
  // ADDED 2026-10-20 (research test 2 step 1): ATM 30-day implied vol per
  // underlying per day, DERIVED server-side from the options chain archive
  // (server/chainIv.ts) — the raw chain day is 30k rows, beyond the archive
  // probe's cap. Aggregates only (one number per underlying-day); same
  // token gate, read-only, indicative-feed label carried.
  "chain_iv30",
  // ADDED 2026-10-26 (research test 2 gate 3, [RULE-REVIEW]): per underlying
  // per archived day, the CSP the bot would have sold with its archived
  // quote (server/chainCspEntry.ts) — one row per underlying-day, derived
  // server-side for the same reason as chain_iv30; same gate, read-only,
  // indicative-feed label carried.
  "chain_csp_entry",
  // ADDED 2026-10-30 (Edge P3 shadow stream, [PIPELINE]): per underlying per
  // archived day, the Cremers-Weinbaum call-minus-put IV spread plus the
  // pre-registered gate-1 summary (server/chainVs.ts). One row per
  // underlying-day; derived server-side for the same reason as chain_iv30;
  // same gate, read-only, indicative-feed label carried.
  "chain_vs",
  // ADDED 2026-12-27 ([RULE-REVIEW] measurement): the log-only options test
  // (server/optionsPaperLog.ts) — its interim reading, its one-time verdict and,
  // with ?rows=1, every logged put with its entry and exit quotes. Hypothetical
  // rows only: no order, position or account field exists in that file.
  "options_paper_log",
  // ADDED 2026-08-03 (scheduled-routine session): shadow_portfolio.py's
  // get_shadow_stats() (win/loss counts by decision bucket, incl. the
  // rejected_masterkill and score-band buckets) has been queryable
  // in-process since 2026-07-11 but had NO read surface outside the
  // Railway volume — two already-filed, evidence-gated open_questions.md
  // items (KNOWN BROKEN #10's dead SCORE_BAND_MAX/MAX_CHANGE_PCT gate,
  // KNOWN BROKEN #20's master_kill_switch CSP shadow) both explicitly
  // instruct a "future session" to query this exact function once enough
  // history accumulates, and neither could actually be checked from an
  // autonomous session's container without this probe. Aggregate-only
  // (counts, win rates, decision/regime labels) — no ticker, no price,
  // same posture as the "ml" probe.
  "shadow",
  // ADDED 2026-08-12 (scheduled-routine PRODUCT session): GNSS integrity
  // passthrough PHASE 3 — the read/query path over the aircraft archive's
  // nic/pos_type fields (Phase 1 ground-truth + Phase 2 writer shipped
  // 2026-08-11, v1.0.662). Returns ONLY band x origin AGGREGATE COUNTS
  // (n_total/n_zero/distinct_airframes) computed server-side by
  // gnssIntegrityQuery.ts's aggregateGnssIntegrity — no per-row lat/lon,
  // tail number, or callsign leaves this endpoint. See the "gnss_integrity"
  // case in bot.ts for the days/bbox/limit query params.
  "gnss_integrity",
  // ADDED 2026-08-18 (scheduled-routine session): unblocks the
  // `port_dwell_maritime_transit` GATE 1 (DATA) check, filed-not-run
  // since 2026-08-04 (research/experiments.md, that date's session) —
  // the production `/api/data/portdwell` route only ever serves a
  // rolling 7-day AGGREGATE snapshot, and reconstructing even one
  // historical day from the "archive" probe's raw-row passthrough was
  // measured infeasible (~350+ diag calls/day at that probe's 5000-row
  // cap vs. the vessel stream's real density). This probe instead runs
  // portDwell.ts's own computePortDwellAsync server-side, over an
  // ARBITRARY historical window ending at `end`, and returns only the
  // ALREADY-AGGREGATED per-port stats (visit counts, dwell median/p90/
  // max, anomaly counts) — no per-vessel row ever leaves this endpoint,
  // same posture as every other probe here. See the "portdwell_window"
  // case in bot.ts for the end/hours query params.
  "portdwell_window",
  // ADDED 2026-08-25 (scheduled-routine PRODUCT session): unblocks the
  // MIDAS HFT-colonization-filter GATE 2 test (open_questions.md) —
  // summarizeMidas/summarizeMidasStreamed only ever exposed a single day's
  // top-N cross-section, never a per-ticker QUARTER-LONG aggregate, so
  // "persistently high cancel-to-trade/hidden-rate/odd-lot-rate" (the
  // hypothesis's own framing) had no data to test against. Runs the
  // compiled aggregator (aggregateMidasQuarterByTicker in secMidas.ts)
  // server-side and returns one row per small-cap ticker for the requested
  // quarter — ticker, rounded McapRank/TurnRank, n_days observed, and the
  // three quarter-summed ratios. No per-day/per-trade rows leave this
  // endpoint, same reduced-exposure posture as gnss_integrity/
  // portdwell_window. See the "midas_quarter" case in bot.ts for the
  // `period` query param.
  "midas_quarter",
  // ADDED 2026-09-01 (scheduled-routine PRODUCT session): unblocks the
  // shadow_fleet_maritime GATE 1 (DATA) case-control enrichment test —
  // see the "shadowfleet_gate1" case in bot.ts for the hours/seed query
  // params. Runs evaluateEnrichment (shadowFleetGate1.ts) server-side over
  // the real vessel archive and returns ONLY the aggregate verdict (odds
  // ratio, CI, contingency counts) — no per-vessel MMSI, position, or
  // identity leaves this endpoint, same reduced-exposure posture as every
  // other probe here.
  "shadowfleet_gate1",
  // ADDED 2026-09-03 (scheduled-routine session): unblocks the
  // fdic_bank_failures GATE 2 (SIGNAL) event study — fdicBanks.ts's own
  // docstring names it ("gate 2 = failure events vs forward KRE /
  // regional-bank returns") but it was explicitly left unbuilt by the
  // 2026-08-18 GATE 1 session (no live market-data access from that
  // sandbox). Runs fdicGate2.ts's eventStudy() server-side over real FDIC
  // failure dates (api.fdic.gov, fetched live, not the day-limited local
  // archive) and real KRE daily bars (Alpaca, this instance's own trading
  // credentials) and returns ONLY the aggregate verdict per horizon (mean
  // returns, bootstrap CI, p-value) — no raw bar series or per-bank detail
  // leaves this endpoint, same reduced-exposure posture as every other
  // probe here. See the "fdic_gate2" case in bot.ts for the since/horizons
  // query params.
  "fdic_gate2",
  // ADDED 2026-09-07 (scheduled-routine PRODUCT session): read-only
  // passthrough of server/portDwellCapture.ts's own durable weekly-
  // snapshot state (the Railway-volume file the new Tier-3 in-process
  // capture job writes to, NOT the git-tracked
  // datacore/port_dwell_weekly.json research artifact). No live fold, no
  // network — just returns already-computed aggregate-only weeks so a
  // future session can pull newly-captured weeks into the committed file
  // without re-running the expensive per-week HTTP loop
  // scripts/portdwell_weekly_snapshot.ts still uses (that migration is a
  // deliberate follow-up, not this session's change). See
  // portDwellCapture.ts's own header for why this job exists — it
  // replaces the "portdwell_window" probe as the capture PATH (that probe
  // still exists, unchanged, for ad-hoc historical queries).
  "portdwell_weekly_captured",
  // ADDED 2026-09-08 (scheduled-routine PRODUCT session): read-only,
  // whole-archive scan of spaceWeather.ts's own `conditions-*.jsonl(.gz)`
  // day files (server/spaceWeather.ts, scanStormHistory) — answers
  // space_weather_swpc's exact gate-1 readiness question
  // (datacore/signal_ladder.json: "the OE-417 storm-coincident-outage-
  // excess validation runs only once a G2+ geomagnetic-storm window lands
  // in the archive") without a session re-deriving it from raw rows. No
  // per-row detail leaves this endpoint — max G/Kp reached, the day(s)
  // each occurred, and which dates cleared the (optional, default 2)
  // `minG` threshold; every field is a public-domain NOAA reading with no
  // secrets by construction, same posture as the "archive" probe above.
  // EXTENDED 2026-09-17 (scheduled-routine PRODUCT session): also reports
  // `maxKpImpliedG`/`kpStormDays` — the archived Kp cross-checked against
  // NOAA's own published Kp->G table (kpToGScale in spaceWeather.ts),
  // never blended with NOAA's own declared `g` field. Live finding: the
  // archive's declared G never exceeded 0 across 50 days, yet its own
  // maxKp (5.67 on 2026-08-02) falls in the G2 band — cross-verified
  // against GFZ Potsdam's DEFINITIVE Kp series that same day, so this is
  // real, not sourced from either field alone.
  // The generic "archive" probe cannot serve this: its reader
  // (readArchiveDay) expects `<stream>-<DAY>...` filenames starting with
  // the date, but this archive's files start with a feed prefix
  // (`conditions-<day>...`) — see scanStormHistory's own comment.
  "spaceweather_storm",
  // ADDED 2026-09-08 (scheduled-routine PRODUCT session): read-only
  // passthrough of githubOrgActivity.ts's own poll-health state
  // (githubActivityPollHealth). LIVE FINDING this session: the root's
  // archive has NOT gained a new week since 2026-08-31, though the week
  // ending 2026-09-06 completed and is now stale by 2+ days — and the
  // client-facing "latest" view (/api/data/github-activity) has no
  // fallback to the on-disk archive, so it can silently show
  // `warming_up: true, count: 0` for as long as this cycle stalls, even
  // with 6+ good weeks already archived. `archiveGithubActivity`'s own
  // null-filter means a cycle where every org's fetch fails writes
  // NOTHING and logs only to process stdout — invisible to any session
  // without Railway shell access. This probe exposes the LAST completed
  // cycle's attempted/succeeded/archived counts and any thrown error so
  // a future session (or a live check once this deploys) can tell
  // "never gets a chance to finish before the next redeploy" apart from
  // "every fetch to api.github.com is failing" apart from "succeeding but
  // something else drops the rows" without guessing. No per-org detail
  // beyond the public watchlist leaves this endpoint — aggregate counts
  // only, same posture as every other probe here.
  "github_activity_poll_health",
  // ADDED 2026-09-10 (scheduled-routine session): unblocks KNOWN BROKEN
  // #42's own stated NEXT step — "requires a human Alpaca-dashboard check
  // this sandbox cannot substitute for" — for the SAME class of question
  // (equity dropped from peak with no supporting evidence in positions or
  // orders) that this and every prior session on the incident could only
  // partially answer from positions-detail/orders alone. The JS-side max-
  // drawdown kill switch (server/bot.ts DRAWDOWN-KILL, drawdownGuard.ts)
  // fired live this session (2026-09-10T03:12:54Z, -18.0% vs a peak static
  // for weeks) while positions-detail's own summed unrealized P&L was only
  // ~-$279 on $67K gross exposure — the same disconnect KNOWN BROKEN #42
  // already flagged, now escalated to an actual trading halt. `equity` and
  // `last_equity` alone (already on /api/health) cannot say WHERE a gap
  // came from; this probe surfaces the full Alpaca account balance
  // breakdown (cash, long/short market value, margin) so a future session
  // can tell "cash moved" from "position marks moved" from "nothing
  // moved, the number itself is wrong" without needing the owner cookie or
  // a human logging into the Alpaca dashboard. Same reduced-exposure
  // posture as every other probe: whitelisted numeric fields only, no
  // account_number, no keys.
  "account",
  // ADDED 2026-09-10 (scheduled-routine session, same incident as
  // "account" above): recordDailyEquity() already persists one
  // {date, value, pnl} row per day to EQUITY_CURVE_PATH (server/bot.ts)
  // but nothing exposed that history outside the owner-gated
  // /api/bot/performance route. A gradual multi-week realized-loss decline
  // and a sudden single-read anomaly look identical in a single current
  // account snapshot — they do not look identical in the daily trend. This
  // probe is a read-only, capped passthrough of the in-memory equityCurve
  // array (already aggregate: one portfolio_value + one day-over-day pnl
  // per day, no per-trade or per-symbol detail), same posture as every
  // other probe here.
  "equity_curve",
  // ADDED 2026-09-22 (scheduled-routine session): unblocks KNOWN BROKEN
  // #42's own queued NEXT step (2) — a live version of
  // scripts/reconstruct_position_pnl.py (the 2026-09-10 incident's CLI
  // script, which needed a human to paste a positions JSON by hand). Pulls
  // /v2/positions live and reconstructs the requested day's equity-leg P&L
  // from published Alpaca daily closes (fetchDailyBarsRange, the same
  // helper fdic_gate2 already uses), independent of the account's own
  // equity/last_equity bookkeeping. Implemented entirely in TypeScript
  // (server/reconstructPnl.ts) rather than as a scripts/*.py-backed probe
  // — see KNOWN BROKEN #44 for why any scripts/*.py import 500s in
  // production today. Options legs are detected and excluded (no free
  // historical options-quote source exists), stated in the response.
  // Same reduced-exposure posture as every other probe: only the
  // reconstructed total, per-leg close/delta/contribution (equities only,
  // already implied by /v2/positions which this token already exposes via
  // "positions-detail"), and exclusion reasons leave this endpoint. See
  // the "reconstruct_pnl" case in bot.ts for the date/reported_pnl query
  // params.
  "reconstruct_pnl",
  // ADDED 2026-09-21 (scheduled-routine session): unblocks the 2026-09-18
  // FOREIGN-FIELD IMPORT (axis c) — insider_cusum_probe.py's (repo root
  // since 2026-11-06, KNOWN BROKEN #44; scripts/ keeps a CLI shim)
  // "does a Page-CUSUM-detected shift in market-wide aggregate insider
  // buying/selling lead forward SPY returns?" GATE 2 test — which that
  // session shipped built and unit-tested but could not run: SEC Form 4
  // bulk archive quarters (sec_form4_bulk.py) live only on the Railway
  // volume, built incrementally by the live bot's own Tier 3 hourly call,
  // and no sandbox has that volume mounted. Runs run_probe() SERVER-SIDE,
  // over the real archived quarters and real SPY bars (this instance's
  // own Alpaca credentials via backtest_v2.fetch_bars), and returns ONLY
  // the probe's own aggregate verdict dict (n_form4_records,
  // n_trading_days_with_flow, the two Spearman correlation readings,
  // sample sizes) — no per-filer name, CIK, or transaction leaves this
  // endpoint, same reduced-exposure posture as fdic_gate2/shadowfleet_
  // gate1. DELIBERATELY TAKES NO QUERY PARAMETERS: the probe's own module
  // docstring pre-registers ticker=SPY/zscore_window=60/horizon=20/k=0.5/
  // h=5.0 BEFORE seeing real output and its MEASUREMENT INTEGRITY note
  // commits to "one theory-motivated spec, run once, reported honestly" —
  // an endpoint that let a caller vary those after an unfavorable result
  // would turn a pre-registered test into exactly the multiple-testing
  // fishing REASONING STANDARD #4 warns against, so this probe always
  // runs the pre-registered defaults, unconditionally.
  "insider_cusum_gate2",
  // ADDED 2026-09-26 (scheduled-routine PRODUCT session): the read path
  // for gnssIntegrityDaily.ts's permanent daily archive, which the
  // 2026-09-22 session shipped the WRITER for and deliberately deferred
  // this reader to "a follow-up session ... once enough days have
  // actually accumulated to be worth reading" (see that module's own
  // header). Unblocks checking the GNSS-jamming x market-return
  // correlation hypothesis's (open_questions.md, 2026-09-22 FUSION entry)
  // real accumulated day count live instead of guessing from the
  // calendar. DELIBERATELY TAKES NO QUERY PARAMETERS, mirroring
  // insider_cusum_gate2 above: the read target is the whole (single,
  // fixed) archive file, not a caller-selectable window — there is
  // nothing to tune. Returns only the already-aggregate band x origin
  // cell counts (n_total/n_zero/distinct_airframes) the writer already
  // produces for the two gate-2-validated CANDIDATE_BBOX/CONTROL_BBOX
  // regions, keyed by day, plus day_count/earliest_day/latest_day for a
  // quick depth check — no per-row lat/lon/tail data, same reduced-
  // exposure posture as the "gnss_integrity" probe above.
  "gnss_integrity_daily",
  // ADDED 2026-10-06 (human-directed "fix the issues", after the DD-halt
  // reset): shadow_portfolio.get_shadow_band_report() — the same labeled
  // shadow records as "shadow", cut by decision x signed same-day move x
  // score quintile x regime with n / win rate / mean return. Answers
  // "where does the scan lose?" (taken candidates win LESS than rejected
  // ones). Aggregate-only like "shadow": no ticker, price or timestamp.
  "shadow_bands",
  // ADDED 2026-10-27 [RULE-REVIEW]: shadow_portfolio.
  // get_shadow_band_report_deduped() — the shadow_bands tables for both
  // rulers over ONE first-seen record per (ticker, ET entry day). The logger
  // writes a candidate on every scan (10/20: 5,192 labeled 'taken' records
  // were only 148 ticker-days), so shadow_bands' n counts copies; this
  // probe's n counts events. Aggregate-only, same posture as shadow_bands.
  "shadow_bands_dedup",
  // ADDED 2026-10-27 [RESEARCH] (Phase 5 "the brain"): source_validation.
  // get_source_validation_report() — every data source (14 persisted score
  // components + 34 model features) tested ALONE against +5d outcomes on the
  // deduped first-seen (ticker, ET day) shadow population: Spearman IC with
  // a day-clustered bootstrap CI, tercile spread, by regime, PASS/FAIL under
  // Benjamini-Hochberg. Aggregate-only (no ticker, price or timestamp).
  "source_validation",
  // ADDED 2026-10-13 (human-directed: "get back to me on who's visit[ed]
  // and signed up"): siteReport.ts's aggregateSiteReport() — signup and
  // waitlist COUNTS by day/tier/source, the API-key-holder count, and
  // requestLog's anonymous visit counters. No email, id or hash ever
  // enters the response (the per-person report is owner-login-only at
  // /api/admin/site-report), so the "no user data" posture above holds.
  // No query parameters.
  "signups",
  // ADDED 2026-10-27 (Phase 6 part A, human-directed): which historical
  // options data (trades, quotes, bars, open interest) the production
  // Alpaca and Polygon keys are entitled to. The repo only knows that
  // Alpaca rejected feed=opra with 403 on 2026-07-25 and has never called a
  // Polygon options endpoint (audit 2026-10-27 §2.4). One minimal GET per
  // endpoint (server/optionsEntitlements.ts); the response carries HTTP
  // status, a verdict and field-name presence booleans ONLY — no prices,
  // symbols, URLs, bodies or keys. Keys ride in headers, never URLs.
  "options_entitlements",
  // ADDED 2026-10-28 (human order: "Check whether Alpaca's free bars include
  // delisted tickers since 2010. If they do, build the price panel from them.
  // No paid data."): server/barsCoverage.ts — the earliest daily bar for
  // SPY/AAPL/IWM on sip and iex, first/last bar date + count for a fixed list
  // of delisted/renamed/reused tickers under default vs dated vs disabled
  // (`asof=-`) symbol mapping, and /v2/assets inactive/active COUNTS (+ a few inactive symbols).
  // GET only, keys in headers only; no URL, body, vendor message or key in
  // the response. Self-paced and cached 6 h; ?fresh=1 bypasses.
  "bars_coverage",
  // ADDED 2026-10-28 (price panel build, same human order): read-only status
  // of server/pricePanel.ts — flag, the current and in-progress builds'
  // manifests (universe counts, progress checkpoint, bar/byte counts, blocked
  // reason, last error), free disk vs the floor, and the caveats. Manifests
  // only: no bar, price or URL leaves; no network call; no query parameters.
  "price_panel",
  // ADDED 2026-10-29 ([RULE-REVIEW] measurement): read-only status of the
  // weekly long-term walk-forward (server/walkforward.ts walkforwardStatus) —
  // flag, schedule, current panel build, the last result's headline fields
  // (per-input verdict, 5d/20d IC, Bonferroni p, top-N excess vs random entry,
  // DSR, universe counts) and last_run.json. Derived statistics only: no
  // ticker, price or URL; no network call; no Python; no query parameters.
  "walkforward",
  // ADDED 2026-10-31 ([PIPELINE]): read-only status of the weekly gate-2 test of
  // pre-registration P2 (server/edgeP2.ts edgeP2Status) — verdict, kill rule,
  // headline cells (months, mean bp, NW t, sd, MDE) and last_run.json. Derived
  // statistics only: no ticker, price, owner or URL; no network; no Python; no
  // query parameters.
  "edge_p2",
  // ADDED 2026-11-10 ([PIPELINE]): read-only status of the weekly gate-2 test of
  // the Lazy Prices root (server/lazyPrices.ts lazyPricesStatus) — verdict, counts,
  // per-block spreads, join drop counts. Derived statistics only: no ticker, CIK,
  // price or URL; no network; no Python; no query parameters.
  "lazy_prices",
  // ADDED 2026-11-11 ([PIPELINE]): read-only status of the weekly gate-2 test of
  // the 8-K earnings-language root's QoQ language-delta feature
  // (server/earningsQoq.ts earningsQoqStatus) — root verdict, per-feature/
  // horizon aggregates, pairing counts, first_sufficient_run. Derived statistics
  // only: no ticker, CIK, company, price or URL; no network; no Python; no query
  // parameters.
  "earnings_qoq",
  // ADDED 2026-11-12 ([PIPELINE]): read-only status of the weekly in-process
  // gate-2 test of the github_org_engineering_momentum root
  // (server/githubGate2.ts githubGate2Status) — verdict, cluster test, per-week
  // bucket means, first_sufficient_run. Derived statistics only: no price, no
  // URL; no network; no Python; no query parameters.
  "github_gate2",
  // ADDED 2026-11-17 ([PIPELINE]): read-only status of the nightly Form 4
  // archive completeness pass (server/edgarForm4Completeness.ts
  // form4CompletenessStatus) — per-day counts of EDGAR's daily-index Form 4
  // accessions, held, backfilled, unparsed, failed, deferred. Counts only: no
  // ticker, name, CIK, accession or filing URL; no network; no query parameters.
  "form4_completeness",
  // ADDED 2026-11-19 ([PIPELINE]): read-only status of the nightly 13F archive
  // completeness pass (server/edgar13fCompleteness.ts
  // filings13fCompletenessStatus) — the latest night's counts and the per-day
  // ledger in counts (index, held, short days by date). Counts and dates only:
  // no manager, CIK, accession or filing URL; no network; no query parameters.
  "filings13f_completeness",
  // ADDED 2026-11-22 ([PIPELINE]): read-only status of the nightly 13F
  // new-position cluster detector (server/filings13fClusters.ts
  // filings13fClustersStatus) — counts per quarter pair, coverage, the
  // definitions, the newest pair's largest thinly held clusters. Public SEC
  // filings data only (issuer name and CUSIP as filed); no price, no return;
  // no network; no Python; no query parameters.
  "filings13f_clusters",
  // ADDED 2026-11-26 ([PIPELINE]): read-only status of the nightly DTCC
  // equity-swap panel job (server/dtccTrsPanel.ts dtccTrsPanelStatus) — the
  // last run's day counts, the event list against the registered one, and
  // the security-type step's counts by OpenFIGI type. Counts, dates and type
  // names only: no CUSIP, ticker, price or return; no network; no Python; no
  // query parameters.
  "dtcc_trs_panel",
  // ADDED 2026-11-27 ([PIPELINE], open_questions.md (as2) step 2): read-only
  // status of the weekly registered gate-2 test of the DTCC equity-swap root
  // (server/dtccTrsGate2.ts dtccTrsGate2Status) — the looks of record, the
  // last run's counts (join, filter, arming) and, once a look is taken, the
  // registered statistic. Derived numbers only: no CUSIP, ticker, price or
  // per-event row; no network; no Python; no query parameters.
  "dtcc_trs_gate2",
  // ADDED 2026-11-26 ([PIPELINE], open_questions.md (av2)): what the day
  // files of the three archives KNOWN BROKEN #62 exposed hold
  // (server/archiveDayCounts.ts archiveDayCounts) — rows, distinct keys, null
  // values and groups per day, the days that carry an overwrite's signature,
  // and the compressor's merge counters since boot. Counts, days and public
  // group codes (balancing authority, ticker) only: no value; read-only; no
  // network; no Python. ?stream, ?day, ?to, ?days (at most 60), ?scan=all.
  "archive_day_counts",
  // ADDED 2026-12-06 (owner addendum, GridVision overhaul H gate): an
  // independent check of the R2 cold tier (server/r2ArchiveVerify.ts). LIST of
  // archive/ or permanent/ diffed both ways against the ledgers; up to 5 keys
  // GET + sha256 + gunzipped line count vs the ledger. Object keys, sizes,
  // counts, 12-char sha prefixes and the bucket NAME; read-only.
  "r2_archive",
  // ADDED 2026-12-08 (map work order Part 3 item 6 / open_questions sc-3): the permanent per-day vessel
  // summaries (vessels_tracks) for 1..5 MMSIs over at most 60 days (server/vesselHistory.ts), local copy
  // first, then R2 permanent/; every day reported local / r2 / absent / error. Read-only, one day at a
  // time; MMSIs, days, counts and (with &points=1) the summary polylines.
  "vessel_history",
  // ADDED 2026-11-21 ([PIPELINE]): read-only status of the nightly SEC XBRL
  // fundamentals read (server/xbrlFrames.ts xbrlFramesStatus) — the day
  // markers, the last night's per-frame counts and error text, free space.
  // Public filings data only; no network; no query parameters.
  "xbrl_frames",
  // ADDED 2026-11-17 ([PIPELINE]): read-only health of the three EDGAR
  // pollers (server/edgarPollHealth.ts edgarPollHealthStatus) — polls ok /
  // failed since boot, consecutive failures, the last error (the poller's own
  // message: an sec.gov URL and a status), and the archive's last write read
  // from its day files. No ticker, name, CIK or accession; no network; no
  // query parameters. Read by scripts/session_health_check.py.
  "edgar_poll",
  // ADDED 2026-11-06 ([RESEARCH], human "fix all of this"): read-only status of
  // the weekly re-run of the pre-registered event-reaction study on the
  // delisting-inclusive panel (server/eventStudy.ts eventStudyStatus) — flag,
  // schedule, panel build, study-code hash, the result's prior, deviations,
  // per-type verdicts and headline cells (n, mean, t, halves, spread proxy)
  // for the panel run and its survivor subset, run counts, last_run.json.
  // Aggregates only: no ticker, price, per-event row or URL; no network; no
  // Python; no query parameters.
  "event_study",
  // ADDED 2026-10-27 (Phase 3 "no silent failures", human-directed): the
  // server side of the external job watchdog. server/jobHeartbeat.ts's
  // evaluate() over the persisted heartbeat file — per scheduled job
  // ok | late | missing | errored | not_due with its last start/finish/
  // status/age, the overall verdict and the failing jobs. Job names,
  // timestamps and short error messages only (already sanitized-class: the
  // same text the audit log carries); read-only, no broker call, no
  // query parameters.
  "heartbeats",
  // ADDED 2026-10-29 (Edge P1 shadow stream, T-DATACORE): server/squeezeGex.ts
  // status — since 2026-11-06 the file is read in memory and NOT stored
  // (SqueezeMetrics' terms): the last read's row count, first/latest date,
  // latest trailing-252 rank R, negative-GEX flag, refresh health and this
  // boot's deletion of the old archive. No raw gex/dix/price value. No query
  // parameters.
  "squeeze_gex",
  // ADDED 2026-11-06 (Edge P1 short-premium filter): server/dealerGamma.ts —
  // dealer_gamma.py's last state (rank, as-of, stale/active, the plain-English
  // label), its recent skip / would-skip decisions and per-day counts, beside
  // the squeeze_gex feed's status (`feed`). Rank and verdict only (no raw GEX).
  // Read-only, no query parameters.
  "gamma",
  // ADDED 2026-10-27 (human Phase 4 "Fix the model"): the v3 CANDIDATE
  // model's honest out-of-sample report + job state, read straight from the
  // files ml_model_v3.py writes (DATA_DIR/ml_v3). The candidate is SHADOW
  // ONLY; this is how a session judges it without the Railway volume.
  // Aggregate metrics only (AUC, log-loss, quintile returns) — no ticker,
  // no price. No query parameters.
  "ml_v3",
  // ADDED 2026-11-02 (human instruction this day: "I cannot read your live
  // Book from this session … fix this so you can"): three READ-ONLY probes
  // for the RULE-REVIEW work on option exits. `book` serves the SAME body
  // the owner's /api/bot/positions serves (bot.ts positionsBody: the Book's
  // rows with the engine's exit levels and each option's recorded
  // strategy); `lots` serves the sleeve ledger's closed-lot walk (the same
  // RealizedEvent list /api/bot/sleeves and the edge ledger are computed
  // from — symbol, open/close times, qty, basis, P&L; per the 2026-07-07
  // widening, symbols are the authorized exposure); `option_bars` is a
  // bounded passthrough of Alpaca's historical daily OPTION bars for up to
  // 10 OCC contracts (market data only — no account, order or key fields),
  // so a session can replay an exit rule over a closed lot's price path.
  "book", "lots", "option_bars",
  // ADDED 2026-11-05 (human-directed: "Add a daily line to the logs/report"):
  // the stored DAILY LINES (server/dailyLine.ts) — account vs SPY on the same
  // price-only basis, floor exposure in SPY terms, option P&L split into
  // fills/slippage vs direction (with the option fills priced), and the
  // option exits the 09:30–09:45 window held — plus the job's last attempt.
  // Read-only (one JSON file on the volume, no broker call); optional `days`
  // (1..60, default 10). Account values and option symbols per the 2026-07-07
  // widening; no keys.
  "daily_line",
  // ADDED 2026-11-12 ([RULE-REVIEW] measurement): the volatility-managed
  // floor's watch list, compiled (server/floorTracking.ts). Per session and
  // over the rolling 20 sessions: the floor's realized return against its
  // target exposure x SPY's return; the pre-registered rollback trigger
  // (research/floor_study_2026-11-05.md) evaluated mechanically; orders and
  // dollars traded beside the study's pace. Every number carries its
  // definition, and a missing input is null with a reason. Read-only:
  // recomputed on each call from the stored daily lines, the floor tickers'
  // orders, the positions and daily closes; nothing is stored. Account values
  // and the floor's ETF symbols (the 2026-07-07 widening); no keys; no query
  // parameters.
  "floor_tracking",
  // ADDED 2026-11-06 ([RULE-REVIEW] measurement, human refocus spec section 7
  // "which signals add return and which are noise"): the SAME body as the
  // owner's GET /api/bot/signals (server/signals.ts over signal_attribution.py)
  // — one row per stock-score signal with its long-term walk-forward and
  // forward shadow-log IC, verdict, action and reason; the ML evidence; the
  // composite comparison. Aggregate-only (no ticker, price or timestamp of a
  // record), read-only, no query parameters.
  "signals",
  // ADDED 2026-11-06 (human refocus spec §7 "log every signal, decision, and
  // outcome"): the decision journal (server/decisionJournal.ts) — the SAME
  // rows the owner's /api/bot/decisions serves: each entry / exit / skip with
  // its stages (regime, sector, selection sub-scores, options, instrument
  // alternatives, sizing) and a plain-English summary. Symbols and sizes are
  // within the 2026-07-07 widening; read-only; ?ticker, ?limit (1..200).
  "decisions",
  // ADDED 2026-11-06 (refocus spec §8 "why are we losing money"): loss
  // attribution (server/decisionAttribution.ts) — the SAME body as the owner's
  // /api/bot/attribution: the window's realized + open P&L by signal, sector,
  // instrument, timing and execution (option fills vs the recorded mid), each
  // with a plain-English reason. Aggregates plus the ten worst lots' symbols
  // (the 2026-07-07 widening); read-only; ?days (1..365, default 30).
  "attribution",
  // ADDED 2026-11-09: read-only byte breakdown of the persistent volume by
  // directory (server/volumeUsage.ts) — names + sizes only. Needed because the
  // local archive (~0.6 GB) does not explain the volume sitting under its
  // 1 GiB guard; the other ~1 GB had no owner a session could name.
  "volume",
] as const;
export type DiagProbe = (typeof DIAG_PROBES)[number];

const MIN_TOKEN_LEN = 24;

export function diagEnabled(env: Record<string, string | undefined>): boolean {
  return (env.DIAG_TOKEN || "").length >= MIN_TOKEN_LEN;
}

export function checkDiagToken(
  env: Record<string, string | undefined>, provided: string,
): boolean {
  const expected = env.DIAG_TOKEN || "";
  if (expected.length < MIN_TOKEN_LEN || !provided) return false;
  const a = crypto.createHash("sha256").update(provided).digest();
  const b = crypto.createHash("sha256").update(expected).digest();
  return crypto.timingSafeEqual(a, b);
}

/** Positions collapse to counts + exposure — never symbols, never
 *  per-position P&L (the approved whitelist says SUMMARY). */
export function positionsSummary(positions: any[]): {
  count: number; stocks: number; options: number;
  grossExposure: number; netExposure: number;
} {
  let stocks = 0, options = 0, gross = 0, net = 0;
  for (const p of Array.isArray(positions) ? positions : []) {
    const isOption = String(p?.symbol || "").length > 8 || p?.asset_class === "us_option";
    if (isOption) options++; else stocks++;
    const mv = parseFloat(p?.market_value) || 0;
    gross += Math.abs(mv);
    net += mv;
  }
  return {
    count: stocks + options, stocks, options,
    grossExposure: Math.round(gross), netExposure: Math.round(net),
  };
}

const num = (v: any): number | null => {
  const n = parseFloat(v);
  return Number.isFinite(n) ? n : null;
};

/** One Alpaca order, shaped for the "orders" probe (2026-07-07
 *  authorization above). Whitelist shaping: only these fields, ever —
 *  client_order_id is deliberately dropped (can carry long opaque
 *  strings the sanitizer would mangle; the server-assigned UUID id is
 *  enough to reference an order). */
export function orderRow(o: any): Record<string, unknown> {
  return {
    id: String(o?.id || ""),
    symbol: String(o?.symbol || ""),
    asset_class: String(o?.asset_class || ""),
    side: String(o?.side || ""),
    type: String(o?.type || ""),
    qty: num(o?.qty),
    notional: num(o?.notional),
    filled_qty: num(o?.filled_qty),
    filled_avg_price: num(o?.filled_avg_price),
    limit_price: num(o?.limit_price),
    status: String(o?.status || ""),
    submitted_at: String(o?.submitted_at || ""),
    filled_at: o?.filled_at ? String(o.filled_at) : null,
    canceled_at: o?.canceled_at ? String(o.canceled_at) : null,
  };
}

/** One Alpaca position, shaped for the "positions-detail" probe
 *  (2026-07-07 authorization above). lastday_price vs current_price is
 *  the mark-move readout — it separates "the holding collapsed" from
 *  "the holding was sold/vanished" in incident forensics. */
export function positionRow(p: any): Record<string, unknown> {
  return {
    symbol: String(p?.symbol || ""),
    asset_class: String(p?.asset_class || ""),
    side: String(p?.side || ""),
    qty: num(p?.qty),
    avg_entry_price: num(p?.avg_entry_price),
    current_price: num(p?.current_price),
    lastday_price: num(p?.lastday_price),
    change_today: num(p?.change_today),
    market_value: num(p?.market_value),
    cost_basis: num(p?.cost_basis),
    unrealized_pl: num(p?.unrealized_pl),
    unrealized_plpc: num(p?.unrealized_plpc),
  };
}

/** One Alpaca /v2/account read, shaped for the "account" probe (2026-09-10
 *  KNOWN BROKEN #42 support). Whitelist shaping: balance-breakdown fields
 *  only — no account_number, no id, no crypto/pattern-day-trader flags,
 *  nothing key-like. The point is distinguishing WHERE an equity gap came
 *  from (cash vs long/short marks vs margin), not exposing account
 *  identity. */
export function accountRow(a: Record<string, unknown> | null | undefined): Record<string, unknown> {
  return {
    equity: num(a?.equity),
    last_equity: num(a?.last_equity),
    cash: num(a?.cash),
    portfolio_value: num(a?.portfolio_value),
    long_market_value: num(a?.long_market_value),
    short_market_value: num(a?.short_market_value),
    initial_margin: num(a?.initial_margin),
    maintenance_margin: num(a?.maintenance_margin),
    buying_power: num(a?.buying_power),
    daytrading_buying_power: num(a?.daytrading_buying_power),
    multiplier: num(a?.multiplier),
    status: String(a?.status || ""),
  };
}

const SECRETISH = [
  /(?:key|token|secret|password|bearer|sk|pk)[-_ :="']{0,3}[A-Za-z0-9+/_-]{16,}/gi,
  /\b[a-f0-9]{32,}\b/gi,                       // bare long hex
  /\b[A-Za-z0-9+/]{40,}={0,2}\b/g,             // bare long base64
  // emails — Unicode-aware (2026-10-14): the old ASCII-only `[\w.+-]+@[\w-]+\.[\w.]+` let
  // "user@münchen.de" through whole and left "o'" of "o'brien@gmail.com" unredacted.
  /[\p{L}\p{N}._%+'\u2019-]+@[\p{L}\p{N}-]+(?:\.[\p{L}\p{N}-]+)+/gu,
];

/** Defense-in-depth scrub over already-whitelisted payloads. */
export function sanitizeDiag<T>(v: T, depth = 0): T {
  if (depth > 8) return "[depth]" as any;
  if (typeof v === "string") {
    let s: string = v;
    for (const re of SECRETISH) s = s.replace(re, "[redacted]");
    return s.slice(0, 2000) as any;
  }
  if (Array.isArray(v)) return v.slice(0, 200).map((x) => sanitizeDiag(x, depth + 1)) as any;
  if (v && typeof v === "object") {
    const out: any = {};
    for (const [k, val] of Object.entries(v as any).slice(0, 100)) {
      out[k] = sanitizeDiag(val, depth + 1);
    }
    return out;
  }
  return v;
}

/** Arguments for the daemon's `memory_census` RPC from the `daemon` probe's
 *  query (?census=1&root=module.attr&force=1), or null when `root` is not a
 *  plain dotted name. 2026-11-18, KNOWN BROKEN #55: the root is read by the
 *  daemon as module and attribute names only, never evaluated. */
export function daemonCensusArgs(root: unknown, force: unknown): { root: string | null; force: boolean } | null {
  const f = String(force ?? "") === "1";
  if (root === undefined || root === null || root === "") return { root: null, force: f };
  if (typeof root !== "string" || !/^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*){1,7}$/.test(root)) return null;
  return { root, force: f };
}

// ── 2026-11-02: `lots` and `option_bars` helpers (see the DIAG_PROBES comment) ──

const OCC_RE = /^[A-Z]{1,6}\d{6}[CP]\d{8}$/;

/** One closed lot of the sleeve ledger's walk (sleeveLedger.realizedEvents)
 *  for the `lots` probe — whitelist shaping like orderRow / positionRow. The
 *  walk records the closing fill's direction (−1 sold a long, +1 covered a
 *  short), the quantity closed, its basis (qty × avg entry × multiplier) and
 *  the P&L; entry and exit prices per share are recovered from those. */
export function lotRow(e: { symbol: string; t: number; pnl: number; openedAt: number | null; qty: number; closeDir: 1 | -1; basis: number }): Record<string, unknown> {
  const symbol = String(e?.symbol || "");
  const option = OCC_RE.test(symbol);
  const mult = option ? 100 : 1;
  const qty = num(e?.qty), basis = num(e?.basis), pnl = num(e?.pnl), t = num(e?.t);
  const side = e?.closeDir === 1 ? "short" : "long";
  const entry = qty && basis !== null ? basis / (qty * mult) : null;
  const exit = entry !== null && qty && pnl !== null ? entry + (pnl / (qty * mult)) * (side === "long" ? 1 : -1) : null;
  const r4 = (v: number | null) => (v === null ? null : Math.round(v * 10000) / 10000);
  return {
    symbol, option, side, qty, closeDir: e?.closeDir === 1 ? 1 : -1,
    openedAt: e?.openedAt ? new Date(e.openedAt).toISOString() : null,
    closedAt: t !== null ? new Date(t).toISOString() : null,
    basis, pnl,
    returnPct: basis && pnl !== null ? Math.round((pnl / basis) * 10000) / 100 : null,
    entryPrice: r4(entry), exitPrice: r4(exit),
  };
}

export const OPTION_BARS_MAX_SYMBOLS = 10;
export const OPTION_BARS_MAX_DAYS = 400;
export const OPTION_BARS_DEFAULT_DAYS = 120;
export const OPTION_BARS_MAX_PAGES = 5;

/** The `option_bars` query: OCC contracts only (≤ OPTION_BARS_MAX_SYMBOLS),
 *  a YYYY-MM-DD window of at most OPTION_BARS_MAX_DAYS, defaulting to the
 *  last OPTION_BARS_DEFAULT_DAYS. Pure. */
export function optionBarsQuery(q: Record<string, unknown>, nowMs = Date.now()):
  { ok: true; symbols: string[]; start: string; end: string } | { ok: false; error: string } {
  const raw = String(q.symbols ?? q.symbol ?? "").toUpperCase().split(",").map((x) => x.trim()).filter(Boolean);
  if (!raw.length) return { ok: false, error: "symbols required (comma-separated OCC contracts)" };
  if (raw.length > OPTION_BARS_MAX_SYMBOLS) return { ok: false, error: `at most ${OPTION_BARS_MAX_SYMBOLS} symbols` };
  const bad = raw.find((x) => !OCC_RE.test(x));
  if (bad) return { ok: false, error: `not an OCC contract symbol: ${bad}` };
  const ymd = /^\d{4}-\d{2}-\d{2}$/;
  const end = String(q.end ?? "").trim() || new Date(nowMs).toISOString().slice(0, 10);
  const start = String(q.start ?? "").trim() || new Date(nowMs - OPTION_BARS_DEFAULT_DAYS * 86_400_000).toISOString().slice(0, 10);
  if (!ymd.test(start) || !ymd.test(end)) return { ok: false, error: "start/end must be YYYY-MM-DD" };
  const days = (Date.parse(`${end}T00:00:00Z`) - Date.parse(`${start}T00:00:00Z`)) / 86_400_000;
  if (!Number.isFinite(days) || days < 0) return { ok: false, error: "end precedes start" };
  if (days > OPTION_BARS_MAX_DAYS) return { ok: false, error: `window above ${OPTION_BARS_MAX_DAYS} days` };
  return { ok: true, symbols: [...new Set(raw)], start, end };
}

/** Alpaca market data: historical daily option bars (docs read 2026-10-27,
 *  server/optionsEntitlements.ts). Keys travel in headers, never here. */
export function optionBarsUrl(symbols: readonly string[], start: string, end: string, pageToken?: string): string {
  const u = `https://data.alpaca.markets/v1beta1/options/bars?symbols=${encodeURIComponent(symbols.join(","))}&timeframe=1Day&start=${start}&end=${end}&limit=10000&sort=asc`;
  return pageToken ? `${u}&page_token=${encodeURIComponent(pageToken)}` : u;
}
