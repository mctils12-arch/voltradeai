# VolTradeAI master status

Last updated: 2026-10-29 ~06:00 UTC (master-plan session, overnight push). The daily after-close routine (`voltrade-improve-close`) updates this file from now on.

**Where the bot stands.** Since May 6 the account is −7.73% while SPY is +5.78% (gap −13.5 pp, `/api/diag/benchmark`, 2026-10-29). Since 2026-10-28 evening, **new stock entries and every options open are in SHADOW MODE** (human directive): the bot logs what it would buy instead of buying. The floor basket (QQQ/SMH/KWEB/VXUS + GLD) and every exit stay live. The regime engine is live (CALM_BULL, exposure 0.75 on day 1). Nothing the bot scores with has shown out-of-sample skill yet; the new Brain page and the 2016+ walk-forward exist to find out honestly.

## Done (merged to main)

### Phase 0: inventory
- **Audit (#1476):** `docs/audits/trading-engine-audit.md` (the Prompt 1 audit).
- **Brain inventory (#1476):** `research/brain_inventory.md` lists every input, rule and model, each marked live, constant, dead or broken.

### Phase 2: the bot runs correctly
| PR | Fix |
|---|---|
| #1480 | **N3:** an RSI-overbought "SELL" is no longer executed as a BUY. It is dropped and logged as `rejected_bearish_stock_signal`. |
| #1489 | **N2:** the morning queue can no longer open a naked stock short. Options-intended entries are skipped and audited. |
| #1481 | **N15:** a halt (kill switch, circuit breaker or weekly pause) now blocks entries only. Stops, scale-outs, trails, time stops and POS-KILL keep running, and the −10% drawdown check runs under the breaker. |
| #1482 | **N15:** while halted, `options_manager` exits keep running, with rolls turned into closes. |
| #1483 | **N9:** the Python 18% drawdown halt keeps options exits running. |
| #1495 | **N14:** SVXY third-leg size capped at 15% of equity (was 40%). |
| #1492 | **Scheduler:** the daily 4am branch (resets, retrain, backup) now actually runs, once per ET day and restart-safe. The off-site backup push to this **public** repo is disabled. |
| #1499 | **N14/N20:** SVXY gets a vol-spike exit (VXX ratio > 1.25), a −10% stop, a 24h re-entry cooldown, and buy/exit dwell. |
| #1500 | **N18:** a 0% floor target (BEAR/PANIC) now exits every basket member (QQQ, SMH, KWEB, VXUS), unwinding covered calls first. |
| #1501 | **Options archive:** captures after the close (16:30–18:30 ET), labels files with the ET trading date, and runs once per day. |
| #1502 | Regime engine: an unbound `logger` in two error handlers fixed (prerequisite for turning the flags on). |
| #1503, #1504 | Merged by the new improvement routines: N13 (the drawdown sizing scalar now reads `equityPeak`) and N11 (the Python options-slot cap reads `system_config`). |
| #1494 | **Timeouts:** callers' timeouts are honoured (no more 10 s kill), the ML retrain runs in its own lane with a 20-minute budget, and a timeout kills the whole process group so no orphans survive. |

### Phase 3: no silent failures
- **#1490:** every scheduled job writes a heartbeat (start, finish, status). The `/api/diag/heartbeats` probe evaluates each job as ok, late, missing, errored or not due. `/api/health` shows a jobs block that never changes the deploy gate.
- **Independent watchdog:** the `voltrade-watchdog` routine runs outside `bot.ts` and the daemon. It checks hourly from 10:23 to 16:23 ET and again at 21:23 ET on weekdays, and alerts only on failure.
- **Daily pre-open check:** the `voltrade-preopen-health` routine runs at 08:41 ET on weekdays. It checks that scans ran, the retrain finished and exits fired, plus errors and performance vs SPY, and alerts only on failure.

### Phase 6: research and data
- **#1478 `options_entitlements` probe.** Live result:
  - **Alpaca:** gives free real daily open interest (in the contracts list), historical options trades and daily bars with volume. OPRA real-time is refused (403), and Alpaca has no historical quotes.
  - **Polygon:** reference data only; snapshots, trades and quotes are refused (403).
- **#1479:** three published edges pre-registered for shadow tests: dealer-gamma volatility timing, opportunistic insider buying, and an implied-volatility-spread screen for puts to sell. Floor-basket memo: keep it, and test the exposure schedule instead.

### Phase 8: continuous loop
- **New routines:** `voltrade-improve-midday` (12:37 ET) and `voltrade-improve-close` (16:47 ET). Each run watches the bot, fixes bugs through PRs (bug fixes auto-merge on green), ships strategy, sizing and model changes in shadow only, and sends one daily summary.
- **No more empty log PRs:** the new routines never open a PR just to log "[NO-ACTION]".

### Overnight 2026-10-28 → 29 (human: "merge freely tonight")
| PR | What |
|---|---|
| #1502, #1508–#1510, #1514 | **Regime engine live** (flags on by config, env wins), legacy-vs-engine counterfactual log, ML-ready regime snapshot (ML not built), FINDINGS next steps + RUNBOOK §7 |
| #1511, #1512 | **N6:** ETF substitution sized by the ETF's own price; leveraged ETFs force-exit after 5 days |
| #1513 | **N8:** tier sizing reaches CSP execution; collateral capped at 8% |
| #1524 | **Shadow mode:** stock entries + whole options sleeve logged, not traded (`VOLTRADE_SHADOW_ENTRIES=off` on Railway rolls back without a deploy). Found: the QQQ-put convexity overlay was live despite `enabled=False` (no reader) — now shadowed |
| #1538 | Bot page shows the shadow state + today's would-be entries |
| #1517, #1518 | Options archive: full chains, gamma/volume/spot (schema v2) |
| #1519–#1521, #1525 | Measurement: real broker fills, orphan option exits attributed, 30-day audit retention, cockpit numbers |
| #1526 | **Daily bot-vs-SPY scoreboard** on the bot page (`/api/bot/scoreboard`) |
| #1527, #1528 | Source-validation harness + forward selection + ablation (shadow) |
| #1529–#1533 | ML honesty: purged CV, earnings look-ahead removed, v3 PIT features + exit-aligned label, v3 candidate (shadow; AUC ≈ 0.50) |
| #1535 | Weekly forecast screen (shadow) |
| #1515 | **Edge P1 dealer gamma: gate-2 PASS** (t −9.6 full, −7.3 holdout); nothing trades — gate 1 (own GEX from Alpaca OI) open |
| #1516, #1523, #1534, #1537 | Alpaca free bars: history starts **2016-01-04, not 2010**; delisted names covered from 2016 → nightly **2016+ survivorship-reduced price panel** (first build running) |
| #1536 | Branch-cleanup plan + apply script (agent proxy can't delete branches — human runs it) |
| #1539 | Expired login now sends you to sign-in instead of a fake "service unavailable" |
| #1540 | **Brain page** (owner tab): every input/rule/model live/shadow/off, short- vs long-term evidence, best combinations discounted for N tried |
| #1541 | **Ticker dossier v1** (replaces the AI-Engine look-up): market → sector → stock → options → events, calibrated 68%/90% range bands, trade plan (stop/target/reward:risk/P(target first), position-size helper), direction only with a measured record; every served range/plan graded nightly |
| #1542 | **Event-reaction study** (pre-registered, 4,511 issuers 2016–2026): insider clusters, 8-K 1.01/4.02/5.02 — reactions happen on day 0–1; **no "not yet priced in" signal** passes |
| #1543, #1544 | `price_panel.py` (Python reader, TS parity) + **2016+ point-in-time walk-forward** of the score's price inputs vs SPY and random entry (weekly job; feeds the Brain long-term column) |
| #1545 | Dossier events: the unvalidated "not priced in" flag replaced by measured event history (5.02 deliberately not mapped) |
| (other session) #1522 | Edge P1 GEX/DIX shadow archive stream |

### Findings
- **Shadow dedup (#1475):** taken candidates are no better than rejected ones; the whole candidate pool loses money on average (−1.45% at +5 days); score quintiles run roughly backwards. So I did not build the BUY-only filter.
- **ML honesty:** with the leaks removed, AUC is about 0.50 for both the current model and the v3 candidate. The current "58% accuracy" comes from the leak.

## In flight
- 2026-12-16 ~11:40 UTC (overnight completion sweep, Mike's 2026-12-15 directive). All of the 2026-12-15 sessions' branches were finished or merged tonight: cables #2092, underwater sensors #2093, legend #2095, layer freshness contract #2099, one freshness ruler #2100, wind turbines #2102, dams #2104, comm towers #2105. Every branch below is finished, tested on the combined stack, and STACKED IN THIS ORDER. Each one is rebased onto main and re-versioned (main+1) just before its PR. If a PR is not open when you read this, the 09:30 ET deploy window stopped the run. The 16:47 ET routine then ships them in order after the close, one PR each: `git rebase --onto origin/main <old parent> <branch>`, set the version to main+1 on the commit's own experiments header, and keep both sides of research/* conflicts:
  1. `claude/layer-data-centers-v2`: OSM data centers + nearest mapped substation.
  2. `claude/dedup-time-formatters-v2`: time copies folded into lib/timeDisplay.ts, plus a ratchet test.
  3. `claude/dedup-unit-constants-v2`: unit constants from lib/units.ts, plus a ratchet test; also migrates dams.ts's FT_TO_M.
  4. `claude/dedup-raf-loops-v2`: datamap's private rAF loops onto frameCore, 14 -> 8.
  5. `claude/weekly-imagery-refresh-v2`: the weekly imagery job (retrain blocked, see wishlist 2026-12-16).
  6. `claude/altitude-bands-schema-v2`: Part 19 slice 1, height bands on every layer.
  7. `claude/gps-interference-cloud-v2`: Part 19.3, the GPS interference cloud. Check it on real traffic after deploy.
  PR bodies were written for each and are reproduced in the PRs that were opened.
- NOT DONE (blocked, in wishlist.md 2026-12-16): the Africa + Oceania power grid (no R2 write credentials in the session; the extracts are reachable), the RunPod retrain (no RUNPOD_API_KEY in the session, and the server-side watchdog needs Mike's decision), the splat city integration and Charlotte/NYC 3D from lidar (not started tonight), and space weather on an ionosphere shell (Part 19.4, next).
Nothing queued from the master-plan session (as of 2026-10-29 ~06:10 UTC). Routines: new work starts from the "Waiting on me" and "Parked" lists below.

### Road network (item 21) — queued remainder (2026-12-16)
US shipped as layer `roads` (FHWA HPMS, scripts/roads_build.py). Queued, same client layer (lib/roads.ts) and the same tile schema (cls/ref/name/lanes/oneway/fac/spd):
- Other countries: OpenStreetMap motorway/trunk/primary (+secondary at z9) through a reachable extract (Overpass and Geofabrik are blocked from the build shell); `lanes` "not tagged" where absent. One subagent per region: Canada, Mexico, Europe, Asia, rest.
- Direction-of-travel arrows: only from a source that states the direction (OSM oneway=* digitised in the travel direction). HPMS does not publish it, so the US layer draws a one-way stripe without a direction.
- Ramps and collectors at deep zoom (HPMS facility type 4, functional systems 5-6), if the owner wants them.

## Waiting on me (Mike)

1. **Old routines + email.** I can't edit routines you created. Please disable voltrade-daily-am / -midday / -close, voltrade-edge / -edge-late (they open "[NO-ACTION]" PRs = the GitHub emails), optionally voltrade-product-am/-pm/-eve. Attach Gmail to the new routines (watchdog, preopen-health, improve-midday, improve-close, regime reads) if you want email instead of push notifications.
2. **Branch cleanup (approved, needs your hands).** The agent proxy refuses branch deletes/tag pushes. From any clone with push access: `bash scripts/branch_cleanup_apply.sh` (dry run) then `--apply` — tags 86 unique branches `archive/<name>`, deletes 805 merged + `data-backup`; skips main, celestial-catalog-data, open PRs, <24h tips, branches named in code. Also: turn on GitHub "Automatically delete head branches".
3. **Price history before 2016** is not free (Alpaca starts 2016-01-04). EODHD ≈ $20 would extend the panel; no-paid-data rule means it waits for your call.
4. **Shadow mode is your switch.** To re-enable entries: Railway env `VOLTRADE_SHADOW_ENTRIES=off` (or `stocks` / `options` to keep one sleeve shadowed). The routines are told never to flip it.
5. **Rule calls (unchanged from 10-28):** kill-toggle scope, N3 overbought drop, SVXY 10% stop/24h cooldown, N8 8% collateral cap, overnight research window off. Options-archive day-shift relabel (07-06→10-27) still open.
6. **Dossier choice made for you:** 8-K Item 5.02 (officer changes) shows no history line, because the study's −1.16% applies only to text-classified sudden CEO/CFO exits. Say if you'd rather see it with a caveat.

## Parked in shadow mode (built; log only; never trade until they pass)
| Item | What it would do | Test it must pass | Read |
|---|---|---|---|
| Stock entries + options sleeve (shadow mode) | Everything the bot would have bought | `shadow_mode_entry` outcomes vs the pre-switch taken bucket and vs SPY | +20 trading days (~2026-11-27); human decides |
| Ticker dossier ranges + trade plans | Calibrated ranges and stop/target plans | 68% band contains 60–80%, 90% band ≥ 83%, plan outcomes ≈ simulated odds (n ≥ 100) | nightly ledger, on the dossier |
| 2016+ walk-forward of score inputs | Long-term evidence for the stock score | IC/top-10 vs random entry after Bonferroni/DSR | first weekend after a complete panel |
| ML v3 candidate | Replace the leaky v2 | Beat random entry + base rate on an honest holdout (today AUC ≈ 0.50) | weekly job; probe `ml_v3` |
| Weekly forecast screen | Direction/range calls | Positive Brier skill after 8 weekly batches | ~2026-12-25 |
| Source-validation + ablation | Which sources help/hurt | BH pass per source; ablation un-inverts the score | needs ~100 labelled rows |
| Edge P1 dealer gamma | Hold short premium when gamma is low | Gate 1: own GEX (Alpaca OI) vs SqueezeMetrics; then gate 3 rule sim | after gate 1 |
| Event history (dossier) | Context only — no signal | E4 replication on the untouched 61% of 5.02; E2 1.01+(3.02/2.03) pre-reg; rerun on the delisting-inclusive panel | open questions |
| IV-spread put screen (P3) | Rank puts to sell | 52-week forward read | 2027-10 |

## HAND-OFF — /data map parallel build, 2026-12-16 (02:07–09:05 ET session)

Landed this session (merged to main, one PR each): #2093 ocean sensors (finished), #2096 choropleth cap
(steel overlay), #2097 ship-track two-transmitter fix, #2101 freshness contract (v3 delta over #2099),
#2103 runtime layer status, #2106 geodesic curved cables, #2108 line hierarchy + tap-to-trace,
#2110 port anchorage waits, #2114 US roads (HPMS), #2115 Cameras group + floating viewer + Caltrans.

**For the 16:47 ET after-close routine / nightly product routine — branches pushed, reviewed by builders,
NOT yet PR'd (the deploy window closed). Land ONE AT A TIME in this order** (fresh branch from main,
cherry-pick the branch's own commits, version read-and-increment, regenerate UI_COVERAGE.md with
`python3 scripts/ui_coverage.py --write`, add each layer's datacore/layer_sources.json row — the rows are
written in each branch's experiments.md entry):
1. claude/severe-storms — SPC storm reports + Day-1 outlook (new `storm_reports`), NWS tornado/svr warning styling in `alerts`.
2. claude/hurricanes — NHC tracks/cones/wind radii (new `hurricanes`). Stacked on line-hierarchy (merged): take only its own 5 commits.
3. claude/wildfire-perimeters — WFIGS perimeters (new `fire_perimeters`).
4. claude/lightning — GOES-18/19 GLM flashes (new); adds h5py to requirements.txt.
5. claude/airport-weather — METAR/TAF for 5,064 stations (new), tied to faa_airports card.
6. claude/tide-gauges — CO-OPS 302 stations (new).
7. claude/air-quality — AirNow hourly files, ~2,273 monitors (new `air_monitors`); OpenAQ awaits key.
8. claude/snow-depth — SNOTEL 919 stations (new `snow_depth`).
9. claude/rivergauges-national — extends `rivergauges` to 10,634 USGS sites, corridor kept as a filter.
10. claude/sea-surface-temp — GIBS GHRSST MUR (new `sst`).
11. claude/refineries — EIA-820, 129 refineries (new).
12. claude/critical-minerals — USGS critical-mineral deposits v3.0, 1,271 (new).
13. claude/altitude-bands-schema (another session's branch, shared/heightBands.ts) THEN claude/airspace-3d — FAA Class B/C/D volumes (new `faa_airspace`).
14. claude/rail-network — FRA/BTS NARN, 296k segments, 43.9 MB pmtiles (new `rail_network`); stacked on line-hierarchy: own commits only.
15. claude/cameras-us-dot — WA 1,635 / IA 1,241 / NC 1,313 live; OH, GA, AZ, NV, ID, UT built awaiting keys.
16. claude/cameras-gov-intl — USGS Ashcam 228, NOAA BuoyCAM 81, Finland Digitraffic 2,282, BC DriveBC 1,045.
Expect small conflicts in datamap.tsx (Detail kind list, legend condition, PINNED_GAP, layer counts) — keep both sides.
bench:layers was not run on most new layers (the bench reads the deployed registry) — run it after each deploy.

**Queued (not built):** cameras snapped to roads + roads registered via lineHierarchy.registerLineStyle +
tap a road to list its cameras (both modules on main; wire `lib/roads.ts snapToRoad/segmentsAlongRoad` into the
camera ingest snap hook); road one-way direction arrows (HPMS has no direction — needs OSM); roads and rail
outside North America (Overpass/Geofabrik blocked from sessions); pipelines geodesic re-bake (needs Overpass);
FAA WeatherCams (401 — wishlist asks FAA); NPS (no live frames), Windy (NC), NY/MN/OR/FL/VA/CO/TX/MI/MT DOT feeds,
NZ/NO/NSW/ON/AB/QC cameras; WI and PA DOT blocked by terms; SUA volumes (activation unknowable); hurricane
forecast wind radii; roads_us.pmtiles (82 MB) to R2 once a session has R2 write credentials; the 768 px map
controls drawn over the left detail card (seen by every builder).
