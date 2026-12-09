# The API between the two products: what the trading bot reads from the map/data side today

Written 2026-12-07 at main v1.0.1606 (`be677ab`), for Workstream E of the owner's
GridVision Map Overhaul directive (2026-12-06). This is a list, not a split: nothing
moves in this pass. Every line number below is from that commit and will drift.

The owner's rule for the split: SEC / Form 4 filing layers stay with the bot product.
Everything else (ADS-B, AIS, satellites, 3D, Moon and solar system, replay, disruptions)
goes with the map.

## The short version

- The trading side makes **no HTTP call** to `/api/data/*` or `/api/v1/*` today. Every
  read below is an in-process import or a file on the shared volume.
- **One live trading decision reads a file the data side writes** (the dealer-gamma
  filter, C1 below). It is the only map-to-bot data dependency in the order path.
- **One live order gate imports a data-side module** for a calendar parser (C2). The
  data it parses is the bot's own; only the import edge crosses the line.
- Everything else the bot touches on the data side is one of: an owner page, a diag
  probe, a health check, or a data job that happens to be scheduled from the bot's loop.
- None of the 64 `/api/v1/*` routes serves what the bot reads. The contract below is
  new surface, not a rename.

## Contract candidates: reads the bot product needs after a split

These become versioned routes. Shapes are copied from the code's own types.

### C1. Dealer-gamma summary (live decision path)

- **Today:** `dealer_gamma.py` reads `<DATA_DIR>/voltrade_squeeze_gex_summary.json`
  from disk (dealer_gamma.py:142-173). `server/squeezeGex.ts` writes it atomically from
  its 6-hour poll (squeezeGex.ts:126-131; the poll boots from routes.ts:3639).
- **Used by:** the options scanner (options_scanner.py:2260-2269), Tier-1 CSP
  (tiered_strategy.py:1142-1158) and bot_engine.py:5318. It skips new two-sided or
  call-side short premium when `rank252 < 0.2`.
- **Request:** none (one current summary).
- **Response** (squeezeGex.ts:85-95):
  ```ts
  interface SqueezeSummary {
    v: 1;
    source: string;
    fetchedAt: string;           // when the file was read for this summary
    asOf: string | null;         // the SPX session the latest row describes
    firstDate: string | null;
    rows: number;
    rank252: number | null;      // null for fewer than 252 rows
    rankRows: number;
    gexNegative: boolean | null; // the sign only; the value is never kept
  }
  ```
  The Python reader validates `asOf, rows, rank252, gexNegative, fetchedAt` only.
- **Proposed route:** `GET /api/v1/signals/dealer-gamma` returning the envelope with
  `data: SqueezeSummary`.
- **Open point for the owner:** which product owns this poll. It is a financial
  series, not a map layer. Declaring it bot-side removes the dependency without a
  route. The SqueezeMetrics terms question is already in wishlist.md and decides
  whether it can be served to anyone else at all.

### C2. Market calendar (live order gate; import edge only)

- **Today:** bot.ts:151 imports `marketHolidays` / `marketHalfDays` from
  `server/optionsChainArchive.ts` (:275, :288). They parse the bot's own
  `market_calendar.py`. Callers: the broker-clock order gate (bot.ts:906), the Tier-2
  scan gate (11413), and the Today tile, daily line and close-reading window (1374,
  2786, 2877, 4005, 9424).
- **Shape:** `marketHolidays(): Set<string>`, `marketHalfDays(): Set<string>`, members
  `YYYY-MM-DD`; both degrade to an empty set if the file cannot be read.
- **Proposed:** no route. Move the two parsers into a bot-side module and have
  `optionsChainArchive.ts` and `jobHeartbeat.ts` take the calendar as an argument or
  from a small shared package. `market_calendar.py` data is a FROZEN PATH; the parser
  is not.

### C3. Form 4 window for the ticker dossier (owner page; SEC, stays with the bot)

- **Today:** bot.ts:3047 calls `readFilingHistory(30, undefined, undefined, 4000)` from
  `server/edgarForm4.ts:544`, which reads `<archive>/filings/<day>.jsonl[.gz]`.
- **Request:** `readFilingHistory(days = 30, baseDir?, nowMs?, maxFilings = 2000): Form4Filing[]`.
- **Response** (edgarForm4.ts:26-75): `Form4Filing extends ParsedForm4 { accession;
  filedAt: string | null; cik; indexUrl; form?: "4" | "4/A"; backfilledAt? }`, with
  `ParsedForm4 { issuerCik; issuerName; issuerTradingSymbol; periodOfReport; owners:
  Form4Owner[]; transactions: Form4Transaction[] }`.
- **Proposed:** none needed. Under the owner's rule the Form 4 archive and its routes
  (`/api/data/insider`, `/api/v1/data/insider[-history]`) go with the bot, so this read
  stays in-process.

### C4. Option-chain IV30 and Cboe VIX for the forecast (owner page; shadow only)

- **Today:** bot.ts:6751-6753 calls `listChainDays()` and `iv30ForDays([day], …, 1)`
  (`server/chainIv.ts:150, 189`); bot.ts:6772-6779 calls `latestCboeVix()` /
  `refreshCboeVix()` (`server/cboeVix.ts:321, 328`).
- **Shapes:**
  ```ts
  iv30ForDays(days: readonly string[], baseDir?, nowMs?, maxCompute?)
    => { rows: Iv30Row[]; computed: number; cached: number; pending: string[] }
  interface Iv30Row { day: string; u: string; iv30: number | null;
    method: "interp" | "nearest" | null; dteLo: number | null; dteHi: number | null;
    n: number; expiries: number }
  latestCboeVix() => { at: number; latest: CboeVixDay; recent: CboeVixDay[] } | null
  ```
  The forecast uses `{u, iv30}` and `.latest` only.
- **Proposed:** both archives are financial (option chains, VIX term structure) and go
  with the bot. No route. `/api/v1/stats/vix-term-structure` already serves the VIX
  series publicly and stays where the archive goes.

### C5. Signal attribution and stream signals (bot-side already)

- `server/signals.ts` (`/api/bot/signals`, bot.ts:2954) wraps the Python
  `signal_attribution.get_signal_attribution()`. `server/streamSignals.ts` logs to
  `voltrade_stream_signals.jsonl` from the Alpaca bar handler (bot.ts:10842-10848,
  "measured, never traded").
- Neither touches a datacore archive. Both move with the bot as they are. The
  attribution body has no TypeScript type (`Record<string, unknown>`); it needs one
  before it is anyone's contract.

## Not contract: reads that move rather than become routes

| What | Where | Goes to |
|---|---|---|
| Diag probes over map archives: `archive`, `gnss_integrity`, `gnss_integrity_daily`, `portdwell_window`, `portdwell_weekly_captured`, `shadowfleet_gate1`, `spaceweather_storm`, `archive_day_counts`, the GitHub poll-health probe | bot.ts:4521-5299 (the diag switch lives in bot.ts) | A map-side diag module with the same token check |
| Diag probes over SEC / financial work: `midas_quarter`, `fdic_gate2`, `chain_iv30`, `chain_csp_entry`, `chain_vs`, the eleven status getters, `squeeze_gex` | same switch | Stay with the bot |
| Weekly port-dwell capture | bot.ts:8877-8879 (Tier-3 step 7) | The map service's own scheduler |
| CFTC COT daily update | bot.ts:8817-8836 (Tier-3 step 5); the only reader is `streamsInventory.ts:166` | The map service's scheduler (the Node COT poll already serves `/api/data/cot`) |
| Form 4 bulk update | bot.ts:8838-8858 (Tier-3 step 6) | Stays with the bot (SEC) |
| Map checks inside `/api/health`: feeds, charts, licensing, pipeline-health history | bot.ts:2326-2425 | The map service's own `/api/health`. Licensing can set `status: "degraded"` today, so the bot's health must stop carrying it |
| Trading research jobs booted from routes.ts: walk-forward, price panel, edge P2, lazy prices, event study, earnings QoQ | routes.ts:156-171 | The bot service's boot |

## Shared modules that must be split or duplicated first

- `server/jobHeartbeat.ts`: imports `bisectionFlags` (the Tier-2 / Tier-3 trading
  flags) at :29, and its `JOB_REGISTRY` lists trading and data jobs together. The new
  replay modules (`chokepointTransits.ts`, `disruptionEvents.ts`) reach trading code
  only through it.
- `server/datacoreArchive.ts` `archiveBaseDir`: used by map archives and by the
  bot-side financial archives (option chains, VIX, Form 4, site report).
- Client: `client/src/bot/chart/BotChart.tsx:11-13` imports `@/render/frameCore`,
  `@/render/zoomInput` and `@/lib/deviceTier`. The render core becomes a shared
  package, or the bot chart gets its own copy.
- `client/src/pages/home.tsx:19` imports `../bot/popout`. The map page
  (`pages/datamap.tsx` and its libs) imports no bot code.

## What the existing `/api/v1` surface is

All in `server/routes.ts`. Three public routes (`/meta` 4271, `/agent-tools` 4275,
`/openapi.json` 4280); 61 keyed routes behind `requireApiKey` (4243-4262: `x-api-key`
header or `?api_key=`, per-tier rate limit with `retry-after`, usage metered). Every
keyed answer is wrapped by `v1Envelope` (4263-4269):

```ts
{ api_version: "v1", ...LICENSE_MARKS[mark], generated_at: string,
  disclaimer: "data as-is; not for safety-of-life use", data }
```

Any route added for C1 uses the same key check and envelope. Routes that go with the
bot under the SEC rule: `/data/insider[-history]`, `/data/13f-holdings[-history]`,
`/data/earnings-language[-history]`, `/stats/secftd`, `/stats/midas`. The replay and
disruption routes added this month (`/replay/window` 4429, `/disruptions` 4450) go with
the map.

## What the boundary test enforces, and what it misses

`test_spinout_boundary.py`:

- Direction 1 (:60-109): only `routes.ts` may import `./bot`. The scan is
  `glob("server/*.ts")`: not recursive, and not the client.
- Direction 2 (:68-157): eight trading files plus `strategies/*.py` may not contain
  the word `datacore`.

Gaps, in order of consequence:

1. It cannot see C1. The summary path never contains "datacore", and
   `dealer_gamma.py` is not in the scanned list.
2. It never checks the direction this document lists: bot.ts importing data modules.
3. `server/providers/**` (arriving with the feeds work) and any other subdirectory are
   outside the glob.
4. No client check: nothing stops a map-side client file importing `client/src/bot/**`.

Checked by hand at this commit: `replayWindow.ts`, `replayGnss.ts`, `replayTfr.ts`,
`replayGrid.ts`, `gridStress.ts`, `waterViolators.ts`, `euDayAheadPrices.ts`,
`lib/mapViewMemory.ts`, `lib/baseImagery.ts`, `render/imageryZoomLimit.ts`,
`render/mapBaseConfig.ts` and `lib/elevation*.ts` import no trading code.

## Order of work when the split is started

1. Extend the boundary test: recursive server scan, a client rule (map-side files may
   not import `client/src/bot/**`), and an allowlist of the data modules bot.ts may
   import that can only shrink.
2. C2: move the calendar parsers bot-side (removes the only data-module import in the
   order path).
3. C1: the owner decides which product owns the dealer-gamma poll; either move it or
   add the route and have `dealer_gamma.py` read it with the file as the fallback.
4. Move the map diag probes, the port-dwell and COT jobs, and the map health checks
   out of bot.ts. Move the research-job boots out of routes.ts.
5. Split `jobHeartbeat` and the archive base-dir helper; decide the render core's home.

## Not determined here

- The full response schema of `signal_attribution.get_signal_attribution()`: it exists
  only in the Python.
- Whether the standalone ADS-B app and the World Replay backend prompts (owner's Claude
  Docs) name routes that differ from the ones above. Those prompts keep their own
  scope; this list covers only what the bot reads.
