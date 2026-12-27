# SCALE PROGRAM — "everything on, more data, no loss of detail/latency/info"

INSTALLED 2026-07-07 by human directive (screenshot: /data LAYERS
panel showing a red "heavy load" badge with 6/6 BASE on): "how do we
get this to run faster with all information on — we will add way more
than what we have now and we don't want to lose info or data latency
or details." Multi-session program like GRID VISION / ANALYST CONSOLE;
RESUME STATE at the bottom is authoritative. CLAUDE.md governs HOW
everything ships; this names WHAT scale requires.

## THE REFRAME (the whole program in one idea)

You never lose data, because STORAGE fidelity and RENDER fidelity are
different problems:
- STORAGE: the archives keep EVERYTHING, forever, at full resolution.
  Adding 10x more streams changes storage, never the map's frame time.
- RENDER: the map only ever draws what is in the current VIEWPORT at a
  zoom-appropriate level of detail. The screen shows a few thousand
  features whether the platform holds 25 streams or 250.

"All layers on" must cost ~the same regardless of total data volume.
The "heavy load" badge is honest today (it sums the static cost of
active layers); the program makes that cost VIEWPORT-REAL and small,
so the badge rarely trips even with everything on. Detail is not
dropped — it is REVEALED on zoom. Anything that instead just turns
layers off, or decimates harder globally, trades away one of the
three constraints; this architecture satisfies all three at once.

## THE THREE LEVERS (priority order; each its own PR slice)

### S1 — VIEWPORT-BOUNDED SERVING (bbox + zoom). THE unlock.
Today several layers fetch broad/national data and the client renders
all of it. Change: every layer data request carries the map's current
bounding box + zoom; the server returns only features inside the view
at that zoom's density. Pan/zoom → debounced refetch (the client
already has fetch/poll discipline from P-PERF). Rendered volume
becomes ~constant, independent of total archive size. This is the
single biggest win and the precondition for the rest. Touches every
layer's fetch path — sequence it as: (a) add bbox/zoom params to the
shared datacore serving helper; (b) migrate the densest layers first
(aircraft, vessels), one PR each, harness perf gate proving flat
frame-time as data grows; (c) sweep the rest.

### S2 — SERVER-SIDE TILING / AGGREGATION for dense point layers.
Aircraft/vessels are tens of thousands of points (78k aircraft near
Cushing in a week). Pre-aggregate into a tile pyramid or cluster grid
keyed by zoom (the "2.7k" cluster bubbles are this idea done
client-side — move it server-side). Low zoom ships hundreds of cluster
counts; high zoom ships the individual features for that tile only.
Reuse the vector-tile/decimation tooling from the power-grid build
(DM-2). Full detail preserved in the archive AND revealed on zoom.

### S3 — SPATIAL INDEX on the archives. THE latency answer.
Archives are JSONL day-files; "everything near here" currently SCANS
files (the W4 query engine does this per request — fine now, the
latency risk at 10x). Add a spatial index so a viewport query is
O(log n), not O(scan): SQLite R*Tree (better-sqlite3 is already in the
stack) or a geohash/tile key stamped at ingest, updated append-only
alongside the JSONL. Query time stays FLAT as data grows — this is
what keeps "no added latency" true when the archive is 10x bigger.

## SUPPORTING MOVES (fold into the slices above)
- CLIENT GPU RENDERING: any marker-based layer → MapLibre GeoJSON
  source + data-driven style layers (GPU draws 100k+ features fine;
  chokes on thousands of DOM markers). Audit which layers still use
  markers.
- PROGRESSIVE / PRIORITY LOAD: base + highest-value layers paint
  first, the rest stream in with skeletons (perceived-performance rule
  already gated in the harness).
- OFF-SCREEN = FREE: a layer "on" with no features in view costs
  nothing — falls out of S1 automatically.
- VIEWPORT-AWARE "heavy load" BADGE: once serving is bbox-bounded, the
  real cost is "features currently rendered," so the advisory should
  reflect that, not the static per-layer cost sum. Update after S1.

## HONESTY / NON-NEGOTIABLES
- The archive is never thinned to make the map faster (data-loss ban).
- Decimation/LOD is a RENDER choice, always reversible by zoom, never
  a storage choice.
- Every slice ships with a harness perf assertion PROVING frame-time
  and query-time stay flat as feature count rises (the point of the
  program is measurable, not vibes).
- No silent caps: if a tile/zoom drops features, the count dropped is
  stated (existing silent-cap ratchet extends here).

## RESUME STATE (update every session that touches this program)
- 2026-07-16 (scheduled-routine session, T-CLIENT, PR #505): S1(d) React
  memo boundary — PARTIALLY shipped (v1.0.373). datamap.tsx's Legend
  section (~330 lines, 24 well-scoped dependencies, zero live-tick
  coupling) extracted into `LegendPanel`, wrapped in `React.memo`, so it
  stops re-rendering on the satellite/aircraft/vessel position ticks
  that dominate DataMapPage's render volume once any live layer is on.
  LayersPanel and DetailCard (the other two named in the original S1(d)
  item) remain unextracted — each carries materially more entangled
  interactive state (opacity sliders/date scrubbers/description toggles;
  ~15-way branch on entity kind with fetch/trail side effects) and needs
  its own scoped session. Full reasoning + verification in
  experiments.md and earth_twin_program.md's RESUME STATE. No perf-
  harness assertion added — this sandbox's visual harness crashes on the
  real /data page (pre-existing, documented 2026-07-14) before it can
  exercise the live-tick path; substituted an ad hoc Playwright
  reactivity check instead. REMAINING QUEUE (unchanged otherwise): (d)
  LayersPanel + DetailCard memo boundaries, (e) median lever (human
  input), (f) S2 server aggregation.
- 2026-07-07: charter installed. NOTHING BUILT YET. Next action: S1
  step (a) — add bbox+zoom params to the shared datacore serving
  helper + a harness perf fixture that scales feature count and
  asserts flat frame-time; then migrate aircraft (densest) as the
  first proof. T-DATACORE (server serving) + T-CLIENT (bbox on fetch)
  — one logical change per PR, serialized on the shared files.
- 2026-07-15 (EARTH TWIN session #2, human report "extremely laggy and
  freezes often"): full 3-agent perf PROFILE run (client render path,
  every datamap timer/poller + React churn, server payloads/event-loop
  blockers — evidence in experiments.md). SHIPPED THIS SESSION:
  v1.0.324 SATCAT parse off-thread (~300ms-1s enable freeze killed);
  v1.0.325 /api/data/track + /api/v1/tracks off the event loop
  (streamed reads + id prefilter + 30s cache — was up to 48 sync
  readFileSync+gunzipSync+parse per request, re-fired every 30s per
  open card, stalling ALL responses AND the trading loop);
  v1.0.326 live-points tick pipeline (vector build gated below
  visibility + zoomend lazy build, isMoving tick skip, jitter-pan
  refetch skip vs the served 250nm circle, display-quantized counts so
  the render bail engages — p95 frame 200→133ms @768, 267→183ms @1440,
  upload-hitch warning gone; medians unchanged as expected: they are
  steady-state draw volume, the harness stubs the tick path).
  SAME SESSION, QUEUE ITEMS SHIPPED: (1) maintenance-timer stalls →
  v1.0.327 (compressOldHoursAsync streamed pipeline w/ partial-gz
  rollback + rollupOldDaysAsync on shared accumulation helpers +
  in-flight latches; equivalence test-pinned vs the sync paths);
  (3) GP parse → v1.0.328 (gpWorker one-shot fetch+parse, abort →
  terminate, main-thread fallback; the satellite-enable 150-500ms
  freeze removed).
  REMAINING QUEUE (ranked; next continuous-build session picks up
  from here):
  (a) W3/W4 SYNC READS: querySnapshot/scanEventLayer readJsonlDay is
      still readFileSync+gunzipSync per uncached scrub position —
      convert to the shared streamJsonlLines pattern (v1.0.325/327
      precedent, straightforward).
  (b) VESSELS DELTA: handler emits no `time` and ignores `since` →
      full 2.37MB re-ship every 20s when enabled; give it the aircraft
      treatment + Cache-Control on the three live endpoints. (Lower
      urgency: vessels is default-off + awaiting_key today.)
  (c) 1Hz ORBITAL REPAINT: updatePositions → triggerRepaint every
      second means the map never idles while satellites are on —
      weak-GPU lag; consider skip-when-subpixel or lower hz + shader
      interpolation.
  (d) REACT MEMO BOUNDARIES: 45 useState in one 5.8k-line component,
      zero memo — extract LayersPanel/Legend/DetailCard as memoized
      children (remaining full-tree renders → subtree renders).
  (e) MEDIAN LEVER (visual tradeoff — human input welcome): low-zoom
      draw density keepFraction 0.35→~0.2 + globe cost. 2026-07-05
      precedent measured 10k→3.5k icons = median 117→83ms @1440;
      today's 133-167ms medians are steady-state draw volume under
      globe projection.
  (f) S2 SERVER AGGREGATION (structural): low zoom ships cluster
      counts, not 10-15k individual records — the charter's own plan;
      kills the payload+parse class entirely at continent zoom.
- 2026-07-15 (continuous-build session, T-CLIENT only): QUEUE CORRECTED
  before picking up work — (a) W3/W4 SYNC READS was already done: an
  earlier same-day commit ("OUTAGE-CLASS SWEEP 2/2", queryEngine.ts:
  111-130) converted querySnapshot's readJsonlDay call (BOTH position
  and event modes) to the async streamed reader; only scanEventLayer's
  small-file multi-day fold stays sync, already audited low-risk
  (KB-scale daily pulls). (b) VESSELS DELTA also already done
  (v1.0.340, logged in experiments.md, this file's own item (b) simply
  never got checked off). Neither is re-litigated here — pure
  record-keeping so the next session doesn't re-derive it.
  (c) 1Hz ORBITAL REPAINT SHIPPED (v1.0.343): SatLayer.updatePositions()
  gained an optional tickIntervalSec param — when the worker (hz=1)
  supplies it, the layer accumulates elapsed tick time since the last
  ACTUAL repaint and only forces map.triggerRepaint() once the
  worst-case ground-track displacement (conservative 8000 m/s bound,
  covers any LEO object) would exceed one screen pixel at the map's
  current center lat/zoom (reuses lib/lod.ts's existing metersPerPixel,
  no new math primitive) — then resets the accumulator. Accumulating
  (not just checking the latest tick) bounds staleness to <1px of
  drift at all times, so the layer can never silently freeze: any
  repaint from ANY source (camera move, another layer) still redraws
  fresh data via the pre-existing dataDirty flag, and the position
  buffer itself is always updated regardless of the repaint decision.
  Followed-satellite tracking is untouched — modelLayer.setAnchor()
  (called every tick from followTick()) already triggers its own
  repaint unconditionally, so follow stays fully live. 5 new tests in
  satLayer.test.ts (pure threshold math incl. fail-open on bad input,
  accumulation-then-forced-repaint at low zoom, immediate repaint at
  close zoom, backward-compatible no-tickIntervalSec path). GATES:
  server 699/699, client 199/199, tsc 66-line baseline, build clean;
  visual harness 0 hard failures at 390/768/1440 (this default battery
  does not enable orbital_sats, so it cannot exercise the tick path
  directly — same class of measurement gap the live-points fixes
  noted; medians unchanged-to-slightly-better: 33/83/100ms vs the
  prior 33/83/117ms baseline, within normal run-to-run noise). REMAINING
  QUEUE: (d) React memo boundaries, (e) median lever (human input),
  (f) S2 server aggregation.

## 2026-07-21 — FULL-STACK SPEED AUDIT (human: "the map as a whole with any
## layer on or all on is very slow load slow the data is slow … fix all over
## for speed of the ui") — measured backlog, execute top-down

4-agent audit (load path / data path / UI render / production measurement);
raw timings in the session scratchpad (perf_audit/speed/prod_timings.txt),
full findings in experiments.md round-12 entry's audit reference. Local
baseline is healthy (map visible ~760ms, first layer ~1.5s under software
GL) — the cost is network/payload/server-stall/React-render, not GL.

SPEED WAVE 1 (server, ~1.5d total — biggest measured wins):
- S-A1 aircraft STALE-WHILE-REVALIDATE (routes.ts ~876): cold-cache poll
  waits 1-15s on the upstream inline (measured 3.8s TTFB vs 0.21s warm,
  recurring every 10s TTL). Serve the expired cache immediately (marked
  cached:true — honesty chrome already shows staleness) + background
  refresh. THE top "data is slow" item.
- S-A2 vessels delta DEAD CODE: **SHIPPED 2026-07-22 (v1.0.474, scheduled-
  routine [REPAIR] session)** — TTL raised 15s→30s (2x the 20s client poll,
  matching AIRCRAFT_TTL_MS's ratio), the inline rebuild check extracted to
  a tested pure `shouldRebuildSnapshot()` in liveDelta.ts, and the
  pre-existing test that had pinned the backwards `TTL < poll` invariant
  corrected + two new regression tests added (server/liveDelta.test.ts).
  Full trace in experiments.md. Follow-up still open: zoom-capped payload
  (S2 alignment) — a separate logical change, not built this session.
- S-A3 /api/data/layers: slowest median TTFB (569ms), no cache-control,
  near-static 69KB registry fetched on every open → memoize + max-age=60.
- S-A4 logging middleware double-stringify (index.ts:88): full-body
  re-serialize per /api response → cap capture for large bodies.
- S-A5 static datacore JSONs (powerplants et al) → pre-stringified,
  pre-gzipped buffers at module init + cache-control on layers/sites/
  streams/fires (currently none).
- S-A6 trains since=/unchanged delta (client already speaks it).

SPEED WAVE 2 (client load, ~2d):
- S-B1 maplibre import hoist to module scope (fetch starts during main-
  chunk eval instead of after React mount; today fully serialized after
  400KB gz + parse) + modulepreload injection at build.
- S-B2 Google Fonts render-blocking CSS → self-host woff2 (removes 2
  third-party origins from the first-paint path).
- S-B3 mapSettled fetch burst split: map-visible layers first; the 5
  panel-count-only feeds (insider/earnings/shortvol/attention/cot) +
  graph/shadowstats behind requestIdleCallback/panel-open.
- S-B4 brotli precompress at build (+123KB saved on the two critical
  chunks) via .br siblings + static middleware.
- S-B5 tab-level code splitting (home.tsx eager-imports all 9 tabs incl.
  bot+lightweight-charts; datamap eager-imports 9 overlay views) — the
  1.36MB index chunk is mostly non-/data code.
- S-B6 celestialSky chunk gated behind the globe branch (49KB gz wasted
  on flat map).

SPEED WAVE 3 (UI responsiveness, ~2d):
- S-C1 ticker colocation (1Hz sim-clock chip + space card + 10s freshness
  re-render the whole 10.5k-line DataMapPage; ~90 useState/102 useEffect)
  → leaf components (FpsChip precedent).
- S-C2 extract memoized <LayersPanel> + colocate its interaction state
  (123 registry rows re-diffed on every parent tick; LegendPanel
  precedent).
- S-C3 backdrop-filter blur off the always-visible panel surfaces (per-
  frame GPU re-blur over the animating map; keep on transient popovers).
- S-C4 applyMarkerLod early-out on unchanged quantized camera altitude
  (runs per move event, 60fps during follows).

Rules: each slice = own PR + tests per promotion ladder; measurement
changes (S-A4) separate from behavior changes; the harness perf section
gates regressions. Server slices touch routes.ts (SHARED territory —
serialize, smallest-last-commit).

- 2026-07-31 HUMAN DIRECTIVE (voice): stability/perf elevated to "the
  bigger aspect of the site as a whole" in the human's own words:
  "when I'm zoomed into a power plant it just needs to display what I
  am able to see right there — not the power grid in Albania... when I
  zoom out it needs to be fast across every single layer." That is S1
  viewport-bounded serving + client-side viewport culling + zoom-gated
  LOD, stated as the product's top structural priority by the human.
  S1 remaining steps and S2 tiling move to the front of the queue for
  any session in this territory; EARTH TWIN A1 envelopes are the same
  spine (camera altitude = another viewport bound). Directive cut off
  mid-sentence ("The bigger thing when I turn on, um, at") — follow-up
  pending, do not guess it.

- 2026-07-31 STABILITY FLEET AUDIT — RANKED FIX QUEUE (5-agent workflow,
  evidence + file refs in experiments.md entry + workflow journal
  wf_ab5d8057-6ee; terrain saturation repair SHIPPED same day):
  1. [CRITICAL][S1d] setScaleView on map 'move' → whole-page React
     re-render once per frame during EVERY camera move. Fix: extract the
     scale/zoom chip into a self-subscribing memo component (Legend
     precedent, v1.0.373).
  2. [CRITICAL][S2] Whole-world static point layers ship full geojson at
     all zooms: powerplants 9,833 DEFAULT-ON, quakes 14,492, military
     3,024 polygons, nuketests 2,027+rings, PFAS/superfund/violators.
     Fix: pmtiles them exactly like places/powergrid (the repo's own
     good pattern); interim S1 bbox filter.
  3. [HIGH][S1] Trains: full payload + full setData every 30s, no
     since/unchanged delta, un-quantized count defeats render bail.
     Aircraft wireLivePoints is the gold pattern — inherit it.
  4. [HIGH][S1] All polled overlays (alerts/spaceweather/earthquakes/
     volcanoes/buoys/faa/border/rivergauges) re-setData full payloads
     every tick with no unchanged short-circuit.
  5. [HIGH][S2] Per-state power-grid fan-out: each of ~162 toggles adds
     its own pmtiles source + 6 style layers; many-on has no collapse
     into the national tile.
  6. [MEDIUM] /api/data/layers: no Cache-Control, recomputed per request
     (slowest TTFB on load path). firetemp GIBS: source recreate instead
     of setTiles (full tile-cache flush per 5-min refresh).
     applyMarkerLod runs 60Hz during gestures with no early-out. Fires:
     bbox-bounded but never refetches on pan (stale viewport until
     15-min tick). Seven count-only panel feeds ship full payloads.
  7. [MEDIUM][terrain] Pitch-58 auto-tilt on toggle inflates visible-tile
     pyramid; tier it (~40-45 weak/software tiers, datamap.tsx:4193-4199).
  CLEAN: toggle-off teardown across all layers checked — no leak class.

## DEVICE ENVELOPE phase (human directive 2026-08-07 — installed this date)

HUMAN DIRECTIVE (message with 5 field screenshots): "can we see for the
entire system what the demands are and how the website loads and make
it easier to run on a variety of different phone or pc that might not
have the ability … but not lose functionality or any part of the site
functions?" Companion field evidence, same message:
- WORK PC (the fragile-GPU machine): Task Manager shows 73% of RAM
  consumed near-idle by 140 background processes (Citrix stack, Cisco
  Umbrella, DNSCrypt proxy) BEFORE the browser does anything; Iris Xe;
  Chrome's GPU process is the OS's first kill on pressure → the logged
  "no-webgl"/context-loss episodes → Data tab crash. The machine class
  is real and common (locked-down corporate laptops).
- PHONE (modern Android, 5G): full 3D terrain + follow-cam + curtain
  runs well. So the ceiling is fine — the FLOOR is the work.
- Curtain ground-line float: separate defect, fixed same day
  (lib/air/groundDatum.ts, v1.0.620).

PRINCIPLE (the directive's own words, now the phase's law): adapt COST,
never CAPABILITY. Every feature exists on every tier; what varies is
resolution, cadence, cache depth, and fidelity — never the feature set.
This extends the existing governor doctrine (deviceTier ladder: quality
levers before pixel levers, all layers stay on) from render resolution
to the WHOLE system envelope: memory, startup, network, workers.

Slices (each own PR, harness-gated; order = expected value):
- D1 DEMAND LEDGER — measure before tuning (the "see it digitally"
  half of the directive). Extend scripts/visual_check.mjs with a
  demand-matrix mode: each map layer exercised in isolation and in the
  all-on profile, at 3 emulated tiers (full; 4x CPU throttle @ 1.5dpr;
  4x + 1dpr + reduced tile cache), recording per cell: median/p95
  frame ms, JS-heap delta, texture-memory estimate (tile count x tile
  bytes), network bytes, main-thread long tasks. Output:
  .visual/demand_profile.json (machine-readable, diffable across
  versions — a perf regression gate per layer, not just per page) +
  the layers panel's costTier badges become MEASURED values from this
  ledger instead of hand-assigned labels (premium honesty: the user
  sees what each layer costs, from data).
- D2 MEMORY HEADROOM GOVERNOR — the lever the work PC actually needs
  (its kills are memory-pressure kills, not slow frames, so the
  existing frame-time governor never fires before death). Inputs:
  navigator.deviceMemory, performance.memory heap trend, glLosses
  count from the boot blackbox. Actions, in order, all reversible and
  all feature-preserving: shrink MapLibre tile cache sizes, cap
  raster/DEM texture dimensions, drop devicePixelRatio one notch,
  shorten poll payload windows (delta polls already exist), dispose
  offscreen sources aggressively (re-fetch on pan is cheaper than
  death). A boot on a machine with prior GL losses starts one notch
  lean and earns its way up after N healthy minutes (inverse of the
  current crash-then-react).
- D3 STARTUP LADDER — boot-demand shaping: base map interactive
  first, then layers hydrate in measured-demand order (cheapest
  first) with an idle-callback pace on weak tiers, so the first 10s
  never spikes past the GPU-process kill threshold. No layer is
  skipped — only sequenced. (The D1 ledger supplies the order.)
- D4 RANKED-QUEUE INTEGRATION — the 2026-07-31 stability queue items
  (pmtiles for whole-world layers, delta polls, per-state grid
  collapse) get demand-ledger numbers attached so future sessions
  spend effort by measured cost, not vibes.
Cross-refs: wishlist proposal C (single GL context) remains the
biggest crash-surface reducer for exactly this machine class — still
awaiting human approval; EARTH TWIN A1 LOD envelopes are the same
spine camera-side. Perf-harness measurement debt (flaky gates) noted
2026-08-06 applies: D1 must land its A/B-vs-main protocol with the
first PR.

## 2026-12-14 — ALL-LAYERS BASELINE (human directive, Mike: "with many layers on, the /data map's speed drops until it is unusable … every layer on, plus 3D terrain, still pans and zooms smoothly, Google Earth as the bar, on a normal laptop and a weak machine"; spec: Map Master Prompt Part 15.2 + Part 14)

INSTRUMENT: `scripts/all_layers_bench.mjs` (`npm run bench:layers`). Opens /data
with EVERY live registry layer on (260 incl. terrain), seeded through the
map's own saved-view record (lib/mapViewMemory.ts — the path a returning
user takes), settles 20-25 s, then one scripted pan → zoom 3.6→7.5 →
tilt 60° → rotate 40° → zoom back. Records frame gap p50/p95 (rAF),
WebGL draws and VERTICES per frame (prototype-wrapped), live textures,
sources loading tiles and style layers drawing at the opening view
(MapLibre's own tileManager.used / layer.isHidden), long tasks, heap,
network by route, and a PER-LAYER split (painter.renderLayer wrapped:
draws, vertices, script ms per style layer — one run ranks every layer).
`--origin https://voltradeai.com` measures the deployed site on REAL data;
`--local` swaps in this build's bundle against the same real API (a
before/after on identical data). Tiers: `--tier full` / `--tier weak`
(4x CPU throttle, the work-PC class). `--budget` is the regression guard.

MEASUREMENT LIMITS (stated before the numbers): the sandbox has no GPU —
Chromium renders with SwiftShader (CPU), 2 cores. Absolute frame times
are 50-100x worse than any real laptop GPU and NOISY (±25% run to run);
they are relative signals only. The hardware-independent numbers
(sources, layers drawing, draws, vertices, bytes) are the trustworthy
ones. No reading from a real laptop, the S24 or the work PC was
possible from here: `?perf=1` on the device is the instrument for that
(mapPerfHud's "copy numbers" button). The 4x-throttle "weak" tier slows
the main thread only, not the (software) GPU.

BASELINE — live site v1.0.1698, 1440x900, all layers + terrain, US view:
| measure | full tier | weak tier (4x CPU) |
|---|---|---|
| style layers in the map | 1,071-1,101 | 1,070 |
| sources (tile managers) | 218-242 | 218 |
| sources loading tiles at z3.6 | 217-240 | 217 |
| style layers drawing at z3.6 | 227-258 | 227 |
| frame p50 / p95 (SwiftShader) | 1.87-2.82 s / 4.4-5.3 s | 1.93-2.02 s / 3.4-4.8 s |
| draws per frame | ~930-1,010 | ~500-570 |
| vertices per frame | 6.6-6.8 M | 5.4-5.5 M |
| live WebGL textures | 900-1,500 | 450-590 |
| JS heap after the sequence | 175-295 MB | 145-175 MB |
| main-thread long tasks, first ~25 s | 24-34 s of blocked time | 24-37 s |
| network, top 40 routes | ~54 MB | ~30 MB (less loaded in the window) |
Reference points, same harness: imagery + terrain alone p50 0.32-0.37 s;
all layers WITHOUT the terrain/seafloor mesh p50 0.72 s, 2.4 M vertices.

RANKED COST (biggest first; evidence in the run JSONs under .visual/):
1. 3D TERRAIN MESH (terrain + seafloor's ocean mesh). ~2/3 of all vertices:
   per-layer attribution accounts for ~2.7 M of 6.7 M vertices/frame; the
   other ~4 M are MapLibre's terrain passes — one shared 128x128 mesh
   (~16.6k vertices) per terrain tile, drawn in the depth pass on every
   camera move plus the final pass (getTerrainMesh, maplibre 5.24). Turning
   the mesh off takes all-on from ~2.0-2.6 s to 0.72 s per frame here.
2. POWER-GRID FAN-OUT. 1,014 of 1,101 style layers (92%) and ~170 of ~220
   sources are power grid: each continent master + one PMTiles per state /
   province / country, 6 style layers each, ALL loading their own low-zoom
   tiles over ground the continent file already covers (headers on R2:
   power_us z0-7, power_canada z0-9, power_southamerica z0-10,
   power_europe z0-8, power_asia z0-8; region files z0-10..13). In the
   measured window the grid drew ZERO draw calls: with ~240 sources plus
   multi-MB GeoJSON competing, its tiles had not arrived after 20-25 s —
   the cost is source management, tile requests, worker parsing and data
   starvation of everything else, not GPU draws. (Queue item 5 of the
   2026-07-31 stability audit, unbuilt until now.)
3. FULL-GLOBE RASTER STACK under globe projection: each globe-covering
   raster is ~85 tessellated tiles ≈ 0.25-0.5 M vertices/frame — imagery
   510k + its pinned base (Law II.2) 482k, seafloor relief 482k, surface
   water 317k, ocean basemap 254k, forest 269k, night lights 195k. Script
   cost per raster 0.3-7.7 ms/frame (seafloor relief highest).
4. BIG GEOJSON PAYLOADS loaded whole into memory: waterviolators 5.0 MB,
   submarine cables 3.9 MB, cancer rates 3.7 MB, military 2.2 MB, PFAS
   2.2 MB, methane plumes 2.2 MB, quake history 1.6 MB, iron/steel 1.4 MB,
   coal-mine features 1.4 MB, offshore platforms 1.3 MB, NOTAM TFRs 1.2 MB —
   heap 175-295 MB with all on; the spec's PMTiles-on-R2 conversion (Part
   15.2 "serve static layers as vector tiles") is the fix and is unbuilt.
5. Everything else is small per layer: vector lines/fills 10-125k
   vertices and <1 ms script each; painter script time summed over every
   drawing layer is 35-47 ms/frame in software GL.

RESUME STATE (2026-12-14): slice 1 = this instrument + budget guard;
slice 2 = the grid zoom hand-off (lib/gridHandoff.ts). NEXT, in order:
(a) terrain mesh LOD under the shared frame budget — a coarser terrain
mesh (64 instead of 128) on the governor's overloaded/minimal tiers, the
biggest remaining lever (MapLibre exposes no option: needs map.terrain
.meshSize + mesh-cache reset, pinned by a test against the installed
maplibre build); (b) the large GeoJSON layers → PMTiles on R2 (needs a
bake step + R2 write access this session did not have); (c) raster-stack
LOD: stop drawing full-globe overlay rasters whose tiles add nothing at
the current view (a fully transparent area), then drop their globe mesh
density on weak tiers.
- 2026-12-14 (SCALE slice 2, v1.0.1701): POWER-GRID ZOOM HAND-OFF shipped
  (lib/gridHandoff.ts; 2026-07-31 queue item 5). With a continent master on,
  its regions start at master max zoom + 1; with every region on as well,
  the master stops there. Same real data, all layers + terrain: sources
  loading tiles at the US view 217-240 → 54-78, layers drawing 227-258 →
  64-95. Frame time in SwiftShader unchanged within noise (the frame here is
  terrain-mesh bound; the grid drew ~0 in the window). CI guard:
  gridHandoff.test.ts. Full entry in experiments.md. The all-layers
  baseline section (above, from the benchmark PR) has the ranked queue.

- 2026-12-14 (SCALE slice 3, v1.0.1702): TERRAIN BAKE QUALITY under the
  device budget shipped (lib/terrainBakeQuality.ts). FOUND by bisection
  (scripts, numbers in experiments.md): with terrain on, every tile that
  arrives for any draped source frees its terrain tile's bake, and the next
  frame re-draws EVERY draped layer into a 1024 px texture; with all layers
  on, tiles keep arriving (load, every pan/zoom), so the map re-baked ~10 of
  12 terrain tiles per frame even with the camera still (each group alone,
  or settled 50 s, was a steady 60 fps). Fill-bound — which is why the
  quarter-pixel window changed nothing. LEVER: qualityFactor 2 → 1 (512 px
  bake) on tier "minimal" or a governor overload; capable machines keep 2.
  RESULT, all layers + terrain, same real data, vs the live site: full tier
  p50 2.48/1.95 s → 1.40/1.70 s, p95 4.6/5.3 s → 2.07/2.13 s; weak tier p50
  2.02/1.93 s → 1.37/1.23 s, p95 4.8/3.4 s → 1.82/2.02 s. KILLED same
  session: a coarser terrain MESH (64 vs 128 cells) cut vertices 37-50% and
  moved frame time not at all — not shipped (quality cost, no benefit).
  NEXT (re-ranked): (a) the re-bake itself on capable machines — batch the
  frees from tile arrivals to at most one re-bake per terrain tile per N ms
  while the camera moves (MapLibre internals; the bake keeper is the seam);
  (b) big GeoJSON → PMTiles on R2; (c) raster-stack LOD.

- 2026-12-15 (SCALE slice 4, v1.0.1706): TERRAIN RE-BAKE BATCHING on every
  machine (lib/terrainBakeBatcher.ts; Part 17, Mike 2026-12-15 — a
  recurrence). Tile frees, MapLibre's fingerprint clears and style frees are
  queued; the previous bake stays on screen; re-bakes are granted once the
  camera and the stream settle (2 tiles/frame; style changes coalesced into
  one), or one overdue tile every 4 frames. Still camera, full tier: re-bakes
  7.0 → 0.31 per frame, p50 1200 → 317 ms, p95 1533 → 483 ms. Moving,
  full: p50 1233 → 450 ms, p95 unchanged. Weak tier: re-bakes 5.3 → 0.35,
  frame time unchanged (moving p95 maybe worse) — main-thread bound. Full numbers and verdict in
  experiments.md. --budget gains a still-camera re-bake bound.
  NEXT (re-ranked): (a) weak-tier main thread: the big GeoJSON payloads →
  PMTiles (queue (b) above); (b) moving-camera new-tile bakes: lean bake only
  while moving, or raster-stack LOD; (c) sequence p95 spikes — profile them.
