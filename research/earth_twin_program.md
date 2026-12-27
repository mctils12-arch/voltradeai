# EARTH TWIN PROGRAM — the "Infinite 4D Earth Digital Twin" build charter

INSTALLED 2026-07-15 by human directive (verbatim intent preserved below).
Multi-session program like GRID VISION / ORBITAL / SCALE / WORLDVIEW;
RESUME STATE at the bottom is authoritative. CLAUDE.md governs HOW
everything ships (tests, one-change-per-PR, honesty, promotion ladder);
this charter names WHAT the twin builds toward and the honest engineering
path for every requested capability — including the ones that are
impossible as literally stated, each of which gets its best-possible
solution instead of removal (the directive's own rule).

## THE HUMAN DIRECTIVE (compressed, no intent lost)

Build a continuously-zoomable, real-time, multi-layer digital twin of
Earth: seamless space→planet→city→street transitions with no loading
screens; TIME as the fourth dimension (scrub history, watch live);
terrain that is true 3D (cliffs, canyons, bathymetry); an ocean whose
WATER layer can be toggled off to reveal the mapped seafloor, with
uncertainty displayed where mapping is partial; underground
infrastructure; volumetric atmosphere; aircraft at their TRUE altitude
(never intersecting mountains) that resolve from icon → silhouette →
accurate model as you approach; satellites that appear at the right
zoom, resolve to identifiable spacecraft ("this is a CubeSat, this is
X"), and naturally disappear as you zoom into the surface; celestial
context (sun/moon/planets, launches, debris); buildings/roads/vegetation
that gain detail by distance; everything modular and toggleable; every
layer a plug-in so new APIs need configuration, not new rendering code;
every dataset carrying source/timestamp/confidence/resolution/license;
inferred data ALWAYS visually distinct from verified data; graceful
degradation — the engine must never fail because data is unavailable.
Where a feature is physically impossible with current public data, do
not remove it: design an approximation hierarchy (1 verified measured →
2 public datasets → 3 procedural reconstruction → 4 AI inference with
confidence labels → 5 placeholder until better data exists).

## HUMAN CLARIFICATION (2026-07-15, second directive — governs execution)

The human clarified the same day the charter was installed:
1. This program is an UPDATE TO THE SYSTEM ARCHITECTURE — not a rewrite
   of the system's data overview. VISION.md / GIP.md / CLAUDE.md and the
   existing data platform (archives, registry, ladder, honesty rules)
   remain in full force; EARTH TWIN builds ON them.
2. DATA IS NEVER MADE UP. Every layer is built from data that already
   exists (our archives, our feeds, named public datasets) or from NEW
   data we CREATE by real means (recording, accumulation, pipelines,
   derivation from measured inputs — the BUILD-FIRST precedents). The
   approximation tiers stand, but tier-3/4 output is derived-and-labeled,
   never invented.
3. CONTINUOUS BUILD MANDATE: this program is built CONTINUOUSLY UNTIL
   FINISHED. Every session that reads this charter and finds unshipped
   slices treats the next unblocked slice as queued work under the
   SESSION BUDGET fall-through — the program does not wait for
   per-slice human prompting. Sessions update RESUME STATE every time.

## RECONCILIATION WITH THE CONSTITUTION (read this before building)

The directive's approximation hierarchy maps onto our standing honesty
rules almost one-to-one, with ONE deliberate tightening: tiers 3–4
(procedural/AI reconstruction) are permitted ONLY where the
reconstruction is (a) visually unmistakable as inferred, (b) carries a
stated confidence and method, and (c) does not manufacture specific
factual claims (a procedurally-textured generic building mass is
acceptable and labeled; an invented room interior presented as a scan
is fraud with good typography and is banned). Every layer this program
ships is classified RAW or SIGNAL per the standing /data rule, and
every inferred/estimated product is labeled per BUILD-FIRST honesty.
"Never fail because data is unavailable" is already codified in
client/src/lib/resilientLoad.ts — this program extends that standard,
never weakens it.

## WHAT ALREADY EXISTS (do NOT rebuild — extend; verified by survey 2026-07-15)

The twin is ~40% built. Sessions MUST read this inventory before
claiming a slice; the biggest failure mode of this program is a session
rebuilding something that ships already.

- GLOBE: MapLibre GL v5 native globe projection, DEFAULT-ON
  (datamap.tsx readGlobePref), runtime globe↔flat toggle, style presets
  (Natural/Night/Terrain/Minimal), compass/pitch nav. [WORLDVIEW G0/G1]
- 3D TERRAIN: real mesh terrain — raster-dem `terrain-dem` (Mapterhorn
  terrarium: Copernicus GLO-30 + national DEMs), setTerrain exaggeration
  1.3 + hillshade, opt-in via the `terrain` registry layer. LAND ONLY —
  oceans are flat zero. [WORLDVIEW G0a #379]
- TIME-DIMENSIONED IMAGERY: NASA GIBS factory (client/src/lib/gibs.ts)
  with per-layer date scrubbers, honest latency defaults, blank-tile
  guards, sub-daily scan-time readback: nightlights, aerosol, NDVI,
  soil moisture, NO2, GOES fire temp. [WORLDVIEW G2a–g]
- TIME SCRUBBER (W3): /api/data/snapshot archive replay (hour/day
  buckets) painted as amber "historical replay — not live" points.
  Per-GIBS-layer day scrubbers are separate. NOT yet one unified axis.
- SATELLITES: the full CelesTrak active population (~16k) client-fetched
  (sidesteps the R17 Railway firewall), SGP4 in a Web Worker, GPU
  instanced points with TRUE 3D altitude (LEO/MEO/GEO shells visually
  distinct via projectTileFor3D), far-side occlusion cull, click-to-
  identify (name/NORAD/orbit class/altitude/period/epoch age), SATCAT
  operator→ticker entity join, Starlink coverage query. Deep-space
  (MEO/GEO, ~800 objects) honestly SKIPPED by the near-earth-only inline
  SGP4 kernel — flagged, never faked. [ORBITAL O1–O3, O7, far-side cull]
- LIVE MOVERS: aircraft (adsb.lol, WebGL symbols, heading-rotated,
  altitude→COLOR tint only — they render ON the surface today), vessels
  (key-gated), trains; permanent JSONL position archives + historical
  track API (/api/data/track/:kind/:id) + W4 cross-layer query engine.
- REGISTRY: datacore/layers.json, 113 layers, 8-field schema (id, name,
  kind RAW|SIGNAL, status, group, costTier, source, description). Each
  layer today is HAND-WIRED as its own useEffect in datamap.tsx — there
  is no generic data-driven layer engine and no per-layer LOD/time
  metadata. Layer panel has groups, opacity sliders, cost badge.
- VIEWPORT SERVING (SCALE S1): server/viewport.ts applyViewport (bbox,
  antimeridian-aware, states count_dropped_offscreen) applied to
  aircraft + vessels only. S2 server tiling and S3 spatial index NOT
  built.
- GOOGLE PHOTOREALISTIC 3D TILES: server proxy + billing-cap ledger
  built (tiles3dProxy.ts/tiles3dBudget.ts, /api/data/3dtiles/*,
  key-gated); ZERO client wiring. [WORLDVIEW G3, cost-gated]
- CONTEXT SYSTEMS: entity graph + location dossier (click → everything
  known near a point), analyst console (W6), units system
  (client/src/lib/units.ts — MANDATORY for every new display), SYMBOLS
  NOT DOTS icon registry, perf/visual harness at 390/768/1440,
  resilientLoad degrade-safety.
- DEPS REALITY: maplibre-gl ^5.24, pmtiles, topojson. NO three.js, NO
  deck.gl, NO glTF loader, NO satellite.js. The only 3D renderer today
  is MapLibre itself (globe + terrain + custom WebGL layers) — the
  orbital stack proved that path carries instanced 3D fine.

## THE ARCHITECTURE SPINE — four cross-cutting systems (build these first)

Everything the directive asks for hangs off four generic systems. Build
the spine once; every vertical then becomes configuration + data.

### A1 — LOD DIRECTOR (the "4D camera" — zoom-gated existence + fidelity)

One central module (client/src/lib/lod.ts, pure + tested) that converts
the camera state (zoom, pitch, center lat → derived CAMERA ALTITUDE in
km) into a per-layer visibility/fidelity decision, replacing today's
scattered per-style-layer minzoom values.

- Registry v2 (A2) gives every layer an optional `lod` block:
  `{camMin, camMax, fadeBand, ramp: ["icon","silhouette","model"]}` —
  camera-altitude envelope in km, soft fade at the edges (opacity ramp,
  never a pop), and a named fidelity ramp.
- THE SATELLITE CASE (the directive's own example, verbatim honored):
  orbital_sats gets an envelope like camMin≈50km — from space the whole
  population is visible; as the camera descends toward the street the
  layer fades out entirely and costs zero (worker pausable). Zooming
  back out, it returns. Exact numbers are TUNED IN THE PR with
  screenshots, not guessed here.
- THE AIRCRAFT CASE: far = class icon (today's), mid = oriented 3D
  silhouette, near = design-class model (E4). Ramp thresholds by camera
  altitude, not raw zoom, so pitch/tilt behaves.
- Fidelity is REVEALED not dropped (SCALE reframe): the ramp only ever
  changes representation, never which objects exist; counts stay honest.
- PERF: the director is also the budget governor — it knows every
  active layer's declared cost and the current envelope, so the "heavy
  load" badge becomes viewport-real (SCALE supporting move, delivered
  here).

### A2 — REGISTRY v2 (the plug-in framework: "configuration, not new rendering code")

Extend datacore/layers.json's schema (additive, backward-compatible —
all 113 existing entries stay valid) with the directive's dataset
contract:

- `altitudeRef`: surface | agl | msl | orbit | depth | underground —
  what z means for this layer.
- `time`: none | live | dated-daily | dated-subdaily | archive —
  what the global time axis (A3) can do with it, plus latencyDays.
- `lod`: the A1 block.
- `provenance`: source (exists), license, updateFreq, resolution,
  coverage (e.g. "US-only", "15% of seafloor direct-measured"),
  confidence: verified | derived | estimated | inferred | placeholder.
- `renderKind`: point-symbol | raster-field | vector | track | grid |
  custom — which GENERIC ENGINE draws it.
- GENERIC ENGINES: implement point-symbol, raster-field, vector-tile,
  and track engines ONCE (most of the 113 layers are one of these
  four; the code already exists in the per-layer useEffects — this is
  extraction, not invention). A new API source whose shape matches an
  engine then ships as a registry entry + a server adapter, ZERO new
  client rendering code — the directive's plug-in requirement, made
  real. Custom layers (orbital, wind particles) keep bespoke code.
- MIGRATION IS OPPORTUNISTIC: never a big-bang rewrite of 113 layers
  (churn risk, attribution death). The engines ship with 2–3 exemplar
  migrations; every layer TOUCHED afterward migrates in that PR; new
  layers must use engines.
- INFERRED-VS-VERIFIED VISUAL LANGUAGE (directive requirement,
  system-wide): one shared style vocabulary — solid = verified/measured,
  dashed/hatched + a labeled chip = estimated/inferred, dimmed +
  "no public data" = placeholder. Rendered from the registry
  `confidence` field so it can never drift per-layer. DESIGN.md gets
  the vocabulary; the legend renders it from the same registry (single
  source of truth, like iconDataURL).

### A3 — GLOBAL TIME AXIS (the fourth dimension, unified)

One time controller replacing today's three disjoint time UIs (W3
snapshot scrubber, per-GIBS day scrubbers, implicit "live").

- One scrubber: LIVE ←→ history. Each layer declares its `time`
  capability (A2); the controller drives every time-capable layer to
  the selected instant — GIBS layers to the nearest available date
  (honest snap, latency-aware), archive layers (aircraft/vessels/
  trains/orbital elements) to the archived bucket, live-only layers
  fade out with a "no history for this layer" chip (never silently
  freeze at stale data).
- PLAYBACK: step/play controls over a chosen window (the W3 machinery
  already reads buckets; this generalizes it).
- FUTURE is allowed ONLY where a real forecast model exists, labeled
  as forecast: NOAA GFS/NWS forecast hours (their model, attributed),
  NHC hurricane cones, tide predictions (harmonic, NOAA), satellite
  positions (SGP4 propagation IS a forecast — epoch-age caveats
  already shipped). The scrubber's future zone is visually distinct.
  NEVER an AI-invented future. Examples the directive lists (weather
  evolution, wildfires, hurricanes, night lights, construction/
  deforestation change) all resolve to real dated archives we already
  render or list below.
- HISTORY DEPTH IS HONEST: our position archives start 2026-06/07 —
  the scrubber states its floor per layer instead of pretending depth
  we don't have. GIBS goes back years (their archive; we pass dates
  through). Time turns our free feeds into the paid product
  (BUILD-FIRST precedent) — the axis makes the compounding visible.

### A4 — STREAMING & PERFORMANCE (already chartered — this program CONSUMES it)

The directive's streaming section (quadtrees, chunk streaming, culling,
predictive caching, no loading screens) is the SCALE program. This
charter adds no second streaming architecture — it adds REQUIREMENTS
into SCALE's queue: S1 bbox serving swept across all point layers, S2
server-side tiling/clustering, S3 spatial index (SQLite R*Tree on the
archives) now also serve the time axis (A3 queries are bbox+time).
Perf bar per the existing harness: layer-heavy /data stays smooth at
390/768/1440; every twin slice ships a harness perf assertion. 60fps
on capable desktops, no-jank mobile; hardware ray tracing is NOT a
target (browser reality; WebGPU is a future note, not a dependency).
GPU instancing, workers, transferable buffers: the orbital stack is
the in-repo pattern to copy.

## THE VERTICAL WORLDS — domain by domain, with named free data

Each vertical lists: what ships, the data (all free unless flagged),
and the honest ceiling. Every layer: RAW/SIGNAL classification,
registry v2 contract, units.ts formatting, SYMBOLS NOT DOTS.

### V1 — ORBIT (mostly built; finish identity + LOD)

- ZOOM ENVELOPE (A1): satellites appear from space, fade below ~street
  zoom — the directive's exact ask; mostly configuration once A1 lands.
- IDENTITY BEFORE MODELS ("this is a CubeSat, this is X"): SATCAT
  already gives object type (payload/rocket body/debris), RCS size
  class, operator, country, launch date, orbit class. The click card
  says "CubeSat-class payload, operated by X" TODAY with zero new data
  — ship the identity language first; models are polish on top.
- O5 DESIGN-CLASS glTF MODELS (ORBITAL charter, unchanged): one real
  model per design/generation from published GROUND imagery
  (Starlink/ISS/GPS-block), GPU-instanced, resolved on focus/zoom;
  unphotographed objects stay honest symbolic markers. Requires the
  program's ONE new dependency decision: a minimal glTF loader (spike:
  tiny custom parser vs lazy-loaded three.js used ONLY in focus view —
  same lazy pattern as TimeScrubber). Splats stay cancelled per
  orbital_models.md ($0, no candidates).
- SDP4 UPGRADE (unblocks the ~800 deep-space skips + GPS/GEO honesty +
  GPS-DOP tool): worker-only satellite.js exactly as propagate.ts's own
  header prescribes. One slice, big honesty win.
- SPACE CONTEXT (directive's Moon/Mars/planets/asteroids): see V7.
- Debris IS already in the population (SATCAT type). Launch events +
  orbit-history archive remain RELAY-GATED (R17) per ORBITAL O4 —
  restated, not re-decided.

### V2 — AIR (true altitude — the flagship gap)

- TRUE-3D AIRCRAFT: today altitude only tints color. Build
  `airLayer.ts` on the PROVEN orbital pattern (CustomLayerInterface +
  projectTileFor3D + worker interpolation): every aircraft at its real
  baro/geometric altitude (adsb.lol carries it), velocity-extrapolated
  between polls exactly like satWorker interpolates. LEO-shell
  precedent means this is porting, not research.
- TERRAIN CONSISTENCY ("never intersect mountains"): when 3D terrain is
  on, plotted altitude must respect the SAME vertical scale/exaggeration
  as the DEM (1.3), and a clamp guard keeps rendered z ≥ terrain
  surface + margin (bad baro data exists; clamping is honest if the
  clamp state is exposed on the click card). AGL vs MSL handled via
  registry altitudeRef + the DEM sample.
- LOD RAMP (A1): icon (today) → oriented 3D silhouette by class
  (heading/pitch-from-vertical-rate — DERIVED, labeled) → design-class
  glTF (share the V1 loader; airliner families from open models,
  license-checked per asset). HONEST CEILING: airline paint, moving
  control surfaces, gear animation, engine rotation are tier-3/4
  showcase — gear-by-flight-phase is INFERENCE (plausible, labeled),
  control-surface animation is decoration; both rank below every data
  slice and may only ship labeled as representative animation, never
  implied telemetry. Contrails: only as clearly-stylized trail
  rendering (we already draw velocity vectors), never fake physics.
- WAKE/ROLL/PITCH: not in ADS-B. Derived bank from turn rate is
  tier-4 labeled inference; fine as polish, never as data.

### V3 — SURFACE (terrain built; buildings/roads/vegetation tiers)

- TERRAIN: shipped (land). Directive's cliffs/canyons ceiling: GLO-30
  is 30m — real LiDAR sharpness only where USGS 3DEP covers (US, free,
  up to 1m). Slice: a 3DEP high-res DEM upgrade path for US deep zoom
  (self-tiled terrarium pmtiles — we already run pmtiles pipelines).
  Photogrammetry-grade global 3D is exactly the Google 3D Tiles path
  (G3) — cost-gated, already chartered; this program's deep-zoom
  hand-off lands there. Terrain synthesis (tier 3) is NOT built —
  30m truth beats invented detail.
- BUILDINGS: (far→near) OSM footprint fill-extrusions with real
  render_height where mapped [PUBLIC, ODbL] — spike picks the vector
  source (self-hosted pmtiles extracts vs OpenFreeMap hosted tiles;
  full-planet buildings pmtiles is tens of GB, extracts or hosted
  tiles are the realistic v1) → Google photorealistic mesh at deep
  zoom where the key + budget allow (G3 client wiring is a slice
  here) → INTERIORS: TIER 5 PLACEHOLDER, PERMANENTLY HONEST — public
  interior data does not exist at scale, and fabricating rooms is
  banned above. The card says "no public interior data." This is the
  one directive item we deliberately cap at placeholder.
- ROADS: OSM lines → lanes/markings where OSM tags them (lanes=,
  turn:lanes) → surface/potholes: no public dataset; construction
  zones via 511/DOT feeds are US-state patchwork [PUBLIC, per-state
  slice, coverage-labeled]. Traffic lights/signs exist in OSM tags
  where mapped — coverage-honest.
- VEGETATION: NDVI field is live (canopy health, dated). Per-tree:
  city street-tree inventories exist for major cities [PUBLIC CSV,
  species/height/health — a genuinely great honest layer]; global
  canopy HEIGHT raster (Meta/WRI 1m canopy height, CC-BY) as a field
  layer. Individual procedural trees with species/branches (tier 3)
  are showcase-only and rank last; seasonal state derives from NDVI
  date (derived, labeled).

### V4 — OCEAN (the directive's showcase toggle — all real, all free)

- BATHYMETRY TERRAIN: GEBCO 2025 global grid (15 arc-sec, free,
  attribution) as a SECOND raster-dem. Two-step path: v1 = swap-in
  AWS Terrain Tiles (terrarium encoding, ETOPO bathymetry baked in at
  low zooms — zero pipeline, honest coarse label) to prove the toggle;
  v2 = self-tiled GEBCO pmtiles via a scripts/ pipeline (we own it,
  BUILD-DON'T-BUY) for real 15-arcsec fidelity.
- THE WATER TOGGLE: `ocean_water` registry layer — ON: styled water
  surface (flat tint v1; animated shader v2 polish). OFF: bathymetric
  terrain + depth-palette hypsometric tint + hillshade = "drain the
  ocean." This is genuinely cheap once the DEM source exists — the
  terrain machinery is already built.
- UNCERTAINTY, EXACTLY AS DEMANDED: GEBCO publishes the TID grid (per-
  cell source type: direct sounding vs satellite-gravity
  interpolation). Ship it as the `seafloor_confidence` overlay —
  measured vs interpolated seafloor, visually distinct. The directive
  says "if only partial mapping exists, display uncertainty" — GEBCO
  literally hands us that layer; ~25% of the seafloor is
  direct-measured and we SAY SO. This is the honesty machinery as a
  hero feature.
- SEAFLOOR FEATURES: GEBCO Undersea Feature Names gazetteer (trenches,
  seamounts, ridges — point/label layer, free); NOAA AWOIS wrecks +
  obstructions [PUBLIC, US waters, coverage-labeled]; hydrothermal
  vents (InterRidge, free).
- SUBMARINE CABLES (license resolution, human-discussed 2026-07-15):
  TeleGeography's map data is CC BY-NC-SA (non-commercial) — NEVER
  wire it in, even while the platform is pre-revenue: billing exists
  and is intended (P5), so NC data would be a guaranteed future
  rip-out, violating the compounding-asset principle. The v1 is
  commercially-clean data: OSM submarine cables
  (communication=line, submarine=yes) under ODbL [commercial use OK
  with attribution + DB share-alike] + FCC cable-landing-license
  filings [US-touching, public domain], coverage-labeled. The moat
  play: routes in every public map are schematic anyway — accumulate
  OUR OWN cable dataset from public filings/landing records/operator
  announcements, labeled schematic/estimated (BUILD-FIRST tier 2). If
  TeleGeography-grade coverage ever matters commercially, that is a
  paid-license wishlist entry (tier 4, human decides).
- MARINE PROTECTED AREAS (same resolution): WDPA is NC — never wire
  it in. v1 = NOAA MPA inventory [US, public domain] + OSM
  boundary=protected_area [ODbL, global, commercial-clean] +
  national open portals (e.g. EU Natura 2000). Coverage-labeled.
- LICENSE ENFORCEMENT IS ARCHITECTURE: registry v2's
  provenance.license field makes the MONETIZATION TRIPWIRE
  machine-checkable per layer (providerCompliance.ts precedent) — a
  billing activation with an NC-licensed layer live must surface as a
  compliance warning automatically, not rely on a manual checklist.
- WATER DYNAMICS: tides (NOAA CO-OPS stations + harmonic predictions —
  real forecast, labeled); currents (NOAA RTOFS/OSCAR fields);
  sea state (already have buoys live); storm surge (NOAA SLOSH/NHC —
  forecast-labeled). Waves/reflections/caustics: shader polish tier,
  after data slices.
- OCEAN CONDITIONS OVER TIME: GIBS sea-ice + chlorophyll (G2h queue,
  already chartered) ride the A3 axis.

### V5 — UNDERGROUND (honest sparse — coverage labels carry this vertical)

Public subsurface data is genuinely thin; the vertical ships as real
layers with loud coverage honesty, not fabricated geology volumes.

- FAULT LINES: USGS Quaternary faults [US, public]; GEM Global Active
  Faults [global, open — verify license at build].
- AQUIFERS: USGS principal aquifers [US, public].
- MINES: MSHA mine registry [US, public]; USGS MRDS global mineral
  sites [public].
- PIPELINES: EIA/HIFLD oil/gas [US, public — HIFLD precedent already
  in-repo]; no CEII detail, same caveat as the grid layers.
- TUNNELS/SUBWAYS: OSM tunnel=yes / railway=subway [ODbL] — renders as
  a distinct sub-surface style class.
- CAVES/KARST: USGS karst map [US, public]; OSM cave entrances.
- GEOLOGIC LAYERS: USGS/state geologic map services (2D formation maps,
  public) as a raster/vector field — honest 2D "what's under here"
  rather than a fake 3D volume.
- FIBER ROUTES: NOT PUBLIC (carrier-proprietary) → tier-5 placeholder
  with "no public data"; cable LANDING points are public via V4.
- GPR: no public global layer → tier-5 placeholder, named in the panel.
- UTILITIES (water/sewer/gas distribution): municipal-patchwork; only
  where a city publishes open data — coverage-labeled per-city slices,
  never a fabricated national layer.
- ARCHAEOLOGY: known-structure gazetteers only (open heritage
  registers); never inferred structures.
- RENDER: underground layers draw as styled sub-surface classes
  (dashed/sectioned per A2's inferred-vs-verified vocabulary +
  altitudeRef=underground/depth). A camera that literally descends
  below the DEM is a showcase experiment AFTER data slices ship.

### V6 — ATMOSPHERE (volumetric feel from real fields)

- WIND FIELD: NOAA GFS (NOMADS filtered GRIB → server pipeline decodes
  to compact grid JSON, T-DATACORE) driving a GPU particle-advection
  custom layer (nullschool-style; the custom-layer muscle is proven by
  orbital). Multiple pressure levels = the directive's jet streams
  (250 hPa). Forecast hours ride A3's future zone, labeled.
- Already live: radar (US nowCOAST), OWM temp/wind rasters, wind-arrow
  grid, AOD, NO2, GOES fire temp; alerts. These join the axis, not get
  rebuilt.
- CLOUDS: GIBS corrected-reflectance + GOES full-disk animation frames
  (dated/sub-daily on A3). TRUE volumetric 3D clouds: tier-3 shader
  showcase, ranked behind every data slice; v1 volumetric FEEL comes
  from MapLibre's globe atmosphere + real sun position (V7).
- AURORA: NOAA SWPC OVATION oval [public, 30-min forecast, labeled].
- STORMS: NHC/JTWC tracks + forecast cones [public, forecast-labeled];
  smoke (NOAA HMS [public]); dust (GIBS, G2 queue).
- HUMIDITY/PRESSURE/VISIBILITY: OWM/NWS fields where keys/coverage
  allow — each a registry raster-field entry, nothing bespoke.

### V7 — CELESTIAL & LIGHTING (real ephemeris, no cosplay)

- SUN: real solar position (standard ephemeris math, a small pure lib
  or in-repo formulas — spike picks) drives the globe's day/night
  terminator, atmosphere tint, and light direction; night side blends
  the Black Marble base we already carry. Seasonal daylight and
  eclipse geometry fall out of the same math (eclipse shadow track as
  a dated event overlay). Real shadows from terrain: MapLibre
  hillshade responds to light azimuth — true dynamic shadow mapping is
  a renderer-level showcase, ranked last.
- MOON: real position/phase (same ephemeris); ties to tides (V4)
  contextually.
- PLANETS/ISS-CLASS CONTEXT: "sky now" positions of planets/Mars/etc.
  as an oriented celestial overlay from the camera point — real
  ephemeris, showcase-labeled. Full navigable solar system (standing
  on Mars) is OUT OF SCOPE for the /data twin (different engine
  class); the honest v1 is real positions + real orbits rendered as
  context, filed as a possible future standalone mode.
- ASTEROIDS/COMETS: JPL SBDB/CNEOS close-approach feed [public] as a
  dated event layer, not a full population render.
- LAUNCHES: upcoming launches via public schedules (e.g. Launch
  Library 2 — verify license/rate at build) + new-object appearances
  in the GP set (ORBITAL cross-tie (c), relay caveats apply).

## THE "IMPOSSIBLE" LIST — every hard ask, its named solution tier

Per the directive: nothing is removed; everything gets its best honest
tier. (Tier legend: 1 verified / 2 public / 3 procedural-labeled /
4 inference-labeled / 5 placeholder.)

| Ask | Reality | Shipped solution (tier) |
|---|---|---|
| Room-level interiors | No public data at scale; fabrication banned | 5 — "no public interior data" card; footprint+height stay tier 2 |
| Street-level photoreal everywhere | Only Google mesh has it; costs money | 2 — G3 cost-gated hand-off at deep zoom; OSM extrusions elsewhere |
| Potholes / road surface | No public dataset | 5 — placeholder; construction zones tier 2 (511 feeds, patchwork) |
| Moving control surfaces / gear / engine fans | Not in ADS-B | 4 — representative animation, labeled, polish-ranked |
| Aircraft pitch/roll/wake | Not broadcast | 4 — derived bank from turn rate, labeled derived |
| Per-tree species/branches globally | No global per-tree data | 2 city street-tree inventories + canopy-height raster; 3 for procedural showcase only |
| Full seafloor detail | ~25% direct-mapped | 2 — GEBCO + TID uncertainty overlay AS A FEATURE |
| Fiber routes | Carrier-proprietary | 5 — placeholder; landing stations tier 2 |
| Underground 3D geology volumes | Only 2D public maps | 2 — 2D formation/fault/aquifer layers, honest "2D" framing |
| Population / economic activity live | Modeled products only | 2/4 — WorldPop/GPW rasters + night-lights delta, labeled modeled/proxy |
| Future prediction | Only real models exist | 2 — GFS/NHC/tides/SGP4 forecasts, labeled; AI-invented futures banned |
| Interiors of satellites (reaction wheels etc.) | Public models only for marquee craft | 2 — O5 design-class glTF where published; symbolic markers otherwise |
| Military assets | Public info only | 2 — SATCAT class flags, public airspace/zone boundaries; nothing inferred |
| 60fps + infinite world + ray tracing | Browser reality | SCALE + LOD director + GPU instancing; ray tracing out of scope |
| Never fail on missing data | — | resilientLoad standard + per-layer degrade chips (already policy) |

## BUILD ORDER (each slice = own PR, own tag, perf-gated; E0 gates all)

Phases interleave with the standing programs — WORLDVIEW G-items,
ORBITAL O-items and SCALE S-items keep their charters; this program
sequences the NEW work and names where it consumes theirs. Sessions
pick the next unblocked slice top-down unless a higher CLAUDE.md
priority preempts.

- E0 — SPINE: A2 registry v2 schema + validation test (additive) →
  A1 LOD director (pure lib + tests) wired to 2 exemplars (orbital_sats
  envelope = the directive's satellite behavior, shipped here; aircraft
  ramp stub) → generic point-symbol + raster-field engines extracted
  with 2–3 exemplar migrations. 3–5 PRs. GATES THE REST.
- E1 — TIME: A3 global axis v1 (unify W3 + GIBS scrubbers; live/hist
  modes; per-layer capability chips) → playback → forecast zone.
- E2 — OCEAN v1: bathymetry DEM source (terrarium v1) + water toggle +
  depth palette → GEBCO self-tiled pipeline v2 + TID confidence overlay
  → gazetteer names. The showcase moment; ship it early.
- E3 — AIR TRUE-3D: airLayer altitude port (worker + custom layer) +
  terrain clamp → LOD silhouette ramp → (later, shared loader) glTF
  class models.
- E4 — ORBIT IDENTITY: SATCAT identity language on click cards (zero
  new data) → SDP4 worker upgrade (deep-space honesty + GPS DOP) →
  O5 glTF models + focus resolve (shared loader decision spike first).
- E5 — SURFACE: OSM buildings extrusion spike (source decision) +
  layer → G3 Google 3D Tiles CLIENT wiring (cost-gated, budget ledger
  already built) → 3DEP US high-res DEM upgrade → roads detail tiers.
- E6 — OCEAN v2 + UNDERGROUND: wrecks, vents, tides, currents;
  cables/MPAs license gates resolved; faults/aquifers/mines/pipelines/
  tunnels sweep (each its own thin PR off the generic engines).
- E7 — ATMOSPHERE: GFS pipeline + wind particle layer → jet-stream
  levels → aurora, storm tracks, smoke → cloud animation on A3.
- E8 — CELESTIAL: sun ephemeris + terminator/lighting → moon/planets
  overlay → eclipse/asteroid/launch event layers.
- E9 — POLISH PASSES: water shader, derived-animation tiers, camera
  descent-below-surface experiment, volumetric cloud showcase — each
  ranked behind any available data slice (Amendment 5 order).

TERRITORIES: client engines/LOD/time/layers = T-CLIENT; server
adapters/pipelines/archives = T-DATACORE; registry layers.json +
routes.ts = SHARED (serialize, last commit, minimal). The GFS/GEBCO
pipelines are scripts/ + datacore server modules (T-DATACORE).

## STANDING GATES (every slice, no exceptions)

- HONESTY: RAW vs SIGNAL classification; confidence field + the shared
  inferred-vs-verified visual vocabulary; coverage stated ("US-only",
  "25% direct-measured"); licensing verified BEFORE shipping (NC
  sources are license-gated — monetization tripwire); free substitutes
  labeled estimates.
- PERF: harness assertion at 390/768/1440 per slice; LOD envelopes
  keep the everything-on cost viewport-real; no silent drops — counts
  stated.
- UNITS: every displayed distance/length/speed/temperature through
  units.ts formatters (standing directive — transfers to every new
  layer here).
- SYMBOLS NOT DOTS: every point layer a registry SDF symbol with a
  legend entry from the same icon registry.
- PROMOTION LADDER: tests, version bump, one logical change per PR,
  backtest N/A for display surfaces but stated; client PRs run the
  visual harness.
- SIGNALS from any new data root (e.g. an ocean/underground root that
  looks tradeable) enter the ROOT VALIDATION LADDER before any
  predictive claim — the twin displays RAW freely, SELLS/claims only
  gate-2+.

## CROSS-SYSTEM TIES (filed honestly, per the standing principle)

- REAL/OPERATIONAL: bathymetry+port approaches × vessel draft/dwell
  (grounding-risk & congestion context for the port-dwell root); GFS
  wind × vessel routing deviation; aurora/space weather × grid-stress
  layers (GIC risk is a real documented mechanism — hypothesis to
  open_questions.md before any claim); faults/aquifers × facility
  siting in the location dossier.
- SHOWCASE (stated plainly, no alpha claimed): water toggle, celestial
  lighting, aircraft models, underground descent. Brand value is a
  legitimate justification on its own (ORBITAL precedent) — these make
  the data's accuracy visible and believable (Amendment 5: EXPERIENCE
  IS THE DOOR).
- The ENTITY GRAPH remains the connective tissue: every new layer
  assesses its dossier/graph join at build time (cables→carriers,
  mines→operators, wrecks→none: honest no-tie).

## O6 — FOCUS, FIND & FOLLOW (human directive 2026-07-15, screenshot-driven; compressed, no intent lost)

The human, looking at the live followed-satellite view on their phone:
1. AUTO-3D AT ZOOM: zooming toward satellites shows them as 3D
   renderings WITHOUT clicking, at a certain zoom band; zooming past
   them (toward the surface) they go away "back to the earth"; with
   the layer off, zoom behaves normally.
2. CLICK = DEEPER FOCUS + ORBIT ARC: clicking zooms in closer than
   the browse view; you watch the satellite fly; its full orbit
   track pops up around the globe FOR THAT ONE; you can pan anywhere
   — the other side of the globe still shows the arc while the sat
   keeps moving elsewhere — until an explicit X closes the focus.
3. FIND & GROUP: with ~12k objects you cannot find the ISS — need
   search and grouping (e.g. all Starlink), plus an orbit toggle for
   a viewed group with orbits distinguishable per object.
4. SAME LOGIC FOR OTHER LIVE MOVERS: e.g. see all American flights
   at a moment (operator grouping for aircraft).
Honesty constraints carried over: 3D forms only for catalogued
classes (unknown stays a dot); arcs are SGP4-propagated real tracks;
group filters are name/callsign-prefix decodes of broadcast fields,
never inferred operators. Slices: O6-1 arc+follow-v2, O6-2 auto-3D
minis, O6-3 search/groups/group-orbits, O6-4 aircraft operator
filter.

LIVE-FEEDBACK ROUND 2 (2026-07-15/16, screenshots): fixed in the
v1.0.347 fix pack (screen-space picking, altitude-anchored ring,
RAAN-spread orbit cap 150, toggle-reload robustness, always-center,
camera-driven model attitude, zoom-to-inspect, follow tools cluster,
card minimize). REMAINING DIRECTIVE ITEMS, chartered as next slices:
- O6-5 SDP4 DEEP SPACE (the "i don't see the geo sats" ask): port the
  deep-space corrections (dscom/dpper/dsinit/dspace, Vallado
  reference) into propagate.ts so the ~800 skipped MEO/GEO objects
  (GPS, GLONASS, Galileo, GEO comms) get REAL positions; validate
  against published SDP4 test vectors before rendering; then unlock
  GPS/GLONASS/Galileo/GEO group chips and O7 GPS-DOP queries. BIG
  slice — own session recommended, worker + arc + minis inherit it
  for free once propagate() handles deep space.
- O6-6 MORE REAL MODELS (the "very accurate for the far out ones"
  ask): NASA 3D resources verified public-domain candidates through
  the existing earthtwin_real_mesh.mjs pipeline — GPS (Block IIR/IIF
  models exist), TDRS, Aqua/Terra/Landsat EO birds; pair with SDP4 so
  the far-out craft are visible first. Representative-form upgrade
  for Starlink (documented flat-bus + single-wing design, labeled
  "documented design, not imagery") as the most-clicked constellation.
  [O6-6a high-res ISS/Hubble + O6-6b Starlink form SHIPPED v1.0.348-9;
  remaining: GPS/TDRS real assets, textured-mesh rendering tier if
  vertex colors ever stop being enough at 480px.]

## O6-7 — CELESTIAL, TWO TIERS (human directive 2026-07-16, refined
## same day: "when you zoom out far enough … they appear at literally
## accurate scale")

Reference bar: the Google-Earth startup frame (atmosphere limb glow,
star field, sun-lit globe). Two honest tiers, both from real
ephemeris math (Meeus/VSOP-class algorithms — pure computation, no
data feed, no license):
1. EARTH-VIEW TIER (all current map zooms): the sun's real position
   drives globe lighting + the day/night terminator; the moon drawn
   at its real direction + true angular size + real phase; visual
   quality pass — atmosphere halo + star backdrop to the reference
   bar. All labeled "computed ephemeris".
2. SOLAR-SYSTEM TIER (zoom out past the map's minimum): hand off to
   a celestial scene at LITERALLY ACCURATE SCALE — Earth shrinks to
   truth, the Moon a real 30-earth-diameter distance away at true
   size, Sun/planets at real ephemeris positions; the emptiness IS
   the honesty (the human explicitly wants true scale on zoom-out).
   Zooming back toward Earth returns to the map seamlessly. New
   renderer surface (the map camera can't leave the globe) — spike
   the handoff first (camera continuity is the hard part), then
   bodies. Satellites' GEO shell visible at tier boundary once SDP4
   lands (the shells + moon at scale together is the showcase frame).
Every body: real position or absent — never decorative placement.

## RESUME STATE (update every session that touches this program)

- 2026-07-16 MILITARY INSTALLATIONS layer (human-specced, data agent
  running): static reference geography, polar-stations seeded pattern,
  quarterly manual refresh, NO scheduler. Sources by priority: DoD
  open data > OSM military=base/landuse=military (one Overpass pull,
  ODbL credit) > officially-acknowledged foreign installations with
  source_url. HARD RULES (human, standing, outranks the general
  cross-tie principle): never infer/estimate locations; never derive
  from imagery analysis; NO joins to live aircraft/vessels and NO
  correlation features EVER (registry carries noCrossTies — future
  sessions must honor it; popup = name/nation/branch/type/source link
  ONLY, no timeline block); installation-level granularity only.
  Schema + banner text in the registry entry. PARENT WIRING NEXT:
  polygons at high zoom / centroids at low, muted nation palette
  (NOT red/threat), default OFF, legend + provenance banner, drive
  assertions, report-back to the human (per-source counts, drops,
  OSM query cost, default-off confirmation).


- 2026-07-16 SMOOTH SKY (human: "for all satellites can we make them
  move smoothly … interpret where they would go … still use the data
  we get"): agent building per-frame VELOCITY GLIDE in the worktree —
  worker ticks stay 1Hz exact SGP4/SDP4 anchors; each record gains
  real velocity; the satLayer shader extrapolates base + vel·dt per
  frame (capped 2.5s — beyond that the glide would be fiction),
  continuous repaint ONLY while the orbital layer is on (this
  RESOLVES the charter's 1Hz-repaint reconsideration). Honesty: the
  glide is first-order real physics between real samples (agent must
  measure and pin the 1s error <100m vs true propagation); pick/
  follow consumers keep exact-tick truth. INTEGRATION (parent):
  setTickTime call in datamap onmessage per agent report, gates,
  drive smoothness assertion, harness (perf note: repaint only with
  layer on — defaults unaffected), PR. Then consider the same glide
  for the FOLLOWED craft model + aircraft points (same pattern).


- 2026-07-16 O7 SEAMLESS CONTINUUM (human, verbatim: "I want it not as
  a separate feature just part of the whole system"): replace the
  inspect CHIP-as-mode with zoom-driven auto-handoff — while sat-locked,
  zooming IN past the point where the map camera fails (roughly where
  the old snap-back began: map camera altitude approaching the craft's;
  compute from zoom + pitch) AUTO-enters inspectScene at a matched
  apparent craft size (scale continuity like the solar handoff); in the
  scene, dollying OUT to the max bound for >600ms AUTO-exits back to
  the map at the matched zoom. The chip stays as a shortcut. Hysteresis
  both sides. Same continuum family as the solar zoom-out — one camera
  system: solar system <- globe <- terrain <- craft. Drive assertions:
  wheel-in past threshold enters (no chip), dolly-out exits, no
  flip-flop at the seam. PREREQ SHIPPED: v1.0.379 shader-precision
  repair (scene was black on real GL; pixel ratchet X1b added).


- 2026-07-16 (scheduled-routine session, T-CLIENT, PR #505): SCALE S1(d)
  "React memo boundaries" partially shipped (v1.0.373) — Legend panel
  extracted into a standalone `LegendPanel` component wrapped in
  `React.memo` (24 props, all stable identities; verified live via
  Playwright that toggling a layer still correctly adds/removes its
  legend section — not a stale closure). Full detail + reasoning for why
  only Legend (not LayersPanel/DetailCard) in experiments.md. This item
  had been listed as queued-but-deferred in nearly every RESUME STATE
  entry since 2026-07-15 ("fresh-session recommended") — now PARTIALLY
  done. REMAINING: LayersPanel (many interactive controls: opacity
  sliders, date scrubbers, per-layer description toggles — more
  entangled local state, its own scoped PR) and DetailCard (branches on
  `detail.kind` across ~15 entity types with per-kind fetch/trail-
  tracking side effects — also its own scoped PR). Neither attempted
  this session; each is a materially bigger lift than Legend was.
  Also confirmed this session: items (A)/(B) below (curtain walls,
  viewport aircraft tiling) reference worktrees
  (`.claude/worktrees/agent-a75f7717697649cf5` /
  `agent-a67a4547847206c84`) that do not exist in this session's
  container — same OPS LESSON already on file (a background agent's
  work is lost unless the parent session stays attached long enough to
  commit+push it). Whoever picks up (A)/(B) next needs a fresh build,
  not a resume, unless a still-live container with those worktrees can
  be reattached.

- 2026-07-16 (round 11 queue — human's VeloViewer reference + follow-up
  reports; ISS-module fix = PR #504):
  (A) ALTITUDE CURTAIN WALLS — agent-built lib READY in worktree
      .claude/worktrees/agent-a75f7717697649cf5 (commit fdf60af):
      arcLayer setWalls(walls,{ramp}) world-space curtain quads
      (top=altitude, bottom=ground, per-point altitude ramp matching
      AIR_BAND colors, alpha .55/.25, ~0.49ms rebuild at 2000pts,
      14/14 tests). PARENT WIRING REMAINING (datamap, mine): call
      setWalls on the aircraft trail instead of the rib hack, and
      LIVE-EXTEND it — append the followed plane's new positions
      each live tick (human: "plot it as the plane moves — right now
      it stops the second you click"). Keep honest ARC_GAP for
      missing-altitude points.
  (B) VIEWPORT AIRCRAFT TILING — agent-built server READY in worktree
      .claude/worktrees/agent-a67a4547847206c84 (commit c34c9f3):
      server/aircraftTiling.ts + routes.ts wiring — explicit full
      bbox opts into ≤8-disc hex/grid tiling of adsb.lol point
      queries (dedupe by icao24, disc-1-first politeness, tiling
      metadata in response; legacy behavior bit-identical without
      full bbox; 18 new tests, server 723/723). PARENT REMAINING:
      client already sends the bbox (datamap:3776) — verify the
      opt-in triggers, update the layers-panel coverage note to
      render from response.tiling ("N of M discs / full viewport"),
      drive assertion, ship.
  (C) Wind-position audit agent (Waverly) still out — integrate on
      return + card-surfacing slice.
  (D) D3 ground-lock drag-release intermittence investigation (plan
      in experiments.md v1.0.370 entry).
  HARNESS-NOISE NOTE: elevated 1440 medians (300-333ms) appeared ONLY
  on the exhausted container which then OOM-killed itself; fresh box
  = 50/133/167 baseline. Container age is now a documented harness
  confounder — prefer verdicts on a fresh/quiet box.

- 2026-07-16 (scheduled-routine session, T-CLIENT): ROUND 10 QUEUE status
  update — (a) MOBILE CARD CONTAINMENT shipped (#501, v1.0.369). (b) LINE
  VISIBILITY shipped (#502, v1.0.370 — a concurrent session's version;
  this session independently built the same upgrade, caught the collision
  via `git fetch origin main` before pushing, and salvaged zero delta
  since #502 is a strict superset — see experiments.md for the full
  near-miss writeup and an ad hoc live-WebGL pixel-verification technique
  worth reusing on future screen-space-extrusion shaders). Fell through
  to "solar label polish" (v1.0.371): lib/celestial/solarView.ts's
  Canvas2D annotation labels now stack via a pure `layoutLabelOffsets()`
  instead of overlapping when two bodies land within 14px on screen
  (Earth/Moon at wide solar-system-view scales — the human's exact
  report). (c) WIND-FARM POSITION VERIFICATION: the prior session's
  "background worktree agent" left NO committed artifact
  (research/layer_verification_audit.md does not exist) — its ephemeral
  container was reclaimed before landing anything. OPS LESSON: a
  background agent's work is lost unless the parent session stays
  attached long enough to commit+push it, or the RESUME STATE note says
  explicitly whether a commit already landed. NEXT (unclaimed): (c)
  wind-farm verification (needs a fresh multi-source build, not a
  resume), GEBCO region expansion, React memo boundaries, SCALE S2,
  keepFraction (HUMAN INPUT still pending).

- 2026-07-16 (session #4 continuation, ROUND 10 QUEUE — from the human's
  6-screenshot report; PR #500 = the re-opened repairs after #498
  auto-closed unmerged, see ops gotcha):
  (a) MOBILE CARD CONTAINMENT — STAGED UNCOMMITTED in index.css on the
      session branch (phone bottom sheet: max-height 52dvh + scroll +
      sticky header so ✕/− never scroll away). Commit AFTER #500 merges
      + branch restarts; needs the usual gates + harness.
  (b) LINE VISIBILITY (human: "line of objects need to be more clear…
      the plane 3d path looks to not be built" — it renders but is a
      1px GL hairline): upgrade lib/orbital/arcLayer.ts from GL_LINES
      to EXTRUDED SCREEN-SPACE RIBBONS (quad per segment, per-vertex
      direction+normal, width ~3px scaled by anchor.w, keep the
      far-side fragment discard + ARC_GAP splits). All consumers gain
      it free: orbit arcs, group orbits, aircraft 3D trails + curtain
      ribs. Consider a dark 1px rim for contrast on bright imagery.
      Tests: vertex-layout pins + width uniform contract.
  (c) WIND-FARM POSITION VERIFICATION agent running (worktree,
      background): GPPD/EIA wind coords vs OSM turbines → committed
      verdict artifact + audit charter research/layer_verification_
      audit.md. INTEGRATION = parent review, then the card-surfacing
      slice ("position verified/approximate/unverified" on plant
      cards + maybe a small map badge). Waverly Wind Farm (KS) is the
      human's reference case.
  (d) After (a)-(c): solar label polish, GEBCO region expansion,
      React memo boundaries (fresh session), SCALE S2.

- 2026-07-16 (scheduled-routine session, T-CLIENT): E2 v2 REMAINDER SHIPPED
  (v1.0.366) — the depth-blend half of the WIRING RECIPE left unclaimed
  below: each SEAFLOOR_V2_REGIONS region's native-15-arc-sec `demUrl` now
  layers a second raster-dem source + color-relief layer (same
  bathymetryColorRelief() ramp) ON TOP of the existing v1 global ETOPO1
  "seafloor" depth tint, stacked above it, transparent outside the
  committed bbox so the v1 relief shows through unchanged everywhere else.
  No new registry id (folded into the existing "seafloor" toggle per the
  recipe) — only its description/source/resolution fields updated to state
  the blend honestly. Drive-verified (ad hoc Playwright, not committed):
  both v1 and v2 sources/layers present after toggling on at the Mariana
  bbox, v2 `isSourceLoaded === true` (real pmtiles fetch+parse), toggle-off
  cleans up both. Full detail in experiments.md. NOTE: O6-7 tier 2
  (solar-system handoff) was ALREADY SHIPPED in a concurrent session (#496,
  v1.0.364) before this one started — the previous RESUME STATE entry
  below still listed it as NEXT because it was written before that PR
  merged; removed from the queue here. NEXT (corrected): GPS/TDRS real
  models, React memo boundaries, SCALE S2, keepFraction (HUMAN INPUT still
  pending human decision).

- 2026-07-16 (scheduled-routine session, T-CLIENT): E2 v2 DATAMAP WIRING
  SHIPPED (v1.0.365, PR #497 — re-based/re-versioned after #496 claimed
  1.0.364 first) — the "seafloor_confidence" TID layer named
  in the E2 v2 pipeline session's own WIRING RECIPE below is now live:
  own raster-dem source + color-relief layer per SEAFLOOR_V2_REGIONS
  entry, legend + measured shares fetched live from the provenance
  sidecar, registry status planned -> live, layersWiring/layersRegistry
  ratchets updated. Drive-verified (ad hoc Playwright, not committed):
  toggling the switch at the Mariana bbox loads real pmtiles data
  (isSourceLoaded === true) and paints; toggle-off cleans up fully. Full
  detail in experiments.md. NOT done this session (deliberately, one
  logical change per PR): the recipe's OTHER half — blending the v2
  regional DEM into the existing depth "seafloor" layer — is now the
  next unclaimed E2 item. NEXT (unchanged otherwise): O6-7 tier 2 spike,
  GPS/TDRS real models, React memo boundaries, SCALE S2, keepFraction
  (HUMAN INPUT).

- 2026-07-16 (session #4 wave): O6-5 SDP4 SHIPPED+CROSS-CHECKED
  (#492); O6-6a/b high-res ISS/Hubble + Starlink documented form;
  three live-feedback fix rounds (#490 #493 + v1.0.353 rider), each
  validated by the interactive Playwright drive (drive_follow
  pattern — real server + fixture sats; 15/15). O6-7 TIER 1 SHIPPED
  (v1.0.353): day/night terminator + sun/moon overhead markers,
  computed ephemeris (lib/celestial/ephemeris.ts), anchor-validated.
  NEXT: O6-7 tier 2 spike (true-scale solar-system zoom-out — camera
  handoff is the hard part), GPS/TDRS real models, GEBCO v2 + TID,
  React memo boundaries (fresh session), SCALE S2, keepFraction
  (HUMAN INPUT). Deep-space perf watch: worker tick with ~800 SDP4
  objects — profile if lag reports return.

- 2026-07-16 (E2 v2 session, T-DATACORE): GEBCO v2 + TID CONFIDENCE
  SHIPPED as the data/pipeline half — datamap wiring deliberately
  excluded (session constraint; it is its own next slice). Built:
  scripts/gebco_seafloor_tiles.py (GEBCO download-app subsetting API
  client — contract read from the app's own JS, VERIFIED LIVE
  2026-07-16 through the proxy — plus pure-python terrarium-PNG and
  PMTiles v3 writers, proven against the real pmtiles JS reader in
  server/seafloorTiles.test.ts); datacore/gebco/tid_decode.json
  (VERBATIM GEBCO_2026 TID table — note codes 47 grounded-Argo and
  48 animal-borne are NEW vs older grids; attribution + terms
  in-file); REAL committed demo assets: Mariana Trench 138–146E/
  7–15N at native 15 arc-sec, tiled z0–9 → client/public/tiles/
  seafloor_gebco_mariana.pmtiles (22.4MB) + seafloor_tid_mariana
  .pmtiles (362KB) + provenance JSON carrying MEASURED shares
  (65.85% direct / 34.07% indirect / 0.08% land; min cell −10,931 m
  at the Challenger Deep, decoded back out of the committed archive
  by test); client/src/lib/seafloorV2.ts (decode + confidence
  classes from GEBCO's own grouping + tidConfidenceColorRelief step
  expression with transparent gaps + legend from the same table);
  layers.json seafloor_confidence entry (PLANNED). Tests: 17 pytest
  + 8 client + 5 server; all suites green, tsc baseline unchanged,
  build clean. WIRING RECIPE (next session, T-CLIENT): v2 dem as a
  second raster-dem source (pmtiles protocol, tileSize 256,
  encoding terrarium; v1 ETOPO1 stays the global fallback beneath —
  v2 covers only its bbox and renders transparent elsewhere);
  depth ramp = existing bathymetryColorRelief() unchanged; TID
  overlay = raster-dem source + color-relief using
  tidConfidenceColorRelief(); legend rows from
  tidConfidenceLegend(); surface GEBCO_ATTRIBUTION +
  GEBCO_NOT_FOR_NAVIGATION + the provenance's measured shares on
  the panel (the honesty-as-hero moment); prefer raster-resampling
  "nearest" if the layer type supports it (cross-group fringe
  caveat documented in seafloorV2.ts). SCALE PATH (documented, not
  built): more regions = more pipeline runs (14,400 deg² per basket
  item cap); full-planet z0–9 is tens of GB → boot-fetched volume
  asset per the power_us precedent, never a repo commit; global
  netCDF (7.0GB + 3.5GB TID) path documented in the script header.

- 2026-07-15 (session #3, O6 wave — same session as v1.0.340-342):
  O6 SHIPPED COMPLETE (v1.0.343-345): O6-1 orbit arc (ArcLayer +
  sampleOrbitArc) + follow v2 (drag = camera only, card X ends
  focus, per-class zoom-in); O6-2 auto-3D minis (<2500km cam,
  catalogued-only, cap 12); O6-3 SatFinder (search → same focus path
  as click, constellation chips w/ sentinel-mask filtering, group
  orbits RAAN-colored, cap disclosed); O6-4 airline callsign-prefix
  filter via wireLivePoints transformData (feeds every renderer).
  NEXT (unchanged queue): GEBCO v2 + TID, React memo boundaries
  (fresh session), keepFraction density (HUMAN INPUT), hover
  altitude labels, more real models, SCALE S2, 1Hz orbital repaint
  reconsideration. O6 follow-ups worth a look after live feedback:
  arc re-sample cadence (arc is epoch-static per focus — fine for
  one period), group-orbit live refresh (one-shot per toggle),
  MINI_MAX_CAM_KM tuning.

- 2026-07-15 (session #3 continued) — O5-3b SHIPPED (v1.0.339): the
  REAL ISS on the globe. Loader-spike decision: NO three.js — NASA's
  official public-domain ISS_stationary.glb (42MB, 247k tris) is
  preprocessed OFFLINE by scripts/earthtwin_iss_mesh.mjs into a
  committed 439KB client/public/models/iss-25544.vtm (vertex-cluster
  decimation keyed by material + normal octant so thin solar panels
  keep both faces; per-vertex colors SAMPLED from the real textures
  at each vertex UV — gold wings/white modules are the asset's own
  colors, nothing invented; provenance JSON ships beside the asset).
  Client: lib/orbital/realMesh.ts (registry {25544}, .vtm decoder →
  model3d Mesh soup, cached lazy fetch on follow only, failure falls
  back to the representative form), modelLayer.setRealMesh precedence
  (real > form > nothing, gentler rotation for real models), card
  caption names NASA + admits simplification. Integrity ratchet: the
  test decodes the COMMITTED asset against the COMMITTED meta (tris,
  ±1.2 extent, palette spread ≥8 buckets). Extending the registry =
  drop a new .vtm + one REAL_MODELS entry (same honest pipeline —
  documented public assets only).
  MERGE NOTE: concurrent session shipped #485 (E1 LIVE/HISTORICAL
  badge — REMOVED from our queue, supersession precedent) and took
  v1.0.335 on main; this branch's numbers 335-338 collide in the log
  (attribution unaffected: different files), branch continued at
  .339. origin/main merged into the branch (datamap auto-merged,
  experiments.md keep-both, version kept highest).
  NEXT: GEBCO v2 + TID confidence overlay, vessels delta
  (time/since + Cache-Control), React memo boundaries
  (LayersPanel/Legend/DetailCard), keepFraction density decision
  (human input), aircraft 3D polish (per-class silhouettes, ground
  line, altitude label on hover), more real models where public
  assets verify (Hubble/JWST candidates — NASA 3D resources).
- 2026-07-15 (session #3, after the #486 merge + branch restart):
  #486 DEPLOYED and verified live (health ok, ISS asset serving).
  SHIPPED since: v1.0.340 vessels delta (SCALE S1(b) — liveDelta.ts,
  time/since + bbox snapshot cache + Cache-Control w/ no-store error
  pins) and v1.0.341 E3 polish (per-class silhouettes from the
  broadcast emitter category only + altitude drop-lines; stable-sort
  shape groups, rows pick-aligned). Queue after this: GEBCO v2 + TID,
  React memo boundaries (fresh-session recommended: 5.9k-line
  component refactor), keepFraction density (HUMAN INPUT), altitude
  label on hover (deferred from the polish slice — hover DOM
  machinery is its own change), more real models (Hubble/JWST
  candidates), SCALE S2 server aggregation, 1Hz orbital repaint.
- 2026-07-15 (session #3, post-merge — #484 MERGED + DEPLOYED, site
  live at v1.0.334; note: the auto-merge SQUASHED the branch, so the
  40 per-commit versions collapsed into one deploy unit — acceptable
  here, nothing touched trading logic; branch restarted from main per
  the merged-branch rule): OUTAGE-CLASS SWEEP COMPLETED —
  v1.0.335 secMidas READ side streamed (the every-boot ~190MB
  cache-warm; summarizeMidasStreamed test-pinned identical) +
  v1.0.336 querySnapshot hour-files streamed (the last unbounded
  sync-zlib on any hot path). Audit verdict: the 11 remaining
  gunzipSync sites are KB-scale daily pulls, deliberately left sync.
  SESSION #3 CONTINUED — E3 SHIPPED (v1.0.338): true-altitude
  aircraft live on the branch — 2D class icons hand off to 3D
  heading-oriented silhouettes at real baro altitude at z8+
  (lib/air/airLayer, WebGL2 instanced, terrain-exaggeration-matched
  altitude, orbital far-side cull verbatim, one card handler for both
  renderers, 5 tests). Also v1.0.337 [RULE-REVIEW] harness fix:
  self-see now expands GROUP_ROW_CAP show-more buttons — main's #482
  had crossed the environmental cap and turned the harness red on
  PURE MAIN (verified); measurement change shipped alone with the
  bias statement. Harness after: 0 hard failures at all widths.
  NEXT: O5-3b real ISS model (NASA public-domain asset + loader
  spike), E1 LIVE/HISTORICAL mode chip, GEBCO v2 + TID confidence,
  vessels delta, React memo boundaries, keepFraction density decision
  (human input), aircraft 3D polish (per-class silhouettes, ground
  line, altitude-label on hover).
  PRIOR NEXT (superseded above): E3 TRUE-ALTITUDE AIRCRAFT — the original
  directive's 'see the planes at altitude'. Recipe: airLayer.ts on
  the modelLayer/satLayer template (CustomLayerInterface,
  projectTileFor3D, far-side cull) rendering heading-oriented plane
  silhouette geometry per aircraft at real baro altitude, fed from
  wireLivePoints' lastPayload each tick; LOD split — existing 2D
  symbol layer below ~z8, 3D silhouettes above (altitude
  imperceptible at continent zoom, symbols-not-dots preserved);
  terrain-clamp guard (rendered z >= DEM sample + margin, clamp
  state on the click card); velocity-vector layer folds in. Then:
  O5-3b real ISS model (NASA public-domain asset spike), E1
  LIVE/HISTORICAL mode chip, GEBCO v2 pipeline, vessels delta,
  React memo boundaries, keepFraction density decision (human).

- 2026-07-15: charter installed (this file). Survey of existing stack
  completed and recorded above (globe/terrain/GIBS/orbital/archives/
  registry/viewport/3d-tiles-proxy inventory). NOTHING NEW BUILT YET.
  NEXT: E0 slice 1 — registry v2 additive schema + validation test,
  then the LOD director with the orbital_sats camera-altitude envelope
  as its first proof (the directive's satellite zoom behavior).
  License gates open at install: TeleGeography cables (CC BY-NC-SA),
  WDPA (NC terms), GEM faults (verify), Launch Library 2 (verify).
- 2026-07-15 (same day, CONTINUOUS BUILD session #1) — E0 SPINE + first
  two vertical slices SHIPPED, four PR-sized commits on
  claude/4d-earth-digital-twin-5e7nks:
  - E0-1 (v1.0.317) REGISTRY v2: additive schema in layers.json _doc
    (altitudeRef/time/lod/provenance/renderKind) + 5 exemplar entries
    annotated + 7 validation test blocks in server/layersRegistry.test.ts
    INCLUDING the LICENSE RATCHET (provenance.commercialOk=false may
    never ship — the monetization tripwire machine-checked; resolution
    of the cables/WDPA license gates: NC sources NEVER wired, v1 = OSM
    ODbL + US-gov public domain, own-accumulation is the moat play,
    paid license = wishlist).
  - E0-2 (v1.0.318) LOD DIRECTOR: client/src/lib/lod.ts (pure, 6 tests —
    512px-world camera-altitude math verified against installed
    maplibre 5.24.0's transform.getCameraAltitude; lodOpacity FAILS
    OPEN); SatLayer.setGlobalOpacity (u_opacity uniform, zero-draw at
    0, far-side cull byte-identical); datamap move-handler drives the
    registry envelope {camMinKm:100, fadeBandKm:150} — satellites fade
    out near the ground, worker pauses ('stop' keeps gp; 'start' resumes
    instantly), panel note states the hidden state, click handler goes
    dormant while hidden (stale buffer honesty). THE DIRECTIVE'S
    SATELLITE ZOOM BEHAVIOR IS LIVE.
  - E2-1 (v1.0.319) SEAFLOOR — DRAIN THE OCEAN v1: NOAA ETOPO1 via AWS
    Terrain Tiles terrarium (verified live; z0 tile header names
    ETOPO1), MapLibre color-relief (verified present + globe-capable in
    5.24.0) with lib/bathymetry.ts depth ramp transparent above sea
    level — one source of truth for map ramp AND legend chips; own
    raster-dem source, never touches terrain-dem/setTerrain;
    FIELD_OPACITY_PROP override (color-relief-opacity); honesty pins
    (interpolation + not-for-navigation) tested. GEBCO 15-arcsec + TID
    confidence overlay remains the chartered v2.
  - E4-1 (v1.0.320) SATELLITE IDENTITY: lib/orbital/identity.ts (pure,
    5 tests) — SATCAT objectType/RCS buckets ('smallsat/CubeSat-class
    size' ONLY for SMALL-RCS payloads, labeled derived), owner code,
    launch date, documented opStatus decode, operator→ticker via
    entityJoin with join provenance on-card; SATCAT fetched in the
    background on layer enable (module cache, 24h TTL, never blocks,
    never replaces the index-aligned GP ref).
  GATES: all suites green per commit (registry 24/24, client libs
  155/155, server 684/684 at E0-1, tsc 66-line baseline unchanged,
  builds clean). VISUAL HARNESS CAVEAT: two container restarts occurred
  in this sandbox while the harness ran alongside heavy parallel work —
  run recorded in experiments.md with whatever outcome the final
  attempt produced; confidence otherwise rests on zero-DOM/CSS-diff
  reasoning + full test gates (the 2026-07-15 PFAS session's precedent).
  NEXT (in charter order): E0 remainder — generic point-symbol +
  raster-field ENGINES extracted with 2-3 exemplar migrations (the last
  E0 piece); then E1 global time axis v1 (unify W3 + GIBS scrubbers);
  then E2 v2 (GEBCO self-tiled pmtiles pipeline + TID confidence
  overlay + gazetteer names); E3 true-altitude aircraft (port the
  orbital 3D path); aircraft LOD ramp consumes the E0-2 director.
  Hypothesis to judge (stated at E0-1): if E2/E3-class slices still
  need large hand-wired useEffects after the engines land, the spine
  design is wrong — revisit before sweeping.
- 2026-07-15 (session #2, human clarification of the 4D intent —
  verbatim intent: "you could zoom in on a satellite and see, if we
  had a pic, a 3D rendering of it — so if it was a CubeSat or a sat we
  know of we would have that and it would be moving around, but if you
  clicked on it, it would remain in focus"): this SHAPES O5's build
  order. O5-1 SHIPPED same session (v1.0.330): click → live camera
  FOLLOW (1Hz re-center on the fresh SGP4 position, 800ms ease, amber
  focus ring; user drag/empty-ground click/LOD-hide all release —
  the user always wins; sentinel ticks never move the camera). O5-2
  NEXT: 3D rendering at focus — honest tiers per orbital_program.md:
  (a) class-REPRESENTATIVE parametric forms (CubeSat box+panels,
  rocket-body cylinder, generic bus) labeled "representative form,
  derived from catalog class — not a photo of this unit" (these are
  the charter's symbolic markers, in 3D); (b) real models ONLY for
  documented craft with verifiable public assets (ISS via NASA 3D
  resources public domain; Starlink per published imagery) — loader
  decision spike first (lazy three.js vs minimal glTF parser).
  O5-2(a) SHIPPED same session (v1.0.331): lib/orbital/model3d (pure
  forms — cubesat/smallsat/bus/rocket-body/fragment, honest-label +
  unknown-stays-fragment + determinism all test-pinned) + SatModelView
  (zero-dep raw-WebGL1 card viewer, lit + tumbling, GL cleanup,
  no-WebGL degrade); renders only when the catalog knows the class.
  O5-2b SHIPPED same session (v1.0.332, human corrected: ON THE MAP,
  not a side viewer — SatModelView deleted): lib/orbital/modelLayer,
  a CustomLayerInterface on the satLayer template drawing the form at
  the followed satellite's LIVE position/altitude at constant ~72px
  (anchor.w-scaled clip offsets, test-pinned), identical far-side
  cull, repaint self-requested only while visible, sentinel ticks
  hide the model, unknown class = ring-only. The full directive arc
  is now LIVE: whole sky → click → follow → the point becomes a
  spacecraft riding its orbit on the globe.
  O5-3a SHIPPED same session (v1.0.333, human: "don't display as a dot
  if we have the sat info"): SYMBOLS NOT DOTS applied to the sky —
  identified objects render as SDF type glyphs in the point field
  (payload = bus+wings, rocket body = capsule, debris = shard, 2.6x
  size), color keeps orbit class; a dot now MEANS unidentified;
  misaligned shape buffers fall back to dots (never a mislabel,
  test-pinned); legend decode line added.
  O5-3b = the real-model upgrade (ISS/Starlink, loader spike) — next.
  SITE OUTAGE, same session (2026-07-15 ~09:30+): production 502 crash
  loop, root-caused + fixed — secMidas boot archive built a ~189MB
  string into gzipSync under the 512MB cap the first time a new SEC
  quarter published (dedup guard hid it for weeks; the innocent #482
  deploy restarted into it). Fix = streamed archive write, verified
  end-to-end in-sandbox (fixed build boots, archives real 2025q4,
  serves health at 130MB heap). Hotfix PR #483 (cherry-picked, own
  branch claude/hotfix-midas-oom, v1.0.319-on-main's-line); merge on
  green CI restores the site. The same commit is on this branch.
  HARNESS after E1-1+O5-1+O5-2: ALL PASS 0 hard failures; perf
  medians improved vs session start: 33/83/117ms at 390/768/1440
  (were 50/133/167), TTI down ~30% at every width.
- 2026-07-15 (session #2) — E1 SLICE 1 SHIPPED (v1.0.329, after the
  perf pass v1.0.324-328 recorded in scale_program.md): GLOBAL TIME
  AXIS v1 — lib/timeAxis (subscribe-store + gibsDateForAxis honest
  latency clamping, 4 tests); the Time Machine panel PUBLISHES the
  axis on every committed scrub and returns the world to LIVE on
  close; all five dated GIBS layers FOLLOW (one scrubber = archives
  replay + dated imagery at the same instant); per-layer scrubbers
  remain manual overrides; firetemp honestly excluded (sub-daily
  latest-scan-only). E1 REMAINDER: registry-driven follower discovery
  (use the v2 time blocks instead of the hand-list of five setters),
  a visible LIVE/HISTORICAL mode chip outside the panel, forecast
  zone, sub-daily scan picker.
- 2026-07-15 (same session, verify pass) — 3-lens adversarial review
  (correctness/constitution/UX-perf) over the four slices: NO
  high-severity findings; constitution clean (frozen paths untouched,
  test files additions-only, honesty/units/attribution pass). Fixes
  shipped: v1.0.321 (SATCAT empty-response cache poisoning — the one
  MEDIUM; + retry-on-click + not-in-catalog wording), v1.0.322 (LOD
  legend copy said "street zoom", fade actually completes at z≈9.5
  city scale — copy fixed, envelope numbers untouched; + resize
  listener), v1.0.323 (deterministic seafloor-below-hillshade z-order
  + coastline-bleed honesty note). Full suites after fixes: server
  685/685, client libs 155/155, tsc baseline unchanged, build clean.
  VISUAL GATE MET: solo harness run = 0 hard failures at 390/768/1440
  (the earlier restarts were concurrency-induced — never run the
  harness alongside other heavy work in this sandbox); screenshots
  reviewed, Seafloor row design-consistent.
  NEW QUEUED SLICE from review evidence — E4-2 SATCAT PARSE OFF-THREAD:
  parseSatcat measured ~280-340 ms synchronous main-thread block on a
  desktop-class CPU (~63k rows; expect ~1 s+ on mobile) exactly at
  layer-enable; move fetch+parse into a worker (satWorker pattern) and
  consider HTTP cache headers (the module cache dies per reload → 6 MB
  re-download per page load with the layer on). Slot it with the E0
  engines work. MERGE NOTE for the human: the branch carries the four
  logical changes as four version-gated commits — merge preserving
  per-commit attribution (or as separate PRs); PROMOTION #6 visual
  harness could not complete in this sandbox (container-level restarts
  under headless-Chromium WebGL load, twice) — run `npm run visual --
  --page data` on a normal machine at review time.
- 2026-07-15 (continuous-build session, T-CLIENT): cross-reference —
  scale_program.md's queue item (c), 1Hz orbital repaint, shipped this
  session (v1.0.343, SatLayer.updatePositions accumulation-based
  repaint skip). Full detail lives in scale_program.md's RESUME STATE;
  noted here only because it touches the same satWorker/SatLayer O5
  code this charter's follow/model-layer work depends on — followed-
  satellite camera tracking is unaffected (modelLayer.setAnchor still
  repaints every tick unconditionally). ALSO BACKFILLED THIS SESSION
  (pure record-keeping, no code changed): PR #487 shipped v1.0.342 (the
  real Hubble model + the generalized earthtwin_real_mesh.mjs tool, per
  the commit's own message) but never got its own experiments.md
  session-log entry — only v1.0.340-341 was logged. JWST is the
  natural next real-model candidate now that the mesh tool is
  generalized and reusable (queue carried over from the v1.0.339/341
  NEXT notes above).
- 2026-07-18 (human sprint W1, T-CLIENT): CELESTIAL CONTEXT SHIPPED —
  the charter's "celestial context (sun/moon/planets)" line is now
  live: always-on celestialSky overlay (astronomy-engine, real
  apparent sizes/phase/flare, own async chunk) mounted over the map
  camera; cartoon ☀️/🌗 daynight markers REMOVED (human rejection);
  celestial_paths registry toggle (ecliptic + body tracks, default
  off, computed-ephemeris provenance). Wave-1 of the same sprint
  (#518, v1.0.386) shipped state borders, military symbols,
  sign-in cleanup, fps debug flag, security hardening (see
  experiments.md 2026-07-18 entries for both waves). Sun render
  pixel-proven via drive-side subsolar math + render()+toDataURL
  same-task capture (new reusable GL-overlay assertion technique).
- 2026-07-18 (feedback rounds, T-CLIENT): the human's continuity
  directive completed its arc — THREE separate scenes retired in one
  day (inspectScene #526, solarView in the space-frame PR) and the
  live report's aircraft/satellite items all shipped (#526 #527:
  glide, vanish root cause, curtain continuity, chips/search/tracks/
  coverage, altitude-based framing). NEW ARCHITECTURE: spaceFrame.ts
  — ONE CONTINUOUS ZOOM from street to Neptune, true scale, the live
  map canvas IS the Earth anchor, body registry ready for future
  Moon/planet map layers (human forward-requirement). Position
  integrity: full wind fleet OSM-verified (#525, 24 overrides).
  DEFERRED with evidence: satellite frame-cost profiling (three
  sandbox attempts each failed differently; needs a fresh container).

- 2026-07-31 HUMAN DIRECTIVE (voice, decoded — priority reaffirmation +
  two new verticals + one defect):
  (1) ALTITUDE-LAYERED WORLD confirmed as the product vision in the
  human's own words: "everything would be at a height... the Earth
  needs its physical height"; satellites visible at their altitude and
  DISAPPEARING once the camera zooms past them; weather appearing at
  its own height band. This IS A1 (LOD director, camera-altitude
  envelopes) — the human has now independently asked for exactly what
  E0 gates. A1/E0 priority raised accordingly.
  (2) 3D SPACE WEATHER AROUND THE EARTH (new vertical, ties to the
  heliocentric Space View build prompt received 2026-07-31, Phase 0
  audit filed in experiments.md): aurora rendered as a 3D shell at its
  real emission altitude band (~100–250 km — physically standard,
  labeled), not only the 2D map fill; magnetopause surface (Shue 1998,
  labeled MODELED) compressing with live Dp/Bz; both visible from
  globe zoom AND surviving the zoom-out into the solar-system
  continuum (O7 one-camera family) where the heliocentric CME view
  takes over. Existing 2D aurora layer is the fallback, untouched.
  (3) 3D WEATHER WITH REAL CLOUD HEIGHTS (new vertical): "traditional
  weather apps are 2D over a 2D map... show cloud heights... base
  layer, height layer, a 3D rendition that is some level of opaque but
  has intensity." HONEST DATA PATH (build-first): NASA GIBS serves
  cloud-top HEIGHT/pressure products (MODIS/VIIRS, daily) and GOES ABI
  L2 ACHA cloud-top height is free — so a coarse, honestly-labeled 3D
  cloud deck (top-height-extruded, opacity=optical thickness proxy
  where the product provides it) is buildable from REAL readings; no
  volumetric fiction beyond what the data carries, tier labeled.
  (4) DEFECT — "DRAIN THE EARTH" MUST DRAIN WATER ONLY (human,
  verbatim intent): current seafloor layer shows GEBCO hypsometric
  tint over LAND while drained ("almost like a filter" — the human is
  right; the legend note even admits it). Fix: mask the GEBCO relief
  to water geometry (oceans + lakes incl. Great Lakes — MapLibre water
  polygons or Natural Earth ocean+lakes mask), leaving land
  imagery/terrain untouched; pair with Terrain so basins physically
  sink (already supported). E2 vertical owns this.
  (5) 3D TERRAIN CALLED OUT as "one of the bigger things we're
  missing" — next terrain session: audit current DEM source/exag
  defaults/zoom ceiling vs the GLO-30 ceiling note, and the key-gated
  Google 3D Tiles deep-zoom path (cost guard already shipped), file
  the upgrade plan.
  NOTE: the directive transmission CUT OFF mid-sentence ("The bigger
  thing when I turn on, um, at") — a follow-up fragment about layer
  toggling is pending from the human; do not assume its content.

- 2026-07-31 FOLLOW-CAM + VERTICAL-DATUM QUEUE (stability fleet audit;
  evidence in experiments.md + workflow journal wf_ab5d8057-6ee):
  (a) PLANE FOLLOW self-kill [CRITICAL, surgical]: 2D symbol click
      (z<8.05, the normal path) marks __vtFeatClaim not __vtAirClaim →
      deferred plane-deselect clearTrail() nulls pendingFollowRef/
      flightFollowRef before the click ease lands; moveend engage check
      fails. Browser-reproduced (follow OFF, camera frozen 18s, plane
      lost 2,524px off-screen). Rig itself verified CORRECT (≤18px
      center-hold through wheel/orbit/drag/poll). Fix: claim marker or
      clearTrail must spare an armed follow. Secondary: followTarget
      gated on trackSamples≥2 (silently inert for fresh hexes — gate on
      the live fix instead); antimeridian unwrap in the center goal.
  (b) SAT FOLLOW input routing [HIGH]: chase architecture correct
      (bearing/pitch/zoom = persistent craft-local offset) but left-drag
      stays native dragPan (60Hz rubber-band fight) and wheel pauses the
      chase (drift-then-snap, cursor-anchored zoom). The aircraft
      cameraRig ("unbreakable follow") IS the spec — its dragScheme/
      followTarget/followActive props are gated kind==="aircraft"
      (datamap.tsx:11649/11674/11707). Fix: route lockMode "sat" through
      the rig; stand down the bespoke smoothFollowFrame writer via the
      existing __vtRigFollowAt arbitration. Guided approach modes become
      rig goals (own PR). Note: offset re-aim already works via
      right-drag/ctrl-drag — discoverability, not capability, was the
      gap ("asked over and over" explained).
  (c) SHIPS ON THE DRAINED SEABED [HIGH, mechanism-verified]: with the
      ocean mesh active (seafloor toggle, even without terrain),
      maplibre terrain-elevates ALL symbol anchors in-shader from the
      DEM (no ≥0 clamp) → vessels/buoys sink to the seabed where DEM
      tiles are loaded and hover at old sea level where not — the
      human's "ships floating like satellites," confirmed. Human's
      chosen fix is FEASIBLE + honest: keep ships at sea level and draw
      a depth drop-line to the seabed (queryTerrainElevation gives real
      local depth in display datum; aircraft drop-line rendering
      template exists; label depths as GEBCO indicative). Same class:
      aircraft fleet drop-lines anchor to z=0, piercing below ground at
      elevated airports with terrain on — anchor to terrain elevation.
  (d) Area fills added with no beforeId stack above previously-toggled
      point symbols (aurora-vs-daynight ordering toggle-order-dependent)
      [MEDIUM]: give fills a stable insertion anchor.

- 2026-08-05 FOLLOWED-PLANE CURTAIN/LAG DIAGNOSIS (agent workflow
  wf_c7f2a61b-16c; fix shapes exact, implementation queued):
  (a) [HIGH] Curtain ends short of the glided plane for up to ~15s+
      after selection: airFollowLiveRef is seeded only by the NEXT
      poll's onData, and the fast-poll cadence isn't adopted until the
      pending 15s timer fires. Fix: seed lv at click time from the
      clicked row (onAircraftClickProps ~7695 + 3D pick ~7839) and
      re-arm wireLivePoints' timer when fastWhen flips true.
  (b) [HIGH] Frozen-at-cap follow is silent: display age can exceed
      the honest ~12-15s envelope (34s observed) while the badge reads
      live — surface "extrapolated — holding last fix Xs old" at the
      25s glide cap / >15s trailLastT age; server: earlier stale:true
      on consecutive background-refresh failures.
  (c) [MEDIUM] 2D band (z5.5-8.05) under the terrain-saturation gate:
      icons freeze (gated) while the ungated tail keeps gliding ahead
      — updateFlightTail must use dt=0 when the 2D glide is gated so
      tail and plane agree.
  (d) [MEDIUM] setTail's unconditional triggerRepaint silently defeats
      the terrain-saturation gate whenever a flight card is open —
      make the followed-plane exemption explicit and paced (~1Hz under
      the gate; tail + silhouette advance together in the same forced
      frame).
  (e) [LOW] Follow rig's per-frame jumpTo storms moveend and
      permanently resets the 400ms debounce (coverage-refetch dead
      during follow; the 2s poll covers it) — stamp rig moves or skip
      the reset while following. [LOW] NaN-altitude tail suppression
      is honest but unexplained — add the card note.
  NOTE: at z>=8.05 the plane does NOT freeze under the saturation gate
  (render() recomputes u_dtSec on natural frames, and follow's rAF
  jumpTo keeps frames coming) — the screenshot's gap is (a), not the
  gate. EARTH-ON-MOON: fixed same day (anchorSightlineBlocked — the
  live-map DOM canvas composited over the Moon's near-field patch;
  occlusion was real geometry, compression was NOT the cause,
  "Earth + Moon always true" verified to hold for position AND size).

- 2026-12-05 WORLD REPLAY BACKEND, step 1 of 8 SHIPPED (v1.0.1580,
  T-DATACORE; program brief "World Replay and Map Fixes", Part B; prior
  state: #1941 v1.0.1577 put planes + ships on one clock). ONE REPLAY
  WINDOW MANIFEST: GET /api/data/replay/window?from&to&bbox&zoom&layers
  (server/replayWindow.ts; keyed mirror /api/v1/replay/window) answers,
  per layer (aircraft, vessels, trains, fires, alerts, gauges), the
  EXISTING read that serves it (URL already set to the window/view; `{at}`
  for the snapshot layers), the range held, the gaps (missing vs expired)
  and how many units sit locally vs only in R2. Metadata only: one cached
  directory listing per layer + the offload ledger's in-memory locate; no
  archive file opened (2.5 ms uncached for six layers x 30 days, 0.2 ms
  cached, measured). Coverage is per archive hour/day file, GLOBAL, not
  per viewport (stated in the payload and the panel). The Time Machine
  reads it once per window and draws a recorded/gap strip per replayed
  kind under the scrub bar, with a plain line when a kind holds nothing
  ("An empty sea in this replay is missing data, not an empty sea").
  The fleet controllers still issue their own camera-following window
  reads (unchanged). NEXT (step 2): GNSS integrity, TFR history,
  chokepoint transits and grid stress as clock followers, each with an
  "as of T" bounded read, joining this manifest's whitelist as they
  gain a replay endpoint. Vessel-archive check for step 6 (read-only,
  2026-12-05): ships are NOT dark since 2026-08-05 — the outage was
  08-05 13:00Z to 08-11 (wishlist RESOLVED 2026-08-15); the R2 ledger
  holds 688 vessel hour files for 2026-11-05..12-03 and the volume 185
  for 11-28..12-05; details in experiments.md.

- 2026-12-05 WORLD REPLAY step 2, layer 1 of 4 SHIPPED (v1.0.1587,
  T-DATACORE): GPS INTEGRITY CELLS ON THE CLOCK. GET /api/data/replay/gnss
  ?at&bbox&zoom&span (server/replayGnss.ts) counts, per 2/1/0.5-degree
  cell, airborne broadcast aircraft at NIC 0 vs all with an integrity
  reading in the span (default 15 min) before T, from the aircraft
  archive's hour files (local, then R2; never an hour after T; expired =
  refused, missing = gap; RAW counts, not a jamming verdict). The manifest
  whitelist gains "gnss". Time Machine: a GPS chip in the panel header
  starts a follower of the leader's playhead (client/src/lib/replay/
  gnssReplay.ts: frameCore STREAM/RENDER, no map.on, cleared for an
  unrecorded time, Law IV teardown) and states the cells' age at the
  playhead. Reach: as far back as R2's 30-day rolling window (older GNSS
  history is only the non-spatial Baltic/control daily summary). NEXT:
  layer 2 TFR history (server/faaTfrArchive.ts), then chokepoint
  transits, then grid stress; /api/v1 mirrors wait for step 7. Vessel
  gaps refined for step 6 (experiments.md): no rollups 08-06..08-11,
  Europe-only 08-12..08-16 and 08-20..08-21, global since 08-22.

- 2026-12-05 WORLD REPLAY step 2, layer 2 of 4 SHIPPED (v1.0.1591,
  T-DATACORE): FLIGHT RESTRICTIONS ON THE CLOCK. GET /api/data/replay/tfr
  ?at&bbox (server/replayTfr.ts) replays the server's record of the FAA's
  public list (faaTfrArchive.ts day files, since 2026-11-22 18:43Z) up to
  our last read at or before T, never past it; before_record /
  not_recorded / gap (a change line whose prev_read is >45 min behind,
  found up to 7 days after T, never applied) show nothing and say which.
  62-day lookback, closed days parsed once, outlines turned to GeoJSON
  order. Manifest row "tfr" (day grain, permanent: never "expired"). Time
  Machine: a TFR chip beside GPS; the follower draws the FAA outlines in
  the live layer's palette by the FAA-named rule and states the record's
  age at the playhead. Real record replayed: 54-61 notices listed at
  sampled times, 12-15 without an outline, 3-14 ms cold. NEXT: layer 3
  chokepoint transits, then grid stress. Step 6 must label the Europe-only
  and partial vessel days (08-12..08-22) as regional, not as no ships.

- 2026-12-05 WORLD REPLAY step 2, layer 4 of 4 SHIPPED (v1.0.1592,
  T-DATACORE): GRID DEMAND ON THE CLOCK. GET /api/data/replay/grid?at
  (server/replayGrid.ts) reads the griddemand archive (EIA-930, back to
  2019): per balancing authority, the demand for the hour the playhead
  falls in (EIA's label as published), its change from 24 h earlier, and
  its age; an earlier hour within 6 h is "stale", nothing past it, never
  a later hour. No forecast or strain: the archive keeps the FIRST
  day-ahead forecast received, a partial sum for aggregates (US48 ~2 GW vs
  ~470 GW). Panel reading, not a map layer (no BA outlines exist). Manifest
  row "grid". The Time Machine's toggles now sit in one "On the clock" row.
  Layer 3 (chokepoint transits) is NOT built: the counters do not exist;
  the lead's plan is a persisted per-strait hourly gate-crossing record
  with receiver coverage and cited gate lines, after the diag bbox fix.

- 2026-12-06 WORLD REPLAY step 2, layer 3 SHIPPED (v1.0.1608,
  T-DATACORE; chokepoints PR 2 of 2, on the record from PR 1 #1965):
  STRAIT CROSSINGS ON THE CLOCK. GET /api/data/replay/chokepoints?at
  (server/replayChokepoints.ts) reads only the crossings record through
  its one reader (last line wins), 7 days up to T's hour, never later:
  per IHO S-23 gate the hour's crossings by sea and class, vessels seen,
  the 24 h sum (a floor when an hour is missing or the cross-hour join
  failed), 7-day receiver coverage, age at the playhead. A thin strait is
  not a traffic reading: "no receiver coverage", its count only as
  "vessels seen", dashed grey on the map. Attribution on every answer and
  in the panel: IHO S-23 (1953); digitized by Sieger 2012,
  doi:10.1594/PANGAEA.777975, CC BY 3.0. Manifest row "chokepoints";
  Time Machine "Straits" chip. NEXT: B3 disruption events (rule design to
  the lead first), then the grid forecast-archive repair (bf1).

## TIME MACHINE v2 (human directive 2026-08-11 — A3 time-axis deepening; design filed, first slice next)

DIRECTIVE (verbatim intent): the Time Machine "just shows dots — it
should have a time scale so mins or hours different thing to choose
from, and when on it shows the curtains for all planes and the path
tracked"; applies to every tracked kind (planes now, boats same
machinery); backed by the 30-day raw retention shipped v1.0.654.

DESIGN:
- T-1 WINDOW ENDPOINT (server): /api/data/aircraft/window?bbox=&from=
  &to=&zoom= — every hex with fixes in the window∩bbox, per-hex point
  arrays, LOD-decimated by zoom (SCALE S1 law: viewport-bounded, never
  the power grid in Albania), per-response caps stated honestly
  (returned N of M hexes — zoom in). Same reader family as
  fullTrackAsync but hex-multiplexed in ONE stream pass per hour file
  (not per-hex scans — a window read must not be O(hexes) file walks).
- T-2 SCRUBBER CONTROLS (client): window selector (1h/6h/24h/7d/30d)
  x step selector (1min/5min/15min/1h) replacing the fixed hours-back
  slider; playback speed unchanged; LIVE badge/return unchanged.
- T-3 CURTAIN FLEET (client): a MultiTrackLayer batching N track
  geometries into one buffer/draw (FlightTrackLayer's geometry fn per
  hex, concatenated — one GL layer, not N layers; drape-order and
  context-restore rules inherited). Zoom-tiered cap on simultaneous
  curtains (fallback: draped 2D paths for the rest) with the honest
  "showing N of M" note. The replay dots ride the same window payload.
- T-4 VESSELS PARITY: same endpoint shape + scrubber for vessels
  (paths, no altitude curtains — depth later per ships×bathymetry
  idea in scale_program).
OPEN QUESTIONS FOR THE HUMAN (asked in-session 2026-08-11): (a) cap
preference — at wide zooms, prefer MORE curtains at lower fidelity or
FEWER at full fidelity? (b) does "all planes" include the global
mil/ladd/pia archive at world zoom (thousands) or in-viewport traffic
only (the SCALE-lawful default I will build absent an answer)?

T-2 SHIPPED 2026-08-13 (v1.0.700, PR #818): TimeScrubber.tsx's aircraft
layer replaced its hours-back slider with the window/step select pair,
fetches the T-1 window endpoint once per window/step change, and scrubs
a CURSOR through the already-loaded per-hex tracks LOCALLY (no fetch per
drag/playback tick — a design decision beyond the original spec, and a
genuine improvement over the old per-instant-fetch model). The endpoint
gained an explicit `step` query param (server/aircraftWindow.ts's
WINDOW_STEP_OPTIONS_SEC=[60,300,900,3600]) since zoom-derived decimation
alone has no path to a 1-hour bucket — the charter's step selector could
not have been built faithfully without this. Full trace in
experiments.md. NEXT: T-3 (curtain fleet) can now consume this session's
already-loaded per-hex window data directly; T-4 (vessels parity) needs
the route to expose `kind` (readWindow already supports it) plus adding
"vessels" to the client's WINDOW_KINDS set. Both open human questions
above still only block T-3, not T-2/T-4.

T-4 SHIPPED 2026-08-14 (v1.0.721, scheduled-routine [PRODUCT] session):
vessels parity for the Time Machine. `GET /api/data/aircraft/window` now
accepts `kind=aircraft|vessels` (whitelisted like the pre-existing
`/api/data/track/:kind/:id` pattern, default unchanged), the 30s TTL
cache key now includes `kind` so a vessels request can never serve a
cached aircraft response or vice versa, and `TimeScrubber.tsx`'s
`WINDOW_KINDS` gained `"vessels"` — the fetch, cursor-scrub, and paint
code were already fully generic (mmsi-keyed hexes, no altitude field
assumed) and needed no vessel-specific branches. Fixed one honesty bug
found while wiring this: the hex-cap note and the status line both
hardcoded the word "aircraft" regardless of `kind` — now read the actual
kind. NEXT: T-3 (curtain fleet) remains the one item still blocked on
the two open human questions above (cap preference; all-planes vs
viewport at world zoom). Full trace in experiments.md. KNOWN LIMITATION,
not a defect in this slice: the AIS vessel archive has been dark since
2026-08-05 (wishlist.md, BLOCKED-FOR-MIKE) — vessels-mode windows over
the outage span will honestly show "no archive yet"/sparse results
until that feed recovers or the Digitraffic/Kystverket fallback lands;
older windows and the eventual recovery are unaffected by that gap.
