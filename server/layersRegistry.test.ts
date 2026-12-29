// Layer-registry invariants — every /data map layer must carry the labels the
// RAW-vs-SIGNAL surface rules and DESIGN.md attribution rule depend on.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { bandProblem, bandAgreesWithAltitudeRef, HEIGHT_BANDS, type LayerBand } from "../shared/heightBands.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const registry = JSON.parse(
  fs.readFileSync(path.join(here, "..", "datacore", "layers.json"), "utf8"),
);

test("every layer carries kind (raw|signal), status, source attribution, and a description", () => {
  assert.ok(Array.isArray(registry.layers) && registry.layers.length >= 8);
  for (const l of registry.layers) {
    assert.ok(l.id && typeof l.id === "string", `layer missing id`);
    assert.ok(["raw", "signal"].includes(l.kind), `${l.id}: kind must be raw|signal`);
    assert.ok(["live", "awaiting_key", "planned"].includes(l.status), `${l.id}: bad status`);
    assert.ok(l.source && l.source.length > 3, `${l.id}: source attribution missing`);
    assert.ok(l.description && l.description.length > 10, `${l.id}: description missing`);
  }
});

test("signal-class layers never ship live before gating (planned until gate 2)", () => {
  for (const l of registry.layers) {
    if (l.kind === "signal") {
      assert.equal(l.status, "planned", `${l.id}: SIGNAL layer must stay planned until ladder gate 2`);
    }
  }
});

test("terrain layer registered with Mapterhorn attribution (Tier-1(a), licensing register 2026-07-04)", () => {
  const t = registry.layers.find((x: any) => x.id === "terrain");
  assert.ok(t, "terrain layer missing");
  assert.equal(t.kind, "raw");
  assert.ok(t.source.includes("Mapterhorn"), "attribution must name Mapterhorn");
});

test("surface-water layer: JRC attribution + static-vintage honesty + opacity inheritance (atlas parity 1)", () => {
  const s = registry.layers.find((x: any) => x.id === "surfacewater");
  assert.ok(s, "surfacewater layer missing");
  assert.equal(s.kind, "raw");
  assert.ok(s.source.includes("JRC"), "attribution must name EC JRC");
  assert.ok(/1984|2021|static/i.test(s.description), "description must state the static 1984–2021 vintage (imagery-date honesty)");
  assert.equal(s.field, true, "atlas rasters inherit the registry opacity slider");
});

test("forest layer: JRC attribution + static-vintage honesty + opacity inheritance (atlas parity 2)", () => {
  const f = registry.layers.find((x: any) => x.id === "forest");
  assert.ok(f, "forest layer missing");
  assert.equal(f.kind, "raw");
  assert.ok(f.source.includes("JRC"), "attribution must name EC JRC");
  assert.ok(/2020/.test(f.description), "description must state the static 2020 vintage (imagery-date honesty)");
  assert.equal(f.field, true, "atlas rasters inherit the registry opacity slider");
});

test("toggle-desync guard pinned: version skew detected, unwired rows disabled, delta cursor cleared on teardown", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes("server_version: pkgVersion"), "registry response must carry server_version");
  const page = fs.readFileSync(path.join(here, "..", "client", "src", "pages", "datamap.tsx"), "utf8");
  assert.ok(page.includes("CLIENT_VERSION"), "client must bake in its build version");
  assert.ok(page.includes("setVersionSkew"), "client must detect registry-vs-bundle skew");
  assert.ok(page.includes("reload the page to enable this new layer"), "unwired rows must say why they cannot toggle");
  assert.ok(page.includes("disabled={!toggleable(l) || unwired}"), "unwired rows must not render a functional-looking toggle");
  assert.ok(page.includes("delete sinceRef.current[id]"), "live-points teardown must clear the delta cursor (remount invisibility bug)");
});

test("legend rule pinned: DESIGN.md carries the approved text; legend renders from the shared registry", () => {
  const design = fs.readFileSync(path.join(here, "..", "DESIGN.md"), "utf8");
  assert.ok(
    design.includes("Every map symbol ships with its legend entry in the same PR, drawn from\nthe shared icon registry"),
    "DESIGN.md must carry the approved legend rule verbatim",
  );
  const page = fs.readFileSync(path.join(here, "..", "client", "src", "pages", "datamap.tsx"), "utf8");
  assert.ok(page.includes("iconDataURL"), "legend must render registry shapes via iconDataURL");
  assert.ok(page.includes("data-vt-icon"), "legend entries must carry the parity hook");
  // the divergence the rule kills: hand-drawn SVG copies of registry shapes
  assert.ok(!/vt-legend[\s\S]{0,400}<svg/.test(page), "no hand-drawn SVG icon duplicates inside the legend");
});

test("boundaries layer: ODbL credit + accuracy and dispute honesty + a detailed, tiled artifact (owner 2026-12-27)", () => {
  const b = registry.layers.find((x: any) => x.id === "boundaries");
  assert.ok(b, "boundaries layer missing");
  assert.equal(b.kind, "raw");
  assert.ok(/OpenStreetMap/i.test(b.source), "attribution must name OpenStreetMap");
  assert.ok(/ODbL/i.test(b.source), "source must state its licence");
  assert.ok(/within about 20 m/i.test(b.description) && /not survey-grade/i.test(b.description), "description must state the accuracy");
  assert.ok(/disputed/i.test(b.description), "description must say how a disputed border is drawn");
  const meta = JSON.parse(fs.readFileSync(path.join(here, "..", "client", "public", "tiles", "borders.meta.json"), "utf8"));
  assert.ok(meta.border_lines > 300 && meta.countries > 250, "every country's land border");
});

test("boundaries_admin1 layer: ODbL credit + accuracy honesty + worldwide artifact + default-off (sprint W3; tiled 2026-12-27)", () => {
  const b = registry.layers.find((x: any) => x.id === "boundaries_admin1");
  assert.ok(b, "boundaries_admin1 layer missing");
  assert.equal(b.kind, "raw");
  assert.equal(b.status, "live");
  assert.equal(b.group, "base");
  assert.ok(/OpenStreetMap/i.test(b.source), "attribution must name OpenStreetMap");
  assert.ok(/ODbL/i.test(b.source), "source must state its licence");
  assert.ok(/within about 20 m/i.test(b.description) && /not survey-grade/i.test(b.description), "description must state the accuracy");
  // artifact exists, is worldwide (the 1:50m file it replaced had 581 lines in 9 countries), and carries its provenance
  const meta = JSON.parse(fs.readFileSync(path.join(here, "..", "client", "public", "tiles", "borders.meta.json"), "utf8"));
  assert.ok(meta.state_lines > 5000 && meta.state_countries > 150, "state lines for the whole world");
  assert.ok(/OpenStreetMap/.test(meta.attribution) && /ODbL/.test(meta.licence), "artifact must carry its provenance");
  // the installed plane app (0.2 to 0.4) still draws its state lines from the older route
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes('app.get("/api/data/boundaries_admin1"'), "the plane app's state lines keep their route");
  // client wiring pinned; never defaulted on (state lines are opt-in)
  const page = fs.readFileSync(path.join(here, "..", "client", "src", "pages", "datamap.tsx"), "utf8");
  assert.ok(page.includes("enabled.boundaries_admin1"), "client effect must exist");
  assert.ok(!/boundaries_admin1["']?\s*:\s*true/.test(page), "must not be defaulted on");
});

test("celestial_paths layer: computed-ephemeris provenance + reference-not-observation honesty + default-off (sprint W1)", () => {
  const c = registry.layers.find((x: any) => x.id === "celestial_paths");
  assert.ok(c, "celestial_paths layer missing");
  assert.equal(c.kind, "raw");
  assert.equal(c.status, "live");
  assert.equal(c.group, "base");
  assert.ok(/astronomy-engine/.test(c.source), "source must name the ephemeris engine");
  assert.ok(/computed/i.test(c.source), "source must state it is computed, not a feed");
  assert.ok(/not observations/i.test(c.description), "description must carry the reference-lines honesty rail");
  const page = fs.readFileSync(path.join(here, "..", "client", "src", "pages", "datamap.tsx"), "utf8");
  assert.ok(page.includes("enabled.celestial_paths"), "client toggle effect must exist");
  assert.ok(!/celestial_paths["']?\s*:\s*true/.test(page), "must not be defaulted on");
  // the cartoon sun/moon DOM markers must never return (W1 spec: removed)
  assert.ok(!page.includes("vt-celestial-marker"), "cartoon celestial DOM markers must stay removed");
  assert.ok(page.includes("mountCelestialSky"), "always-on celestial sky must be mounted");
});

test("firetemp layer: GOES-East attribution + irregular-cadence honesty + FIRMS-complement note (G2b)", () => {
  const f = registry.layers.find((x: any) => x.id === "firetemp");
  assert.ok(f, "firetemp layer missing");
  assert.equal(f.kind, "raw");
  assert.ok(f.source.includes("GOES-East"), "attribution must name GOES-East");
  assert.ok(/10-min/i.test(f.description), "description must state the ~10-min sub-daily cadence");
  assert.ok(/FIRMS/.test(f.description), "description must state how this differs from the existing FIRMS layer");
  assert.equal(f.field, true, "raster inherits the registry opacity slider");
});

test("weather layer states US-only coverage honestly (Tier-1(b), licensing register 2026-07-04)", () => {
  const w = registry.layers.find((x: any) => x.id === "weather");
  assert.ok(w, "weather layer missing");
  assert.equal(w.kind, "raw");
  assert.ok(w.source.includes("NOAA"), "attribution must name NOAA");
  assert.ok(/US.+only|only.+US/i.test(w.description), "description must state the US-only coverage limit");
});

test("earthquakes layer: USGS attribution + magnitude-scale honesty (map-layer wiring for usgsQuakes.ts)", () => {
  const q = registry.layers.find((x: any) => x.id === "earthquakes");
  assert.ok(q, "earthquakes layer missing");
  assert.equal(q.kind, "raw");
  assert.equal(q.status, "live");
  assert.ok(q.source.includes("USGS"), "attribution must name USGS");
  assert.ok(/M2\.5/.test(q.description), "description must state the M2.5+ threshold");
  assert.ok(/magnitude/i.test(q.description), "description must state magnitude drives the marker visual");
  assert.ok(/safety-of-life/i.test(q.description), "description must carry the not-for-safety-of-life caveat");
});

test("floodzones layer: FEMA attribution + zero-server-cost honesty + opacity inheritance (location_context_engine.md hazard #3)", () => {
  const f = registry.layers.find((x: any) => x.id === "floodzones");
  assert.ok(f, "floodzones layer missing");
  assert.equal(f.kind, "raw");
  assert.equal(f.status, "live");
  assert.equal(f.group, "hazards");
  assert.ok(f.source.includes("FEMA"), "attribution must name FEMA");
  assert.ok(/zero server cost/i.test(f.description), "description must state the zero-server-cost live-render pattern");
  assert.ok(/never a property risk claim/i.test(f.description), "description must carry the RAW-not-a-risk-claim honesty rail");
  assert.equal(f.field, true, "raster inherits the registry opacity slider");
});

test("buoys layer: NDBC attribution + no-fabricated-zero honesty (map-layer wiring for ndbcBuoys.ts)", () => {
  const b = registry.layers.find((x: any) => x.id === "buoys");
  assert.ok(b, "buoys layer missing");
  assert.equal(b.kind, "raw");
  assert.equal(b.status, "live");
  assert.ok(b.source.includes("National Data Buoy Center"), "attribution must name the National Data Buoy Center");
  assert.ok(/no.?data|missing/i.test(b.description), "description must state missing sensors are never coerced to zero");
});

test("seafloor layer: ETOPO1/NOAA attribution + interpolation & not-for-navigation honesty + opacity inheritance (EARTH TWIN E2-1)", () => {
  const s = registry.layers.find((x: any) => x.id === "seafloor");
  assert.ok(s, "seafloor layer missing");
  assert.equal(s.kind, "raw");
  assert.equal(s.status, "live");
  assert.ok(/ETOPO1/.test(s.source) && /NOAA/.test(s.source), "attribution must name NOAA ETOPO1");
  assert.ok(/interpolation/i.test(s.description), "description must state the soundings + satellite-gravity interpolation blend");
  assert.ok(/never navigational|not.{0,10}navigation/i.test(s.description), "description must carry the not-for-navigation caveat");
  assert.equal(s.field, true, "depth raster inherits the registry opacity slider");
  assert.equal(s.altitudeRef, "depth", "v2: z means depth for this layer");
});

test("seafloor_confidence layer: GEBCO TID attribution + measured-vs-predicted honesty + regional-coverage statement (EARTH TWIN E2 v2)", () => {
  const s = registry.layers.find((x: any) => x.id === "seafloor_confidence");
  assert.ok(s, "seafloor_confidence layer missing");
  assert.equal(s.kind, "raw");
  assert.equal(s.status, "live", "datamap wiring slice shipped (EARTH TWIN E2 v2 wiring session)");
  assert.ok(/GEBCO/.test(s.source) && /TID/.test(s.source), "attribution must name the GEBCO TID grid");
  assert.ok(/direct measurements/i.test(s.description), "description must name GEBCO's direct-measurement class");
  assert.ok(/predict|indirect/i.test(s.description), "description must name the predicted/indirect class");
  assert.ok(/regional|region/i.test(s.provenance.coverage), "coverage must state the regional demo honestly");
  assert.equal(s.altitudeRef, "depth");
  assert.equal(s.provenance.commercialOk, true, "GEBCO terms: public domain, commercial use allowed");
  assert.equal(s.field, true, "confidence raster inherits the registry opacity slider");
});

// ── REGISTRY v2 (EARTH TWIN E0-1, research/earth_twin_program.md A2) ──
// altitudeRef/time/provenance stay OPTIONAL and additive: entries that omit
// them stay valid forever; entries that carry them must carry them
// WELL-FORMED so the LOD director, global time axis, and license tripwire
// can trust what they read. renderKind + lod are the same "well-formed when
// present" story below, PLUS a Track 4 pinned-gap test further down that
// starts tracking their eventual graduation to required (see that test's
// own comment). Extending a vocabulary below is a deliberate, reviewed act:
// add the value here and in layers.json's _doc in the same PR.

const V2_ALTITUDE_REFS = new Set(["surface", "agl", "msl", "orbit", "depth", "underground"]);
const V2_TIME_MODES = new Set(["live", "dated-daily", "dated-subdaily", "archive", "static"]);
const V2_CONFIDENCES = new Set(["verified", "derived", "estimated", "inferred", "placeholder"]);
const V2_RENDER_KINDS = new Set(["point-symbol", "raster-field", "vector", "track", "grid", "custom", "volume"]);

test("registry v2: altitudeRef, when present, is a known vertical datum", () => {
  for (const l of registry.layers) {
    if (!("altitudeRef" in l)) continue;
    assert.ok(V2_ALTITUDE_REFS.has(l.altitudeRef),
      `${l.id}: altitudeRef must be one of ${[...V2_ALTITUDE_REFS].join("|")} (got ${l.altitudeRef})`);
  }
});

test("registry v2: time block, when present, is well-formed for the global time axis", () => {
  for (const l of registry.layers) {
    if (!("time" in l)) continue;
    const t = l.time;
    assert.ok(t && typeof t === "object" && !Array.isArray(t), `${l.id}: time must be an object`);
    assert.ok(V2_TIME_MODES.has(t.mode),
      `${l.id}: time.mode must be one of ${[...V2_TIME_MODES].join("|")} (got ${t.mode})`);
    if ("latencyDays" in t) {
      assert.ok(typeof t.latencyDays === "number" && t.latencyDays >= 0,
        `${l.id}: time.latencyDays must be a number >= 0`);
    }
    if ("historyStart" in t) {
      assert.ok(typeof t.historyStart === "string" && /^\d{4}-\d{2}(-\d{2})?$/.test(t.historyStart),
        `${l.id}: time.historyStart must be YYYY-MM or YYYY-MM-DD (the honest archive floor)`);
    }
  }
});

test("registry v2: lod block, when present, is a sane camera-altitude envelope", () => {
  for (const l of registry.layers) {
    if (!("lod" in l)) continue;
    const lod = l.lod;
    assert.ok(lod && typeof lod === "object" && !Array.isArray(lod), `${l.id}: lod must be an object`);
    for (const k of ["camMinKm", "camMaxKm", "fadeBandKm"]) {
      if (k in lod) assert.ok(typeof lod[k] === "number" && lod[k] >= 0,
        `${l.id}: lod.${k} must be a number >= 0`);
    }
    assert.ok(("camMinKm" in lod) || ("camMaxKm" in lod),
      `${l.id}: an lod block without camMinKm or camMaxKm gates nothing — remove it or bound it`);
    if ("camMinKm" in lod && "camMaxKm" in lod) {
      assert.ok(lod.camMinKm < lod.camMaxKm, `${l.id}: lod.camMinKm must be < lod.camMaxKm`);
    }
    if ("ramp" in lod) {
      assert.ok(Array.isArray(lod.ramp) && lod.ramp.every((s: unknown) => typeof s === "string"),
        `${l.id}: lod.ramp must be an array of stage names`);
    }
  }
});

test("registry v2: provenance block, when present, is well-formed (confidence tier + string facts)", () => {
  for (const l of registry.layers) {
    if (!("provenance" in l)) continue;
    const p = l.provenance;
    assert.ok(p && typeof p === "object" && !Array.isArray(p), `${l.id}: provenance must be an object`);
    if ("confidence" in p) {
      assert.ok(V2_CONFIDENCES.has(p.confidence),
        `${l.id}: provenance.confidence must be one of ${[...V2_CONFIDENCES].join("|")} (got ${p.confidence})`);
    }
    for (const k of ["license", "updateFreq", "resolution", "coverage"]) {
      if (k in p) assert.equal(typeof p[k], "string", `${l.id}: provenance.${k} must be a string`);
    }
    if ("commercialOk" in p) {
      assert.equal(typeof p.commercialOk, "boolean", `${l.id}: provenance.commercialOk must be boolean`);
    }
  }
});

test("registry v2: renderKind, when present, names a known engine", () => {
  for (const l of registry.layers) {
    if (!("renderKind" in l)) continue;
    assert.ok(V2_RENDER_KINDS.has(l.renderKind),
      `${l.id}: renderKind must be one of ${[...V2_RENDER_KINDS].join("|")} (got ${l.renderKind})`);
  }
});

test("LICENSE RATCHET: no layer ships with a declared non-commercial license (monetization tripwire, machine-checked)", () => {
  const violations = registry.layers
    .filter((l: any) => l.provenance && l.provenance.commercialOk === false)
    .map((l: any) => l.id);
  assert.deepEqual(violations, [],
    `layers declaring provenance.commercialOk=false may never ship (EARTH TWIN charter: NC data is a ` +
    `guaranteed rip-out at billing activation): ${violations.join(", ")} — use the build-first alternative ` +
    `(OSM/ODbL, US-gov public domain) or file a paid-license wishlist entry instead`);
});

// ── REGISTRY v2 TRACK 4 (T4.1, research/PROGRAM_STATE.md Q11 / earth_twin_
// program.md A2) — renderKind + lod start graduating out of pure-optional.
// Requiring them on the full, already-249-layer registry today would mean
// backfilling metadata for every pre-existing layer in one PR — exactly the
// "big-bang rewrite" A2 forbids ("MIGRATION IS OPPORTUNISTIC ... never a
// big-bang rewrite of 113 layers ... every layer TOUCHED afterward migrates
// in that PR"). So the requirement is enforced as a PINNED COUNT instead of
// a per-layer assertion: the gap is real, tracked, and can only move if a
// PR consciously updates the pin — silent drift in either direction fails.
test("registry v2 Track 4 (T4.1): renderKind + lod required — the migration gap is pinned, not silent", () => {
  const missing = registry.layers.filter((l) => !("renderKind" in l) || !("lod" in l));
  const PINNED_GAP = 263; // lower this in the SAME PR that migrates a layer; a rise means a new/edited layer shipped without the v2 fields it should now carry
  // 248 -> 249: new "grid_generation" layer, a non-rendered RAW tabular
  // root (respondent leaderboard, no map geometry) — same class as its own
  // sibling "grid_demand" and "treasury_dts", both of which also carry
  // neither field. renderKind/lod describe HOW a layer paints on the
  // map/globe; a layer with no map presence has nothing to declare there,
  // same reasoning already applied to every other filings/facilities-group
  // RAW leaderboard root in this registry.
  // 249 -> 250: new "coal_terminals" layer DOES render on the map (a
  // MapLibre symbol layer, same class as "aircraft") and gained
  // renderKind:"point-symbol" for it — but, like "aircraft", carries no
  // `lod` (a fixed ~521-point static registry has no distance-based level
  // of detail to declare; lod is meaningful for orbital_sats-class layers
  // with a real altitude fade band, not this one), so it still counts as
  // "missing" under this test's OR predicate. Partial metadata (one of two
  // fields) is still real progress over the prior zero, even though the
  // pinned count itself can only move on the all-or-nothing AND it checks.
  // 250 -> 251: new "iron_ore_mines" layer, same shape as "coal_terminals"
  // immediately above — a MapLibre symbol layer with renderKind:
  // "point-symbol" but no `lod` (a fixed ~949-point static registry, same
  // "no distance-based LOD to declare" reasoning), so it still counts as
  // "missing" under the OR predicate.
  // 251 -> 252: new "iron_steel_plants" layer, same shape as
  // "iron_ore_mines" immediately above — a MapLibre symbol layer with
  // renderKind:"point-symbol" but no `lod` (a fixed ~1,293-point static
  // registry, same "no distance-based LOD to declare" reasoning).
  // 252 -> 253: new "chemicals" layer, same shape as "iron_steel_plants"
  // immediately above — a MapLibre symbol layer with renderKind:
  // "point-symbol" but no `lod` (a fixed ~868-point static registry, same
  // "no distance-based LOD to declare" reasoning).
  // 253 -> 254: new "lng_shipyards" layer, same shape as "chemicals"
  // immediately above — a MapLibre symbol layer with renderKind:
  // "point-symbol" but no `lod` (a fixed 32-point static registry
  // aggregated from the release, same "no distance-based LOD to declare"
  // reasoning).
  // 254 -> 255: new "steel_raw_materials" layer — a DIFFERENT shape from
  // every layer above: a MapLibre FILL (choropleth) layer, not a
  // point-symbol one, and it carries no per-row coordinates to place a
  // symbol at (see gemSteelRawMaterials.ts's header). `renderKind`'s
  // current vocabulary (V2_RENDER_KINDS above) has no choropleth-fill
  // value yet — the same gap "cancerrates", the one other choropleth layer
  // in this registry, already carries (also missing both fields) — so
  // this one stays consistent with its one true sibling rather than
  // inventing a one-off renderKind value alone.
  // 255 -> 256: new "clinical_trials" layer, a non-rendered RAW tabular
  // root (a change-event listing with no map geometry) — same class as
  // "fda_events"/"treasury_dts"/"grid_generation", which carry neither
  // field; renderKind/lod describe how a layer paints on the map/globe.
  // 256 -> 257: new "flight_restrictions" layer (areas from the FAA notice
  // feed, MapLibre fill + line + symbol). It carries renderKind "vector",
  // altitudeRef, time and provenance, and no `lod`: at most 2,000 areas
  // drawn at every zoom, and nothing in the page reads an lod block for a
  // GeoJSON layer, so a declared envelope would gate nothing.
  // 257 -> 258: new "offshore_platforms" layer (a MapLibre symbol layer,
  // renderKind "point-symbol", altitudeRef, time, provenance). No `lod`:
  // a fixed ~5,400-point static file whose density rule is zoom-based symbol
  // collision (icon-allow-overlap off below z7, lib/offshorePlatforms.ts),
  // and nothing in the page reads an lod block for a GeoJSON layer.
  // 258 -> 259: new "pipelines" layer (a MapLibre LINE layer over zoom-gated
  // PMTiles, renderKind "vector", altitudeRef, time, provenance). No `lod`:
  // its detail rule is baked into the tiles (major lines from z0, trunk from
  // z4, local from z7, distribution from z9, scripts/pipelines_build.py), and
  // nothing in the page reads an lod block for this layer.
  // 259 -> 260: new "ocean_sensors" layer (a MapLibre symbol layer, renderKind
  // "point-symbol", altitudeRef, time, provenance). No `lod`: a capped
  // ~4,500-point static file whose density rule is zoom-gated symbol
  // collision (lib/oceanSensors.ts), and nothing in the page reads an lod
  // block for a GeoJSON layer.
  // 260 -> 261: new "wind_turbines" layer (a MapLibre SYMBOL layer over
  // PMTiles, renderKind "point-symbol", altitudeRef, time, provenance). No
  // `lod`: its density rule is baked into the tiles (thinned below z10, every
  // turbine from it, scripts/wind_turbines_build.py) plus zoom-gated symbol
  // collision (lib/windTurbines.ts), and nothing in the page reads an lod
  // block for this layer.
  // 261 -> 262: new "dams" layer (a MapLibre symbol layer over zoom-gated
  // PMTiles, renderKind "vector", altitudeRef, time, provenance). No `lod`:
  // its density rule is baked into the tiles (biggest dams from z0, large
  // from z4, High/Significant hazard from z6, every dam from z9,
  // scripts/dams_build.py), and nothing in the page reads an lod block for it.
  // 262 -> 263: new "comm_towers" layer (a MapLibre symbol layer over
  // zoom-gated PMTiles, renderKind "point-symbol", altitudeRef, time,
  // provenance). No `lod`: its density rule is baked into the tiles (by
  // height: >= 1,000 ft from z0, >= 500 ft from z3, >= 200 ft from z6, all
  // from z9, scripts/comm_towers_build.py) plus symbol collision, and nothing
  // in the page reads an lod block for this layer.
  // 263 -> 264: new "data_centers" layer (a MapLibre symbol layer, renderKind
  // "point-symbol", altitudeRef, time, provenance). No `lod`: a capped static
  // point file whose density rule is zoom-gated symbol collision below z5
  // (lib/dataCenters.ts), and nothing in the page reads an lod block for a
  // GeoJSON layer.
  // 264 -> 263: "spaceweather" migrated (Map Master Prompt Part 19.4): the
  // aurora oval moved onto the ionosphere shell, renderKind "volume", with
  // the shell's camera-altitude envelope as its lod (lib/auroraShell/).
  // 263 -> 264: new "class_airspace" layer (renderKind "volume": the FAA's
  // Class B/C/D shelves as columns through the shared volume renderer, plus
  // two MapLibre line layers for their outlines; altitudeRef, band, time,
  // provenance). No `lod`: nothing in the page reads an lod block for this
  // layer — a column is world-sized and shrinks with distance on its own,
  // and its memory is capped by the model's corner budget instead.
  // +1: new "fire_perimeters" layer (MapLibre fill + line + symbol over a
  // live GeoJSON, renderKind "vector", altitudeRef, time, provenance). No
  // `lod`: at most 3,000 polygons drawn at every zoom (server cap, stated),
  // and nothing in the page reads an lod block for a GeoJSON layer.
  // +1: new "lightning" layer (MapLibre symbol layer over a live GeoJSON,
  // renderKind "point-symbol", altitudeRef, time, provenance). No `lod`: at
  // most 12,000 flashes drawn at every zoom (server cap, stated), and nothing
  // in the page reads an lod block for a GeoJSON layer.
  // 260 -> 261: new "airport_wx" layer (METAR wind barbs; renderKind
  // "point-symbol", altitudeRef, time, provenance). No `lod`: ~5,000 polled
  // points whose density rule is zoom-gated symbol collision with worse
  // flight categories placed first (lib/airportWx.ts); no lod consumer.
  // 260 -> 261: new "tide_gauges" layer (CO-OPS water levels; renderKind
  // "point-symbol", altitudeRef, time, provenance). No `lod`: ~300 polled
  // points, all drawn at every zoom (lib/tideGauges.ts); no lod consumer.
  // 260 -> 261: new "sst" layer (GIBS GHRSST MUR raster field, renderKind
  // "raster-field", altitudeRef, time, provenance). No `lod`: a global field
  // meaningful at every camera altitude (MapLibre overzooms past its native
  // z7); same reasoning as the other GIBS fields, none of which carry lod.
  assert.equal(
    missing.length,
    PINNED_GAP,
    `${missing.length}/${registry.layers.length} layers are missing renderKind and/or lod (pinned at ${PINNED_GAP}). ` +
    `Per EARTH TWIN A2 this is an opportunistic migration, not a rewrite — every layer touched from here on should ` +
    `gain both fields in that same PR, lowering this pin. First few offenders: ` +
    `${missing.slice(0, 8).map((l) => l.id).join(", ")}${missing.length > 8 ? ", ..." : ""}`,
  );
});

test("registry v2 exemplars: the five annotated layers keep their contract (E0-1 ships wired, not vacuous)", () => {
  const byId = new Map(registry.layers.map((l: any) => [l.id, l]));
  const sats: any = byId.get("orbital_sats");
  assert.equal(sats?.altitudeRef, "orbit", "orbital_sats must declare altitudeRef=orbit");
  assert.ok(sats?.lod && typeof sats.lod.camMinKm === "number",
    "orbital_sats must carry the LOD camera-altitude envelope (the directive's zoom-gated satellites)");
  assert.equal(byId.get("terrain")?.time?.mode, "static");
  assert.equal(byId.get("aircraft")?.renderKind, "point-symbol");
  assert.equal(byId.get("nightlights")?.time?.mode, "dated-daily");
  const smap: any = byId.get("soilmoisture");
  assert.ok(smap?.time?.latencyDays >= 5,
    "soilmoisture must declare its ~6-day processing lag so the time axis defaults honestly");
});

// ── HEIGHT BANDS (Map Master Prompt Part 19, 2026-12-16) ──
// Every layer sits at the height its data really lives at. Unlike the v2
// fields above this one is REQUIRED from day one: the band was filled in for
// every existing layer in the same PR, so a new layer without one fails here.
test("height bands ratchet: every layer declares a well-formed band", () => {
  const bad: string[] = [];
  for (const l of registry.layers) {
    if (!("band" in l)) { bad.push(`${l.id}: no band`); continue; }
    const p = bandProblem(l.band);
    if (p) bad.push(`${l.id}: ${p}`);
  }
  assert.deepEqual(bad, [], `every layer must declare its height band (shared/heightBands.ts):\n${bad.join("\n")}`);
});

test("height bands: band agrees with altitudeRef (one scheme, not two)", () => {
  for (const l of registry.layers) {
    assert.ok(bandAgreesWithAltitudeRef(l.altitudeRef, l.band as LayerBand),
      `${l.id}: band ${l.band?.id}/${l.band?.basis} contradicts altitudeRef ${l.altitudeRef}`);
  }
});

test("height bands: the honest placements hold (spec 19.1 table)", () => {
  const band = (id: string): LayerBand => registry.layers.find((l: { id: string }) => l.id === id)?.band;
  assert.equal(band("orbital_sats").id, "orbit");
  assert.equal(band("orbital_sats").basis, "propagated");
  assert.equal(band("aircraft").id, "flight_levels");
  assert.equal(band("aircraft").floorM, 0, "aircraft span the ground through the flight levels");
  assert.equal(band("seafloor").id, "underground");
  assert.equal(band("spaceweather").id, "ionosphere");
  assert.equal(band("spaceweather").basis, "modelled", "the aurora oval's height is a modelled band (19.4)");
  for (const id of ["submarine_cables", "pipelines"]) {
    assert.equal(band(id).id, "underground");
    assert.equal(band(id).basis, "nominal", `${id}: no depth in the data, so the basis is nominal, never measured`);
  }
  // a layer with no map geometry is "unplaced", never silently "surface"
  for (const id of ["insider", "cot", "treasury_dts", "graph"]) assert.equal(band(id).id, "unplaced");
  // every band the legend will group by is a known one, top to bottom
  assert.equal(HEIGHT_BANDS[0].id, "sky");
  assert.equal(HEIGHT_BANDS[HEIGHT_BANDS.length - 1].id, "unplaced");
});

test("height bands: volume layers carry a real floor and ceiling", () => {
  for (const l of registry.layers) {
    if (l.renderKind !== "volume") continue;
    assert.ok(typeof l.band?.floorM === "number" && typeof l.band?.ceilM === "number" && l.band.ceilM > l.band.floorM,
      `${l.id}: a volume layer draws slabs between floorM and ceilM, so both must be numbers with ceil > floor`);
  }
});

test("height bands: the checker rejects the dishonest shapes it exists to catch", () => {
  assert.match(bandProblem({ id: "surface", floorM: 0, ceilM: 10, basis: "measured" })!, /0\.\.0/);
  assert.match(bandProblem({ id: "orbit", floorM: 0, ceilM: 1000, basis: "propagated" })!, /below the orbit band/);
  assert.match(bandProblem({ id: "unplaced", floorM: 0, ceilM: 0, basis: "none" })!, /no height/);
  assert.match(bandProblem({ id: "surface", floorM: 0, ceilM: 0, basis: "none" })!, /only for unplaced/);
  assert.match(bandProblem({ id: "stratosphere", floorM: 0, ceilM: 0, basis: "measured" })!, /band\.id/);
  assert.equal(bandProblem({ id: "low_airspace", floorM: 0, ceilM: 3048, basis: "measured" }), null);
  // a surface-referenced layer may sit underground only as nominal
  assert.equal(bandAgreesWithAltitudeRef("surface", { id: "underground", floorM: -10, ceilM: 0, basis: "measured" }), false);
  assert.equal(bandAgreesWithAltitudeRef("surface", { id: "underground", floorM: -10, ceilM: 0, basis: "nominal" }), true);
  assert.equal(bandAgreesWithAltitudeRef("msl", { id: "surface", floorM: 0, ceilM: 0, basis: "measured" }), false);
});
