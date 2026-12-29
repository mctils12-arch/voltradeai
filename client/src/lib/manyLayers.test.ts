// manyLayers.test.ts — the per-frame costs that grow with the number of layers.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  SOURCE_UPDATE_BUDGET_MS, SOURCE_UPDATE_MIN,
  createFastTileZoom, endFirstPaintPlacement, installFastTileZoom, installFastValidation, installLabelUpdateFilter, installPlacementPace, installSourceUpdateBudget, mapWorkerCount, placementSliceMs,
  SMALL_STEP_MS, SMALL_STEP_PX, stepPx, type TileZoomFn,
} from "./manyLayers.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const datamap = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../pages/datamap.tsx"), "utf8");

// ── 1. first-paint placement ────────────────────────────────────────────────

test("endFirstPaintPlacement ends the mode once, and leaves a map without it alone", () => {
  const map = { _idleTriggered: false };
  assert.equal(endFirstPaintPlacement(map), true);
  assert.equal(map._idleTriggered, true);
  assert.equal(endFirstPaintPlacement(map), false, "already ended");
  const future: Record<string, unknown> = {};
  assert.equal(endFirstPaintPlacement(future), false);
  assert.deepEqual(future, {}, "a MapLibre without the flag is not given one");
  assert.equal(endFirstPaintPlacement(null), false);
});

test("contract with the installed maplibre-gl: not idle yet = fade 0 = every label placed on every frame", () => {
  const map = ml("ui/map.ts");
  assert.match(map, /_idleTriggered = false;/);
  assert.match(map, /this\.once\('idle', \(\) => this\._idleTriggered = true\);/);
  assert.match(map, /const fadeDuration = this\._idleTriggered \? this\._fadeDuration : 0;/);
  assert.match(ml("style/style.ts"), /forceFullPlacement \|\|= this\._layerOrderChanged \|\| fadeDuration === 0;/);
});

// ── 2. workers ──────────────────────────────────────────────────────────────

test("mapWorkerCount: three from four threads up, one on a small machine, never below MapLibre's own choice", () => {
  assert.equal(mapWorkerCount(4, 8), 3);
  assert.equal(mapWorkerCount(8, 8), 3);
  assert.equal(mapWorkerCount(32, 32), 3);
  assert.equal(mapWorkerCount(3, 8), 2);
  assert.equal(mapWorkerCount(2, 8), 1);
  assert.equal(mapWorkerCount(8, 2), 1, "little memory");
  assert.equal(mapWorkerCount(undefined, undefined), 1);
  assert.equal(mapWorkerCount(8, undefined), 3, "Safari and Firefox do not report memory");
  assert.equal(mapWorkerCount(2, 2, 2), 2, "keeps a higher library default");
});

// ── 3a. tile zoom ───────────────────────────────────────────────────────────

// MapLibre's own source, evaluated: the comparison is with the installed library, not with a copy of it
function stockTileZoom(): TileZoomFn {
  const src = ml("geo/projection/covering_tiles.ts");
  const cut = (from: string, to: string) => { const i = src.indexOf(from); assert.ok(i >= 0, from); const j = src.indexOf(to, i); assert.ok(j > i, to); return src.slice(i, j); };
  const body = cut("function integralOfCosXByP", "/**\n * Return what zoom level").replace(/export /g, "");
  const { transformSync } = require("esbuild") as typeof import("esbuild");
  const js = transformSync(body, { loader: "ts" }).code;
  const horizon = /maxMercatorHorizonAngle = ([\d.]+);/.exec(ml("geo/projection/mercator_utils.ts"));
  assert.ok(horizon);
  return new Function("scaleZoom", "degreesToRadians", "maxMercatorHorizonAngle", `${js}; return defaultCalculateTileZoom;`)(
    (s: number) => Math.log(s) / Math.LN2, (d: number) => (d * Math.PI) / 180, Number(horizon[1])) as TileZoomFn;
}

test("the fast tile zoom gives exactly MapLibre's numbers, across cameras and tiles", () => {
  const stock = stockTileZoom();
  const fast = createFastTileZoom();
  let n = 0;
  for (const fov of [20, 36.87, 60]) for (const pitch of [0, 15, 45, 60, 75, 84]) for (const zoom of [5.1, 7.5, 11.25, 16]) {
    const d3 = 1.5 / 2 ** zoom, dz = d3 * Math.cos((pitch * Math.PI) / 180);
    for (const k of [0, 0.01, 0.3, 1, 2.5, 9, 60]) {
      const a = stock(zoom, d3 * k, dz, d3, fov), b = fast(zoom, d3 * k, dz, d3, fov);
      assert.ok(Object.is(a, b), `fov ${fov} pitch ${pitch} zoom ${zoom} k ${k}: ${a} vs ${b}`);
      n++;
    }
  }
  assert.equal(n, 3 * 6 * 4 * 7);
  // back to an earlier camera: nothing is left over from the last one
  assert.equal(fast(7.5, 0.001, 0.002, 0.003, 36.87), stock(7.5, 0.001, 0.002, 0.003, 36.87));
});

test("installFastTileZoom: present and future sources get it, a source's own function is kept, undo restores addSource", () => {
  const sources: Record<string, { calculateTileZoom?: TileZoomFn }> = { old: {} };
  const map = {
    addSource(id: string, spec: never) { sources[id] = { ...(spec as object) }; return this; },
    getSource: (id: string) => sources[id],
    style: { tileManagers: { old: undefined } as Record<string, undefined> },
    heard: [] as (() => void)[],
    on(e: string, f: () => void) { assert.equal(e, "style.load"); this.heard.push(f); },
    off(_: string, f: () => void) { this.heard = this.heard.filter((g) => g !== f); },
  };
  const orig = map.addSource;
  const own: TileZoomFn = () => 3;
  const undo = installFastTileZoom(map);
  assert.equal(typeof sources.old.calculateTileZoom, "function");
  assert.equal(map.addSource("a", {} as never), map, "addSource still returns what it returned");
  assert.equal(sources.a.calculateTileZoom, sources.old.calculateTileZoom, "one shared function, so one shared camera memory");
  map.addSource("b", { calculateTileZoom: own } as never);
  assert.equal(sources.b.calculateTileZoom, own);
  sources.photo = {}; map.style.tileManagers.photo = undefined; // the style's own, made after the map
  map.heard.forEach((f) => f());
  assert.equal(sources.photo.calculateTileZoom, sources.a.calculateTileZoom);
  undo();
  assert.equal(map.heard.length, 0);
  assert.equal(map.addSource, orig);
});

test("contract: a source's calculateTileZoom is what MapLibre walks the tile tree with", () => {
  assert.match(ml("style/style.ts"), /for \(const id in nextState\.sources\) \{\s*this\.addSource\(id, nextState\.sources\[id\], \{validate: false\}\);[^]*?this\.fire\(new Event\('style\.load'\)\);/);
  assert.match(ml("tile/tile_manager.ts"), /calculateTileZoom: this\._source\.calculateTileZoom,/);
  assert.match(ml("geo/projection/covering_tiles.ts"), /const tileZoomFunc = options\.calculateTileZoom \|\| defaultCalculateTileZoom;/);
});

// ── 3b. source update budget ────────────────────────────────────────────────

function rig(n: number, costMs: number, opts: { terrainId?: string } = {}) {
  let clock = 0;
  const calls: string[] = [];
  const mk = (id: string) => ({ usedForTerrain: id === opts.terrainId, update() { calls.push(id); clock += costMs; } });
  const tileManagers: Record<string, ReturnType<typeof mk>> = {};
  for (const id of ["imagery", ...Array.from({ length: n }, (_, i) => `s${i}`)]) tileManagers[id] = mk(id);
  const map = {
    terrain: null, _sourcesDirty: false, style: { tileManagers, _updateSources: undefined as unknown as (t: unknown) => void },
    _update() { this._sourcesDirty = true; return this; },
  };
  map.style._updateSources = function (this: typeof map.style) { for (const id in this.tileManagers) this.tileManagers[id].update(); };
  const stock = { u: map._update, s: map.style._updateSources };
  const b = installSourceUpdateBudget(map, { first: ["imagery"], now: () => clock });
  // one rendered frame, the way map._render does it
  const frame = () => { calls.length = 0; if (!map._sourcesDirty) return []; map._sourcesDirty = false; map.style._updateSources(camera); return [...calls]; };
  const camera = { center: { lng: 0, lat: 0 }, zoom: 4, pitch: 0, bearing: 0 };
  // a camera move; land() is a tile or new data arriving with the camera still
  return { map, b, frame, mk, stock, land: () => map._update(), move: () => { camera.center = { lng: camera.center.lng + 1, lat: 0 }; map._update(); } };
}

test("few layers: every source is updated on every frame, exactly as before", () => {
  const r = rig(5, 0.1);
  for (let i = 0; i < 3; i++) {
    r.move();
    assert.deepEqual(r.frame().sort(), ["imagery", "s0", "s1", "s2", "s3", "s4"]);
    assert.equal(r.map._sourcesDirty, false);
  }
  assert.equal(r.b.stats().partial, 0);
});

test("many layers: a frame stops at the budget, the base imagery is in every frame, and the walk goes on where it stopped", () => {
  const r = rig(100, 0.5);
  r.move(); r.frame(); // first call: every source is new, so all are done once
  r.move();
  const perFrame = Math.max(SOURCE_UPDATE_MIN, Math.ceil(SOURCE_UPDATE_BUDGET_MS / 0.5));
  const a = r.frame();
  assert.equal(a[0], "imagery");
  assert.equal(a.length, 1 + perFrame);
  assert.equal(r.map._sourcesDirty, true, "more is owed: the map keeps going and does not report idle");
  r.move(); // the camera moves again before the walk is finished
  const b = r.frame();
  assert.equal(b[0], "imagery");
  assert.equal(new Set([...a.slice(1), ...b.slice(1)]).size, 2 * perFrame, "no source is served twice before the others had a turn");
});

test("when the camera stops, the next frame finishes the walk and the work stops", () => {
  const r = rig(100, 0.5);
  r.move(); r.frame();
  r.move();
  const served = new Map<string, number>();
  let frames = 0;
  while (r.map._sourcesDirty) { for (const id of r.frame()) served.set(id, (served.get(id) ?? 0) + 1); frames++; assert.ok(frames < 50, "ends"); }
  assert.equal(frames, 2, "one budgeted frame while moving, one that does the rest");
  for (let i = 0; i < 100; i++) assert.equal(served.get(`s${i}`), 1, `s${i}`);
  assert.equal(r.b.stats().owed, 0);
  assert.deepEqual(r.frame(), [], "idle: no more calls");
});

test("at rest a landed tile costs one frame, as before: the map can go idle under live layers", () => {
  const r = rig(100, 0.5);
  r.move(); r.frame(); r.move(); r.frame(); r.frame();
  for (let i = 0; i < 5; i++) {
    r.land();
    assert.equal(r.frame().length, 101);
    assert.equal(r.map._sourcesDirty, false);
  }
});

test("a slow machine still gets SOURCE_UPDATE_MIN sources a frame", () => {
  const r = rig(40, 50);
  r.move(); r.frame(); r.move();
  assert.equal(r.frame().length, 1 + SOURCE_UPDATE_MIN);
});

test("a new source is updated at once; the terrain's source is in every frame; a removed one is forgotten", () => {
  const r = rig(60, 1, { terrainId: "s30" });
  r.move(); r.frame(); r.move();
  assert.ok(r.frame().includes("s30"));
  r.map.style.tileManagers.fresh = r.mk("fresh");
  r.move();
  const f = r.frame();
  assert.ok(f.includes("fresh") && f.includes("s30"));
  for (let i = 0; i < 60; i++) if (i !== 30) delete r.map.style.tileManagers[`s${i}`];
  let frames = 0;
  while (r.map._sourcesDirty) { r.move(); r.frame(); assert.ok(++frames < 10); }
  assert.equal(r.b.stats().owed, 0);
});

// a map whose camera rides with a plane: MapLibre's own 'move' listener asks, then ours counts
function riding(o: { ground?: boolean } = {}) {
  let clock = 0, on: (() => void) | null = null;
  const calls: string[] = [], tm = (id: string) => ({ update() { calls.push(id); clock += 0.01; } });
  const camera = { center: { lng: -80.8, lat: 35.2 }, zoom: 12, pitch: 60, bearing: 10, elevation: 200, width: 1280, height: 800 };
  const keys: string[] = ["a", "b"], tiles = { _renderableTilesKeys: [] as string[], update(_t: unknown, _terrain: unknown) { this._renderableTilesKeys = [...keys]; } };
  const map = {
    terrain: o.ground ? { tileManager: tiles } : null, _sourcesDirty: false, _update() { map._sourcesDirty = true; return map; },
    style: { tileManagers: { imagery: tm("imagery"), a: tm("a"), b: tm("b") } as Record<string, ReturnType<typeof tm>>, _updateSources: (_t: unknown): void => undefined },
    on(type: string, f: () => void) { assert.equal(type, "move"); on = f; }, off(_: string, f: () => void) { if (on === f) on = null; },
  };
  const b = installSourceUpdateBudget(map, { first: ["imagery"], now: () => clock });
  const px = 360 / 512 / 2 ** 12;
  const frame = (ms = 16) => {
    calls.length = 0; clock += ms;
    if (map._sourcesDirty) { map._sourcesDirty = false; map.style._updateSources(camera); }
    if (map.terrain) map.terrain.tileManager.update(camera, map.terrain);
    return calls.length;
  };
  return { map, b, camera, keys, tiles, frame, calls, tm, heard: () => on, move: (by = 0.6) => { camera.center.lng += by * px; map._update(); on?.(); } };
}

test("riding with a plane: the sources look again after three pixels, not on every frame", () => {
  const r = riding();
  r.move(); assert.equal(r.frame(), 3);
  const looks: number[] = [];
  for (let i = 0; i < 30; i++) { r.move(0.6); looks.push(r.frame()); assert.equal(r.map._sourcesDirty, false); }
  assert.equal(looks.filter((n) => n === 3).length, 6, "18 pixels, six looks");
  assert.equal(looks.filter((n) => n === 0).length, 24);
  assert.equal(r.b.stats().steps, 24);
  r.b.dispose();
});

test("... never later than a quarter of a second, however slow the ride", () => {
  const r = riding();
  r.move(); r.frame();
  let t = 0;
  for (;;) { r.move(0.01); t += 16; if (r.frame(16)) break; assert.ok(t < SMALL_STEP_MS + 32); }
  assert.ok(t >= SMALL_STEP_MS - 16);
  r.b.dispose();
});

test("... and in the same frame when anything but the camera asks, when it zooms or turns, or a source is new", () => {
  const r = riding();
  const small = () => { r.move(0.1); assert.equal(r.frame(), 0); };
  r.move(); r.frame(); small();
  r.move(0.1); r.map._update(); assert.equal(r.frame(), 3, "a tile landed");
  small();
  r.map._update(); assert.equal(r.frame(), 3, "... with the camera still");
  small();
  r.camera.zoom += 0.01; r.move(0); assert.equal(r.frame(), 3, "zoom");
  small();
  r.camera.bearing += 1; r.move(0); assert.equal(r.frame(), 3, "turn");
  small();
  r.camera.width = 1400; r.move(0); assert.equal(r.frame(), 3, "another window");
  r.map.style.tileManagers.fresh = r.tm("fresh");
  r.move(0.1); r.frame(); assert.deepEqual(r.calls, ["fresh"], "a new source alone");
  r.b.dispose();
});

test("... and when new ground comes in, before it is drawn", () => {
  const r = riding({ ground: true });
  r.move(); r.frame(); r.move(0.1); assert.equal(r.frame(), 0);
  r.move(0.1); assert.equal(r.frame(), 0);
  r.keys.push("c"); r.move(0.1);
  assert.equal(r.frame(), 3);
  r.move(0.1); assert.equal(r.frame(), 0);
  const patched = r.tiles.update;
  r.b.dispose();
  assert.notEqual(r.tiles.update, patched, "undone");
  assert.equal(r.heard(), null);
});

test("... and once more when the camera stops", async () => {
  const r = riding();
  r.move(); r.frame(); r.move(0.1); assert.equal(r.frame(), 0);
  await new Promise((done) => setTimeout(done, SMALL_STEP_MS + 60));
  assert.equal(r.map._sourcesDirty, true, "asked by itself");
  assert.equal(r.frame(), 3);
  r.move(0.1); r.frame(); r.b.dispose();
  await new Promise((done) => setTimeout(done, SMALL_STEP_MS + 60));
  assert.equal(r.map._sourcesDirty, false, "nothing left behind");
});

test("stepPx: pixels on the screen, for a shift, a rise, a turn and a zoom; another window is a jump", () => {
  const a = { center: { lng: 10, lat: 60 }, zoom: 10, pitch: 0, bearing: 0, elevation: 0, width: 1600, height: 1200 };
  const px = 360 / 512 / 2 ** 10, near = (x: number, y: number) => assert.ok(Math.abs(x - y) < 0.01 * y, `${x} ${y}`);
  near(stepPx(a, { ...a, center: { lng: 10 + 2 * px, lat: 60 } }), 2);
  near(stepPx(a, { ...a, center: { lng: 10, lat: 60 + 2 * px * Math.cos(Math.PI / 3) } }), 2);
  near(stepPx(a, { ...a, elevation: 2 * 40075017 * Math.cos(Math.PI / 3) / 512 / 1024 }), 2);
  near(stepPx(a, { ...a, bearing: 0.1 }), 1000 * 0.1 * Math.PI / 180);
  near(stepPx(a, { ...a, zoom: 10.002 }), 1000 * 0.002 * Math.LN2);
  assert.equal(stepPx(a, { ...a, width: 1601 }), Infinity);
  assert.equal(stepPx(null, a), Infinity);
  assert.ok(SMALL_STEP_PX <= 4);
});

test("contract: the map's own 'move' listener asks once and comes first; ground tiles are listed anew after the sources", () => {
  const map = ml("ui/map.ts");
  assert.match(map, /this\.on\('move', \(\) => this\._update\(false\)\);\s*this\.on\('moveend', \(\) => this\._update\(false\)\);\s*this\.on\('zoom', \(\) => this\._update\(true\)\);/);
  assert.ok(map.indexOf("this.style._updateSources(this.transform)") < map.indexOf("this.terrain.tileManager.update(this.transform, this.terrain)"));
  assert.match(ml("tile/terrain_tile_manager.ts"), /this\._renderableTilesKeys = \[\];/);
});

test("dispose puts MapLibre's own functions back; a map without the internals is left alone", () => {
  const r = rig(3, 1);
  r.b.dispose();
  assert.equal(r.map._update, r.stock.u);
  assert.equal(r.map.style._updateSources, r.stock.s);
  const bare = { style: {} };
  const b = installSourceUpdateBudget(bare);
  assert.deepEqual(bare, { style: {} });
  assert.deepEqual(b.stats(), { passes: 0, partial: 0, owed: 0, steps: 0 });
  b.dispose();
});

test("contract: _update is the only thing that asks for a source update, and _render clears the flag before the call", () => {
  const map = ml("ui/map.ts");
  assert.equal(map.match(/this\._sourcesDirty = true;/g)?.length, 1, "a second place that sets the flag would not be seen by the budget");
  assert.match(map, /this\._styleDirty \|\|= updateStyle;\s*this\._sourcesDirty = true;\s*this\.triggerRepaint\(\);/);
  assert.match(map, /this\._sourcesDirty = false;\s*this\.style\._updateSources\(this\.transform\);/);
  assert.match(map, /const somethingDirty = this\._sourcesDirty \|\| this\._styleDirty \|\| this\._placementDirty;/);
  assert.match(ml("style/style.ts"), /_updateSources\(transform: ITransform\) \{\s*for \(const id in this\.tileManagers\) \{\s*this\.tileManagers\[id\]\.update\(transform, this\.map\.terrain\);\s*\}\s*\}/);
});

// ── 4. validation ───────────────────────────────────────────────────────────

// a style with MapLibre's own _validate shape around the installed validator
function validatingStyle() {
  const { validateStyleMin, latest } = require("@maplibre/maplibre-gl-style-spec") as typeof import("@maplibre/maplibre-gl-style-spec");
  const layers = [{ id: "a", type: "circle", source: "pts" }, { id: "b", type: "line", source: "lines", "source-layer": "x" }];
  const src: Record<string, unknown> = {
    pts: { type: "geojson", data: { type: "FeatureCollection", features: [] } }, lines: { type: "vector", tiles: ["https://x/{z}/{x}/{y}"] }, pic: { type: "raster", tiles: ["https://x/{z}/{x}/{y}"] },
  };
  const n = { full: 0, sources: 0 };
  class Style {
    stylesheet = { version: 8, glyphs: "https://x/{fontstack}/{range}.pbf", name: "vt" };
    tileManagers = Object.fromEntries(Object.entries(src).map(([k, v]) => [k, { serialize: () => { n.sources++; return structuredClone(v); } }]));
    serialize(): unknown { n.full++; return structuredClone({ ...this.stylesheet, sources: src, layers }); }
    _validate(fn: (a: unknown) => readonly { message: string }[], key: string, value: unknown, props: object | null) {
      return fn.call(validateStyleMin, { key, style: this.serialize(), value, styleSpec: latest, ...props }).map((e) => e.message);
    }
  }
  return { style: new Style(), v: validateStyleMin as unknown as Record<string, (a: unknown) => readonly { message: string }[]>, n };
}

test("fast validation finds exactly the same errors, without a copy of the style", () => {
  const slow = validatingStyle(), fast = validatingStyle();
  const undo = installFastValidation({ style: fast.style });
  const layer = (o: object) => ["layer", "layers.new", { id: "new", ...o }, { arrayIndex: -1 }] as const;
  const cases = [
    layer({ type: "circle", source: "pts", paint: { "circle-radius": 3 } }),
    layer({ type: "circle", source: "pts", paint: { "circle-radius": "big" } }),
    layer({ type: "circle", source: "gone" }),
    layer({ type: "circle" }),
    layer({ type: "line", source: "lines" }), // a vector source needs a source-layer
    layer({ type: "line", source: "lines", "source-layer": "x" }),
    layer({ type: "fill", source: "pic" }), // wrong kind of source
    layer({ type: "raster", source: "pts" }),
    layer({ type: "line", source: "pts", paint: { "line-gradient": ["interpolate", ["linear"], ["line-progress"], 0, "red", 1, "blue"] } }),
    layer({ type: "symbol", source: "pts", layout: { "text-field": "{name}", "text-font": ["A"] } }),
    layer({ type: "symbol", source: "pts", layout: { "text-field": 7, nonsense: 1 } }),
    layer({ type: "background", paint: { "background-color": "nope" } }),
    ["source", "sources.n", { type: "geojson" }, null] as const,
    ["source", "sources.n", { type: "vector", url: 3 }, null] as const,
    ["source", "sources.n", { type: "raster", tiles: ["https://x/{z}/{x}/{y}"], tileSize: 256 }, null] as const,
    ["filter", "layers.a.filter", ["==", ["get", "k"], 1], null] as const,
    ["filter", "layers.a.filter", ["==", ["got", "k"], 1], null] as const,
  ];
  let withErrors = 0;
  for (const [kind, key, value, props] of cases) {
    const a = slow.style._validate(slow.v[kind], key, value, props), b = fast.style._validate(fast.v[kind], key, value, props);
    assert.deepEqual(b, a, JSON.stringify(value));
    if (a.length) withErrors++;
  }
  assert.ok(withErrors >= 9, `the bad ones are still refused (${withErrors})`);
  assert.equal(slow.n.full, cases.length);
  assert.equal(fast.n.full, 0, "no full copy");
  assert.ok(fast.n.sources <= 2 * cases.length, "only the named source is read");
  // a ref layer does need the list of layers, and gets it from MapLibre
  const ref = layer({ ref: "a" });
  assert.deepEqual(fast.style._validate(fast.v.layer, ref[1], ref[2], ref[3]), slow.style._validate(slow.v.layer, ref[1], ref[2], ref[3]));
  assert.equal(fast.n.full, 1);
  // outside validation nothing changed
  assert.deepEqual(fast.style.serialize(), slow.style.serialize());
  assert.equal(Object.prototype.hasOwnProperty.call(fast.style, "serialize"), false);
  undo();
  const before = fast.n.full;
  fast.style._validate(fast.v.layer, "layers.new", { id: "new", type: "circle", source: "pts" }, { arrayIndex: -1 });
  assert.equal(fast.n.full, before + 1, "undone");
});

test("fast validation puts serialize back even when the validator throws", () => {
  const { style } = validatingStyle();
  installFastValidation({ style });
  assert.throws(() => style._validate(() => { throw new Error("x"); }, "k", {}, null), /x/);
  assert.equal((style.serialize() as { name: string }).name, "vt");
  installFastValidation(null)();
  installFastValidation({ style: {} })();
});

test("contract: what the installed validator reads from the style, and that _validate copies it all", () => {
  assert.match(ml("style/style.ts"), /return emitValidationErrors\(this, validate\.call\(validateStyle, extend\(\{\s*key,\s*style: this\.serialize\(\),/);
  const spec = readFileSync(require.resolve("@maplibre/maplibre-gl-style-spec").replace(/dist\/.*$/, "src/validate/validate_layer.ts"), "utf8");
  assert.deepEqual([...new Set([...spec.matchAll(/\bstyle\.(\w+)/g)].map((m) => m[1]))].sort(), ["layers", "sources"]);
});

// ── 5. label visibility ─────────────────────────────────────────────────────

// style._updatePlacement's own order of events (style.ts, pinned below)
function placingStyle(ids: string[]) {
  const calls: string[] = [];
  const next = { changed: new Set<string>(), commit: false };
  class Placement { updateLayerOpacities(layer: { id: string }, _tiles: unknown) { calls.push(layer.id); } }
  const style = {
    placement: undefined as unknown as Placement,
    crossTileSymbolIndex: { addLayer: (l: { id: string }) => next.changed.has(l.id) },
    _updatePlacement() {
      let changed = false;
      for (const id of ids) { const c = this.crossTileSymbolIndex.addLayer({ id }); changed ||= c; }
      if (next.commit) this.placement = new Placement();
      if (next.commit || changed) for (const id of ids) this.placement.updateLayerOpacities({ id }, []);
    },
  };
  const frame = (changed: string[], commit: boolean) => { calls.length = 0; next.changed = new Set(changed); next.commit = commit; style._updatePlacement(); return [...calls]; };
  return { style, frame, Placement };
}

test("labels: a new placement rewrites every layer, a landed tile only its own", () => {
  const { style, frame } = placingStyle(["a", "b", "c"]);
  const f = installLabelUpdateFilter({ style });
  assert.deepEqual(frame(["a"], true), ["a", "b", "c"], "first placement");
  assert.deepEqual(frame(["b"], false), ["b"]);
  assert.deepEqual(frame(["a", "c"], false), ["a", "c"]);
  assert.deepEqual(frame([], false), []);
  assert.deepEqual(frame(["b"], true), ["a", "b", "c"], "a new placement can change any layer's labels");
  assert.deepEqual(frame(["c"], false), ["c"], "and becomes the one later frames are compared with");
  assert.equal(f.stats().skipped, 2 + 1 + 2);
  f.dispose();
  assert.deepEqual(frame(["b"], false), ["a", "b", "c"], "undone");
});

test("labels: a call from outside a placement pass is never skipped, and a style without the internals is left alone", () => {
  const { style, frame, Placement } = placingStyle(["a", "b"]);
  const f = installLabelUpdateFilter({ style });
  frame([], true); frame(["a"], false);
  const before = f.stats().done;
  style.placement.updateLayerOpacities({ id: "b" }, []);
  assert.equal(f.stats().done, before + 1);
  f.dispose();
  assert.equal(Object.getOwnPropertyDescriptor(Placement.prototype, "updateLayerOpacities")?.value.name, "updateLayerOpacities");
  installLabelUpdateFilter({ style: {} }).dispose();
  installLabelUpdateFilter(null).dispose();
});

test("contract: when MapLibre rewrites label visibility, and from what", () => {
  const style = ml("style/style.ts");
  assert.match(style, /const layerBucketsChanged = this\.crossTileSymbolIndex\.addLayer\(styleLayer, layerTiles\[styleLayer\.source\], transform\.center\.lng\);\s*symbolBucketsChanged \|\|= layerBucketsChanged;/);
  assert.match(style, /if \(this\.pauseablePlacement\.isDone\(\)\) \{\s*this\.placement = this\.pauseablePlacement\.commit\(now\(\)\);\s*placementCommitted = true;/);
  assert.match(style, /if \(placementCommitted \|\| symbolBucketsChanged\) \{\s*for \(const layerID of this\._order\) \{[\s\S]{0,160}this\.placement\.updateLayerOpacities\(styleLayer, layerTiles\[styleLayer\.source\]\);/);
  assert.equal(style.match(/updateLayerOpacities\(/g)?.length, 1, "the only caller");
  assert.match(ml("style/pauseable_placement.ts"), /this\.placement = new Placement\(/, "a new object per placement");
  // the values written come from the placement and the layer's own tiles alone
  assert.match(ml("symbol/placement.ts"), /updateLayerOpacities\(styleLayer: StyleLayer, tiles: Tile\[\]\) \{\s*const seenCrossTileIDs = \{\};/);
});

// ── 6. placement pace ───────────────────────────────────────────────────────

test("placementSliceMs: nothing extra while moving, two fifths of a frame at rest, capped", () => {
  assert.equal(placementSliceMs(16, true), 0);
  assert.equal(placementSliceMs(300, true), 0);
  assert.equal(Math.round(placementSliceMs(15, false)), 10);
  assert.equal(Math.round(placementSliceMs(45, false)), 30, "30 of 75");
  assert.equal(placementSliceMs(300, false), 120);
  assert.equal(placementSliceMs(60_000, false), 120, "a sleeping tab");
  assert.equal(placementSliceMs(-5, false), 0);
});

// a round of placement of `parts` 2 ms slices, on frames of `frameMs`
function pacingRig(parts: number, frameMs: number) {
  let clock = 1000, left = parts;
  const n = { slices: 0 };
  class Pauseable { isDone() { return left <= 0; } continuePlacement() { left--; n.slices++; clock += 2; } }
  const style = {
    pauseablePlacement: undefined as unknown as Pauseable,
    _updatePlacement(_t: unknown): boolean { this.pauseablePlacement ??= new Pauseable(); if (!this.pauseablePlacement.isDone()) this.pauseablePlacement.continuePlacement(); return !this.pauseablePlacement.isDone(); },
  };
  const cam = { center: { lng: 0, lat: 0 }, zoom: 4 };
  const frame = (move: boolean) => { if (move) cam.zoom += 0.01; const t = clock; const more = style._updatePlacement(cam); clock = Math.max(clock, t + frameMs); return more; };
  return { style, n, frame, now: () => clock, again: () => { left = parts; } };
}
const framesToDone = (r: ReturnType<typeof pacingRig>, move: boolean) => { let f = 1; while (r.frame(move)) assert.ok(++f < 1000); return f; };

test("pace: at rest long frames finish a round in a few of them; moving frames are left as they were", () => {
  const stock = pacingRig(100, 200);
  assert.equal(framesToDone(stock, true), 100, "today: 100 frames of 200 ms, 20 s");
  const r = pacingRig(100, 200);
  const undo = installPlacementPace({ style: r.style }, r.now);
  framesToDone(r, true); // the first round also learns how long a frame is
  r.again();
  const moving = framesToDone(r, true);
  r.again();
  const still = framesToDone(r, false);
  assert.equal(moving, 100);
  assert.ok(still <= 3, `still ${still}`);
  undo();
  r.again();
  assert.equal(framesToDone(r, true), 100, "undone");
});

test("pace: placement does not feed on itself: long frames that are long because of it don't make it longer", () => {
  // 40 ms of other work, then placement: a frame is their sum
  let clock = 0, left = 400; const slices: number[] = [];
  class Pauseable { isDone() { return left <= 0; } continuePlacement() { left--; clock += 2; } }
  const style = { pauseablePlacement: new Pauseable(), _updatePlacement() { if (!this.pauseablePlacement.isDone()) this.pauseablePlacement.continuePlacement(); return !this.pauseablePlacement.isDone(); } };
  const undo = installPlacementPace({ style }, () => clock), cam = { center: { lng: 0, lat: 0 }, zoom: 4 };
  (style._updatePlacement as (t: unknown) => boolean)(cam);
  for (let i = 0; i < 20 && left > 0; i++) { clock += 40; const t = clock; (style._updatePlacement as (t: unknown) => boolean)(cam); slices.push(clock - t); }
  undo();
  assert.ok(Math.max(...slices) <= 30 && slices[6] >= 20, slices.join(" "));
});

test("pace: once the labels have caught up, a still map drawn for moving satellites gets no longer frames", () => {
  const r = pacingRig(100, 40);
  let changed = false;
  const index = { addLayer: () => changed };
  const style = Object.assign(r.style, { crossTileSymbolIndex: index });
  const undo = installPlacementPace({ style }, r.now);
  framesToDone(r, true); // moving
  for (const round of ["one that began before the stop", "one with this view"]) { r.again(); assert.ok(framesToDone(r, false) < 15, round); }
  for (let i = 0; i < 3; i++) { r.again(); assert.equal(framesToDone(r, false), 100, "2 ms a frame, as MapLibre has it"); }
  changed = true; style.crossTileSymbolIndex.addLayer(); changed = false; // a tile lands
  r.again();
  assert.ok(framesToDone(r, false) < 15, "hurried again");
  undo();
  assert.equal(style.crossTileSymbolIndex.addLayer(), false);
  r.again();
  assert.equal(framesToDone(r, false), 100);
});

test("pace: the time between two rests is not taken for a frame", () => {
  const r = pacingRig(1, 5000); // done in one slice, then 5 s of nothing, over and over
  installPlacementPace({ style: r.style }, r.now);
  for (let i = 0; i < 20; i++) { r.again(); r.frame(false); }
  const before = r.n.slices;
  r.again();
  r.frame(false);
  assert.equal(r.n.slices, before + 1);
  installPlacementPace(null)();
  installPlacementPace({ style: {} })();
});

test("contract: a paused round resumes where it stopped, so it may be resumed in the same frame", () => {
  const p = ml("style/pauseable_placement.ts");
  assert.match(p, /return this\._forceFullPlacement \? false : \(now\(\) - startTime\) > 2;/);
  assert.match(p, /this\._inProgressLayer \|\|= new LayerPlacement\(layer\);/);
  assert.match(p, /while \(this\._currentPlacementIndex >= 0\) \{/);
  assert.match(ml("ui/map.ts"), /if \(somethingDirty \|\| this\._repaint\) \{\s*this\.triggerRepaint\(\);/);
});

// ── the page ────────────────────────────────────────────────────────────────

test("datamap uses all seven, in the order they need", () => {
  const at = (s: string) => { const i = datamap.indexOf(s); assert.ok(i > 0, s); return i; };
  const created = at("new maplibregl.Map({");
  assert.ok(at("maplibregl.setWorkerCount?.(") < created, "the worker count is read when the map is created");
  assert.ok(at("installFastValidation(map)") > created);
  assert.ok(at("installLabelUpdateFilter(map)") > created);
  assert.ok(at("installPlacementPace(map, undefined, { movingMs") > created);
  assert.ok(at("installFastTileZoom(map") > created);
  assert.ok(at("installSourceUpdateBudget(map") > created);
  assert.match(datamap, /endFirstPaintPlacement\(map\);\s*setMapSettled\(true\);\s*\}, 4000\);/, "ended before the settled layers mount");
});
