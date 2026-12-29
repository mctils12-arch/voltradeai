// settledTiles.test.ts — two maps on MapLibre's own tile manager, one with the shortcut, flown the same way.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { installSettledTiles } from "./settledTiles.ts";
import { installDateLine } from "./dateLine.ts";
import { installViewOnce } from "./viewOnce.ts";
import { installWideTiles } from "./wideTiles.ts";
import { createFastTileZoom, installSourceUpdateBudget } from "./manyLayers.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const dir = mkdtempSync(join(tmpdir(), "settled-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want = { TileManager: "tile/tile_manager.ts", MercatorTransform: "geo/projection/mercator_transform.ts", GlobeTransform: "geo/projection/globe_transform.ts", LngLat: "geo/lng_lat.ts", "setNow, restoreNow": "util/time_control.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error",
  define: { self: "globalThis", window: "globalThis" }, tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)}); globalThis.document ??= { createElement: () => ({ style: {}, getContext: () => null }), documentElement: { style: {} } }; for (const k of ["ImageData", "Image", "HTMLImageElement", "HTMLVideoElement", "HTMLCanvasElement", "Worker"]) globalThis[k] ??= class {};` },
});
const M = await import(join(dir, "ml.mjs"));
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
const stockUpdate = M.TileManager.prototype.update;
const zoomFn = createFastTileZoom();

/** the ways a source can be cut; the last two are the photo and a source with bounds */
const CUTS: Any[] = [{ maxzoom: 14 }, { maxzoom: 14 }, { maxzoom: 14 }, { maxzoom: 10 }, { maxzoom: 14, minzoom: 6 }, { maxzoom: 14, type: "vector" }, { maxzoom: 14, tileSize: 256 },
  { maxzoom: 18, type: "raster", tileSize: 256, reparseOverscaled: false }, { maxzoom: 14, hasTile: (id: Any) => id.canonical.x % 2 === 0 }];

function scene(ours: boolean, o: { globe?: boolean; ground?: boolean; size?: number[]; extra?: (m: Any) => void } = {}) {
  const O = { minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 85, renderWorldCopies: true };
  const t = o.globe ? new M.GlobeTransform(O) : new M.MercatorTransform(O);
  installDateLine({ transform: t }); // or a globe tilted at the 180° line asks for thousands of tiles
  t.resize(...(o.size ?? [1280, 585]));
  const log: string[] = [], asked: Any[] = [], tileManagers: Record<string, Any> = {}, heard: Record<string, (() => void)[]> = {};
  let looks = 0, terrain: Any = null;
  const map: Any = { transform: t, terrain: null, _fadeDuration: 300, cancelPendingTileRequestsWhileZooming: true, painter: null, _update() {}, isMoving: () => false, on: (e: string, f: () => void) => (heard[e] ??= []).push(f), off() {},
    style: { tileManagers, _updateSources(this: Any, tr: Any) { for (const id in this.tileManagers) this.tileManagers[id].update(tr, map.terrain); } } };
  if (o.ground) terrain = map.terrain = { getMinMaxElevation: ({ canonical: c }: Any) => { looks++; const e = ((c.x * 7 + c.y * 13 + c.z) % 11) * 90; return { minElevation: e, maxElevation: e + 200 }; } };
  const add = (id: string, cut: Any) => {
    const tm = new M.TileManager(id, { type: "raster", tiles: ["x"], tileSize: 512 }, {});
    tm._source = { type: "geojson", tileSize: 512, minzoom: 0, reparseOverscaled: true, calculateTileZoom: zoomFn, loaded: () => true, fire: (e: Any) => log.push(`${id} ${e.type}`), ...cut,
      abortTile(x: Any) { x.aborted = true; log.push(`${id} abort ${x.tileID.key}`); }, unloadTile: (x: Any) => { log.push(`${id} unload ${x.tileID.key}`); },
      loadTile: (tile: Any) => { log.push(`${id} ask ${tile.tileID.key}`); return new Promise<void>((ok) => asked.push({ id, tile, ok })); } };
    tm._sourceLoaded = true; tm.used = true; tm._maxTileCacheSize = 40; tm._maxTileCacheZoomLevels = 5; tm.map = map;
    tileManagers[id] = tm;
  };
  o.extra?.(map);
  const x = ours ? installSettledTiles(map) : null;
  return { t, map, log, asked, add, tileManagers, x, looks: () => looks, terrain, heard,
    frame: () => map.style._updateSources(t),
    /** what each source holds, drawn or not, and what waits in its cache */
    holds: () => Object.fromEntries(Object.entries(tileManagers).map(([id, tm]) => [id, Object.values<Any>(tm._inViewTiles._tiles).map((q) => `${q.tileID.key} ${q.tileID.wrap} ${q.state} ${q.uses} ${q.symbolFadeHoldUntil}`).sort().join("|") + " / " + tm._outOfViewCache.order?.join(",") + " / " + tm._outOfViewCache.max])) };
}
/** the first thing that differs, not a listing of everything */
const same = (got: Any, exp: Any, what = "") => { for (const k of new Set([...Object.keys(exp), ...Object.keys(got)])) if (got[k] !== exp[k]) assert.fail(`${what} ${k}: ${String(got[k]).slice(0, 300)} for ${String(exp[k]).slice(0, 300)}`); };
const turn = () => new Promise((r) => setImmediate(r));
function rnd(seed: number) { return () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32; }; }

/** the same flight on both: turns, tilts, zooms, jumps over the date line, tiles landing late or failing, a layer switched off and on, new data */
async function fly(a: Any, b: Any, seed: number, steps: number, check = (i: number) => { same(b.holds(), a.holds(), `step ${i}`); }) {
  const r = rnd(seed); let clock = 1000, lng = -80.84, lat = 35.23, z = 11, p = 50, turnBy = 0;
  try {
    for (let i = 0; i < steps; i++) {
      const w = r(); clock += w < 0.1 ? 500 : 16; M.setNow(clock);
      if (w < 0.02) lng = r() < 0.5 ? 179.99 : -80.84; else if (w < 0.85) { lng += r() * 0.002; if (lng > 180) lng -= 360; } else if (w < 0.93) z = Math.min(16, Math.max(2, z + (r() - 0.5) * 2)); else if (w < 0.96) p = r() * 75; else turnBy += r();
      for (const s of [a, b]) { s.t.setZoom(z); s.t.setCenter(new M.LngLat(lng, lat)); s.t.setPitch(p); s.t.setBearing(turnBy); s.t.setTransitionState?.(z < 12 ? 1 : 0, 0); }
      const land = r(), fail = r(), sym = r(), which = r(), what = r();
      for (const s of [a, b]) {
        if (land < 0.6) { for (const q of s.asked.splice(0, Math.ceil(s.asked.length * 0.9))) { if (!q.tile.aborted) { q.tile.state = fail < 0.01 ? "errored" : "loaded"; q.tile.hasSymbolBuckets = sym < 0.5; } q.ok(); } await turn(); }
        const ids = Object.keys(s.tileManagers), tm = s.tileManagers[ids[Math.floor(which * ids.length)]];
        if (what > 0.98) for (const x of Object.values<Any>(s.tileManagers)) x.used = true; // all on again
        if (what < 0.02) tm.used = !tm.used; else if (what < 0.035) tm.clearTiles(); else if (what < 0.06) for (const q of Object.values<Any>(tm._inViewTiles._tiles)) if (q.state === "loaded") q.state = "reloading";
        s.frame();
      }
      check(i);
    }
  } finally { M.restoreNow(); }
}

for (const [name, o] of Object.entries({ flat: {}, globe: { globe: true }, "3D ground": { ground: true }, "globe with 3D ground, a phone": { globe: true, ground: true, size: [412, 780] } }))
  test(`${name}: every source holds, asks for, keeps and lets go of the same tiles, in the same order`, async () => {
    const a = scene(false, o), b = scene(true, o);
    [...CUTS, ...CUTS].forEach((c, i) => { a.add(`s${i}`, c); b.add(`s${i}`, c); });
    await fly(a, b, 7, 700);
    same(b.log, a.log);
    const s = b.x!.stats();
    assert.ok(s.skipped > 1000 && s.waited > 100 && s.walked > 1000, `${s.skipped} skipped, ${s.waited} still waiting, ${s.walked} not`);
    b.x!.undo();
    assert.equal(M.TileManager.prototype.update, stockUpdate);
  });

test("with the wide tiles, the time budget and the shared view around it: the same as without the shortcut", async () => {
  let now = 0;
  const extra = (m: Any) => { installSourceUpdateBudget(m, { budgetMs: 1e9 }); installViewOnce(m); };
  const a = scene(false, { ground: true, extra }), b = scene(true, { ground: true, extra });
  [...CUTS, ...CUTS].forEach((c, i) => { a.add(`s${i}`, c); b.add(`s${i}`, c); });
  for (const s of [a, b]) { installWideTiles(s.map, { now: () => now, later: () => 0 }); const f = s.frame; s.frame = () => { now += 8; s.map._update(); s.heard.zoom.forEach((g: () => void) => g()); f(); }; }
  await fly(a, b, 21, 500);
  same(b.log, a.log);
  assert.ok(b.x!.stats().skipped > 500);
  b.x!.undo();
});

test("sources cut the same way share one walk of the tile tree", async () => {
  const s = scene(true, { ground: true });
  for (let i = 0; i < 50; i++) s.add(`s${i}`, { maxzoom: 14 });
  s.t.setZoom(12.3); s.t.setCenter(new M.LngLat(-80.84, 35.23)); s.t.setPitch(65);
  s.frame(); for (const q of s.asked.splice(0)) { q.tile.state = "loaded"; q.ok(); } await turn();
  const from = s.looks(); s.t.setBearing(0.01); s.frame();
  const all = s.looks() - from, x = s.x!.stats();
  assert.equal(x.skipped, 49);
  assert.ok(all > 0 && all < from / 40, `${from} looks at the ground, then ${all}`);
  s.x!.undo();
});

test("sources cut another way are not taken for each other, though they hold the same tiles just now", async () => {
  // each pair wants the same at the first zoom, and something else a hair further
  const pairs: [Any, Any, number, number][] = [[{ maxzoom: 10 }, { maxzoom: 14 }, 10.99, 11.01], [{ maxzoom: 10, tileSize: 256 }, { maxzoom: 10 }, 10.01, 9.99], [{ maxzoom: 14, calculateTileZoom: () => 10 }, { maxzoom: 14 }, 10.99, 11.01]].map(([p, q, u, v]: Any) => [{ ...p, reparseOverscaled: false }, { ...q, reparseOverscaled: false }, u, v] as [Any, Any, number, number]);
  for (const [one, two, z0, z1] of pairs) {
    const a = scene(false, { size: [300, 200] }), b = scene(true, { size: [300, 200] });
    for (const s of [a, b]) {
      s.add("one", one); s.add("two", two); s.t.setCenter(new M.LngLat(-80.84, 35.23));
      for (const z of [z0, z0, z1]) { s.t.setZoom(z); s.frame(); for (const q of s.asked.splice(0)) { q.tile.state = "loaded"; q.ok(); } await turn(); }
    }
    same(b.holds(), a.holds()); b.x!.undo();
  }
});

test("passed over all the way round the world and through a new window size, a source still knows both", async () => {
  const a = scene(false, { globe: true, size: [300, 200] }), b = scene(true, { globe: true, size: [300, 200] });
  for (const s of [a, b]) {
    s.add("one", { maxzoom: 14 }); s.add("two", { maxzoom: 14 }); s.t.setZoom(0.4); s.t.setTransitionState(1, 0);
    // eastward to 170, and back across the line the short way
    for (const lng of [-170, -170, -170, -100, 0, 100, 170, -170, 170]) { s.t.setCenter(new M.LngLat(lng, 0)); s.frame(); for (const q of s.asked.splice(0)) { q.tile.state = "loaded"; q.ok(); } await turn(); }
    s.t.resize(1600, 900, false); s.t.setZoom(0.4); s.t.setCenter(new M.LngLat(170, 0)); s.frame(); s.t.resize(2300, 900, false); s.frame();
    assert.equal(s.tileManagers.two._prevLng, 170);
  }
  same(b.holds(), a.holds());
  assert.ok(b.x!.stats().skipped > 2); b.x!.undo();
});

test("a source that waits for tiles is left alone until one comes, goes, fails, or a wider one is ready to stand in", async () => {
  const s = scene(true, { size: [300, 200] }), one = { maxzoom: 14 };
  s.add("a", one); s.add("b", one); s.t.setZoom(11.4); s.t.setCenter(new M.LngLat(-80.84, 35.23));
  const b = s.tileManagers.b, waited = () => { const n = s.x!.stats().waited; s.frame(); return s.x!.stats().waited - n; };
  s.frame(); s.frame();
  assert.equal(waited(), 1, "the first of its kind does the walk, the other waits");
  assert.equal(waited(), 1);
  const mine = s.asked.filter((q: Any) => q.id === "b");
  assert.ok(mine.length > 1);
  mine[0].tile.state = "loaded"; mine[0].ok(); await turn();
  assert.equal(waited(), 0, "one came"); assert.equal(waited(), 1);
  mine[1].tile.state = "errored"; mine[1].ok(); await turn();
  assert.equal(waited(), 0, "one failed: MapLibre asks for the wider one"); s.frame();
  b._outOfViewCache.add(mine[0].tile.tileID.scaledTo(6), { tileID: mine[0].tile.tileID.scaledTo(6), hasData: () => true, state: "loaded" });
  assert.equal(waited(), 0, "a wider one is ready"); assert.equal(waited(), 1);
  s.t.setZoom(11.6); assert.equal(waited(), 0, "nearer the next level, rounded"); assert.equal(waited(), 1);
  b._source = { ...b._source }; assert.equal(waited(), 0, "another source under the same name"); assert.equal(waited(), 1);
  b._source.hasTile = () => true; assert.equal(waited(), 0, "it says something else of which tiles it has");
  s.x!.undo();
});

test("a map without the parts it needs stays as it is", () => {
  for (const m of [null, {}, { style: {} }]) { const x = installSettledTiles(m); x.undo(); assert.equal(x.stats().skipped, 0); }
  let n = 0; class Other { update() { n++; } }
  const style: Any = { tileManagers: { a: new Other() }, _updateSources() { this.tileManagers.a.update(); } }, was = style._updateSources;
  const x = installSettledTiles({ style }); style._updateSources({}); x.undo();
  assert.equal(n, 1); assert.equal(style._updateSources, was);
});
