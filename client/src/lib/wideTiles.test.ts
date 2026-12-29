// wideTiles.test.ts — MapLibre's own tile manager, camera and cache, with a source whose answers this test gives.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { createPace, installWideTiles, wideLevels } from "./wideTiles.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const dir = mkdtempSync(join(tmpdir(), "widetiles-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want = { TileManager: "tile/tile_manager.ts", MercatorTransform: "geo/projection/mercator_transform.ts", LngLat: "geo/lng_lat.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error",
  define: { self: "globalThis", window: "globalThis" },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)}); globalThis.document ??= { createElement: () => ({ style: {}, getContext: () => null }), documentElement: { style: {} } }; for (const k of ["ImageData", "Image", "HTMLImageElement", "HTMLVideoElement", "HTMLCanvasElement", "Worker"]) globalThis[k] ??= class {};` },
});
const M = await import(join(dir, "ml.mjs"));
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
const turn = () => new Promise((r) => setImmediate(r));

/** a map with `n` layers over Charlotte, a clock, and answers on demand */
function scene(type = "geojson", n = 1, size: [number, number] = [1280, 585]) {
  let clock = 100_000;
  const asked: Any[] = [], unloaded: Any[] = [], timers: { at: number; f: () => void }[] = [], heard: Record<string, Set<() => void>> = {}, events: string[] = [];
  const t = new M.MercatorTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 85, renderWorldCopies: false });
  t.resize(...size); t.setZoom(14.5); t.setCenter(new M.LngLat(-80.84, 35.23)); t.setPitch(0);
  const managers: Record<string, Any> = {};
  for (let i = 0; i < n; i++) {
    const tm = new M.TileManager(`s${i}`, { type: "raster", tiles: ["x"], tileSize: 512 }, {});
    tm._source = { type, tileSize: 512, minzoom: 0, maxzoom: 18, reparseOverscaled: true, loaded: () => true, fire: (e: Any) => events.push(e.type), abortTile(x: Any) { x.aborted = true; }, unloadTile: (x: Any) => unloaded.push(x),
      loadTile: (tile: Any) => new Promise<void>((ok) => asked.push({ tm, tile, ok: () => { if (!tile.aborted) tile.state = "loaded"; ok(); } })) };
    tm._sourceLoaded = true; tm.used = true; tm._maxTileCacheSize = 500; tm._maxTileCacheZoomLevels = 8;
    managers[`s${i}`] = tm;
  }
  const map: Any = { transform: t, moving: false, updates: 0, _update() { this.updates++; draw(); }, isMoving() { return this.moving; }, cancelPendingTileRequestsWhileZooming: true, painter: null,
    style: { tileManagers: managers }, on: (e: string, f: () => void) => (heard[e] ??= new Set()).add(f), off: (e: string, f: () => void) => heard[e]?.delete(f) };
  const draw = () => { for (const tm of Object.values(managers)) { tm.map = map; tm.update(t); } };
  const say = (e: string) => heard[e]?.forEach((f) => f());
  const wait = async (ms: number) => { const to = clock + ms; for (;;) { await turn(); const x = timers.filter((q) => q.at <= to).sort((a, b) => a.at - b.at)[0]; if (!x) break; timers.splice(timers.indexOf(x), 1); clock = Math.max(clock, x.at); x.f(); } clock = to; };
  const answer = async () => { for (const a of asked.splice(0)) a.ok(); await turn(); };
  const all = async (ms = 0) => { for (let i = 0; i < 400; i++) { await answer(); await wait(i ? 0 : ms); if (!asked.length) break; } };
  /** zoom to `to` in `ms`, a frame every 40 ms, nothing answered on the way */
  const zoom = async (to: number, ms: number) => {
    const from = t.zoom, k = Math.max(1, Math.round(ms / 40)); let counted = 0;
    map.moving = true; say("movestart");
    for (let i = 1; i <= k; i++) { clock += 40; t.setZoom(from + ((to - from) * i) / k); say("zoom"); const b = asked.length; draw(); counted += asked.length - b; }
    map.moving = false; say("moveend");
    return counted;
  };
  const holes = (id = "s0") => {
    const tm = managers[id], ids = tm.getRenderableIds().map((k: string) => tm.getTileByID(k).tileID.canonical); let out = 0;
    for (let i = 0; i < 16; i++) for (let j = 0; j < 9; j++) { const p = t.screenPointToMercatorCoordinate({ x: (i + 0.5) / 16 * t.width, y: (j + 0.5) / 9 * t.height }); if (!ids.some((c: Any) => Math.floor(p.x * 2 ** c.z) === c.x && Math.floor(p.y * 2 ** c.z) === c.y)) out++; }
    return out;
  };
  return { map, t, managers, asked, unloaded, events, draw, say, wait, all, answer, zoom, holes, opts: { now: () => clock, later: (f: () => void, ms: number) => { timers.push({ at: clock + ms, f }); }, spare: (f: () => void) => { timers.push({ at: clock, f }); } } };
}

test("the levels kept, and how fast the zoom goes", () => {
  assert.deepEqual([15, 14, 9, 6, 3].map((z) => wideLevels(z, 0)), [[5, 10], [4, 9], [4], [1], []]);
  assert.deepEqual(wideLevels(14, 8), [9]);
  const p = createPace();
  for (let i = 0; i < 5; i++) p.see(14 - i * 0.4, i * 40);
  assert.equal(Math.round(p.at(170)), 10);
  assert.equal(p.at(300), 0, "it has stopped");
  p.see(3, 5000);
  assert.equal(p.at(5000), 0, "one jump is no speed");
});

test("a fast zoom out: holes and thousands of requests as MapLibre has it; none with the wide tiles ready", async () => {
  for (const ours of [false, true]) {
    const s = scene("geojson", 3), x = ours ? installWideTiles(s.map, s.opts) : null;
    s.draw(); await s.all();
    await s.wait(1600); await s.all();
    const shown = Object.keys(s.managers.s0._inViewTiles._tiles).length;
    const onTheWay = await s.zoom(5, 900);
    if (!ours) { assert.ok(s.holes() > 100, `stock: ${s.holes()} of 144 points empty`); assert.ok(onTheWay > 150, `stock asks for ${onTheWay}`); continue; }
    assert.equal(s.holes(), 0, "everything is covered at once");
    assert.ok(onTheWay <= 30, `${onTheWay} asked for on the way`);
    assert.ok(shown <= 12);
    await s.wait(200); await s.all();
    s.draw();
    assert.deepEqual(new Set(Object.values<Any>(s.managers.s0._inViewTiles._tiles).filter((q) => q.hasData()).map((q) => q.tileID.canonical.z)).has(5), true, "and the right tiles are there after it");
    x!.undo();
    assert.equal(Object.hasOwn(s.managers.s0, "_updateRetainedTiles"), false);
    assert.equal(Object.hasOwn(s.managers.s0._outOfViewCache, "reset"), false);
  }
});

test("the tiles on the way are asked for when the zoom has slowed, also when no frame follows", async () => {
  const s = scene(); installWideTiles(s.map, { ...s.opts, most: 0 });
  s.draw(); await s.all();
  await s.zoom(8, 500);
  assert.equal(s.asked.filter((a) => a.tile.tileID.canonical.z === 8).length, 0);
  await s.wait(300);
  assert.ok(s.asked.some((a) => a.tile.tileID.canonical.z === 8));
  // a slow zoom is as it was
  await s.all(); await s.wait(400);
  assert.ok(await s.zoom(6, 1600) > 0);
});

test("preparing them moves nothing: no events, no tiles in the view, two at a time and only with time to spare, stopped by a movement", async () => {
  const s = scene("vector", 2); const x = installWideTiles(s.map, s.opts);
  s.draw(); await s.all(); const view = Object.keys(s.managers.s0._inViewTiles._tiles).sort(), n = s.events.length, updates = s.map.updates;
  await s.wait(1600);
  assert.equal(s.asked.length, 2);
  assert.deepEqual(new Set(s.asked.map((a) => a.tile.tileID.canonical.z)), new Set([4]), "the widest first");
  await s.answer(); await s.wait(0);
  assert.equal(s.asked.length, 2, "the next two");
  s.map.moving = true; s.say("movestart");
  await s.all();
  assert.ok(x.stats().kept <= 4);
  assert.deepEqual(Object.keys(s.managers.s0._inViewTiles._tiles).sort(), view);
  assert.deepEqual([s.events.length, s.map.updates], [n, updates]);
});

test("a live layer is left alone, and new data throws away what was prepared", async () => {
  const s = scene("geojson", 2); installWideTiles(s.map, s.opts);
  s.draw(); await s.all();
  s.managers.s1.reload(true); s.managers.s1.reload(true); await s.all();
  await s.wait(1600);
  assert.deepEqual(new Set(s.asked.map((a) => a.tm.id)), new Set(["s0"]));
  const going = s.asked.map((a) => a.tile);
  s.managers.s0.reload(true); // the first is the data it came with, the second is news
  s.managers.s0.reload(true);
  assert.ok(going.every((t) => t.aborted && s.unloaded.includes(t)));
  await s.all();
  assert.equal(s.managers.s0._outOfViewCache.order.length, 0);
  await s.wait(61_000); await s.all(); await s.wait(61_000); await s.all();
  assert.ok(s.managers.s0._outOfViewCache.order.length > 6 && s.managers.s1._outOfViewCache.order.length > 6, "without news for a minute or two it is a still one");
});

test("a phone keeps few, and a source that isn't one of these stays as it was", async () => {
  const s = scene("geojson", 1, [360, 700]); s.managers.photo = { _source: { type: "raster" } }; s.managers.s0.map = s.map;
  const x = installWideTiles(s.map, s.opts);
  assert.equal(x.stats().sources, 1);
  s.managers.photo.update = () => undefined;
  s.draw(); await s.all(); await s.wait(1600); await s.all();
  assert.ok(x.stats().kept >= 4 && x.stats().kept <= 14, String(x.stats().kept));
  assert.equal(installWideTiles(null).stats().sources, 0);
});

test("the page switches it on", () => {
  const page = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../pages/datamap.tsx"), "utf8");
  assert.match(page, /installWideTiles\(map\);/);
});
