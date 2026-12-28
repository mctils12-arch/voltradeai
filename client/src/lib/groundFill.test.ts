// groundFill.test.ts — MapLibre's own tile manager and camera, with a photo source whose answers this test gives.
// Run: npx tsx --test client/src/lib/groundFill.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { anchorLevels, anchorsFor, AHEAD_MS, ASK_AGAIN_MS, askAgain, createHeading, fewerFarTiles, fillCoarseFirst, installGroundFill, tilesAbove, type PhotoManagerLike } from "./groundFill.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const datamap = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../pages/datamap.tsx"), "utf8");

// One bundle, so that every class is there once. The vector tile decoder is not needed.
const dir = mkdtempSync(join(tmpdir(), "groundfill-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want = { TileManager: "tile/tile_manager.ts", OverscaledTileID: "tile/tile_id.ts", MercatorTransform: "geo/projection/mercator_transform.ts", LngLat: "geo/lng_lat.ts", coveringTiles: "geo/projection/covering_tiles.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error",
  define: { self: "globalThis", window: "globalThis" },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)}); globalThis.document ??= { createElement: () => ({ style: {}, getContext: () => null }), documentElement: { style: {} } }; for (const k of ["ImageData", "Image", "HTMLImageElement", "HTMLVideoElement", "HTMLCanvasElement", "Worker"]) globalThis[k] ??= class {};` },
});
const M = await import(join(dir, "ml.mjs"));

interface Asked { tile: { tileID: { canonical: { z: number; x: number; y: number }; key: string }; state: string; aborted?: boolean }; ok(): void }
function photo() {
  const asked: Asked[] = [];
  const tm = new M.TileManager("imagery", { type: "raster", tiles: ["x"], tileSize: 256 }, {});
  tm._source = { type: "raster", tileSize: 256, minzoom: 0, maxzoom: 22, roundZoom: true, loaded: () => true, fire() {}, abortTile() {}, unloadTile() {},
    loadTile: (tile: Asked["tile"]) => new Promise<void>((ok) => asked.push({ tile, ok })) };
  tm._sourceLoaded = true; tm.used = true; tm._maxTileCacheSize = 500; tm._maxTileCacheZoomLevels = 5;
  tm.map = { cancelPendingTileRequestsWhileZooming: true, painter: null };
  const answer = async (which: (a: Asked) => boolean) => {
    for (const a of asked.filter(which)) if (!a.tile.aborted) a.tile.state = "loaded";
    for (const a of asked.filter(which)) a.ok();
    await new Promise((r) => setImmediate(r));
  };
  return { tm, asked, answer };
}
function view(lng = -80.2, lat = 34.7, zoom = 13, pitch = 60, w = 2560, h = 1200) {
  const t = new M.MercatorTransform({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 85, renderWorldCopies: false });
  t.resize(w, h); t.setZoom(zoom); t.setCenter(new M.LngLat(lng, lat)); t.setPitch(pitch); t.setBearing(20);
  return t;
}
const ground = { getMinMaxElevation: () => ({ minElevation: 0, maxElevation: 200 }) };
const tiles = (t: unknown, terrain: unknown = ground) => M.coveringTiles(t, { tileSize: 256, minzoom: 0, maxzoom: 22, roundZoom: true, terrain });
/** the level drawn at points all over the screen; -1 is a hole */
function drawn(tm: { getRenderableIds(): string[]; getTileByID(k: string): Asked["tile"] }, t: { width: number; height: number; screenPointToMercatorCoordinate(p: object): { x: number; y: number } }) {
  const ids = tm.getRenderableIds().map((k) => tm.getTileByID(k).tileID.canonical);
  const out: number[] = [];
  for (let i = 0; i < 16; i++) for (let j = 0; j < 9; j++) {
    const p = t.screenPointToMercatorCoordinate({ x: (i + 0.5) / 16 * t.width, y: (j + 0.5) / 9 * t.height });
    out.push(Math.max(-1, ...ids.filter((c) => Math.floor(p.x * 2 ** c.z) === c.x && Math.floor(p.y * 2 ** c.z) === c.y).map((c) => c.z)));
  }
  return out;
}

test("the coarser levels: two to four up, down to level 9, never fewer than two", () => {
  assert.deepEqual([3, 8, 11, 13, 14, 16, 17, 19].map((z) => anchorLevels(z, 0)), [[0], [3, 6], [6, 9], [6, 9], [9, 12], [9, 12], [9, 12, 15], [9, 12, 15]]);
  assert.deepEqual(anchorLevels(14, 10), [12]);
});

test("coarse ground is asked for first, reaches past the view, and is a small part of the load", () => {
  for (const [w, h, most] of [[2560, 1200, 1.25], [412, 780, 1.5]]) {
    const t = view(-80.2, 34.7, 13, 60, w, h), ideal = tiles(t);
    const coarse = anchorsFor(ideal, 0);
    assert.ok(coarse.length + ideal.length <= most * ideal.length + 1, `${ideal.length} tiles, ${coarse.length} coarse at ${w}`);
    const { tm, asked } = photo();
    fillCoarseFirst(tm);
    tm.update(t, ground);
    assert.deepEqual(asked.slice(0, coarse.length).map((a) => a.tile.tileID.key), coarse.map((c) => c.key));
    assert.equal(new Set(asked.map((a) => a.tile.tileID.key)).size, asked.length, "nothing is asked for twice");
  }
});

test("new ground: MapLibre alone leaves a hole, with the coarse ground there is none", async () => {
  const run = async (fill: boolean) => {
    const { tm, answer } = photo();
    if (fill) fillCoarseFirst(tm);
    let t = view();
    tm.update(t, ground); await answer(() => true); tm.update(t, ground);
    const before = drawn(tm, t);
    t = view(-80.2 + 0.05); // 580 px on: nothing new has arrived
    tm.update(t, ground);
    return { before, after: drawn(tm, t) };
  };
  const stock = await run(false), ours = await run(true);
  assert.ok(stock.after.includes(-1), "the hole this file is about");
  assert.deepEqual(ours.before, stock.before, "the settled picture is made of the same tiles");
  assert.ok(!ours.after.includes(-1));
});

test("a coarse tile is drawn only while something under it is missing, and comes back out of the cache", async () => {
  const { tm, answer } = photo();
  fillCoarseFirst(tm);
  const t = view();
  tm.update(t, ground);
  const coarse = new Set(anchorsFor(tiles(t), 0).map((c) => c.key));
  await answer((a) => coarse.has(a.tile.tileID.key));
  tm.update(t, ground);
  assert.ok(!drawn(tm, t).includes(-1), "covered after the first answers");
  await answer(() => true);
  tm.update(t, ground);
  assert.deepEqual(tm.getRenderableIds().filter((k: string) => coarse.has(k)), [], "all sharp: none of them is drawn");
  // far away and back: whatever is in the cache is used at once
  tm.update(view(10, 50), ground); tm.update(t, ground);
  assert.ok(!drawn(tm, t).includes(-1));
});

test("a coarser tile that has faded out for one child still stands in for the next", async () => {
  const { tm, asked, answer } = photo();
  fillCoarseFirst(tm);
  const t = view();
  tm.update(t, ground);
  const coarse = new Set(anchorsFor(tiles(t), 0).map((c) => c.key));
  await answer((a) => coarse.has(a.tile.tileID.key));
  for (const a of asked) if (coarse.has(a.tile.tileID.key)) Object.assign(a.tile, { fadeEndTime: 1, fadeOpacity: 0 });
  tm.update(t, ground);
  assert.ok(!drawn(tm, t).includes(-1));
});

test("whole(): true once every wanted tile over a ground tile is there, or will never be", async () => {
  const { tm, asked, answer } = photo();
  const fill = fillCoarseFirst(tm)!;
  const t = view(), ideal = tiles(t), one = ideal[0], at = one.scaledTo(one.canonical.z - 1);
  tm.update(t, ground);
  assert.equal(fill.whole(at), false);
  const under = (a: Asked) => (a.tile.tileID as unknown as { isChildOf(o: unknown): boolean }).isChildOf(at);
  await answer((a) => under(a) && a.tile.tileID.key !== one.key);
  assert.equal(fill.whole(at), false);
  asked.find((a) => a.tile.tileID.key === one.key)!.tile.state = "errored";
  assert.equal(fill.whole(at), true, "a tile Esri does not have is not waited for");
});

test("tilted without terrain: far ground takes larger tiles", () => {
  const load = (patch: boolean, pitch: number) => { const { tm, asked } = photo(); if (patch) fewerFarTiles(tm); tm.update(view(-80.2, 34.7, 13, pitch)); return asked.map((a) => a.tile.tileID); };
  assert.deepEqual(load(true, 20).map((i) => i.key), load(false, 20).map((i) => i.key), "nearly from above: as before");
  const was = load(false, 55), now = load(true, 55);
  assert.ok(now.length < 0.72 * was.length, `${was.length} to ${now.length}`);
  assert.ok(load(true, 60).length < 0.5 * load(false, 60).length);
  assert.ok(Math.max(...now.map((i) => i.canonical.z)) >= Math.max(...was.map((i) => i.canonical.z)), "the foreground is as sharp or sharper");
  const phone = (patch: boolean) => { const { tm, asked } = photo(); if (patch) fewerFarTiles(tm); tm.update(view(-80.2, 34.7, 13, 60, 412, 860)); return asked.map((a) => a.tile.tileID.key); };
  assert.deepEqual(phone(true), phone(false), "a phone's view keeps its full distance");
  const { tm, asked } = photo(); tm._source.calculateTileZoom = undefined; fewerFarTiles(tm); tm.update(view(), ground);
  assert.deepEqual(asked.map((a) => a.tile.tileID.key).sort(), tiles(view()).map((i: { key: string }) => i.key).sort(), "over terrain MapLibre's own choice stands");
  assert.equal(tm._source.calculateTileZoom, undefined);
});

test("while the camera moves, the ground it reaches next is asked for after the ground in view, and not drawn", async () => {
  const { tm, asked, answer } = photo();
  let ms = 0;
  fillCoarseFirst(tm, () => ms);
  const lngAt = (t: number) => -80.2 + t * 4e-5; // 3.6 km a second
  tm.update(view(lngAt(0)), ground); await answer(() => true);
  tm.update(view(lngAt(0)), ground);
  const still = asked.length;
  for (ms = 50; ms <= 1000; ms += 50) { tm.update(view(lngAt(ms)), ground); await answer(() => true); }
  ms = 1000;
  const have = new Set(asked.map((a) => a.tile.tileID.key)), later = tiles(view(lngAt(ms + 0.8 * AHEAD_MS))) as { key: string; canonical: { z: number } }[];
  const near = later.filter((i) => i.canonical.z >= 13);
  assert.ok(near.filter((i) => have.has(i.key)).length > 0.9 * near.length, "the ground of 1.2 s later is there");
  assert.ok(asked.length > still);
  const drawnNow = new Set(tm.getRenderableIds()), now = new Set(tiles(view(lngAt(ms))).map((i: { key: string }) => i.key));
  assert.ok([...drawnNow].every((k) => now.has(k as string)), "only the view itself is drawn");
  let n = asked.length;
  for (ms = 1100; ms <= 1600; ms += 100) tm.update(view(lngAt(1000)), ground);
  assert.ok(asked.length < n + 5); n = asked.length;
  for (; ms <= 2500; ms += 100) tm.update(view(lngAt(1000)), ground);
  assert.equal(asked.length, n, "nothing more once it rests");
});

test("a fast zoom out: MapLibre alone shows holes all the way up, the ground above leaves none", async () => {
  const run = async (fill: boolean) => {
    const { tm, asked, answer } = photo();
    if (fill) fillCoarseFirst(tm);
    const at = (z: number) => view(-80.2, 34.7, z, 0);
    tm.update(at(16), ground); await answer(() => true); tm.update(at(16), ground); await answer(() => true);
    const n = asked.length, holes: number[] = [];
    for (let z = 15.5; z >= 7; z -= 0.5) { const t = at(z); tm.update(t, ground); holes.push(drawn(tm, t).filter((l) => l < 0 || Math.round(z + 1) - l > 5).length); } // nothing answers
    return { n, worst: Math.max(...holes) };
  };
  const stock = await run(false), fill = await run(true);
  assert.ok(stock.worst > 72, `MapLibre alone: ${stock.worst} of 144`);
  assert.equal(fill.worst, 0);
  assert.ok(fill.n - stock.n <= 60, `${stock.n} tiles, ${fill.n} with the ground above`);
});

test("the same tilted, on a large screen and a phone: nowhere bare, and next to nothing far too soft", async () => {
  for (const [w, h] of [[2560, 1305], [412, 860]]) for (const [pitch, most] of [[45, 0.03], [60, 0.16]]) {
    const { tm, answer } = photo(), at = (z: number) => view(-78.9, 38.45, z, pitch, w, h);
    fillCoarseFirst(tm);
    for (let i = 0; i < 3; i++) { tm.update(at(16.5), ground); await answer(() => true); }
    for (let z = 16; z >= 9; z -= 0.5) { // nothing answers on the way
      const t = at(z); tm.update(t, ground);
      const l = drawn(tm, t);
      assert.ok(!l.includes(-1), `bare at ${z}, tilt ${pitch}, ${w}`);
      assert.ok(l.filter((v) => Math.round(z + 1) - v > 5).length <= most * l.length, `too soft at ${z}, tilt ${pitch}, ${w}`);
    }
  }
});

test("the ground above is small, last in the queue, and stops at the pinned photo", () => {
  for (const [w, h, most] of [[2560, 1305, 60], [412, 780, 27]]) {
    const t = view(-80.2, 34.7, 17, 0, w, h), ideal = tiles(t), above = tilesAbove(ideal[0], t, 0);
    assert.ok(above.length <= most, `${above.length} at ${w}`);
    assert.deepEqual([...new Set(above.map((i) => i.canonical.z))], [15, 12, 9, 6]);
    const { tm, asked } = photo();
    fillCoarseFirst(tm);
    tm.update(t, ground);
    const wanted = new Set(ideal.map((i: { key: string }) => i.key)), last = asked.reduce((m, a, i) => (wanted.has(a.tile.tileID.key) ? i : m), 0);
    const early = asked.slice(0, last).map((a) => a.tile.tileID.key), first = new Set(anchorsFor(ideal, 0).map((i) => i.key));
    assert.ok(early.every((k) => wanted.has(k) || first.has(k)), "what is in view comes first");
  }
  assert.deepEqual(tilesAbove(undefined, null, 0), []);
});

test("a jump is not a direction, and a direction is never more than most of a view", () => {
  const h = createHeading(), at = (lng: number) => ({ center: { lng, lat: 0 }, width: 1000, worldSize: 1_000_000 });
  h.see(at(0), 0); h.see(at(90), 200); assert.deepEqual(h.ahead(), [0, 0]);
  h.see(at(90.2), 400); // 0.2 degrees, half a view, in 0.2 s
  assert.ok(Math.abs(h.ahead()[0] - 0.75e-3) < 1e-9);
  h.see(at(90.2), 5000); assert.deepEqual(h.ahead(), [0, 0]);
});

test("a tile that failed is asked for again while it is in view, one the server does not have is not", async () => {
  const { tm } = photo(), t = view(), waits: { f: () => void; ms: number }[] = [];
  const settle = () => new Promise((r) => setImmediate(r));
  let status = 429; const asked: string[] = [];
  const answer = async (tile: Asked["tile"]) => { asked.push(tile.tileID.key); if (status !== 200) { tile.state = "errored"; throw Object.assign(new Error("no"), { status }); } tile.state = "loaded"; };
  tm._source.loadTile = answer;
  const undo = askAgain(tm, (f, ms) => waits.push({ f, ms }))!;
  tm.update(t, ground); await settle();
  const all = asked.length;
  assert.equal(waits.length, all);
  assert.ok(waits.every((w) => w.ms >= ASK_AGAIN_MS[0] && w.ms <= 1.5 * ASK_AGAIN_MS[0]));
  waits.splice(0).forEach((w) => w.f()); await settle();
  assert.equal(asked.length, 2 * all); assert.ok(waits.every((w) => w.ms >= ASK_AGAIN_MS[1]), "it waits longer each time");
  status = 200; waits.splice(0).forEach((w) => w.f()); await settle();
  assert.equal(asked.length, 3 * all); assert.equal(waits.length, 0);
  assert.ok(tm.getRenderableIds().length > 0, "the ground is there");

  status = 429; tm.update(view(20, 50), ground); await settle();
  const n = asked.length; tm.update(t, ground); await settle();
  waits.splice(0).forEach((w) => w.f()); await settle();
  assert.equal(asked.length, n, "ground that left the view is not asked for again");
  status = 404; tm.update(view(80, 50), ground); await settle();
  assert.equal(waits.length, 0);
  undo(); assert.equal(tm._source.loadTile, answer);
});

test("undo leaves MapLibre's own functions, and a missing piece means stock", () => {
  const { tm } = photo(), was = tm._updateRetainedTiles, up = tm.update;
  const a = fillCoarseFirst(tm)!, b = fewerFarTiles(tm)!;
  assert.notEqual(tm._updateRetainedTiles, was);
  b(); a.undo();
  assert.equal(tm._updateRetainedTiles, was); assert.equal(tm.update, up);
  assert.equal(fillCoarseFirst(undefined), null);
  assert.equal(fillCoarseFirst({} as PhotoManagerLike), null);
  const none = installGroundFill({ style: {}, on() {} }, "imagery");
  assert.equal(none.whole({ equals: () => false, isChildOf: () => false }), true);
});

test("MapLibre still works the way this file leans on", () => {
  const src = ml("tile/tile_manager.ts");
  assert.match(src, /tile = this\.getTile\(parentId\);\s*if \(!tile && parentWasRequested\) \{/, "a parent is only looked for on the map");
  assert.match(src, /for \(const id of this\._inViewTiles\.getAllIds\(\)\) \{\s*if \(!retain\[id\]\) \{\s*this\._removeTile\(id\);/);
  assert.match(ml("tile/tile_manager_in_view_tiles.ts"), /return this\.getTileById\(id\)\?\.isRenderable\(symbolLayer\);/);
  assert.match(ml("geo/projection/covering_tiles.ts"), /const allowVariableZoom = detailsProvider\.allowVariableZoom\(transform, options\);/);
  assert.match(src, /async _reloadTile\(id: string, state: TileState\)/);
  assert.match(src, /tile\.state = 'errored';\s*if \(err\.status !== 404\) \{/, "a failed tile is never asked for again");
  assert.match(ml("util/image_request.ts"), /imageRequestQueue\.push\(request\);/, "first come, first served");
});

test("the map page installs it before the terrain's pictures, and hands them the answer", () => {
  const a = datamap.indexOf('installGroundFill(map, "imagery"'), b = datamap.indexOf("bakeBatcher = installTerrainBakeBatcher(");
  assert.ok(a > 0 && b > a);
  assert.match(datamap.slice(b, b + 200), /photo\);/);
});

test("a tile that faded out on the flat map is drawn again when 3D ground wants it", async () => {
  const run = async (fix: boolean) => {
    const { tm, answer } = photo();
    fillCoarseFirst(tm);
    tm.setRasterFadeDuration(200);
    const far = view(-80.95, 35.21, 12, 0), near = view(-80.95, 35.21, 14, 0);
    for (const t of [far, near]) { tm.update(t); await answer(() => true); tm.update(t); }
    const all: { fadingDirection: number | null; fadingRole: number | null; fadeOpacity: number; resetFadeLogic(): void }[] = tm._inViewTiles.getAllTiles();
    const gone = all.filter((x) => x.fadeOpacity !== 0 && x.fadingRole === 1 && x.fadingDirection === 0);
    for (const x of gone) { x.fadeOpacity = 0; if (!fix) x.resetFadeLogic = () => {}; } // drawn for 200 ms: the fade has run out
    const t = view(-80.95, 35.21, 12, 60);
    tm.update(t, ground); await answer(() => true); tm.update(t, ground);
    return { gone: gone.length, holes: drawn(tm, t).filter((z) => z < 0).length, loaded: tm._inViewTiles.getAllTiles().every((x: { state: string }) => x.state === "loaded") };
  };
  const before = await run(false), now = await run(true);
  assert.ok(before.gone > 0 && before.loaded && before.holes > 0, `loaded, and a hole all the same: ${JSON.stringify(before)}`);
  assert.deepEqual([now.gone, now.holes], [before.gone, 0]);
});
