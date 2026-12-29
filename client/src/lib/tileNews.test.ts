// tileNews.test.ts — MapLibre's own tiles, lists of tiles and tile manager, with nobody asking a tile that has nothing new.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { rememberLabelTiles, rememberTileOrder } from "./loadedMap.ts";
import { quietTiles } from "./quietTiles.ts";
import { joins, leaves, newsOf, type News } from "./tileNews.ts";

const require = createRequire(import.meta.url);
const ROOT = dirname(require.resolve("maplibre-gl/package.json")), ML = join(ROOT, "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const dir = mkdtempSync(join(tmpdir(), "tilenews-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want: Record<string, string> = { TileManager: "tile/tile_manager.ts", Tile: "tile/tile.ts", InViewTiles: "tile/tile_manager_in_view_tiles.ts", OverscaledTileID: "tile/tile_id.ts", SourceFeatureState: "source/source_state.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)});` },
});
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
let copies = 0;
/** MapLibre afresh: its classes are changed */
const load = async (): Promise<Any> => import(`${join(dir, "ml.mjs")}?${++copies}`);
const rnd = (seed: number) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;

/** one source that is flown over: tiles come, load, fade, are held for their labels, get new data and leave */
async function flight(ours: boolean, steps: number) {
  const M = await load(), log: string[] = [], r = rnd(5);
  const m = Object.assign(Object.create(M.TileManager.prototype), {
    _source: {}, _state: new M.SourceFeatureState(), _inViewTiles: new M.InViewTiles(), transform: { bearingInRadians: 0, populateCache() {} },
    map: { painter: {}, style: { imageManager: { updatedImages: {}, dispatchRenderCallbacks(l: string[]) { for (const n of l) this.updatedImages[n] = true; } } } },
  });
  const view = m._inViewTiles;
  let no = 0;
  const bucket = (name: string) => ({ uploaded: false, layerIds: ["L"], programConfigurations: { needsUpload: false }, uploadPending() { return !this.uploaded || this.programConfigurations.needsUpload; }, upload() { log.push(`send ${name} ${this.uploaded}`); this.uploaded = true; this.programConfigurations.needsUpload = false; }, update() { this.programConfigurations.needsUpload = true; } });
  const data = (t: Any) => { t.buckets = { L: bucket(`${t.name}/${++no}`) }; if (r() < 0.6) t.imageAtlas = { uploaded: false, image: { width: 1, height: 1 }, haveRenderCallbacks: r() < 0.1 ? ["pulse"] : [], patchUpdatedImages(im: Any) { im.dispatchRenderCallbacks(this.haveRenderCallbacks); for (const n in im.updatedImages) log.push(`patch ${t.name} ${n}`); } }; else t.imageAtlas = null; };
  // sending pictures needs a real graphics chip: only that it is done, and when
  M.Tile.prototype.upload = function (this: Any) { for (const k in this.buckets) if (this.buckets[k].uploadPending()) this.buckets[k].upload(); if (this.imageAtlas && !this.imageAtlas.uploaded) { this.imageAtlas.uploaded = true; log.push(`pictures ${this.name}`); } if (this.glyphAtlasImage) { this.glyphAtlasImage = null; log.push(`letters ${this.name}`); } };
  M.Tile.prototype.setFeatureState = function (this: Any, s: object) { log.push(`light ${this.name}`); for (const k in this.buckets) if (Object.keys(s).length) this.buckets[k].update(); };
  const make = () => { const z = 3 + Math.floor(r() * 3), n = 2 ** z, t = new M.Tile(new M.OverscaledTileID(z, 0, z, Math.floor(r() * n), Math.floor(r() * n)), 512); t.name = `t${++no}`; return t; };
  const early = make(); data(early); early.state = "loaded"; // here before anything is changed
  view.setTile(early.tileID.key, early);
  const order = ours ? rememberTileOrder(m) : null;
  if (ours) quietTiles(m);
  let asked = 0;
  const { isRenderable } = M.Tile.prototype;
  M.Tile.prototype.isRenderable = function (...a: Any[]) { asked++; return isRenderable.apply(this, a); };
  const layer = { id: "L" }, counted: string[] = [];
  const index: Any = { layerIndexes: { L: { lng: 0 } }, was: "", addLayer(_: object, tiles: Any[]) { counted.push("looked"); const is = tiles.map((t) => `${t.name}${t.tileID.key}${Object.values(t.buckets).map((b: Any) => (b.no ??= ++no))}`).join(); const c = is !== this.was; this.was = is; return c; } };
  if (ours) rememberLabelTiles({ style: { crossTileSymbolIndex: index } });
  let calm = 0;
  for (let i = 0; i < steps; i++) {
    const all: Any[] = Object.values(view._tiles), t = all[Math.floor(r() * all.length)], x = r();
    if (x < 0.1) { const n = make(); view.setTile(n.tileID.key, n); }
    else if (x < 0.16 && t) view.deleteTileById(t.tileID.key);
    else if (x < 0.24 && t) { t.state = "loaded"; data(t); }
    else if (x < 0.28 && t) t.state = "reloading";
    else if (x < 0.3 && t) t.state = "errored";
    else if (x < 0.36 && t) t.setSymbolHoldDuration(300);
    else if (x < 0.42 && t) t.clearSymbolFadeHold();
    else if (x < 0.46 && t) { t.fadeEndTime = 9; t.fadeOpacity = r() < 0.5 ? 0 : 0.5; }
    else if (x < 0.48 && t) t.resetFadeLogic();
    else if (x < 0.5) view.handleWrapJump(r() < 0.5 ? 1 : -1);
    else if (x < 0.53) m._state.updateState("roads", 7, { hover: i % 2 === 0 });
    else if (x < 0.55 && t) t.setFeatureState({ roads: {} }, null); // as it comes with a highlight there already
    else if (x < 0.57 && t) t.glyphAtlasImage = {};
    else if (x < 0.58) m.map.style.imageManager.updatedImages = { pin: true };
    else if (x < 0.62 && t) { // it leaves and comes back from MapLibre's cache
      view.deleteTileById(t.tileID.key); view.setTile(t.tileID.key, t);
    }
    const before = asked;
    log.push(`frame ${i}`);
    const place = () => {
      const tiles = m.getRenderableIds(true).map((id: string) => m.getTileByID(id)).sort((a: Any, b: Any) => (b.tileID.overscaledZ - a.tileID.overscaledZ) || (a.tileID.isLessThan(b.tileID) ? -1 : 1));
      log.push(`labels ${tiles.map((q: Any) => q.name)} ${index.addLayer(layer, tiles, 0)}`);
    };
    if (order) order.placing(place); else place();
    m.prepare({});
    m.map.style.imageManager.updatedImages = {};
    for (const s of [undefined, true]) log.push(`tiles ${m.getVisibleCoordinates(s).map((c: Any) => c.key)}`);
    if (x > 0.62 && asked === before) calm++;
    m.transform.bearingInRadians += 0.01;
  }
  return { log, asked, calm, looked: counted.length, sent: log.filter((l) => /^(send|pictures|letters|patch)/.test(l)).length };
}

test("everything drawn, sent and counted is MapLibre's, in the same frame, and tiles without news are not asked", async () => {
  const stock = await flight(false, 3000), ours = await flight(true, 3000);
  assert.ok(stock.sent > 400, String(stock.sent));
  assert.deepEqual(ours.log, stock.log);
  assert.ok(ours.calm > 1000, `frames without a question: ${ours.calm}`);
  assert.ok(ours.asked < stock.asked / 3, `${stock.asked} to ${ours.asked}`);
  assert.ok(ours.looked < stock.looked / 2, `${stock.looked} to ${ours.looked}`);
});

test("a tile counts for the source it is in, and for none once it left", async () => {
  const { Tile, OverscaledTileID } = await load(), news = (): News => ({ shows: 0, parts: 0, sure: true });
  const t = new Tile(new OverscaledTileID(3, 0, 3, 1, 2), 512), a = news(), b = news(), before = { ...t };
  joins(t, a);
  for (const k of ["state", "fadeEndTime", "fadeOpacity", "tileID", "buckets"]) assert.equal(t[k], before[k], k);
  const at = { ...a };
  t.state = "loaded"; t.state = "loaded";
  assert.deepEqual([a.shows - at.shows, a.parts - at.parts], [1, 0], "the same again is no news");
  t.clearSymbolFadeHold();
  assert.equal(a.shows - at.shows, 1);
  t.buckets = {};
  assert.equal(a.parts - at.parts, 1);
  leaves(t, a); joins(t, b);
  const then = a.shows;
  t.state = "expired";
  assert.equal(a.shows, then);
  leaves(t, a); // not its source any more
  const now = b.shows;
  t.state = "loaded";
  assert.equal(b.shows, now + 1);
  // a tile made after the class was changed is an ordinary one
  const later = new Tile(new OverscaledTileID(3, 0, 3, 1, 3), 512);
  assert.ok(!Object.keys(later).includes("state") && later.state === "loading" && !later.hasData());
  later.state = "reloading";
  assert.ok(later.hasData());
});

test("tiles of another make are asked one by one, as before", () => {
  const n: News = { shows: 0, parts: 0, sure: true };
  joins({ state: "loaded", isRenderable: () => true }, n);
  assert.equal(n.sure, false);
  leaves(undefined, n);
  assert.equal(newsOf.get([]), undefined);
});

test("contract: MapLibre writes these into a tile by plain assignment, in the installed bundle too", () => {
  const t = ml("tile/tile.ts");
  for (const [n, times] of [["buckets", 3], ["imageAtlas", 2], ["glyphAtlasImage", 2], ["symbolFadeHoldUntil", 2], ["tileID", 1]] as const) assert.equal([...t.matchAll(new RegExp(`this\\.${n} = `, "g"))].length, times, n);
  assert.match(t, /isRenderable\(symbolLayer: boolean\): boolean \{\s*return \(\s*this\.hasData\(\) &&\s*\(!this\.fadeEndTime \|\| this\.fadeOpacity > 0\) &&[^\n]*\s*\(symbolLayer \|\| !this\.holdingForSymbolFade\(\)\)/);
  assert.match(t, /hasData\(\) \{\s*return this\.state === 'loaded' \|\| this\.state === 'reloading' \|\| this\.state === 'expired';/);
  assert.match(t, /holdingForSymbolFade\(\): boolean \{\s*return this\.symbolFadeHoldUntil !== undefined;/);
  const bundle = readFileSync(join(ROOT, "dist/maplibre-gl.js"), "utf8");
  assert.match(bundle, /constructor\((\w+),(\w+)\)\{this\.timeAdded=0,this\.fadeEndTime=0,this\.fadeOpacity=1,this\.tileID=\1,this\.uid=[^;]*this\.buckets=\{\},[^;]*this\.state="loading"/);
});
