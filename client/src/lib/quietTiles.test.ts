// quietTiles.test.ts — MapLibre's own tile manager and tiles: what is sent to the chip, and when, stays the same.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { quietTiles } from "./quietTiles.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const dir = mkdtempSync(join(tmpdir(), "quiettiles-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want: Record<string, string> = { TileManager: "tile/tile_manager.ts", Tile: "tile/tile.ts", SourceFeatureState: "source/source_state.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)});` },
});
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
let copies = 0;
const load = async (): Promise<Any> => import(`${join(dir, "ml.mjs")}?${++copies}`);
const rnd = (seed: number) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;

/** `sources` tile managers with made-up buckets; `log` hears everything that is sent */
async function rig(ours: boolean, sources = 6, perSource = 5, listed = false) {
  const M = await load(), log: string[] = [], images: Any = { updatedImages: {}, dispatchRenderCallbacks(l: string[]) { for (const n of l) { log.push(`ask ${n}`); this.updatedImages[n] = true; } } };
  const programs = (up: boolean) => ({ needsUpload: up });
  const bucket = (name: string, kind: number, fresh = true): Any => {
    const pc = [programs(false), programs(false)];
    const b: Any = { uploaded: !fresh, pc, upload() { log.push(`send ${name} ${this.uploaded ? "again" : "new"}`); this.uploaded = true; for (const p of pc) p.needsUpload = false; } };
    if (kind === 0) { b.programConfigurations = pc[0]; b.uploadPending = () => !b.uploaded || pc[0].needsUpload; }
    else if (kind === 1) { b.text = { programConfigurations: pc[0] }; b.icon = { programConfigurations: pc[1] }; b.uploadPending = () => !b.uploaded || pc[0].needsUpload || pc[1].needsUpload; }
    else { b.later = false; b.uploadPending = () => !b.uploaded || b.later; const up = b.upload; b.upload = function () { up.call(this); this.later = false; }; }
    return b;
  };
  const tile = (name: string, n: number): Any => {
    const t = Object.create(M.Tile.prototype);
    return Object.assign(t, { name, buckets: Object.fromEntries(Array.from({ length: n }, (_, i) => [`l${i}`, bucket(`${name}.${i}`, i % 3)])), imageAtlas: null, glyphAtlasImage: null,
      setFeatureState(states: object) { log.push(`state ${name} ${JSON.stringify(states)}`); for (const k in t.buckets) t.buckets[k].pc[0].needsUpload = true; } });
  };
  const managers = Array.from({ length: sources }, (_, s) => {
    const tiles: Any = {};
    for (let i = 0; i < perSource; i++) tiles[`k${i}`] = tile(`s${s}t${i}`, (s + i) % 4);
    return Object.assign(Object.create(M.TileManager.prototype), {
      _source: s === 1 ? { prepare: () => { log.push("source 1"); } } : {}, _state: new M.SourceFeatureState(), map: { painter: {}, style: { imageManager: images } },
      _inViewTiles: { _tiles: tiles, list: null, // loadedMap.ts keeps the list until a tile comes or goes
        getAllTiles(this: Any) { return listed ? this.list ??= Object.values(this._tiles) : Object.values(this._tiles); }, setFeatureState(c: object) { for (const k in this._tiles) this._tiles[k].setFeatureState(c); } },
    });
  });
  const undo = ours ? quietTiles(managers[0]) : () => undefined;
  const ctx = { gl: { RGBA: 1, ALPHA: 2, UNPACK_FLIP_Y_WEBGL: 3 } };
  return { M, log, images, managers, tile, bucket, undo, frame: () => { log.push("frame"); for (const m of managers) m.prepare(ctx); images.updatedImages = {}; } };
}

test("whatever changes in the tiles, the same is sent in the same frame and order as MapLibre sends it", async () => {
  const run = async (ours: boolean, listed = false) => {
    const r = await rig(ours, 6, 5, listed), dice = rnd(11);
    for (let f = 0; f < 400; f++) {
      const m = r.managers[Math.floor(dice() * r.managers.length)], keys = Object.keys(m._inViewTiles._tiles), k = keys[Math.floor(dice() * keys.length)], t = m._inViewTiles._tiles[k], what = Math.floor(dice() * 10);
      if (what === 0 && t) t.buckets = r.tile(`${t.name}'`, 3).buckets; // the tile came again
      // a highlight that was there before the tile: it is given as the tile comes back
      else if (what === 1 && t) { m._inViewTiles.list = null; const b = Object.values(t.buckets)[0] as Any; if (b) { if ("later" in b) b.later = true; else b.pc[b.pc.length - 1 - (b.text ? 0 : 1)].needsUpload = true; } }
      else if (what === 2) m._state.updateState("roads", 7, { hover: f % 2 === 0 });
      else if (what === 3 && m._state.state.roads?.[7]) m._state.removeFeatureState("roads", 7, "hover");
      else if (what === 4 && keys.length > 1) { delete m._inViewTiles._tiles[k]; m._inViewTiles.list = null; }
      else if (what === 5) { m._inViewTiles._tiles[`n${f}`] = r.tile(`n${f}`, f % 5); m._inViewTiles.list = null; }
      else if (what === 6 && t) t.imageAtlas = { uploaded: true, haveRenderCallbacks: f % 2 ? ["pulse"] : [], patchUpdatedImages(im: Any) { im.dispatchRenderCallbacks(this.haveRenderCallbacks); for (const n in im.updatedImages) r.log.push(`patch ${t.name} ${n}`); } };
      else if (what === 7) r.images.updatedImages = { pin: true };
      else if (what === 8 && t) t.buckets = {};
      r.frame();
    }
    return r.log;
  };
  const stock = await run(false), quiet = await run(true), kept = await run(true, true);
  assert.ok(stock.filter((l) => /^(send|patch|state)/.test(l)).length > 500);
  assert.deepEqual(quiet, stock);
  assert.deepEqual(kept, stock);
});

test("new pictures of a tile are sent once, its letters too", async () => {
  const r = await rig(true, 1, 1), t = r.managers[0]._inViewTiles._tiles.k0, sent: string[] = [];
  t.upload = () => { sent.push("tile"); t.glyphAtlasImage = null; if (t.imageAtlas) t.imageAtlas.uploaded = true; };
  t.prepare = () => { sent.push("pictures"); };
  r.frame(); assert.deepEqual(sent, []);
  t.glyphAtlasImage = {}; r.frame(); r.frame(); assert.deepEqual(sent, ["tile"]);
  t.imageAtlas = { uploaded: false, haveRenderCallbacks: [] }; r.frame(); r.frame(); assert.deepEqual(sent, ["tile", "tile"]);
  r.images.updatedImages = { pin: true }; r.frame(); r.frame(); assert.deepEqual(sent, ["tile", "tile", "pictures"]);
});

test("a map at rest costs no more than it did", async () => {
  const time = async (ours: boolean) => {
    const r = await rig(ours, 280, 7, ours);
    for (let i = 0; i < 200; i++) r.frame();
    let best = Infinity;
    for (let k = 0; k < 5; k++) { const t0 = performance.now(); for (let i = 0; i < 100; i++) r.frame(); best = Math.min(best, performance.now() - t0); }
    return best / 100;
  };
  // in turns, the best of each: other tests run on the same machine at the same time
  let stock = Infinity, quiet = Infinity;
  for (let turn = 0; turn < 6 && (turn < 2 || quiet >= stock * 1.5); turn++) { stock = Math.min(stock, await time(false)); quiet = Math.min(quiet, await time(true)); }
  console.log(`280 sources, 1,960 tiles: ${stock.toFixed(3)} ms a frame, now ${quiet.toFixed(3)}`);
  assert.ok(quiet < stock * 1.5, `${stock} ${quiet}`);
});

test("undone, and left alone where the pieces aren't there", async () => {
  const r = await rig(false), own = r.M.TileManager.prototype.prepare, undo = quietTiles(r.managers[0]);
  assert.notEqual(r.M.TileManager.prototype.prepare, own);
  assert.doesNotThrow(quietTiles(r.managers[0])); // a second time does nothing
  undo();
  assert.equal(r.M.TileManager.prototype.prepare, own);
  quietTiles(null)(); quietTiles({})();
});

test("contract: what MapLibre does before a frame, and what tells that a part waits", () => {
  assert.match(ml("tile/tile_manager.ts"), /prepare\(context: Context\) \{\s*if\s+\(this\._source\.prepare\) \{\s*this\._source\.prepare\(\);\s*\}\s*this\._state\.coalesceChanges\(this\._inViewTiles, this\.map \? this\.map\.painter : null\);\s*for \(const tile of this\._inViewTiles\.getAllTiles\(\)\) \{\s*tile\.upload\(context\);\s*tile\.prepare\(this\.map\.style\.imageManager\);\s*\}\s*\}/);
  for (const f of ["fill", "line", "circle", "fill_extrusion"]) assert.match(ml(`data/bucket/${f}_bucket.ts`), /uploadPending\(\)(: boolean)? \{\s*return !this\.uploaded \|\| this\.programConfigurations\.needsUpload;/, f);
  assert.match(ml("data/bucket/symbol_bucket.ts"), /return !this\.uploaded \|\| this\.text\.programConfigurations\.needsUpload \|\| this\.icon\.programConfigurations\.needsUpload;/);
  // a tile's parts are given a highlight in two places: with the source's own changes, and as the tile comes (new parts, or a new list)
  assert.equal([...ml("tile/tile_manager.ts").matchAll(/this\._state\.initializeTileState\(tile, /g)].length, 2);
  assert.match(ml("tile/tile_manager.ts"), /this\._state\.initializeTileState\(tile, this\.map \? this\.map\.painter : null\);\s*\}\s*const cached = tile;[^]*?this\._inViewTiles\.setTile\(tileID\.key, tile\);/);
  assert.match(ml("tile/tile_manager.ts"), /if \(result\?\.unmodified\) return;[^]*?this\._state\.initializeTileState\(tile, /);
  const t = ml("tile/tile.ts");
  assert.equal(t.match(/this\.buckets = /g)?.length, 3, "a tile's parts are replaced as a whole");
  assert.doesNotMatch(t, /this\.buckets\[[^\]]*\] = |delete this\.buckets/);
  assert.match(ml("render/image_atlas.ts"), /patchUpdatedImages\(imageManager: ImageManager, texture: Texture\) \{\s*imageManager\.dispatchRenderCallbacks\(this\.haveRenderCallbacks\);\s*for \(const name in imageManager\.updatedImages\) \{/);
});
