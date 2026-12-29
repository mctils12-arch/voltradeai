// Run: npx tsx --test client/src/lib/tilesWaiting.test.ts
// MapLibre's own TileManager.loaded beside ours, over tiles that come, load, fail, reload and go.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { askTheWaitingTileFirst, installTilesWaiting } from "./tilesWaiting.ts";

const require = createRequire(import.meta.url), ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src"), dir = mkdtempSync(join(tmpdir(), "tileswaiting-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: `export { TileManager } from ${JSON.stringify(join(ML, "tile/tile_manager.ts"))}; export { InViewTiles } from ${JSON.stringify(join(ML, "tile/tile_manager_in_view_tiles.ts"))};`, resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", loader: { ".glsl": "text" },
  tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } }, define: { self: "globalThis", window: "globalThis" },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)});` },
});
interface T { state: string }
interface M { _sourceErrored: boolean; _sourceLoaded: boolean; _updated: boolean; used?: boolean; usedForTerrain?: boolean; _source: { loaded(): boolean }; _inViewTiles: { _tiles: Record<string, T>; setTile(k: string, t: T): void; deleteTileById(k: string): void; getAllTiles(): T[] }; loaded(): boolean }
const { TileManager, InViewTiles } = await import(join(dir, "ml.mjs")) as { TileManager: { prototype: M }; InViewTiles: new () => M["_inViewTiles"] };
const stock = TileManager.prototype.loaded;

function manager(): M {
  return Object.assign(Object.create(TileManager.prototype) as M, { _sourceErrored: false, _sourceLoaded: true, _updated: true, _source: { loaded: () => true }, _inViewTiles: new InViewTiles() });
}
let seed = 11;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

test("the same answer as MapLibre's own, 40,000 steps: tiles come, load, fail, load again, are replaced and go", () => {
  const m = manager(), undo = askTheWaitingTileFirst(m), states = ["loading", "loaded", "reloading", "unloaded", "errored", "expired", "loaded", "loaded"];
  assert.notEqual(TileManager.prototype.loaded, stock);
  let yes = 0, no = 0;
  for (let i = 0; i < 40_000; i++) {
    const key = `k${Math.floor(rnd() * 12)}`, tiles = m._inViewTiles._tiles, r = rnd();
    if (r < 0.25) m._inViewTiles.setTile(key, { state: states[Math.floor(rnd() * states.length)] });
    else if (r < 0.5) m._inViewTiles.deleteTileById(key);
    else if (tiles[key]) tiles[key].state = rnd() < 0.7 ? "loaded" : states[Math.floor(rnd() * states.length)];
    if (rnd() < 0.05) { m._sourceErrored = rnd() < 0.1; m._sourceLoaded = rnd() < 0.9; m._updated = rnd() < 0.9; m.used = [undefined, true, false][Math.floor(rnd() * 3)]; m.usedForTerrain = [undefined, true, false][Math.floor(rnd() * 3)]; const ready = rnd() < 0.9; m._source.loaded = () => ready; }
    const want = stock.call(m);
    assert.equal(m.loaded(), want, `step ${i}`);
    if (want) yes++; else no++;
  }
  assert.ok(yes > 3000 && no > 3000, `${yes} yes, ${no} no`);
  undo();
  assert.equal(TileManager.prototype.loaded, stock);
});

test("a fast zoom asks for tile after tile: one is looked at for each, not all", () => {
  const m = manager(), undo = askTheWaitingTileFirst(m);
  let looked = 0;
  const tile = (): T => ({ get state() { looked++; return "loading"; } });
  for (let i = 0; i < 500; i++) { m._inViewTiles.setTile(`t${i}`, tile()); assert.equal(m.loaded(), false); }
  assert.ok(looked <= 1002, `${looked} looks for 500 tiles`);
  undo();
});

test("it waits for the first source, attaches once, and leaves a map it doesn't know alone", () => {
  let later: (() => void) | null = null;
  const map = { style: { tileManagers: {} as Record<string, unknown> }, once: (_: string, f: () => void) => { later = f; }, off: () => { later = null; } };
  const undo = installTilesWaiting(map);
  assert.equal(TileManager.prototype.loaded, stock);
  later!();
  assert.equal(TileManager.prototype.loaded, stock, "still no source");
  map.style.tileManagers.a = manager();
  later!();
  assert.notEqual(TileManager.prototype.loaded, stock);
  undo();
  assert.equal(TileManager.prototype.loaded, stock);
  installTilesWaiting(null)();
  askTheWaitingTileFirst({ loaded: () => true })();
});

test("contract with the installed maplibre-gl, and the page switches it on", () => {
  const src = readFileSync(join(ML, "tile/tile_manager.ts"), "utf8");
  const body = src.slice(src.indexOf("    loaded(): boolean {"), src.indexOf("    getSource(): Source"));
  for (const line of ["if (this._sourceErrored) { return true; }", "if (!this._sourceLoaded) { return false; }", "if (!this._source.loaded()) { return false; }",
    "if ((this.used !== undefined || this.usedForTerrain !== undefined) && !this.used && !this.usedForTerrain) { return true; }", "if (!this._updated) { return false; }",
    "for (const tile of this._inViewTiles.getAllTiles()) {", "if (tile.state !== 'loaded' && tile.state !== 'errored')"]) assert.ok(body.includes(line), line);
  assert.match(readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8"), /installTilesWaiting\(map\)/);
});
