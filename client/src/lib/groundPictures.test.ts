// groundPictures.test.ts — MapLibre's own picture pool, with and without the fix.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

import { installGroundPictures, keepPicturesInView, MOST } from "./groundPictures.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const { RenderPool } = await import(join(ML, "webgl/render_pool.ts"));

type Tile = { key: number; rtt: { id: number; stamp: number }[]; shows?: number };

/** One frame as render_to_texture.ts draws it; returns the pictures drawn. */
function rig(count: number, fixed: boolean, stacks = 1, most = MOST) {
  let depths = 0;
  const context = { createRenderbuffer: () => ({ depth: ++depths }) };
  const pool = new RenderPool(context, 30, 512);
  const holds = new Map<number, string>(); // what each picture shows
  const made: { depth: unknown }[] = [];
  pool._createObject = function (id: number) { made.push({ depth: context.createRenderbuffer() }); return { id, stamp: -1, inUse: false }; };
  let next = 0;
  const tile = (): Tile => ({ key: next++, rtt: [] });
  const tiles: Tile[] = Array.from({ length: count }, tile);
  if (fixed) keepPicturesInView(pool, () => tiles, most);
  const frame = () => {
    let drawn = 0;
    for (let stack = 0; stack < stacks; stack++) {
      const shown: [Tile, number][] = [];
      const show = () => { for (const [t, id] of shown) assert.equal(holds.get(id), `${t.key}/${stack}`, "each tile is shown with its own picture"); shown.length = 0; };
      for (const t of tiles) {
        if (pool.isFull()) { show(); pool.freeAllObjects(); }
        const had = t.rtt[stack] && pool.getObjectForId(t.rtt[stack].id);
        if (had && had.stamp === t.rtt[stack].stamp) { pool.useObject(had); shown.push([t, had.id]); continue; }
        const o = pool.getOrCreateFreeObject();
        pool.useObject(o); pool.stampObject(o);
        t.rtt[stack] = { id: o.id, stamp: o.stamp };
        holds.set(o.id, `${t.key}/${stack}`);
        shown.push([t, o.id]);
        drawn++;
      }
      show();
      pool.freeAllObjects();
    }
    return drawn;
  };
  let seed = 7;
  const rnd = (n: number) => (seed = (seed * 16807) % 2147483647) % n;
  const swap = () => { tiles.splice(rnd(tiles.length), 1); tiles.splice(rnd(tiles.length + 1), 0, tile()); };
  const pan = (n: number) => { let d = 0; for (let i = 0; i < n; i++) { swap(); d += frame(); } return d / n; };
  return { frame, pan, pool, made, tiles };
}

test("a ground tile that comes into view costs one picture, not a chain of them", () => {
  const stock = rig(20, false), mine = rig(20, true);
  assert.equal(stock.frame(), 20); assert.equal(mine.frame(), 20);
  assert.ok(stock.pan(200) > 3, "MapLibre as it is");
  assert.equal(mine.pan(200), 1);
  assert.equal(mine.frame(), 0);
  assert.ok(mine.pool._objects.length <= 21, "one spare at most, no pile of old pictures");
});

test("more than 30 ground tiles: drawn once, not on every frame", () => {
  const stock = rig(34, false), mine = rig(34, true);
  stock.frame(); mine.frame();
  assert.equal(stock.frame(), 34, "MapLibre as it is: all of them, with nothing changed");
  assert.equal(mine.frame(), 0);
  assert.equal(mine.pan(100), 1);
});

test("two runs of ground layers keep both their pictures", () => {
  const stock = rig(12, false, 2), mine = rig(12, true, 2);
  stock.frame(); mine.frame();
  assert.ok(stock.frame() > 0);
  assert.equal(mine.frame(), 0);
});

test("past the limit it is MapLibre's own behaviour, and no more pictures are made", () => {
  const mine = rig(MOST + 5, true);
  mine.frame(); mine.frame(); mine.pan(20);
  assert.equal(mine.pool._objects.length, MOST);
  const small = rig(10, true, 1, 4); // a limit under MapLibre's 30 takes nothing away
  small.frame();
  assert.equal(small.frame(), 0);
});

test("one depth buffer is shared by all pictures of a pool, and the context is left as it was", () => {
  const mine = rig(34, true);
  mine.frame();
  assert.equal(mine.made.length, 34);
  assert.equal(new Set(mine.made.map((m) => m.depth)).size, 1);
  assert.equal(new Set(rig(3, false).made).size, 0);
});

test("installGroundPictures: a new pool is seen on its next frame; undo; nothing on a foreign shape", () => {
  let prepared = 0;
  class Ground { pool = new RenderPool({ createRenderbuffer: () => ({}) }, 30, 512); _renderableTiles: Tile[] = []; prepareForRender() { prepared++; } }
  const a = new Ground(), stock = Ground.prototype.prepareForRender;
  const undo = installGroundPictures(a);
  a.prepareForRender();
  assert.notEqual(a.pool.getOrCreateFreeObject, RenderPool.prototype.getOrCreateFreeObject);
  const b = new Ground();
  b.prepareForRender(); b.prepareForRender();
  assert.notEqual(b.pool.getOrCreateFreeObject, RenderPool.prototype.getOrCreateFreeObject);
  assert.equal(prepared, 3);
  undo();
  assert.equal(Ground.prototype.prepareForRender, stock);
  installGroundPictures(null)();
  installGroundPictures({})();
  assert.equal(keepPicturesInView({} as never, () => []), false);
  assert.equal(keepPicturesInView(null, () => []), false);
});

test("contract with the installed maplibre-gl: the pieces this stands on", () => {
  const pool = ml("webgl/render_pool.ts"), rtt = ml("webgl/render_to_texture.ts"), painter = ml("render/painter.ts");
  assert.match(rtt, /this\.pool = new RenderPool\(painter\.context, 30, /);
  assert.match(pool, /for \(const id of this\._recentlyUsed\) \{\s*if \(!this\._objects\[id\]\.inUse\)\s*return this\._objects\[id\];/);
  assert.match(pool, /fbo\.depthAttachment\.set\(this\._context\.createRenderbuffer\(this\._context\.gl\.DEPTH_STENCIL, this\._tileSize, this\._tileSize\)\);/);
  // a picture is drawn in one go: its own stencil is cleared first, and depth is off while it is drawn
  assert.match(rtt, /painter\.context\.clear\(\{color: Color\.transparent, stencil: 0\}\);/);
  assert.match(painter, /this\.renderToTexture\.prepareForRender\([^)]*\);[^]{0,160}this\.opaquePassCutoff = 0;/);
  assert.match(painter, /if \(!this\.opaquePassEnabledForLayer\(\)\) return DepthMode\.disabled;/);
  // the tiles' pictures are looked up by id and stamp
  assert.match(rtt, /const obj = this\.pool\.getObjectForId\(tile\.rtt\[stack\]\.id\);\s*if \(obj\.stamp === tile\.rtt\[stack\]\.stamp\)/);
});
