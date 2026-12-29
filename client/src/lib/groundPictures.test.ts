// groundPictures.test.ts — MapLibre's own picture pool, with and without the fix.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

import { fewerSpareTextures, howManyFull, installGroundPictures, keepPicturesInView, LEFT_MS, LIMIT, MOST, SPARE } from "./groundPictures.ts";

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

/** MapLibre's pool and class shape at his size, 2,048 dots, with every byte on the chip counted */
function memory(full = 2048) {
  let made = 0, bytes = 0, frames = 0; const depths = new Set<object>(), alive = new Map<object, number>();
  const gl = { DEPTH_STENCIL: 1, deleteFramebuffer: () => { frames--; } };
  const context = { gl, createRenderbuffer: (_: number, w: number) => { const d = { w }; depths.add(d); return d; } };
  class Ground {
    pool = new RenderPool(context, 30, full); _renderableTiles: Tile2[] = []; _rttTiles: Tile2[] = []; view: Tile2[] = [];
    constructor() {
      Object.getPrototypeOf(this).own = true;
      this.pool._createObject = function (this: { _tileSize: number }, id: number) { const size = this._tileSize, texture = { destroy() { assert.ok(alive.delete(texture)); bytes -= size * size * 4; } }; context.createRenderbuffer(1, size); alive.set(texture, size); made++; frames++; bytes += size * size * 4; return { id, stamp: -1, inUse: false, texture, fbo: { framebuffer: {}, width: size, destroy() { assert.fail("the shared depth buffer would go with it"); } } }; };
    }
    prepareForRender() { this._renderableTiles = this.view; this._rttTiles = []; for (const t of this.view) if (t.rttFingerprint.s !== "x") t.rtt = []; }
  }
  type Tile2 = Tile & { rttFingerprint: Record<string, string> };
  const g = new Ground(), undo = installGroundPictures(g);
  let next = 0;
  const tile = (): Tile2 => ({ key: next++, rtt: [], rttFingerprint: { s: "x" } });
  const frame = () => {
    g.prepareForRender();
    let drawn = 0;
    for (const t of g._renderableTiles) {
      assert.equal(g.pool.isFull(), false, "never drawn in two goes");
      g._rttTiles.push(t);
      const had = t.rtt[0] && g.pool.getObjectForId(t.rtt[0].id);
      if (had && had.stamp === t.rtt[0].stamp) { g.pool.useObject(had); continue; }
      const o = g.pool.getOrCreateFreeObject(); g.pool.useObject(o); g.pool.stampObject(o); t.rtt[0] = { id: o.id, stamp: o.stamp }; t.rttFingerprint = { s: "x" }; drawn++;
    }
    g.pool.freeAllObjects();
    return drawn;
  };
  return { g, tile, frame, undo, sizes: () => g._renderableTiles.map((t) => g.pool._objects[t.rtt[0].id].size), bytes: () => bytes, made: () => made, frames: () => frames, count: () => alive.size, depths };
}

test("howManyFull: all where they fit, else the most that leaves room for the others at half size", () => {
  const mb = (n: number, full: number) => { const f = howManyFull(n, full); return (f * full ** 2 + (n - f) * (full / 2) ** 2) * 4; };
  assert.deepEqual([4, 15, 18, 30].map((n) => howManyFull(n, 2048)), [4, 15, 14, 10]);
  for (let n = 1; n <= MOST; n++) { assert.ok(mb(n, 2048) <= LIMIT * 1.05, `${n}`); assert.equal(howManyFull(n, 1024), n, "smaller pictures all fit"); }
});

test("pictures of an earlier view are let go of: at once over the limit, else after a while, and by the clock when the map is at rest", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] }); let now = 0; t.mock.method(performance, "now", () => now);
  const m = memory(), wide = Array.from({ length: 14 }, m.tile), near = wide.slice(0, 5);
  m.g.view = wide; assert.equal(m.frame(), 14); assert.equal(m.frame(), 0);
  assert.equal(m.bytes(), 14 * 2048 ** 2 * 4);
  m.g.view = near; now = 100; m.frame(); now = 200; m.frame();
  assert.equal(m.count(), 14, "a quick look elsewhere and back costs nothing");
  now = 300; m.g.view = wide; assert.equal(m.frame(), 0);
  m.g.view = near; now = 400; m.frame(); now = 500; m.frame(); // and now the map rests: no frame comes
  now += LEFT_MS + 100; t.mock.timers.tick(LEFT_MS + 100);
  assert.equal(m.count(), 5); assert.equal(m.bytes(), 5 * 2048 ** 2 * 4); assert.equal(m.frames(), 5, "their frames too");
  assert.equal(m.frame(), 0, "those in view are as they were");
  m.g.view = wide; assert.equal(m.frame(), 9, "and the freed numbers are used again"); assert.equal(m.g.pool._objects.length, 14);
  assert.equal(m.depths.size, 1);
  m.undo();
});

test("a fast flight through many views stays within the limit", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] }); let now = 0, most = 0; t.mock.method(performance, "now", () => now);
  const m = memory();
  for (let i = 0; i < 200; i++) {
    now += 30;
    if (i % 3 === 0) m.g.view = Array.from({ length: 4 + (i * 7) % 15 }, m.tile);
    m.frame(); most = Math.max(most, m.bytes());
  }
  assert.ok(most <= LIMIT + 2048 ** 2 * 4, `${Math.round(most / 1e6)} MB at most`);
  m.undo();
});

test("a view too large for the limit: the farthest at half the size, and in full when they come nearer", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] }); let now = 0; t.mock.method(performance, "now", () => now);
  const m = memory(), all = Array.from({ length: 18 }, m.tile);
  m.g.view = all; m.frame();
  assert.deepEqual(m.sizes(), [...Array(14).fill(2048), ...Array(4).fill(1024)]); assert.ok(m.bytes() <= LIMIT);
  assert.equal(m.depths.size, 2, "one depth buffer for each size");
  now = 30; assert.equal(m.frame(), 0);
  m.g.view = [...all.slice(4), ...all.slice(0, 4)]; // flown on: the far ones are near now, the near ones far
  for (let i = 0; i < 6; i++) { now += 30; m.frame(); }
  assert.deepEqual(m.sizes(), [...Array(14).fill(2048), ...Array(4).fill(1024)]); assert.ok(m.bytes() <= LIMIT);
  now += 30; assert.equal(m.frame(), 0, "and then it rests");
  m.g.view = all.slice(10); now += 30; m.frame(); now += 30; m.frame();
  assert.deepEqual(m.sizes(), Array(8).fill(2048), "a smaller view: all in full");
  m.undo();
});

test("spare tile textures: a few of each size are kept for the next tile, the rest is freed", () => {
  let freed = 0;
  const texture = (side: number) => ({ size: [side, side] as [number, number], destroy: () => { freed++; } });
  // the shape of Painter.saveTileTexture and getTileTexture
  const painter = { _tileTextures: {} as Record<number, unknown[]>, saveTileTexture(t: { size: number[] }) { (this._tileTextures[t.size[0]] ??= []).push(t); } };
  const undo = fewerSpareTextures(painter);
  for (let i = 0; i < 40; i++) { painter.saveTileTexture(texture(514)); painter.saveTileTexture(texture(256)); painter.saveTileTexture(texture(4096)); }
  assert.deepEqual([514, 256, 4096].map((n) => painter._tileTextures[n].length), [7, 30, 1]);
  assert.equal(freed, 120 - 38);
  assert.ok(7 * 514 ** 2 * 4 <= SPARE);
  undo(); painter.saveTileTexture(texture(514)); assert.equal(painter._tileTextures[514].length, 8);
  for (const nothing of [null, {}, { saveTileTexture() { /* */ } }]) fewerSpareTextures(nothing)();
  assert.match(ml("render/painter.ts"), /saveTileTexture\(texture: Texture\) \{\s*const textures = this\._tileTextures\[texture\.size\[0\]\];/);
  assert.match(ml("render/painter.ts"), /return textures && textures\.length > 0 \? textures\.pop\(\) : null;/);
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
  assert.match(pool, /const fbo = this\._context\.createFramebuffer\(this\._tileSize, this\._tileSize, true, true\);/, "the size is read when a picture is made");
  assert.match(rtt, /painter\.context\.viewport\.set\(\[0, 0, obj\.fbo\.width, obj\.fbo\.height\]\);/, "and each is drawn in its own size");
  assert.match(rtt, /this\._rttTiles\.push\(tile\);[^]*getOrCreateFreeObject\(\);/, "the tile a picture is asked for is the last on the list");
  assert.match(ml("geo/projection/covering_tiles.ts"), /result\.sort\(\(a, b\) => a\.distanceSq - b\.distanceSq\)/, "ground tiles come nearest first");
  assert.match(ml("webgl/framebuffer.ts"), /gl\.deleteRenderbuffer\(renderbuffer\);/);
  assert.match(pool, /fbo\.depthAttachment\.set\(this\._context\.createRenderbuffer\(this\._context\.gl\.DEPTH_STENCIL, this\._tileSize, this\._tileSize\)\);/);
  // a picture is drawn in one go: its own stencil is cleared first, and depth is off while it is drawn
  assert.match(rtt, /painter\.context\.clear\(\{color: Color\.transparent, stencil: 0\}\);/);
  assert.match(painter, /this\.renderToTexture\.prepareForRender\([^)]*\);[^]{0,160}this\.opaquePassCutoff = 0;/);
  assert.match(painter, /if \(!this\.opaquePassEnabledForLayer\(\)\) return DepthMode\.disabled;/);
  // the tiles' pictures are looked up by id and stamp
  assert.match(rtt, /const obj = this\.pool\.getObjectForId\(tile\.rtt\[stack\]\.id\);\s*if \(obj\.stamp === tile\.rtt\[stack\]\.stamp\)/);
});
