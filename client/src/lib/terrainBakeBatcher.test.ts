// Terrain bake batcher — re-bakes are budgeted per frame and deferred while
// the camera moves or tiles stream (lib/terrainBakeBatcher.ts).
// Run: npx tsx --test client/src/lib/terrainBakeBatcher.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { BAKE_BATCH, countStacks, installTerrainBakeBatcher, nothingNew, planPhoto, planRebakes, type Queued, type TileIDLike } from './terrainBakeBatcher.js';
import { bakeFreeDeferrable } from './terrainBakeKeeper.js';

const here = dirname(fileURLToPath(import.meta.url));

const q = (since: number): Queued => ({ since, last: since });

test('planRebakes: settled → up to PER_FRAME, oldest first', () => {
  const stale = new Map([['c', q(300)], ['a', q(100)], ['b', q(200)]]);
  const r = planRebakes({ now: 5000, lastMoveMs: 0, lastInvalidationMs: 300, stale, lastBake: new Map(), framesSinceOverdue: 0 });
  assert.deepEqual(r.keys, ['a', 'b']);
  assert.equal(r.overdue, false);
  assert.equal(BAKE_BATCH.PER_FRAME, 2);
});

test('planRebakes: camera moving or tiles still streaming → nothing until a tile is overdue', () => {
  const stale = new Map([['a', q(1000)], ['b', q(1100)]]);
  const moving = { now: 1500, lastMoveMs: 1490, lastInvalidationMs: 1000, stale, lastBake: new Map<string, number>(), framesSinceOverdue: 99 };
  assert.deepEqual(planRebakes(moving).keys, [], 'camera moved 10 ms ago');
  assert.deepEqual(planRebakes({ ...moving, lastMoveMs: 0, lastInvalidationMs: 1450 }).keys, [], 'a tile arrived 50 ms ago: still streaming');
  // 2 s after it was queued, a tile is overdue: one re-bake even while moving
  const late = planRebakes({ ...moving, now: 1000 + BAKE_BATCH.MAX_DEFER_MS, lastMoveMs: 1000 + BAKE_BATCH.MAX_DEFER_MS - 10 });
  assert.deepEqual(late.keys, ['a']);
  assert.equal(late.overdue, true);
});

test('planRebakes: overdue re-bakes are one tile per OVERDUE_EVERY_FRAMES frames, so slow frames do not re-bake more often', () => {
  const stale = new Map([['a', q(0)], ['b', q(0)], ['c', q(0)]]);
  const base = { now: 10_000, lastMoveMs: 9_999, lastInvalidationMs: 9_999, stale, lastBake: new Map<string, number>() };
  assert.deepEqual(planRebakes({ ...base, framesSinceOverdue: BAKE_BATCH.OVERDUE_EVERY_FRAMES - 1 }).keys, []);
  assert.deepEqual(planRebakes({ ...base, framesSinceOverdue: BAKE_BATCH.OVERDUE_EVERY_FRAMES }).keys, ['a']);
});

test('planRebakes: never the same tile twice within MIN_REBAKE_MS', () => {
  const stale = new Map([['a', q(0)], ['b', q(10)]]);
  const r = planRebakes({ now: 5000, lastMoveMs: 0, lastInvalidationMs: 0, stale, lastBake: new Map([['a', 5000 - BAKE_BATCH.MIN_REBAKE_MS + 1]]), framesSinceOverdue: 0 });
  assert.deepEqual(r.keys, ['b']);
});

// ── the live wrap, against a stand-in with MapLibre 5.24's shapes ─────────────

function tid(key: string, parent?: string): TileIDLike {
  return {
    key,
    equals: (o) => o.key === key,
    isChildOf: (o) => parent != null && o.key === parent,
  };
}

function fakeMap(keys: string[]) {
  const tiles: Record<string, { tileID: TileIDLike; rtt: unknown[]; fp: string; want: string }> = {};
  for (const k of keys) tiles[k] = { tileID: tid(k), rtt: [], fp: '', want: 'v0' };
  let bakes = 0;
  // RenderToTexture: prepareForRender clears tiles whose fingerprint moved
  // (render_to_texture.ts:124); renderLayer bakes every tile with no rtt
  // (render_to_texture.ts:172-182) — `frame()` plays both, like painter.render.
  const style = { _layers: {} as Record<string, { type: string }>, _order: [] as string[] };
  const setLayers = (types: string[]) => {
    style._order = types.map((_, i) => `l${i}`);
    style._layers = Object.fromEntries(types.map((t, i) => [`l${i}`, { type: t }]));
  };
  let stackCount = () => countStacks(style._order, (id) => style._layers[id]?.type);
  class Rtt {
    pool = {};
    _renderableLayerIds: string[] = [];
    painter: object; terrain: { tileManager: { _tiles: typeof tiles; getRenderableTiles(): Array<(typeof tiles)[string]> } };
    constructor(painter: object) {
      this.painter = painter;
      this.terrain = { tileManager: { _tiles: tiles, getRenderableTiles: () => Object.values(tiles) } };
    }
    prepareForRender(_style: unknown, _zoom: number) {
      this._renderableLayerIds = style._order.slice();
      for (const t of this.terrain.tileManager.getRenderableTiles()) if (t.want !== t.fp) t.rtt = [];
    }
    renderLayer() {
      const n = Math.max(1, stackCount());
      for (const t of this.terrain.tileManager.getRenderableTiles()) {
        if (t.rtt[0]) continue;
        bakes++; t.rtt = Array.from({ length: n }, () => ({ id: 0, stamp: bakes })); t.fp = t.want;
      }
    }
  }
  const transform = { zoom: 5, pitch: 0, bearing: 0, center: { lng: 0, lat: 0 } };
  const painter: { renderToTexture: Rtt | null; transform: typeof transform } = { renderToTexture: null, transform };
  painter.renderToTexture = new Rtt(painter);
  const handlers: Record<string, Array<() => void>> = {};
  let repaints = 0;
  const map = {
    painter,
    on(ev: string, fn: () => void) { (handlers[ev] ??= []).push(fn); },
    off(ev: string, fn: () => void) { handlers[ev] = (handlers[ev] ?? []).filter((f) => f !== fn); },
    triggerRepaint() { repaints++; },
  };
  const frame = () => { painter.renderToTexture!.prepareForRender(style, transform.zoom); painter.renderToTexture!.renderLayer(); };
  void stackCount; stackCount = () => countStacks(style._order, (id) => style._layers[id]?.type);
  return { map, tiles, frame, transform, Rtt, setLayers, bakes: () => bakes, repaints: () => repaints, fire: (ev: string) => (handlers[ev] ?? []).forEach((f) => f()) };
}

test('a still camera with tiles streaming: every source change waits, then each tile re-bakes once when it settles', async () => {
  let now = 0;
  const f = fakeMap(['a', 'b', 'c', 'd']);
  const b = installTerrainBakeBatcher(f.map, BAKE_BATCH, () => now);
  f.frame(); // first frame: every tile has no bake — baked at once, never a hole
  assert.equal(f.bakes(), 4);
  assert.equal(b.stats().mandatory, 4);
  // tiles keep arriving for 1 s (a frame every 16 ms): fingerprint changes on a, b; tile frees on c
  for (let i = 0; i < 60; i++) {
    now += 16;
    f.tiles.a.want = `v${i}`; f.tiles.b.want = `v${i}`;
    b.markDirty(tid('c'));
    f.frame();
  }
  assert.equal(f.bakes(), 4, 'nothing re-baked while the stream was still arriving');
  assert.ok(f.tiles.a.rtt.length > 0 && f.tiles.c.rtt.length > 0, 'the queued tiles kept their previous bake on screen');
  assert.ok(b.stats().deferred > 100);
  // the stream stops: within QUIET_MS each stale tile re-bakes exactly once, PER_FRAME at a time
  const perFrame: number[] = [];
  for (let i = 0; i < 40; i++) { now += 16; const before = f.bakes(); f.frame(); perFrame.push(f.bakes() - before); }
  assert.equal(f.bakes(), 4 + 3, 'a, b and c re-baked once each with the newest data');
  assert.ok(Math.max(...perFrame) <= BAKE_BATCH.PER_FRAME);
  assert.equal(f.tiles.a.fp, 'v59', 'the re-bake carries the newest data');
  assert.equal(b.stats().queued, 0);
  // settled: zero bakes per frame
  for (let i = 0; i < 30; i++) { now += 16; f.frame(); }
  assert.equal(f.bakes(), 7);
  await Promise.resolve();
  assert.ok(f.repaints() > 0, 'asked for frames while a queue was waiting, so an idle map drains it');
});

test('a feed that never goes quiet still reaches the screen: one overdue re-bake every few frames', () => {
  let now = 0;
  const f = fakeMap(['a', 'b']);
  installTerrainBakeBatcher(f.map, BAKE_BATCH, () => now);
  f.frame();
  for (let i = 0; i < 300; i++) { now += 16; f.tiles.a.want = `v${i}`; f.tiles.b.want = `v${i}`; f.frame(); } // 4.8 s
  const rebakes = f.bakes() - 2;
  assert.ok(rebakes >= 2, `the never-quiet tiles re-baked (${rebakes})`);
  assert.ok(rebakes <= 300 / BAKE_BATCH.OVERDUE_EVERY_FRAMES / 4, `but far below one per frame (${rebakes} in 300 frames)`);
});

test('camera motion defers stale re-bakes; a tile new to the view is baked at once', () => {
  let now = 0;
  const f = fakeMap(['a', 'b']);
  installTerrainBakeBatcher(f.map, BAKE_BATCH, () => now);
  f.frame();
  f.tiles.a.want = 'v1';
  for (let i = 0; i < 10; i++) { now += 16; f.transform.zoom += 0.05; f.frame(); }
  assert.equal(f.bakes(), 2, 'stale tile a waits while the camera moves');
  f.tiles.e = { tileID: tid('e'), rtt: [], fp: '', want: 'v0' }; // a new tile enters the view
  now += 16; f.transform.zoom += 0.05; f.frame();
  assert.equal(f.bakes(), 3, 'the new tile was baked immediately');
});

test('a free for a parent tile queues every terrain tile under it, as MapLibre freeRtt matches', () => {
  let now = 0;
  const f = fakeMap([]);
  f.tiles.k1 = { tileID: tid('k1', 'p'), rtt: [], fp: '', want: 'v0' };
  f.tiles.k2 = { tileID: tid('k2', 'p'), rtt: [], fp: '', want: 'v0' };
  f.tiles.x = { tileID: tid('x'), rtt: [], fp: '', want: 'v0' };
  const b = installTerrainBakeBatcher(f.map, BAKE_BATCH, () => now);
  f.frame();
  b.markDirty(tid('p'));
  now += 16; f.frame();
  assert.equal(b.stats().queued, 2);
});

test('the wrap survives a rebuilt bake (setTerrain / bake-quality switch) and is per-map; dispose returns stock behaviour', () => {
  let now = 0;
  const f = fakeMap(['a']);
  const b = installTerrainBakeBatcher(f.map, BAKE_BATCH, () => now);
  f.frame();
  f.map.painter.renderToTexture = new f.Rtt(f.map.painter); // a new instance of the same class (and a new pool)
  f.fire('terrain');
  now += 16; f.frame();
  assert.equal(f.bakes(), 2, 'a new pool: re-baked once into it');
  f.tiles.a.want = 'v1'; now += 16; f.frame();
  assert.equal(f.bakes(), 2, 'then deferred on the rebuilt instance like before');
  // a second map that never installed the batcher: stock MapLibre
  const g = fakeMap(['z']);
  g.frame(); g.tiles.z.want = 'v1'; g.frame();
  assert.equal(g.bakes(), 2, 'an un-batched map re-bakes at once');
  b.dispose();
  now += 16; f.frame();
  assert.equal(f.bakes(), 3, 'disposed: the stale tile re-bakes at once again');
});

test('countStacks mirrors renderLayer: a new stack at each draped run', () => {
  const ty: Record<string, string> = { a: 'raster', b: 'fill', c: 'symbol', d: 'line', e: 'custom', f: 'background', g: 'circle' };
  assert.equal(countStacks(['a', 'b'], (id) => ty[id]), 1);
  assert.equal(countStacks(['a', 'b', 'c', 'd'], (id) => ty[id]), 2);
  assert.equal(countStacks(['c', 'g', 'a', 'e', 'f', 'd'], (id) => ty[id]), 2);
  assert.equal(countStacks([], (id) => ty[id]), 0);
});

test('style changes (layers being added for tens of seconds) are coalesced into one re-bake once they stop', () => {
  let now = 0;
  const f = fakeMap(['a', 'b', 'c']);
  f.setLayers(['raster', 'fill']);
  const b = installTerrainBakeBatcher(f.map, BAKE_BATCH, () => now);
  f.frame();
  assert.equal(f.bakes(), 3);
  // a layer lands every 50 ms for 2 s (same single stack): stock MapLibre re-bakes all 3 tiles each time
  for (let i = 0; i < 40; i++) { now += 50; f.setLayers(['raster', 'fill', ...Array(i % 3).fill('line')]); b.markAllDirty(); f.frame(); }
  assert.ok(f.bakes() - 3 <= 2, `at most an overdue tile or two while layers kept arriving (${f.bakes() - 3})`);
  const mid = f.bakes();
  // they stop: one frame after STYLE_QUIET_MS every tile re-bakes together, then nothing
  for (let i = 0; i < 10; i++) { now += 50; f.frame(); }
  assert.equal(f.bakes() - mid, 3 - (mid - 3), 'each still-stale tile re-baked exactly once');
  assert.equal(b.stats().queued, 0);
});

test('on a slow machine (400 ms frames) quiet means QUIET_FRAMES drawn frames, not one frame gap', () => {
  let now = 0;
  const f = fakeMap(['a', 'b', 'c']);
  f.setLayers(['raster', 'fill']);
  const b = installTerrainBakeBatcher(f.map, BAKE_BATCH, () => now);
  f.frame();
  // a layer lands every other 400 ms frame for 6 s: each gap is longer than STYLE_QUIET_MS
  for (let i = 0; i < 15; i++) { now += 400; if (i % 2 === 0) b.markAllDirty(); f.frame(); }
  const during = f.bakes() - 3;
  assert.ok(during <= 4, `no full re-bake per style change while they keep coming (${during} overdue tile bakes)`);
  for (let i = 0; i < 8; i++) { now += 400; f.frame(); }
  assert.equal(b.stats().queued, 0, 'settled: everything re-baked');
});

test('a style change that changes the number of render stacks re-bakes at once (an old bake cannot be shown)', () => {
  let now = 0;
  const f = fakeMap(['a', 'b']);
  f.setLayers(['raster', 'fill']);
  const b = installTerrainBakeBatcher(f.map, BAKE_BATCH, () => now);
  f.frame();
  f.setLayers(['raster', 'symbol', 'fill']); // a symbol layer now splits the stack in two
  b.markAllDirty();
  now += 16; f.frame();
  assert.equal(f.bakes(), 4, 'both tiles re-baked in the same frame');
  assert.equal(f.tiles.a.rtt.length, 2);
});

test('a rebuilt bake pool (bake-quality switch) never shows a bake from the old pool', () => {
  let now = 0;
  const f = fakeMap(['a']);
  f.setLayers(['raster']);
  const b = installTerrainBakeBatcher(f.map, BAKE_BATCH, () => now);
  f.frame();
  b.markAllDirty();
  (f.map.painter.renderToTexture as unknown as { pool: object }).pool = {}; // new pool, MapLibre did not free (worst case)
  now += 16; f.frame();
  assert.equal(f.bakes(), 2, 're-baked at once into the new pool');
});

test('a map with no bake (terrain off, a future MapLibre) is left alone', () => {
  const b = installTerrainBakeBatcher({ painter: null, on() {}, off() {}, triggerRepaint() {} });
  assert.equal(b.stats().wrapped, false);
  b.dispose();
});

test('bakeFreeDeferrable: only a draped source tile free; never the DEM, an image source or a style event', () => {
  const tile = { tileID: tid('t') };
  assert.equal(bakeFreeDeferrable({ dataType: 'source', sourceId: 'grid', tile, source: { type: 'vector' } }, 'dem'), true);
  assert.equal(bakeFreeDeferrable({ dataType: 'source', sourceId: 'dem', tile }, 'dem'), false, 'elevation updates are immediate');
  assert.equal(bakeFreeDeferrable({ dataType: 'source', sourceId: 'ov', tile, source: { type: 'image' } }, 'dem'), false);
  assert.equal(bakeFreeDeferrable({ dataType: 'style' }, 'dem'), false);
  assert.equal(bakeFreeDeferrable({ dataType: 'source', sourceId: 'grid', tile }, null), false);
});

// PIN: the MapLibre internals the batcher stands on. An upgrade that moves any
// of them must fail here, not leave the batching silently inert or wrong.
test('contract with the installed maplibre-gl: the bake internals the batcher relies on', () => {
  const req = createRequire(import.meta.url);
  const root = dirname(req.resolve('maplibre-gl/package.json'));
  const rtt = readFileSync(join(root, 'src/webgl/render_to_texture.ts'), 'utf8');
  assert.match(rtt, /prepareForRender\(style: Style, zoom: number\) \{/, 'prepareForRender(style, zoom) is the per-frame entry');
  assert.match(rtt, /this\._renderableLayerIds = style\._order\.filter\(id => !style\._layers\[id\]\.isHidden\(zoom\)\);/, 'the renderable layer ids countStacks reads');
  assert.match(rtt, /if \(!this\._prevType \|\| !LAYERS_TO_TEXTURES\[this\._prevType\]\) this\._stacks\.push\(\[\]\);/, 'a new stack starts at a draped layer after a non-draped one (countStacks)');
  assert.match(rtt, /this\._renderableTiles = this\.terrain\.tileManager\.getRenderableTiles\(\);/, 'it reads the terrain tiles from getRenderableTiles');
  assert.match(rtt, /if \(fingerprint && fingerprint !== tile\.rttFingerprint\[source\]\) tile\.rtt = \[\];/, 'a moved fingerprint clears tile.rtt inside prepareForRender');
  assert.match(rtt, /= `\$\{this\._coordsAscending\[source\]\[key\]\.map\(c => c\.key\)\.sort\(\)\.join\(\)\}#\$\{revision\}`;/, 'how a fingerprint is written (nothingNew)');
  assert.match(rtt, /if \(tile\.rtt\[stack\]\) \{/, 'a tile with a bake for the stack reuses it');
  assert.match(rtt, /if \(obj\.stamp === tile\.rtt\[stack\]\.stamp\) \{/, 'reuse is checked by pool stamp (a restored bake whose slot was taken re-bakes safely)');
  assert.match(rtt, /if \(layer\.source\) tile\.rttFingerprint\[layer\.source\] = /, 'the fingerprint is only updated by a bake (a deferred tile stays stale until baked)');
  const painter = readFileSync(join(root, 'src/render/painter.ts'), 'utf8');
  assert.match(painter, /this\.renderToTexture\.prepareForRender\(this\.style, this\.transform\.zoom\);/, 'painter.render calls it once per frame');
  const ttm = readFileSync(join(root, 'src/tile/terrain_tile_manager.ts'), 'utf8');
  assert.match(ttm, /if \(!tileID \|\| tile\.tileID\.equals\(tileID\) \|\| tile\.tileID\.isChildOf\(tileID\) \|\| tileID\.isChildOf\(tile\.tileID\)\)/, 'freeRtt matching rule mirrored by markDirty');
  const mapTs = readFileSync(join(root, 'src/ui/map.ts'), 'utf8');
  assert.match(mapTs, /if \(e\.dataType === 'style'\) \{\s*this\.terrain\.tileManager\.freeRtt\(\);\s*\}/, 'a style event only frees every bake (what markAllDirty stands in for)');
  assert.match(mapTs, /this\.painter\.renderToTexture = new RenderToTexture\(this\.painter, this\.terrain\);/, 'setTerrain builds the bake as a new RenderToTexture (same class: the prototype wrap holds)');
});

test('datamap installs the batcher ahead of the keeper and routes deferrable frees to it', () => {
  const src = readFileSync(join(here, '..', 'pages', 'datamap.tsx'), 'utf8');
  const b = src.indexOf('bakeBatcher = installTerrainBakeBatcher(');
  const k = src.indexOf('bakeKeeper = installTerrainBakeKeeper(');
  assert.ok(b > 0 && k > b, 'batcher installed before the keeper');
  assert.ok(src.slice(k, k + 400).includes('batcher.markDirty('), 'the keeper hands deferrable frees to the batcher');
  assert.ok(src.slice(k, k + 400).includes('batcher.markAllDirty()'), 'and style frees');
  assert.ok(src.includes('bakeBatcher?.dispose()'), 'torn down with the map');
});

test('planPhoto: whole photos first and nearest first, a part only every PHOTO_PART_MS, PHOTO_PER_FRAME at most', () => {
  const last = new Map([['a', 900], ['b', 0], ['c', 900], ['d', 900]]);
  const t = (key: string, whole: boolean) => ({ key, whole });
  assert.deepEqual(planPhoto([t('a', false), t('b', false), t('c', true), t('d', true)], last, 1000), ['c', 'd']);
  assert.deepEqual(planPhoto([t('a', false), t('b', false), t('c', true)], last, 1000), ['c', 'b'], 'a had a part 100 ms ago');
  assert.deepEqual(planPhoto([], last, 1000), []);
});

test('a photo that has arrived is drawn on the next frames while the camera moves; other late data still waits', () => {
  let now = 0;
  const f = fakeMap(['a', 'b', 'c']);
  const whole = new Set<string>();
  const wantOf = new Map<string, string>(), baked = new Map<string, Record<string, string>>();
  installTerrainBakeBatcher(f.map, BAKE_BATCH, () => now, { source: 'imagery', whole: (id) => whole.has(id.key) });
  const rtt = f.map.painter.renderToTexture as unknown as { _rttFingerprints?: Record<string, Record<string, string>> };
  const frame = () => {
    now += 16; f.transform.center.lng += 0.001; // following a plane: never still
    rtt._rttFingerprints = { imagery: Object.fromEntries(wantOf) };
    const before = Object.values(f.tiles).map((t) => t.rtt);
    f.frame();
    Object.values(f.tiles).forEach((t, i) => { if (t.rtt !== before[i]) { baked.set(t.tileID.key, { imagery: wantOf.get(t.tileID.key) ?? '' }); } (t as unknown as { rttFingerprint: unknown }).rttFingerprint = baked.get(t.tileID.key) ?? {}; });
  };
  frame();
  const start = f.bakes();
  f.tiles.a.want = 'photo'; wantOf.set('a', 'photo'); whole.add('a'); // a's photo is complete
  f.tiles.b.want = 'lines';                                          // b has a new area layer tile
  f.tiles.c.want = 'half'; wantOf.set('c', 'half');                   // c's photo is still coming in
  frame();
  assert.equal(f.tiles.a.fp, 'photo', 'on the very next frame');
  assert.equal(f.bakes(), start + 1);
  for (let i = 0; i < 40; i++) frame(); // 640 ms
  assert.equal(f.tiles.c.fp, 'half', 'what there is of c, after PHOTO_PART_MS');
  assert.equal(f.tiles.b.fp, 'v0', 'b waits for the camera, as before');
  assert.equal(f.bakes(), start + 2, 'and nothing is drawn twice');
});

test('nothingNew: a tile that left the view is no news, one that came is, and so is a new revision', () => {
  assert.equal(nothingNew('a,b#0', 'a,b#0'), true);
  assert.equal(nothingNew('a#0', 'a,b#0'), true);
  assert.equal(nothingNew('a,c#0', 'a,b#0'), false);
  assert.equal(nothingNew('a#1', 'a,b#0'), false);
  assert.equal(nothingNew('a#0', undefined), false);
  assert.equal(nothingNew('a#0', ''), false);
  assert.equal(nothingNew('zay1b#0', 'zay1bb#0'), false, 'whole names, not parts of them');
});

test('a photo tile that slides out of view and back while the camera moves draws the ground once, not every time', () => {
  let now = 0;
  const f = fakeMap(['a']);
  let want = '1,2,3#0', painted: Record<string, string> = {};
  installTerrainBakeBatcher(f.map, BAKE_BATCH, () => now, { source: 'imagery', whole: () => true });
  const rtt = f.map.painter.renderToTexture as unknown as { _rttFingerprints?: Record<string, Record<string, string>> };
  const t = f.tiles.a;
  const frame = () => {
    now += 16; f.transform.center.lng += 0.001;
    t.want = want; rtt._rttFingerprints = { imagery: { a: want } };
    const before = f.bakes();
    f.frame();
    if (f.bakes() !== before) painted = { imagery: want };
    (t as unknown as { rttFingerprint: unknown }).rttFingerprint = painted;
  };
  frame();
  const start = f.bakes();
  for (let i = 0; i < 40; i++) { want = i % 2 ? '1,2,3#0' : i % 4 ? '2,3#0' : '1,2#0'; frame(); }
  assert.equal(f.bakes(), start, 'the picture has them all');
  assert.ok(t.rtt.length > 0, 'and stays on screen');
  want = '2,3,4#0'; frame();
  assert.equal(f.bakes(), start + 1, 'a photo tile that is not in it is drawn on the very next frame');
  want = '1,2,3#0'; frame();
  assert.equal(f.bakes(), start + 2, 'one that was painted over is new again');
});
