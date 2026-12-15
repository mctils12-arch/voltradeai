// Terrain bake keeper — a data tick on an icon-only source must not free the
// terrain bake; everything that can change the bake must still free it.
// Run: npx tsx --test client/src/lib/terrainBakeKeeper.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { bakeUnaffected, installTerrainBakeKeeper, sourcesFeedingBake, type BakeDataEvent, type BakeLayer } from './terrainBakeKeeper.js';
import { DRAPED_TYPES } from './drapeOrder.js';

const TILE = { tileID: { key: 't' } };

test('sourcesFeedingBake: exactly the sources with a draped layer on them', () => {
  const layers: BakeLayer[] = [
    { type: 'background' },
    { type: 'raster', source: 'imagery' },
    { type: 'symbol', source: 'aircraft' },
    { type: 'symbol', source: 'tfr' }, { type: 'fill', source: 'tfr' },
    { type: 'line', source: 'grid' },
    { type: 'circle', source: 'places' },
    { type: 'custom' },
    { type: 'hillshade', source: 'dem' },
  ];
  assert.deepEqual([...sourcesFeedingBake(layers)].sort(), ['dem', 'grid', 'imagery', 'tfr']);
  for (const t of DRAPED_TYPES) assert.ok(sourcesFeedingBake([{ type: t, source: 's' }]).has('s'), `draped ${t}`);
  for (const t of ['symbol', 'circle', 'heatmap', 'fill-extrusion', 'custom']) assert.equal(sourcesFeedingBake([{ type: t, source: 's' }]).size, 0, `not draped ${t}`);
});

test('bakeUnaffected: only an identified tile event from a source that feeds no draped layer', () => {
  const feeds = new Set(['imagery', 'tfr']);
  const ev = (o: Partial<BakeDataEvent>): BakeDataEvent => ({ dataType: 'source', sourceId: 'aircraft', tile: TILE, source: { type: 'geojson' }, ...o });
  assert.equal(bakeUnaffected(ev({}), 'dem', feeds), true, 'icon-only source tile event');
  assert.equal(bakeUnaffected(ev({ sourceId: 'tfr' }), 'dem', feeds), false, 'source with a fill on it');
  assert.equal(bakeUnaffected(ev({ sourceId: 'imagery', source: { type: 'raster' } }), 'dem', feeds), false, 'raster source');
  assert.equal(bakeUnaffected(ev({ sourceId: 'dem', source: { type: 'raster-dem' } }), 'dem', feeds), false, "the terrain's own source (elevation updates)");
  assert.equal(bakeUnaffected(ev({ source: { type: 'image' } }), 'dem', feeds), false, 'image source: MapLibre frees the whole map');
  assert.equal(bakeUnaffected(ev({ dataType: 'style', sourceId: undefined, tile: undefined }), 'dem', feeds), false, 'style event');
  assert.equal(bakeUnaffected(ev({ tile: undefined }), 'dem', feeds), false, 'no tile: not ours to judge');
  assert.equal(bakeUnaffected(ev({ sourceId: undefined }), 'dem', feeds), false, 'no source id');
  assert.equal(bakeUnaffected(ev({}), null, feeds), false, 'terrain source unknown: skip nothing');
});

/** A fake with MapLibre 5.24's setTerrain wiring, line for line where it matters:
 *  off(old callback) → new callback → style.on('data') → fire('terrain'). */
function fakeMap(layers: Array<BakeLayer & { id: string }>) {
  const freed: string[] = [];
  const styleHandlers = new Set<(e: BakeDataEvent) => void>();
  const mapHandlers: Record<string, Array<() => void>> = {};
  const style = {
    _order: layers.map((l) => l.id),
    _layers: Object.fromEntries(layers.map((l) => [l.id, l])) as Record<string, BakeLayer>,
    on(_ev: string, fn: (e: BakeDataEvent) => void) { styleHandlers.add(fn); },
    off(_ev: string, fn: (e: BakeDataEvent) => void) { styleHandlers.delete(fn); },
    fire(e: BakeDataEvent) { [...styleHandlers].forEach((f) => f(e)); },
  };
  interface FakeMap {
    style: typeof style;
    terrain: null | { source: string };
    _terrainDataCallback: undefined | ((e: BakeDataEvent) => void);
    getTerrain(): null | { source: string };
    on(ev: string, fn: () => void): void;
    off(ev: string, fn: () => void): void;
    setTerrain(options: { source: string } | null): void;
  }
  const map: FakeMap = {
    style,
    terrain: null as null | { source: string },
    _terrainDataCallback: undefined as undefined | ((e: BakeDataEvent) => void),
    getTerrain() { return map.terrain; },
    on(ev: string, fn: () => void) { (mapHandlers[ev] ??= []).push(fn); },
    off(ev: string, fn: () => void) { mapHandlers[ev] = (mapHandlers[ev] ?? []).filter((f) => f !== fn); },
    setTerrain(options: { source: string } | null) {
      if (map._terrainDataCallback) style.off('data', map._terrainDataCallback);
      if (!options) { map.terrain = null; } else {
        map.terrain = options;
        map._terrainDataCallback = (e: BakeDataEvent) => {
          if (e.dataType === 'style') freed.push('ALL(style)');
          else if (e.dataType === 'source' && e.tile) freed.push(e.source?.type === 'image' ? `ALL(${e.sourceId})` : String(e.sourceId));
        };
        style.on('data', map._terrainDataCallback);
      }
      (mapHandlers.terrain ?? []).forEach((f) => f());
    },
  };
  const tick = (sourceId: string, type = 'geojson') => style.fire({ dataType: 'source', sourceId, tile: TILE, source: { type } });
  return { map, style, freed, tick, handlers: styleHandlers };
}

const LAYERS = [
  { id: 'bg', type: 'background' }, { id: 'imagery', type: 'raster', source: 'imagery' },
  { id: 'hs', type: 'hillshade', source: 'dem' },
  { id: 'tfr-fill', type: 'fill', source: 'tfr' }, { id: 'grid', type: 'line', source: 'grid' },
  { id: 'aircraft-sym', type: 'symbol', source: 'aircraft' }, { id: 'vessels-sym', type: 'symbol', source: 'vessels' },
  { id: 'tfr-sym', type: 'symbol', source: 'tfr' }, { id: 'a3d', type: 'custom' },
];

test('installed before terrain: wraps when terrain turns on; icon-only ticks are dropped, the rest still free the bake', () => {
  const f = fakeMap(LAYERS);
  const k = installTerrainBakeKeeper(f.map);
  assert.equal(k.stats().wrapped, false, 'no terrain yet: nothing to stand in front of');
  f.map.setTerrain({ source: 'dem' });
  assert.equal(k.stats().wrapped, true);
  assert.equal(f.handlers.size, 1, 'exactly one data handler on the style: ours in place of MapLibre\'s, not beside it');

  f.tick('aircraft'); f.tick('vessels'); f.tick('aircraft');
  assert.deepEqual(f.freed, [], 'three icon-only ticks freed nothing');
  f.tick('tfr'); f.tick('grid'); f.tick('imagery', 'raster'); f.tick('dem', 'raster-dem');
  assert.deepEqual(f.freed, ['tfr', 'grid', 'imagery', 'dem'], 'every source that draws into the bake, and the DEM, still reach MapLibre');
  f.tick('overlay', 'image');
  f.style.fire({ dataType: 'style' });
  assert.deepEqual(f.freed.slice(4), ['ALL(overlay)', 'ALL(style)'], 'image sources and style events untouched');
  assert.deepEqual(k.stats(), { skipped: 3, passed: 5, deferred: 0, wrapped: true });
});

test('a source that gains a draped layer stops being skipped after the style event', () => {
  const f = fakeMap(LAYERS);
  f.map.setTerrain({ source: 'dem' });
  const k = installTerrainBakeKeeper(f.map); // terrain already on at install
  assert.equal(k.stats().wrapped, true);
  f.tick('vessels');
  assert.deepEqual(f.freed, []);
  // the vessel speed-vector lines mount: a line layer on the vessels source
  f.style._order.push('vessels-vec'); f.style._layers['vessels-vec'] = { type: 'line', source: 'vessels' };
  f.style.fire({ dataType: 'style' });
  f.tick('vessels');
  assert.deepEqual(f.freed, ['ALL(style)', 'vessels']);
});

test('survives terrain off/on and a new terrain source; dispose puts MapLibre\'s own callback back', () => {
  const f = fakeMap(LAYERS);
  const k = installTerrainBakeKeeper(f.map);
  f.map.setTerrain({ source: 'dem' });
  f.map.setTerrain(null);
  assert.equal(f.handlers.size, 0, 'terrain off: MapLibre removed the handler it knew about (ours)');
  f.tick('tfr');
  assert.deepEqual(f.freed, [], 'no terrain, no frees');
  f.map.setTerrain({ source: 'dem2' });
  assert.equal(f.handlers.size, 1);
  f.tick('aircraft'); f.tick('dem2', 'raster-dem'); f.tick('dem', 'raster-dem');
  assert.deepEqual(f.freed, ['dem2', 'dem'], 'the new DEM passes as the terrain source; the old one still feeds the hillshade');
  const stockCalls = f.freed.length;
  k.dispose();
  assert.equal(f.handlers.size, 1, 'MapLibre\'s callback is back on the style');
  f.tick('aircraft');
  assert.equal(f.freed.length, stockCalls + 1, 'stock behaviour restored: an icon-only tick frees again');
  f.map.setTerrain({ source: 'dem' });
  f.tick('aircraft');
  assert.equal(f.freed.length, stockCalls + 2, 'disposed keeper no longer re-wraps');
});

test('a map without the internals is left alone (a future MapLibre): no throw, nothing wrapped', () => {
  const handlers: Record<string, unknown[]> = {};
  const bare = { on(ev: string, fn: () => void) { (handlers[ev] ??= []).push(fn); }, off() {} };
  const k = installTerrainBakeKeeper(bare as any);
  assert.deepEqual(k.stats(), { skipped: 0, passed: 0, deferred: 0, wrapped: false });
  (handlers.terrain as Array<() => void>).forEach((fn) => fn());
  assert.equal(k.stats().wrapped, false);
  k.dispose();
});

test('contract with the installed maplibre-gl: the internals the keeper stands on are still there', () => {
  const require = createRequire(import.meta.url);
  const root = dirname(require.resolve('maplibre-gl/package.json'));
  const mapTs = readFileSync(join(root, 'src/ui/map.ts'), 'utf8');
  assert.match(mapTs, /if \(this\._terrainDataCallback\) this\.style\.off\('data', this\._terrainDataCallback\);/, 'setTerrain removes the callback it stored');
  assert.match(mapTs, /this\._terrainDataCallback = e => \{/, 'setTerrain builds the callback');
  assert.match(mapTs, /this\.terrain\.tileManager\.freeRtt\(e\.tile\.tileID\);/, 'every source tile event frees that tile\'s bake');
  assert.match(mapTs, /this\.style\.on\('data', this\._terrainDataCallback\);/, 'registered on the style');
  assert.match(mapTs, /this\.fire\(new Event\('terrain', \{terrain: options\}\)\);/, "setTerrain ends with the 'terrain' event the keeper re-wraps on");
  const rtt = readFileSync(join(root, 'src/webgl/render_to_texture.ts'), 'utf8');
  assert.match(rtt, /const shouldRenderToTexture = LAYERS_TO_TEXTURES\[layer\.type\];\s*if \(shouldRenderToTexture && !this\._rttFingerprints\[source\]\)/, 'the per-frame fingerprint check only covers sources with draped layers');
});
