// Elevation lib pure core — tile addressing, terrarium decode, bilinear.
// Run: npx tsx --test client/src/lib/elevation.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { tileCoord, terrariumDecode, bilinearSample, ELEV_TILE_Z } from './elevation.js';

const near = (a: number, b: number, tol: number, msg: string) =>
  assert.ok(Math.abs(a - b) <= tol, `${msg} (${a} vs ${b})`);

test('tileCoord: known anchors on the web-mercator grid', () => {
  // lon 0 / lat 0 sits exactly at the grid center
  const c = tileCoord(0, 0, 9);
  near(c.x, 256, 1e-9, 'x center of 512 tiles at z9');
  near(c.y, 256, 1e-9, 'y center');
  // Denver (-104.99, 39.74) lands in z9 tile 106/194 (standard slippy math)
  const d = tileCoord(-104.99, 39.74, 9);
  assert.equal(Math.floor(d.x), 106, 'Denver tile x');
  assert.equal(Math.floor(d.y), 194, 'Denver tile y');
  // out-of-range latitude clamps instead of exploding
  const p = tileCoord(0, 89.9, 9);
  assert.ok(p.y >= 0 && Number.isFinite(p.y), 'polar latitude clamped');
});

test('terrarium decode: documented reference values', () => {
  near(terrariumDecode(128, 0, 0), 0, 1e-9, 'sea level = (128,0,0)');
  near(terrariumDecode(134, 160, 0), 1696, 1e-9, '1696 m');
  near(terrariumDecode(127, 255, 0), -1, 1e-9, '-1 m (one below sea level)');
  near(terrariumDecode(128, 0, 128), 0.5, 1e-9, 'blue channel = 1/256 m steps');
});

test('bilinear sample: interpolates and clamps at the edges', () => {
  // 2×2 grid: 0 10 / 20 30
  const g = new Int16Array([0, 10, 20, 30]);
  near(bilinearSample(g, 2, 0, 0), 0, 1e-9, 'corner exact');
  near(bilinearSample(g, 2, 0.999, 0.999), 30, 0.1, 'opposite corner');
  near(bilinearSample(g, 2, 0.5, 0.5), 15, 1e-9, 'center average');
  near(bilinearSample(g, 2, -5, -5), 0, 1e-9, 'clamps low');
  near(bilinearSample(g, 2, 99, 99), 30, 1e-9, 'clamps high (exact edge, no NaN)');
  // 1×1 grid (a fulfilled single-pixel tile) must return the pixel, not NaN
  const one = new Int16Array([500]);
  near(bilinearSample(one, 1, 0, 0), 500, 1e-9, '1×1 grid samples its only pixel');
  near(bilinearSample(one, 1, 0.7, 0.3), 500, 1e-9, '1×1 grid anywhere');
});

test('sampling zoom is coarse enough to keep long tracks in a few tiles', () => {
  // one z9 tile spans ~78 km at the equator — a 1,000 km track stays
  // within the cache cap with plenty of headroom
  assert.ok(ELEV_TILE_Z <= 10, 'AGL readout zoom stays coarse');
});

// ── A3 (2026-12-05): bounded, prioritized, off-thread DEM tiles ──────────────
import {
  planElevationTiles, evictionOrder, decodeTerrariumRGBA, ELEV_CACHE_CAP, ELEV_MAX_IN_FLIGHT,
  ELEV_PREFETCH_MAX, ELEV_PRIORITY_MAX,
} from './elevation.js';

test('plan: one request per TILE, not per aircraft, nearest the view centre first, capped', () => {
  // 3,000 low aircraft spread over the continental US (a deterministic lattice)
  const pts: { lon: number; lat: number }[] = [];
  for (let i = 0; i < 3000; i++) pts.push({ lon: -124 + (i * 7.919) % 57, lat: 25 + (i * 3.137) % 24 });
  const center = { lon: -104.99, lat: 39.74 };
  const plan = planElevationTiles(pts, () => 'absent', { center });
  assert.equal(plan.length, ELEV_PREFETCH_MAX, 'capped');
  assert.equal(new Set(plan.map((t) => t.key)).size, plan.length, 'deduplicated');
  const c = tileCoord(center.lon, center.lat, 9);
  const d = plan.map((t) => Math.hypot(t.x + 0.5 - c.x, t.y + 0.5 - c.y));
  for (let i = 1; i < d.length; i++) assert.ok(d[i] >= d[i - 1], 'nearest first');
  // the uncapped plan for the same fleet is the 1,000+-tile request storm the cap exists for
  assert.ok(planElevationTiles(pts, () => 'absent', { center, max: 1e9 }).length > 500);
});

test('plan: tiles already cached, in flight, or recently failed are not asked for again', () => {
  const pts = [{ lon: -104.99, lat: 39.74 }, { lon: -105.5, lat: 39.74 }, { lon: -106.5, lat: 39.74 }, { lon: -107.5, lat: 39.74 }];
  const keys = pts.map((p) => { const t = tileCoord(p.lon, p.lat, 9); return `9/${Math.floor(t.x)}/${Math.floor(t.y)}`; });
  const state: Record<string, 'ready' | 'pending' | 'error-fresh'> = { [keys[0]]: 'ready', [keys[1]]: 'pending', [keys[2]]: 'error-fresh' };
  const plan = planElevationTiles(pts, (k) => state[k] ?? 'absent');
  assert.deepEqual(plan.map((t) => t.key), [keys[3]]);
  // garbage points are skipped, never thrown on
  assert.deepEqual(planElevationTiles([{ lon: NaN, lat: 1 }, null as any, { lon: 1, lat: Infinity }], () => 'absent'), []);
});

test('evictionOrder: least recently used first, never an in-flight tile, only what exceeds the cap', () => {
  const e: [string, { state: string; at: number }][] = [
    ['a', { state: 'ready', at: 5 }], ['b', { state: 'pending', at: 1 }], ['c', { state: 'ready', at: 2 }],
    ['d', { state: 'error', at: 3 }], ['e', { state: 'ready', at: 9 }],
  ];
  assert.deepEqual(evictionOrder(e, 3), ['c', 'd']);
  assert.deepEqual(evictionOrder(e, 5), []);
  assert.deepEqual(evictionOrder(e, 0), ['c', 'd', 'a', 'e'], 'pending survives even at cap 0');
});

test('decodeTerrariumRGBA: whole metres from RGBA, row-major', () => {
  const px = new Uint8ClampedArray([128, 0, 0, 255, 134, 160, 0, 255, 127, 255, 0, 255, 128, 0, 200, 255]);
  assert.deepEqual(Array.from(decodeTerrariumRGBA(px, 2)), [0, 1696, -1, 1]);
});

test('bounds: cache <= 8 MB of Int16 grids, in-flight within Law II.6, lanes bounded', () => {
  assert.ok(ELEV_CACHE_CAP * 256 * 256 * 2 <= 8 * 1024 * 1024);
  assert.ok(ELEV_MAX_IN_FLIGHT <= 8);
  assert.ok(ELEV_PREFETCH_MAX <= ELEV_CACHE_CAP, 'one plan never evicts itself');
  assert.ok(ELEV_PRIORITY_MAX <= ELEV_CACHE_CAP);
});
