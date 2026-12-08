// B2 — the 2D→3D aircraft hand-off crossfades (2026-12-08).
// Run: npx tsx --test client/src/lib/air/airHandoff.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  AIR_3D_MIN_ZOOM, AIR_HANDOFF_FADE_START, AIR_HANDOFF_FADE_END, airHandoffFade, airIconOpacityExpression, AIR_VERT_SRC,
} from './airLayer.js';
import { validateStyleMin } from '@maplibre/maplibre-gl-style-spec';

test('the crossfade is centred on the click split, short, and its icon end keeps the fractional-maxzoom rule', () => {
  assert.ok(AIR_HANDOFF_FADE_START < AIR_3D_MIN_ZOOM && AIR_3D_MIN_ZOOM < AIR_HANDOFF_FADE_END);
  assert.ok(Math.abs((AIR_HANDOFF_FADE_START + AIR_HANDOFF_FADE_END) / 2 - AIR_3D_MIN_ZOOM) < 0.01, 'clicks split at the middle');
  assert.ok(AIR_HANDOFF_FADE_END - AIR_HANDOFF_FADE_START <= 0.5 + 1e-9, 'a short zoom range');
  // the icons' maxzoom is the fade's end: strictly above its integer tile level, or z8 tiles carry no buckets
  const frac = AIR_HANDOFF_FADE_END - Math.floor(AIR_HANDOFF_FADE_END);
  assert.ok(frac > 0 && frac <= 0.5);
});

test('airHandoffFade: 0 below, 1 above, linear between; icon + silhouette opacity always sum to one', () => {
  assert.equal(airHandoffFade(5), 0);
  assert.equal(airHandoffFade(AIR_HANDOFF_FADE_START), 0);
  assert.equal(airHandoffFade(AIR_HANDOFF_FADE_END), 1);
  assert.equal(airHandoffFade(12), 1);
  assert.ok(Math.abs(airHandoffFade(AIR_3D_MIN_ZOOM) - 0.5) < 0.02, 'half and half at the click split');
  let prev = -1;
  for (let z = 7.5; z <= 8.6; z += 0.01) {
    const f = airHandoffFade(z);
    assert.ok(f >= prev - 1e-12, 'monotone');
    // no step anywhere larger than a linear ramp allows
    if (prev >= 0) assert.ok(f - prev <= 0.01 / (AIR_HANDOFF_FADE_END - AIR_HANDOFF_FADE_START) + 1e-9);
    prev = f;
  }
  assert.equal(airHandoffFade(Number.NaN), 1);
});

test('the icon opacity is a style-valid zoom ramp from the base to 0 over the same range (MapLibre evaluates it; no style writes per frame)', () => {
  const e = airIconOpacityExpression(0.95);
  assert.deepEqual(e, ['interpolate', ['linear'], ['zoom'], AIR_HANDOFF_FADE_START, 0.95, AIR_HANDOFF_FADE_END, 0]);
  const errs = validateStyleMin({
    version: 8, sources: { a: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } } },
    layers: [{ id: 'aircraft-sym', type: 'symbol', source: 'a', maxzoom: AIR_HANDOFF_FADE_END, paint: { 'icon-opacity': e } }],
  } as never);
  assert.deepEqual(errs, []);
});

test('the silhouettes fade by u_fade on every fragment colour (the drop-line too)', () => {
  const src = AIR_VERT_SRC('', '');
  assert.match(src, /uniform float u_fade;/);
  assert.match(src, /v_color\.a \*= u_fade;\s*\}$/, 'the last word on alpha');
});

test('from the click split the 3D layer owns motion: the glide stepper stops re-shipping the fading icons', async () => {
  const { readFileSync } = await import('node:fs');
  const page = readFileSync(new URL('../../pages/datamap.tsx', import.meta.url), 'utf8');
  // the icons live to the fade's end, their glide writes stop at the split
  assert.match(page, /iconMaxZoom: AIR_HANDOFF_FADE_END,[\s\S]{0,200}glideMaxZoom: AIR_3D_MIN_ZOOM,/);
  assert.match(page, /const glideCap = opts\.glideMaxZoom \?\? opts\.iconMaxZoom;\s*if \(glideCap != null && z >= glideCap\) return;/);
});
