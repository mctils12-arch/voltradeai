import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fastestPlanePx } from './planePace.js';
import { AIR_INST_STRIDE, AirLayer, buildAircraftInstances } from './airLayer.js';
import { FrameProjection } from '../glElev.js';
import { lonLatToMercator } from '../orbital/satBuffer.js';

/** A flat map looking straight down on `at`: the piece of the world `span` wide fills the screen. */
const matrix = (span: number, at: { x: number; y: number }) => { const k = 2 / span; return new Float64Array([k, 0, 0, 0, 0, -k, 0, 0, 0, 0, 0, 0, -at.x * k, at.y * k, 0, 1]); };
const rows = (...r: number[][]) => { const d = new Float32Array(r.length * AIR_INST_STRIDE); r.forEach((x, i) => d.set(x, i * AIR_INST_STRIDE)); return d; };

test('the fastest plane in view, in pixels a second; parked ones and those off the screen do not count', () => {
  const f = new FrameProjection(), m = matrix(0.1, { x: 0.5, y: 0.5 }); f.capture({ mainMatrix: m, fallbackMatrix: m } as never, 0); // 10,000 px to the world
  const plane = (x: number, vx: number, vy = 0) => [x, 0.5, 9000, 0, 0, 0, vx, vy, 0];
  const px = (d: Float32Array, enough = 100) => fastestPlanePx(d, AIR_INST_STRIDE, d.length / AIR_INST_STRIDE, f, 1000, 1000, 0, 1, enough);
  assert.ok(Math.abs(px(rows(plane(0.5, 1e-4), plane(0.49, 0, 3e-4), plane(0.8, 9e-4), plane(0.5, 0))) - 3) < 0.05);
  assert.equal(px(rows(plane(0.8, 9e-4), plane(0.5, 0))), 0);
  assert.ok(px(rows(plane(0.5, 1e-3), plane(0.5, 1)), 5) < 11, 'stops looking once every frame is wanted');
});

/** three seconds of the layer on a map that draws only when it is asked to, on a screen of 60 frames a second */
function run(speed: number, zoom: number, turn = false) {
  class GL2 {}
  const g = globalThis as { WebGL2RenderingContext?: unknown }, had = g.WebGL2RenderingContext; g.WebGL2RenderingContext = GL2;
  const realSet = globalThis.setTimeout, realClear = globalThis.clearTimeout; let clock = 1000, asked = false, n = 0; const timers = new Map<number, { at: number; cb: () => void }>();
  globalThis.setTimeout = ((cb: () => void, ms: number) => { timers.set(++n, { at: clock + ms, cb }); return n; }) as never; globalThis.clearTimeout = ((h: number) => { timers.delete(h); }) as never;
  try {
    const gl = new Proxy(new GL2(), { get: (_t, k) => { const s = String(k); if (s === 'drawingBufferWidth') return 1280; if (s === 'drawingBufferHeight') return 551; if (/^[A-Z_0-9]+$/.test(s)) return 1; if (s === 'getAttribLocation') return () => 1; return /get(Program|Shader)Parameter/.test(s) ? () => true : /create|Location/.test(s) ? () => ({}) : () => {}; } });
    const at = lonLatToMercator(-80.84, 35.2), span = 1280 / (512 * 2 ** zoom); let m = matrix(span, at);
    const map = { on() {}, off() {}, getZoom: () => zoom, getCenter: () => ({ lng: -80.84, lat: 35.2 }), getCanvas: () => ({ clientWidth: 1280, clientHeight: 551 }), triggerRepaint: () => { asked = true; }, getTerrain: () => null, getPitch: () => 0, transform: {}, getProjection: () => null };
    const layer = new AirLayer({ now: () => clock }); layer.onAdd(map as never, gl as never);
    const b = buildAircraftInstances([{ icao24: 'a', type: 'B738', category: 'A3', lon: -80.84, lat: 35.2, altitude_m: 3000, heading: 90, velocity_ms: speed, on_ground: speed === 0 } as never]);
    layer.setInstances(b.inst, b.groups, b.models); layer.setTickTime();
    const drawn: number[] = []; asked = true;
    for (let i = 0; i < 180; i++) {
      clock += 1000 / 60;
      for (const [h, t] of [...timers]) if (t.at <= clock) { timers.delete(h); t.cb(); }
      if (turn) { m = matrix(span * (1 + i / 1e4), at); asked = true; }
      if (!asked) continue;
      asked = false; drawn.push(clock);
      layer.render(gl as never, { farZ: 1, shaderData: { variantName: 'mercator', vertexShaderPrelude: '', define: '' }, defaultProjectionData: { mainMatrix: m, fallbackMatrix: m, tileMercatorCoords: [0, 0, 1, 1], clippingPlane: [0, 0, 0, 0], projectionTransition: 0 } } as never);
    }
    const waits = timers.size; layer.onRemove(map as never, gl as never);
    assert.equal(timers.size, 0, 'nothing left waiting once it is off the map');
    return { frames: drawn.length, longest: Math.max(...drawn.slice(1).map((t, i) => t - drawn[i])), waits, px: speed / ((40075016.686 * Math.cos((35.2 * Math.PI) / 180)) / (512 * 2 ** zoom)) };
  } finally { globalThis.setTimeout = realSet; globalThis.clearTimeout = realClear; g.WebGL2RenderingContext = had; }
}

test('a still map: a plane that crosses it slowly is drawn when it has moved a quarter of a pixel, a close one on every frame', () => {
  const slow = run(100, 10.5); // 2.7 px a second
  assert.ok(slow.frames < 45 && slow.frames > 25, JSON.stringify(slow));
  assert.ok((slow.longest / 1000) * slow.px <= 0.25 + slow.px / 60 + 0.01, `never more than a quarter of a pixel and one frame at once: ${JSON.stringify(slow)}`);
  assert.ok(run(230, 13).frames >= 178, 'fast on the screen: every frame');
  assert.ok(run(0, 10.5).frames < 5, 'parked: none');
});

test('while the camera moves nothing is put off', () => { const t = run(100, 10.5, true); assert.equal(t.frames, 180); assert.equal(t.waits, 0); });

test('the labels do not keep a map awake that only has planes on it', () => {
  const src = readFileSync(new URL('./airLayer.ts', import.meta.url), 'utf8');
  assert.match(src, /this\.endLabelRest = restLabels\(map/); assert.match(src, /this\.cancelWait\?\.\(\); this\.endLabelRest\?\.\(\);/);
});
