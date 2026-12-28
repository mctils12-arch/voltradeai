import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import type { CustomRenderMethodInput, Map as MapLibreMap } from 'maplibre-gl';
import { fastestOnScreen, restLabels, waitForFrame } from './glidePace.js';
import { SAT_STRIDE, SENTINEL_SKIP } from './satBuffer.js';
import { FrameProjection } from '../glElev.js';
import { GLIDE_FRAME_SEC, GLIDE_STEP_PX, MAX_GLIDE_SEC, SatLayer, delayForSpeedSec } from './satLayer.js';

const ENOUGH = GLIDE_STEP_PX / GLIDE_FRAME_SEC;

/** A flat map looking straight down: the piece of the world `span` wide around the middle fills the screen. */
function flat(span: number): FrameProjection {
  const k = 2 / span;
  // column-major; x and y scaled around 0.5, w = 1
  const m = new Float32Array([k, 0, 0, 0, 0, -k, 0, 0, 0, 0, 0, 0, -0.5 * k, 0.5 * k, 0, 1]);
  const f = new FrameProjection();
  f.capture({ mainMatrix: m, fallbackMatrix: m } as never, 0);
  return f;
}
const sats = (...rows: number[][]) => {
  const d = new Float32Array(rows.length * SAT_STRIDE);
  rows.forEach((r, i) => d.set(r, i * SAT_STRIDE));
  return d;
};

test('fastestOnScreen: the fastest one in view, in pixels a second', () => {
  const f = flat(0.1); // 1000 px show a tenth of the world: 10,000 px to the world
  const d = sats(
    [0.5, 0.5, 5e5, 0, 0.0001, 0, 0], // 1 px/s
    [0.49, 0.5, 5e5, 0, 0, 0.0003, 0], // 3 px/s
    [0.8, 0.5, 5e5, 0, 0.0005, 0, 0], // 5 px/s, off the screen
    [0.5, 0.5, 5e5, SENTINEL_SKIP, 0.0006, 0, 0], // no real position
  );
  assert.ok(Math.abs(fastestOnScreen(d, 4, f, null, 1000, 1000, MAX_GLIDE_SEC, 100) - 3) < 0.05);
  assert.equal(fastestOnScreen(d.subarray(2 * SAT_STRIDE), 2, f, null, 1000, 1000, MAX_GLIDE_SEC, 100), 0, 'none in view');
});

test('fastestOnScreen: one that comes into view before the next pass counts already', () => {
  const f = flat(0.1);
  const outside = 0.5 + 0.05 * 1.35;
  assert.ok(fastestOnScreen(sats([outside, 0.5, 0, 0, -0.004, 0, 0]), 1, f, null, 1000, 1000, MAX_GLIDE_SEC, 100) > 0);
  assert.equal(fastestOnScreen(sats([outside, 0.5, 0, 0, 0.004, 0, 0]), 1, f, null, 1000, 1000, MAX_GLIDE_SEC, 100), 0, 'leaving');
});

test('delayForSpeedSec: never more than a quarter pixel between frames; nothing moving asks for nothing', () => {
  assert.equal(delayForSpeedSec(0), null);
  assert.equal(delayForSpeedSec(NaN), null);
  assert.equal(delayForSpeedSec(ENOUGH), 0);
  for (const v of [0.01, 0.3, 1, 5]) assert.ok(v * delayForSpeedSec(v)! <= GLIDE_STEP_PX + 1e-12);
});

test('waitForFrame: one wait per map, and the layer that needs it first sets it', () => {
  let repaints = 0;
  const live = new Map<number, { cb: () => void; ms: number }>();
  let n = 0;
  const set = (cb: () => void, ms: number) => { live.set(++n, { cb, ms }); return n; };
  const clear = (h: unknown) => { live.delete(h as number); };
  const map = { triggerRepaint: () => { repaints++; } };
  const slow = waitForFrame(map, 800, 0, set, clear);
  assert.ok(slow);
  assert.equal(waitForFrame(map, 900, 0, set, clear), null, 'a sooner one is coming');
  const fast = waitForFrame(map, 100, 0, set, clear);
  assert.deepEqual([...live.values()].map((t) => t.ms), [100], 'moved forward, not doubled');
  slow!();
  assert.equal(live.size, 1, 'calling off the one that was replaced leaves the other');
  [...live.values()][0].cb();
  assert.equal(repaints, 1);
  assert.ok(waitForFrame(map, 100, 200, set, clear), 'free again');
  fast!();
  assert.equal(live.size, 2, 'an old one cannot call off the new one');
});

// ── the layer on a still map ──

function glStub(): WebGL2RenderingContext {
  return new Proxy({} as WebGL2RenderingContext, {
    get(_t, prop) {
      const p = String(prop);
      if (p === 'getShaderParameter' || p === 'getProgramParameter') return () => true;
      if (p === 'getAttribLocation') return () => 0;
      if (p === 'getUniformLocation' || p.startsWith('create')) return () => ({});
      return () => undefined;
    },
  });
}

test('a still map with no satellite in view is left alone; one in view sets the pace; a gap is made good at once', () => {
  let now = 1000, repaints = 0;
  const timers: number[] = [];
  const map = {
    getZoom: () => 8, getCenter: () => ({ lat: 0 }), triggerRepaint: () => { repaints++; },
    getCanvas: () => ({ clientWidth: 1000, clientHeight: 1000 }),
  };
  const layer = new SatLayer({ now: () => now, setTimeoutFn: (_cb, ms) => timers.push(ms), clearTimeoutFn: () => {} });
  const gl = glStub(), f = flat(0.1);
  const args = {
    shaderData: { variantName: 'm', vertexShaderPrelude: '', define: '' },
    defaultProjectionData: { mainMatrix: f.main, fallbackMatrix: f.main, tileMercatorCoords: [0, 0, 1, 1], clippingPlane: [0, 0, 0, 0], projectionTransition: 0 },
  } as unknown as CustomRenderMethodInput;
  const pass = (row: number[]) => { layer.updatePositions(sats(row), undefined, 1); layer.setTickTime(now); };
  const away = [0.9, 0.5, 5e5, 0, 0.0001, 0, 0], inView = [0.5, 0.5, 5e5, 0, 0.0002, 0, 0];

  layer.onAdd(map as unknown as MapLibreMap, gl);
  pass(away);
  layer.render(gl, args); // the first frame of a camera: not known to be still
  assert.ok(repaints > 0);
  repaints = 0;
  layer.render(gl, args); // still
  for (let i = 0; i < 5; i++) { now += 1000; pass(away); }
  assert.equal(layer.getRenderFailed(), false);
  assert.equal(repaints, 0, 'nothing to see: no frame');
  assert.equal(timers.length, 0);

  now += 1000; pass(inView); // 2 px/s: a quarter pixel in 125 ms
  assert.equal(timers.length, 1);
  assert.ok(Math.abs(timers[0] - 125) < 2, `${timers[0]}`);
  assert.equal(repaints, 0);

  now += 60_000; pass(inView);
  assert.equal(repaints, 1, 'back after a minute: the right places at once');
});

// ── labels ──

const asMap = (m: object) => m as unknown as MapLibreMap;

function labelMap() {
  const on = new Map<string, Set<() => void>>();
  const map = {
    on: (e: string, f: () => void) => { if (!on.has(e)) on.set(e, new Set()); on.get(e)!.add(f); },
    off: (e: string, f: () => void) => { on.get(e)?.delete(f); },
    fire: (e: string) => { for (const f of on.get(e) ?? []) f(); },
    listeners: () => [...on.values()].reduce((s, v) => s + v.size, 0),
    _placementDirty: true,
    style: { pauseablePlacement: { isDone: () => true }, placement: { lastPlacementChangeTime: -1e9, fadeDuration: 150 } } as Partial<{ pauseablePlacement: { isDone(): boolean }; placement: { lastPlacementChangeTime: number; fadeDuration: number } }>,
  };
  /** a drawn frame; true when MapLibre would ask for another */
  const frame = () => { map._placementDirty = true; map.fire('render'); return map._placementDirty; };
  const round = (done = true) => { map.style.pauseablePlacement = { isDone: () => done }; };
  return { map, frame, round };
}

test('restLabels: extra label frames stop only once a round that began after the last change is through', () => {
  const { map, frame, round } = labelMap();
  let now = 0;
  const end = restLabels(asMap(map), () => now);
  assert.equal(frame(), true, 'the round that stood when we came may be old');
  round(false);
  assert.equal(frame(), true, 'under way');
  round();
  assert.equal(frame(), false, 'through: nothing left to find');
  round(false);
  assert.equal(frame(), false, 'a repeat over the same labels needs no frames of its own');
  for (const change of ['move', 'data', 'terrain', 'resize']) {
    map.fire(change);
    assert.equal(frame(), true, change);
    round();
    assert.equal(frame(), false);
  }
  map.style.placement!.lastPlacementChangeTime = now = 1000;
  assert.equal(frame(), true, 'a label fading in keeps every frame');
  now = 1151;
  assert.equal(frame(), false);
  end();
  assert.equal(map.listeners(), 0, 'nothing left behind');
});

test('restLabels: shared by the layers of one map; a MapLibre without these pieces is left as it is', () => {
  const { map } = labelMap();
  const a = restLabels(asMap(map)), b = restLabels(asMap(map));
  assert.equal(map.listeners(), 5);
  a(); a();
  assert.equal(map.listeners(), 5, 'the other still needs it');
  b();
  assert.equal(map.listeners(), 0);
  const { map: other, frame } = labelMap();
  other.style = {};
  restLabels(asMap(other));
  assert.equal(frame(), true);
});

test('MapLibre still has the pieces restLabels() reads, in the order it needs', () => {
  const src = readFileSync(createRequire(import.meta.url).resolve('maplibre-gl/dist/maplibre-gl-dev.js'), 'utf8');
  const render = src.slice(src.indexOf('    _render(paintStartTimeStamp) {'));
  const at = (s: string) => { const i = render.indexOf(s); assert.ok(i > 0, s); return i; };
  assert.ok(at('this._placementDirty = ') < at("this.fire(new symbol_layout.Event('render'))"));
  assert.ok(at("this.fire(new symbol_layout.Event('render'))") < at('const somethingDirty = this._sourcesDirty || this._styleDirty || this._placementDirty;'));
  assert.ok(src.includes('return !this.pauseablePlacement.isDone() || this.placement.hasTransitions(now());'));
  assert.ok(src.includes('now - this.lastPlacementChangeTime < this.fadeDuration'));
});
