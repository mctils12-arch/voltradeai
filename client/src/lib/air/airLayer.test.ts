// True-altitude aircraft — EARTH TWIN E3. Pins the silhouette geometry, the
// instance-building honesty, CPU picking, and the shader contract (same
// pinning discipline as satLayer.test.ts/modelLayer.test.ts).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  AIR_3D_MIN_ZOOM,
  AIR_INST_STRIDE,
  AIR_BAND,
  AIR_SHAPE,
  AIR_SILHOUETTES,
  PLANE_SILHOUETTE,
  shapeForCategory,
  buildAircraftInstances,
  pickNearestAircraft,
  pickNearestAircraftScreen,
  AIR_VERT_SRC,
  AirLayer,
  climbRatio,
  AIR_MAX_CLIMB,
  AIR_MAX_DESCENT,
  onSurface,
  AIR_DIR_STEP_M,
  AIR_WORLD_GLSL,
  AIR_MESHES,
  AIR_MESH_STRIDE,
  AIR_SHADE,
  AIR_PITCH_EXAGGERATION,
  AIR_MAX_PITCH_DISPLAY_DEG,
  airAttitudeFrame,
} from './airLayer.js';
import { readFileSync } from 'node:fs';
import { MAX_AIR_GLIDE_SEC } from './airGlide.js';
import { lonLatToMercator } from '../orbital/satBuffer.js';
import { mercatorToSphere } from '../orbital/occlusion.js';
import { OCCLUSION_RADIUS } from '../orbital/occlusion.js';

test('silhouettes: every class shape is whole triangles within the declared extent', () => {
  assert.equal(AIR_SILHOUETTES.length, 5, 'one shape per AIR_SHAPE code');
  assert.equal(AIR_SILHOUETTES[AIR_SHAPE.DEFAULT], PLANE_SILHOUETTE, 'DEFAULT is the generic airliner');
  for (const [si, sil] of AIR_SILHOUETTES.entries()) {
    assert.equal(sil.length % 6, 0, `shape ${si}: x,y pairs in whole triangles`);
    assert.ok(sil.length / 6 >= 5, `shape ${si}: enough triangles to read as a form`);
    for (let i = 0; i < sil.length; i++) {
      assert.ok(Math.abs(sil[i]) <= 0.62 + 1e-6, `shape ${si} vertex ${i} within the declared extent (float32 storage)`);
    }
  }
});

test('shapeForCategory: decodes only the documented ADS-B emitter categories, never guesses', () => {
  assert.equal(shapeForCategory('A1'), AIR_SHAPE.LIGHT);
  assert.equal(shapeForCategory('A5'), AIR_SHAPE.HEAVY);
  assert.equal(shapeForCategory('A6'), AIR_SHAPE.PERF);
  assert.equal(shapeForCategory('A7'), AIR_SHAPE.ROTOR);
  for (const c of ['A2', 'A3', 'A4', 'B1', 'C2', '', null, undefined, 'a5-junk']) {
    assert.equal(shapeForCategory(c as any), AIR_SHAPE.DEFAULT, `${c} stays the generic form`);
  }
  assert.equal(shapeForCategory('a7'), AIR_SHAPE.ROTOR, 'case-insensitive on the raw feed value');
});

test('buildAircraftInstances: fields map through, bands match the 2D ALT_COLOR semantics, junk rows skipped', () => {
  const { inst, rows } = buildAircraftInstances([
    { lon: -100, lat: 40, altitude_m: 11000, heading: 90, on_ground: false },
    { lon: 10, lat: 50, altitude_m: 1200, heading: 270, on_ground: false },
    { lon: 0, lat: 0, altitude_m: 5000, heading: 10, on_ground: true },
    { lon: null, lat: 40 },                       // no position → skipped
    { lon: 20, lat: 89 },                          // beyond mercator → skipped
    { lon: 30, lat: 30, altitude_m: -200, heading: null }, // negative baro clamps to 0
  ]);
  assert.equal(rows.length, 4);
  assert.equal(inst.length, 4 * AIR_INST_STRIDE);
  const m0 = lonLatToMercator(-100, 40);
  assert.ok(Math.abs(inst[0] - m0.x) < 1e-7 && Math.abs(inst[1] - m0.y) < 1e-7);
  assert.equal(inst[2], 11000);
  assert.equal(inst[3], 90);
  assert.equal(inst[4], AIR_BAND.CRUISE);
  assert.equal(inst[1 * AIR_INST_STRIDE + 4], AIR_BAND.LOW, '<3000m = low band (amber)');
  assert.equal(inst[2 * AIR_INST_STRIDE + 2], 0, 'on-ground renders at 0 regardless of reported alt');
  assert.equal(inst[2 * AIR_INST_STRIDE + 4], AIR_BAND.GROUND);
  assert.equal(inst[3 * AIR_INST_STRIDE + 2], 0, 'negative baro clamps to 0, never below the surface');
  assert.equal(inst[3 * AIR_INST_STRIDE + 3], 0, 'null heading renders north-up, not NaN');
});

test('buildAircraftInstances: stable shape sort → contiguous draw groups, rows stay pick-aligned', () => {
  const { inst, rows, groups } = buildAircraftInstances([
    { lon: 1, lat: 1, altitude_m: 100, category: 'A7' },   // rotor
    { lon: 2, lat: 2, altitude_m: 200, category: null },   // default
    { lon: 3, lat: 3, altitude_m: 300, category: 'A5' },   // heavy
    { lon: 4, lat: 4, altitude_m: 400 },                   // default
    { lon: 5, lat: 5, altitude_m: 500, category: 'A5' },   // heavy
  ]);
  assert.deepEqual(groups.map((g) => g.shape), [AIR_SHAPE.DEFAULT, AIR_SHAPE.HEAVY, AIR_SHAPE.ROTOR], 'ascending shape codes');
  assert.deepEqual(groups.map((g) => g.count), [2, 2, 1]);
  assert.deepEqual(groups.map((g) => g.start), [0, 2, 4], 'contiguous ranges covering every instance');
  // stable within a shape: the two defaults keep input order (lon 2 then 4)
  assert.deepEqual(rows.map((r) => r.lon), [2, 4, 3, 5, 1]);
  // rows[i] still describes instance i (CPU picking depends on it)
  for (let i = 0; i < rows.length; i++) {
    assert.equal(inst[i * AIR_INST_STRIDE + 2], (rows[i].altitude_m as number), `row ${i} aligned with its instance`);
    assert.equal(inst[i * AIR_INST_STRIDE + 5], shapeForCategory(rows[i].category), 'shape stored in the record');
  }
});

test('pickNearestAircraft: nearest within tolerance, honest miss outside it', () => {
  const { inst } = buildAircraftInstances([
    { lon: -100, lat: 40, altitude_m: 10000, heading: 0 },
    { lon: -100.001, lat: 40.001, altitude_m: 9000, heading: 0 },
    { lon: 50, lat: -20, altitude_m: 8000, heading: 0 },
  ]);
  const m = lonLatToMercator(-100.0008, 40.0008);
  const hit = pickNearestAircraft(inst, m.x, m.y, 0.0001);
  assert.equal(hit, 1, 'nearest of the pair wins');
  assert.equal(pickNearestAircraft(inst, 0.9, 0.9, 1e-7), -1, 'nothing close = honest miss');
  assert.equal(pickNearestAircraft(null, 0, 0, 1), -1);
});

test('shader contract: altitude-aware projection, GLOBE-guarded cull identical to the orbital layers, world-space heading, pixel-constant size measured at the anchor', () => {
  const src = AIR_VERT_SRC('/* prelude stub */', '#define GLOBE');
  assert.ok(src.includes('vtNear3D(d, altM)') && src.includes('vec2 d = vec2(a_inst.x - u_vtRef.x, a_inst.y - u_vtRef.y) + a_vel * u_dtSec;'),
    'anchor = GLIDED position + REAL altitude (terrain-exaggeration matched, drop-line fraction)');
  // GLIDE contract (the satLayer shader-glide pattern): dead-reckoned
  // anchor = poll position + broadcast velocity × capped elapsed seconds,
  // antimeridian-wrapped and pole-clamped; the far-side cull tests the
  // GLIDED position (cull where drawn, not where polled).
  assert.ok(src.includes('fract(a_inst.x + a_vel.x * u_dtSec)'), 'X glides and wraps the antimeridian');
  assert.ok(src.includes('clamp(a_inst.y + a_vel.y * u_dtSec, 0.0, 1.0)'), 'Y glides and clamps at the poles');
  assert.ok(src.includes('projectToSphere(g_xy)'), 'far-side cull uses the glided position');
  // vtProjElev (2026-07-20) adds a second GLOBE guard — collect ALL guarded
  // blocks; the invariant (globe symbols never leak outside a guard) stands
  const __guards = Array.from(src.matchAll(/#ifdef GLOBE[\s\S]*?#endif/g)).map((m) => m[0]);
  const __guarded = __guards.join('\n');
  const __outside = src.replace(/#ifdef GLOBE[\s\S]*?#endif/g, '');
  const outside = __outside;
  for (const sym of ['u_projection_clipping_plane', 'u_projection_transition', 'projectToSphere', 'GLOBE_RADIUS']) {
    assert.ok(__guarded.includes(sym) && !outside.includes(sym),
      `${sym} contained in the GLOBE guard`);
  }
  const r2 = (OCCLUSION_RADIUS * OCCLUSION_RADIUS).toFixed(6);
  assert.ok(src.includes(r2), 'cull radius² matches ./occlusion');
  // 2026-10-14: the heading is laid out in WORLD space (map-aligned by
  // construction, the icon-rotation-alignment: map parity) — the map bearing
  // is no longer an input at all, so a camera turn cannot rotate the plane
  assert.ok(src.includes('vec3 fwdW = vec3(sin(h) * cos(g), cos(h) * cos(g), sin(g));'),
    'nose = broadcast track in world east/north, pitched by the flight-path angle');
  assert.ok(!src.includes('u_bearing'), 'no map-bearing input: heading cannot depend on the camera');
  // pixel-constant size: px per metre measured AT the anchor from projected
  // east/north steps (replaces the screen-space `* anchor.w` offset)
  assert.ok(src.includes('pxPerM = max(pxPerM, length((e.xy / e.w - an) * viewportPx * 0.5) / stepM)'),
    'east step measures the on-screen scale at the anchor');
  assert.ok(src.includes('pxPerM = max(pxPerM, length((n.xy / n.w - an) * viewportPx * 0.5) / stepM)'),
    'north step too (one is foreshortened under pitch, never both)');
  // drop-line contract: altitude scales by the per-vertex fraction and the
  // ground end fades — silhouettes (altFrac 1) keep full altitude + alpha
  assert.ok(src.includes('mix(min(a_climb, a_inst.z), a_inst.z, a_altFrac) * u_altScale'), 'from the ground under the plane up to it; a mesh is wholly at its height');
  assert.ok(src.includes('mix(0.25, 1.0, a_altFrac)'), 'line fades toward the surface end');
});

test('cull runs through the WHOLE globe↔mercator transition; disabled only at full mercator / degenerate plane', () => {
  // 2026-08-01: same defect class satLayer v1.0.563 fixed for satellites —
  // the transition is zoom-driven and PERSISTENT (a camera parked at
  // ~100-250km sits mid-blend indefinitely), where the old full-globe-only
  // gate (> 0.999) let far-side aircraft draw as faint ghosts.
  const src = AIR_VERT_SRC('/* prelude stub */', '#define GLOBE');
  assert.ok(
    src.includes('u_projection_transition > 0.0 && u_projection_clipping_plane.w < 0.0'),
    'gated to any globe-ness with a valid clipping plane',
  );
  assert.ok(
    !src.includes('u_projection_transition > 0.999 && u_projection_clipping_plane.w < 0.0'),
    'the old full-globe-only cull gate must be gone',
  );
});

test('API smoke (no GL): counts, zoom gate semantics, no-instance render is a no-op', () => {
  const layer = new AirLayer();
  assert.equal(layer.getCounts().total, 0);
  const { inst } = buildAircraftInstances([{ lon: 0, lat: 0, altitude_m: 10000, heading: 0 }]);
  layer.setInstances(inst);
  assert.equal(layer.getCounts().total, 1);
  assert.equal(layer.getCounts().drawn, false, 'no map bound → zoom 0 → below the split, not drawn');
  layer.setInstances(null);
  assert.equal(layer.getCounts().total, 0);
  const explodingGl = new Proxy({}, { get() { throw new Error('gl touched with no instances'); } });
  layer.render(explodingGl as any, {} as any);
  assert.equal(layer.getRenderFailed(), false);
  assert.ok(AIR_3D_MIN_ZOOM >= 6 && AIR_3D_MIN_ZOOM <= 12, 'hand-off in the regional-zoom band');
});

test('hand-off zoom is FRACTIONAL — integer maxzoom creates a vanish dead band (2026-07-18 regression)', () => {
  // MapLibre's worker skips symbol buckets in tiles whose integer zoom >=
  // the layer's maxzoom, while the tile cover switches to that integer
  // level ~0.05 below it: an integer hand-off leaves a [N-0.05, N) band
  // with NO icons and NO 3D silhouettes (drive-reproduced at [7.95, 8)).
  const frac = AIR_3D_MIN_ZOOM - Math.floor(AIR_3D_MIN_ZOOM);
  assert.ok(frac > 0, 'strictly above its integer tile level, or z-N tiles carry no icon buckets');
  assert.ok(frac <= 0.5, 'a hair above — the hand-off stays "at z8" as designed');
});

test('glide packing: broadcast velocity → merc-per-second fields; frozen rows pack 0', () => {
  const { inst } = buildAircraftInstances([
    { lon: 0, lat: 0, altitude_m: 10000, heading: 90, velocity_ms: 250 },   // due east at the equator
    { lon: 0, lat: 0, altitude_m: 0, heading: 90, velocity_ms: 250, on_ground: true }, // ground → frozen
    { lon: 0, lat: 0, altitude_m: 8000, heading: null, velocity_ms: 250 },  // no track → frozen
    { lon: 0, lat: 0, altitude_m: 8000, heading: 90, velocity_ms: null },   // no speed → frozen
  ]);
  const vx = inst[6], vy = inst[7];
  assert.ok(vx > 0, 'eastbound velX positive');
  assert.ok(Math.abs(vy) < 1e-9, 'due-east at the equator: no Y drift');
  // 250 m/s eastward = 250/40075017 of the world circumference per second
  assert.ok(Math.abs(vx - 250 / 40_075_017) / (250 / 40_075_017) < 0.01, 'velX magnitude ≈ ground speed');
  for (const i of [1, 2, 3]) {
    assert.equal(inst[i * AIR_INST_STRIDE + 6], 0, `frozen row ${i}: velX 0 (never a guessed vector)`);
    assert.equal(inst[i * AIR_INST_STRIDE + 7], 0, `frozen row ${i}: velY 0`);
  }
});

test('pick agrees with the glided pixels: dtSec moves the pick point exactly like the shader', () => {
  const { inst } = buildAircraftInstances([
    { lon: -100, lat: 40, altitude_m: 10000, heading: 90, velocity_ms: 250 },
  ]);
  const base = lonLatToMercator(-100, 40);
  const glided = { x: base.x + inst[6] * 20, y: base.y + inst[7] * 20 };
  assert.ok(Math.abs(glided.x - base.x) > 1e-6, '20s at 250 m/s is a real displacement in mercator');
  assert.equal(pickNearestAircraft(inst, glided.x, glided.y, 1e-7, 20), 0, 'glided pick hits at the drawn spot');
  assert.equal(pickNearestAircraft(inst, glided.x, glided.y, 1e-7, 0), -1, 'unglided pick misses the drawn spot');
  assert.equal(pickNearestAircraft(inst, base.x, base.y, 1e-7, 0), 0, 'dt 0 = the pre-glide behavior');
});

test('glide anchor + repaint tick: honest cap, unwired = pre-glide behavior', () => {
  let t = 1000;
  const layer = new AirLayer({ now: () => t });
  assert.equal(layer.getGlideDtSec(), 0, 'unwired layer glides zero');
  layer.setTickTime();
  t += 5000;
  assert.equal(layer.getGlideDtSec(), 5, 'elapsed seconds since the anchor');
  t += 60_000;
  assert.equal(layer.getGlideDtSec(), 25, 'clamps at MAX_AIR_GLIDE_SEC — past a missed poll the display freezes');
  // glideRepaintTick without a map/instances is a safe no-op (parent may
  // tick before the first payload)
  layer.glideRepaintTick();
});

test('pickNearestAircraftScreen: altitude displacement respected (the 45°-tilt click fix)', () => {
  const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const { inst } = buildAircraftInstances([
    { lon: -90, lat: 30, altitude_m: 0, heading: 0, on_ground: true },
    { lon: -90, lat: 30, altitude_m: 12_000, heading: 0 }, // same ground point, at cruise
  ]);
  const W = 1000, H = 1000;
  const project = (i: number) => {
    const p = mercatorToSphere(inst[i * AIR_INST_STRIDE], inst[i * AIR_INST_STRIDE + 1], inst[i * AIR_INST_STRIDE + 2]);
    return [((p[0] + 1) / 2) * W, ((1 - p[1]) / 2) * H];
  };
  const sHigh = project(1), sGround = project(0);
  assert.ok(Math.hypot(sHigh[0] - sGround[0], sHigh[1] - sGround[1]) > 0.5, 'they render apart');
  assert.equal(pickNearestAircraftScreen(inst, I, sHigh[0], sHigh[1], W, H, 0.4), 1, 'the airborne plane under the cursor wins');
  assert.equal(pickNearestAircraftScreen(inst, I, sGround[0], sGround[1], W, H, 0.4), 0);
  assert.equal(pickNearestAircraftScreen(inst, I, 5, 5, W, H, 2), -1, 'far from both = honest miss');
  assert.equal(pickNearestAircraftScreen(null, I, 0, 0, W, H, 10), -1);
});

test('buildAircraftInstances displayAlt hook: caller owns the vertical datum; band stays RAW altitude (2026-07-21)', () => {
  // AGL-style hook (flat map): subtract a fake 1600m ground
  const { inst } = buildAircraftInstances(
    [
      { lon: -104.7, lat: 39.85, altitude_m: 1650, heading: 0, on_ground: false }, // 50m AGL over Denver
      { lon: -104.7, lat: 39.85, altitude_m: 11000, heading: 0, on_ground: false }, // cruise
      { lon: -104.7, lat: 39.85, altitude_m: 1600, heading: 0, on_ground: true },  // parked
    ],
    { displayAlt: (altM, _lon, _lat, onGround) => (onGround ? 0 : Math.max(0, altM - 1600)) },
  );
  assert.equal(inst[2], 50, 'near-ground plane renders 50m above the flat plane, not 1650m MSL');
  assert.equal(inst[AIR_INST_STRIDE + 2], 9400, 'cruise plane at MSL minus ground');
  assert.equal(inst[2 * AIR_INST_STRIDE + 2], 0, 'parked plane sits ON the flat plane');
  // BAND uses RAW broadcast altitude, not the display value: 11000m stays
  // CRUISE even though a hostile hook could map it low
  const { inst: i2 } = buildAircraftInstances(
    [{ lon: 0, lat: 0, altitude_m: 11000, heading: 0, on_ground: false }],
    { displayAlt: () => 100 },
  );
  assert.equal(i2[2], 100, 'display z from the hook');
  assert.equal(i2[4], 2, 'band stays CRUISE (raw 11000m) — color meaning never moves with display');
  // clamp: a hook returning negative display never sinks below the plane
  const { inst: i3 } = buildAircraftInstances(
    [{ lon: 0, lat: 0, altitude_m: 500, heading: 0, on_ground: false }],
    { displayAlt: () => -200 },
  );
  assert.equal(i3[2], 0, 'display z clamped at the surface');
});

test('overload tick-skip: half cadence while deviceTier reports overload, full when calm (2026-07-21 GPU-death work)', async () => {
  const { setOverloaded } = await import('../deviceTier.js');
  let t = 1000;
  let repaints = 0;
  const layer = new AirLayer({ now: () => t });
  const { inst } = buildAircraftInstances([
    { lon: 0, lat: 0, altitude_m: 8000, heading: 90, velocity_ms: 250 },
  ]);
  (layer as any).map = { getZoom: () => 10, triggerRepaint: () => { repaints++; }, getCenter: () => ({ lat: 0 }) };
  layer.setInstances(inst);
  layer.setTickTime();
  const base = repaints;
  for (let i = 0; i < 4; i++) layer.glideRepaintTick();
  assert.equal(repaints - base, 4, 'calm device: every tick repaints');
  setOverloaded(true);
  try {
    const b2 = repaints;
    for (let i = 0; i < 4; i++) layer.glideRepaintTick();
    assert.equal(repaints - b2, 2, 'overloaded device: alternate ticks skipped');
  } finally {
    setOverloaded(false);
  }
  const b3 = repaints;
  for (let i = 0; i < 4; i++) layer.glideRepaintTick();
  assert.equal(repaints - b3, 4, 'flag cleared: full cadence returns');
});

// ── terrain-saturation gate (repair 2026-07-31) ─────────────────────────────
// Probe-proven: an active terrain mesh multiplies every forced frame ~7-10x;
// once the governor flags overload, parity-halving cannot create idle time
// (a single frame outlasts 2+ tick periods). The tick must force ZERO glide
// frames while overloaded+terrain hold — and keep FULL glide on healthy
// machines with terrain on (the gate must never dim a machine that can cope).
test('glideRepaintTick: overloaded+terrain forces zero frames; overloaded alone parity-halves; healthy terrain keeps full glide', async () => {
  const { setOverloaded } = await import('../deviceTier.js');
  const drive = (terrain: boolean, overloaded: boolean, ticks = 8): number => {
    let t = 1_000_000;
    let repaints = 0;
    const map: any = {
      getZoom: () => AIR_3D_MIN_ZOOM + 1,
      getTerrain: () => (terrain ? { source: 'dem' } : null),
      triggerRepaint: () => { repaints++; },
    };
    const layer = new AirLayer({ now: () => t });
    layer.onAdd(map, {} as any);
    layer.setInstances(new Float32Array(AIR_INST_STRIDE)); // one plane
    layer.setTickTime(t);
    repaints = 0; // setInstances/setTickTime each repaint once — not the tick's doing
    setOverloaded(overloaded);
    try {
      for (let i = 0; i < ticks; i++) { t += 300; layer.glideRepaintTick(); }
    } finally { setOverloaded(false); }
    return repaints;
  };
  assert.equal(drive(true, true), 0, 'overloaded + terrain: zero forced frames — saturation gate');
  assert.equal(drive(true, false), 8, 'healthy machine keeps full glide under terrain');
  assert.equal(drive(false, true), 4, 'overloaded without terrain: parity halving unchanged');
  assert.equal(drive(false, false), 8, 'baseline: every tick repaints');
});

// ── PATH-FOLLOWING NOSE (2026-10-13, owner report: the plane icon turned as
// the camera panned/tilted instead of following its path, and never showed
// climbs or descents) ─────────────────────────────────────────────────────
test('climbRatio: broadcast vertical rate / ground speed, clamped; unknown or ground = level, never guessed', () => {
  assert.equal(climbRatio(10, 100), 0.1, 'climbing 10 m/s at 100 m/s');
  assert.equal(climbRatio(-4, 80), -0.05, 'descending keeps its sign');
  assert.equal(climbRatio(30, 90), AIR_MAX_CLIMB, 'a steep climb shows 15°');
  assert.equal(climbRatio(-15, 80), -AIR_MAX_DESCENT, 'a steep descent shows 7°');
  assert.equal(climbRatio(-19.03, 44.2), 0, '-3,746 fpm at 86 kt cannot be true: level (AAL1969 at Charlotte, 2026-12-28)');
  assert.equal(climbRatio(50, 60), 0);
  assert.equal(climbRatio(null, 100), 0, 'no vertical rate broadcast');
  assert.equal(climbRatio(5, null), 0, 'no ground speed');
  assert.equal(climbRatio(5, 0.5), 0, 'hovering / near-zero speed has no defined path angle');
  assert.equal(climbRatio(5, 100, true), 0, 'on the ground');
  assert.equal(climbRatio(Number.NaN, 100), 0);
});

test('onSurface: the plane\'s own word, or a height and a speed only a plane on the ground has', () => {
  assert.equal(onSurface({ flag: true, altM: 3000, gsMs: 200 }), true);
  assert.equal(onSurface({ altM: 0, groundM: 228, gsMs: 44 }), true, 'a recorded ground fix is stored as height 0');
  assert.equal(onSurface({ altM: 0, groundM: null, gsMs: null }), true);
  assert.equal(onSurface({ altM: 232, groundM: 228, gsMs: 9 }), true, 'taxiing');
  assert.equal(onSurface({ altM: 250, groundM: 228, gsMs: 65 }), false, 'over the threshold');
  assert.equal(onSurface({ altM: 0, groundM: 2, gsMs: 130 }), false, 'low over the sea, fast');
  assert.equal(onSurface({ altM: null, groundM: 228, gsMs: 0 }), false, 'no height: never guessed');
});

test('buildAircraftInstances: climb packs at [8] from vertical_rate_ms / velocity_ms', () => {
  const { inst } = buildAircraftInstances([
    { lon: 0, lat: 0, altitude_m: 3000, heading: 90, velocity_ms: 100, vertical_rate_ms: 10 },
    { lon: 0, lat: 0, altitude_m: 3000, heading: 90, velocity_ms: 100 },
  ]);
  assert.equal(AIR_INST_STRIDE, 10);
  assert.ok(Math.abs(inst[8] - 0.1) < 1e-6, 'climbing row');
  assert.equal(inst[AIR_INST_STRIDE + 8], 0, 'no rate broadcast -> level');
  assert.equal(inst[3], 90, 'heading stays at [3]');
});

test('shader contract: the mesh is laid out in WORLD space along the track and flight-path angle, then projected per vertex', () => {
  const src = AIR_VERT_SRC('/* prelude stub */', '');
  assert.ok(src.includes(AIR_WORLD_GLSL), 'the shared world-space vertex function is compiled in');
  assert.ok(src.includes('gl_Position = airWorldVertex(anchor, d, altM, a_inst.w, a_climb, a_local.xyz,'),
    'every vertex goes through airWorldVertex with the glided anchor, track heading and climb');
  // the GLSL frame is airAttitudeFrame line for line
  assert.ok(AIR_WORLD_GLSL.includes('vec3 rightW = vec3(cos(h), -sin(h), 0.0);'), 'wings stay level');
  assert.ok(AIR_WORLD_GLSL.includes('vec3 upW = vec3(-sin(h) * sin(g), -cos(h) * sin(g), cos(g));'));
  assert.ok(AIR_WORLD_GLSL.includes(`clamp(atan(climb) * mix(${AIR_PITCH_EXAGGERATION.toFixed(2)}, 1.0, smoothstep(60.0, 180.0, 2.0 * pxPerUnit)), -radians(${AIR_MAX_PITCH_DISPLAY_DEG.toFixed(1)}), radians(${AIR_MAX_PITCH_DISPLAY_DEG.toFixed(1)}))`),
    'pitch = exaggerated flight-path angle, clamped');
  assert.ok(AIR_WORLD_GLSL.includes('vec2 vd = d + vec2(o.x, -o.y) / mPerMerc;'), 'north is -y in mercator');
  assert.ok(AIR_WORLD_GLSL.includes('return vtNear3D(vd, altM + o.z);'),
    'each vertex projected exactly like the anchor (same function, same datum)');
  assert.ok(src.includes('v_color.rgb *= a_local.w'), 'face shading from the mesh');
});

// ── WORLD-SPACE ATTITUDE (2026-10-14, owner report: "the nose ... changes as
// I move around ... show a nose up or nose down") ──────────────────────────
test('airAttitudeFrame: orthonormal; nose = track; climb pitches the nose up, descent down; no camera input', () => {
  assert.equal(airAttitudeFrame.length, 2, 'heading and climb only: nothing about the camera');
  const len = (v: number[]) => Math.hypot(v[0], v[1], v[2]);
  const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  for (const [hdg, c] of [[0, 0], [90, 0], [225, 0.1], [33, -0.06], [300, 2]]) {
    const f = airAttitudeFrame(hdg, c);
    for (const v of [f.fwd, f.right, f.up]) assert.ok(Math.abs(len(v) - 1) < 1e-12);
    assert.ok(Math.abs(dot(f.fwd, f.right)) < 1e-12 && Math.abs(dot(f.fwd, f.up)) < 1e-12 && Math.abs(dot(f.right, f.up)) < 1e-12);
    assert.equal(f.right[2], 0, 'wings level');
  }
  const north = airAttitudeFrame(0, 0).fwd, east = airAttitudeFrame(90, 0).fwd;
  assert.ok(Math.abs(north[1] - 1) < 1e-12 && Math.abs(east[0] - 1) < 1e-12, 'nose along the broadcast track');
  const climb = airAttitudeFrame(90, 0.05), desc = airAttitudeFrame(90, -0.05);
  assert.ok(climb.fwd[2] > 0 && desc.fwd[2] < 0, 'nose up climbing, down descending');
  const shown = (Math.asin(climb.fwd[2]) * 180) / Math.PI;
  assert.ok(Math.abs(shown - (Math.atan(0.05) * 180 / Math.PI) * AIR_PITCH_EXAGGERATION) < 1e-9, 'exaggerated, stated');
  assert.ok(Math.abs((Math.asin(airAttitudeFrame(90, 0.05, 200).fwd[2]) * 180) / Math.PI - (Math.atan(0.05) * 180) / Math.PI) < 1e-9, 'up close the true angle');
  assert.ok(Math.abs((Math.asin(airAttitudeFrame(0, 2).fwd[2]) * 180) / Math.PI - AIR_MAX_PITCH_DISPLAY_DEG) < 1e-9, 'clamped');
  assert.equal(airAttitudeFrame(0, 0).fwd[2], 0, 'level / unknown = level');
});

// A real perspective camera (look-at + perspective, metres around the plane)
// at many bearings and tilts: the projected nose must lie along the projected
// flight path. This is the property the owner tests by moving the camera.
function cameraProject(bearingDeg: number, pitchDeg: number, distM: number) {
  const b = (bearingDeg * Math.PI) / 180, t = (pitchDeg * Math.PI) / 180;
  // camera sits "behind" the bearing direction, raised by the tilt
  const eye = [-Math.sin(b) * Math.sin(t) * distM, -Math.cos(b) * Math.sin(t) * distM, Math.cos(t) * distM];
  const sub = (a: number[], c: number[]) => [a[0] - c[0], a[1] - c[1], a[2] - c[2]];
  const cross = (a: number[], c: number[]) => [a[1] * c[2] - a[2] * c[1], a[2] * c[0] - a[0] * c[2], a[0] * c[1] - a[1] * c[0]];
  const norm = (a: number[]) => { const l = Math.hypot(a[0], a[1], a[2]); return [a[0] / l, a[1] / l, a[2] / l]; };
  const zc = norm(sub(eye, [0, 0, 0]));
  const worldUp = Math.abs(zc[2]) > 0.999 ? [Math.sin(b), Math.cos(b), 0] : [0, 0, 1];
  const xc = norm(cross(worldUp, zc));
  const yc = cross(zc, xc);
  const f = 1 / Math.tan((36.87 * Math.PI) / 360);
  return (p: number[]) => {
    const d = sub(p, eye);
    const x = d[0] * xc[0] + d[1] * xc[1] + d[2] * xc[2];
    const y = d[0] * yc[0] + d[1] * yc[1] + d[2] * yc[2];
    const z = d[0] * zc[0] + d[1] * zc[1] + d[2] * zc[2];
    return [(f * x) / -z, (f * y) / -z];
  };
}

test('projected nose follows the projected flight path at every bearing and tilt (level and climbing)', () => {
  const mesh = AIR_MESHES[AIR_SHAPE.DEFAULT];
  let noseY = -Infinity, tailY = Infinity, tipOnAxis = false;
  for (let i = 0; i < mesh.length; i += AIR_MESH_STRIDE) {
    noseY = Math.max(noseY, mesh[i + 1]); tailY = Math.min(tailY, mesh[i + 1]);
  }
  for (let i = 0; i < mesh.length; i += AIR_MESH_STRIDE) {
    if (mesh[i + 1] === noseY && mesh[i] === 0 && mesh[i + 2] === 0) tipOnAxis = true;
  }
  assert.ok(tipOnAxis, 'the nose tip is a mesh vertex on the aircraft axis');
  const unitM = 100;
  for (const hdg of [0, 72, 186, 290]) {
    for (const climb of [0, 0.12, -0.05]) {
      const f = airAttitudeFrame(hdg, climb);
      const at = (lx: number, ly: number, lz: number) =>
        [0, 1, 2].map((k) => (lx * f.right[k] + ly * f.fwd[k] + lz * f.up[k]) * unitM);
      const nose = at(0, noseY, 0);
      const tail = at(0, tailY, 0); // tail centre: the keel's mid-height at the tail
      const pathAhead = f.fwd.map((v) => v * unitM * 3);  // the DRAWN path direction
      for (const bearing of [0, 45, 135, 250]) {
        for (const tilt of [0.5, 30, 60, 80]) {
          const proj = cameraProject(bearing, tilt, 20_000);
          const pn = proj(nose), pt = proj(tail), p0 = proj([0, 0, 0]), pa = proj(pathAhead);
          const a1 = Math.atan2(pn[1] - pt[1], pn[0] - pt[0]);
          const a2 = Math.atan2(pa[1] - p0[1], pa[0] - p0[0]);
          let d = Math.abs(a1 - a2) % (2 * Math.PI);
          if (d > Math.PI) d = 2 * Math.PI - d;
          assert.ok(d < 1e-3, `hdg ${hdg} climb ${climb} bearing ${bearing} tilt ${tilt}: nose off path by ${(d * 180 / Math.PI).toFixed(3)}°`);
        }
      }
    }
  }
});

test('AIR_MESHES: one 3D mesh per class, planform at z=0 plus a vertical keel and fin', () => {
  assert.equal(AIR_MESHES.length, AIR_SILHOUETTES.length);
  assert.equal(AIR_MESH_STRIDE, 4);
  for (const [si, m] of AIR_MESHES.entries()) {
    assert.equal(m.length % (3 * AIR_MESH_STRIDE), 0, `class ${si}: whole triangles`);
    const verts = m.length / AIR_MESH_STRIDE;
    let flat = 0, above = 0;
    for (let i = 0; i < m.length; i += AIR_MESH_STRIDE) {
      if (m[i + 2] === 0 && m[i + 3] === AIR_SHADE.TOP) flat++;
      if (m[i + 2] > 0) above++;
      assert.ok(m[i + 3] > 0 && m[i + 3] <= 1, 'shade in (0, 1]');
      if (m[i + 3] !== AIR_SHADE.TOP) assert.equal(m[i], 0, 'keel and fin lie in the centre plane');
    }
    assert.equal(flat, AIR_SILHOUETTES[si].length / 2, 'the whole top-view silhouette is the planform');
    assert.ok(above >= 3 && verts > flat, 'side-on area exists (keel + fin): visible from a tilted camera');
  }
});

test('fallback frame equals the old bearing rotation (straight-down views are unchanged)', () => {
  // mirror of the shader's frame build: old rotation vs fwd/right basis
  for (const [heading, bearing] of [[0, 0], [90, 0], [270, 45], [33, -120]]) {
    const rot = ((heading - bearing) * Math.PI) / 180;
    const c = Math.cos(rot), s = Math.sin(rot);
    const fwd = [s, c];
    for (const [x, y] of [[1, 0], [0, 1], [0.3, -0.7]]) {
      const oldP = [x * c + y * s, -x * s + y * c];
      const newP = [x * fwd[1] + y * fwd[0], -x * fwd[0] + y * fwd[1]];
      assert.ok(Math.abs(oldP[0] - newP[0]) < 1e-12 && Math.abs(oldP[1] - newP[1]) < 1e-12, `h${heading} b${bearing}`);
    }
  }
});

// Owner 2026-12-06: the page "backtracks" when they return to it. The SELECTED
// plane slid (planeMotion rule 2b fixes it); these pin that every OTHER plane
// already snaps: its drawn position is the instance + velocity x the layer's
// glide seconds, the glide is capped while away (nothing replays the gap), and
// the first payload after return re-anchors it at the new fix.
for (const [label, gapMs] of [['30 min', 30 * 60_000], ['2 h', 2 * 3_600_000], ['12 h', 12 * 3_600_000]] as const) {
  test(`non-selected planes after a ${label} hidden tab: held while away, ON the new fix at the first frame after it`, () => {
    let t = 1000;
    const layer = new AirLayer({ now: () => t });
    const row = { lon: -97, lat: 36, altitude_m: 10_000, heading: 90, velocity_ms: 230 };
    const a = buildAircraftInstances([row]).inst;
    layer.setInstances(a);
    layer.setTickTime();
    // drawn = instance + velocity x glide seconds, exactly as the shader computes it
    const drawn = (inst: Float32Array) => {
      const dt = layer.getGlideDtSec();
      return [inst[0] + inst[6] * dt, inst[1] + inst[7] * dt];
    };
    t += gapMs; // hidden: no payload
    assert.equal(layer.getGlideDtSec(), MAX_AIR_GLIDE_SEC, 'capped while away: the gap is never replayed');
    // the first payload after return: the plane flew on
    const flownM = 230 * (gapMs / 1000);
    const b = buildAircraftInstances([{ ...row, lon: row.lon + flownM / (111_320 * Math.cos((36 * Math.PI) / 180)) }]).inst;
    layer.setInstances(b);
    layer.setTickTime();
    const [x, y] = drawn(b);
    assert.equal(layer.getGlideDtSec(), 0);
    assert.ok(Math.abs(x - b[0]) < 1e-12 && Math.abs(y - b[1]) < 1e-12, 'drawn exactly at the new fix: no slide from the old one');
    // one frame later it is the new fix's own glide, never a point between old and new
    t += 16;
    const [x2] = drawn(b);
    assert.ok(x2 > b[0] && x2 - b[0] < 1e-6, 'one frame of glide from the new fix, nothing more');
  });
}

test('wiring: every fresh payload re-anchors the glide beside setInstances', () => {
  const page = readFileSync(new URL('../../pages/datamap.tsx', import.meta.url), 'utf8');
  assert.match(page, /rebuild\(rowsIn\);\s*\n(\s*if \(activeTrailRangeRef\.current\) showLivePlanes\(false\);.*\n)?\s*airLayer\.setTickTime\(\);/);
  // the 2D icons: a fresh payload restarts their glide from truth too
  assert.match(page, /glideAnchor = performance\.now\(\); \/\/ fresh REAL positions/);
});

test("a drop-line ends on the ground under the plane; a parked plane has none", () => {
  const at = (altitude_m: number, on_ground = false) => ({ lon: -104.67, lat: 39.85, altitude_m, on_ground, heading: 0, velocity_ms: 0 });
  const opts = { displayAlt: (altM: number, _lon: number, _lat: number, onGround: boolean) => (onGround ? 1655 : altM), displayGround: () => 1655 };
  const foot = (o: typeof opts | undefined, a: ReturnType<typeof at>) => { const { inst } = buildAircraftInstances([a], o as never); return [inst[2], inst[9]]; };
  assert.deepEqual(foot(opts, at(0, true)), [1655, 1655]);
  assert.deepEqual(foot(opts, at(3000)), [3000, 1655]);
  assert.deepEqual(foot(opts, at(1600)), [1600, 1600], "never above the plane");
  assert.deepEqual(foot(undefined, at(3000)), [3000, 0], "on the flat plane the ground is at 0");
  assert.deepEqual(foot({ ...opts, displayGround: () => NaN }, at(3000)), [3000, 0]);
  const src = readFileSync(new URL("./airLayer.ts", import.meta.url), "utf8");
  assert.match(src, /this\.bindInstPointers\(gl, 0\);\s*gl\.bindBuffer\(gl\.ARRAY_BUFFER, this\.instBuffer\);[^\n]*\s*if \(this\.aClimb >= 0\) gl\.vertexAttribPointer\(this\.aClimb, 1, gl\.FLOAT, false, AIR_INST_STRIDE \* 4, 36\);/, "the line pass reads the ground where the meshes read the climb");
});
