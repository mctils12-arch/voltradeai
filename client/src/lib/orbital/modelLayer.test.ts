// On-map 3D spacecraft layer — ORBITAL O5-2b. Pins the shader contract the
// same way satLayer.test.ts does (GLSL can't import TS): the anchor projects
// through projectTileFor3D, the far-side cull matches ./occlusion exactly and
// stays inside #ifdef GLOBE, and the constant-pixel-size trick multiplies by
// anchor w. Plus the no-GL API smoke: a layer with no anchor draws nothing.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SatModelLayer, designPixels, glideMini, MODEL_VERT_SRC, MODEL_PIXELS } from './modelLayer.js';
import { OCCLUSION_RADIUS } from './occlusion.js';

const src = MODEL_VERT_SRC('/* prelude stub */', '#define GLOBE');

test('far-side cull: identical formulas to satLayer/occlusion, guarded to GLOBE', () => {
  // vtProjElev (2026-07-20) adds a second GLOBE guard — collect ALL guarded
  // blocks; the invariant (globe symbols never leak outside a guard) stands
  const __guards = Array.from(src.matchAll(/#ifdef GLOBE[\s\S]*?#endif/g)).map((m) => m[0]);
  const __guarded = __guards.join('\n');
  const __outside = src.replace(/#ifdef GLOBE[\s\S]*?#endif/g, '');
  assert.ok(__guards.length > 0);
  for (const sym of ['u_projection_clipping_plane', 'u_projection_transition', 'projectToSphere', 'GLOBE_RADIUS']) {
    assert.ok(__guarded.includes(sym), `cull block uses ${sym}`);
    const outside = __outside;
    assert.ok(!outside.includes(sym), `${sym} must not leak outside #ifdef GLOBE (mercator prelude lacks it)`);
  }
  assert.ok(src.includes('u_projection_clipping_plane.xyz * (-1.0 / u_projection_clipping_plane.w)'),
    'camera reconstruction matches cameraFromClippingPlane');
  const r2 = (OCCLUSION_RADIUS * OCCLUSION_RADIUS).toFixed(6);
  assert.ok(src.includes(r2), `inlines OCCLUSION_RADIUS² (${r2})`);
  assert.ok(src.includes('u_projection_transition > 0.0 && u_projection_clipping_plane.w < 0.0'),
    'cull disabled mid-transition / degenerate plane, same gate as satLayer');
});

test('anchor projects through projectTileFor3D and offsets scale by anchor.w (constant pixel size)', () => {
  assert.ok(src.includes('vtNear3D(vec2(0.0), u_vtRef.z)'),
    'the anchor is the near point itself, worked out in doubles: 32 bits on the whole earth shook a satellite seen from close by');
  assert.ok(/\* anchor\.w/.test(src),
    'clip-space offsets multiply by anchor.w — the constant-screen-size contract');
  assert.ok(src.includes('u_rot * a_normal'), 'normals rotate with the tumble for honest lighting');
});

test('API smoke (no GL): form/anchor setters, unknown class = no mesh, no-anchor render is a no-op', () => {
  const layer = new SatModelLayer();
  assert.equal(layer.getForm(), null);
  assert.equal(layer.getAnchor(), null);
  layer.setForm('cubesat');
  assert.equal(layer.getForm(), 'cubesat');
  layer.setForm(null); // unknown class: honest ring-only follow, never a guessed spacecraft
  assert.equal(layer.getForm(), null);
  layer.setAnchor({ mercX: 0.3, mercY: 0.4, altMeters: 550_000 });
  assert.deepEqual(layer.getAnchor(), { mercX: 0.3, mercY: 0.4, altMeters: 550_000 });
  // O6 ring fix: an anchor with NO mesh now DRAWS (the focus ring rides the
  // anchor at true altitude) — with a broken GL failures must degrade
  // gracefully instead of crashing the map. SELF-HEALING contract
  // (2026-07-20, flightTrackLayer pattern): one transient failure is
  // retryable; only a persistent streak disables; fresh data re-arms.
  const explodingGl = new Proxy({}, { get() { throw new Error('gl touched'); } });
  layer.render(explodingGl as any, {} as any);
  assert.equal(layer.getRenderFailed(), false, 'ONE failure stays retryable (transient context loss)');
  for (let i = 0; i < 4; i++) layer.render(explodingGl as any, {} as any);
  assert.equal(layer.getRenderFailed(), true, 'a persistent streak (5) self-disables');
  layer.render(explodingGl as any, {} as any); // disabled → no-throw no-op
  layer.setForm('bus'); // fresh focus target re-arms the retry
  assert.equal(layer.getRenderFailed(), false, 'new data re-arms after the streak');
  // with neither anchor nor mesh nor minis, render is a pure no-op (fresh layer)
  const idle = new SatModelLayer();
  idle.render(explodingGl as any, {} as any);
  assert.equal(idle.getRenderFailed(), false, 'nothing to draw → GL never touched');
  assert.equal(MODEL_PIXELS >= 48 && MODEL_PIXELS <= 160, true, 'focused-object size stays sane');
});

test('a followed satellite holds its own design, and switching target replaces it', () => {
  const layer = new SatModelLayer();
  layer.setForm('bus');
  assert.equal(layer.getDesign(), null);
  layer.setDesign('nasa_iss');
  assert.equal(layer.getDesign(), 'nasa_iss');
  layer.setDesign(null);
  assert.equal(layer.getDesign(), null, 'no design = the class form, never the previous craft');
  assert.equal(layer.getForm(), 'bus');
});

test('the 3D forms glide with their dots between passes (they hopped once a second under dots that never stopped)', () => {
  const at: number[][] = [];
  const gl = new Proxy({}, { get(_t, prop) {
    const p = String(prop);
    if (p === 'getShaderParameter' || p === 'getProgramParameter') return () => true;
    if (p === 'getAttribLocation') return () => 0;
    if (p === 'getUniformLocation') return (_p: unknown, name: string) => ({ name });
    if (p === 'uniform3f') return (loc: { name: string }, ...v: number[]) => { if (loc.name === 'u_anchor') at.push(v); };
    if (p === 'createShader' || p === 'createProgram' || p === 'createBuffer') return () => ({});
    if (p === 'drawingBufferWidth' || p === 'drawingBufferHeight') return 100;
    return () => undefined;
  } }) as WebGL2RenderingContext;
  const args = { shaderData: { variantName: 'm', vertexShaderPrelude: '', define: '' }, defaultProjectionData: {
    mainMatrix: new Float32Array(16), tileMercatorCoords: [0, 0, 1, 1], clippingPlane: [0, 0, 0, 0], projectionTransition: 0, fallbackMatrix: new Float32Array(16),
  } } as any;
  const layer = new SatModelLayer();
  layer.onAdd({ triggerRepaint() {}, getZoom: () => 5 } as any, gl);
  let dt = 0;
  layer.setMinis([{ index: 7, form: 'bus', mercX: 0.9999, mercY: 0.5, altMeters: 500_000, velX: 0.0002, velY: -0.0001, velAlt: 10 }], () => dt);
  for (dt of [0, 0.25, 1]) layer.render(gl, args);
  assert.equal(at.length, 3);
  const want = [[0.9999, 0.5, 500_000], [0.99995, 0.499975, 500_002.5], [0.0001, 0.4999, 500_010]];
  at.forEach((v, i) => v.forEach((x, j) => assert.ok(Math.abs(x - want[i][j]) < 1e-6, `frame ${i}: ${v}`)));
});

test('a satellite drawn as its own design glides with the dots, like the class forms do', () => {
  const m = { index: 7, form: 'bus' as const, design: 'sat_gps', mercX: 0.9999, mercY: 0.5, altMeters: 500_000, velX: 0.0002, velY: -0.0001, velAlt: 10 };
  const p = glideMini(m, 1);
  assert.ok(Math.abs(p.mercX - 0.0001) < 1e-9 && Math.abs(p.mercY - 0.4999) < 1e-9 && p.altMeters === 500_010);
});

test('a followed satellite is drawn by its real size from afar, fills the view like any other up close, and never shrinks on the way in', () => {
  const far = (id: string) => designPixels(MODEL_PIXELS, id);
  assert.ok(far('nasa_iss') > far('sat_gps_iii') * 1.5 && far('sat_gps_iii') > far('sat_superdove') * 1.4, `${far('nasa_iss')} ${far('sat_gps_iii')} ${far('sat_superdove')}`);
  assert.equal(designPixels(MODEL_PIXELS * 5, 'nasa_iss'), designPixels(MODEL_PIXELS * 5, 'sat_superdove'));
  for (const id of ['nasa_iss', 'sat_superdove', 'sat_starlink_v2']) for (let f = MODEL_PIXELS, was = 0; f < 1600; f *= 1.02) { const px = designPixels(f, id); assert.ok(px > was, id); was = px; }
});

/** a layer on a map that draws nothing but says what was asked of it: each frame's forms as [place, share of the full size] */
function drawnBy() {
  const frame: [number, number][] = [];
  let scale = 0, clock = 1000, repaints = 0;
  const gl = new Proxy({}, { get(_t, prop) {
    const p = String(prop);
    if (p === 'getShaderParameter' || p === 'getProgramParameter') return () => true;
    if (p === 'getAttribLocation') return () => 0;
    if (p === 'getUniformLocation') return (_p: unknown, name: string) => ({ name });
    if (p === 'uniform1f') return (loc: { name: string }, v: number) => { if (loc.name === 'u_scaleClip') scale = v; };
    if (p === 'uniform3f') return (loc: { name: string }, x: number) => { if (loc.name === 'u_anchor') frame.push([x, scale]); };
    if (p === 'createShader' || p === 'createProgram' || p === 'createBuffer') return () => ({});
    if (p === 'drawingBufferWidth' || p === 'drawingBufferHeight') return 100;
    return () => undefined;
  } }) as WebGL2RenderingContext;
  const args = { shaderData: { variantName: 'm', vertexShaderPrelude: '', define: '' }, defaultProjectionData: {
    mainMatrix: new Float32Array(16), tileMercatorCoords: [0, 0, 1, 1], clippingPlane: [0, 0, 0, 0], projectionTransition: 0, fallbackMatrix: new Float32Array(16),
  } } as any;
  const layer = new SatModelLayer({ now: () => clock });
  layer.onAdd({ triggerRepaint() { repaints++; }, getZoom: () => 5 } as any, gl);
  return {
    layer,
    /** the next frame, this many ms later */
    draw(ms: number) { clock += ms; frame.length = 0; repaints = 0; layer.render(gl, args); return { forms: frame.map((f) => [...f] as [number, number]), again: repaints > 0 }; },
  };
}
const one = (index: number, mercX = 0.4) => ({ index, form: 'bus' as const, mercX, mercY: 0.5, altMeters: 500_000, velX: 0, velY: 0, velAlt: 0 });

test('NO FLICKER: a form grows out of its mark and shrinks back into it, and the map rests once it is done', () => {
  const { layer, draw } = drawnBy();
  layer.setMinis([one(7)]);
  const sizes: number[] = [];
  let f = draw(5000); // the map stood still for long before: the first frame is a small one all the same
  while (f.again) { sizes.push(f.forms[0][1]); f = draw(16); }
  const full = f.forms[0][1];
  assert.ok(sizes[0] < 0.35 * full && sizes.length >= 10 && sizes.length <= 16, `${sizes[0] / full} in ${sizes.length} frames`);
  sizes.concat(full).reduce((a, b) => { assert.ok(b > a && b - a < 0.2 * full); return b; });
  // picked again every tick: it stands, at its full size, with no frame asked for
  layer.setMinis([one(7)]);
  f = draw(16);
  assert.ok(f.forms.length === 1 && f.forms[0][1] === full && !f.again);
  layer.setMinis([]);
  const out: number[] = [];
  for (f = draw(16); f.forms.length; f = draw(16)) { assert.ok(f.again); out.push(f.forms[0][1]); assert.ok(out.length < 30); }
  assert.ok(out[0] > 0.8 * full && out[out.length - 1] < 0.35 * full, String(out.map((x) => x / full)));
  assert.equal(draw(16).again, false, 'gone: nothing more is drawn');
});

test('a form that is dropped and picked again turns round where it is, drawn once', () => {
  const { layer, draw } = drawnBy();
  layer.setMinis([one(7)]);
  for (let i = 0; i < 20; i++) draw(16);
  layer.setMinis([]);
  const was = draw(64).forms[0][1];
  layer.setMinis([one(7), one(8, 0.6)]);
  const f = draw(16);
  assert.deepEqual(f.forms.map((x) => x[0]), [0.4, 0.6]);
  assert.ok(f.forms[0][1] > was);
});

test('its own model on the way: the mark stays, and the general shape comes only when that takes long', () => {
  const { layer, draw } = drawnBy();
  layer.setMinis([{ ...one(7), design: 'no_such_model' }, one(8, 0.6)]);
  assert.deepEqual(draw(16).forms.map((f) => f[0]), [0.6]);
  assert.equal(layer.miniRadiusPx(7), null, 'not there to press yet: the mark is');
  assert.ok(layer.miniRadiusPx(8)! > 0);
  assert.equal(draw(1000).forms.length, 1);
  assert.equal(draw(600).forms.length, 2);
});

test('the 3D forms glide with their dots between passes (they hopped once a second under dots that never stopped)', () => {
  const at: number[][] = [];
  const gl = new Proxy({}, { get(_t, prop) {
    const p = String(prop);
    if (p === 'getShaderParameter' || p === 'getProgramParameter') return () => true;
    if (p === 'getAttribLocation') return () => 0;
    if (p === 'getUniformLocation') return (_p: unknown, name: string) => ({ name });
    if (p === 'uniform3f') return (loc: { name: string }, ...v: number[]) => { if (loc.name === 'u_anchor') at.push(v); };
    if (p === 'createShader' || p === 'createProgram' || p === 'createBuffer') return () => ({});
    if (p === 'drawingBufferWidth' || p === 'drawingBufferHeight') return 100;
    return () => undefined;
  } }) as WebGL2RenderingContext;
  const args = { shaderData: { variantName: 'm', vertexShaderPrelude: '', define: '' }, defaultProjectionData: {
    mainMatrix: new Float32Array(16), tileMercatorCoords: [0, 0, 1, 1], clippingPlane: [0, 0, 0, 0], projectionTransition: 0, fallbackMatrix: new Float32Array(16),
  } } as any;
  const layer = new SatModelLayer();
  layer.onAdd({ triggerRepaint() {}, getZoom: () => 5 } as any, gl);
  let dt = 0;
  layer.setMinis([{ index: 7, form: 'bus', mercX: 0.9999, mercY: 0.5, altMeters: 500_000, velX: 0.0002, velY: -0.0001, velAlt: 10 }], () => dt);
  for (dt of [0, 0.25, 1]) layer.render(gl, args);
  assert.equal(at.length, 3);
  const want = [[0.9999, 0.5, 500_000], [0.99995, 0.499975, 500_002.5], [0.0001, 0.4999, 500_010]];
  at.forEach((v, i) => v.forEach((x, j) => assert.ok(Math.abs(x - want[i][j]) < 1e-6, `frame ${i}: ${v}`)));
});
