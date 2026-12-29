// Flight track layer — pins THE CRITICAL FIX contract from the approved
// handoff (design_handoff_flight_track_3d, 2026-07-20): curtain bottoms
// 40m BELOW the terrain (exaggeration-aware, never clamped to the top),
// 34% uniform curtain alpha with the ×[.25,.28,.45] darkened bottom,
// honest gap/antimeridian discipline, the double-sided/no-depth-write/
// depth-test render rules, and the tag's CPU screen projection.
// Run: npx tsx --test client/src/lib/air/flightTrackLayer.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  FlightTrackLayer,
  buildTrackVertices,
  buildTailVertices,
  buildQuadIndices,
  FT_VERT_SRC,
  FT_FRAG_SRC,
  FT_MARKER_VERT_SRC,
  FT_VERT_STRIDE,
  FT_VERTS_PER_SEG,
  FT_INDICES_PER_SEG,
  MARKER_LINE_RGBA,
  MARKER_GLYPH_RGBA,
  TRACK_MIN_LINE_CSS_PX,
  canvasDpr,
  effectiveRibbonWidthPx,
  ribbonMinWidthPx,
  selectedTrackDepthTest,
  type TrackGeomInput,
} from './flightTrackLayer.js';
import {
  CURTAIN_ALPHA,
  CURTAIN_BOTTOM_MUL,
  CURTAIN_BELOW_TERRAIN_M,
  TRACE_ABOVE_TERRAIN_M,
  TRACE_RGBA,
  TRACE_WIDTH_PX,
  ALT_LINE_WIDTH_PX,
  TZ_MARK_RGBA,
  TZ_MARK_WIDTH_PX,
  altRampColor,
} from './trackModel.js';

const near = (a: number, b: number, tol: number, msg: string) =>
  assert.ok(Math.abs(a - b) <= tol, `${msg} (${a} vs ${b})`);

const input2 = (over: Partial<TrackGeomInput> = {}): TrackGeomInput => ({
  merc: new Float32Array([0.20, 0.40, 0.201, 0.401]),
  altM: new Float32Array([1000, 2000]),
  groundZ: new Float32Array([260, 390]), // display-datum ground (e.g. 200/300 real × 1.3)
  altMin: 1000,
  altMax: 2000,
  ...over,
});

const vertAt = (v: Float32Array, i: number) =>
  Array.from(v.subarray(i * FT_VERT_STRIDE, (i + 1) * FT_VERT_STRIDE));

test('one segment with altitude → trace + curtain + line quads, in that draw order', () => {
  const v = buildTrackVertices(input2(), 1.3);
  assert.equal(v.length / FT_VERT_STRIDE / FT_VERTS_PER_SEG, 3, 'three quads: trace, curtain, line');
  // quad 0 = trace ribbon at ground + 16m (scaled by altScale)
  const t0 = vertAt(v, 0);
  near(t0[2], 260 + TRACE_ABOVE_TERRAIN_M * 1.3, 1e-3, 'trace z = groundZ + 16·exag');
  near(t0[9], TRACE_RGBA[0], 1e-6, 'trace color #1e5fd6 (float32-packed)');
  assert.equal(t0[8], TRACE_WIDTH_PX, 'trace width 3px');
  // quad 2 = altitude line at alt·exag with 4px width
  const l0 = vertAt(v, 8);
  near(l0[2], 1000 * 1.3, 1e-3, 'line z = altM × exaggeration');
  assert.equal(l0[8], ALT_LINE_WIDTH_PX, 'altitude line width 4px');
});

test('THE CURTAIN: top at altitude, bottom 40m BELOW terrain (exaggeration-aware), 34% alpha, darkened bottom', () => {
  const exag = 1.3;
  const v = buildTrackVertices(input2(), exag);
  // quad 1 = curtain: [top_i, bottom_i, top_j, bottom_j]
  const topI = vertAt(v, 4);
  const botI = vertAt(v, 5);
  near(topI[2], 1000 * exag, 1e-3, 'curtain top = altM × exag');
  near(botI[2], 260 - CURTAIN_BELOW_TERRAIN_M * exag, 1e-3,
    'curtain bottom = groundZ − 40·exag (BELOW terrain — the drape fix, never clamped to top)');
  // wall vertices: side/dir/width all 0 (world-space quad, no rim fade)
  assert.deepEqual([topI[6], topI[7], topI[8]], [0, 0, 0]);
  // colors: top = ramp(alt) at 34% alpha; bottom = top × [.25,.28,.45], same alpha
  const ramp = altRampColor(1000, 1000, 2000);
  near(topI[9], ramp[0], 1e-6, 'top r = ramp');
  near(topI[12], CURTAIN_ALPHA, 1e-6, 'top alpha 0.34');
  near(botI[9], ramp[0] * CURTAIN_BOTTOM_MUL[0], 1e-6, 'bottom r darkened ×0.25');
  near(botI[10], ramp[1] * CURTAIN_BOTTOM_MUL[1], 1e-6, 'bottom g darkened ×0.28');
  near(botI[11], ramp[2] * CURTAIN_BOTTOM_MUL[2], 1e-6, 'bottom b darkened ×0.45');
  near(botI[12], CURTAIN_ALPHA, 1e-6, 'bottom alpha stays 0.34 (darkening is in the COLOR)');
});

test('drapeBelowM 0 (terrain off): curtain bottom sits AT the flat base', () => {
  const v = buildTrackVertices(input2({ groundZ: new Float32Array([0, 0]), drapeBelowM: 0 }), 1);
  const botI = vertAt(v, 5);
  assert.equal(botI[2], 0, 'no drape overlap without terrain');
});

test('altitude gaps: trace continues (real position history), curtain + line break honestly', () => {
  const v = buildTrackVertices(input2({ altM: new Float32Array([1000, NaN]) }), 1);
  assert.equal(v.length / FT_VERT_STRIDE / FT_VERTS_PER_SEG, 1, 'only the trace quad survives a gap');
  const t0 = vertAt(v, 0);
  assert.equal(t0[8], TRACE_WIDTH_PX, 'the survivor is the ground trace');
});

test('signal-lost-airborne (F16 hypothesis a): a multi-sample NaN run mid-flight only ' +
  'costs curtain+line, never the trace, and both correctly resume once real altitude ' +
  'returns on both ends of a segment', () => {
  // Models research/rendering_motion_overhaul.md F16: the human's example flight is
  // labelled SIGNAL LOST AIRBORNE, i.e. several CONSECUTIVE samples with no altitude
  // report, not a single missing point. This pins the segment-skip-guard contract
  // (F16 hypothesis (a)) for that realistic multi-sample shape; it does not by itself
  // prove (a) over hypothesis (b) (globe-horizon culling) — that still needs the
  // live human "rotate the globe" discriminating test F16 describes.
  const n = 7;
  const merc = new Float32Array(n * 2);
  const groundZ = new Float32Array(n).fill(300);
  for (let i = 0; i < n; i++) {
    merc[i * 2] = 0.2 + i * 0.001;
    merc[i * 2 + 1] = 0.4 + i * 0.001;
  }
  // real, real, [signal lost for 3 samples], real, real
  const altM = new Float32Array([1000, 1500, NaN, NaN, NaN, 2500, 3000]);
  const v = buildTrackVertices({ merc, altM, groundZ, altMin: 1000, altMax: 3000 }, 1);
  const quads = v.length / FT_VERT_STRIDE / FT_VERTS_PER_SEG;
  // trace: all 6 segments, unbroken by the 3-sample gap.
  // curtain + line: only segment 0-1 (before) and segment 5-6 (after) have both
  // endpoints real; the 4 segments touching a NaN sample are honestly dropped.
  assert.equal(quads, 6 + 2 + 2, '6 trace + 2 curtain + 2 line quads survive');
  for (let i = 0; i < 6; i++) {
    assert.equal(vertAt(v, i)[8], TRACE_WIDTH_PX, `trace segment ${i} draws through the signal-lost run`);
  }
});

test('antimeridian jumps split every geometry honestly', () => {
  const v = buildTrackVertices(input2({ merc: new Float32Array([0.01, 0.4, 0.99, 0.4]) }), 1);
  assert.equal(v.length, 0, 'no quad bridges the antimeridian');
});

test('tz-crossing marks: one vertical amber ribbon per valid index, drawn last', () => {
  const exag = 1.3;
  const v = buildTrackVertices(input2({ tzMarkIdx: [1] }), exag);
  assert.equal(v.length / FT_VERT_STRIDE / FT_VERTS_PER_SEG, 4, 'trace + curtain + line + mark');
  // mark quad = the LAST quad; ribbon endpoints share x/y, differ in z
  const a = vertAt(v, 12); // ribbon vertex at endpoint A (bottom)
  const b = vertAt(v, 14); // ribbon vertex at endpoint B (top)
  assert.equal(a[0], b[0], 'vertical: same mercX');
  assert.equal(a[1], b[1], 'vertical: same mercY');
  near(a[2], 390 - CURTAIN_BELOW_TERRAIN_M * exag, 1e-3, 'mark bottom = curtain base');
  near(b[2], 2000 * exag, 1e-3, 'mark top = flight altitude');
  assert.equal(a[8], TZ_MARK_WIDTH_PX, 'mark ribbon width');
  near(a[9], TZ_MARK_RGBA[0], 1e-6, 'amber r');
  near(a[12], TZ_MARK_RGBA[3], 1e-6, 'mark alpha 0.9');
});

test('tz marks skip out-of-range and altitude-gap indices honestly', () => {
  const gap = buildTrackVertices(input2({ altM: new Float32Array([1000, NaN]), tzMarkIdx: [1] }), 1);
  assert.equal(gap.length / FT_VERT_STRIDE / FT_VERTS_PER_SEG, 1, 'gap index adds no mark (trace only)');
  const oob = buildTrackVertices(input2({ tzMarkIdx: [-1, 7] }), 1);
  assert.equal(oob.length / FT_VERT_STRIDE / FT_VERTS_PER_SEG, 3, 'out-of-range indices add nothing');
});

test('quad indices never cross a quad boundary', () => {
  const idx = buildQuadIndices(2);
  assert.equal(idx.length, 2 * FT_INDICES_PER_SEG);
  assert.deepEqual(Array.from(idx.subarray(0, 6)), [0, 1, 2, 2, 1, 3]);
  assert.deepEqual(Array.from(idx.subarray(6, 12)), [4, 5, 6, 6, 5, 7]);
});

test('tail builder emits the same layout from one from→to pair', () => {
  const v = buildTailVertices({
    fromMercX: 0.2, fromMercY: 0.4, fromAltM: 1500, fromGroundZ: 300,
    toMercX: 0.2001, toMercY: 0.4001, toAltM: 1520, toGroundZ: 310,
    altMin: 1000, altMax: 2000,
  }, 1);
  assert.equal(v.length / FT_VERT_STRIDE / FT_VERTS_PER_SEG, 3, 'trace + curtain + line tail quads');
});

test('shader contract pins: projectTileFor3D, GLOBE far-side fragment discard, wall rim exemption', () => {
  const vs = FT_VERT_SRC('/*prelude*/', '#define GLOBE');
  assert.ok(vs.includes('vec4 self = vtNear3D(d, a_pos.z);') && vs.includes('vec2 d = (a_pos.xy - u_way.xy) + u_way.zw;'), 'true-altitude projection');
  assert.ok(vs.includes('0.998001'), 'far-side cull constant (OCCLUSION_RADIUS²)');
  assert.ok(vs.includes('v_cull'), 'cull flagged to the fragment stage, vertices never snapped');
  assert.ok(FT_FRAG_SRC.includes('discard'), 'fragment discard');
  assert.ok(FT_FRAG_SRC.includes('abs(v_edge)'), 'rim uses |side| — side-0 wall vertices keep full 34% alpha');
  const mvs = FT_MARKER_VERT_SRC('/*prelude*/', '');
  assert.ok(mvs.includes('mix(u_groundZ, u_altZ, a_altFrac)'), 'marker drop line spans ground→altitude');
  // 2026-10-13: the replay glyph follows the projected 3D path like airLayer
  assert.ok(mvs.includes('vtNear3D(u_anchor + stepXY, baseZ + stepZ)'),
    'marker nose = projected path direction (heading + climb)');
  assert.ok(mvs.includes('u_climbZ * a_altFrac'), 'climb lifts the ahead point at the glyph end only');
  assert.ok(mvs.indexOf('fwd = vec2(sin(u_rot), cos(u_rot))') > mvs.indexOf('fwd = normalize(dScr)'),
    'bearing rotation is only the degenerate fallback');
});

test('cull runs through the WHOLE globe↔mercator transition; disabled only at full mercator / degenerate plane', () => {
  // 2026-08-01: same defect class satLayer v1.0.563 fixed for satellites —
  // the transition is zoom-driven and PERSISTENT, so a full-globe-only gate
  // (> 0.999) let far-side curtains/ribbons/markers draw as faint ghosts.
  const vs = FT_VERT_SRC('/*prelude*/', '#define GLOBE');
  const mvs = FT_MARKER_VERT_SRC('/*prelude*/', '');
  for (const [src, label] of [[vs, 'FT_VERT_SRC'], [mvs, 'FT_MARKER_VERT_SRC']] as const) {
    assert.ok(
      src.includes('u_projection_transition > 0.0 && u_projection_clipping_plane.w < 0.0'),
      `${label}: gated to any globe-ness with a valid clipping plane`,
    );
    assert.ok(
      !src.includes('u_projection_transition > 0.999 && u_projection_clipping_plane.w < 0.0'),
      `${label}: the old full-globe-only cull gate must be gone`,
    );
  }
});

test('render sets THE CRITICAL FIX GL state: depth-test OFF (2026-09-30), depth-write OFF, cull OFF, full depth range', () => {
  const layer = new FlightTrackLayer();
  layer.setTrack(input2(), 1);
  const calls: string[] = [];
  const flags = { depthMask: null as boolean | null, cullDisabled: false, depthTestEnabled: false, depthTestDisabled: false, depthRange: null as [number, number] | null };
  const GL = {
    BLEND: 1, SRC_ALPHA: 2, ONE_MINUS_SRC_ALPHA: 3, DEPTH_TEST: 4, LEQUAL: 5, CULL_FACE: 6,
    ARRAY_BUFFER: 7, ELEMENT_ARRAY_BUFFER: 8, STATIC_DRAW: 9, TRIANGLES: 10, UNSIGNED_INT: 11,
    LINES: 12, FLOAT: 13, VERTEX_SHADER: 14, FRAGMENT_SHADER: 15, COMPILE_STATUS: 16, LINK_STATUS: 17,
  };
  const gl: any = {
    ...GL,
    drawingBufferWidth: 800, drawingBufferHeight: 600,
    enable: (c: number) => { if (c === GL.DEPTH_TEST) flags.depthTestEnabled = true; calls.push(`enable${c}`); },
    disable: (c: number) => {
      if (c === GL.CULL_FACE) flags.cullDisabled = true;
      if (c === GL.DEPTH_TEST) flags.depthTestDisabled = true;
    },
    depthMask: (v: boolean) => { flags.depthMask = v; },
    depthFunc: () => {},
    depthRange: (a: number, b: number) => { flags.depthRange = [a, b]; },
    blendFunc: () => {},
    createShader: () => ({}), shaderSource: () => {}, compileShader: () => {},
    getShaderParameter: () => true, deleteShader: () => {},
    createProgram: () => ({}), attachShader: () => {}, linkProgram: () => {},
    getProgramParameter: () => true, useProgram: () => {},
    getAttribLocation: () => 0, getUniformLocation: () => ({}),
    uniformMatrix4fv: () => {}, uniform4f: () => {}, uniform1f: () => {}, uniform2f: () => {}, uniform3f: () => {}, uniform4fv: () => {},
    createBuffer: () => ({}), bindBuffer: () => {}, bufferData: () => {},
    enableVertexAttribArray: () => {}, vertexAttribPointer: () => {}, disableVertexAttribArray: () => {},
    vertexAttrib2f: () => {}, vertexAttrib1f: () => {},
    drawElements: () => { calls.push('drawElements'); }, drawArrays: () => {},
    deleteProgram: () => {}, deleteBuffer: () => {},
  };
  // node has no WebGL2RenderingContext — the layer's render() gate is typeof-safe
  (globalThis as any).WebGL2RenderingContext = (globalThis as any).WebGL2RenderingContext || function () {};
  const args: any = {
    shaderData: { variantName: 'mercator', vertexShaderPrelude: 'uniform mat4 u_projection_matrix;', define: '' },
    defaultProjectionData: {
      mainMatrix: new Float32Array(16), tileMercatorCoords: [0, 0, 1, 1],
      clippingPlane: [0, 0, 0, 0], projectionTransition: 0, fallbackMatrix: new Float32Array(16),
    },
  };
  (layer as any).renderInner(gl, args, true, false);
  // CONTRACT CHANGE 2026-09-30 (was: 'depth TEST enabled (terrain occludes the
  // curtain correctly)' on the terrain-OFF path). Headless probe, same build
  // with only this switch flipped: at globe z0.8-2.5 the selected track drew
  // ~3-4x fewer pixels with the test on (none visible at z1.5) — the LEQUAL
  // test ran against the opaque raster base's constant sublayer depth and
  // failed as the camera receded ("the route disappears at different
  // distances"). Terrain ON never tested (no usable depth there). So the
  // pinned state is now: depth test explicitly DISABLED on every path.
  assert.equal(flags.depthTestEnabled, false, 'depth TEST never enabled (selectedTrackDepthTest — far-zoom disappearance fix)');
  assert.equal(flags.depthTestDisabled, true, 'depth TEST explicitly disabled (MapLibre may leave it on from the previous layer)');
  assert.equal(flags.depthMask, false, 'depth WRITE off (translucent geometry never z-fights)');
  assert.equal(flags.cullDisabled, true, 'CULL_FACE disabled (double-sided — survives any tilt)');
  assert.deepEqual(flags.depthRange, [0, 1], 'full depth range (the 2d-sublayer pinning undone)');
  assert.ok(calls.includes('drawElements'), 'geometry drawn');
});

test('render is a no-op with nothing set; GL failures SELF-HEAL (streak + re-arm), never a session-long latch', () => {
  const layer = new FlightTrackLayer();
  const exploding: any = new Proxy({}, { get: () => { throw new Error('boom'); } });
  layer.render(exploding, {} as any); // nothing set → returns before touching gl
  assert.equal(layer.getRenderFailed(), false, 'no-op path never touches gl');
  layer.setTrack(input2(), 1);
  // one transient failure (context loss during a terrain hiccup) must NOT
  // kill the layer for the session — the 2026-07-20 "trail does not show" bug
  layer.render(exploding, {} as any);
  assert.equal(layer.getRenderFailed(), false, 'a single failure is retried, not latched');
  // a persistent streak (5 consecutive) disables it…
  for (let i = 0; i < 4; i++) layer.render(exploding, {} as any);
  assert.equal(layer.getRenderFailed(), true, 'persistent failures disable the layer');
  layer.render(exploding, {} as any); // disabled → early return, no throw
  // …and fresh data (every poll calls setTrack) re-arms a clean rebuild
  layer.setTrack(input2(), 1);
  assert.equal(layer.getRenderFailed(), false, 'new data re-arms rendering after recovery');
});

test('projectToScreen uses the cached frame matrix (mercator: matrix × [merc, altMeters])', () => {
  const layer = new FlightTrackLayer();
  // identity-ish matrix: clip = [x, y, z, 1] → screen center mapping checkable
  const m = new Float32Array(16);
  m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
  (layer as any).lastMainMatrix = m;
  (layer as any).lastTransition = 0;
  (layer as any).altScale = 2;
  const p = layer.projectToScreen(0, 0, 100, 800, 600)!;
  assert.deepEqual([p.x, p.y], [400, 300], 'origin projects to screen center');
  // behind-camera (w <= 0) → null
  const m2 = new Float32Array(16); m2[15] = -1;
  (layer as any).lastMainMatrix = m2;
  assert.equal(layer.projectToScreen(0, 0, 100, 800, 600), null);
  // no frame yet → null
  (layer as any).lastMainMatrix = null;
  assert.equal(layer.projectToScreen(0, 0, 0, 800, 600), null);
});

test('marker colors are the handoff values', () => {
  near(MARKER_GLYPH_RGBA[0], 0x8f / 255, 1e-6, 'glyph #8fd0ff');
  near(MARKER_LINE_RGBA[3], 0.65, 1e-6, 'drop line at 65%');
});

test('true-altitude datum (round 16): display-space inputs with altScale 1 — curtain base rides the exaggerated mesh, tops stay unscaled', () => {
  // synthetic: mesh display height 1500 (500m DEM × 3 exag), plane at a
  // TRUE 1981m — inputs arrive pre-converted to display meters, scale 1
  const verts = buildTrackVertices({
    merc: new Float32Array([0.4, 0.4, 0.4001, 0.4]),
    altM: new Float32Array([1981, 1981]),
    groundZ: new Float32Array([1500, 1500]),
    altMin: 1500, altMax: 2000,
    drapeBelowM: 40 * 3, // seal scaled by the exaggeration at the call site
  }, 1);
  const zs: number[] = [];
  for (let i = 0; i < verts.length; i += FT_VERT_STRIDE) zs.push(verts[i + 2]);
  const top = Math.max(...zs);
  const bottom = Math.min(...zs);
  assert.ok(Math.abs(top - 1981) < 1e-3, `curtain/line top at TRUE altitude (got ${top}) — never × exaggeration`);
  assert.ok(Math.abs(bottom - (1500 - 120)) < 1e-3, `curtain base seals the DISPLAY mesh (got ${bottom})`);
});

test('selected track at EVERY zoom: no depth test on either path; ribbons never collapse below the CSS-px floor', () => {
  assert.equal(selectedTrackDepthTest(false), false, 'terrain off: no depth test (far-camera LEQUAL failure)');
  assert.equal(selectedTrackDepthTest(true), false, 'terrain on: no depth test (MapLibre leaves no usable depth)');
  assert.equal(TRACK_MIN_LINE_CSS_PX, 1.5);
  assert.equal(ribbonMinWidthPx(1), 1.5);
  assert.equal(ribbonMinWidthPx(3), 4.5, 'DPR-3 phone: a 1.5 px authored trace becomes 1.5 CSS px, not 0.5');
  assert.equal(ribbonMinWidthPx(Number.NaN), 1.5, 'unknown DPR -> 1');
  assert.equal(ribbonMinWidthPx(10), 6, 'absurd DPR clamped at 4');
  assert.equal(effectiveRibbonWidthPx(TRACE_WIDTH_PX, 1), TRACE_WIDTH_PX, 'authored widths above the floor are unchanged at DPR 1');
  assert.equal(effectiveRibbonWidthPx(1.5, 3), 4.5);
  assert.equal(effectiveRibbonWidthPx(-2.5, 1), 2.5, 'dashed (negative) widths floor on magnitude');
  assert.equal(canvasDpr(1600, 800), 2);
  assert.equal(canvasDpr(800, 0), 1);
  assert.equal(canvasDpr(800, undefined), 1);
  // the shader applies the floor to every screen-extruded ribbon
  const vs = FT_VERT_SRC('', '');
  assert.match(vs, /uniform float u_minWidthPx;/);
  assert.match(vs, /float widthPx = max\(a_ext\.z, u_minWidthPx\);/);
});

test('withoutRepaint: tail and marker updates inside it ask MapLibre for no frame; outside it they do (2026-12-15)', () => {
  const layer = new FlightTrackLayer();
  let repaints = 0;
  (layer as unknown as { map: { triggerRepaint(): void } }).map = { triggerRepaint: () => { repaints++; } };
  layer.setMarker(null);
  assert.equal(repaints, 1);
  layer.withoutRepaint(() => { layer.setMarker(null); layer.setTail(null); });
  assert.equal(repaints, 1, 'riding the frames the map draws anyway: no frame requested');
  assert.throws(() => layer.withoutRepaint(() => { throw new Error('x'); }));
  layer.setTail(null);
  assert.equal(repaints, 2, 'the hold is released even when the update throws');
});

test('colour follows the TRUE altitude when the drawn height is another datum (flat map, lifted over the mesh)', () => {
  const a = buildTrackVertices(input2({ altMin: 0, altMax: 12500, colorAltM: new Float32Array([10000, 10000]) }), 1);
  const want = altRampColor(10000, 0, 12500);
  for (const q of [4, 6, 8, 10]) near(vertAt(a, q)[9], want[0], 1e-6, 'curtain tops and line at both ends');
  near(vertAt(a, 4)[2], 1000, 1e-3, 'the drawn height is untouched');
  const tail = { fromMercX: 0.2, fromMercY: 0.4, fromAltM: 900, fromGroundZ: 0, toMercX: 0.2001, toMercY: 0.4, toAltM: 900, toGroundZ: 0, altMin: 0, altMax: 12500 };
  const t = buildTailVertices({ ...tail, fromColorAltM: 10000, toColorAltM: 10000 }, 1);
  near(vertAt(t, 4)[9], want[0], 1e-6, 'the live tail has the curtain\'s colour: no seam at the last fix');
  near(vertAt(buildTailVertices(tail, 1), 4)[9], altRampColor(900, 0, 12500)[0], 1e-6, 'without it: the drawn height, as before');
});
