// B1 — custom layers follow MapLibre's globe→mercator blend (2026-12-08).
// Run: npx tsx --test client/src/lib/glElev.band.test.ts
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import {
  VT_PROJECT_3D_GLSL, FrameProjection, customLayerTransition, projectFrameClip, projectFrameToScreen,
  mercatorZFromAltitude,
} from './glElev.js';
import { mercatorToSphere } from './orbital/occlusion.js';

// two different, well-conditioned matrices (column-major), so a mix is visible
const G = new Float32Array([1.2, 0.1, 0, 0.02, -0.1, 1.1, 0, 0.03, 0.2, -0.3, 1, 0.5, 0.05, -0.02, 0, 1]);
const F = new Float32Array([2.0, 0, 0, 0, 0, -2.0, 0, 0, 0, 0, 1, 0.4, -1, 1, 0, 1]);
const mul = (M: ArrayLike<number>, x: number, y: number, z: number) => [
  M[0] * x + M[4] * y + M[8] * z + M[12], M[1] * x + M[5] * y + M[9] * z + M[13], M[3] * x + M[7] * y + M[11] * z + M[15],
];

test('projectFrameClip: pure globe at t > 0.999 (meters on the sphere), pure flat at 0 (mercator-unit z), the clip-space mix between', () => {
  const fp = new FrameProjection();
  const mx = 0.21, my = 0.38, ele = 3200;
  const s = mercatorToSphere(mx, my, ele);
  const g = mul(G, s[0], s[1], s[2]);
  const f = mul(F, mx, my, mercatorZFromAltitude(ele, my));
  const out = new Float64Array(3);
  fp.capture({ mainMatrix: G, fallbackMatrix: F, projectionTransition: 1 }, 1);
  projectFrameClip(fp, mx, my, ele, out);
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(out[i] - g[i]) < 1e-5, `globe ${i}`);
  // flat: MapLibre hands the mercator matrix as mainMatrix (fallback = main)
  fp.capture({ mainMatrix: F, fallbackMatrix: F, projectionTransition: 0 }, 0);
  projectFrameClip(fp, mx, my, ele, out);
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(out[i] - f[i]) < 1e-5, `flat ${i}`);
  for (const t of [0.2, 0.5, 0.8]) {
    fp.capture({ mainMatrix: G, fallbackMatrix: F, projectionTransition: 1 }, t);
    projectFrameClip(fp, mx, my, ele, out);
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(out[i] - (f[i] + (g[i] - f[i]) * t)) < 1e-5, `t ${t} component ${i}`);
  }
  // screen: (x/w, y/w) to CSS px; behind the camera → null
  fp.capture({ mainMatrix: G, fallbackMatrix: F, projectionTransition: 1 }, 0.5);
  const p = projectFrameToScreen(fp, mx, my, ele, 800, 600)!;
  projectFrameClip(fp, mx, my, ele, out);
  assert.ok(Math.abs(p.x - ((out[0] / out[2] + 1) / 2) * 800) < 1e-6 && Math.abs(p.y - ((1 - out[1] / out[2]) / 2) * 600) < 1e-6);
  const back = new Float32Array(16); back[15] = -1;
  fp.capture({ mainMatrix: back, fallbackMatrix: back, projectionTransition: 1 }, 0.5);
  assert.equal(projectFrameToScreen(fp, mx, my, ele, 800, 600), null);
});

test('customLayerTransition: MapLibre\'s own globeness while the globe renders, 0 flat, MapLibre\'s value when unreadable', () => {
  const map = (t: unknown) => ({ style: { projection: { transitionState: t } } });
  assert.equal(customLayerTransition(map(0.37), { projectionTransition: 1 }), 0.37);
  assert.equal(customLayerTransition(map(1), { projectionTransition: 1 }), 1);
  assert.equal(customLayerTransition(map(0.37), { projectionTransition: 0 }), 0, 'flat frame: the mercator shader variant');
  assert.equal(customLayerTransition(map(1.4), { projectionTransition: 1 }), 1, 'clamped');
  assert.equal(customLayerTransition(map('x'), { projectionTransition: 1 }), 1, 'no number: MapLibre\'s own value');
  assert.equal(customLayerTransition(null, { projectionTransition: 1 }), 1);
});

test('vtProject3D (GLSL): the same mix as MapLibre\'s interpolateProjectionFor3D, each side in its own elevation unit', () => {
  const src = VT_PROJECT_3D_GLSL;
  assert.match(src, /vec4 g = u_projection_matrix \* vec4\(projectToSphere\(xy, xy\) \* \(1\.0 \+ eleMeters \/ GLOBE_RADIUS\), 1\.0\);/, 'globe side: meters on the sphere');
  assert.match(src, /if \(u_projection_transition > 0\.999\) return g;/, 'MapLibre\'s own fast path');
  assert.match(src, /vec4 f = u_projection_fallback_matrix \* vec4\(xy, vtMercZ\(eleMeters, xy\.y\), 1\.0\);/, 'flat side: mercator-unit z');
  assert.match(src, /return mix\(f, g, u_projection_transition\);/, 'the blend');
  assert.match(src, /#else\s+return projectTileFor3D\(xy, vtMercZ\(eleMeters, xy\.y\)\);/, 'flat frames: the mercator prelude');
});

test('contract with the installed maplibre-gl: the internals B1 stands on are still there', () => {
  const require = createRequire(import.meta.url);
  const root = dirname(require.resolve('maplibre-gl/package.json'));
  const src = (p: string) => readFileSync(join(root, 'src', p), 'utf8');
  // its own 3D tiles blend globe and flat clip positions by u_projection_transition
  const glsl = src('shaders/glsl/_projection_globe.vertex.glsl');
  assert.match(glsl, /vec4 interpolateProjectionFor3D\(vec2 posInTile, vec3 spherePos, float elevation\) \{\s*vec3 elevatedPos = spherePos \* \(1\.0 \+ elevation \/ GLOBE_RADIUS\);\s*vec4 globePosition = u_projection_matrix \* vec4\(elevatedPos, 1\.0\);\s*if \(u_projection_transition > 0\.999\) \{\s*return globePosition;\s*\}/, 'globe position and fast path');
  assert.match(glsl, /vec4 fallbackPosition = u_projection_fallback_matrix \* vec4\(posInTile, elevation, 1\.0\);\s*return mix\(fallbackPosition, globePosition, u_projection_transition\);/, 'the mix');
  assert.match(glsl, /#define GLOBE_RADIUS 6371008\.8/);
  // the transition its tiles get is the transform's globeness, set each frame from the style projection
  const gt = src('geo/projection/globe_transform.ts');
  assert.match(gt, /projectionTransition: params\.applyGlobeMatrix \? this\._globeness : 0,/, 'tiles: globeness');
  assert.match(gt, /get isGlobeRendering\(\): boolean \{\s*return this\._globeness > 0;/);
  const map = src('ui/map.ts');
  assert.match(map, /this\.transform\.setTransitionState\(this\.style\.projection\?\.transitionState, /, 'globeness = style projection transitionState');
  const gp = src('geo/projection/globe_projection.ts');
  assert.match(gp, /public get transitionState\(\): number \{/);
  // custom layers get the globe data with transition 1 for the whole band, and the mercator matrix as fallback
  assert.match(gt, /getProjectionDataForCustomLayer\(applyGlobeMatrix: boolean = true\): ProjectionData \{\s*const mercatorData = this\._mercatorTransform\.getProjectionDataForCustomLayer\(applyGlobeMatrix\);\s*if \(!this\.isGlobeRendering\) \{\s*return mercatorData;\s*\}\s*const globeData = this\._verticalPerspectiveTransform\.getProjectionDataForCustomLayer\(applyGlobeMatrix\);\s*globeData\.fallbackMatrix = mercatorData\.mainMatrix;/);
  const vp = src('geo/projection/vertical_perspective_transform.ts');
  assert.match(vp, /projectionTransition: applyGlobeMatrix \? 1 : 0,/, 'custom layers: 1 through the band (the defect)');
  // the custom-layer mercator matrix takes [0..1] mercator x/y and MercatorCoordinate z
  const mt = src('geo/projection/mercator_transform.ts');
  assert.match(mt, /const scale: vec3 = \[EXTENT, EXTENT, this\.worldSize \/ this\._helper\.pixelsPerMeter\];/);
  assert.match(mt, /projectionData\.fallbackMatrix = projectionMatrixScaled;\s*projectionData\.mainMatrix = projectionMatrixScaled;/);
  // drawCustom hands the layer exactly that data
  assert.match(src('webgl/draw/draw_custom.ts'), /const projectionData = transform\.getProjectionDataForCustomLayer\(isRenderingGlobe\);/);
});
