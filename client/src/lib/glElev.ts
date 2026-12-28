// ELEVATION UNITS FOR CUSTOM-LAYER PROJECTION (probe-proven 2026-07-20):
// MapLibre's custom-layer projection matrices consume DIFFERENT elevation
// units per projection phase —
//   · full GLOBE (u_projection_transition > 0.999): METERS (the globe
//     prelude scales the sphere by 1 + ele/GLOBE_RADIUS);
//   · MERCATOR (the flat-map projection, and the globe's mercator phase):
//     MERCATOR-UNIT z — the matrix multiplies vec4(x, y, z, 1) raw, and
//     meters explode w (measured live: z = 10,668 m → w ≈ −1.84e9 while
//     z = 0 matched map.project to the pixel). This is why the 3D flight
//     trail rendered as a giant smeared sheet on flat maps while the globe
//     was perfect. The CPU pick paths already split exactly this way
//     (pickNearestAircraftScreen: meters+sphere / …ScreenMercator:
//     mercatorZFromAltitude) — this file gives the SHADERS the same split.
//
// TS ground truth stays single-sourced in orbital/occlusion.ts
// (mercatorZFromAltitude, empirically pinned); the GLSL below is its exact
// shader mirror via the identity cos(gd(π(1−2y))) = sech(π(1−2y)).

export { mercatorZFromAltitude } from "./orbital/occlusion";
import { GLOBE_RADIUS_M, mercatorZFromAltitude } from "./orbital/occlusion";

/**
 * The mercator world circumference the z conversion divides by: 2π × the
 * radius MAPLIBRE ITSELF uses, 6371008.8 m (its `earthRadius`, and the
 * `#define GLOBE_RADIUS` in its globe vertex shader).
 *
 * RENAMED from `EARTH_CIRCUMFERENCE_M` (Q14), which `lib/lod.ts` also exported
 * — as 40075016.686. That is 2π × 6378137, the Web Mercator EQUATORIAL figure,
 * and it is right where it lives (tile resolution) and WRONG here: this value
 * has to match MapLibre's own constant or every altitude we project is
 * systematically off by 0.112%. Two files, one name, two correct-in-context
 * numbers — the collision was the defect, not either value.
 *
 * Derived from `GLOBE_RADIUS_M` rather than restating 6371008.8, which was a
 * THIRD copy of the literal. `glElev.test.ts` pins it against MapLibre's live
 * `MercatorCoordinate.fromLngLat(..., 1).z`, so a MapLibre upgrade that moves
 * the constant fails the build instead of quietly skewing every elevation.
 */
export const MAPLIBRE_WORLD_CIRCUMFERENCE_M = 2 * Math.PI * GLOBE_RADIUS_M;

/**
 * GLSL: `float vtProjElev(float eleMeters, float mercY)` — the elevation
 * value projectTileFor3D actually needs in the CURRENT projection phase.
 * Paste AFTER the MapLibre prelude (PI comes from it; the transition
 * uniform exists only in the globe prelude, hence the #ifdef).
 */
export const VT_PROJ_ELEV_GLSL = `
float vtProjElev(float eleMeters, float mercY) {
#ifdef GLOBE
  if (u_projection_transition > 0.999) return eleMeters; // globe wants meters
#endif
  // mercator matrices consume mercator-unit z: meters / (2πR·cos(lat)),
  // with cos(lat) = sech(π(1 − 2y)) — the exact CPU mercatorZFromAltitude
  return eleMeters * cosh(PI * (1.0 - 2.0 * mercY)) * ${(1 / MAPLIBRE_WORLD_CIRCUMFERENCE_M).toExponential(10)};
}
`;

// ── THE GLOBE→MERCATOR BAND (B1, 2026-12-08) ────────────────────────────────
// Between about z11 and z12 MapLibre blends its OWN layers (terrain, imagery,
// symbols) from the globe to the flat projection: the globe prelude's
// interpolateProjectionFor3D returns mix(fallback × pos, globe × spherePos,
// u_projection_transition), with the transition = the style projection's
// transitionState ("globeness"). Custom layers are handed the globe data with
// projectionTransition 1 for the whole band (GlobeTransform
// .getProjectionDataForCustomLayer), so drawn with it they stayed pure globe
// and slid against the terrain until the snap at globeness 0. Measured with
// MapLibre's own matrices over the view (zoom3d band A/B, 1440): 0 px at 20°
// tilt (globe and flat agree near the view centre), up to 147 px at z11.8
// with 60° tilt. The fix has two halves:
//   · the transition uniform is set to MapLibre's own globeness
//     (customLayerTransition), so the prelude's mix runs as it does for
//     MapLibre's tiles;
//   · vtProject3D does the same mix with each side's own elevation unit —
//     meters on the sphere, mercator-unit z through the custom-layer fallback
//     matrix (its z column is scaled by worldSize / pixelsPerMeter, so it
//     consumes MercatorCoordinate z). projectTileFor3D cannot: it hands one
//     elevation to both sides.
// glElev.band.test.ts pins every MapLibre internal this relies on against
// the installed source.

/**
 * GLSL: `vec4 vtProject3D(vec2 xy, float eleMeters)` — clip position of a
 * mercator point at an elevation in METERS, blended exactly as MapLibre's own
 * 3D tiles are through the globe→mercator band. Paste after the prelude.
 */
export const VT_PROJECT_3D_GLSL = `
float vtMercZ(float eleMeters, float mercY) {
  return eleMeters * cosh(PI * (1.0 - 2.0 * mercY)) * ${(1 / MAPLIBRE_WORLD_CIRCUMFERENCE_M).toExponential(10)};
}
vec4 vtProject3D(vec2 xy, float eleMeters) {
#ifdef GLOBE
  vec4 g = u_projection_matrix * vec4(projectToSphere(xy, xy) * (1.0 + eleMeters / GLOBE_RADIUS), 1.0);
  if (u_projection_transition > 0.999) return g;
  vec4 f = u_projection_fallback_matrix * vec4(xy, vtMercZ(eleMeters, xy.y), 1.0);
  return mix(f, g, u_projection_transition);
#else
  return projectTileFor3D(xy, vtMercZ(eleMeters, xy.y));
#endif
}
`;

/** the parts of MapLibre's custom-layer projection data this needs */
export interface CustomProjectionData {
  mainMatrix: ArrayLike<number>;
  fallbackMatrix: ArrayLike<number>;
  projectionTransition: number;
}

/**
 * The transition a custom layer must draw with THIS frame: MapLibre's own
 * globeness (style.projection.transitionState, the value map._render hands
 * the transform and its tiles blend by) while the globe renders, 0 when the
 * flat projection does. A map without the getter keeps MapLibre's value.
 * Two property reads, no allocation: safe per frame.
 */
export function customLayerTransition(map: unknown, pd: { projectionTransition: number }): number {
  if (!(pd.projectionTransition > 0)) return 0;
  const t = (map as { style?: { projection?: { transitionState?: unknown } } } | null)?.style?.projection?.transitionState;
  return typeof t === "number" && Number.isFinite(t) ? Math.min(1, Math.max(0, t)) : pd.projectionTransition;
}

/**
 * The same frame in 64-bit numbers. MapLibre hands custom layers its flat matrix
 * in doubles but the globe's in 32 bits, which alone moves a plane 50 m from the
 * camera by a pixel a frame. The transform keeps the globe's in doubles too
 * (without the correction for the graphics chip's own arc tangent, which a point
 * worked out here does not need). Without that getter: MapLibre's data as it is.
 */
export function inDoubles<T extends CustomProjectionData>(map: unknown, pd: T): CustomProjectionData {
  if (!(pd.projectionTransition > 0)) return pd;
  const m = (map as { transform?: { modelViewProjectionMatrix?: unknown } } | null)?.transform?.modelViewProjectionMatrix;
  if (!(m instanceof Float64Array) || m.length !== 16) return pd;
  const size = Math.abs(pd.mainMatrix[15]) + Math.abs(pd.mainMatrix[14]);
  if (Math.abs(m[15] - pd.mainMatrix[15]) + Math.abs(m[14] - pd.mainMatrix[14]) > size * 1e-3) return pd; // not this frame's
  return { mainMatrix: m, fallbackMatrix: pd.fallbackMatrix, projectionTransition: pd.projectionTransition };
}

/** A layer's frame projection: the globe (or flat) main matrix, the mercator
 *  fallback and the transition actually drawn with. Arrays reused per frame. */
export class FrameProjection {
  // in doubles, as MapLibre hands them over: rounded to 32 bits a point near the camera moves by metres
  readonly main = new Float64Array(16);
  readonly fallback = new Float64Array(16);
  t = 0;
  valid = false;
  /** copy this frame's data (no allocation) */
  capture(pd: CustomProjectionData, t: number): void {
    this.main.set(pd.mainMatrix);
    this.fallback.set(pd.fallbackMatrix);
    this.t = t;
    this.valid = true;
  }
}

/**
 * CPU mirror of vtProject3D: the clip position (x, y, w) of a mercator point
 * at `eleMeters`, written into `out`. Picks and labels use it so they agree
 * with what the shader drew, band included.
 */
export function projectFrameClip(fp: FrameProjection, mx: number, my: number, eleMeters: number, out: Float64Array): Float64Array {
  const t = fp.t;
  let gx = 0, gy = 0, gw = 0;
  if (t > 0) {
    const p = mercatorToSphereVec(mx, my, eleMeters);
    const M = fp.main;
    gx = M[0] * p[0] + M[4] * p[1] + M[8] * p[2] + M[12];
    gy = M[1] * p[0] + M[5] * p[1] + M[9] * p[2] + M[13];
    gw = M[3] * p[0] + M[7] * p[1] + M[11] * p[2] + M[15];
    if (t > 0.999) { out[0] = gx; out[1] = gy; out[2] = gw; return out; }
  }
  // flat side: the fallback while the globe renders, the main matrix when flat
  const F = t > 0 ? fp.fallback : fp.main;
  const z = mercatorZFromAltitude(eleMeters, my);
  const fx = F[0] * mx + F[4] * my + F[8] * z + F[12];
  const fy = F[1] * mx + F[5] * my + F[9] * z + F[13];
  const fw = F[3] * mx + F[7] * my + F[11] * z + F[15];
  out[0] = fx + (gx - fx) * t;
  out[1] = fy + (gy - fy) * t;
  out[2] = fw + (gw - fw) * t;
  return out;
}

const _sphere = new Float64Array(3);
function mercatorToSphereVec(mx: number, my: number, eleMeters: number): Float64Array {
  const sx = mx * Math.PI * 2 + Math.PI;
  const sy = 2 * Math.atan(Math.exp(Math.PI - my * Math.PI * 2)) - Math.PI * 0.5;
  const len = Math.cos(sy), r = 1 + eleMeters / GLOBE_RADIUS_M;
  _sphere[0] = Math.sin(sx) * len * r;
  _sphere[1] = Math.sin(sy) * r;
  _sphere[2] = Math.cos(sx) * len * r;
  return _sphere;
}

// ── CLOSE UP (2026-12-28) ───────────────────────────────────────────────────
// Mike, zoomed way in on a plane: "the plane too it moved around". A graphics
// chip works in 32-bit numbers, and a place on the whole earth in 32 bits is
// only good to 1 or 2 metres. The step changes as the plane moves, so it jumped
// about: 5 px at close zoom 17, 45 px at 20 (planeUpClose.test.ts). So a layer
// that is looked at up close hands the chip ONE point near what it draws,
// projected here in doubles (NearFrame), and every vertex as a short way from
// that point: the big numbers cancel before the chip sees them.

/**
 * GLSL: `vec4 vtNear3D(vec2 d, float eleMeters)`, the same place vtProject3D
 * gives for `u_vtRef.xy + d`, without its rounding. Paste after the prelude.
 */
export const VT_NEAR_GLSL = `
uniform vec3 u_vtRef;       // the near point: mercator x, y and its elevation in metres
uniform vec4 u_vtRefFlat;   // its clip position on the flat map, from doubles
uniform vec4 u_vtRefGlobe;  // and on the globe
float vtSinhS(float x) { return abs(x) < 0.1 ? x * (1.0 + x * x / 6.0) : sinh(x); } // the built-in one loses small numbers
float vtSinS(float x) { return abs(x) < 0.1 ? x * (1.0 - x * x / 6.0) : sin(x); }
float vtMercPerM(float mercY) { return cosh(3.14159265 * (1.0 - 2.0 * mercY)) * ${(1 / MAPLIBRE_WORLD_CIRCUMFERENCE_M).toExponential(10)}; }
/** unit sphere: from the near point to the point d away from it */
vec3 vtSphereStep(vec2 d) {
  float l0 = 6.28318531 * u_vtRef.x + 3.14159265, dl = 6.28318531 * d.x;
  float p0 = 3.14159265 * (1.0 - 2.0 * u_vtRef.y), dp = -6.28318531 * d.y;
  float c0 = 1.0 / cosh(p0), c1 = 1.0 / cosh(p0 + dp);
  float dSinLat = vtSinhS(dp) * c0 * c1, dCosLat = -2.0 * sinh(p0 + 0.5 * dp) * vtSinhS(0.5 * dp) * c0 * c1;
  float h = 2.0 * vtSinS(0.5 * dl), dSinLon = cos(l0 + 0.5 * dl) * h, dCosLon = -sin(l0 + 0.5 * dl) * h;
  return vec3(dSinLon * c1 + sin(l0) * dCosLat, dSinLat, dCosLon * c1 + cos(l0) * dCosLat);
}
vec4 vtNear3D(vec2 d, float eleMeters) {
  float k0 = vtMercPerM(u_vtRef.y), k = d.y == 0.0 ? k0 : vtMercPerM(u_vtRef.y + d.y), de = eleMeters - u_vtRef.z;
  vec4 step3 = vec4(d, de * k + u_vtRef.z * (k - k0), 0.0);
#ifdef GLOBE
  if (u_projection_transition <= 0.0) return u_vtRefFlat + u_projection_fallback_matrix * step3;
  vec3 up = projectToSphere(u_vtRef.xy, u_vtRef.xy);
  vec4 g = u_vtRefGlobe + u_projection_matrix * vec4(vtSphereStep(d) * (1.0 + eleMeters / GLOBE_RADIUS) + up * (de / GLOBE_RADIUS), 0.0);
  if (u_projection_transition > 0.999) return g;
  return mix(u_vtRefFlat + u_projection_fallback_matrix * step3, g, u_projection_transition);
#else
  return u_vtRefFlat + u_projection_matrix * step3;
#endif
}
`;

/** The near point of a frame, for VT_NEAR_GLSL. Arrays reused per frame. */
export class NearFrame {
  readonly ref = new Float64Array(3);
  readonly flat = new Float64Array(4);
  readonly globe = new Float64Array(4);
  /** `t` = the transition drawn with. Pass a point in 32-bit numbers when the shader takes d as a difference from it. */
  aim(pd: Pick<CustomProjectionData, "mainMatrix" | "fallbackMatrix">, t: number, mx: number, my: number, eleMeters: number): this {
    const { mainMatrix: M } = pd, F = t > 0 ? pd.fallbackMatrix : M;
    this.ref[0] = mx; this.ref[1] = my; this.ref[2] = eleMeters;
    const z = mercatorZFromAltitude(eleMeters, my), p = mercatorToSphereVec(mx, my, eleMeters);
    for (let r = 0; r < 4; r++) {
      this.flat[r] = F[r] * mx + F[4 + r] * my + F[8 + r] * z + F[12 + r];
      this.globe[r] = M[r] * p[0] + M[4 + r] * p[1] + M[8 + r] * p[2] + M[12 + r];
    }
    return this;
  }
}

/** where VT_NEAR_GLSL's numbers go in a program */
export interface NearUniforms { ref: WebGLUniformLocation | null; flat: WebGLUniformLocation | null; globe: WebGLUniformLocation | null }
export function nearUniforms(gl: WebGLRenderingContext | WebGL2RenderingContext, p: WebGLProgram): NearUniforms {
  return { ref: gl.getUniformLocation(p, "u_vtRef"), flat: gl.getUniformLocation(p, "u_vtRefFlat"), globe: gl.getUniformLocation(p, "u_vtRefGlobe") };
}
export function bindNear(gl: WebGLRenderingContext | WebGL2RenderingContext, u: NearUniforms, n: NearFrame): void {
  if (u.ref) gl.uniform3f(u.ref, n.ref[0], n.ref[1], n.ref[2]);
  if (u.flat) gl.uniform4f(u.flat, n.flat[0], n.flat[1], n.flat[2], n.flat[3]);
  if (u.globe) gl.uniform4f(u.globe, n.globe[0], n.globe[1], n.globe[2], n.globe[3]);
}

const _clip = new Float64Array(3);
/** screen px (CSS) of a mercator point at an elevation, or null behind the camera */
export function projectFrameToScreen(fp: FrameProjection, mx: number, my: number, eleMeters: number, widthPx: number, heightPx: number): { x: number; y: number } | null {
  const c = projectFrameClip(fp, mx, my, eleMeters, _clip);
  if (!(c[2] > 0)) return null;
  return { x: ((c[0] / c[2] + 1) / 2) * widthPx, y: ((1 - c[1] / c[2]) / 2) * heightPx };
}
