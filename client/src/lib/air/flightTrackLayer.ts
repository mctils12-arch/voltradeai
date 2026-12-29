// FLIGHT TRACK 3D LAYER — the handoff-approved flight-track visualization
// (design_handoff_flight_track_3d, installed 2026-07-20). REPLACES the
// previous ArcLayer arcs+walls rendering of the selected aircraft's track.
//
// One MapLibre CustomLayerInterface (satLayer/airLayer/arcLayer are the
// template: same projection prelude, variant caching, failure latch) that
// draws, in order:
//   1. GROUND TRACE — the track draped on the topography,
//      a screen-space extruded ribbon ~3 px, #1e5fd6. Drawn through
//      altitude gaps (position history is real even when altitude wasn't
//      broadcast).
//   2. THE CURTAIN — one vertical world-space strip: top edge = the flight
//      path at its REAL recorded altitude, bottom edge = the terrain under
//      the track (it went 40 m into it until 2026-12-28, a wall under every
//      plane on a runway; the ground hides nothing of a track, so there is
//      no gap to seal). Vertex colors: the altitude ramp at 34% opacity on top,
//      the same color × [0.25, 0.28, 0.45] at the bottom.
//   3. ALTITUDE LINE — the track at altitude, ~4 px ribbon, vertex-colored
//      by the ramp (teal→blue→violet, min→max across the visible track).
//   4. MARKER — the selected aircraft (or its playback/scrub replay
//      position): class silhouette glyph #8fd0ff nose-along-track, a 1 px
//      AGL drop line (#bfe0ff @ 65%) and a soft ground dot.
//
// THE CRITICAL FIX (why the old curtain vanished at grazing angles) — the
// three rules from the handoff, expressed in MapLibre terms:
//   a. DRAPE THE BOTTOM EDGE 40 m *below* the re-sampled terrain (never a
//      constant sea-level base, never clamped to the top).
//   b. DOUBLE-SIDED: gl.disable(CULL_FACE) — a single-sided strip is
//      back-face-culled the moment the camera tilts past its plane.
//   c. TRANSPARENT GEOMETRY MUST NOT WRITE DEPTH, BUT MUST TEST IT:
//      MapLibre gives '2d' custom layers NO depth interaction at all
//      (painter: DepthMode.disabled above the opaque cutoff), while the
//      terrain mesh DOES write real depth into the main framebuffer — so
//      this layer explicitly sets gl.enable(DEPTH_TEST) + depthFunc(LEQUAL)
//      + depthMask(false) + depthRange(0,1) each frame. The curtain depth-
//      tests against the terrain (ridges in front occlude it correctly,
//      the below-ground overlap hides inside the mountain) and never
//      z-fights it (no writes). The painter's setDirty() after custom
//      render re-syncs MapLibre's own state tracking.
//
// Vertex layout, gap/antimeridian rules, GLOBE far-side fragment-discard
// and the constant-pixel-width ribbon extrusion are the proven arcLayer
// patterns (13-float layout), self-contained here so the orbital arc layer
// and the flight track can evolve independently.

import type {
  CustomLayerInterface,
  CustomRenderMethodInput,
  Map as MapLibreMap,
} from 'maplibre-gl';
import {
  ALT_LINE_WIDTH_PX,
  CURTAIN_ALPHA,
  CURTAIN_BELOW_TERRAIN_M,
  CURTAIN_BOTTOM_MUL,
  TRACE_ABOVE_TERRAIN_M,
  TRACE_RGBA,
  TRACE_WIDTH_PX,
  TZ_MARK_RGBA,
  TZ_MARK_WIDTH_PX,
  altRampColor,
} from './trackModel.js';
import { AIR_BAND, AIR_MESHES, AIR_MESH_STRIDE, BAND_COLORS, AIR_SHAPE, AIR_DIR_STEP_M, AIR_WORLD_GLSL, seedMetresPerDevicePixel } from './airLayer.js';
import type { TierReading } from '../deviceTier.js';
import { SmoothPass } from '../models/smoothPass.js';
import { CLOSE_MIN_PX, closeModel, CraftField, DEPTH_SLICE_NEAR, cssPixelRatio, freeShortSide, metresPerPx, requestCraft, selectedPx } from '../models/craftField.js';
import type { AirModel } from '../models/airTypes.js';
import { mercatorToSphere, mercatorZFromAltitude } from '../orbital/occlusion.js';
import { lonLatToMercator } from '../orbital/satBuffer.js';
import { VT_BEHIND_GLSL, behindUniforms, bindBehind, type BehindUniforms } from '../behindGround.js';
import { craftShaderKind } from '../models/programCache.js';
import { VT_HAZE_GLSL, bindHaze, farWidth, hazeOf, hazeUniforms, type HazeUniforms } from '../haze.js';
import { VT_NEAR_GLSL, NearFrame, bindNear, nearUniforms, type NearUniforms, inDoubles, FrameProjection, customLayerTransition, projectFrameToScreen } from '../glElev.js';
import { setGauge } from '../../render/perfMetrics.js';

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

/** floats per geometry vertex (the arcLayer-proven layout):
 *  [0..2] a_pos (mercX, mercY, z meters in the DISPLAY datum)
 *  [3..5] a_other (segment's other endpoint; = self for wall vertices)
 *  [6..8] a_ext (side −1|0|+1, dirSign, widthPx)
 *  [9..12] rgba */
export const FT_VERT_STRIDE = 13;
export const FT_VERTS_PER_SEG = 4;
export const FT_INDICES_PER_SEG = 6;

/**
 * SELECTED-AIRCRAFT VISIBILITY AT EVERY ZOOM (human 2026-09-30: "regardless
 * of zoom when on a plane I want to see the route in gray and what has been
 * flown — it disappears at different distances").
 *
 * Minimum on-screen width of every ribbon (ground trace, altitude line, the
 * plan's top edge/trace) in CSS px. Ribbon widths are authored in drawing-
 * buffer px, so on a DPR-3 phone the 1.5 px plan trace was 0.5 CSS px — at
 * far zoom, over a busy satellite base, that reads as nothing. The shader
 * clamps every ribbon to at least this many CSS px (× devicePixelRatio);
 * walls (side 0) are world-space and unaffected.
 */
export const TRACK_MIN_LINE_CSS_PX = 1.5;

/** Pure: the drawing-buffer px floor for ribbon width at this DPR. */
export function ribbonMinWidthPx(dpr: number): number {
  const d = Number.isFinite(dpr) && dpr > 0 ? Math.min(dpr, 4) : 1;
  return TRACK_MIN_LINE_CSS_PX * d;
}

/** Pure: the ribbon width the shader draws (mirrors FT_VERT_SRC). */
export function effectiveRibbonWidthPx(authoredPx: number, dpr: number): number {
  return Math.max(Math.abs(authoredPx), ribbonMinWidthPx(dpr));
}

/**
 * Pure: should the selected-aircraft layers depth-test? NEVER (2026-09-30).
 * Terrain ON already skipped it (MapLibre leaves '2d' custom layers no
 * usable depth there). Terrain OFF it was enabled with LEQUAL against a
 * depth buffer the OPAQUE raster base writes at a constant sublayer depth
 * (painter.getDepthModeForSublayer: 1 − (layer+1)·14/65536 ≈ 0.99…): our
 * real projected depth approaches 1 as the camera recedes (far zoom, globe,
 * high pitch toward the horizon), so past some distance every fragment
 * FAILED the test — the track and the gray plan vanished at "different
 * distances". Nothing on a terrain-off map legitimately occludes the
 * selected track; the far side of the globe is culled in the vertex shader.
 */
export function selectedTrackDepthTest(_terrainOn: boolean): boolean {
  return false;
}

/** Pure: device pixel ratio actually in effect for the canvas. */
export function canvasDpr(drawingBufferWidth: number, cssWidth: number | null | undefined): number {
  if (!cssWidth || !Number.isFinite(cssWidth) || cssWidth <= 0 || !Number.isFinite(drawingBufferWidth)) return 1;
  return drawingBufferWidth / cssWidth;
}

/** marker drop-line color #bfe0ff @ 65% (handoff §4). */
export const MARKER_LINE_RGBA: [number, number, number, number] =
  [0xbf / 255, 0xe0 / 255, 0xff / 255, 0.65];

/** marker glyph color #8fd0ff (handoff §4). */
export const MARKER_GLYPH_RGBA: [number, number, number, number] =
  [0x8f / 255, 0xd0 / 255, 0xff / 255, 1];

/** soft ground dot under the marker, #bfe0ff @ 80% (handoff §4). */
export const MARKER_DOT_RGBA: [number, number, number, number] =
  [0xbf / 255, 0xe0 / 255, 0xff / 255, 0.8];

/** glyph size on screen, px (airLayer's AIR_PIXELS sizing convention). */
export const MARKER_PIXELS = 30;
/** ground dot radius on screen, px. */
export const MARKER_DOT_PX = 5;

/** Everything the geometry builder needs — parallel arrays, one entry per
 *  densified track sample (trackModel.buildTrackSamples + the caller's
 *  terrain queries; the layer itself never touches the map API). */
export interface TrackGeomInput {
  /** normalized-mercator [x,y] pairs, length 2n. */
  merc: Float32Array;
  /** REAL altitude meters MSL per sample; NaN = altitude gap. length n. */
  altM: Float32Array;
  /** ground elevation per sample in the DISPLAY datum (queryTerrainElevation
   *  output — ALREADY exaggeration-scaled; 0 = terrain off / sea level). */
  groundZ: Float32Array;
  /** colour ramp domain (metres; trackModel.TRACK_ALT_DOMAIN_M). */
  altMin: number;
  altMax: number;
  /** the altitude each sample is COLOURED by (true MSL) where altM is a
   *  display height (above a flat map, lifted over the terrain mesh).
   *  Default: altM. */
  colorAltM?: Float32Array;
  /** REAL meters the curtain bottom sits below groundZ — the drape overlap.
   *  Callers pass CURTAIN_BELOW_TERRAIN_M with terrain ON (scaled by
   *  altScale internally so it stays 40 real meters under the exaggerated
   *  mesh) and 0 with terrain OFF (a flat sea-level base has no ridges to
   *  seal against). Default: CURTAIN_BELOW_TERRAIN_M. */
  drapeBelowM?: number;
  /** sample indices where the local UTC offset changed (tzCrossings.ts) —
   *  each gets a vertical amber mark line through the curtain, ground to
   *  altitude ("display it on … the curtain as a different color line",
   *  human 2026-08-11). Indices without altitude are skipped honestly. */
  tzMarkIdx?: number[];
}

/** Pure: index buffer for `segCount` independent quads (two triangles each;
 *  no index crosses a quad boundary, so no triangle can span a gap). */
export function buildQuadIndices(segCount: number): Uint32Array {
  const idx = new Uint32Array(segCount * FT_INDICES_PER_SEG);
  for (let s = 0; s < segCount; s++) {
    const v = s * FT_VERTS_PER_SEG;
    const o = s * FT_INDICES_PER_SEG;
    idx[o] = v; idx[o + 1] = v + 1; idx[o + 2] = v + 2;
    idx[o + 3] = v + 2; idx[o + 4] = v + 1; idx[o + 5] = v + 3;
  }
  return idx;
}

const wrapOk = (x0: number, x1: number): boolean => Math.abs(x0 - x1) <= 0.5;

/**
 * Pure: track samples → packed vertex array containing the ground trace,
 * the curtain and the altitude line (in that draw order), 4 verts per
 * surviving segment. `altScale` is the terrain exaggeration factor (1 when
 * terrain is off) — REAL altitudes are scaled into the display datum here;
 * groundZ is already in that datum.
 *
 * Segment rules:
 *  - trace: emitted between every consecutive sample pair on the same side
 *    of the antimeridian (position history is real through altitude gaps);
 *  - curtain + line: additionally require BOTH ends to have altitude
 *    (honest gaps).
 */
/**
 * Law IV feature cap for the trail, in TRAIL POINTS (this layer draws one
 * selected aircraft's history, not a population). Raised 512 → 2048
 * (2026-09-30, terrain-following): the cap is now the FULL-tier ceiling;
 * the per-device budget (terrainFollow.trackBudget: 2048 / 1024 / 512 by
 * tier) is what paintTrack actually decimates to, spending the extra
 * vertices where the terrain bends (refineForGround).
 *   2047 segs x 3 quads x 4 verts x FT_VERT_STRIDE(13) x 4B ≈ 1.28 MB
 *   + indices ≈ 0.15 MB — inside the declared 2 MB vramBudget.
 * Hoisted above its use; re-exported at the bottom as `maxFeatures`.
 */
export const FT_MAX_FEATURES = 2048;

let lastReportedOverCap = 0;

/** Surface an over-cap trail once per distinct size, so a long archived
 *  replay is visible in the HUD rather than quietly over budget. */
export function reportTrackPointCap(points: number): boolean {
  const over = points > FT_MAX_FEATURES;
  setGauge("flightTrack.points", points);
  setGauge("flightTrack.overCap", over ? points - FT_MAX_FEATURES : 0);
  if (over && points !== lastReportedOverCap) {
    lastReportedOverCap = points;
    // eslint-disable-next-line no-console
    console.warn(
      `[layer:flightTrack] trail has ${points} points, over the ${FT_MAX_FEATURES} cap by ${points - FT_MAX_FEATURES} — buffer exceeds its declared 2MB budget; decimation belongs at track assembly (tzMarkIdx is index-aligned here)`,
    );
  }
  if (!over) lastReportedOverCap = 0;
  return over;
}

export function buildTrackVertices(input: TrackGeomInput, altScale: number): Float32Array {
  // Law IV (PR8b): REPORT an over-cap trail, do NOT silently reshape it.
  //
  // Decimating here is a correctness trap, not a convenience: `tzMarkIdx`
  // indexes INTO these parallel arrays, so dropping samples desyncs the
  // timezone crossing marks that shipped in v1.0.671. Proper decimation
  // (MIN_POINT_SPACING_M with the mark indices remapped alongside) belongs
  // where the track is ASSEMBLED, not here where index alignment is
  // load-bearing. Until then this surfaces the condition instead of hiding
  // it — an unreported over-cap trail is exactly the silent degradation
  // CLAUDE.md's no-silent-caps rule forbids.
  reportTrackPointCap(Math.min(input.merc.length >> 1, input.altM.length, input.groundZ.length));
  const n = Math.min(
    input.merc.length >> 1,
    input.altM.length,
    input.groundZ.length,
  );
  const marks = input.tzMarkIdx ?? [];
  const maxSegs = Math.max(0, n - 1) * 3 + marks.length;
  const out = new Float32Array(maxSegs * FT_VERTS_PER_SEG * FT_VERT_STRIDE);
  let o = 0;
  const put = (
    x: number, y: number, z: number,
    ox: number, oy: number, oz: number,
    side: number, dir: number, w: number,
    r: number, g: number, b: number, a: number,
  ) => {
    out[o++] = x; out[o++] = y; out[o++] = z;
    out[o++] = ox; out[o++] = oy; out[o++] = oz;
    out[o++] = side; out[o++] = dir; out[o++] = w;
    out[o++] = r; out[o++] = g; out[o++] = b; out[o++] = a;
  };
  // ribbon quad between two endpoints (screen-space extrusion, arc pattern)
  const ribbon = (
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    w: number,
    ca: [number, number, number, number], cb: [number, number, number, number],
  ) => {
    put(ax, ay, az, bx, by, bz, -1, +1, w, ca[0], ca[1], ca[2], ca[3]);
    put(ax, ay, az, bx, by, bz, +1, +1, w, ca[0], ca[1], ca[2], ca[3]);
    put(bx, by, bz, ax, ay, az, -1, -1, w, cb[0], cb[1], cb[2], cb[3]);
    put(bx, by, bz, ax, ay, az, +1, -1, w, cb[0], cb[1], cb[2], cb[3]);
  };

  const { merc, altM, groundZ, altMin, altMax } = input;
  const tint = input.colorAltM ?? altM;
  const traceLift = TRACE_ABOVE_TERRAIN_M * altScale;
  const curtainDrop = (input.drapeBelowM ?? CURTAIN_BELOW_TERRAIN_M) * altScale;

  // 1) ground trace (draws through altitude gaps)
  for (let i = 0; i + 1 < n; i++) {
    const ax = merc[i * 2], ay = merc[i * 2 + 1];
    const bx = merc[i * 2 + 2], by = merc[i * 2 + 3];
    if (!wrapOk(ax, bx)) continue;
    ribbon(ax, ay, groundZ[i] + traceLift, bx, by, groundZ[i + 1] + traceLift,
      TRACE_WIDTH_PX, TRACE_RGBA, TRACE_RGBA);
  }
  // 2) the curtain (world-space wall quads: [top_i, bottom_i, top_j, bottom_j])
  for (let i = 0; i + 1 < n; i++) {
    if (Number.isNaN(altM[i]) || Number.isNaN(altM[i + 1])) continue; // honest gap
    const ax = merc[i * 2], ay = merc[i * 2 + 1];
    const bx = merc[i * 2 + 2], by = merc[i * 2 + 3];
    if (!wrapOk(ax, bx)) continue;
    const ca = altRampColor(tint[i], altMin, altMax);
    const cb = altRampColor(tint[i + 1], altMin, altMax);
    const topA = altM[i] * altScale, topB = altM[i + 1] * altScale;
    const botA = groundZ[i] - curtainDrop, botB = groundZ[i + 1] - curtainDrop;
    // side/dir/width all 0: side 0 zeroes the screen extrusion (world-space
    // quad) and the fragment edge rim; a_other = self.
    put(ax, ay, topA, ax, ay, topA, 0, 0, 0, ca[0], ca[1], ca[2], CURTAIN_ALPHA);
    put(ax, ay, botA, ax, ay, botA, 0, 0, 0,
      ca[0] * CURTAIN_BOTTOM_MUL[0], ca[1] * CURTAIN_BOTTOM_MUL[1], ca[2] * CURTAIN_BOTTOM_MUL[2],
      CURTAIN_ALPHA);
    put(bx, by, topB, bx, by, topB, 0, 0, 0, cb[0], cb[1], cb[2], CURTAIN_ALPHA);
    put(bx, by, botB, bx, by, botB, 0, 0, 0,
      cb[0] * CURTAIN_BOTTOM_MUL[0], cb[1] * CURTAIN_BOTTOM_MUL[1], cb[2] * CURTAIN_BOTTOM_MUL[2],
      CURTAIN_ALPHA);
  }
  // 3) altitude line (ramp-colored ribbon at altitude)
  for (let i = 0; i + 1 < n; i++) {
    if (Number.isNaN(altM[i]) || Number.isNaN(altM[i + 1])) continue;
    const ax = merc[i * 2], ay = merc[i * 2 + 1];
    const bx = merc[i * 2 + 2], by = merc[i * 2 + 3];
    if (!wrapOk(ax, bx)) continue;
    const ca = altRampColor(tint[i], altMin, altMax);
    const cb = altRampColor(tint[i + 1], altMin, altMax);
    ribbon(ax, ay, altM[i] * altScale, bx, by, altM[i + 1] * altScale,
      ALT_LINE_WIDTH_PX, [ca[0], ca[1], ca[2], 1], [cb[0], cb[1], cb[2], 1]);
  }
  // 4) tz-crossing marks: a vertical screen-extruded ribbon at the crossing
  // sample, curtain base → the flight path (the ribbon extrusion works for
  // vertical segments too — self/other differ only in z, so dirPx is the
  // screen-projected vertical and the normal offsets sideways). Drawn last
  // so the amber sits over the curtain fill it annotates.
  for (const mi of marks) {
    if (!(mi >= 0 && mi < n)) continue;
    if (Number.isNaN(altM[mi])) continue; // honest: no altitude, no mark line
    const x = merc[mi * 2], y = merc[mi * 2 + 1];
    const top = altM[mi] * altScale;
    const bot = groundZ[mi] - curtainDrop;
    if (top <= bot) continue;
    ribbon(x, y, bot, x, y, top, TZ_MARK_WIDTH_PX, TZ_MARK_RGBA, TZ_MARK_RGBA);
  }
  return o === out.length ? out : out.slice(0, o);
}

/** The moving live tail (followed aircraft): one trace + curtain + line
 *  segment from the last archived/crumb sample to the plane's glided
 *  position — rebuilt every glide tick without touching the main buffer. */
export interface TrackTail {
  fromMercX: number; fromMercY: number; fromAltM: number; fromGroundZ: number;
  toMercX: number; toMercY: number; toAltM: number; toGroundZ: number;
  altMin: number; altMax: number;
  /** the altitudes the two ends are coloured by (TrackGeomInput.colorAltM) */
  fromColorAltM?: number; toColorAltM?: number;
  drapeBelowM?: number;
  /** TERRAIN-FOLLOWING (2026-09-30): interior points between from and to,
   *  each with the RENDERED ground under it, so a long tail's trace and
   *  curtain bottom follow ridges instead of one straight quad. */
  inner?: ReadonlyArray<{ mercX: number; mercY: number; altM: number; groundZ: number }>;
  /** the stretch to the plane is an ESTIMATE (no real fix for over 30 s,
   *  lib/air/planeMotion.ts): drawn at TRACK_ESTIMATED_ALPHA of its colour */
  estimated?: boolean;
}

/** An estimated position (tail and plane) is drawn at this share of its
 *  normal opacity: visibly not the same thing as a recorded track. */
export const TRACK_ESTIMATED_ALPHA = 0.45;

/** Pure: tail → the same packed layout as buildTrackVertices (≤3 quads per
 *  piece; 1 piece + one per inner point). With an origin its x, y are the way
 *  from there: the tail ends at the plane, and in whole-earth numbers of 32
 *  bits that end jumps a metre at a time. */
export function buildTailVertices(tail: TrackTail, altScale: number, originX = 0, originY = 0): Float32Array {
  const inner = tail.inner ?? [];
  const n = inner.length + 2;
  const merc = new Float32Array(n * 2);
  const altM = new Float32Array(n);
  const groundZ = new Float32Array(n);
  merc[0] = tail.fromMercX - originX; merc[1] = tail.fromMercY - originY; altM[0] = tail.fromAltM; groundZ[0] = tail.fromGroundZ;
  inner.forEach((p, k) => {
    merc[(k + 1) * 2] = p.mercX - originX; merc[(k + 1) * 2 + 1] = p.mercY - originY; altM[k + 1] = p.altM; groundZ[k + 1] = p.groundZ;
  });
  merc[(n - 1) * 2] = tail.toMercX - originX; merc[(n - 1) * 2 + 1] = tail.toMercY - originY; altM[n - 1] = tail.toAltM; groundZ[n - 1] = tail.toGroundZ;
  const cFrom = tail.fromColorAltM, cTo = tail.toColorAltM;
  const colorAltM = cFrom != null && cTo != null && Number.isFinite(cFrom) && Number.isFinite(cTo)
    ? Float32Array.from({ length: n }, (_, k) => cFrom + ((cTo - cFrom) * k) / (n - 1)) : undefined;
  const out = buildTrackVertices(
    { merc, altM, groundZ, altMin: tail.altMin, altMax: tail.altMax, drapeBelowM: tail.drapeBelowM, colorAltM },
    altScale,
  );
  if (tail.estimated) {
    for (let a = FT_VERT_STRIDE - 1; a < out.length; a += FT_VERT_STRIDE) out[a] *= TRACK_ESTIMATED_ALPHA;
  }
  return out;
}

/** Exported for flightTrackLayer.test.ts — pins the projection/extrusion/
 *  cull contract (identical semantics to the arcLayer ribbon shader). */
export const FT_VERT_SRC = (prelude: string, define: string): string => `#version 300 es
${prelude}
${define}
${VT_NEAR_GLSL}
in vec3 a_pos;
in vec3 a_other;
in vec3 a_ext;    // x: side (-1|0|+1; 0 = world-space wall vertex), y: dirSign, z: widthPx
in vec4 a_color;
uniform vec2 u_viewport;
uniform float u_minWidthPx; // ribbon floor, drawing-buffer px (TRACK_MIN_LINE_CSS_PX × DPR)
uniform vec4 u_way;         // from a vertex's own x, y to its way from the near point: - xy, + zw
uniform float u_nearW;      // nothing nearer to the camera than this is drawn
uniform float u_farW;       // farther off than this a line thins out, to half (0 = never): it reads as distance
out vec4 v_color;
out float v_cull;
out float v_edge;
void main() {
  v_cull = 0.0;
  // up close the big numbers have to cancel before anything is worked out (glElev VT_NEAR_GLSL)
  vec2 d = (a_pos.xy - u_way.xy) + u_way.zw;
#ifdef GLOBE
  // far-side test — identical to satLayer/airLayer/arcLayer (0.998001 =
  // OCCLUSION_RADIUS²), flagged to the FRAGMENT stage: ribbons/walls fade
  // at the horizon instead of stretching to a snapped vertex. Runs through
  // the WHOLE globe↔mercator transition, not just full globe (same fix as
  // satLayer v1.0.563 — the transition is zoom-driven and PERSISTENT).
  if (u_projection_transition > 0.0 && u_projection_clipping_plane.w < 0.0) {
    vec3 satPos = projectToSphere(u_vtRef.xy + d) * (1.0 + a_pos.z / GLOBE_RADIUS);
    vec3 cam = u_projection_clipping_plane.xyz * (-1.0 / u_projection_clipping_plane.w);
    vec3 v = satPos - cam;
    float t = -dot(cam, v) / dot(v, v);
    if (t > 0.0 && t < 1.0) {
      vec3 closest = cam + t * v;
      if (dot(closest, closest) < 0.998001) v_cull = 1.0;
    }
  }
#endif
  vec4 self = vtNear3D(d, a_pos.z);
  vec4 other = vtNear3D((a_other.xy - u_way.xy) + u_way.zw, a_other.z);
  // a line that runs past the camera is cut there, so its width keeps the right direction
  float nw = u_nearW;
  if (self.w < nw && other.w > nw) self = mix(other, self, (other.w - nw) / (other.w - self.w));
  else if (other.w < nw && self.w > nw) other = mix(self, other, (self.w - nw) / (self.w - other.w));
  vec2 ndcSelf = self.xy / max(abs(self.w), 1e-9);
  vec2 ndcOther = other.xy / max(abs(other.w), 1e-9);
  vec2 dirPx = (ndcOther - ndcSelf) * a_ext.y * u_viewport;
  float len = length(dirPx);
  dirPx = len < 1e-6 ? vec2(1.0, 0.0) : dirPx / len;
  vec2 normalPx = vec2(-dirPx.y, dirPx.x) * a_ext.x;
  float widthPx = max(a_ext.z, u_minWidthPx);
  if (u_farW > 0.0) widthPx *= clamp(u_farW / max(self.w, 1e-9), 0.5, 1.0);
  vec2 offs = normalPx * (widthPx * 0.5) * 2.0 / u_viewport;
  gl_Position = self + vec4(offs * self.w, 0.0, 0.0);
  // MapLibre's own near plane stands 1/50 of the view's height in map pixels off: 150 m for a jet up high,
  // which cut the line off the plane when zoomed in on it. Depth is not tested here, so z only does the cutting.
  gl_Position.z = gl_Position.w - 1.999 * nw;
  v_color = a_color;
  v_edge = a_ext.x;
}`;

/** Exported for flightTrackLayer.test.ts — fragment discard + ribbon rim
 *  (side 0 wall vertices have v_edge 0, so the rim never eats the
 *  curtain's 34% alpha). */
export const FT_FRAG_SRC = `#version 300 es
precision highp float;
in vec4 v_color;
in float v_cull;
in float v_edge;
out vec4 o;
${VT_HAZE_GLSL}${VT_BEHIND_GLSL}
void main() {
  if (v_cull > 0.01) discard;
  o = vtHaze(v_color);
  o.a *= mix(1.0, 0.55, abs(v_edge)) * vtBehind();
}`;

/** Marker program: one anchored glyph/dot/drop-line in local pixel space
 *  (airLayer's anchor.w screen-constant pattern, single instance via
 *  uniforms). a_altFrac 0 = ground end, 1 = altitude end. Exported for
 *  flightTrackLayer.test.ts. */
export const FT_MARKER_VERT_SRC = (prelude: string, define: string): string => `#version 300 es
${prelude}
${define}
${VT_NEAR_GLSL}
${AIR_WORLD_GLSL}
in vec4 a_local;           // glyph: AIR_MESHES vertex (x, y, z, shade); dot: px (x, y) [z=0, w=1 defaults]
in float a_altFrac;
uniform float u_world;     // 1 = the aircraft mesh in WORLD space (airWorldVertex); 0 = screen-space dot / line
uniform float u_climb;     // climbRatio() tangent, for the world-space attitude
uniform float u_pxPerUnit; // device px per mesh unit (world path)
uniform float u_mppSeed;   // metres per device px at the view centre (world path step seed)
uniform vec2 u_viewportPx; // drawing buffer px (world path)
uniform vec2 u_anchor;     // way from the near point (glElev VT_NEAR_GLSL), mercator
uniform float u_altZ;      // altitude end, display-datum meters
uniform float u_groundZ;   // ground end, display-datum meters
uniform float u_rot;       // radians: heading - map bearing (fallback nose only)
uniform float u_heading;   // radians: track-tangent heading (0 = N, clockwise)
uniform float u_climbZ;    // climb ratio x altitude scale (display-datum m per m)
uniform float u_scaleClip; // clip units per local px at w=1
uniform float u_aspect;
uniform vec4 u_color;
out vec4 v_color;
void main() {
#ifdef GLOBE
  // same whole-transition far-side cull as FT_VERT_SRC above (satLayer
  // v1.0.563 fix) — the marker anchor must not draw as a far-side ghost
  // mid-transition either.
  if (u_projection_transition > 0.0 && u_projection_clipping_plane.w < 0.0) {
    vec3 satPos = projectToSphere(u_vtRef.xy + u_anchor) * (1.0 + u_altZ / GLOBE_RADIUS);
    vec3 cam = u_projection_clipping_plane.xyz * (-1.0 / u_projection_clipping_plane.w);
    vec3 v = satPos - cam;
    float t = -dot(cam, v) / dot(v, v);
    if (t > 0.0 && t < 1.0) {
      vec3 closest = cam + t * v;
      if (dot(closest, closest) < 0.998001) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_color = vec4(0.0);
        return;
      }
    }
  }
#endif
  vec4 anchor = vtNear3D(u_anchor, mix(u_groundZ, u_altZ, a_altFrac));
  // PATH-FOLLOWING NOSE — the same fix and reasoning as airLayer's shader
  // (2026-10-13): point the glyph along the SCREEN PROJECTION of its 3D
  // path (heading + climb), not a bearing-only screen rotation that drifts
  // under pitch/pan. u_rot stays as the degenerate-case fallback.
  vec2 stepXY = vec2(sin(u_heading), -cos(u_heading))
    * (${AIR_DIR_STEP_M.toFixed(1)} * cosh(3.14159265 * (1.0 - 2.0 * (u_vtRef.y + u_anchor.y))) / 40075016.686);
  float baseZ = mix(u_groundZ, u_altZ, a_altFrac);
  float stepZ = ${AIR_DIR_STEP_M.toFixed(1)} * u_climbZ * a_altFrac;
  vec2 aNdc = anchor.xy / anchor.w;
  vec4 ahead = vtNear3D(u_anchor + stepXY, baseZ + stepZ);
  vec2 dScr = vec2(0.0);
  if (ahead.w > 0.0) {
    dScr = ahead.xy / ahead.w - aNdc;
  } else {
    vec4 behind = vtNear3D(u_anchor - stepXY, baseZ - stepZ);
    if (behind.w > 0.0) dScr = aNdc - behind.xy / behind.w;
  }
  dScr.x *= u_aspect;
  vec2 fwd;
  if (anchor.w > 0.0 && dot(dScr, dScr) > 1e-14) {
    fwd = normalize(dScr);
  } else {
    fwd = vec2(sin(u_rot), cos(u_rot));
  }
  vec2 p = a_local.x * vec2(fwd.y, -fwd.x) + a_local.y * fwd;
  gl_Position = anchor + vec4(p.x * u_scaleClip / u_aspect, p.y * u_scaleClip, 0.0, 0.0) * anchor.w;
  v_color = u_color;
  if (u_world > 0.5) {
    // the aircraft itself: the SAME world-space mesh + attitude as airLayer
    // (2026-10-14 — the tracked plane drawn at the end of its own trail at
    // every zoom; nose along the track, pitched by the flight-path angle)
    gl_Position = airWorldVertex(anchor, u_anchor, baseZ, degrees(u_heading), u_climb, a_local.xyz,
                                 u_pxPerUnit, u_mppSeed, u_viewportPx);
    v_color.rgb *= a_local.w;
  }
  gl_Position.z = 0.0; // depth is not tested: never cut by the map's near plane, 150 m off for a jet up high
}`;

const FT_MARKER_FRAG_SRC = `#version 300 es
precision mediump float;
in vec4 v_color;
out vec4 o;
void main() { o = v_color; }`;

export interface TrackMarker {
  mercX: number;
  mercY: number;
  /** REAL altitude meters (scaled by altScale in the layer); NaN = altitude
   *  gap — glyph rides the ground trace, no drop line. */
  altM: number;
  /** display-datum ground meters under the marker. */
  groundZ: number;
  /** track-tangent heading, deg (0 = N, clockwise). */
  headingDeg: number;
  /** tangent of the flight-path angle (airLayer climbRatio); 0/absent = level.
   *  The glyph's nose pitches along it as seen from a tilted camera. */
  climb?: number;
  /** AIR_SHAPE code — the selected aircraft's class silhouette
   *  (symbols-not-dots holds for the marker too). */
  shape: number;
  /** the aircraft type's 3D model; null = the class silhouette above */
  model?: AirModel | null;
  /** standing on the ground (wheels down) */
  onGround?: boolean;
  /** the position is an ESTIMATE or held (no real fix for over 30 s): the
   *  glyph, drop line and ground dot are drawn at TRACK_ESTIMATED_ALPHA */
  estimated?: boolean;
}

// dot: a small circle fan in local px space (unit radius, scaled by u_scaleClip)
const DOT_SEGS = 20;
function buildDotFan(radiusPx: number): Float32Array {
  const v: number[] = [];
  for (let i = 0; i < DOT_SEGS; i++) {
    const a0 = (i / DOT_SEGS) * Math.PI * 2;
    const a1 = ((i + 1) / DOT_SEGS) * Math.PI * 2;
    v.push(0, 0, Math.cos(a0) * radiusPx, Math.sin(a0) * radiusPx,
      Math.cos(a1) * radiusPx, Math.sin(a1) * radiusPx);
  }
  return new Float32Array(v);
}

export class FlightTrackLayer implements CustomLayerInterface {
  readonly id: string;
  readonly type = 'custom' as const;
  readonly renderingMode = '2d' as const;

  private map: MapLibreMap | null = null;
  // geometry program (trace + curtain + line + tail)
  private program: WebGLProgram | null = null;
  private cachedVariant: string | null = null;
  private buffer: WebGLBuffer | null = null;
  private indexBuffer: WebGLBuffer | null = null;
  private tailBuffer: WebGLBuffer | null = null;
  private tailIndexBuffer: WebGLBuffer | null = null;
  private aPos = -1; private aOther = -1; private aExt = -1; private aColor = -1;
  private uViewport: WebGLUniformLocation | null = null;
  private uMinWidth: WebGLUniformLocation | null = null;
  private geomProj: Record<string, WebGLUniformLocation | null> = {};
  // marker program
  private mProgram: WebGLProgram | null = null;
  private mGlyphBuffer: WebGLBuffer | null = null;
  private mDotBuffer: WebGLBuffer | null = null;
  private mLineBuffer: WebGLBuffer | null = null;
  private mGlyphVerts = 0;
  private mGlyphShape = -1;
  private mALocal = -1; private mAAltFrac = -1;
  private mU: Record<string, WebGLUniformLocation | null> = {};
  private markerProj: Record<string, WebGLUniformLocation | null> = {};

  private verts: Float32Array | null = null;
  private indices: Uint32Array | null = null;
  private tailVerts: Float32Array | null = null;
  private tailIndices: Uint32Array | null = null;
  /** the last tail input (getTailEnd — the planned-route seam source). */
  private tail: TrackTail | null = null;
  private marker: TrackMarker | null = null;
  /** the selected plane as its own type's model */
  private readonly craft = new CraftField({ meshBudgetMB: 4 });
  private readonly smooth = new SmoothPass();
  private craftShown = false;
  private altScale = 1;
  private dirty = false;
  private tailDirty = false;
  // SELF-HEALING render failures (live report 2026-07-20: "the 3d trail/
  // curtain does not show" — the old boolean latch meant ONE transient GL
  // exception, e.g. a context loss during a terrain hiccup, killed the
  // layer for the whole session even after the context recovered). A
  // failure now DROPS the GL objects (stale handles from a lost context
  // would throw forever) and counts a streak; new data (setTrack — every
  // poll) re-arms a retry, which rebuilds on the healthy context. Only a
  // persistent streak with no successes stays disabled.
  private failStreak = 0;
  private static readonly MAX_FAIL_STREAK = 5;
  // last frame's projection (for CPU screen-projection of the floating tag
  // — the pickNearestAircraftScreen precedent, extended to mercator via the
  // prelude's own formula: matrix × [mercX, mercY, elevationMeters, 1])
  private lastMainMatrix: Float64Array | null = null;
  /** this frame's projection as drawn (band-blended), for the tag */
  private readonly frame = new FrameProjection();
  private lastTransition = 0;
  private uHaze: HazeUniforms | null = null;
  private uBehind: BehindUniforms | null = null;
  private uFarW: WebGLUniformLocation | null = null;
  /** the point everything here is drawn from: the plane, else the live end of its line, else the middle of the view */
  private readonly near = new NearFrame();
  private uNear: NearUniforms | null = null;
  private mNear: NearUniforms | null = null;
  private uWay: WebGLUniformLocation | null = null;
  private uNearW: WebGLUniformLocation | null = null;
  /** the card's "Flown track" toggle is off */
  private trackHidden = false;

  constructor(opts: { id?: string } = {}) {
    this.id = opts.id ?? 'flight-track-3d';
  }

  /** Cached GL context so `dispose()` needs no arguments (Law IV). */
  private glRef: AnyGl | null = null;

  onAdd(map: MapLibreMap, gl: AnyGl): void {
    this.map = map;
    // Law IV: cache the context so dispose() can free GL objects without the
    // caller holding a `gl`. MapLibre only hands one to onAdd/onRemove/render,
    // so a no-arg teardown is impossible without this.
    this.glRef = gl;
  }

  onRemove(_map: MapLibreMap, gl: AnyGl): void {
    this.dropGlObjects(gl);
    this.map = null;
  }

  /**
   * Law IV explicit teardown. Delegates to the layer's own onRemove path
   * using the cached context, so a view unmount (or the harness's
   * toggle-on/toggle-off leak assertion) can free everything without
   * holding a `gl`. Idempotent — onRemove nulls every handle, and GL
   * deletes on a lost context are no-ops.
   */
  dispose(): void {
    const gl = this.glRef;
    this.glRef = null;
    if (gl) this.onRemove(null as unknown as MapLibreMap, gl);
    this.map = null;
  }

  /** Forget every GL handle (deleting on a possibly-lost context is safe —
   *  deletes are no-ops there) so the next render rebuilds from scratch. */
  private dropGlObjects(gl?: AnyGl): void {
    try {
      if (gl) {
        for (const p of [this.program, this.mProgram]) if (p) gl.deleteProgram(p);
        for (const b of [this.buffer, this.indexBuffer, this.tailBuffer, this.tailIndexBuffer,
          this.mGlyphBuffer, this.mDotBuffer, this.mLineBuffer]) if (b) gl.deleteBuffer(b);
      }
    } catch { /* context gone — handles are already invalid */ }
    this.craft.dropGl(gl ? (gl as WebGL2RenderingContext) : null);
    this.smooth.dropGl(gl ?? null);
    this.program = this.mProgram = null;
    this.buffer = this.indexBuffer = this.tailBuffer = this.tailIndexBuffer = null;
    this.mGlyphBuffer = this.mDotBuffer = this.mLineBuffer = null;
    this.mGlyphShape = -1;
    this.cachedVariant = null;
    this.dirty = this.verts != null;
    this.tailDirty = this.tailVerts != null;
  }

  /** Replace the displayed track (null clears — the layer then costs
   *  nothing). altScale = terrain exaggeration (1 when terrain is off);
   *  input.groundZ is already in the exaggerated datum. */
  setTrack(input: TrackGeomInput | null, altScale = 1): void {
    this.altScale = altScale;
    this.verts = input ? buildTrackVertices(input, altScale) : null;
    this.indices = this.verts && this.verts.length
      ? buildQuadIndices(this.verts.length / FT_VERT_STRIDE / FT_VERTS_PER_SEG)
      : null;
    this.dirty = this.verts != null;
    this.failStreak = 0; // new data re-arms rendering after transient GL failures
    this.map?.triggerRepaint();
  }

  /** Run `fn` (setTail/setMarker calls) without asking MapLibre for a frame:
   *  the new tail and marker are drawn by the next frame the map draws for
   *  any other reason. The selected plane's paced path on an overloaded
   *  renderer (datamap, selectedPlaneRidesFrames) uses this so the plane
   *  advances on every frame the map draws anyway, without adding frames. */
  withoutRepaint(fn: () => void): void {
    const was = this.holdRepaint;
    this.holdRepaint = true;
    try { fn(); } finally { this.holdRepaint = was; }
  }
  private holdRepaint = false;
  private repaint(): void { if (!this.holdRepaint) this.map?.triggerRepaint(); }

  /** Update the live moving tail only (cheap per-glide-tick path). */
  setTail(tail: TrackTail | null): void {
    this.tail = tail;
    this.tailVerts = tail ? buildTailVertices(tail, this.altScale, tail.toMercX, tail.toMercY) : null;
    this.tailIndices = this.tailVerts && this.tailVerts.length
      ? buildQuadIndices(this.tailVerts.length / FT_VERT_STRIDE / FT_VERTS_PER_SEG)
      : null;
    this.tailDirty = this.tailVerts != null;
    this.repaint();
  }

  /** Hide the track + live tail (the card's "Flown track" toggle) while the
   *  marker keeps drawing; geometry is kept, so showing it again is instant. */
  setTrackHidden(hidden: boolean): void {
    this.trackHidden = hidden;
  }

  isTrackHidden(): boolean {
    return this.trackHidden;
  }

  /** Place/move the aircraft marker (null hides it). Cheap: uniforms only. */
  setMarker(m: TrackMarker | null): void {
    this.marker = m;
    this.repaint();
  }

  getMarker(): TrackMarker | null {
    return this.marker;
  }

  /**
   * Where the moving live tail currently ENDS, exactly as last drawn
   * (display datum: mercator x/y, altitude × altScale, ground as passed) —
   * null when no tail is drawn (the curtain then ends at the track's last
   * sample). The planned-route curtain (planCurtainLayer.ts) starts its seam
   * here every frame, so the gray and the colored curtain meet with no gap
   * and no overlap by construction.
   */
  getTailEnd(): { mercX: number; mercY: number; altZ: number; groundZ: number } | null {
    const t = this.tail;
    if (!t || !this.tailVerts || this.tailVerts.length === 0) return null;
    return { mercX: t.toMercX, mercY: t.toMercY, altZ: t.toAltM * this.altScale, groundZ: t.toGroundZ };
  }

  /** Rendered geometry vertex count (harness/test seam, arcLayer parity). */
  getVertexCount(): number {
    return (this.verts ? this.verts.length / FT_VERT_STRIDE : 0)
      + (this.tailVerts ? this.tailVerts.length / FT_VERT_STRIDE : 0);
  }

  getRenderFailed(): boolean {
    return this.failStreak >= FlightTrackLayer.MAX_FAIL_STREAK;
  }

  /**
   * Project a 3D track point (normalized mercator + REAL altitude meters)
   * to screen pixels using the SAME matrix the shader drew with last frame
   * — the floating tag anchors exactly above the drawn marker. Returns null
   * before the first frame or when the point is behind the camera /
   * far side of the globe.
   */
  projectToScreen(
    mercX: number,
    mercY: number,
    altM: number,
    widthPx: number,
    heightPx: number,
  ): { x: number; y: number } | null {
    const m = this.lastMainMatrix;
    if (!m) return null;
    const z = Number.isNaN(altM) ? 0 : altM * this.altScale;
    if (this.lastTransition > 0 && this.lastTransition <= 0.999 && this.frame.valid) {
      // the globe→mercator band: the shader's own blend (glElev vtProject3D)
      const q = projectFrameToScreen(this.frame, mercX, mercY, z, widthPx, heightPx);
      if (!q) return null;
      const qx = (q.x / widthPx) * 2 - 1, qy = 1 - (q.y / heightPx) * 2;
      return qx < -1.3 || qx > 1.3 || qy < -1.3 || qy > 1.3 ? null : q;
    }
    let p: [number, number, number];
    if (this.lastTransition > 0.999) {
      p = mercatorToSphere(mercX, mercY, z) as [number, number, number];
    } else {
      // pd.mainMatrix consumes MERCATOR-unit z, never meters — with raw
      // meters the tag flew off-screen in tilted mercator views (same
      // latent bug as the picks; pinned 2026-07-20)
      p = [mercX, mercY, mercatorZFromAltitude(z, mercY)];
    }
    const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    if (!(w > 0)) return null;
    const cx = (m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w;
    const cy = (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w;
    if (cx < -1.3 || cx > 1.3 || cy < -1.3 || cy > 1.3) return null;
    return { x: ((cx + 1) / 2) * widthPx, y: ((1 - cy) / 2) * heightPx };
  }

  render(gl: AnyGl, args: CustomRenderMethodInput): void {
    if (this.failStreak >= FlightTrackLayer.MAX_FAIL_STREAK) return;
    const hasGeom = !this.trackHidden && this.verts != null && this.verts.length > 0;
    const hasTail = !this.trackHidden && this.tailVerts != null && this.tailVerts.length > 0;
    if (!hasGeom && !hasTail && !this.marker && !this.tag) return; // nothing set → zero cost
    try {
      this.captureFrame(args);
      this.renderInner(gl as WebGL2RenderingContext, args, hasGeom, hasTail);
      this.placeTag(); // after the plane: with this frame's view, and at the size its model was drawn
      this.failStreak = 0; // a clean frame ends any failure streak
    } catch (e) {
      this.failStreak++;
      this.dropGlObjects(gl); // stale handles from a lost context throw forever
      // eslint-disable-next-line no-console
      console.error(
        `FlightTrackLayer: render failure ${this.failStreak}/${FlightTrackLayer.MAX_FAIL_STREAK} ` +
        '(GL objects dropped for a clean retry; map continues):', e);
    }
  }

  // ── the callsign tag over the plane (lib/air/planeTag.ts has the why) ──
  private tag: { mercX: number; mercY: number; altM: number } | null = null;
  private tagSink: ((p: { x: number; y: number } | null, markerPx: number) => void) | null = null;
  /** The tag stands over this point. `place` is called from inside every frame the layer draws, with where the
   *  point is in THAT frame (null = behind the camera or off screen); null takes the tag away. */
  setTag(at: { mercX: number; mercY: number; altM: number } | null, place: typeof this.tagSink = null): void {
    this.tag = at;
    this.tagSink = at ? place : null;
    if (at) this.repaint();
  }
  private placeTag(): void {
    const t = this.tag, el = this.map?.getCanvas();
    if (!t || !this.tagSink || !el) return;
    this.tagSink(this.projectToScreen(t.mercX, t.mercY, t.altM, el.clientWidth || 1, el.clientHeight || 1), this.getMarkerPx());
  }

  /** this frame's projection, kept for the CPU (the tag, picks). In doubles, as MapLibre hands it over. */
  private captureFrame(args: CustomRenderMethodInput): void {
    const pd0 = args.defaultProjectionData;
    if (!this.lastMainMatrix) this.lastMainMatrix = new Float64Array(16);
    // B1: MapLibre's own globeness through the globe→mercator band (glElev)
    this.lastTransition = customLayerTransition(this.map, pd0);
    const exact = inDoubles(this.map, pd0);
    this.lastMainMatrix.set(exact.mainMatrix);
    this.frame.capture(exact, this.lastTransition);
    const m = this.marker, t = this.tail, alt = (a: number): number => (Number.isFinite(a) ? a * this.altScale : 0);
    if (m) this.near.aim(exact, this.lastTransition, m.mercX, m.mercY, alt(m.altM));
    else if (t && this.tailVerts) this.near.aim(exact, this.lastTransition, t.toMercX, t.toMercY, alt(t.toAltM));
    else {
      const c = this.map?.getCenter?.(), q = lonLatToMercator(c?.lng ?? 0, c?.lat ?? 0);
      this.near.aim(exact, this.lastTransition, q.x, q.y, 0);
    }
  }

  /** a strip's own x, y (whole-earth numbers, or the way from `ox`, `oy`) as the way from the near point */
  private bindWay(gl: WebGL2RenderingContext, ox: number | null, oy = 0): void {
    if (!this.uWay) return;
    const [x, y] = this.near.ref, fx = Math.fround(x), fy = Math.fround(y);
    if (ox == null) gl.uniform4f(this.uWay, fx, fy, fx - x, fy - y);
    else gl.uniform4f(this.uWay, 0, 0, ox - x, oy - y);
  }

  private renderInner(
    gl: WebGL2RenderingContext,
    args: CustomRenderMethodInput,
    hasGeom: boolean,
    hasTail: boolean,
  ): void {
    const sd = craftShaderKind(gl, this.map, args.shaderData); // one program for globe and flat: a second one stopped the map while it was built, at about zoom 12
    if (this.program == null || this.cachedVariant !== sd.variantName) {
      this.compile(gl, sd.vertexShaderPrelude, sd.define, sd.variantName);
      this.dirty = this.verts != null;
      this.tailDirty = this.tailVerts != null;
      this.mGlyphShape = -1;
    }
    if (this.program == null || this.mProgram == null) return;

    // THE CRITICAL FIX (c), amended 2026-07-20 (probe-bisected): WITHOUT
    // terrain the depth buffer is the normal cleared-far one — depth-test
    // LEQUAL works and costs nothing. WITH terrain enabled MapLibre leaves
    // NO usable depth for '2d' custom layers (every fragment failed: the
    // trail was invisible, census 223 vs 2,502) — so the test is SKIPPED
    // there, and the part behind a ridge is drawn faint (behindGround.ts).
    // Never writes depth either way. MapLibre re-syncs its own tracked GL
    // state after custom layers via setDirty().
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const terrainOn = !!(this.map && (this.map as unknown as { getTerrain?: () => unknown }).getTerrain?.());
    // 2026-09-30: never depth-tested (selectedTrackDepthTest has the why —
    // the terrain-OFF LEQUAL test against the raster base's constant
    // sublayer depth failed every fragment once the camera was far enough)
    if (selectedTrackDepthTest(terrainOn)) gl.enable(gl.DEPTH_TEST);
    else gl.disable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(false);
    gl.depthRange(0, 1);
    // THE CRITICAL FIX (b): double-sided — never back-face-culled.
    gl.disable(gl.CULL_FACE);

    if (hasGeom || hasTail) {
      gl.useProgram(this.program);
      this.bindProjection(gl, args, this.geomProj);
      if (this.uNear) bindNear(gl, this.uNear, this.near);
      bindHaze(gl, this.uHaze, hazeOf(this.map, this.lastTransition, args.farZ));
      bindBehind(gl, this.uBehind, this.map, this.lastTransition, args.nearZ, args.farZ);
      if (this.uFarW) gl.uniform1f(this.uFarW, farWidth(this.map, this.lastTransition));
      const n = this.near, w = n.flat[3] + (n.globe[3] - n.flat[3]) * this.lastTransition;
      if (this.uNearW) gl.uniform1f(this.uNearW, Math.max(1e-6, Math.abs(w) * 0.02));
      if (this.uViewport) {
        gl.uniform2f(this.uViewport, gl.drawingBufferWidth || 1, gl.drawingBufferHeight || 1);
      }
      if (this.uMinWidth) {
        const cssW = (this.map as unknown as { getCanvas?: () => { clientWidth?: number } } | null)?.getCanvas?.()?.clientWidth;
        gl.uniform1f(this.uMinWidth, ribbonMinWidthPx(canvasDpr(gl.drawingBufferWidth || 1, cssW)));
      }
      if (hasGeom) {
        if (!this.buffer) this.buffer = gl.createBuffer();
        if (!this.indexBuffer) this.indexBuffer = gl.createBuffer();
        this.bindWay(gl, null);
        this.drawGeom(gl, this.buffer, this.indexBuffer, this.verts as Float32Array,
          this.indices as Uint32Array, this.dirty);
        this.dirty = false;
      }
      if (hasTail) {
        if (!this.tailBuffer) this.tailBuffer = gl.createBuffer();
        if (!this.tailIndexBuffer) this.tailIndexBuffer = gl.createBuffer();
        this.bindWay(gl, (this.tail as TrackTail).toMercX, (this.tail as TrackTail).toMercY);
        this.drawGeom(gl, this.tailBuffer, this.tailIndexBuffer, this.tailVerts as Float32Array,
          this.tailIndices as Uint32Array, this.tailDirty);
        this.tailDirty = false;
      }
      gl.disableVertexAttribArray(this.aPos);
      gl.disableVertexAttribArray(this.aOther);
      gl.disableVertexAttribArray(this.aExt);
      gl.disableVertexAttribArray(this.aColor);
    }

    if (this.marker) this.drawMarker(gl, args);
  }

  private drawGeom(
    gl: WebGL2RenderingContext,
    buf: WebGLBuffer | null,
    ibuf: WebGLBuffer | null,
    verts: Float32Array,
    indices: Uint32Array,
    upload: boolean,
  ): void {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibuf);
    if (upload) {
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    }
    const strideB = FT_VERT_STRIDE * 4;
    gl.enableVertexAttribArray(this.aPos);
    gl.vertexAttribPointer(this.aPos, 3, gl.FLOAT, false, strideB, 0);
    gl.enableVertexAttribArray(this.aOther);
    gl.vertexAttribPointer(this.aOther, 3, gl.FLOAT, false, strideB, 12);
    gl.enableVertexAttribArray(this.aExt);
    gl.vertexAttribPointer(this.aExt, 3, gl.FLOAT, false, strideB, 24);
    gl.enableVertexAttribArray(this.aColor);
    gl.vertexAttribPointer(this.aColor, 4, gl.FLOAT, false, strideB, 36);
    gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_INT, 0);
  }

  private drawMarker(gl: WebGL2RenderingContext, args: CustomRenderMethodInput): void {
    const m = this.marker as TrackMarker;
    gl.useProgram(this.mProgram);
    this.bindProjection(gl, args, this.markerProj);
    if (this.mNear) bindNear(gl, this.mNear, this.near); // aimed at the plane itself (captureFrame)

    const h = gl.drawingBufferHeight || 1;
    const w = gl.drawingBufferWidth || 1;
    if (this.mU.scaleClip) gl.uniform1f(this.mU.scaleClip, 2 / h);
    if (this.mU.aspect) gl.uniform1f(this.mU.aspect, w / h);
    if (this.mU.anchor) gl.uniform2f(this.mU.anchor, 0, 0);
    const hasAlt = !Number.isNaN(m.altM);
    const altZ = hasAlt ? m.altM * this.altScale : m.groundZ + TRACE_ABOVE_TERRAIN_M * this.altScale;
    if (this.mU.altZ) gl.uniform1f(this.mU.altZ, altZ);
    if (this.mU.groundZ) gl.uniform1f(this.mU.groundZ, m.groundZ);
    const bearing = this.map?.getBearing() ?? 0;
    if (this.mU.rot) gl.uniform1f(this.mU.rot, ((m.headingDeg - bearing) * Math.PI) / 180);
    if (this.mU.heading) gl.uniform1f(this.mU.heading, (m.headingDeg * Math.PI) / 180);
    if (this.mU.climbZ) gl.uniform1f(this.mU.climbZ, (Number.isFinite(m.climb) ? (m.climb as number) : 0) * this.altScale);
    if (this.mU.climb) gl.uniform1f(this.mU.climb, Number.isFinite(m.climb) ? (m.climb as number) : 0);
    if (this.mU.pxPerUnit) gl.uniform1f(this.mU.pxPerUnit, MARKER_PIXELS / 1.24);
    if (this.mU.viewportPx) gl.uniform2f(this.mU.viewportPx, w, h);
    if (this.mU.mppSeed) gl.uniform1f(this.mU.mppSeed, seedMetresPerDevicePixel(this.map, w, 8));
    if (this.mU.world) gl.uniform1f(this.mU.world, 0);

    if (!this.mDotBuffer) {
      this.mDotBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.mDotBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, buildDotFan(MARKER_DOT_PX), gl.STATIC_DRAW);
    }
    if (!this.mLineBuffer) {
      this.mLineBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.mLineBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 1]), gl.STATIC_DRAW);
    }
    const fade = m.estimated ? TRACK_ESTIMATED_ALPHA : 1;
    const faded = (c: [number, number, number, number]): number[] => (fade === 1 ? c : [c[0], c[1], c[2], c[3] * fade]);
    const shape = Number.isFinite(m.shape) ? m.shape : AIR_SHAPE.DEFAULT;
    if (!this.mGlyphBuffer || this.mGlyphShape !== shape) {
      if (!this.mGlyphBuffer) this.mGlyphBuffer = gl.createBuffer();
      // the class's 3D mesh in local units (world-space path sizes it to
      // MARKER_PIXELS via u_pxPerUnit)
      const mesh = AIR_MESHES[shape] ?? AIR_MESHES[AIR_SHAPE.DEFAULT];
      gl.bindBuffer(gl.ARRAY_BUFFER, this.mGlyphBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, mesh, gl.STATIC_DRAW);
      this.mGlyphVerts = mesh.length / AIR_MESH_STRIDE;
      this.mGlyphShape = shape;
    }

    // standing on the ground as a full-size model: nothing to drop a line to
    if (m.onGround && this.drawMarkerModel(gl, args, m, hasAlt ? m.altM : 0, w)) return;
    // 1) AGL drop line (only when altitude is known — never invent AGL)
    if (hasAlt) {
      if (this.mU.color) gl.uniform4fv(this.mU.color, faded(MARKER_LINE_RGBA));
      gl.disableVertexAttribArray(this.mALocal);
      gl.vertexAttrib4f(this.mALocal, 0, 0, 0, 1);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.mLineBuffer);
      gl.enableVertexAttribArray(this.mAAltFrac);
      gl.vertexAttribPointer(this.mAAltFrac, 1, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.LINES, 0, 2);
      gl.disableVertexAttribArray(this.mAAltFrac);
    }
    // 2) soft ground dot (altFrac 0)
    if (this.mU.color) gl.uniform4fv(this.mU.color, faded(MARKER_DOT_RGBA));
    gl.vertexAttrib1f(this.mAAltFrac, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.mDotBuffer);
    gl.enableVertexAttribArray(this.mALocal);
    gl.vertexAttribPointer(this.mALocal, 2, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, DOT_SEGS * 3);
    if (this.drawMarkerModel(gl, args, m, hasAlt ? m.altM : altZ / (this.altScale || 1), w)) {
      gl.disableVertexAttribArray(this.mALocal);
      return;
    }
    // 3) the aircraft at altitude (altFrac 1): world-space 3D mesh, nose
    // along the track, pitched by the climb (airLayer's airWorldVertex)
    if (this.mU.color) gl.uniform4fv(this.mU.color, faded(MARKER_GLYPH_RGBA));
    if (this.mU.world) gl.uniform1f(this.mU.world, 1);
    gl.vertexAttrib1f(this.mAAltFrac, 1);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.mGlyphBuffer);
    gl.vertexAttribPointer(this.mALocal, AIR_MESH_STRIDE, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, this.mGlyphVerts);
    if (this.mU.world) gl.uniform1f(this.mU.world, 0);
    gl.disableVertexAttribArray(this.mALocal);
  }

  /** True when the selected plane's own model was drawn. While it is still
   *  downloading (or the type has none) the class silhouette stands in. */
  private drawMarkerModel(gl: WebGL2RenderingContext, args: CustomRenderMethodInput, m: TrackMarker, altM: number, bufferW: number): boolean {
    this.craftShown = false;
    const wake = () => { this.map?.triggerRepaint(); };
    if (!m.model || !requestCraft(m.model.model, wake) || !this.craft.prepare(gl, args, this.map, wake)) return false;
    const zoom = this.map?.getZoom() ?? 0, floorCss = selectedPx(zoom, freeShortSide(this.map), m.onGround ? 0 : Math.max(0, altM - m.groundZ), metresPerPx(zoom, this.map?.getCenter?.().lat ?? 0));
    const px = Math.max(floorCss, m.model.lengthM * this.pxPerMetre(m.mercX, m.mercY, altM * this.altScale));
    const weak = (globalThis as { __vtDeviceTier?: TierReading }).__vtDeviceTier?.tier === 'minimal';
    this.craftPx = px;
    const close = !weak && px >= CLOSE_MIN_PX && requestCraft(closeModel(m.model.model), () => this.map?.triggerRepaint());
    this.craft.setItems([{
      model: m.model.model, mercX: m.mercX, mercY: m.mercY, altM, headingDeg: m.headingDeg,
      climb: Number.isFinite(m.climb) ? (m.climb as number) : 0, velX: 0, velY: 0, ground: !!m.onGround, scaleX: 1, scaleY: 1,
      floorPx: floorCss * cssPixelRatio(this.map, bufferW),
      band: m.onGround || Number.isNaN(m.altM) ? AIR_BAND.GROUND : m.altM < 3000 ? AIR_BAND.LOW : AIR_BAND.CRUISE, paint: m.model.painted?.paint, hi: true, close,
    }], m.mercX, m.mercY, altM);
    this.smooth.at(gl, this.frame, { mercX: m.mercX, mercY: m.mercY, altZ: altM * this.altScale }, px * cssPixelRatio(this.map, bufferW) * 0.95, DEPTH_SLICE_NEAR, wake, () =>
      this.craft.draw(gl, args, this.map, this.frame, { altScale: this.altScale, alpha: m.estimated ? TRACK_ESTIMATED_ALPHA : 1, bandColors: BAND_COLORS, dateMs: Date.now() }), this.craft.boxOf(gl, this.map, this.frame, { altScale: this.altScale, dateMs: Date.now() }));
    this.craftShown = this.craft.size > 0;
    return this.craftShown;
  }

  /** CSS px a metre covers at this place in this frame. Not the map's zoom: for a plane up high that is the ground's. */
  private pxPerMetre(x: number, y: number, z: number): number {
    const el = this.map?.getCanvas?.(), W = el?.clientWidth || 1, H = el?.clientHeight || 1;
    const at = projectFrameToScreen(this.frame, x, y, z, W, H);
    if (!at) return 0;
    const m = mercatorZFromAltitude(1, y);
    return Math.max(...[[m, 0, 0], [0, m, 0], [0, 0, 1]].map(([a, b, c]) => {
      const q = projectFrameToScreen(this.frame, x + a, y + b, z + c, W, H);
      return q ? Math.hypot(q.x - at.x, q.y - at.y) : 0;
    }));
  }

  private craftPx = 0;
  /** how long the selected plane's model is on screen, CSS px (0 = the plain shape) */
  getMarkerPx(): number { return this.craftShown ? this.craftPx : 0; }

  /** the selected plane was drawn as its own type's model (harness seam) */
  isMarkerModelShown(): boolean { return this.craftShown; }

  private bindProjection(
    gl: WebGL2RenderingContext,
    args: CustomRenderMethodInput,
    u: Record<string, WebGLUniformLocation | null>,
  ): void {
    const pd = args.defaultProjectionData;
    if (u.matrix) gl.uniformMatrix4fv(u.matrix, false, pd.mainMatrix);
    if (u.tile) {
      gl.uniform4f(u.tile, pd.tileMercatorCoords[0], pd.tileMercatorCoords[1],
        pd.tileMercatorCoords[2], pd.tileMercatorCoords[3]);
    }
    if (u.clip) {
      gl.uniform4f(u.clip, pd.clippingPlane[0], pd.clippingPlane[1],
        pd.clippingPlane[2], pd.clippingPlane[3]);
    }
    if (u.trans) gl.uniform1f(u.trans, this.lastTransition);
    if (u.fallback) gl.uniformMatrix4fv(u.fallback, false, pd.fallbackMatrix);
  }

  private compile(gl: WebGL2RenderingContext, prelude: string, define: string, variant: string): void {
    for (const p of [this.program, this.mProgram]) if (p) gl.deleteProgram(p);
    this.program = this.mProgram = null;
    const mk = (type: number, src: string): WebGLShader => {
      const sh = gl.createShader(type);
      if (!sh) throw new Error('FlightTrackLayer: createShader failed');
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error('FlightTrackLayer: shader compile failed: ' + log);
      }
      return sh;
    };
    const link = (vsSrc: string, fsSrc: string): WebGLProgram => {
      const vs = mk(gl.VERTEX_SHADER, vsSrc);
      const fs = mk(gl.FRAGMENT_SHADER, fsSrc);
      const p = gl.createProgram();
      if (!p) throw new Error('FlightTrackLayer: createProgram failed');
      gl.attachShader(p, vs);
      gl.attachShader(p, fs);
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(p);
        gl.deleteProgram(p);
        throw new Error('FlightTrackLayer: program link failed: ' + log);
      }
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      return p;
    };
    const proj = (p: WebGLProgram): Record<string, WebGLUniformLocation | null> => ({
      matrix: gl.getUniformLocation(p, 'u_projection_matrix'),
      tile: gl.getUniformLocation(p, 'u_projection_tile_mercator_coords'),
      clip: gl.getUniformLocation(p, 'u_projection_clipping_plane'),
      trans: gl.getUniformLocation(p, 'u_projection_transition'),
      fallback: gl.getUniformLocation(p, 'u_projection_fallback_matrix'),
    });
    const gp = link(FT_VERT_SRC(prelude, define), FT_FRAG_SRC);
    this.program = gp;
    this.aPos = gl.getAttribLocation(gp, 'a_pos');
    this.aOther = gl.getAttribLocation(gp, 'a_other');
    this.aExt = gl.getAttribLocation(gp, 'a_ext');
    this.aColor = gl.getAttribLocation(gp, 'a_color');
    this.uViewport = gl.getUniformLocation(gp, 'u_viewport');
    this.uMinWidth = gl.getUniformLocation(gp, 'u_minWidthPx');
    this.geomProj = proj(gp);
    this.uNear = nearUniforms(gl, gp);
    this.uHaze = hazeUniforms(gl, gp);
    this.uBehind = behindUniforms(gl, gp);
    this.uFarW = gl.getUniformLocation(gp, 'u_farW');
    this.uWay = gl.getUniformLocation(gp, 'u_way');
    this.uNearW = gl.getUniformLocation(gp, 'u_nearW');

    const mp = link(FT_MARKER_VERT_SRC(prelude, define), FT_MARKER_FRAG_SRC);
    this.mProgram = mp;
    this.mALocal = gl.getAttribLocation(mp, 'a_local');
    this.mAAltFrac = gl.getAttribLocation(mp, 'a_altFrac');
    this.mU = {
      anchor: gl.getUniformLocation(mp, 'u_anchor'),
      altZ: gl.getUniformLocation(mp, 'u_altZ'),
      groundZ: gl.getUniformLocation(mp, 'u_groundZ'),
      rot: gl.getUniformLocation(mp, 'u_rot'),
      heading: gl.getUniformLocation(mp, 'u_heading'),
      climbZ: gl.getUniformLocation(mp, 'u_climbZ'),
      climb: gl.getUniformLocation(mp, 'u_climb'),
      world: gl.getUniformLocation(mp, 'u_world'),
      pxPerUnit: gl.getUniformLocation(mp, 'u_pxPerUnit'),
      mppSeed: gl.getUniformLocation(mp, 'u_mppSeed'),
      viewportPx: gl.getUniformLocation(mp, 'u_viewportPx'),
      scaleClip: gl.getUniformLocation(mp, 'u_scaleClip'),
      aspect: gl.getUniformLocation(mp, 'u_aspect'),
      color: gl.getUniformLocation(mp, 'u_color'),
    };
    this.markerProj = proj(mp);
    this.mNear = nearUniforms(gl, mp);
    this.cachedVariant = variant;
  }
}

// ── Law IV budget declaration ───────────────────────────────────────────────
// The trail is a quad strip: FT_VERT_STRIDE(13) floats x FT_VERTS_PER_SEG(4)
// per segment, 3 quads (trace, curtain, line) per segment.
//   2047 x 3 x 4 x 13 x 4B ≈ 1.28 MB + indices ≈ 0.15 MB + the tail strip
// (≤ 25 pieces). 2048 is the full-tier ceiling (terrainFollow.trackBudget). maxFeatures counts TRAIL POINTS,
// not aircraft — this layer draws one selected aircraft's history.
export const maxFeatures = FT_MAX_FEATURES;
export const vramBudget = 2 + 4; // MB: track strips, then the selected plane's model
