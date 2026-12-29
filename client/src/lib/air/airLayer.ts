// TRUE-ALTITUDE AIRCRAFT — EARTH TWIN E3 (research/earth_twin_program.md V2;
// the original directive's "see the planes at altitude").
//
// A MapLibre CustomLayerInterface (satLayer/modelLayer are the template:
// same projection prelude, variant caching, far-side cull, failure latch)
// that draws every live aircraft as a heading-oriented plane SILHOUETTE at
// its REAL barometric altitude via projectTileFor3D — with pitch + 3D
// terrain, planes visibly fly above the ground instead of being painted on
// it. WebGL2 instancing: a small static silhouette mesh PER CLASS (decoded
// from the broadcast ADS-B emitter category — symbols-not-dots, in 3D) + a
// 6-float instance record per aircraft (~240KB at the 10k cap — a trivial
// per-tick upload), drawn one instanced call per contiguous class group,
// plus one LINES pass drawing every aircraft's altitude drop-line to the
// surface (fades toward the ground end; degenerate for ground traffic).
//
// LOD SPLIT (charter E3): below AIR_3D_MIN_ZOOM the existing 2D class-icon
// symbol layer covers the map (altitude is sub-pixel at continent zooms and
// the icon system carries CLASS — symbols-not-dots preserved); at/above the
// split the icons hand off to these 3D silhouettes. One representation at a
// time, never both.
//
// ALTITUDE HONESTY: baro altitude rendered as-is (msl, registry altitudeRef);
// on-ground aircraft sit at 0. When 3D terrain is enabled the altitude is
// scaled by the SAME exaggeration factor the terrain mesh uses (setAltScale)
// so the vertical datum matches — a plane above a peak stays above the
// exaggerated peak ("never intersect mountains" by construction for honest
// baro; junk baro is a data property the card already exposes, never
// silently corrected). Color = the SAME altitude bands the 2D layer uses
// (ground grey / <3000m amber / cruise blue) — one decode, both renderers.

import type {
  CustomLayerInterface,
  CustomRenderMethodInput,
  Map as MapLibreMap,
} from 'maplibre-gl';
import { lonLatToMercator } from '../orbital/satBuffer.js';
import { mercatorToSphere, mercatorZFromAltitude } from '../orbital/occlusion.js';
import { fastestPlanePx } from './planePace.js';
import { restLabels, waitForFrame } from '../orbital/glidePace.js';
import { GLIDE_FRAME_SEC, GLIDE_STEP_PX, delayForSpeedSec } from '../orbital/satLayer.js';
import { AIR_GLIDE_STEP_MS, MAX_AIR_GLIDE_SEC, airGlideDtSec, mercVelPerSec, shouldGlidePerFrame } from './airGlide.js';
import { VT_HAZE_GLSL, bindHaze, hazeOf, hazeUniforms, type HazeUniforms } from '../haze.js';
import { VT_NEAR_GLSL, NearFrame, bindNear, nearUniforms, type NearUniforms, inDoubles, FrameProjection, customLayerTransition, projectFrameClip } from '../glElev.js';
import { applyFeatureCap } from '../../render/layerContract.js';
import { isOverloaded, type TierReading } from '../deviceTier.js';
import { FAR_MAX_PX } from '../models/vtm2.js';
import { CraftField, chooseClose, viewMargin, metresPerPx, craftFloorPx, craftTriangleBudget, craftTris, cssPixelRatio, planCraft, requestCraft, type CraftCandidate, type CraftItem } from '../models/craftField.js';
import { paintedModelFor, type AirModel } from '../models/airTypes.js';
import { WEB_MERCATOR_CIRCUMFERENCE_M } from '../lod.js';

/** The 2D↔3D hand-off zoom: symbols below, silhouettes at/above.
 *
 *  DELIBERATELY FRACTIONAL (2026-07-18 vanish fix, drive-reproduced): the
 *  2D icon layer's maxzoom is this value, and MapLibre's worker skips
 *  building SYMBOL BUCKETS in any tile whose integer zoom >= the layer's
 *  maxzoom (isHidden(tileZoom) uses >=), while the tile cover switches to
 *  z8 tiles at map zoom ~7.95 (+0.05 cover bias). With the old integer 8,
 *  map zooms [7.95, 8.0) displayed z8 tiles containing NO icon buckets and
 *  the 3D layer wasn't drawing yet — planes VANISHED in the dead band
 *  (velocity whiskers survived: the vec layer has no maxzoom). At 8.05 the
 *  z8 tiles DO build buckets (8 < 8.05), icons run to exactly 8.05, and
 *  the 3D gate uses the SAME constant — no gap, no overlap. The repo's
 *  4.5 lowZoom split is fractional for the same structural reason. */
export const AIR_3D_MIN_ZOOM = 8.05;

/** floats per instance: mercX, mercY, altMeters, headingDeg, band, shape,
 *  velX, velY, climb. vel* are DISPLAY-ONLY dead-reckoning rates in normalized-
 *  mercator units per second (airGlide.mercVelPerSec — broadcast track +
 *  ground speed; 0 = frozen: on-ground / not broadcast). The shader glides
 *  base + vel·u_dtSec between polls, capped at MAX_AIR_GLIDE_SEC; fields
 *  [0..5] keep their pre-glide offsets so stride-agnostic readers survive
 *  the extension (the satBuffer velocity-extension precedent). climb
 *  (2026-10-13) is climbRatio(): the tangent of the flight-path angle the
 *  silhouette's nose follows; appended for the same reason. */
export const AIR_INST_STRIDE = 9;

/** Steepest path the nose shows going up and coming down: 15 and 7 degrees, about what an airliner does. */
export const AIR_MAX_CLIMB = Math.tan((15 * Math.PI) / 180);
export const AIR_MAX_DESCENT = Math.tan((7 * Math.PI) / 180);
/** Past this a rate and a speed cannot belong together (an old rate beside a new speed): the plane is drawn level. */
export const AIR_IMPOSSIBLE_CLIMB = Math.tan((22 * Math.PI) / 180);

/** Is this plane on the ground? Its own word first. Without that word (a recorded flight keeps only heights): height 0,
 *  which is what a fix on the ground is stored as; a height below the ground it is over; or both low and slow. */
export function onSurface(p: { flag?: boolean | null; altM: number | null | undefined; groundM?: number | null; gsMs?: number | null }): boolean {
  if (p.flag) return true;
  if (p.altM == null || !Number.isFinite(p.altM)) return false;
  const gs = p.gsMs != null && Number.isFinite(p.gsMs) ? p.gsMs : null;
  if (gs != null && gs > 100) return false; // no wheel turns that fast
  if (p.altM === 0) return true;
  if (p.groundM == null || !Number.isFinite(p.groundM) || gs == null) return false;
  const h = p.altM - p.groundM;
  return h < -30 || (h < 15 && gs < 18);
}

/** Distance ahead along the track (m) projected to find the nose's screen
 *  direction. Projection keeps straight lines straight, so any step gives
 *  the same direction; 400 m keeps float32 deltas well-conditioned from z8
 *  up while staying in front of the camera in practice. */
export const AIR_DIR_STEP_M = 400;

/** Pure: tangent of the flight-path angle from the BROADCAST vertical rate
 *  and ground speed (m/s). 0 = level or unknown (ground, either rate
 *  missing, or under 1 m/s of ground speed — never a guessed slope). */
export function climbRatio(
  verticalRateMs: number | null | undefined,
  groundSpeedMs: number | null | undefined,
  onGround?: boolean | null,
): number {
  if (onGround || verticalRateMs == null || groundSpeedMs == null) return 0;
  if (!Number.isFinite(verticalRateMs) || !Number.isFinite(groundSpeedMs) || groundSpeedMs < 1) return 0;
  const r = verticalRateMs / groundSpeedMs;
  if (Math.abs(r) > AIR_IMPOSSIBLE_CLIMB) return 0;
  return Math.min(AIR_MAX_CLIMB, Math.max(-AIR_MAX_DESCENT, r));
}

/** altitude band codes (match the 2D layer's ALT_COLOR semantics). */
export const AIR_BAND = { GROUND: 0, LOW: 1, CRUISE: 2 } as const;

/** silhouette shape codes — decoded from the broadcast ADS-B emitter
 *  category ONLY (a catalogued field; no category → the generic default,
 *  never a guessed class). */
export const AIR_SHAPE = { DEFAULT: 0, LIGHT: 1, HEAVY: 2, PERF: 3, ROTOR: 4 } as const;

/** ADS-B emitter category (DO-260 A1..A7, as broadcast) → silhouette.
 *  A1 light / A2-A4 small-to-large fixed-wing (the generic airliner) /
 *  A5 heavy / A6 high-performance / A7 rotorcraft. Anything else —
 *  missing, or the B/C categories (gliders, UAVs, surface vehicles) —
 *  stays DEFAULT. */
export function shapeForCategory(category: string | null | undefined): number {
  switch (String(category || '').toUpperCase()) {
    case 'A1': return AIR_SHAPE.LIGHT;
    case 'A5': return AIR_SHAPE.HEAVY;
    case 'A6': return AIR_SHAPE.PERF;
    case 'A7': return AIR_SHAPE.ROTOR;
    default: return AIR_SHAPE.DEFAULT;
  }
}

/**
 * Top-view airliner silhouette as a local-space triangle soup (x,y pairs;
 * nose +Y, wingspan X, extent within [-0.62, 0.62]). Deterministic and
 * generic by design — the CLASS-specific detail lives in the 2D icons and
 * the click card; this is the "silhouette" rung of the charter's
 * icon → silhouette → model ramp.
 */
export const PLANE_SILHOUETTE: Float32Array = new Float32Array([
  // fuselage (two triangles, slim rectangle)
  -0.06, -0.48, 0.06, -0.48, 0.06, 0.44,
  -0.06, -0.48, 0.06, 0.44, -0.06, 0.44,
  // nose (triangle to the tip)
  -0.06, 0.44, 0.06, 0.44, 0.0, 0.62,
  // left wing (swept)
  -0.06, 0.14, -0.06, -0.06, -0.62, -0.26,
  -0.06, 0.14, -0.62, -0.26, -0.62, -0.18,
  // right wing (swept)
  0.06, -0.06, 0.06, 0.14, 0.62, -0.26,
  0.06, 0.14, 0.62, -0.18, 0.62, -0.26,
  // left tailplane
  -0.05, -0.34, -0.05, -0.46, -0.28, -0.52,
  // right tailplane
  0.05, -0.46, 0.05, -0.34, 0.28, -0.52,
]);

// tiny deterministic builder for the class silhouettes (x,y pairs, nose +Y)
function silhouette(build: (quad: (x0: number, y0: number, x1: number, y1: number) => void,
                            tri: (ax: number, ay: number, bx: number, by: number, cx: number, cy: number) => void) => void): Float32Array {
  const v: number[] = [];
  const tri = (ax: number, ay: number, bx: number, by: number, cx: number, cy: number) => { v.push(ax, ay, bx, by, cx, cy); };
  const quad = (x0: number, y0: number, x1: number, y1: number) => {
    tri(x0, y0, x1, y0, x1, y1);
    tri(x0, y0, x1, y1, x0, y1);
  };
  build(quad, tri);
  return new Float32Array(v);
}

/** Per-class top-view silhouettes, indexed by AIR_SHAPE code. Class comes
 *  from the broadcast emitter category (decode above) — the shape encodes
 *  KIND (SYMBOLS-NOT-DOTS, in 3D), color keeps encoding altitude band.
 *  All extents within ±0.62 (the DEFAULT airliner's envelope). */
export const AIR_SILHOUETTES: Float32Array[] = [
  PLANE_SILHOUETTE, // DEFAULT: the generic airliner
  // LIGHT (A1): small, straight (unswept) wing, prop-plane proportions
  silhouette((quad, tri) => {
    quad(-0.045, -0.38, 0.045, 0.30);   // fuselage
    tri(-0.045, 0.30, 0.045, 0.30, 0, 0.42); // nose
    quad(-0.55, 0.02, 0.55, 0.13);      // straight wing
    quad(-0.22, -0.36, 0.22, -0.28);    // tailplane
  }),
  // HEAVY (A5): wide-body — longer/wider fuselage, big swept wings
  silhouette((quad, tri) => {
    quad(-0.085, -0.55, 0.085, 0.48);   // fuselage
    tri(-0.085, 0.48, 0.085, 0.48, 0, 0.62);
    tri(-0.085, 0.16, -0.085, -0.10, -0.62, -0.34); // left wing
    tri(-0.085, 0.16, -0.62, -0.34, -0.62, -0.22);
    tri(0.085, -0.10, 0.085, 0.16, 0.62, -0.34);    // right wing
    tri(0.085, 0.16, 0.62, -0.22, 0.62, -0.34);
    tri(-0.06, -0.40, -0.06, -0.54, -0.34, -0.60);  // left tailplane
    tri(0.06, -0.54, 0.06, -0.40, 0.34, -0.60);     // right tailplane
  }),
  // PERF (A6): high-performance — slim body, delta wing set far back
  silhouette((quad, tri) => {
    quad(-0.05, -0.45, 0.05, 0.35);     // fuselage
    tri(-0.05, 0.35, 0.05, 0.35, 0, 0.58);
    tri(-0.05, 0.10, -0.05, -0.38, -0.45, -0.38);   // left delta
    tri(0.05, -0.38, 0.05, 0.10, 0.45, -0.38);      // right delta
    tri(-0.03, -0.40, -0.03, -0.45, -0.16, -0.47);  // left fin
    tri(0.03, -0.45, 0.03, -0.40, 0.16, -0.47);     // right fin
  }),
  // ROTOR (A7): rotorcraft — cabin, tail boom, rotor cross
  silhouette((quad, tri) => {
    quad(-0.09, -0.05, 0.09, 0.25);     // cabin
    tri(-0.09, 0.25, 0.09, 0.25, 0, 0.33);
    quad(-0.03, -0.45, 0.03, -0.05);    // tail boom
    quad(-0.10, -0.47, 0.10, -0.43);    // tail rotor
    quad(-0.035, -0.33, 0.035, 0.53);   // main rotor blade N-S (disc centered 0.10)
    quad(-0.43, 0.065, 0.43, 0.135);    // main rotor blade E-W
  }),
];

/** floats per 3D mesh vertex: x (right wing), y (nose), z (up), shade. */
export const AIR_MESH_STRIDE = 4;

/** Fuselage half-height per AIR_SHAPE code (local units, silhouette scale). */
const FUSE_HALF_H = [0.06, 0.045, 0.085, 0.05, 0.09];

/** Face shades: lit from above in the aircraft's own frame. */
export const AIR_SHADE = { TOP: 1.0, SIDE: 0.78, FIN: 0.66 } as const;

/**
 * Pure: a class's TOP-VIEW silhouette → a small 3D mesh in the aircraft's own
 * frame (x right wing, y nose, z up; [x, y, z, shade] per vertex). The
 * planform lies at z = 0; a vertical fuselage keel and a tail fin give it
 * side-on area, so the shape stays readable from a tilted camera and a nose
 * pitched up or down is visible from the side (2026-10-14 owner report: "it
 * changes as I move around ... show a nose up or nose down"). The mesh is
 * placed in WORLD space by the shader (airWorldVertex), so turning the camera
 * shows the same aircraft from another side instead of spinning a flat
 * cutout in place.
 */
export function buildAirMesh3D(sil: Float32Array, shape: number): Float32Array {
  const v: number[] = [];
  for (let i = 0; i + 1 < sil.length; i += 2) v.push(sil[i], sil[i + 1], 0, AIR_SHADE.TOP);
  let noseY = -Infinity, tailY = Infinity;
  for (let i = 1; i < sil.length; i += 2) { noseY = Math.max(noseY, sil[i]); tailY = Math.min(tailY, sil[i]); }
  const h = FUSE_HALF_H[shape] ?? FUSE_HALF_H[0];
  const tri = (a: number[], b: number[], c: number[], shade: number) => {
    v.push(a[0], a[1], a[2], shade, b[0], b[1], b[2], shade, c[0], c[1], c[2], shade);
  };
  // keel: the fuselage seen side-on, tapering to the nose tip
  const bodyFront = noseY - (noseY - tailY) * 0.14;
  tri([0, tailY, -h], [0, bodyFront, -h], [0, bodyFront, h], AIR_SHADE.SIDE);
  tri([0, tailY, -h], [0, bodyFront, h], [0, tailY, h], AIR_SHADE.SIDE);
  tri([0, bodyFront, -h], [0, noseY, 0], [0, bodyFront, h], AIR_SHADE.SIDE);
  // tail fin (a rotorcraft gets a short one on its boom)
  const len = noseY - tailY;
  const finH = shape === AIR_SHAPE.ROTOR ? h * 1.4 : h + len * 0.2;
  tri([0, tailY, h], [0, tailY + len * 0.16, h], [0, tailY + len * 0.02, finH], AIR_SHADE.FIN);
  return new Float32Array(v);
}

/** Per-class 3D meshes, indexed by AIR_SHAPE code (derived from AIR_SILHOUETTES). */
export const AIR_MESHES: Float32Array[] = AIR_SILHOUETTES.map((sil, shape) => buildAirMesh3D(sil, shape));

/** Display pitch exaggeration for the nose attitude. Real flight-path angles
 *  are 3–7°, a few pixels on a 30 px plane, so the attitude is drawn
 *  exaggerated (the terrain-exaggeration precedent), clamped. The DATA
 *  (a_climb, the card's vertical rate) is never altered. It eases to the true
 *  angle from 60 to 180 px, as the 3D craft's does (craftField): a plane that
 *  fills the view on a 3 degree approach stands at 3 degrees. */
export const AIR_PITCH_EXAGGERATION = 2.5;
export const AIR_MAX_PITCH_DISPLAY_DEG = 15;

/** Pure CPU mirror of the shader's attitude frame (east, north, up): heading
 *  is the broadcast TRACK, climb the climbRatio() tangent. No camera input
 *  exists, so the orientation cannot change when the camera moves. */
export function airAttitudeFrame(headingDeg: number, climb: number, sizePx = 0): {
  fwd: [number, number, number]; right: [number, number, number]; up: [number, number, number];
} {
  const h = (headingDeg * Math.PI) / 180;
  const maxG = (AIR_MAX_PITCH_DISPLAY_DEG * Math.PI) / 180, u = Math.min(1, Math.max(0, (sizePx - 60) / 120));
  const g = Math.max(-maxG, Math.min(maxG, Math.atan(climb) * (AIR_PITCH_EXAGGERATION + (1 - AIR_PITCH_EXAGGERATION) * u * u * (3 - 2 * u))));
  return {
    fwd: [Math.sin(h) * Math.cos(g), Math.cos(h) * Math.cos(g), Math.sin(g)],
    right: [Math.cos(h), -Math.sin(h), 0],
    up: [-Math.sin(h) * Math.sin(g), -Math.cos(h) * Math.sin(g), Math.cos(g)],
  };
}

/**
 * GLSL: one aircraft-mesh vertex in WORLD space (shared by AirLayer and the
 * flight-track marker). `d` is the way from the frame's near point (glElev
 * VT_NEAR_GLSL) and `anchor` is vtNear3D(d, altM).
 * Size stays pixel-constant: pixels per metre AT the anchor are measured by
 * projecting short east and north steps there (under pitch one of the two is
 * foreshortened, never both, so the larger is the true scale).
 */
export const AIR_WORLD_GLSL = `
vec4 airWorldVertex(vec4 anchor, vec2 d, float altM, float headingDeg, float climb,
                    vec3 local, float pxPerUnit, float mppSeed, vec2 viewportPx) {
  float mPerMerc = ${WEB_MERCATOR_CIRCUMFERENCE_M.toFixed(3)} / cosh(3.14159265 * (1.0 - 2.0 * (u_vtRef.y + d.y)));
  float stepM = max(mppSeed * 20.0, 1.0);
  float stepMerc = stepM / mPerMerc;
  vec4 e = vtNear3D(d + vec2(stepMerc, 0.0), altM);
  vec4 n = vtNear3D(d - vec2(0.0, stepMerc), altM);
  float pxPerM = 0.0;
  if (anchor.w > 0.0) {
    vec2 an = anchor.xy / anchor.w;
    if (e.w > 0.0) pxPerM = max(pxPerM, length((e.xy / e.w - an) * viewportPx * 0.5) / stepM);
    if (n.w > 0.0) pxPerM = max(pxPerM, length((n.xy / n.w - an) * viewportPx * 0.5) / stepM);
  }
  float unitM = pxPerM > 0.0 ? min(pxPerUnit / pxPerM, 60000.0) : pxPerUnit * mppSeed;
  float h = radians(headingDeg);
  float g = clamp(atan(climb) * mix(${AIR_PITCH_EXAGGERATION.toFixed(2)}, 1.0, smoothstep(60.0, 180.0, 2.0 * pxPerUnit)), -radians(${AIR_MAX_PITCH_DISPLAY_DEG.toFixed(1)}), radians(${AIR_MAX_PITCH_DISPLAY_DEG.toFixed(1)}));
  vec3 fwdW = vec3(sin(h) * cos(g), cos(h) * cos(g), sin(g));
  vec3 rightW = vec3(cos(h), -sin(h), 0.0);
  vec3 upW = vec3(-sin(h) * sin(g), -cos(h) * sin(g), cos(g));
  vec3 o = (local.x * rightW + local.y * fwdW + local.z * upW) * unitM; // east, north, up (m)
  vec2 vd = d + vec2(o.x, -o.y) / mPerMerc;                              // mercator y grows south
  return vtNear3D(vd, altM + o.z);
}
`;

/** Metres per device pixel at a latitude/zoom (MapLibre 512 px tiles) — the
 *  shader's step seed only; the real scale is measured at each anchor. */
export function metresPerDevicePixel(lat: number, zoom: number, dpr: number): number {
  return (WEB_MERCATOR_CIRCUMFERENCE_M * Math.cos((lat * Math.PI) / 180)) / (512 * Math.pow(2, zoom)) / Math.max(dpr, 1);
}

/** The step seed for a live map: device px per CSS px is read from the
 *  drawing buffer vs the canvas's CSS width (never the raw devicePixelRatio —
 *  deviceTier.ts owns that clamp). */
export function seedMetresPerDevicePixel(
  map: { getCenter(): { lat: number }; getZoom(): number; getCanvas(): { clientWidth: number } } | null,
  bufferWidthPx: number,
  fallbackZoom: number,
): number {
  const css = map?.getCanvas().clientWidth || bufferWidthPx || 1;
  return metresPerDevicePixel(map?.getCenter().lat ?? 0, map?.getZoom() ?? fallbackZoom, (bufferWidthPx || css) / css);
}

export interface AircraftInstanceInput {
  lon?: number | null;
  lat?: number | null;
  altitude_m?: number | null;
  heading?: number | null;
  on_ground?: boolean | null;
  category?: string | null;
  /** broadcast ground speed (m/s) — the glide rate input; null = frozen. */
  velocity_ms?: number | null;
  /** broadcast vertical rate (m/s, + = climbing); null = unknown -> level. */
  vertical_rate_ms?: number | null;
  /** ICAO type designator (B738) - picks the 3D model; null = plain symbol */
  type?: string | null;
}

export interface AirShapeGroup { shape: number; start: number; count: number }

/**
 * Law IV feature cap, hoisted above its use in buildAircraftInstances and
 * re-exported at the bottom as `maxFeatures` (the name the contract
 * assertion checks). 12,000 -> 25,000 (FLIGHT PROGRAM B1, 2026-09-28): the
 * zoomed-out worldwide feed (/api/data/aircraft/global) can deliver up to
 * the server snapshot's hard cap (SNAPSHOT_CAP = 25,000; ~8-15k observed
 * worldwide) in ONE payload, and onData builds instances from every row —
 * at 12k the cap would silently shed a third of the world each poll.
 * Budget math: 25,000 x AIR_INST_STRIDE(9) x 4B = 900 KB instance buffer,
 * inside the declared 4 MB vramBudget (the static silhouette meshes are a
 * few KB). Still a runaway guard: the 3D silhouettes draw only at
 * z >= AIR_3D_MIN_ZOOM, where the precise viewport feed (a few thousand
 * rows at most) is the source.
 */
export const AIR_MAX_FEATURES = 25000;

/**
 * Pure: aircraft payload rows → packed instance buffer + the index-aligned
 * rows (for CPU picking → the click card) + contiguous per-shape draw
 * groups. Rows are STABLE-sorted by shape so each class renders as one
 * instanced draw over a contiguous range. Rows without a finite position
 * are skipped — nothing rendered from a guessed position.
 */
/**
 * Law IV downsample ordering for aircraft. Higher survives the cap.
 *
 * Airborne beats on-ground by a wide margin, then altitude breaks ties.
 * Rationale: the cap only bites during a traffic spike, and a spike is
 * dominated by ground clutter at major hubs — losing a parked aircraft
 * costs the user far less than losing an en-route flight. This is a
 * DOCUMENTED preference, not a neutral sample, and the drop count is
 * always reported.
 */
export function aircraftImportance(a: AircraftInstanceInput): number {
  if (a.on_ground) return 0;
  return 1 + Math.max(0, a.altitude_m ?? 0);
}

export function buildAircraftInstances<T extends AircraftInstanceInput>(
  aircraft: T[],
  opts?: {
    /** DISPLAY-datum altitude hook (REAL meters, pre-exaggeration). The
     *  caller owns the vertical-datum policy (2026-07-21 "plane gets moved
     *  near the ground" report): terrain ON wants MSL clamped to the mesh
     *  ground (never underground); terrain OFF wants height above the flat
     *  plane (AGL) so parked planes sit AT their map position instead of
     *  floating at MSL over elevated airports. Without the hook, legacy
     *  behavior: on_ground → 0, else raw MSL. The altitude BAND (color)
     *  always uses the RAW broadcast altitude — display moves, meaning
     *  doesn't. */
    displayAlt?: (altM: number, lon: number, lat: number, onGround: boolean) => number;
  },
): { inst: Float32Array; rows: T[]; groups: AirShapeGroup[]; models: (AirModel | null)[] } {
  let rows: T[] = [];
  for (const a of aircraft) {
    if (a == null || !Number.isFinite(a.lon as number) || !Number.isFinite(a.lat as number)) continue;
    if ((a.lat as number) < -85 || (a.lat as number) > 85) continue; // outside mercator
    rows.push(a);
  }
  // Law IV (PR8b): enforce the declared cap BEFORE packing, so an overflow
  // costs neither the buffer nor the GPU. Importance keeps AIRBORNE traffic
  // over ground clutter, then higher altitude first: the realistic overflow
  // case is a mass of parked/taxiing aircraft at a few big airports, and
  // dropping those loses far less of the picture than dropping en-route
  // flights. Never a silent truncation — applyFeatureCap reports the drop
  // to the perf HUD and the console.
  const capped = applyFeatureCap("aircraft", rows, { maxFeatures: AIR_MAX_FEATURES }, aircraftImportance);
  rows = capped.kept;
  rows.sort((a, b) => shapeForCategory(a.category) - shapeForCategory(b.category)); // stable
  const inst = new Float32Array(rows.length * AIR_INST_STRIDE);
  const groups: AirShapeGroup[] = [];
  for (let i = 0; i < rows.length; i++) {
    const a = rows[i];
    const m = lonLatToMercator(a.lon as number, a.lat as number);
    const ground = !!a.on_ground;
    const rawAlt = ground ? 0 : Math.max(0, a.altitude_m ?? 0);
    const alt = opts?.displayAlt
      ? Math.max(0, opts.displayAlt(rawAlt, a.lon as number, a.lat as number, ground))
      : rawAlt;
    const shape = shapeForCategory(a.category);
    const vel = mercVelPerSec(a.lon, a.lat, a.heading, a.velocity_ms, a.on_ground);
    inst[i * AIR_INST_STRIDE] = m.x;
    inst[i * AIR_INST_STRIDE + 1] = m.y;
    inst[i * AIR_INST_STRIDE + 2] = alt;
    inst[i * AIR_INST_STRIDE + 3] = a.heading ?? 0;
    inst[i * AIR_INST_STRIDE + 4] = ground ? AIR_BAND.GROUND : rawAlt < 3000 ? AIR_BAND.LOW : AIR_BAND.CRUISE;
    inst[i * AIR_INST_STRIDE + 5] = shape;
    inst[i * AIR_INST_STRIDE + 6] = vel.vx;
    inst[i * AIR_INST_STRIDE + 7] = vel.vy;
    inst[i * AIR_INST_STRIDE + 8] = climbRatio(a.vertical_rate_ms, a.velocity_ms, a.on_ground);
    const g = groups[groups.length - 1];
    if (g && g.shape === shape) g.count += 1;
    else groups.push({ shape, start: i, count: 1 });
  }
  return { inst, rows, groups, models: rows.map(paintedModelFor) };
}

/** Glided mercator X of instance i at dtSec (wraps the antimeridian like
 *  the shader's fract()). */
function glidedX(inst: Float32Array, base: number, dtSec: number): number {
  const x = inst[base] + inst[base + 6] * dtSec;
  return ((x % 1) + 1) % 1;
}

/** Glided mercator Y of instance i at dtSec (pole-clamped like the shader). */
function glidedY(inst: Float32Array, base: number, dtSec: number): number {
  const y = inst[base + 1] + inst[base + 7] * dtSec;
  return y < 0 ? 0 : y > 1 ? 1 : y;
}

/** Pure: nearest instance to a mercator point within tolerance, else -1.
 *  `dtSec` applies the SAME display glide the shader drew with (pass the
 *  layer's getGlideDtSec()) so the pick agrees with the pixels — a plane
 *  25 s into a glide sits many pixels from its tick position at z8+. The
 *  resolved index maps back to the REAL payload row; the glide never enters
 *  what the card shows. */
export function pickNearestAircraft(
  inst: Float32Array | null,
  mercX: number,
  mercY: number,
  tolMercUnits: number,
  dtSec = 0,
): number {
  if (!inst || inst.length < AIR_INST_STRIDE) return -1;
  const n = Math.floor(inst.length / AIR_INST_STRIDE);
  let best = -1;
  let bestD2 = tolMercUnits * tolMercUnits;
  for (let i = 0; i < n; i++) {
    const base = i * AIR_INST_STRIDE;
    const dx = glidedX(inst, base, dtSec) - mercX;
    const dy = glidedY(inst, base, dtSec) - mercY;
    const d2 = dx * dx + dy * dy;
    if (d2 <= bestD2) { bestD2 = d2; best = i; }
  }
  return best;
}

/**
 * SCREEN-SPACE picking for full globe mode (live bug: at 45° tilt a plane
 * renders displaced from its ground point by altitude — ground-mercator
 * picking missed it entirely). Projects each instance with the SAME frame
 * matrix the shader used (AirLayer.getGlobeProjection) — the pick agrees
 * with the pixels. Mirrors pick.ts's satellite fix.
 */
export function pickNearestAircraftScreen(
  inst: Float32Array | null,
  matrix: ArrayLike<number>,
  clickX: number,
  clickY: number,
  width: number,
  height: number,
  tolerancePx: number,
  dtSec = 0,
  /** already found: the next nearest is wanted */
  skip?: ReadonlySet<number>,
): number {
  if (!inst || inst.length < AIR_INST_STRIDE) return -1;
  const n = Math.floor(inst.length / AIR_INST_STRIDE);
  let best = -1;
  let bestD2 = tolerancePx * tolerancePx;
  for (let i = 0; i < n; i++) {
    if (skip?.has(i)) continue;
    const base = i * AIR_INST_STRIDE;
    const p = mercatorToSphere(glidedX(inst, base, dtSec), glidedY(inst, base, dtSec), inst[base + 2]);
    const w = matrix[3] * p[0] + matrix[7] * p[1] + matrix[11] * p[2] + matrix[15];
    if (!(w > 0)) continue;
    const cx = (matrix[0] * p[0] + matrix[4] * p[1] + matrix[8] * p[2] + matrix[12]) / w;
    const cy = (matrix[1] * p[0] + matrix[5] * p[1] + matrix[9] * p[2] + matrix[13]) / w;
    const dx = ((cx + 1) / 2) * width - clickX;
    const dy = ((1 - cy) / 2) * height - clickY;
    const d2 = dx * dx + dy * dy;
    if (d2 <= bestD2) { bestD2 = d2; best = i; }
  }
  return best;
}

/**
 * SCREEN-SPACE picking for MERCATOR mode (2026-07-20: the globe screen-pick
 * fix above never covered mercator — with terrain's auto-tilt the silhouette
 * renders displaced by altitude and the ground pick missed every airborne
 * plane; overhead the two coincide, matching "only works overhead").
 * Projection mirrors the shader's mercator branch exactly:
 * clip = matrix × [glidedMercX, glidedMercY, altMeters × altScale, 1]
 * (projectTileFor3D's elevation contract; altScale = terrain exaggeration).
 */
export function pickNearestAircraftScreenMercator(
  inst: Float32Array | null,
  matrix: ArrayLike<number> | FrameProjection,
  altScale: number,
  clickX: number,
  clickY: number,
  width: number,
  height: number,
  tolerancePx: number,
  dtSec = 0,
  /** already found: the next nearest is wanted */
  skip?: ReadonlySet<number>,
): number {
  if (!inst || inst.length < AIR_INST_STRIDE) return -1;
  const n = Math.floor(inst.length / AIR_INST_STRIDE);
  let best = -1;
  let bestD2 = tolerancePx * tolerancePx;
  for (let i = 0; i < n; i++) {
    if (skip?.has(i)) continue;
    const base = i * AIR_INST_STRIDE;
    const px = glidedX(inst, base, dtSec);
    const py = glidedY(inst, base, dtSec);
    // pd.mainMatrix consumes MERCATOR-unit z, never meters (see
    // mercatorZFromAltitude — meters produced w ≈ −10⁹ garbage)
    let w: number, cx: number, cy: number;
    if (matrix instanceof FrameProjection) {
      // the globe→mercator band: the shader's own blend (vtProject3D)
      const c = projectFrameClip(matrix, px, py, inst[base + 2] * altScale, _pickClip);
      w = c[2];
      if (!(w > 0)) continue;
      cx = c[0] / w;
      cy = c[1] / w;
    } else {
      const pz = mercatorZFromAltitude(inst[base + 2] * altScale, py);
      w = matrix[3] * px + matrix[7] * py + matrix[11] * pz + matrix[15];
      if (!(w > 0)) continue;
      cx = (matrix[0] * px + matrix[4] * py + matrix[8] * pz + matrix[12]) / w;
      cy = (matrix[1] * px + matrix[5] * py + matrix[9] * pz + matrix[13]) / w;
    }
    const dx = ((cx + 1) / 2) * width - clickX;
    const dy = ((1 - cy) / 2) * height - clickY;
    const d2 = dx * dx + dy * dy;
    if (d2 <= bestD2) { bestD2 = d2; best = i; }
  }
  return best;
}

const _pickClip = new Float64Array(3);

/** Silhouette length on screen in px (the focused-traffic size at z8+). */
export const AIR_PIXELS = 30;
/** smaller from far out, where hundreds stand close together: the 2D icons' own curve (12 px at zoom 2, 20 at 5) */
export const airPixels = (zoom: number): number => AIR_PIXELS * Math.max(0.4, Math.min(1, 0.4 + (zoom - 2) * 0.1));
/** zoom from which models are drawn in full detail (light mesh below) */
export const CRAFT_HI_ZOOM = 12;
/** how often the set of modelled aircraft is chosen again */
export const CRAFT_PLAN_MS = 250;
/** GPU memory for aircraft meshes; the least recently drawn types go first */
export const AIR_MESH_BUDGET_MB = 24;
const LOCAL_EXTENT = 1.24; // silhouette spans ~[-0.62, 0.62]

/** Exported for airLayer.test.ts — pins the projection/cull/rotation contract. */
export const AIR_VERT_SRC = (prelude: string, define: string): string => `#version 300 es
${prelude}
${define}
${VT_NEAR_GLSL}
${AIR_WORLD_GLSL}
in vec4 a_local;           // mesh vertex: x right wing, y nose, z up (local units), w face shade
in float a_altFrac;        // per-vertex altitude fraction: 1 for meshes;
                           // 0→1 for the ground drop-line (constant-attrib trick)
in vec4 a_inst;            // per-instance: mercX, mercY, altMeters, headingDeg
in float a_band;           // per-instance: altitude band (0 ground / 1 low / 2 cruise)
in vec2 a_vel;             // per-instance GLIDE: d/dt of (mercX, mercY) per second
in float a_climb;          // per-instance: climbRatio() = tan(flight-path angle), 0 = level/unknown
in float a_skip;           // per-instance: 1 = drawn as a 3D model instead (mesh pass only)
uniform float u_altScale;  // 1, or the terrain exaggeration so vertical datums match
uniform float u_pxPerUnit; // device px per local mesh unit (AIR_PIXELS / LOCAL_EXTENT)
uniform float u_mppSeed;   // metres per device px at the view centre (step seed only)
uniform vec2 u_viewportPx; // drawing buffer size, device px
uniform float u_dtSec;     // seconds since the poll anchor, CPU-clamped to MAX_AIR_GLIDE_SEC
uniform vec4 u_bandColors[3];
out vec4 v_color;
void main() {
  if (a_skip > 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); v_color = vec4(0.0); return; }
  // PER-FRAME GLIDE (the satLayer pattern): poll position + broadcast-track
  // dead-reckoning rate × capped elapsed time. fract() wraps X across the
  // antimeridian; Y clamps at the poles like lonLatToMercator's own pack.
  // a_vel is 0 for frozen rows (on-ground / velocity not broadcast).
  vec2 g_xy = vec2(fract(a_inst.x + a_vel.x * u_dtSec),
                   clamp(a_inst.y + a_vel.y * u_dtSec, 0.0, 1.0));
#ifdef GLOBE
  // anchor far-side cull — identical to satLayer/modelLayer (inert at the
  // z>=8 zooms this layer draws at, kept for contract parity; 0.998001 =
  // OCCLUSION_RADIUS²). Runs through the WHOLE globe↔mercator transition,
  // not just full globe (same fix as satLayer v1.0.563: the transition is
  // zoom-driven and PERSISTENT, so a full-globe-only gate left far-side
  // ghosts visible/pickable mid-blend). Uses the GLIDED position — cull
  // where DRAWN.
  if (u_projection_transition > 0.0 && u_projection_clipping_plane.w < 0.0) {
    vec3 satPos = projectToSphere(g_xy) * (1.0 + a_inst.z / GLOBE_RADIUS);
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
  // the same place as a short way from the near point: exact up close
  vec2 d = vec2(a_inst.x - u_vtRef.x, a_inst.y - u_vtRef.y) + a_vel * u_dtSec;
  d.x -= floor(d.x + 0.5); // the nearest copy across the antimeridian
  vec4 anchor = vtNear3D(d, a_inst.z * u_altScale * a_altFrac);
  // WORLD-SPACE ATTITUDE (2026-10-14, owner report: "the nose ... changes as
  // I move around ... show a nose up or nose down"). v1.0.1062 pointed a flat,
  // screen-facing cutout along the projected path: right for the direction,
  // but turning the camera spun the cutout in place, and its climb tilt was
  // a few degrees of screen rotation. Now the class mesh (AIR_MESHES) is laid
  // out in WORLD space — nose along the broadcast track, pitched by the
  // flight-path angle (display-exaggerated, AIR_PITCH_EXAGGERATION), wings
  // level — and every vertex goes through the map's own projection. Camera
  // moves now only change the viewpoint; heading and attitude are camera-
  // independent by construction (airAttitudeFrame has no camera input).
  float altM = a_inst.z * u_altScale * a_altFrac;
  gl_Position = airWorldVertex(anchor, d, altM, a_inst.w, a_climb, a_local.xyz,
                               u_pxPerUnit, u_mppSeed, u_viewportPx);
  int band = int(clamp(a_band, 0.0, 2.0));
  v_color = u_bandColors[band];
  v_color.rgb *= a_local.w; // face shade: top 1.0, side keel, fin (drop-line w = 1)
  // the drop-line fades toward the ground end (altFrac 0); silhouettes
  // (altFrac 1 everywhere) keep full band alpha
  v_color.a *= mix(0.25, 1.0, a_altFrac);
}`;

const AIR_FRAG_SRC = `#version 300 es
precision highp float;
in vec4 v_color;
out vec4 o;
${VT_HAZE_GLSL}
void main() { o = vtHaze(v_color); }`;

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

// altitude bands — same meanings as the 2D layer's ALT_COLOR.
// Exported (2026-07-16) so the aircraft altitude-curtain default ramp in
// orbital/arcLayer.ts can be TEST-PINNED against these exact stops — map
// silhouettes and curtain wall must always agree on band colors.
export const BAND_COLORS: [number, number, number, number][] = [
  [0.4, 0.5, 0.63, 0.95],   // ground grey-blue (#6680a0)
  [0.98, 0.7, 0.3, 0.95],   // low amber (#fbb24c)
  [0.3, 0.62, 1.0, 0.95],   // cruise blue (#4d9fff)
];

export class AirLayer implements CustomLayerInterface {
  readonly id: string;
  readonly type = 'custom' as const;
  readonly renderingMode = '2d' as const;

  private map: MapLibreMap | null = null;
  private program: WebGLProgram | null = null;
  private cachedVariant: string | null = null;
  private geomBuffers: (WebGLBuffer | null)[] = [];
  private lineBuffer: WebGLBuffer | null = null;
  private instBuffer: WebGLBuffer | null = null;
  private aLocal = -1;
  private aAltFrac = -1;
  private aInst = -1;
  private aBand = -1;
  private aVel = -1;
  private aClimb = -1;
  private aSkip = -1;
  private skipBuffer: WebGLBuffer | null = null;
  // ── real models (lib/models): the planes nearest the view centre are drawn
  // as their own type, the rest keep the class symbol
  private readonly craft = new CraftField({ meshBudgetMB: AIR_MESH_BUDGET_MB });
  private models: (AirModel | null)[] = [];
  private skip = new Uint8Array(0);
  private skipDirty = false;
  private craftPlanAt = -1e9;
  private steppedAt = -1e9;
  private craftDrawn = 0;
  private uAltScale: WebGLUniformLocation | null = null;
  private uPxPerUnit: WebGLUniformLocation | null = null;
  private uMppSeed: WebGLUniformLocation | null = null;
  private uViewportPx: WebGLUniformLocation | null = null;
  private uDtSec: WebGLUniformLocation | null = null;
  private uBandColors: WebGLUniformLocation | null = null;
  private uProjMatrix: WebGLUniformLocation | null = null;
  private uProjTile: WebGLUniformLocation | null = null;
  private uProjClip: WebGLUniformLocation | null = null;
  private uProjTrans: WebGLUniformLocation | null = null;
  private uProjFallback: WebGLUniformLocation | null = null;

  private inst: Float32Array | null = null;
  private groups: AirShapeGroup[] = [];
  private instDirty = false;
  private geomUploaded = false;
  private count = 0;
  private altScale = 1;
  // SELF-HEALING render failures (2026-07-20, flightTrackLayer precedent):
  // a transient GL exception (context loss under terrain load) used to
  // latch the layer dead for the session — every plane silently gone even
  // after the context recovered. Failures drop the GL objects and count a
  // streak; the next poll's setInstances re-arms a clean rebuild.
  private failStreak = 0;
  private overloadParity = false; // alternate-tick skip while deviceTier reports overload
  private static readonly MAX_FAIL_STREAK = 5;
  private lastMainMatrix: Float64Array | null = null;
  /** this frame's projection as drawn (band-blended), for CPU picks */
  private readonly frame = new FrameProjection();
  private readonly near = new NearFrame();
  private uNear: NearUniforms | null = null;
  private lastTransition = 0;
  private uHaze: HazeUniforms | null = null;
  // GLIDE anchor: clock reading (this.now domain, ms) at which the current
  // instance buffer's positions were received — set by the parent via
  // setTickTime() beside setInstances. null = glide not wired: u_dtSec
  // stays 0 and rendering is bit-identical to the pre-glide layer.
  private tickAnchorMs: number | null = null;
  private now: () => number;

  /** drawn from this zoom on: the live planes hand off from 2D icons at AIR_3D_MIN_ZOOM, the recorded ones have none */
  private readonly minZoom: number;

  constructor(opts: { id?: string; now?: () => number; minZoom?: number } = {}) {
    this.id = opts.id ?? 'aircraft-3d';
    this.minZoom = opts.minZoom ?? AIR_3D_MIN_ZOOM;
    this.now = opts.now ?? (() => performance.now());
  }

  /** Cached GL context so `dispose()` needs no arguments (Law IV). */
  private glRef: AnyGl | null = null;
  /** the pace of glide frames on a still map: the camera, the plane places and the speed it was worked out for */
  private readonly paceCamera = new Float64Array(16);
  private paceFor = NaN;
  private pacePx = 0;
  private cancelWait: (() => void) | null = null;
  private endLabelRest: (() => void) | null = null;

  onAdd(map: MapLibreMap, gl: AnyGl): void {
    this.map = map;
    // Law IV: cache the context so dispose() can free GL objects without the
    // caller holding a `gl`. MapLibre only hands one to onAdd/onRemove/render,
    // so a no-arg teardown is impossible without this.
    this.glRef = gl;
    this.endLabelRest?.();
    this.endLabelRest = restLabels(map, () => this.now()); // or the labels ask for the frames the planes no longer do
  }

  onRemove(_map: MapLibreMap, gl: AnyGl): void {
    this.cancelWait?.(); this.endLabelRest?.();
    this.cancelWait = this.endLabelRest = null;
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

  /** Forget every GL handle (safe on a lost context — deletes no-op) so
   *  the next render rebuilds from scratch. */
  private dropGlObjects(gl?: AnyGl): void {
    try {
      if (gl) {
        if (this.program) gl.deleteProgram(this.program);
        for (const b of [...this.geomBuffers, this.lineBuffer, this.instBuffer, this.skipBuffer]) if (b) gl.deleteBuffer(b);
      }
    } catch { /* context gone — handles already invalid */ }
    this.craft.dropGl(gl ?? null);
    this.program = null;
    this.geomBuffers = [];
    this.lineBuffer = this.instBuffer = this.skipBuffer = null;
    this.skipDirty = true;
    this.cachedVariant = null;
    this.geomUploaded = false;
    this.instDirty = this.inst != null;
  }

  /** Fresh tick's instance buffer + contiguous per-shape draw groups
   *  (null clears). Groups default to one DEFAULT-shape run for callers
   *  that don't classify. `models` (index-aligned) names each aircraft's 3D
   *  model; absent or null = the class symbol. */
  setInstances(inst: Float32Array | null, groups?: AirShapeGroup[], models?: (AirModel | null)[]): void {
    this.inst = inst;
    this.count = inst ? Math.floor(inst.length / AIR_INST_STRIDE) : 0;
    this.groups = inst
      ? (groups && groups.length ? groups : [{ shape: AIR_SHAPE.DEFAULT, start: 0, count: this.count }])
      : [];
    this.instDirty = inst != null;
    this.models = models ?? [];
    this.skip = new Uint8Array(this.count);
    this.skipDirty = true;
    this.craftPlanAt = -1e9; // plan again on the next frame
    this.failStreak = 0; // fresh data re-arms rendering after transient GL failures
    this.map?.triggerRepaint();
  }

  /** terrain exaggeration match (1 without terrain). */
  setAltScale(s: number): void {
    if (s === this.altScale) return;
    this.altScale = s;
    this.map?.triggerRepaint();
  }

  /** GLIDE anchor: WHEN (this layer's clock, ms) the current instance
   *  positions were true — the parent calls it beside setInstances on every
   *  fresh payload (satLayer.setTickTime precedent). Omit the argument to
   *  anchor "now". Display-only: picking maps back to real payload rows. */
  setTickTime(tMs?: number): void {
    this.tickAnchorMs = tMs ?? this.now();
    this.map?.triggerRepaint();
  }

  /** Current glide anchor (ms in the layer clock) — wiring checks/tests. */
  getTickTime(): number | null {
    return this.tickAnchorMs;
  }

  /** Seconds of display glide in effect right now (0 when unwired) — the
   *  CPU pick paths pass this into pickNearestAircraft* so picks agree with
   *  the glided pixels. */
  getGlideDtSec(): number {
    return this.tickAnchorMs != null ? airGlideDtSec(this.now(), this.tickAnchorMs) : 0;
  }

  /** Low-rate repaint tick (parent interval, AIR_GLIDE_STEP_MS): repaint so
   *  the shader re-evaluates u_dtSec while a glide is in progress. No-ops
   *  below the hand-off zoom (layer not drawn), with no planes, past the
   *  honesty cap (frozen — an identical frame), or unwired. At close zooms
   *  renderInner's per-frame self-repaint takes over (shouldGlidePerFrame);
   *  the extra tick there coalesces harmlessly. `step` writes each plane's
   *  place and speed as of now into the buffer first. */
  glideRepaintTick(step?: (inst: Float32Array) => void): void {
    if (!this.map || this.tickAnchorMs == null || this.count === 0) return;
    if (this.map.getZoom() < this.minZoom) return;
    if (!step && airGlideDtSec(this.now(), this.tickAnchorMs) >= MAX_AIR_GLIDE_SEC) return;
    // terrain saturation (probe 2026-07-31, research/experiments.md): an
    // active terrain mesh multiplies every forced frame ~7-10x, and once
    // the governor says the renderer is drowning, parity-halving cannot
    // create idle time — one frame outlasts 2+ tick periods (measured
    // 0.2-0.3 renders/s of back-to-back frames, zero recovery). Force NO
    // glide frames while BOTH hold: positions stay exact and snap on the
    // next real poll; healthy machines keep full glide with terrain on.
    if (isOverloaded() && !!(this.map as any).getTerrain?.()) return;
    // device overloaded (deviceTier governor): halve the step cadence so a
    // drowning renderer gets idle gaps — motion updates less often, the
    // positions stay exact (probe finding 2026-07-21: terrain render cost
    // is paid per frame ∝ loaded tiles; continuous repaints leave weak
    // machines zero recovery time and fragile GPUs eventually reset)
    if (isOverloaded() && (this.overloadParity = !this.overloadParity)) return;
    if (step && this.inst) { // positions as of now (lib/air/fleetMotion); the shader takes them on to the next step
      step(this.inst);
      this.tickAnchorMs = this.steppedAt = this.now();
      this.instDirty = true;
      this.craftPlanAt = -1e9; // the 3D models are packed from the same numbers, in the same frame
    }
    this.map.triggerRepaint();
  }

  getCounts(): { total: number; drawn: boolean } {
    const zoomOk = (this.map?.getZoom() ?? 0) >= this.minZoom;
    return { total: this.count, drawn: zoomOk && this.count > 0 };
  }

  /** aircraft drawn as real 3D models in the last frame (harness seam) */
  getCraftDrawn(): number {
    return this.craftDrawn;
  }

  /**
   * Choose which aircraft get a model: in view, nearest the centre first,
   * inside the machine's triangle budget. Runs a few times a second, not per
   * frame. A model still downloading leaves its aircraft on the symbol.
   */
  private planModels(gl: WebGL2RenderingContext, args: CustomRenderMethodInput, bufferW: number, dtSec: number): void {
    const inst = this.inst; if (!inst || !this.models.length || !this.map) return;
    const t = this.now(), wake = () => { this.craftPlanAt = -1e9; this.map?.triggerRepaint(); };
    // the projection changed and its program is still building: back to the plain shapes now, not at the next plan
    if (this.craftDrawn && !this.craft.prepare(gl, args, this.map, wake)) this.craftPlanAt = -1e9;
    // while the planes are stepped, each step asks for its own plan: none in between
    if (t - this.craftPlanAt < (t - this.steppedAt < 2 * AIR_GLIDE_STEP_MS ? 2 * AIR_GLIDE_STEP_MS : CRAFT_PLAN_MS)) return;
    this.craftPlanAt = t;
    const zoom = this.map.getZoom(), ratio = cssPixelRatio(this.map, bufferW), cands: CraftCandidate[] = [];
    for (let i = 0; i < this.count; i++) {
      const m = this.models[i]; if (!m) continue;
      const b = i * AIR_INST_STRIDE, c = projectFrameClip(this.frame, glidedX(inst, b, dtSec), glidedY(inst, b, dtSec), inst[b + 2] * this.altScale, _pickClip);
      if (!(c[2] > 0)) continue;
      const x = c[0] / c[2], y = c[1] / c[2];
      const el = this.map.getCanvas(), px = metresPerPx(zoom, this.map.getCenter().lat);
      if (Math.abs(x) > viewMargin(m.lengthM, px, el.clientWidth) || Math.abs(y) > viewMargin(m.lengthM, px, el.clientHeight)) continue;
      const ground = inst[b + 4] === AIR_BAND.GROUND;
      cands.push({ model: m.model, lengthM: m.lengthM, index: i, d2: x * x + y * y, ground, far: Math.max(craftFloorPx(zoom, m.lengthM, ground ? "ground" : "air", px), m.lengthM / px) * ratio <= FAR_MAX_PX });
    }
    cands.sort((p, q) => p.d2 - q.d2);
    const loaded = cands.filter((c) => requestCraft(c.model, wake));
    const ready = loaded.length && this.craft.prepare(gl, args, this.map, wake) ? loaded : [];
    const tier = ((globalThis as { __vtDeviceTier?: TierReading }).__vtDeviceTier?.tier) ?? 'full';
    const plan = planCraft(ready, craftTriangleBudget(tier, isOverloaded()), zoom >= CRAFT_HI_ZOOM, craftTris);
    const centre = this.map.getCenter(), ref = lonLatToMercator(centre.lng, centre.lat);
    const skip = new Uint8Array(this.count), items: CraftItem[] = [], mpp = metresPerPx(zoom, centre.lat);
    const close = chooseClose(plan, (i) => (this.models[i] as AirModel).lengthM / mpp, (i) => (this.models[i] as AirModel).model, tier === 'minimal' || isOverloaded(), wake);
    for (const { index: i, hi, far } of plan) {
      const b = i * AIR_INST_STRIDE, m = this.models[i] as AirModel, ground = inst[b + 4] === AIR_BAND.GROUND;
      skip[i] = 1;
      items.push({ model: m.model, mercX: inst[b], mercY: inst[b + 1], altM: inst[b + 2], headingDeg: inst[b + 3], climb: inst[b + 8], velX: inst[b + 6], velY: inst[b + 7], ground, scaleX: 1, scaleY: 1, floorPx: craftFloorPx(zoom, m.lengthM, ground ? "ground" : "air", mpp) * ratio, band: inst[b + 4], paint: m.painted?.paint, hi, far, close: close.has(i) });
    }
    this.craft.setItems(items, ref.x, ref.y);
    this.craftDrawn = items.length;
    this.skip = skip;
    this.skipDirty = true;
  }

  getInstances(): Float32Array | null {
    return this.inst;
  }

  getRenderFailed(): boolean {
    return this.failStreak >= AirLayer.MAX_FAIL_STREAK;
  }

  /** Last frame's projection matrix — non-null only in full globe mode
   *  (the CPU sphere math mirrors the GPU there). Null = mercator pick. */
  getGlobeProjection(): Float64Array | null {
    if (!this.lastMainMatrix || this.lastTransition <= 0.999) return null;
    return this.lastMainMatrix;
  }

  /** Last frame's projection matrix in MERCATOR mode (the complement of
   *  getGlobeProjection) — screen-space picking must work there too: at
   *  tilt a cruising plane renders displaced from its ground point by its
   *  altitude, so ground-mercator picking missed it (2026-07-20 report:
   *  "you cant click on planes, they only work overhead"). */
  getMercatorProjection(): Float64Array | FrameProjection | null {
    if (!this.lastMainMatrix || this.lastTransition > 0.999) return null;
    // inside the globe→mercator band the drawn position is the BLEND of the
    // two projections (glElev vtProject3D): hand the pick the whole frame
    return this.lastTransition > 0 ? this.frame : this.lastMainMatrix;
  }

  /** The projection transition the shader drew with last frame: MapLibre's
   *  globeness through the globe→mercator band (B1), 0 flat (harness seam) */
  getDrawTransition(): number {
    return this.lastTransition;
  }

  /** The altitude scale the shader is currently drawing with (terrain
   *  exaggeration, 1 when off) — CPU picks must use the SAME datum. */
  getAltScale(): number {
    return this.altScale;
  }

  render(gl: AnyGl, args: CustomRenderMethodInput): void {
    if (this.failStreak >= AirLayer.MAX_FAIL_STREAK) return;
    if (!this.inst || this.count === 0) return;
    // LOD hand-off: the 2D symbol layer owns everything below the split
    if ((this.map?.getZoom() ?? 0) < this.minZoom) return;
    if (!(gl instanceof WebGL2RenderingContext)) { this.failStreak = AirLayer.MAX_FAIL_STREAK; return; } // instancing needs GL2 (maplibre v5 guarantees it)
    try {
      this.renderInner(gl, args);
      this.failStreak = 0; // a clean frame ends any failure streak
    } catch (e) {
      this.failStreak++;
      this.dropGlObjects(gl); // stale handles from a lost context throw forever
      // eslint-disable-next-line no-console
      console.error(
        `AirLayer: render failure ${this.failStreak}/${AirLayer.MAX_FAIL_STREAK} ` +
        '(GL objects dropped for a clean retry; map continues):', e);
    }
  }

  private renderInner(gl: WebGL2RenderingContext, args: CustomRenderMethodInput): void {
    const sd = args.shaderData;
    if (this.program == null || this.cachedVariant !== sd.variantName) {
      this.compile(gl, sd.vertexShaderPrelude, sd.define, sd.variantName);
      this.geomUploaded = false;
      this.instDirty = true;
    }
    if (this.program == null) return;
    gl.useProgram(this.program);

    const pd = args.defaultProjectionData;
    // pick fix: cache this frame's projection so CPU picking projects
    // instances EXACTLY like the shader (altitude included)
    if (!this.lastMainMatrix) this.lastMainMatrix = new Float64Array(16);
    this.lastMainMatrix.set(pd.mainMatrix as ArrayLike<number>);
    // B1: MapLibre's own globeness, not the 1 it hands custom layers for the
    // whole band — the silhouettes blend with the terrain under them
    const trans = customLayerTransition(this.map, pd);
    this.lastTransition = trans;
    const exact = inDoubles(this.map, pd);
    this.frame.capture(exact, trans);
    if (this.uProjMatrix) gl.uniformMatrix4fv(this.uProjMatrix, false, pd.mainMatrix);
    if (this.uProjTile) {
      gl.uniform4f(this.uProjTile,
        pd.tileMercatorCoords[0], pd.tileMercatorCoords[1],
        pd.tileMercatorCoords[2], pd.tileMercatorCoords[3]);
    }
    if (this.uProjClip) {
      gl.uniform4f(this.uProjClip,
        pd.clippingPlane[0], pd.clippingPlane[1], pd.clippingPlane[2], pd.clippingPlane[3]);
    }
    if (this.uProjTrans) gl.uniform1f(this.uProjTrans, trans);
    if (this.uNear) { // the middle of the view, in the 32-bit numbers the instances are in
      const c = this.map?.getCenter(), m = lonLatToMercator(c?.lng ?? 0, c?.lat ?? 0);
      bindNear(gl, this.uNear, this.near.aim(exact, trans, Math.fround(((m.x % 1) + 1) % 1), Math.fround(m.y), 0));
    }
    if (this.uProjFallback) gl.uniformMatrix4fv(this.uProjFallback, false, pd.fallbackMatrix);
    bindHaze(gl, this.uHaze, hazeOf(this.map, trans, args.farZ));

    if (this.uAltScale) gl.uniform1f(this.uAltScale, this.altScale);
    // GLIDE: capped seconds since the poll anchor (0 when the parent hasn't
    // wired setTickTime — renders raw poll positions, pre-glide behavior).
    const dtSec = this.tickAnchorMs != null ? airGlideDtSec(this.now(), this.tickAnchorMs) : 0;
    if (this.uDtSec) gl.uniform1f(this.uDtSec, dtSec);
    const h = gl.drawingBufferHeight || 1;
    const w = gl.drawingBufferWidth || 1;
    if (this.uPxPerUnit) gl.uniform1f(this.uPxPerUnit, airPixels(this.map?.getZoom() ?? AIR_3D_MIN_ZOOM) / LOCAL_EXTENT);
    if (this.uViewportPx) gl.uniform2f(this.uViewportPx, w, h);
    if (this.uMppSeed) gl.uniform1f(this.uMppSeed, seedMetresPerDevicePixel(this.map, w, AIR_3D_MIN_ZOOM));
    if (this.uBandColors) gl.uniform4fv(this.uBandColors, BAND_COLORS.flat());

    if (!this.geomUploaded) {
      for (let s = 0; s < AIR_MESHES.length; s++) {
        if (!this.geomBuffers[s]) this.geomBuffers[s] = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.geomBuffers[s]);
        gl.bufferData(gl.ARRAY_BUFFER, AIR_MESHES[s], gl.STATIC_DRAW);
      }
      if (!this.lineBuffer) this.lineBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 1]), gl.STATIC_DRAW); // altFrac endpoints
      this.geomUploaded = true;
    }

    this.planModels(gl, args, w, dtSec);
    if (!this.skipBuffer) { this.skipBuffer = gl.createBuffer(); this.skipDirty = true; }
    if (this.skipDirty) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.skipBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, this.skip, gl.DYNAMIC_DRAW);
      this.skipDirty = false;
    }

    if (!this.instBuffer) this.instBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instBuffer);
    if (this.instDirty && this.inst) {
      gl.bufferData(gl.ARRAY_BUFFER, this.inst, gl.DYNAMIC_DRAW);
      this.instDirty = false;
    }
    gl.enableVertexAttribArray(this.aInst);
    gl.vertexAttribDivisor(this.aInst, 1);
    gl.enableVertexAttribArray(this.aBand);
    gl.vertexAttribDivisor(this.aBand, 1);
    if (this.aVel >= 0) {
      gl.enableVertexAttribArray(this.aVel);
      gl.vertexAttribDivisor(this.aVel, 1);
    }
    if (this.aClimb >= 0) {
      gl.enableVertexAttribArray(this.aClimb);
      gl.vertexAttribDivisor(this.aClimb, 1);
    }

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    // ── pass 1: ALTITUDE DROP-LINES for every instance (one draw). The
    // line's two vertices are altFrac 0→1 from lineBuffer; a_local is held
    // constant at (0,0,0, shade 1) so the line runs surface→aircraft with no
    // offset. Ground aircraft (alt 0) produce a degenerate, invisible line.
    gl.disableVertexAttribArray(this.aLocal);
    gl.vertexAttrib4f(this.aLocal, 0, 0, 0, 1);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuffer);
    gl.enableVertexAttribArray(this.aAltFrac);
    gl.vertexAttribPointer(this.aAltFrac, 1, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(this.aAltFrac, 0);
    this.bindInstPointers(gl, 0);
    if (this.aSkip >= 0) { gl.disableVertexAttribArray(this.aSkip); gl.vertexAttrib1f(this.aSkip, 0); } // every plane keeps its line
    gl.drawArraysInstanced(gl.LINES, 0, 2, this.count);

    // ── pass 2: per-class 3D meshes, one instanced draw per contiguous
    // shape group (a_altFrac held constant at 1 = full altitude, full alpha).
    gl.disableVertexAttribArray(this.aAltFrac);
    gl.vertexAttrib1f(this.aAltFrac, 1);
    if (this.aSkip >= 0) { gl.enableVertexAttribArray(this.aSkip); gl.vertexAttribDivisor(this.aSkip, 1); }
    for (const g of this.groups) {
      const geom = this.geomBuffers[g.shape] ?? this.geomBuffers[AIR_SHAPE.DEFAULT];
      const verts = (AIR_MESHES[g.shape] ?? AIR_MESHES[AIR_SHAPE.DEFAULT]).length / AIR_MESH_STRIDE;
      gl.bindBuffer(gl.ARRAY_BUFFER, geom);
      gl.enableVertexAttribArray(this.aLocal);
      gl.vertexAttribPointer(this.aLocal, AIR_MESH_STRIDE, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(this.aLocal, 0);
      this.bindInstPointers(gl, g.start);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, verts, g.count);
    }

    // reset divisors so we never corrupt MapLibre's own attribute state
    gl.vertexAttribDivisor(this.aInst, 0);
    gl.vertexAttribDivisor(this.aBand, 0);
    gl.disableVertexAttribArray(this.aLocal);
    gl.disableVertexAttribArray(this.aAltFrac);
    gl.disableVertexAttribArray(this.aInst);
    gl.disableVertexAttribArray(this.aBand);
    if (this.aVel >= 0) {
      gl.vertexAttribDivisor(this.aVel, 0);
      gl.disableVertexAttribArray(this.aVel);
    }
    if (this.aClimb >= 0) {
      gl.vertexAttribDivisor(this.aClimb, 0);
      gl.disableVertexAttribArray(this.aClimb);
    }

    if (this.aSkip >= 0) {
      gl.vertexAttribDivisor(this.aSkip, 0);
      gl.disableVertexAttribArray(this.aSkip);
    }

    // ── pass 3: the real models, lit by the sun where the map is looking
    this.craft.draw(gl, args, this.map, this.frame, { dtSec, altScale: this.altScale, bandColors: BAND_COLORS, dateMs: Date.now() });

    // GLIDE self-repaint (satLayer's needsGlide pattern): while a glide is
    // in progress AND one AIR_GLIDE_STEP_MS step would move a worst-case
    // plane a visible (≥1px) jump at this camera, request the next frame —
    // 60fps motion exactly where the cheap 4Hz tick would look stepped.
    // Stops at the honesty cap (frozen frame) and at far zooms (the parent
    // step tick covers sub-pixel-step drift there).
    if (
      this.map &&
      this.tickAnchorMs != null &&
      dtSec < MAX_AIR_GLIDE_SEC &&
      // overloaded devices give up the 60fps chase entirely — the step
      // tick (itself half-cadence) still refreshes motion, and the
      // renderer finally gets idle time between frames (deviceTier)
      !isOverloaded() &&
      shouldGlidePerFrame(this.map.getCenter().lat, this.map.getZoom())
    ) this.askForFrame(this.map, dtSec);
  }

  /** The next glide frame: at once while the camera moves, on a still map when the fastest plane in view has moved a quarter pixel (planePace.ts). */
  private askForFrame(map: MapLibreMap, dtSec: number): void {
    const { frame, paceCamera } = this, el = map.getCanvas?.();
    let still = !!el && el.clientWidth > 0 && el.clientHeight > 0;
    for (let i = 0; i < 16; i++) if (paceCamera[i] !== frame.main[i]) { still = false; paceCamera[i] = frame.main[i]; }
    if (!still || !this.inst) { this.paceFor = NaN; map.triggerRepaint(); return; }
    if (this.paceFor !== this.tickAnchorMs) { // the places changed: a few times a second
      this.paceFor = this.tickAnchorMs!;
      this.pacePx = fastestPlanePx(this.inst, AIR_INST_STRIDE, this.count, frame, el!.clientWidth, el!.clientHeight, dtSec, this.altScale, GLIDE_STEP_PX / GLIDE_FRAME_SEC);
    }
    const wait = delayForSpeedSec(this.pacePx);
    if (wait === 0) map.triggerRepaint();
    else if (wait != null) this.cancelWait = waitForFrame(map, wait * 1000, this.now(), (cb, ms) => setTimeout(cb, ms), (h) => clearTimeout(h as ReturnType<typeof setTimeout>)) ?? this.cancelWait;
  }

  /** (Re)point the per-instance attributes at a group's contiguous range. */
  private bindInstPointers(gl: WebGL2RenderingContext, startInstance: number): void {
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instBuffer);
    const base = startInstance * AIR_INST_STRIDE * 4;
    gl.vertexAttribPointer(this.aInst, 4, gl.FLOAT, false, AIR_INST_STRIDE * 4, base);
    gl.vertexAttribPointer(this.aBand, 1, gl.FLOAT, false, AIR_INST_STRIDE * 4, base + 16);
    if (this.aVel >= 0) gl.vertexAttribPointer(this.aVel, 2, gl.FLOAT, false, AIR_INST_STRIDE * 4, base + 24);
    if (this.aClimb >= 0) gl.vertexAttribPointer(this.aClimb, 1, gl.FLOAT, false, AIR_INST_STRIDE * 4, base + 32);
    if (this.aSkip >= 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.skipBuffer);
      gl.vertexAttribPointer(this.aSkip, 1, gl.UNSIGNED_BYTE, false, 1, startInstance);
    }
  }

  private compile(gl: WebGL2RenderingContext, prelude: string, define: string, variant: string): void {
    if (this.program) {
      gl.deleteProgram(this.program);
      this.program = null;
    }
    const mk = (type: number, src: string): WebGLShader => {
      const sh = gl.createShader(type);
      if (!sh) throw new Error('AirLayer: createShader failed');
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error('AirLayer: shader compile failed: ' + log);
      }
      return sh;
    };
    const vs = mk(gl.VERTEX_SHADER, AIR_VERT_SRC(prelude, define));
    const fs = mk(gl.FRAGMENT_SHADER, AIR_FRAG_SRC);
    const p = gl.createProgram();
    if (!p) throw new Error('AirLayer: createProgram failed');
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(p);
      gl.deleteProgram(p);
      throw new Error('AirLayer: program link failed: ' + log);
    }
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    this.program = p;
    this.cachedVariant = variant;
    this.aLocal = gl.getAttribLocation(p, 'a_local');
    this.aAltFrac = gl.getAttribLocation(p, 'a_altFrac');
    this.aInst = gl.getAttribLocation(p, 'a_inst');
    this.aBand = gl.getAttribLocation(p, 'a_band');
    this.aVel = gl.getAttribLocation(p, 'a_vel');
    this.aClimb = gl.getAttribLocation(p, 'a_climb');
    this.aSkip = gl.getAttribLocation(p, 'a_skip');
    this.uAltScale = gl.getUniformLocation(p, 'u_altScale');
    this.uPxPerUnit = gl.getUniformLocation(p, 'u_pxPerUnit');
    this.uMppSeed = gl.getUniformLocation(p, 'u_mppSeed');
    this.uViewportPx = gl.getUniformLocation(p, 'u_viewportPx');
    this.uDtSec = gl.getUniformLocation(p, 'u_dtSec');
    this.uBandColors = gl.getUniformLocation(p, 'u_bandColors');
    this.uProjMatrix = gl.getUniformLocation(p, 'u_projection_matrix');
    this.uProjTile = gl.getUniformLocation(p, 'u_projection_tile_mercator_coords');
    this.uProjClip = gl.getUniformLocation(p, 'u_projection_clipping_plane');
    this.uProjTrans = gl.getUniformLocation(p, 'u_projection_transition');
    this.uProjFallback = gl.getUniformLocation(p, 'u_projection_fallback_matrix');
    this.uNear = nearUniforms(gl, p);
    this.uHaze = hazeUniforms(gl, p);
  }
}

// ── Law IV budget declaration ───────────────────────────────────────────────
// AIR_INST_STRIDE is 9 floats per aircraft:
//   12,000 x 9 x 4B = 432 KB of instance data, plus the shared glyph
//   geometry buffers (fixed size, not per-feature).
// 12,000 is ~3.4x the busiest observed live render (3,507 aircraft at
// 1440px in the visual harness), so the cap is a runaway guard rather than
// a working limit. Above it, downsample by importance — never truncate.
export const maxFeatures = AIR_MAX_FEATURES;
export const vramBudget = 4 + AIR_MESH_BUDGET_MB; // MB: instances, then real-model meshes
