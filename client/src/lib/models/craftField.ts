// CRAFT FIELD — draws lit 3D models (planes, ships) at map positions. One
// instance of this class sits inside each layer that shows craft (AirLayer,
// FlightTrackLayer's selected plane, VesselLayer); the layer owns WHAT is
// drawn and where, this owns the program, the mesh buffers and the frame.
//
// PRECISION: a mercator coordinate in float32 is only good to 1-2 m, which
// would shred a 40 m plane up close. So nothing here projects a vertex on its
// own: each craft's anchor is projected once (relative to a reference point
// whose clip position the CPU computes in doubles) and vertices are added as
// small east/north/up offsets through the matrix's own derivatives.
//
// SIZE: a craft is drawn at true scale when that is big enough to see, and
// never smaller than its floor size in pixels. It never shrinks to a dot and
// never lies about its real size once you are close enough to compare it.
//
// DEPTH: the map's depth buffer cannot separate a wing from a fuselage 50 km
// away, so craft are drawn into a thin slice at the very front of the depth
// range, with depth taken from the model itself.

import { VT_HAZE_GLSL, bindHaze, hazeOf } from "../haze.js";
import { versioned } from "../fileVersions.js";
import type { CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { FrameProjection, MAPLIBRE_WORLD_CIRCUMFERENCE_M, NearFrame, VT_NEAR_GLSL, bindNear, inDoubles, projectFrameClip } from "../glElev.js";
import { subsolarPoint } from "../celestial/ephemeris.js";
import { NO_WINDOWS, PAINT_BYTES, VT_PAINT_GLSL, packPaint, type CraftPaint } from "./airPaint.js";
import { CRAFT_MATERIAL, VT_CRAFT_GLSL } from "./craftShader.js";
import { MATERIAL } from "./litShader.js";
import { craftShaderKind, sharedProgram } from "./programCache.js";
import { boundsBox, type PixelBox } from "./smoothPass.js";
import { VTM2_VERTEX_BYTES, craftMeshNow, loadCraftMesh, type CraftMesh } from "./vtm2.js";

/** Aircraft with a tailwheel, which park nose up: [tangent of the parked angle,
 *  metres the main wheels sit ahead of the model's middle]. Measured off each
 *  model (the line under its main wheels and its tail wheel); a test checks both
 *  wheels against the ground. */
export const TAIL_SIT: Readonly<Record<string, readonly [number, number]>> = {
  o1: [0.183, 2.365], rv7: [0.1734, 1.6], d11: [0.1556, 1.84], rv8: [0.195, 1.515], dh82: [0.2191, 1.975], bl8: [0.197, 1.64], husk: [0.203, 1.78], wacf: [0.303, 2.01], pt26: [0.262, 1.97], bt13: [0.214, 2.315], bc12: [0.179, 1.995], m18: [0.329, 2.395], pa36: [0.1745, 1.96], f4f: [0.1909, 2.33], f8f: [0.1979, 2.5], l18: [0.2286, 3.49], rc3: [0.1497, 1.85], g44: [0.1453, 1.7], f6f: [0.2062, 2.7], tbm: [0.1767, 2.73], pt22: [0.212, 1.78], c140: [0.1994, 1.87], c170: [0.2161, 2.19], c180: [0.2091, 2.13], c185: [0.2091, 2.13], pa18: [0.2365, 1.9], j3: [0.2365, 1.88], dhc2: [0.1655, 2.16], an2: [0.1557, 3.15], at8t: [0.105, 2.41], at5t: [0.1157, 1.98], p51: [0.2337, 1.95], dc3: [0.1864, 4.02], be18: [0.1991, 2.865], c195: [0.2795, 2.465], t6: [0.23, 2.369], pts2: [0.2055, 1.454], b17: [0.0947, 5.4], pa25: [0.1588, 1.776], c46: [0.1689, 4.585], g21: [0.2047, 2.225], st75: [0.2402, 2.275], be17: [0.25, 2.115], dhc3: [0.1846, 3.775], c188: [0.2286, 2.248], g164: [0.1652, 1.98], gc1: [0.2396, 1.465], l8: [0.1938, 1.690], s108: [0.2101, 1.855], e300: [0.1756, 1.700], dhc1: [0.2004, 1.945], m7: [0.1488, 1.615], spit: [0.192, 2.725], fox: [0.2331, 1.425], p40: [0.239, 1.85], cors: [0.1688, 2.88], p47: [0.2188, 2.73], pa16: [0.1971, 1.63], ch7a: [0.2055, 1.875],
};
const sitOf = (it: CraftItem): readonly [number, number] | undefined => (it.model.startsWith("ball") ? [0, 0] /* a balloon never tilts */ : it.ground ? TAIL_SIT[it.model.replace(/-x$/, "")] : undefined);

export interface CraftItem {
  /** asset id under /models (no extension) */
  model: string;
  mercX: number;
  mercY: number;
  altM: number;
  headingDeg: number;
  /** tangent of the flight-path angle, 0 = level */
  climb: number;
  /** display glide, mercator units per second */
  velX: number;
  velY: number;
  /** wheels down, drawn standing on its anchor */
  ground: boolean;
  /** stretch across / along (ships: broadcast beam and length) */
  scaleX: number;
  scaleY: number;
  /** smallest size on screen, device px */
  floorPx: number;
  /** altitude band 0-2 tinting small craft, -1 = no tint */
  band: number;
  paint?: CraftPaint | null;
  /** full-detail mesh (else the light one) */
  hi: boolean;
  /** only a few dozen pixels long: the far shape in place of the light one */
  far?: boolean;
  /** filling the view: the close-up mesh with its own sun shadow */
  close?: boolean;
  /** a ship: floats, and trails foam by `speed` (0 stopped .. 1 fast) */
  water?: boolean;
  speed?: number;
}

export const CRAFT_STRIDE_BYTES = 48 + PAINT_BYTES;
/** light left at midnight. The map's imagery always shows daylight, so a craft
 *  dimmed to real night disappears into it (seen over Charlotte airport). */
const NIGHT_LIGHT = 0.75;
/** where the light comes from once the sun is down: high, south-west */
const NIGHT_KEY: readonly [number, number, number] = [-0.35, -0.45, 0.82];
/** share of the depth range craft are drawn in (nearest slice) */
const DEPTH_SLICE = 0.02;
/** in front of it: satellites (satMesh), always above aircraft */
export const DEPTH_SLICE_NEAR = 0.004;
/** at or above this size (CSS px) a craft shows its own colours, no tint */
export const CRAFT_TRUE_COLOUR_PX = 58;

export const craftUrl = (model: string): string => versioned(`/models/${model}.vtm`);

/** GLSL: a craft anchor and its clip-space change per metre east/north/up. The
 *  anchor is a short way from one near point, on the globe side too: projected
 *  whole, a plane high up on the globe jumped about when zoomed in. */
export const CRAFT_ANCHOR_GLSL = `
${VT_NEAR_GLSL}
vec4 craftAnchor(vec2 d, float ele, out vec4 ce, out vec4 cn, out vec4 cu) {
  vec2 xy = u_vtRef.xy + d;
  float k = vtMercPerM(xy.y);
#ifdef GLOBE
  mat4 F = u_projection_fallback_matrix;
#else
  mat4 F = u_projection_matrix;
#endif
  ce = F * vec4(k, 0.0, 0.0, 0.0); cn = F * vec4(0.0, -k, 0.0, 0.0); cu = F * vec4(0.0, 0.0, k, 0.0);
#ifdef GLOBE
  float t = u_projection_transition;
  if (t > 0.0) {
    vec3 up = projectToSphere(xy, xy);
    vec3 east = normalize(vec3(up.z, 0.0, -up.x)), north = cross(up, east);
    ce = mix(ce, u_projection_matrix * vec4(east / GLOBE_RADIUS, 0.0), t);
    cn = mix(cn, u_projection_matrix * vec4(north / GLOBE_RADIUS, 0.0), t);
    cu = mix(cu, u_projection_matrix * vec4(up / GLOBE_RADIUS, 0.0), t);
  }
#endif
  return vtNear3D(d, ele);
}
`;

export const CRAFT_VERT_SRC = (prelude: string, define: string): string => `#version 300 es
${prelude}
${define}
${CRAFT_ANCHOR_GLSL}
in vec3 a_pos;      // 0..1 in the model's box
in vec2 a_meta;     // paint slot, flags
in vec4 a_nrm;      // normal, material (/127)
in vec4 a_col;      // colour, baked occlusion
in vec4 i_a;        // dx, dy (mercator from u_vtRef), altitude m, heading deg
in vec4 i_b;        // climb, velX, velY, 1 = on ground (more: a tailwheel type, 1 + how far ahead its main wheels are), below 0 = afloat (-1 - speed)
in vec4 i_c;        // scaleX, scaleY, floor px, band
in vec4 i_body, i_belly, i_tail, i_accent, i_engine, i_form; // the paint, packed by airPaint.packPaint
uniform vec3 u_mn, u_mx, u_sun;
uniform float u_groundM, u_extent, u_dt, u_altScale, u_cssPx, u_wRef, u_decal, u_cast;
uniform vec4 u_quad;       // close craft: the patch of ground its shadow falls on, craft metres
uniform vec2 u_viewportPx;
uniform vec4 u_bandColors[3];
out vec3 v_nrm; out vec4 v_col; out vec3 v_loc; out vec3 v_pos; out vec3 v_on; out float v_tint; out vec3 v_band;
flat out ivec4 v_kind; // material, flags, paint slot, the paint's four shape numbers
flat out uvec4 v_paint; // body, belly, tail, accent
flat out vec3 v_eye, v_rgt, v_fwd, v_upv; flat out float v_water;
void hide() { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); v_nrm = v_on = vec3(0.0, 0.0, 1.0); v_col = vec4(0.0); v_loc = v_pos = v_eye = v_band = v_rgt = v_fwd = v_upv = vec3(0.0); v_tint = v_water = 0.0; v_kind = ivec4(0); v_paint = uvec4(0u); }
uint four(vec4 c) { uvec4 q = uvec4(c * 255.0 + 0.5); return (q.a << 24) | (q.r << 16) | (q.g << 8) | q.b; }
void main() {
  int flags = int(a_meta.y + 0.5), slot = int(a_meta.x + 0.5), mat = int(a_nrm.w * 127.0 + 0.5);
  bool ground = i_b.w > 0.5, afloat = i_b.w < -0.5;
  float speed = afloat ? -i_b.w - 1.0 : 0.0;
  if (u_quad.z > u_quad.x && u_cast > 0.5) { flags = 0; mat = 0; }
  // the depth step (u_cast -1): only what is opaque from both sides. Markings, glass and one-sided panels wait for the real one
  if (u_cast < -0.5 && ((flags & 5) != 0 || mat == 7 || mat == ${CRAFT_MATERIAL.FOAM})) { hide(); return; }
  if (mat == 7 && ground) { hide(); return; } // the blur of a turning propeller: not on a parked craft
  if ((flags & 2) != 0 && !ground) { hide(); return; }
  // a freighter's cabin windows are blanked: neither the glass, its frame nor the rim (#c4c9cf, airframe.mjs) is drawn
  if ((mat == ${MATERIAL.WINDOW} || (flags & 1) != 0 && (mat == ${MATERIAL.METAL} || slot == 0 && mat == 0 && ivec3(a_col.rgb * 255.0 + 0.5) == ivec3(196, 201, 207))) && int(i_body.a * 255.0 + 0.5) == ${NO_WINDOWS}) { hide(); return; }
  if (mat == ${CRAFT_MATERIAL.FOAM} && (speed < 0.02 || u_cast > 0.5)) { hide(); return; }
  bool patch_ = u_cast > 0.5 && u_quad.z > u_quad.x;
  if (u_cast > 0.5 && !patch_ && ((!ground && !afloat) || (flags & 1) != 0 || mat == 7 || mat == 5)) { hide(); return; }
  vec2 d = i_a.xy + i_b.yz * u_dt;
  float ele = i_a.z * u_altScale;
#ifdef GLOBE
  // far-side cull, same test as airLayer/satLayer
  if (u_projection_transition > 0.0 && u_projection_clipping_plane.w < 0.0) {
    vec3 p = projectToSphere(u_vtRef.xy + d) * (1.0 + ele / GLOBE_RADIUS);
    vec3 cam = u_projection_clipping_plane.xyz * (-1.0 / u_projection_clipping_plane.w);
    vec3 v = p - cam; float t = -dot(cam, v) / dot(v, v);
    if (t > 0.0 && t < 1.0) { vec3 c = cam + t * v; if (dot(c, c) < 0.998001) { hide(); return; } }
  }
#endif
  vec4 ce, cn, cu;
  vec4 a = craftAnchor(d, ele, ce, cn, cu);
  if (a.w <= 0.0) { hide(); return; }
  // pixels per metre at the anchor, whichever axis is least foreshortened
  vec2 n = a.xy / a.w, half2 = u_viewportPx * 0.5 / a.w;
  float ppm = max(length((ce.xy - ce.w * n) * half2), max(length((cn.xy - cn.w * n) * half2), length((cu.xy - cu.w * n) * half2)));
  float ext = u_extent * max(i_c.x, i_c.y);
  // the least size is for the middle of the view: one far off toward the horizon is smaller, as everything there is
  float floorPx = i_c.z * clamp(u_wRef / a.w, 0.35, 1.0);
  float unit = max(1.0, floorPx / max(ext * ppm, 1e-9)); // displayed metres per real metre
  vec3 gw = vec3(ce.w, cn.w, cu.w);
  float extW = ext * unit * length(gw);
  if (a.w < extW * 0.3) { hide(); return; } // the camera is inside it
  float px = ext * unit * ppm / u_cssPx;
  vec3 loc = mix(u_mn, u_mx, a_pos);
  if (ground) loc.z += u_groundM;
  loc.xy *= i_c.xy; loc.z *= min(i_c.x, i_c.y);
  v_loc = loc - vec3(0.0, 0.0, ground ? u_groundM : 0.0);
  if (patch_) {
    int c = gl_VertexID % 6; vec2 k = vec2(c == 1 || c == 2 || c == 4 ? 1.0 : 0.0, c == 2 || c == 4 || c == 5 ? 1.0 : 0.0);
    loc = vec3(mix(u_quad.xy, u_quad.zw, k), 0.0); v_loc = vec3(loc.xy, ground ? -u_groundM : 0.0);
  }
  float h = radians(i_a.w);
  // a few degrees of climb is invisible on a small craft: exaggerate it
  // there, show it true once the craft is large. A descent is always true: a
  // plane coming in to land does not hang on its nose
  bool sits = i_b.w > 1.0; // parked on its tail wheel: the true angle, turned about the main wheels
  float g = clamp(atan(i_b.x) * (sits || i_b.x < 0.0 ? 1.0 : mix(2.5, 1.0, smoothstep(60.0, 180.0, px))), -0.5236, sits ? 0.5236 : 0.2618);
  float lift = sits ? (1.0 - i_b.w) * sin(g) : 0.0;
  vec3 fwd = vec3(sin(h) * cos(g), cos(h) * cos(g), sin(g));
  vec3 rgt = vec3(cos(h), -sin(h), 0.0);
  vec3 upv = vec3(-sin(h) * sin(g), -cos(h) * sin(g), cos(g));
  if (patch_ && sits) { // the ground is level, so it slopes in the craft's own frame
    v_loc = vec3(loc.x, loc.y * cos(g) - lift * sin(g), -loc.y * sin(g) - lift * cos(g) - u_groundM);
    loc = vec3(loc.x, v_loc.y, v_loc.z + u_groundM);
  }
  vec3 o = (loc.x * rgt + loc.y * fwd + loc.z * upv + vec3(0.0, 0.0, lift)) * unit;
  if (u_cast > 0.5 && !patch_) { // flattened onto the ground or the water, away from the sun
    o.xy -= u_sun.xy * (max(o.z, 0.0) / max(u_sun.z, 0.22));
    o.z = 0.0;
  }
  gl_Position = a + ce * o.x + cn * o.y + cu * o.z;
  // depth inside the craft slice: 1/w, so it interpolates exactly at any distance
  float dl = clamp((1.0 - a.w / max(gl_Position.w, 1e-9)) * a.w / max(extW, 1e-20), -1.4, 1.4);
  float zs = -0.88 + 1.66 * a.w / (a.w + u_wRef) + 0.07 * dl - ((flags & 1) != 0 ? u_decal : 0.0);
  if (u_cast > 0.5 || mat == ${CRAFT_MATERIAL.FOAM}) zs = -0.88 + 1.66 * a.w / (a.w + u_wRef) + (u_cast > 0.5 ? 0.105 : 0.1);
  // each part of a cast shadow a hair behind the one drawn before it, so overlaps never darken twice
  if (u_cast > 0.5) zs += float(gl_VertexID) * 3.0e-7;
  // cut off just in front of the camera: a wake or wing running past it would
  // otherwise be clipped at w = 0, where the software renderer never finishes
  gl_Position.z = zs * gl_Position.w - 0.004 * a.w;
  v_on = a_nrm.xyz;
  v_nrm = a_nrm.x * rgt + a_nrm.y * fwd + a_nrm.z * upv;
  v_rgt = rgt; v_fwd = fwd; v_upv = upv;
  v_pos = o;
  // the camera in the craft's east/north/up metres: where clip x, y and w all vanish
  float q = 1.0 / max(length(gw), 1e-20);
  mat3 m = mat3(ce.xyw * q, cn.xyw * q, cu.xyw * q);
  v_eye = abs(determinant(m)) > 1e-7 ? inverse(m) * (-a.xyw * q) : -normalize(gw) * 1e6;
  v_col = a_col;
  if (slot == 4 && i_engine.a > 0.5) v_col.rgb = i_engine.rgb;
  v_paint = uvec4(four(i_body), four(i_belly), four(i_tail), four(i_accent));
  uvec4 fm = uvec4(i_form * 255.0 + 0.5);
  v_kind = ivec4(mat, flags, slot, int((fm.r << 24) | (fm.g << 16) | (fm.b << 8) | fm.a));
  v_water = afloat ? 1.0 + speed : 0.0;
  bool paint = mat == 0 || mat == 1;
  v_tint = i_c.w < -0.5 || !paint ? 0.0 : 0.62 * (1.0 - smoothstep(34.0, ${CRAFT_TRUE_COLOUR_PX.toFixed(1)}, px));
  v_band = u_bandColors[int(clamp(i_c.w, 0.0, 2.0))].rgb;
}`;

export const CRAFT_FRAG_SRC = `#version 300 es
precision highp float;
precision highp sampler2DArrayShadow;
${VT_CRAFT_GLSL}
${VT_PAINT_GLSL}
${VT_HAZE_GLSL}
in vec3 v_nrm; in vec4 v_col; in vec3 v_loc; in vec3 v_pos; in vec3 v_on; in float v_tint; in vec3 v_band;
flat in ivec4 v_kind; flat in uvec4 v_paint; flat in vec3 v_eye, v_rgt, v_fwd, v_upv; flat in float v_water;
uniform vec3 u_sun;
uniform float u_day, u_alpha, u_cast, u_slot, u_shadowBias, u_softM;
uniform mat4 u_shadowM;
uniform sampler2DArrayShadow u_shadow;
out vec4 o;
/** share of the sun reaching this point past the rest of the craft */
float sunlit(vec3 p, vec3 n) {
  if (u_slot < 0.0) return 1.0;
  vec3 q = (u_shadowM * vec4(p + n * u_shadowBias * 2.0, 1.0)).xyz;
  if (any(lessThan(q, vec3(0.0))) || any(greaterThan(q, vec3(1.0)))) return 1.0;
  float a = vtH1(gl_FragCoord.xy) * 6.2832, s = 0.0, r = 0.0011;
  mat2 R = mat2(cos(a), sin(a), -sin(a), cos(a));
  for (int i = 0; i < 8; i++) {
    float t = (float(i) + 0.5) / 8.0, f = float(i) * 2.39996;
    s += texture(u_shadow, vec4(q.xy + R * vec2(cos(f), sin(f)) * sqrt(t) * r, u_slot, q.z - u_shadowBias * 0.0005));
  }
  return s * 0.125;
}
void main() {
  if (u_cast < -0.5) { o = vec4(0.0); return; } // depth only: the colour is switched off
  if (u_cast > 0.5) {
    float k = u_cast - 1.0;
    if (u_slot >= 0.0) { // read off the sun's view: a crisp shadow with a soft rim, over the dimmer light under the craft
      vec3 q = (u_shadowM * vec4(v_loc, 1.0)).xyz; q.z = min(q.z, 1.0);
      float a = vtH1(gl_FragCoord.xy) * 6.2832, m = u_softM, s = 0.0, wide = 0.0; mat2 R = mat2(cos(a), sin(a), -sin(a), cos(a));
      for (int i = 0; i < 14; i++) {
        float f = float(i) * 2.39996, t = sqrt((float(i) + 0.5) / 14.0); vec2 v = R * vec2(cos(f), sin(f)) * t;
        s += texture(u_shadow, vec4(q.xy + v * m, u_slot, q.z)); wide += texture(u_shadow, vec4(q.xy + v * m * 16.0, u_slot, q.z));
      }
      float d = 1.0 - s / 14.0, w = 1.0 - wide / 14.0;
      k = 1.0 - (1.0 - k * d) * (1.0 - k * 0.55 * w * w);
      if (k < 0.004) discard;
    }
    o = vec4(0.0, 0.01, 0.02, k); return;
  }
  if (v_kind.x == ${CRAFT_MATERIAL.FOAM}) { o = vtFoam(v_col.rgb, v_loc, v_col.a, v_water - 1.0, u_day, length(fwidth(v_loc)) * 0.75); o.a *= u_alpha; return; }
  vec3 V = normalize(v_eye - v_pos), N = normalize(v_nrm), Nm = normalize(v_on);
  float facing = dot(N, V);
  if ((v_kind.y & 5) != 0 && facing < 0.0) discard; // markings and one-sided panels
  if (facing < 0.0) { N = -N; Nm = -Nm; }
  float px = length(fwidth(v_loc)) * 0.75;
  vec3 skin = v_col.rgb;
  if (v_kind.x == 0 && v_kind.z != 4) skin = vtPaint(skin, v_paint, uint(v_kind.w), v_kind.z, v_loc, px);
  o = vtCraft(mix(skin, v_band, v_tint), v_kind.x, v_kind.z, N, Nm, V, u_sun, v_col.a, u_day, sunlit(v_loc, Nm), v_loc, px, min(v_water, 1.0), mat3(v_rgt, v_fwd, v_upv));
  o = vec4(vtHaze(o).rgb, o.a * u_alpha); // far off it lies in the same haze as the ground around it, and stays solid
}`;

/** depth of one craft seen from the sun, in the craft's own metres */
const SHADOW_VERT_SRC = `#version 300 es
in vec3 a_pos; in vec2 a_meta; in vec4 a_nrm;
uniform vec3 u_mn, u_mx, u_scale; uniform mat4 u_shadowM; uniform float u_gear;
void main() {
  int flags = int(a_meta.y + 0.5), mat = int(a_nrm.w * 127.0 + 0.5);
  if ((flags & 1) != 0 || ((flags & 2) != 0 && u_gear < 0.5) || mat == 7 || mat == 5 || mat == ${CRAFT_MATERIAL.FOAM}) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  gl_Position = vec4((u_shadowM * vec4(mix(u_mn, u_mx, a_pos) * u_scale, 1.0)).xyz * 2.0 - 1.0, 1.0);
}`;
const SHADOW_FRAG_SRC = `#version 300 es
precision mediump float;
void main() {}`;

/** Pure: matrix taking the craft's own metres to the sun's view of it (0..1).
 *  L is the direction to the sun in the craft frame (right, nose, up). */
export function shadowMatrix(mn: readonly number[], mx: readonly number[], L: readonly number[]): Float32Array {
  const c = [0, 1, 2].map((k) => (mn[k] + mx[k]) / 2), R = Math.hypot(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]) / 2 * 1.01 || 1;
  const up = Math.abs(L[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let u = [up[1] * L[2] - up[2] * L[1], up[2] * L[0] - up[0] * L[2], up[0] * L[1] - up[1] * L[0]];
  const n = Math.hypot(...u); u = u.map((v) => v / n);
  const v = [L[1] * u[2] - L[2] * u[1], L[2] * u[0] - L[0] * u[2], L[0] * u[1] - L[1] * u[0]];
  const rows = [u, v, L.map((q) => -q)], m = new Float32Array(16); m[15] = 1;
  rows.forEach((r, i) => { for (let k = 0; k < 3; k++) m[k * 4 + i] = r[k] / (2 * R); m[12 + i] = 0.5 - (r[0] * c[0] + r[1] * c[1] + r[2] * c[2]) / (2 * R); });
  return m;
}

/** Pure: rectangle (x0, y0, x1, y1) of the ground at height z that the box's
 *  shadow can reach, craft metres, at most three craft lengths out. */
export function shadowPatch(mn: readonly number[], mx: readonly number[], L: readonly number[], z: number): number[] {
  const q = [Infinity, Infinity, -Infinity, -Infinity], far = 3 * Math.max(mx[0] - mn[0], mx[1] - mn[1]), pad = 1.5;
  for (let i = 0; i < 8; i++) {
    const p = [i & 1 ? mx[0] : mn[0], i & 2 ? mx[1] : mn[1]], h = Math.max(0, (i & 4 ? mx[2] : mn[2]) - z) / Math.max(L[2], 0.05);
    for (let k = 0; k < 2; k++) { const v = p[k] - Math.max(-far, Math.min(far, L[k] * h)); q[k] = Math.min(q[k], v - pad); q[k + 2] = Math.max(q[k + 2], v + pad); }
  }
  return q;
}

/** Pure: direction to the sun in the local east/north/up frame. */
export function sunEnu(lonDeg: number, latDeg: number, dateMs: number): [number, number, number] {
  const s = subsolarPoint(dateMs), D = Math.PI / 180;
  const la = latDeg * D, dl = (s.lonDeg - lonDeg) * D, ds = s.latDeg * D;
  return [
    Math.cos(ds) * Math.sin(dl),
    Math.cos(la) * Math.sin(ds) - Math.sin(la) * Math.cos(ds) * Math.cos(dl),
    Math.sin(la) * Math.sin(ds) + Math.cos(la) * Math.cos(ds) * Math.cos(dl),
  ];
}

/** Pure: 0 (night) .. 1 (day) from the sun's height, through twilight. */
export function dayFactor(sunUp: number): number {
  const t = Math.min(1, Math.max(0, (sunUp + 0.12) / 0.26));
  return t * t * (3 - 2 * t);
}

/** Pure: the light direction a craft is drawn with: the real sun by day,
 *  easing to a fixed high light as it sets. */
export function craftLight(sun: readonly [number, number, number]): [number, number, number] {
  const d = dayFactor(sun[2]);
  const v = sun.map((s, i) => s * d + NIGHT_KEY[i] * (1 - d)) as [number, number, number];
  const n = Math.hypot(...v) || 1;
  return [v[0] / n, v[1] / n, v[2] / n];
}

/** Pure: how much of its least size a craft keeps at this ground scale: all of
 *  it from far out, none where buildings stand on the map (about zoom 13 to
 *  15.5). There a craft is as long as it is, so a jet is never bigger than the
 *  terminal it parks at (Mike, 2026-12-28: "why so large on the ground"). */
export function fromAfar(mPerPx: number): number {
  return smooth(Math.log2(1.4), Math.log2(8), Math.log2(Math.max(1e-6, mPerPx)));
}

/** Pure: smallest on-screen size (CSS px) at a zoom. Bigger craft are drawn a
 *  little bigger; parked ones smaller so a full apron stays readable. Close
 *  up nothing on the ground or the water is held up to it; in the sky a small
 *  plane keeps enough of it to be seen. */
export function craftFloorPx(zoom: number, lengthM: number, where: "air" | "ground" | "water" = "air", mPerPx = Infinity): number {
  const z = Math.min(1, Math.max(0, (zoom - 8) / 6));
  const base = 30 + 38 * z;
  const size = 0.78 + 0.34 * Math.min(1.6, Math.max(0, lengthM / 40));
  const far = fromAfar(mPerPx);
  return base * size * (where === "air" ? 0.3 + 0.7 * far : where === "ground" ? 0.62 * far : far);
}

/** Pure: how long (CSS px) the SELECTED craft is drawn at least. A satellite
 *  you tap fills a good part of the view and grows as you zoom in; so does the
 *  plane you tap up in the sky (Mike, Dec 28: "when you click on plane it
 *  should show like the sats"). `heightM` is its height over the ground (0 =
 *  on it, or afloat): low down, what is around it shows how big it is, so it
 *  comes down to its real length as you come in. */
export function selectedPx(zoom: number, shortSidePx: number, heightM: number, mPerPx: number): number {
  const sky = Math.max(72, Math.min(210, 72 * Math.pow(2, Math.max(0, zoom - 6.6) * 0.57), shortSidePx * 0.42));
  const up = smooth(150, 1200, heightM);
  // a two-seater picked from a few blocks up is still a plane, not a speck under its tag
  return Math.max(14, sky * up + 72 * fromAfar(mPerPx) * (1 - up));
}

/** Inspect moves the camera until the craft is this much of the shorter side
 *  of the view. It never enlarges the craft. */
export const INSPECT_FILL = 0.72;

/** the shorter side of what the cards leave free of the map, CSS px */
export function freeShortSide(map: MapLibreMap | null): number {
  const c = map?.getCanvas?.(), p = map?.getPadding?.();
  const w = (c?.clientWidth || 800) - (p?.left ?? 0) - (p?.right ?? 0), h = (c?.clientHeight || 600) - (p?.top ?? 0) - (p?.bottom ?? 0);
  return Math.max(120, Math.min(w, h));
}

/** Pure: pack items into the instance layout; positions relative to ref. */
export function packCraft(items: readonly CraftItem[], refX: number, refY: number): ArrayBuffer {
  const buf = new ArrayBuffer(items.length * CRAFT_STRIDE_BYTES);
  const f = new Float32Array(buf), u = new Uint8Array(buf);
  items.forEach((it, i) => {
    let dx = it.mercX - refX;
    if (dx > 0.5) dx -= 1; else if (dx < -0.5) dx += 1; // nearest copy across the antimeridian
    f.set([dx, it.mercY - refY, it.altM, it.headingDeg, sitOf(it)?.[0] ?? it.climb, it.velX, it.velY, it.water ? -1 - (it.speed ?? 0) : it.ground ? 1 + (sitOf(it)?.[1] ?? 0) : 0, it.scaleX, it.scaleY, it.floorPx, it.band], i * (CRAFT_STRIDE_BYTES / 4));
    packPaint(u, i * CRAFT_STRIDE_BYTES + 48, it.paint);
  });
  return buf;
}

const _p = new Float64Array(3), _q = new Float64Array(3);
export interface CraftView { /** drawing buffer, device px */ w: number; h: number; /** device px per CSS px */ ratio: number; altScale: number; /** direction to the light, east/north/up */ light: readonly number[] }

/** Pure: the whole pixels ONE craft can touch, its shadow on the ground
 *  included: its box's corners put through the same steps as the vertex
 *  shader. null = part of it is behind the camera, so there is no such box. */
export function craftBox(it: CraftItem, q: CraftMesh, frame: FrameProjection, v: CraftView): PixelBox | "off" | null {
  const ele = it.altM * v.altScale, ext = Math.max(q.solidMax[0] - q.solidMin[0], q.lengthM || q.solidMax[1] - q.solidMin[1], q.solidMax[2] - q.solidMin[2]) * Math.max(it.scaleX, it.scaleY);
  const a = Array.from(projectFrameClip(frame, it.mercX, it.mercY, ele, _p)); if (!(a[2] > 0)) return null;
  // clip change per metre east, north and up, over a step of the craft's own size
  const d = Math.max(ext, 1), k = Math.cosh(Math.PI * (1 - 2 * it.mercY)) / MAPLIBRE_WORLD_CIRCUMFERENCE_M * d;
  const ax = ([[k, 0, 0], [0, -k, 0], [0, 0, d]] as const).map(([x, y, z]) => Array.from(projectFrameClip(frame, it.mercX + x, it.mercY + y, ele + z, _q), (c, i) => (c - a[i]) / d));
  const nx = a[0] / a[2], ny = a[1] / a[2];
  const ppm = Math.max(...ax.map((c) => Math.hypot((c[0] - c[2] * nx) * v.w, (c[1] - c[2] * ny) * v.h) * 0.5 / a[2]));
  const unit = Math.max(1, it.floorPx / Math.max(ext * ppm, 1e-9)), px = ext * unit * ppm / v.ratio, sit = sitOf(it), h = it.headingDeg * Math.PI / 180;
  const g = Math.max(-0.5236, Math.min(0.5236, Math.atan(sit?.[0] ?? it.climb) * (sit ? 1 : 2.5 - 1.5 * smooth(60, 180, px)))), sh = Math.sin(h), ch = Math.cos(h), sg = Math.sin(g), cg = Math.cos(g), lift = sit ? -sit[1] * sg : 0;
  const sc = [it.scaleX, it.scaleY, Math.min(it.scaleX, it.scaleY)], lo = q.bboxMin.map((c, i) => c * sc[i]), hi = q.bboxMax.map((c, i) => c * sc[i]), up = it.ground ? q.groundM * sc[2] : 0;
  const pts: number[][] = [];
  for (let i = 0; i < 8; i++) {
    const x = i & 1 ? hi[0] : lo[0], y = i & 2 ? hi[1] : lo[1], z = (i & 4 ? hi[2] : lo[2]) + up;
    pts.push([x * ch + y * sh * cg - z * sh * sg, -x * sh + y * ch * cg - z * ch * sg, y * sg + z * cg + lift]);
  }
  if ((it.ground || it.water) && v.light[2] > 0.05) { // where it can darken the ground or the water
    const l = v.light, R = shadowPatch(lo, [hi[0], hi[1], hi[2] + (sit ? hi[1] * sg : 0)], [l[0] * ch - l[1] * sh, l[0] * sh + l[1] * ch, l[2]], it.ground ? -q.groundM : 0);
    for (const x of [R[0], R[2]]) for (const y of [R[1], R[3]]) pts.push([x * ch + y * sh, -x * sh + y * ch, 0]);
  }
  const out: number[] = [];
  for (const o of pts) {
    const c = [0, 1, 2].map((i) => a[i] + (ax[0][i] * o[0] + ax[1][i] * o[1] + ax[2][i] * o[2]) * unit); if (!(c[2] > a[2] * 0.02)) return null;
    out.push((c[0] / c[2] * 0.5 + 0.5) * v.w, (c[1] / c[2] * 0.5 + 0.5) * v.h);
  }
  return boundsBox(out, v.w, v.h) ?? "off";
}

const smooth = (a: number, b: number, x: number): number => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** Pure: sort key grouping instances into one draw per mesh and detail level. */
const drawKey = (it: CraftItem): string => `${it.close ? 2 : it.hi ? 1 : 0}|${it.model}|${it.far ? 1 : 0}`;
/** asset id of a model's close-up mesh */
export const closeModel = (model: string): string => `${model}-x`;
/** craft drawn close up at once, each with its own shadow map */
export const MAX_CLOSE = 3;
const SHADOW_PX = 1536;

interface GpuMesh { vbo: WebGLBuffer; ibo: WebGLBuffer; mesh: CraftMesh; bytes: number; used: number }
interface DrawGroup { model: string; hi: boolean; far: boolean; close: CraftItem | null; casts: boolean; start: number; count: number }

/** Clip position (x, y, z, w) of a flat-map point at ground level, doubles. */
function flatClip(M: ArrayLike<number>, x: number, y: number): [number, number, number, number] {
  return [0, 1, 2, 3].map((r) => M[r] * x + M[4 + r] * y + M[12 + r]) as [number, number, number, number];
}

const U = ["u_projection_matrix", "u_projection_tile_mercator_coords", "u_projection_clipping_plane", "u_projection_transition", "u_projection_fallback_matrix", "u_vtRef", "u_vtRefFlat", "u_vtRefGlobe", "u_mn", "u_mx", "u_groundM", "u_extent", "u_dt", "u_altScale", "u_cssPx", "u_wRef", "u_viewportPx", "u_bandColors", "u_sun", "u_day", "u_alpha", "u_decal", "u_cast", "u_slot", "u_shadowM", "u_shadowBias", "u_shadow", "u_quad", "u_softM", "u_fus", "u_finY", "u_finZ", "u_haze", "u_hazeFog", "u_hazeSky"] as const;
const A_MESH = ["a_pos", "a_meta", "a_nrm", "a_col"] as const;
const A_INST = ["i_a", "i_b", "i_c", "i_body", "i_belly", "i_tail", "i_accent", "i_engine", "i_form"] as const;

const CRAFT_KEY = "craft:", SHADOW_KEY = "craft-shadow";

export interface CraftDrawOptions {
  dtSec?: number;
  altScale?: number;
  alpha?: number;
  bandColors: readonly (readonly [number, number, number, number])[];
  dateMs: number;
}

export class CraftField {
  private program: WebGLProgram | null = null;
  private u: Partial<Record<(typeof U)[number], WebGLUniformLocation | null>> = {};
  private a: Record<string, number> = {};
  private vao: WebGLVertexArrayObject | null = null;
  private instBuf: WebGLBuffer | null = null;
  private meshes = new Map<string, GpuMesh>();
  private groups: DrawGroup[] = [];
  private only: CraftItem | null = null;
  private data: ArrayBuffer | null = null;
  private dirty = false;
  private refX = 0;
  private refY = 0;
  private refAltM = 0;
  private readonly near = new NearFrame();
  private frameNo = 0;
  private shadows: { key: string; m: Float32Array; bias: number; perM: number; quad: number[] }[] = [];
  private shadowTex: WebGLTexture | null = null;
  private shadowSize = 0;
  private shadowFb: WebGLFramebuffer | null = null;
  private readonly budgetBytes: number;

  constructor(opts: { meshBudgetMB?: number } = {}) {
    this.budgetBytes = (opts.meshBudgetMB ?? 24) * 1024 * 1024;
  }

  get size(): number { return this.data ? this.data.byteLength / CRAFT_STRIDE_BYTES : 0; }
  get gpuBytes(): number { let n = this.data?.byteLength ?? 0; this.meshes.forEach((m) => { n += m.bytes; }); return n; }

  /** Replace what is drawn, near the reference point. Items whose mesh has not loaded are skipped. */
  setItems(items: CraftItem[], refX: number, refY: number, refAltM = 0): void {
    const list = items.map((i) => (i.close ? { ...i, model: closeModel(i.model) } : i)).filter((i) => craftMeshNow(craftUrl(i.model)));
    list.sort((p, q) => (drawKey(p) < drawKey(q) ? -1 : drawKey(p) > drawKey(q) ? 1 : 0));
    this.groups = [];
    list.forEach((it, i) => {
      const g = this.groups[this.groups.length - 1];
      if (g && !it.close && !g.close && g.model === it.model && g.hi === it.hi && g.far === !!it.far) { g.count++; g.casts ||= it.ground || !!it.water; }
      else this.groups.push({ model: it.model, hi: it.hi, far: !!it.far, close: it.close ? it : null, casts: it.ground || !!it.water, start: i, count: 1 });
    });
    this.refX = refX; this.refY = refY; this.refAltM = refAltM;
    this.data = list.length ? packCraft(list, refX, refY) : null;
    this.dirty = this.data != null;
    this.only = list.length === 1 ? list[0] : null;
  }

  /** The pixels the one craft in this field can touch, for SmoothPass (craftBox). */
  boxOf(gl: WebGL2RenderingContext, map: MapLibreMap | null, frame: FrameProjection, opts: { altScale?: number; dateMs: number }): PixelBox | "off" | null {
    const m = this.only && craftMeshNow(craftUrl(this.only.model)); if (!m || !this.only) return null;
    const c = map?.getCenter(), w = gl.drawingBufferWidth || 1;
    return craftBox(this.only, m, frame, { w, h: gl.drawingBufferHeight || 1, ratio: cssPixelRatio(map, w), altScale: opts.altScale ?? 1, light: craftLight(sunEnu(c?.lng ?? 0, c?.lat ?? 0, opts.dateMs)) });
  }

  draw(gl: WebGL2RenderingContext, args: CustomRenderMethodInput, map: MapLibreMap | null, frame: FrameProjection, opts: CraftDrawOptions): void {
    if (!this.data || !this.groups.length) return;
    const pd = args.defaultProjectionData;
    if (!this.prepare(gl, args, map, () => map?.triggerRepaint())) return;
    this.frameNo++;
    const u = this.u, w = gl.drawingBufferWidth || 1, h = gl.drawingBufferHeight || 1;
    gl.useProgram(this.program);
    if (u.u_projection_matrix) gl.uniformMatrix4fv(u.u_projection_matrix, false, pd.mainMatrix);
    if (u.u_projection_tile_mercator_coords) gl.uniform4f(u.u_projection_tile_mercator_coords, pd.tileMercatorCoords[0], pd.tileMercatorCoords[1], pd.tileMercatorCoords[2], pd.tileMercatorCoords[3]);
    if (u.u_projection_clipping_plane) gl.uniform4f(u.u_projection_clipping_plane, pd.clippingPlane[0], pd.clippingPlane[1], pd.clippingPlane[2], pd.clippingPlane[3]);
    if (u.u_projection_transition) gl.uniform1f(u.u_projection_transition, frame.t);
    if (u.u_projection_fallback_matrix) gl.uniformMatrix4fv(u.u_projection_fallback_matrix, false, pd.fallbackMatrix);
    const M = (frame.t > 0 ? pd.fallbackMatrix : pd.mainMatrix) as ArrayLike<number>;
    const rc = flatClip(M, this.refX, this.refY);
    bindNear(gl, { ref: u.u_vtRef!, flat: u.u_vtRefFlat!, globe: u.u_vtRefGlobe! }, this.near.aim(inDoubles(map, pd), frame.t, this.refX, this.refY, this.refAltM * (opts.altScale ?? 1)));
    bindHaze(gl, { haze: u.u_haze ?? null, fog: u.u_hazeFog ?? null, sky: u.u_hazeSky ?? null }, hazeOf(map, frame.t, args.farZ));
    gl.uniform1f(u.u_dt!, opts.dtSec ?? 0);
    gl.uniform1f(u.u_altScale!, opts.altScale ?? 1);
    gl.uniform1f(u.u_cssPx!, cssPixelRatio(map, w));
    gl.uniform2f(u.u_viewportPx!, w, h);
    gl.uniform4fv(u.u_bandColors!, opts.bandColors.flat());
    const c = map?.getCenter(), sun = sunEnu(c?.lng ?? 0, c?.lat ?? 0, opts.dateMs);
    gl.uniform3fv(u.u_sun!, craftLight(sun));
    gl.uniform1f(u.u_day!, NIGHT_LIGHT + (1 - NIGHT_LIGHT) * dayFactor(sun[2]));
    gl.uniform1f(u.u_alpha!, opts.alpha ?? 1);
    // camera distance at the reference, for ordering craft in the depth slice
    gl.uniform1f(u.u_wRef!, Math.max(1e-6, this.refW(pd.mainMatrix as ArrayLike<number>, frame, rc[3])));

    if (!this.instBuf) { this.instBuf = gl.createBuffer(); this.dirty = true; }
    if (!this.vao) this.vao = gl.createVertexArray();
    const light = craftLight(sun);
    this.drawShadowMaps(gl, light, () => map?.triggerRepaint());
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);
    if (this.dirty) { gl.bindBuffer(gl.ARRAY_BUFFER, this.instBuf); gl.bufferData(gl.ARRAY_BUFFER, this.data, gl.DYNAMIC_DRAW); this.dirty = false; }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.shadowTexture(gl));
    gl.uniform1i(u.u_shadow!, 0);

    gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.depthRange(DEPTH_SLICE_NEAR, DEPTH_SLICE);
    // shadows on the ground first: each instance has one depth, so LESS paints a pixel once
    if (light[2] > 0.05) {
      gl.depthFunc(gl.LESS);
      gl.uniform1f(u.u_cast!, 1 + 0.46 * smooth(0.05, 0.3, light[2]) * (0.45 + 0.55 * dayFactor(sun[2])) * (opts.alpha ?? 1));
      let k = 0;
      for (const g of this.groups) {
        const sh = g.close ? this.shadows[k++] : undefined; if (!g.casts || !(g.hi || g.close)) continue;
        gl.uniform1f(u.u_slot!, sh ? k - 1 : -1);
        if (sh) { gl.uniform4fv(u.u_quad!, sh.quad); gl.uniform1f(u.u_softM!, 0.09 * sh.perM); gl.uniformMatrix4fv(u.u_shadowM!, false, sh.m); }
        this.drawGroup(gl, g, !!sh);
        if (sh) gl.uniform4f(u.u_quad!, 0, 0, 0, 0);
      }
    }
    gl.depthFunc(gl.LEQUAL);
    gl.uniform1f(u.u_cast!, 0);
    let slot = 0;
    for (const g of this.groups) {
      const sh = g.close ? this.shadows[slot++] : undefined;
      gl.uniform1f(u.u_slot!, sh ? slot - 1 : -1);
      gl.uniform1f(u.u_decal!, g.close ? 0.00008 : 0.0008);
      if (sh) { gl.uniformMatrix4fv(u.u_shadowM!, false, sh.m); gl.uniform1f(u.u_shadowBias!, sh.bias); }
      // its depth first, so a far wing or an inner wall is never worked out and then painted over. Off: without a
      // graphics chip it cost twice the time (2026-12-28). __vtDepthFirst turns it on to time it on a real one.
      if (g.close && (globalThis as { __vtDepthFirst?: boolean }).__vtDepthFirst) {
        gl.colorMask(false, false, false, false); gl.uniform1f(u.u_cast!, -1);
        this.drawGroup(gl, g);
        gl.colorMask(true, true, true, true); gl.uniform1f(u.u_cast!, 0);
      }
      this.drawGroup(gl, g);
    }
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    gl.depthRange(0, 1); gl.depthMask(false); gl.disable(gl.DEPTH_TEST);
    this.evict(gl);
  }

  private drawGroup(gl: WebGL2RenderingContext, g: DrawGroup, patch = false): void {
    const m = this.upload(gl, g.model), u = this.u; if (!m) return;
    m.used = this.frameNo;
    const q = m.mesh, a = q.solidMin, e = q.solidMax, ext = Math.max(e[0] - a[0], q.lengthM || e[1] - a[1], e[2] - a[2]);
    gl.uniform3fv(u.u_mn!, q.bboxMin); gl.uniform3fv(u.u_mx!, q.bboxMax);
    gl.uniform4fv(u.u_fus!, q.paintBox.fus); gl.uniform4fv(u.u_finY!, q.paintBox.finY); gl.uniform4fv(u.u_finZ!, q.paintBox.finZ);
    gl.uniform1f(u.u_groundM!, q.groundM); gl.uniform1f(u.u_extent!, ext);
    gl.bindBuffer(gl.ARRAY_BUFFER, m.vbo);
    this.ptr(gl, "a_pos", 3, gl.UNSIGNED_SHORT, true, VTM2_VERTEX_BYTES, 0, 0);
    this.ptr(gl, "a_meta", 2, gl.UNSIGNED_BYTE, false, VTM2_VERTEX_BYTES, 6, 0);
    this.ptr(gl, "a_nrm", 4, gl.BYTE, true, VTM2_VERTEX_BYTES, 8, 0);
    this.ptr(gl, "a_col", 4, gl.UNSIGNED_BYTE, true, VTM2_VERTEX_BYTES, 12, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instBuf);
    const o = g.start * CRAFT_STRIDE_BYTES;
    this.ptr(gl, "i_a", 4, gl.FLOAT, false, CRAFT_STRIDE_BYTES, o, 1);
    this.ptr(gl, "i_b", 4, gl.FLOAT, false, CRAFT_STRIDE_BYTES, o + 16, 1);
    this.ptr(gl, "i_c", 4, gl.FLOAT, false, CRAFT_STRIDE_BYTES, o + 32, 1);
    (["i_body", "i_belly", "i_tail", "i_accent", "i_engine", "i_form"] as const).forEach((a, k) => this.ptr(gl, a, 4, gl.UNSIGNED_BYTE, true, CRAFT_STRIDE_BYTES, o + 48 + k * 4, 1));
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ibo);
    if (patch) { gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, 1); return; }
    const r = g.hi ? q.hi : g.far ? q.far : q.lo;
    gl.drawElementsInstanced(gl.TRIANGLES, r.count, gl.UNSIGNED_SHORT, r.start * 2, g.count);
  }

  /** the depth array; one empty layer when nothing is close (the sampler needs a texture) */
  private shadowTexture(gl: WebGL2RenderingContext): WebGLTexture | null {
    const want = this.shadows.length ? SHADOW_PX : 1;
    if (this.shadowTex && this.shadowSize === want) return this.shadowTex;
    if (this.shadowTex) gl.deleteTexture(this.shadowTex);
    this.shadowTex = gl.createTexture(); this.shadowSize = want;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.shadowTex);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.DEPTH_COMPONENT16, want, want, want === 1 ? 1 : MAX_CLOSE);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE], [gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL]]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, k, v);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    return this.shadowTex;
  }

  /** Redraw the sun's view of each close craft, only when it turned, changed
   *  or the sun moved: a parked or steadily flying craft costs nothing. */
  private drawShadowMaps(gl: WebGL2RenderingContext, light: readonly number[], wake: () => void): void {
    const close = this.groups.filter((g) => g.close).slice(0, MAX_CLOSE);
    const had = this.shadows; this.shadows = [];
    const p = close.length ? sharedProgram(gl, SHADOW_KEY, () => ({ vert: SHADOW_VERT_SRC, frag: SHADOW_FRAG_SRC }), wake) : null;
    if (!p) return; // still building: lit without its own shadow until then
    let bound: { fb: WebGLFramebuffer | null; vp: Int32Array } | null = null;
    close.forEach((g, slot) => {
      const it = g.close as CraftItem, m = this.upload(gl, g.model); if (!m) return;
      const sit = sitOf(it), h = it.headingDeg * Math.PI / 180, a = Math.max(-0.5236, Math.min(0.5236, Math.atan(sit?.[0] ?? it.climb))), sh = Math.sin(h), ch = Math.cos(h), sg = Math.sin(a), cg = Math.cos(a);
      const L = [light[0] * ch - light[1] * sh, light[0] * sh * cg + light[1] * ch * cg + light[2] * sg, -light[0] * sh * sg - light[1] * ch * sg + light[2] * cg];
      const sc = [it.scaleX, it.scaleY, Math.min(it.scaleX, it.scaleY)], key = `${g.model}|${it.ground}|${sc.map((v) => v.toFixed(3))}|${L.map((v) => v.toFixed(2))}`;
      if (had[slot]?.key === key && this.shadowSize === SHADOW_PX) { this.shadows.push(had[slot]); return; }
      const q = m.mesh, lo = q.solidMin.map((v, k) => v * sc[k]), up = q.solidMax.map((v, k) => v * sc[k]), M = shadowMatrix(lo, up, L), perM = Math.hypot(M[0], M[4], M[8]);
      this.shadows.push({ key, m: M, bias: 1 / (SHADOW_PX * perM), perM, quad: sit // nose up: the level ground, with the height the nose gains
        ? shadowPatch(lo, [up[0], up[1], up[2] + up[1] * sg], [light[0] * ch - light[1] * sh, light[0] * sh + light[1] * ch, light[2]], -q.groundM)
        : shadowPatch(lo, up, L, it.ground ? -q.groundM : 0) });
      const U1 = (n: string) => gl.getUniformLocation(p, n);
      if (!bound) {
        bound = { fb: gl.getParameter(gl.FRAMEBUFFER_BINDING), vp: gl.getParameter(gl.VIEWPORT) };
        this.shadowTexture(gl);
        if (!this.shadowFb) this.shadowFb = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFb);
        gl.useProgram(p); gl.bindVertexArray(this.vao); gl.viewport(0, 0, SHADOW_PX, SHADOW_PX);
        gl.disable(gl.BLEND); gl.disable(gl.STENCIL_TEST); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.CULL_FACE);
        gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true); gl.depthRange(0, 1);
        gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.5, 2);
      }
      gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, this.shadowTex, 0, slot);
      gl.clearDepth(1); gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.uniform3fv(U1("u_mn"), q.bboxMin); gl.uniform3fv(U1("u_mx"), q.bboxMax); gl.uniform3fv(U1("u_scale"), sc);
      gl.uniformMatrix4fv(U1("u_shadowM"), false, M); gl.uniform1f(U1("u_gear"), it.ground ? 1 : 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, m.vbo);
      const at: [string, number, number, boolean, number][] = [["a_pos", 3, gl.UNSIGNED_SHORT, true, 0], ["a_meta", 2, gl.UNSIGNED_BYTE, false, 6], ["a_nrm", 4, gl.BYTE, true, 8]];
      const ls = at.map(([n, size, type, norm, off]) => { const l = gl.getAttribLocation(p, n); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, type, norm, VTM2_VERTEX_BYTES, off); gl.vertexAttribDivisor(l, 0); return l; });
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ibo);
      gl.drawElements(gl.TRIANGLES, q.hi.count, gl.UNSIGNED_SHORT, 0);
      ls.forEach((l) => gl.disableVertexAttribArray(l));
    });
    const was = bound as { fb: WebGLFramebuffer | null; vp: Int32Array } | null;
    if (was) { gl.disable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(0, 0); gl.bindFramebuffer(gl.FRAMEBUFFER, was.fb); gl.viewport(was.vp[0], was.vp[1], was.vp[2], was.vp[3]); gl.bindVertexArray(null); }
  }

  /** Free every GL object; the next draw rebuilds what it needs. */
  dropGl(gl: WebGL2RenderingContext | WebGLRenderingContext | null): void {
    try {
      if (gl) {
        if (this.instBuf) gl.deleteBuffer(this.instBuf);
        if (this.shadowTex) gl.deleteTexture(this.shadowTex);
        if (this.shadowFb) gl.deleteFramebuffer(this.shadowFb);
        if (this.vao) (gl as WebGL2RenderingContext).deleteVertexArray?.(this.vao);
        this.meshes.forEach((m) => { gl.deleteBuffer(m.vbo); gl.deleteBuffer(m.ibo); });
      }
    } catch (e) { console.warn("CraftField: GL handles already gone:", e); }
    this.program = null; this.instBuf = null; this.vao = null;
    this.shadowTex = null; this.shadowFb = null; this.shadowSize = 0; this.shadows = [];
    this.meshes.clear();
    this.dirty = this.data != null;
  }

  /** view depth of the reference point in the projection being drawn */
  private refW(main: ArrayLike<number>, frame: FrameProjection, flatW: number): number {
    if (frame.t <= 0) return flatW;
    const lon = this.refX * 2 * Math.PI + Math.PI, lat = 2 * Math.atan(Math.exp(Math.PI - this.refY * 2 * Math.PI)) - Math.PI / 2, c = Math.cos(lat);
    const gw = main[3] * Math.sin(lon) * c + main[7] * Math.sin(lat) + main[11] * Math.cos(lon) * c + main[15];
    return flatW + (gw - flatW) * frame.t;
  }

  private ptr(gl: WebGL2RenderingContext, name: string, size: number, type: number, norm: boolean, stride: number, off: number, div: number): void {
    const l = this.a[name]; if (l == null || l < 0) return;
    gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, size, type, norm, stride, off); gl.vertexAttribDivisor(l, div);
  }

  private upload(gl: WebGL2RenderingContext, model: string): GpuMesh | null {
    let m = this.meshes.get(model); if (m) return m;
    const mesh = craftMeshNow(craftUrl(model)); if (!mesh) return null;
    const vbo = gl.createBuffer(), ibo = gl.createBuffer(); if (!vbo || !ibo) return null;
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo); gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
    m = { vbo, ibo, mesh, bytes: mesh.bytes, used: this.frameNo };
    this.meshes.set(model, m);
    return m;
  }

  /** over budget: drop the meshes unused for longest, never one just drawn */
  private evict(gl: WebGL2RenderingContext): void {
    let n = 0; this.meshes.forEach((m) => { n += m.bytes; });
    if (n <= this.budgetBytes) return;
    for (const [k, m] of Array.from(this.meshes).sort((p, q) => p[1].used - q[1].used)) {
      if (n <= this.budgetBytes || m.used === this.frameNo) return;
      gl.deleteBuffer(m.vbo); gl.deleteBuffer(m.ibo); this.meshes.delete(k); n -= m.bytes;
    }
  }

  /**
   * True when the program can draw; otherwise it is being
   * built in the background and `wake` asks again. Until then the caller keeps
   * its plain shapes.
   */
  prepare(gl: WebGL2RenderingContext, args: CustomRenderMethodInput, map: unknown, wake: () => void): boolean {
    const sd = craftShaderKind(gl, map, args.shaderData);
    const p = sharedProgram(gl, CRAFT_KEY + sd.variantName, () => ({ vert: CRAFT_VERT_SRC(sd.vertexShaderPrelude, sd.define), frag: CRAFT_FRAG_SRC }), wake);
    if (!p) return false;
    if (p !== this.program) {
      this.program = p;
      for (const n of U) this.u[n] = gl.getUniformLocation(p, n);
      for (const n of [...A_MESH, ...A_INST]) this.a[n] = gl.getAttribLocation(p, n);
    }
    return true;
  }
}

/** drawing-buffer px per CSS px as the map is actually rendering */
export function cssPixelRatio(map: { getCanvas(): { clientWidth: number } } | null, bufferW: number): number {
  const css = map?.getCanvas().clientWidth;
  return css ? Math.max(0.5, bufferW / css) : 1;
}

// ── choosing which craft get a model this frame ─────────────────────────────

export interface CraftCandidate { model: string; lengthM: number; /** index in the caller's rows */ index: number; d2: number; ground: boolean; /** short enough on screen for the far shape */ far?: boolean }

/** Triangle allowance per frame for one layer. Phones and weak machines draw
 *  fewer models and keep the plain symbol for the rest. */
export function craftTriangleBudget(tier: "full" | "reduced" | "minimal", overloaded: boolean): number {
  const n = tier === "full" ? 240_000 : tier === "reduced" ? 90_000 : 30_000;
  return overloaded ? n / 4 : n;
}

export const CRAFT_MAX_LOADS = 4;
let loading = 0;
const waiting = new Map<string, Set<() => void>>();
const failedAt = new Map<string, number>();
const RETRY_MS = 60_000;
/** Ask for a mesh; at most a few downloads run at once. True when ready.
 *  Every caller waiting on the same mesh is told when it lands. */
export function requestCraft(model: string, onReady: () => void): boolean {
  const url = craftUrl(model);
  if (craftMeshNow(url)) return true;
  const w = waiting.get(url);
  if (w) { if (w.size < 8) w.add(onReady); return false; }
  if (loading >= CRAFT_MAX_LOADS || performance.now() - (failedAt.get(url) ?? -Infinity) < RETRY_MS) return false;
  loading++;
  const mine = new Set([onReady]); waiting.set(url, mine);
  void loadCraftMesh(url).then((m) => {
    loading--; waiting.delete(url);
    if (!m) failedAt.set(url, performance.now());
    mine.forEach((f) => f());
  });
  return false;
}

/** Pure: nearest-to-centre first, spend the triangle budget: full detail
 *  while big enough on screen, the light mesh after (the far shape for those
 *  only a few dozen pixels long), the rest get none. */
export function planCraft(cands: CraftCandidate[], budgetTris: number, wantHi: boolean, tris: (model: string) => { hi: number; lo: number; far?: number } | null): { index: number; hi: boolean; far?: boolean }[] {
  const out: { index: number; hi: boolean; far?: boolean }[] = [];
  let left = budgetTris, hiLeft = budgetTris * 0.7;
  for (const c of cands.sort((a, b) => a.d2 - b.d2)) {
    const t = tris(c.model); if (!t) continue;
    if (wantHi && t.hi <= hiLeft && t.hi <= left) { out.push({ index: c.index, hi: true }); left -= t.hi; hiLeft -= t.hi; }
    else if (c.far && t.far && t.far <= left) { out.push({ index: c.index, hi: false, far: true }); left -= t.far; }
    else if (t.lo <= left) { out.push({ index: c.index, hi: false }); left -= t.lo; }
    else break;
  }
  return out;
}

/** a craft at least this long on screen (CSS px) gets its close-up mesh */
export const CLOSE_MIN_PX = 170;
/** Pure: metres one CSS pixel covers at the middle of the map. */
export const metresPerPx = (zoom: number, latDeg: number): number => MAPLIBRE_WORLD_CIRCUMFERENCE_M * Math.cos(latDeg * Math.PI / 180) / (512 * 2 ** zoom);
/** Pure: how far outside the frame (in half-frames) a craft's middle may lie
 *  while part of it still shows: a wing or bow stays when you zoom in on it. */
export const viewMargin = (lengthM: number, mpp: number, cssPx: number): number => 1.15 + lengthM / Math.max(mpp, 1e-9) / Math.max(cssPx, 1);
/** Which planned craft fill enough of the screen for the close-up mesh:
 *  nearest the centre first, never on a weak or overloaded machine. Asks for
 *  the mesh, and keeps the ordinary one until it lands. */
export function chooseClose(plan: readonly { index: number; hi: boolean }[], pxOf: (index: number) => number, modelOf: (index: number) => string, weak: boolean, onReady: () => void): Set<number> {
  const out = new Set<number>();
  if (weak) return out;
  for (const { index, hi } of plan) {
    if (!hi || pxOf(index) < CLOSE_MIN_PX) continue;
    if (requestCraft(closeModel(modelOf(index)), onReady)) out.add(index);
    if (out.size >= MAX_CLOSE) break;
  }
  return out;
}

/** triangle counts of a loaded mesh */
export function craftTris(model: string): { hi: number; lo: number; far: number } | null {
  const m = craftMeshNow(craftUrl(model));
  return m ? { hi: m.hi.count / 3, lo: m.lo.count / 3, far: m.far.count / 3 } : null;
}
