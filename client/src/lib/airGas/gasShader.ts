// The airspace gas' shaders. See gasModel.ts for the idea and gasRenderer.ts
// for the order they run in.
//
// clip w is the distance in front of the camera, straight along the view, in
// every projection the map uses, so "how far through" is one subtraction of w's
// and needs no picture of depths of its own. Everything is measured from the
// GROUND up the ray (u_ground: the sea-level globe or map, or the 3D terrain's
// own depths), which cuts what lies under the ground or behind the earth away
// exactly, and keeps the numbers small enough for half floats.

import { VT_PROJECT_3D_GLSL, VT_PROJ_ELEV_GLSL } from "../glElev.ts";
import { MARK_CORNER, MARK_END, MARK_FAINT, MARK_KIND, MARK_OPEN, MAX_KINDS, OPEN_FADE_M, OPEN_TOP_M } from "./gasModel.ts";

/** distance to the ground along a pixel's ray, in clip w, and the km one w is worth there */
const GROUND = `
uniform highp vec3 u_gEye, u_gFwd, u_gRight, u_gUp; // the globe's camera, in earth radii
uniform highp float u_gC;                           // its |eye|^2 - 1, from doubles
uniform highp vec3 u_fFwd, u_fRight, u_fUp;         // the flat map's rays, in mercator units
uniform highp float u_fZ;                           // and its height
uniform highp vec2 u_fEye;
uniform highp vec2 u_km;                            // km in an earth radius, in a mercator unit
uniform highp float u_t;                            // 1 the globe, 0 the flat map
uniform highp float u_far;                          // km: past this there is only sky
uniform bool u_terrain;
uniform highp sampler2D u_depths;
uniform highp vec2 u_z;                             // clip z = x * w + y
highp float kmPerW(highp vec2 n) {
  highp float g = length(u_gFwd + n.x * u_gRight + n.y * u_gUp) * u_km.x, f = length(u_fFwd + n.x * u_fRight + n.y * u_fUp) * u_km.y;
  return u_t >= 1.0 ? g : u_t <= 0.0 ? f : mix(f, g, u_t);
}
// MapLibre packs a depth in four bytes of k/256; read as k/255 they are off by up to a part in 500: take k back exactly
highp float depthAt(highp vec2 uv) {
  highp vec4 b = floor(texelFetch(u_depths, ivec2(uv * vec2(textureSize(u_depths, 0))), 0) * 255.0 + 0.5);
  highp vec4 k = b + step(127.5, b);
  return k.a / 256.0 + (k.b / 256.0 + (k.g / 256.0 + b.r / 65280.0) / 256.0) / 256.0;
}
highp float ground(highp vec2 n, highp float per) {
  highp float sky = u_far / per, w = sky;
  if (u_t > 0.0) {
    highp vec3 d = u_gFwd + n.x * u_gRight + n.y * u_gUp;
    highp float a = dot(d, d), b = dot(u_gEye, d), q = b * b - a * u_gC;
    if (q > 0.0 && b < 0.0) w = u_gC / (-b + sqrt(q));
  }
  if (u_t < 1.0) {
    highp float dz = u_fFwd.z + n.x * u_fRight.z + n.y * u_fUp.z, f = dz < 0.0 ? min(sky, -u_fZ / dz) : sky;
    w = u_t <= 0.0 ? f : mix(f, w, u_t);
  }
  if (u_terrain) {
    highp float z = depthAt(n * 0.5 + 0.5);
    if (z > 0.0001) w = u_z.y / (z - u_z.x);
    else w = max(w, sky);
  }
  return min(w, sky);
}`;

const HEAD = (prelude: string, define: string): string => `#version 300 es
${prelude}
${define}
${VT_PROJ_ELEV_GLSL}
${VT_PROJECT_3D_GLSL}
invariant gl_Position;
layout(location = 0) in vec2 a_at;
layout(location = 1) in vec3 a_up; // floor, ceiling, marks
layout(location = 2) in vec2 a_next;
`;

/** tops and bottoms: triangles over the corners */
export const TOP_VERT = (prelude: string, define: string): string => `${HEAD(prelude, define)}
uniform float u_side; // 1 the ceiling, 0 the floor
flat out int v_mark;
flat out highp float v_thin;
out highp float v_high;
void main() {
  v_mark = int(a_up.z); v_thin = a_up.y - ${OPEN_TOP_M.toFixed(1)}; v_high = u_side > 0.5 ? a_up.y : a_up.x;
  gl_Position = vtProject3D(a_at, v_high);
  gl_Position.z = 0.0; // never cut off by the map's near and far: only what is behind the eye is
}`;

/** walls: a strip of four from a corner to the next */
export const WALL_VERT = (prelude: string, define: string): string => `${HEAD(prelude, define)}
flat out int v_mark;
flat out highp float v_thin;
out highp float v_high;
void main() {
  v_mark = int(a_up.z); v_thin = a_up.y - ${OPEN_TOP_M.toFixed(1)}; v_high = 0.0;
  if ((int(a_up.z) & ${MARK_END}) != 0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  bool q = (gl_VertexID & 1) != 0, t = (gl_VertexID & 2) != 0;
  v_high = t ? a_up.y : a_up.x;
  gl_Position = vtProject3D(q ? a_next : a_at, v_high);
  gl_Position.z = 0.0;
}`;

/** an open shelf's gas is summed by height, so it needs a ray's height at a point and how steeply it climbs there (never quite level: the sum divides by it) */
const HEIGHT = `
highp float climb(highp vec2 n, highp float w) {
  highp float s;
  if (u_t >= 0.5) { highp vec3 d = u_gFwd + n.x * u_gRight + n.y * u_gUp; s = dot(normalize(d), normalize(u_gEye + w * d)); }
  else s = normalize(u_fFwd + n.x * u_fRight + n.y * u_fUp).z;
  return s < 0.0 ? min(s, -0.02) : max(s, 0.02);
}
highp float heightM(highp vec2 n, highp float w) {
  if (u_t >= 0.5) { highp vec3 d = u_gFwd + n.x * u_gRight + n.y * u_gUp; highp float c = u_gC + w * (2.0 * dot(u_gEye, d) + w * dot(d, d)); return c / (1.0 + sqrt(max(0.0, 1.0 + c))) * u_km.x * 1000.0; }
  return (u_fZ + w * (u_fFwd.z + n.x * u_fRight.z + n.y * u_fUp.z)) * u_km.y * 1000.0;
}
// km of gas above a height
highp float openAbove(highp float z, highp float thin) {
  return ${(OPEN_FADE_M / 1000).toFixed(3)} * (z > thin ? exp((thin - z) / ${OPEN_FADE_M.toFixed(1)}) : 1.0 + (thin - z) / ${OPEN_FADE_M.toFixed(1)});
}`;

/** adds each side's height above the ground along the ray: the near side's plus, the far side's minus. rgb: that times the kind's colour */
export const THROUGH_FRAG = `#version 300 es
precision highp float;
precision highp int;
${GROUND}
${HEIGHT}
uniform vec2 u_size;
uniform vec2 u_near; // km between which open shelves give way to their outline
uniform float u_turn; // -1 where the triangles are wound the other way
uniform float u_faint; // how far the faint kinds have faded in
uniform vec3 u_color[${MAX_KINDS}];
uniform float u_dense[${MAX_KINDS}]; // what a km of each kind counts for
flat in int v_mark;
flat in highp float v_thin;
in highp float v_high;
out vec4 o;
void main() {
  vec2 n = gl_FragCoord.xy / u_size * 2.0 - 1.0;
  float per = kmPerW(n), g = ground(n, per), w = 1.0 / gl_FragCoord.w, v;
  if ((v_mark & ${MARK_OPEN}) == 0) v = max(0.0, g - w) * per;
  else {
    float far = g * per; // the ground's, so both sides of a shelf fade alike
    if (far >= u_near.y) discard;
    v = openAbove(w > g ? heightM(n, g) : v_high, v_thin) / climb(n, min(w, g)) * (1.0 - smoothstep(u_near.x, u_near.y, far));
  }
  v *= u_dense[v_mark & ${MARK_KIND}] * ((v_mark & ${MARK_FAINT}) != 0 ? u_faint : 1.0);
  if (!gl_FrontFacing) v = -v;
  o = vec4(u_color[v_mark & ${MARK_KIND}], 1.0) * v * u_turn;
}`;

export const LAY_VERT = `#version 300 es
out highp vec2 v_n;
void main() { v_n = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(v_n, 0.0, 1.0); }`;

/** how uneven the gas is along each ray, 0..1: soft enough for a much smaller picture of its own */
export const GRAIN_FRAG = `#version 300 es
precision highp float;
precision highp sampler3D;
${GROUND}
uniform sampler3D u_noise;
uniform vec3 u_grain;  // km one repeat of the noise covers, twice that, and how far from the first to the second
in highp vec2 v_n;
out vec4 o;
const float PI = radians(180.0);
// where the ray is at a height, on the unit sphere (one frame for globe and flat map, so the grain stays put); w <= 0: behind the eye or never
vec4 at(float km) {
  if (u_t >= 0.5) {
    vec3 d = u_gFwd + v_n.x * u_gRight + v_n.y * u_gUp;
    float r = km / u_km.x, a = dot(d, d), b = dot(u_gEye, d), c = u_gC - r * (2.0 + r), q = b * b - a * c;
    if (q < 0.0) return vec4(0.0);
    float w = c > 0.0 ? (b < 0.0 ? c / (-b + sqrt(q)) : -1.0) : (-b + sqrt(q)) / a;
    return vec4(u_gEye + w * d, w);
  }
  vec3 d = u_fFwd + v_n.x * u_fRight + v_n.y * u_fUp;
  float w = (km / u_km.y - u_fZ) / d.z;
  vec2 m = vec2(u_fEye) + w * d.xy;
  float lon = m.x * 2.0 * PI + PI, s = PI * (1.0 - 2.0 * m.y), c = 1.0 / cosh(s);
  return vec4(sin(lon) * c, tanh(s), cos(lon) * c, w);
}
float grain(vec3 p) {
  vec3 q = p * 6371.0;
  return mix(texture(u_noise, q / u_grain.x).r, texture(u_noise, q / u_grain.y).r, u_grain.z);
}
void main() {
  // uneven inside, like gas: two layers of it at their own heights, so it moves against itself as one goes round. An edge is never moved by it
  float sum = 0.0, by = 0.0;
  for (int i = 0; i < 2; i++) {
    vec4 p = at(0.8 + float(i) * 1.7);
    float k = p.w > 0.0 ? 1.0 - 0.3 * float(i) : 0.0;
    if (k > 0.0) { sum += k * grain(p.xyz); by += k; }
  }
  o = vec4(by > 0.0 ? sum / by : 0.5);
}`;

/** the gas' colour and strength at each pixel of the see-through picture */
export const TINT_FRAG = `#version 300 es
precision highp float;
${GROUND}
${HEIGHT}
uniform sampler2D u_through, u_uneven;
uniform vec2 u_near;
uniform vec4 u_inside, u_insideOpen; // the shelves the camera is in, whose near side is behind it: how many (or how much gas is above it), times their colours
uniform float u_most; // the most it ever hides
in highp vec2 v_n;
out vec4 o;
void main() {
  float per = kmPerW(v_n);
  vec4 km = texelFetch(u_through, ivec2(gl_FragCoord.xy), 0);
  if (u_inside.a + u_insideOpen.a > 0.0) { float far = ground(v_n, per) * per; km += u_inside * far + u_insideOpen / climb(v_n, 0.0) * (1.0 - smoothstep(u_near.x, u_near.y, far)); }
  float all = km.a;
  if (all < 0.003) { o = vec4(0.0); return; }
  vec3 c = clamp(km.rgb / all, 0.0, 1.0);
  float soft = texture(u_uneven, v_n * 0.5 + 0.5).r;
  // a few km straight down must read apart, a hundred km from the side must stay see-through
  float thick = all * mix(0.8, 1.2, smoothstep(0.25, 0.75, soft));
  float a = u_most * (1.0 - exp(-0.36 * pow(thick, 0.95)));
  o = vec4(mix(c, vec3(1.0), 0.2 * smoothstep(0.45, 0.95, soft)) * a, a * 0.9) + (fract(52.983 * fract(dot(gl_FragCoord.xy, vec2(0.0671106, 0.0058372)))) - 0.5) / 255.0; // no bands in eight bits
}`;

/** lays it over the map */
export const LAY_FRAG = `#version 300 es
precision highp float;
uniform sampler2D u_gas;
uniform float u_alpha;
in highp vec2 v_n;
out vec4 o;
void main() {
  o = texture(u_gas, v_n * 0.5 + 0.5) * u_alpha;
  if (o.a < 0.002) discard;
}`;

/** edges: a line of its own width from a corner to the next, at the ceiling, the floor, or up a post */
export const EDGE_VERT = (prelude: string, define: string): string => `${HEAD(prelude, define)}
uniform int u_line;      // 0 ceiling, 1 floor, 2 post
uniform vec2 u_size;     // pixels
uniform float u_wide;    // line width, pixels
uniform float u_pxKm;    // pixels one km is wide at w = 1
uniform float u_wKm;     // km one w is worth in the middle of the window
uniform vec2 u_near;
uniform float u_glow;    // how far its glow reaches, pixels
uniform float u_faint;
uniform float u_kindLine[${MAX_KINDS}];
out float v_off;
out float v_alpha;
flat out int v_kind;
void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  v_kind = int(a_up.z) & ${MARK_KIND}; v_off = 0.0; v_alpha = 0.0;
  if ((int(a_up.z) & ${MARK_END}) != 0 || (u_line == 1 && a_up.x <= 0.0) || (u_line == 2 && (int(a_up.z) & ${MARK_CORNER}) == 0)) return;
  vec4 p = vtProject3D(a_at, u_line == 1 ? a_up.x : a_up.y), q = vtProject3D(u_line == 2 ? a_at : a_next, u_line == 0 ? a_up.y : a_up.x);
  // a shelf a few pixels tall is only its outline on the ground: its lines come in as its height begins to show
  bool open = (int(a_up.z) & ${MARK_OPEN}) != 0;
  if (open && u_line != 1) return; // no top edge where the FAA states none
  float tall = (open ? a_up.x : a_up.y - a_up.x) * 0.001 * u_pxKm / max(1e-9, max(p.w, q.w));
  v_alpha = (open ? smoothstep(5.0, 12.0, tall) : smoothstep(2.0, 9.0, tall)) * ((int(a_up.z) & ${MARK_FAINT}) != 0 ? u_faint : 1.0) * u_kindLine[v_kind];
  if (open) v_alpha *= 1.0 - smoothstep(u_near.x, u_near.y, max(p.w, q.w) * u_wKm);
  float e = 1e-3 * max(abs(p.w), abs(q.w));
  if (v_alpha <= 0.0 || (p.w < e && q.w < e)) return;
  if (p.w < e) p = mix(q, p, (q.w - e) / (q.w - p.w)); else if (q.w < e) q = mix(p, q, (p.w - e) / (p.w - q.w));
  vec2 a = p.xy / p.w * u_size * 0.5, b = q.xy / q.w * u_size * 0.5, d = b - a;
  float l = length(d);
  d = l > 1e-4 ? d / l : vec2(1.0, 0.0);
  bool end = (gl_VertexID & 1) != 0;
  float side = (gl_VertexID & 2) != 0 ? 1.0 : -1.0, half_ = max(u_wide * 0.5 + 0.75, u_glow);
  vec4 c = end ? q : p;
  vec2 s = (end ? b + d * 0.4 : a - d * 0.4) + vec2(-d.y, d.x) * side * half_;
  v_off = side * half_;
  gl_Position = vec4(s / (u_size * 0.5) * c.w, 0.0, c.w);
}`;

export const EDGE_FRAG = `#version 300 es
precision highp float;
precision highp int;
${GROUND}
uniform vec2 u_size;
uniform float u_wide;
uniform float u_glow;
uniform vec3 u_color[${MAX_KINDS}];
uniform float u_strong;
in float v_off;
in float v_alpha;
flat in int v_kind;
out vec4 o;
void main() {
  vec2 n = gl_FragCoord.xy / u_size * 2.0 - 1.0;
  float per = kmPerW(n), g = ground(n, per), w = 1.0 / gl_FragCoord.w;
  if (w > g * 1.0015 + 0.02 / per) discard; // under the ground, behind a hill or the earth
  float core = clamp(u_wide * 0.5 + 0.5 - abs(v_off), 0.0, 1.0), far = u_glow > 0.0 ? max(0.0, 1.0 - abs(v_off) / u_glow) : 0.0;
  float a = max(core, 0.22 * far * far) * v_alpha * u_strong;
  if (a < 0.004) discard;
  o = vec4(mix(u_color[v_kind], vec3(1.0), 0.28) * a, a);
}`;
