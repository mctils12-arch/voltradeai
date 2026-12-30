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
import { FAINT_WEIGHT, MARK_FAINT, MARK_OPEN, OPEN_FADE_M, OPEN_WEIGHT } from "./gasModel.ts";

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
flat out highp float v_floor;
out highp float v_high;
void main() {
  v_mark = int(a_up.z); v_floor = a_up.x; v_high = u_side > 0.5 ? a_up.y : a_up.x;
  gl_Position = vtProject3D(a_at, v_high);
  gl_Position.z = 0.0; // never cut off by the map's near and far: only what is behind the eye is
}`;

/** walls: two triangles from a corner to the next */
export const WALL_VERT = (prelude: string, define: string): string => `${HEAD(prelude, define)}
flat out int v_mark;
flat out highp float v_floor;
out highp float v_high;
void main() {
  v_mark = int(a_up.z); v_floor = a_up.x; v_high = 0.0;
  if ((int(a_up.z) & 8) != 0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  int i = gl_VertexID % 6;
  bool q = i == 1 || i == 2 || i == 4, t = i == 2 || i == 4 || i == 5;
  v_high = t ? a_up.y : a_up.x;
  gl_Position = vtProject3D(q ? a_next : a_at, v_high);
  gl_Position.z = 0.0;
}`;

/** how steeply a ray climbs (up is more), never quite level: an open shelf's gas is summed by height, and that divides by it */
const CLIMB = `
highp float climb(highp vec2 n, highp float w) {
  highp float s;
  if (u_t >= 0.5) { highp vec3 d = u_gFwd + n.x * u_gRight + n.y * u_gUp; s = dot(normalize(d), normalize(u_gEye + w * d)); }
  else s = normalize(u_fFwd + n.x * u_fRight + n.y * u_fUp).z;
  return s < 0.0 ? min(s, -0.02) : max(s, 0.02);
}`;

/** adds each side's height above the ground along the ray: the near side's plus, the far side's minus */
export const THROUGH_FRAG = `#version 300 es
precision highp float;
precision highp int;
${GROUND}
${CLIMB}
uniform vec2 u_size;
uniform float u_turn; // -1 where the triangles are wound the other way
uniform float u_faint; // how far the transition areas have faded in
flat in int v_mark;
flat in highp float v_floor;
in highp float v_high;
out vec4 o;
void main() {
  vec2 n = gl_FragCoord.xy / u_size * 2.0 - 1.0;
  float per = kmPerW(n), g = ground(n, per), w = 1.0 / gl_FragCoord.w, v;
  int kind = v_mark & 3;
  if ((v_mark & ${MARK_OPEN}) == 0) v = max(0.0, g - w) * per;
  else {
    // thinning by height, exp(-(z - floor) / fade): summed along the ray it is that times fade / climb, taken where the side is or the ground stops it
    float c = climb(n, min(w, g)), z = v_high - max(0.0, w - g) * per * c * 1000.0;
    v = exp(-max(-4.0, (z - v_floor) / ${OPEN_FADE_M.toFixed(1)})) * ${(OPEN_FADE_M / 1000).toFixed(3)} / c * ((v_mark & ${MARK_FAINT}) != 0 ? ${FAINT_WEIGHT.toFixed(2)} * u_faint : ${OPEN_WEIGHT.toFixed(2)});
  }
  if (!gl_FrontFacing) v = -v;
  o = vec4(kind == 0, kind == 1, kind == 2, kind == 3) * v * u_turn;
}`;

export const LAY_VERT = `#version 300 es
out highp vec2 v_n;
void main() { v_n = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(v_n, 0.0, 1.0); }`;

/** the gas' colour and strength at each pixel of the small picture */
export const TINT_FRAG = `#version 300 es
precision highp float;
precision highp sampler3D;
${GROUND}
${CLIMB}
uniform sampler2D u_through;
uniform sampler3D u_noise;
uniform vec4 u_inside; // shelves of each kind the camera is in: their near side is behind it
uniform float u_insideOpen;
uniform vec3 u_color[4];
uniform vec4 u_dense;
uniform vec3 u_grain;  // km one repeat of the noise covers, twice that, and how far from the first to the second
in highp vec2 v_n;
out vec4 o;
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
  float lon = m.x * 6.28318531 + 3.14159265, s = 3.14159265 * (1.0 - 2.0 * m.y), c = 1.0 / cosh(s);
  return vec4(sin(lon) * c, tanh(s), cos(lon) * c, w);
}
float grain(vec3 p) {
  vec3 q = p * 6371.0;
  return mix(texture(u_noise, q / u_grain.x).r, texture(u_noise, q / u_grain.y).r, u_grain.z);
}
void main() {
  float per = kmPerW(v_n);
  vec4 km = texture(u_through, v_n * 0.5 + 0.5);
  if (dot(u_inside, vec4(1.0)) + u_insideOpen > 0.0) {
    float g = ground(v_n, per);
    km += u_inside * g * per;
    km.w += u_insideOpen * ${(OPEN_FADE_M / 1000).toFixed(3)} / climb(v_n, 0.0);
  }
  km = max(km, 0.0) * u_dense;
  float all = km.x + km.y + km.z + km.w;
  if (all < 0.003) { o = vec4(0.0); return; }
  vec3 c = (km.x * u_color[0] + km.y * u_color[1] + km.z * u_color[2] + km.w * u_color[3]) / all;
  // uneven inside, like gas: three layers of it at their own heights, so it moves against itself as one goes round. An edge is never moved by it
  float sum = 0.0, by = 0.0;
  for (int i = 0; i < 3; i++) {
    vec4 p = at(0.7 + float(i) * 1.1);
    float k = p.w > 0.0 ? 1.0 - 0.25 * float(i) : 0.0;
    if (k > 0.0) { sum += k * grain(p.xyz); by += k; }
  }
  float soft = by > 0.0 ? sum / by : 0.5;
  // a few km straight down must read apart, a hundred km from the side must stay see-through
  float thick = all * mix(0.62, 1.38, smoothstep(0.25, 0.75, soft));
  float a = 0.64 * (1.0 - exp(-0.3 * pow(thick, 0.85)));
  o = vec4(mix(c, vec3(1.0), 0.3 * smoothstep(0.45, 0.95, soft)) * a, a * 0.9);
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
  o += (fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5) / 255.0 * o.a; // no bands
}`;

/** edges: a line of its own width from a corner to the next, at the ceiling, the floor, or up a post */
export const EDGE_VERT = (prelude: string, define: string): string => `${HEAD(prelude, define)}
uniform int u_line;      // 0 ceiling, 1 floor, 2 post
uniform vec2 u_size;     // pixels
uniform float u_wide;    // line width, pixels
uniform float u_pxKm;    // pixels one km is wide at w = 1
uniform float u_glow;    // how far its glow reaches, pixels
uniform float u_faint;
out float v_off;
out float v_alpha;
flat out int v_kind;
void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  v_kind = int(a_up.z) & 3; v_off = 0.0; v_alpha = 0.0;
  if ((int(a_up.z) & 8) != 0 || (u_line == 1 && a_up.x <= 0.0) || (u_line == 2 && (int(a_up.z) & 4) == 0)) return;
  vec4 p = vtProject3D(a_at, u_line == 1 ? a_up.x : a_up.y), q = vtProject3D(u_line == 2 ? a_at : a_next, u_line == 0 ? a_up.y : a_up.x);
  // a shelf a few pixels tall is only its outline on the ground: its lines come in as its height begins to show
  bool open = (int(a_up.z) & 16) != 0;
  if (open && u_line != 1) return; // no top edge where the FAA states none
  float tall = (open ? a_up.x : a_up.y - a_up.x) * 0.001 * u_pxKm / max(1e-9, max(p.w, q.w));
  v_alpha = smoothstep(2.0, 9.0, tall) * ((int(a_up.z) & 32) != 0 ? 0.7 * u_faint : 1.0);
  float e = 1e-3 * max(abs(p.w), abs(q.w));
  if (v_alpha <= 0.0 || (p.w < e && q.w < e)) return;
  if (p.w < e) p = mix(q, p, (q.w - e) / (q.w - p.w)); else if (q.w < e) q = mix(p, q, (p.w - e) / (p.w - q.w));
  vec2 a = p.xy / p.w * u_size * 0.5, b = q.xy / q.w * u_size * 0.5, d = b - a;
  float l = length(d);
  d = l > 1e-4 ? d / l : vec2(1.0, 0.0);
  int i = gl_VertexID % 6;
  bool end = i == 1 || i == 2 || i == 4;
  float side = i == 2 || i == 4 || i == 5 ? 1.0 : -1.0, half_ = max(u_wide * 0.5 + 0.75, u_glow);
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
uniform vec3 u_color[4];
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
