// auroraGlowShader - the northern and southern lights as light (GLSL ES 3.00),
// kept as plain strings so a test or a script can compile them without the page.
//
// Made the way the space radiation cloud is (lib/beltCloud/beltShader.ts): every
// pixel walks its line of sight and adds up a glowing gas. The gas here is one
// thin shell, 100 to 300 km up, so only the piece of the line inside the shell
// is walked, and lines that pass no lights stop at once.
//
// WHERE the lights are and how strong comes from NOAA's forecast alone. It
// arrives as squares of 2 degrees; CHART_FRAG lays them out once per forecast
// as a smooth picture around each pole. The smoothing hands light to the next
// square and takes none away: the sum stays the same (a test holds it to that).
// The CURTAINS (the chart's other two channels) are decoration: divided by
// their own mean over some 260 km, so no region gets brighter or fainter
// by them. The legend says so.
//
// The chart is seen from the Earth's middle, one disc a hemisphere, so a lookup
// takes no arc tangent and there is no seam and no pinch at the pole.

import { GRAIN } from "../beltCloud/beltShader.ts";
import { AURORA_CEIL_KM, AURORA_FLOOR_KM, EARTH_KM, GLOW } from "./auroraShellModel.ts";

/** the most a curtain is brighter than its surroundings; what the chart's byte 255 stands for */
export const CURTAIN_MAX = 4;
/** a dot over the mean around it comes to this on average, because a bright dot lifts its own mean (measured with
 *  the real shaders, research/experiments.md): taken out, so that the curtains add and take nothing */
export const CURTAIN_MEAN = 0.887;
/** how much of the light the curtains may move about (0 = perfectly smooth) */
export const CURTAIN = 0.8;
/** the most the lights may cover of what is behind them; the rest is light added on top */
export const AURORA_COVER = 0.7;

const f = (v: number, n = 3): string => v.toFixed(n);

export const GLOW_VERT = `#version 300 es
out vec2 v_ndc;
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  v_ndc = p;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const CHART_DIR = `
in vec2 v_ndc;
uniform float u_span; // the disc's rim, tan(half its angle from the pole)
vec3 onChart(float hemi) { // the direction a dot of the disc stands for
  vec2 q = v_ndc * u_span;
  float r2 = dot(q, q);
  return vec3(2.0 * q, hemi * (1.0 - r2)) / (1.0 + r2);
}`;

/** The curtains, before their mean is taken out: r north, g south. Folds along the magnetic latitude, with finer rays in them. */
export const CURTAIN_FRAG = `#version 300 es
precision highp float;
precision highp int; // without it whole numbers have 16 bits in a fragment shader, and the hash is 0 everywhere
${CHART_DIR}
uniform mat3 u_mag; // geographic to magnetic axes
out vec4 o;
float hash(ivec3 p) {
  uint n = uint(p.x + 4096) * 1597334673u ^ uint(p.y + 4096) * 3812015801u ^ uint(p.z + 4096) * 2798796415u;
  n = (n ^ (n >> 15u)) * 2246822519u;
  n = (n ^ (n >> 13u)) * 3266489917u;
  n = n ^ (n >> 16u);
  return float(n & 0xffffffu) / 16777215.0;
}
float noise(vec3 p) {
  vec3 i = floor(p), t = p - i;
  t = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
  ivec3 c = ivec3(i);
  vec4 a = vec4(hash(c), hash(c + ivec3(1, 0, 0)), hash(c + ivec3(0, 1, 0)), hash(c + ivec3(1, 1, 0)));
  c.z += 1;
  vec4 b = vec4(hash(c), hash(c + ivec3(1, 0, 0)), hash(c + ivec3(0, 1, 0)), hash(c + ivec3(1, 1, 0)));
  a = mix(a, b, t.z);
  a.xy = mix(a.xz, a.yw, t.x);
  return mix(a.x, a.y, t.y);
}
float curtain(vec3 d) {
  vec3 m = u_mag * d;
  float away = acos(clamp(abs(m.z), 0.0, 1.0)); // from the magnetic pole
  vec2 round_ = m.xy / max(length(m.xy), 1e-3);
  float side = m.z < 0.0 ? 37.0 : 0.0;
  // slow bends first, then smaller ones: a curtain wanders and folds back on itself
  vec3 q = d * 4.2 + side;
  vec3 bend = vec3(noise(q), noise(q + 17.3), noise(q + 41.9)) - 0.5;
  vec3 q2 = d * 11.0 + bend * 2.0 + side;
  float fold = noise(q2) - 0.5, fold2 = noise(q2 * 2.7 + 9.1) - 0.5, puff = noise(q2 * 1.6 + 31.0);
  float across = away * 21.0 + bend.x * 4.6 + fold * 1.5 + fold2 * 0.35;
  // sheets run along the oval: fast across it, slow around it; each has a sharp side and a soft one
  float n1 = noise(vec3(round_ * 1.6 + bend.yz * 0.9, across));
  float n2 = noise(vec3(round_ * 3.0 - bend.zy * 1.2, across * 1.9 + 5.7));
  float s1 = 1.0 - abs(2.0 * n1 - 1.0), s2 = 1.0 - abs(2.0 * n2 - 1.0);
  float sheet = 0.55 * pow(s1, 3.0) + 0.45 * pow(s1, 9.0), thin = 0.6 * pow(s2, 4.0) + 0.4 * pow(s2, 12.0);
  // rays: short streaks that stand side by side along a sheet
  float ray = noise(vec3(round_ * 60.0 * max(away, 0.08), across * 0.5)), ray2 = noise(vec3(round_ * 150.0 * max(away, 0.08), across * 0.6 + 3.0));
  float body = 0.05 + 0.22 * puff * puff + 0.95 * sheet * (0.5 + puff) + 0.5 * thin * (0.25 + sheet);
  return body * (0.5 + 0.6 * ray + 0.4 * ray2);
}
void main() { o = vec4(curtain(onChart(1.0)), curtain(onChart(-1.0)), 0.0, 1.0) * vec4(0.4, 0.4, 0.0, 1.0); }`;

/** The chart itself: r the forecast north, g south, b the curtains north, a south. */
export const CHART_FRAG = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
${CHART_DIR}
uniform sampler2D u_cells;    // the forecast's squares, west to east from 180 W, south to north; 1 = 100%
uniform sampler2D u_curtains; // with its smaller copies
uniform float u_wide;         // which of those copies is a few hundred km a dot
out vec4 o;
float cell(ivec2 at, ivec2 n) {
  if (at.y < 0 || at.y >= n.y) { at.y = at.y < 0 ? -1 - at.y : 2 * n.y - 1 - at.y; at.x += n.x / 2; } // over the pole and down the other side
  at.x = (at.x + 2 * n.x) % n.x; // never of a negative number: GLSL leaves that open
  return texelFetch(u_cells, at, 0).r;
}
vec4 near4(float t) { // the cubic spline's four weights: they add up to 1 everywhere
  float s = 1.0 - t, t2 = t * t, s2 = s * s;
  return vec4(s2 * s, 4.0 - 3.0 * t2 * (2.0 - t), 4.0 - 3.0 * s2 * (2.0 - s), t2 * t) / 6.0;
}
float forecast(vec3 d) {
  ivec2 n = textureSize(u_cells, 0);
  vec2 g = vec2((atan(d.y, d.x) / ${f(2 * Math.PI, 11)} + 0.5) * float(n.x), (asin(clamp(d.z, -1.0, 1.0)) / ${f(Math.PI, 11)} + 0.5) * float(n.y)) - 0.5;
  vec2 i = floor(g);
  vec4 wx = near4(g.x - i.x), wy = near4(g.y - i.y);
  float sum = 0.0;
  for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) sum += wx[x] * wy[y] * cell(ivec2(i) + ivec2(x - 1, y - 1), n);
  return sum;
}
void main() {
  vec2 uv = v_ndc * 0.5 + 0.5, c = textureLod(u_curtains, uv, 0.0).rg, mean = textureLod(u_curtains, uv, u_wide).rg;
  vec2 rel = c / max(mean, 0.02) / ${f(CURTAIN_MAX * CURTAIN_MEAN)};
  // nothing at the disc's rim: it lies beyond the farthest lights
  float rim = 1.0 - smoothstep(0.97, 1.0, length(v_ndc));
  o = vec4(vec2(forecast(onChart(1.0)), forecast(onChart(-1.0))) * rim, rel);
}`;

const RAY = `
uniform vec3 u_at;      // globe: the camera's direction from the Earth's middle; flat: mercator x, y
uniform float u_height; // camera, km above the sea
uniform vec3 u_fwd;     // line of sight = fwd + ndc.x * right + ndc.y * up
uniform vec3 u_right;
uniform vec3 u_up;
uniform float u_scale;  // flat: km per mercator unit at the camera
const float R = ${EARTH_KM.toFixed(4)}, FLOOR = ${f(AURORA_FLOOR_KM, 1)}, CEIL = ${f(AURORA_CEIL_KM, 1)}, PI = ${f(Math.PI, 14)};
`;

/**
 * The walk. Two pictures: the lights on this side of the Earth's middle, and
 * those beyond it, which show only past the Earth's edge. The last pass cuts
 * the Earth out of the second at full sharpness.
 */
export const GLOW_FRAG = (flat: boolean): string => `#version 300 es
${flat ? "#define FLAT" : ""}
precision highp float;
in vec2 v_ndc;
layout(location = 0) out vec4 o_front;
layout(location = 1) out vec4 o_back;
${RAY}
uniform sampler2D u_chart;
uniform float u_span;
uniform float u_steps;  // steps for a line straight through
uniform float u_pixel;  // how wide a small pixel is per km of distance

vec4 look(vec3 d, float wideKm) { // forecast, curtain
  vec2 uv = d.xy / (1.0 + abs(d.z)) / u_span;
  if (dot(uv, uv) > 1.0) return vec4(0.0);
  float dots = float(textureSize(u_chart, 0).x) / (4.0 * u_span * R); // chart dots per km
  // never quite the sharpest copy: a curtain one dot wide would show the dots as beads
  vec4 c = textureLod(u_chart, uv * 0.5 + 0.5, max(0.6, log2(max(1.0, wideKm * dots))));
  return d.z > 0.0 ? c.rbrb : c.gaga;
}
// adds up the light from ta to tb km along the ray
vec4 walk(vec3 rd, float ta, float tb, float jitter) {
  vec3 sum = vec3(0.0);
  float clear = 1.0, len = tb - ta;
  if (len <= 0.0) return vec4(0.0);
  float n = min(u_steps * 2.5, ceil(u_steps * (0.6 + 0.4 * len / (CEIL - FLOOR)))), ds = len / n;
  float across = sqrt(max(0.0, ds * ds - pow((CEIL - FLOOR) / n, 2.0))); // how far a step goes sideways
  for (float i = 0.0; i < n; i++) {
    float t = ta + (i + jitter) * ds;
#ifdef FLAT
    vec2 m = u_at.xy + rd.xy * (t / u_scale);
    if (m.y < 0.0 || m.y > 1.0) continue;
    float a = PI * (1.0 - 2.0 * m.y), c = 1.0 / cosh(a), lon = (m.x * 2.0 - 1.0) * PI;
    vec3 d = vec3(c * cos(lon), c * sin(lon), tanh(a));
    float true_ = 2.0 * PI * R * c / u_scale, h = (u_height + rd.z * t) * true_, km = ds * true_;
#else
    vec3 p = u_at * (R + u_height) + rd * t;
    float r = length(p), h = r - R, km = ds;
    vec3 d = p / r;
#endif
    vec4 s = look(d, max(t * u_pixel, across * 0.3));
    if (s.x < 0.004) continue;
    float chance = s.x, fold = mix(1.0, s.y * ${f(CURTAIN_MAX, 1)}, ${f(CURTAIN, 2)});
    // by height, as the real light is: green lowest and brightest, violet and rose above it, thinning upward
    float low = smoothstep(FLOOR, FLOOR + ${f(GLOW.riseKm, 1)}, h) * exp(-max(0.0, h - FLOOR - ${f(GLOW.riseKm, 1)}) / ${f(GLOW.greenKm, 1)});
    float high = exp(-pow((h - ${f(GLOW.roseAtKm, 1)}) / ${f(GLOW.roseKm, 1)}, 2.0)) * (${f(GLOW.rose0)} + ${f(GLOW.rose1)} * chance);
    float end = 1.0 - smoothstep(CEIL - 40.0, CEIL, h);
    low *= end; high *= end;
    float sig = ${f(GLOW.strength, 5)} * pow(chance, ${f(GLOW.power, 2)}) * smoothstep(0.0, ${f(GLOW.sill)}, chance) * fold * (low + high);
    float a_ = 1.0 - exp(-sig * km);
    vec3 green = mix(vec3(${GLOW.green0.map((v) => f(v)).join()}), vec3(${GLOW.green1.map((v) => f(v)).join()}), smoothstep(0.0, 0.75, chance * mix(1.0, fold, 0.5)));
    vec3 rose = mix(vec3(${GLOW.roseLow.map((v) => f(v)).join()}), vec3(${GLOW.roseTop.map((v) => f(v)).join()}), smoothstep(150.0, 265.0, h));
    sum += clear * a_ * (green * low + rose * high) / max(low + high, 1e-5);
    clear *= 1.0 - a_;
  }
  return vec4(sum, 1.0 - clear);
}
void main() {
  o_front = o_back = vec4(0.0);
  vec3 rd = normalize(u_fwd + v_ndc.x * u_right + v_ndc.y * u_up);
  float jitter = fract(${GRAIN});
#ifdef FLAT
  if (rd.z >= -1e-4 || u_height <= CEIL * 0.5) return;
  // the shell is higher in the map's own measure toward the poles: meet it there
  float ta = 0.0, tb = 0.0;
  for (int i = 0; i < 6; i++) {
    float ya = clamp(u_at.y + rd.y * ta / u_scale, 0.0, 1.0), yb = clamp(u_at.y + rd.y * tb / u_scale, 0.0, 1.0);
    ta = max(0.0, (u_height - CEIL * u_scale * cosh(PI * (1.0 - 2.0 * ya)) / (2.0 * PI * R)) / -rd.z);
    tb = max(0.0, (u_height - FLOOR * u_scale * cosh(PI * (1.0 - 2.0 * yb)) / (2.0 * PI * R)) / -rd.z);
  }
  o_front = walk(rd, ta, tb, jitter);
#else
  vec3 eye = u_at * (R + u_height);
  float mid = -dot(eye, rd);
  vec3 low = eye + mid * rd; // the line's lowest point
  float m2 = dot(low, low), top = (R + CEIL) * (R + CEIL) - m2;
  if (top <= 0.0) return;
  float outer = sqrt(top), inner = sqrt(max(0.0, (R + FLOOR) * (R + FLOOR) - m2));
  o_front = walk(rd, max(0.0, mid - outer), max(0.0, mid - inner), jitter);
  // the far side a little way in under the Earth's edge too: the picture is soft, the cut is not
  if (m2 > R * R * 0.97) o_back = walk(rd, max(0.0, mid + inner), max(0.0, mid + outer), jitter);
#endif
}`;

/** Second pass, still small: takes the walk's grain out. */
export const GLOW_SMOOTH = `#version 300 es
precision highp float;
in vec2 v_ndc;
layout(location = 0) out vec4 o_front;
layout(location = 1) out vec4 o_back;
uniform vec2 u_part; // the share of the small pictures in use this frame
uniform sampler2D u_frontIn;
uniform sampler2D u_backIn;
vec4 soft(sampler2D s, vec2 uv) { // sixteen dots in four reads
  vec2 px = 1.0 / vec2(textureSize(s, 0));
  vec4 c = vec4(0.0);
  for (int i = 0; i < 4; i++) c += texture(s, clamp(uv + (vec2(float(i & 1), float(i >> 1)) * 2.0 - 1.0) * px, 0.5 * px, u_part - 0.5 * px));
  return 0.25 * c;
}
void main() {
  vec2 uv = (v_ndc * 0.5 + 0.5) * u_part;
  o_front = soft(u_frontIn, uv);
  o_back = soft(u_backIn, uv);
}`;

/** Third pass, at the screen's own sharpness: over the map, the Earth cut out of the far lights. */
export const GLOW_JOIN = (flat: boolean): string => `#version 300 es
${flat ? "#define FLAT" : ""}
precision highp float;
in vec2 v_ndc;
out vec4 o;
${RAY}
uniform vec2 u_part;
uniform float u_alpha;
uniform sampler2D u_frontIn;
uniform sampler2D u_backIn;
void main() {
  vec2 px = 1.0 / vec2(textureSize(u_frontIn, 0)), uv = clamp((v_ndc * 0.5 + 0.5) * u_part, 0.5 * px, u_part - 0.5 * px);
  vec4 c = textureLod(u_frontIn, uv, 0.0);
#ifndef FLAT
  vec3 rd = normalize(u_fwd + v_ndc.x * u_right + v_ndc.y * u_up), eye = u_at * (R + u_height);
  float past = length(eye - dot(eye, rd) * rd) - R, w = max(fwidth(past), 1e-3), sky = smoothstep(-0.5 * w, 0.5 * w, past);
  if (sky > 0.0) c += textureLod(u_backIn, uv, 0.0) * ((1.0 - c.a) * sky);
#endif
  if (c.a < 0.002) discard;
  // half a step of grain: wide faint light would show the screen's 256 steps as rings
  c.rgb += (fract(${GRAIN}) - 0.5) / 255.0;
  o = vec4(max(c.rgb, 0.0), c.a * ${f(AURORA_COVER, 2)}) * u_alpha; // premultiplied: light over the map, partly covering it
}`;
