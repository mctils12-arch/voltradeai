// shader - the clouds' three passes (GLSL ES 3.00) as plain strings, so a test
// or a script can compile them without the page.
//
// One full-screen triangle; every pixel walks its line of sight through the
// lowest 19 km of air and adds up light and shade. Heights are true: nothing is
// stretched. WHERE cloud is, its top and how dense it is come from the pictures
// (satellites.ts), rain from the radar block (radar.ts). The billows (u_noise)
// only move cloud around inside one dot of the data: they thin one place as much
// as they thicken the next. The panel says so.
//
// A layer of cloud can be thinner than a step, so a step takes the share of
// itself that lies inside the layer instead of asking at one point: a sheet of
// 300 m is as dense from orbit as from below, in however few steps.

import { GRAIN } from "../beltCloud/beltShader.ts";
import { TAU_MAX, TOP_KM } from "./column.ts";
import { EARTH_KM } from "./geo.ts";
import { ECHO, VOLUME } from "./radar.ts";
import { PLAIN_LOOK, type RainLook } from "./rainLook.ts";

/** no cloud is walked above this, km */
export const SHELL_KM = 18.5;
/** the most a cloud may hide of what is behind it: map layers stay readable through a storm */
export const COVER = 0.84;

export const CLOUD_VERT = `#version 300 es
out vec2 v_ndc;
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  v_ndc = p;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const RAY = `
uniform vec3 u_at;      // globe: the camera's direction from the Earth's middle; flat: mercator x, y
uniform float u_height; // camera, km above the sea
uniform vec3 u_fwd;     // line of sight = fwd + ndc.x * right + ndc.y * up
uniform vec3 u_right;
uniform vec3 u_up;
uniform float u_scale;  // flat: km per mercator unit at the camera
const float R = ${EARTH_KM.toFixed(4)};
const float PI = 3.14159265358979;
#ifdef FLAT
// direction from the Earth's middle and height, at t km along the ray
vec4 place(vec3 rd, float t) {
  vec2 m = u_at.xy + rd.xy * (t / u_scale);
  float a = PI * (1.0 - 2.0 * m.y), c = 1.0 / cosh(clamp(a, -8.0, 8.0)), lon = (m.x * 2.0 - 1.0) * PI;
  return vec4(c * cos(lon), c * sin(lon), tanh(clamp(a, -8.0, 8.0)), (u_height + rd.z * t) * (2.0 * PI * R * c) / u_scale);
}
#else
vec4 place(vec3 rd, float t) {
  // the height is worked out from differences: from 6,371 km minus 6,371 km nothing would be left of it
  vec3 p = u_at * (R + u_height) + rd * t;
  float r = length(p), c = u_height * (2.0 * R + u_height) + t * (2.0 * (R + u_height) * dot(u_at, rd) + t);
  return vec4(p / r, c / (r + R));
}
#endif
// where the ray is between the sea and height top: enter, leave (leave < enter: never)
vec2 between(vec3 rd, float top) {
#ifdef FLAT
  float k = u_height, dz = rd.z;
  if (abs(dz) < 1e-5) return k < top && k >= 0.0 ? vec2(0.0, 900.0) : vec2(1.0, 0.0);
  float a = (0.0 - k) / dz, b = (top - k) / dz;
  return vec2(max(0.0, min(a, b)), min(max(a, b), max(900.0, k * 4.0)));
#else
  float b = (R + u_height) * dot(u_at, rd), c0 = u_height * (2.0 * R + u_height), c1 = (u_height - top) * (2.0 * R + u_height + top);
  float d1 = b * b - c1;
  if (d1 < 0.0) return vec2(1.0, 0.0);
  float s1 = sqrt(d1), far = -b + s1, near = -b - s1, d0 = b * b - c0;
  if (far < 0.0) return vec2(1.0, 0.0);
  if (d0 > 0.0 && b < 0.0) far = min(far, max(0.0, c0 / (-b + sqrt(d0)))); // stops at the sea
  return vec2(max(near, 0.0), far);
#endif
}
`;

export const CLOUD_FRAG = (flat: boolean, look: RainLook = PLAIN_LOOK): string => `#version 300 es
${flat ? "#define FLAT" : ""}
precision highp float;
precision highp sampler3D;
precision highp samplerCube;
in vec2 v_ndc;
layout(location = 0) out vec4 o_color; // light, and how much of what's behind is hidden
layout(location = 1) out vec4 o_far;   // how far off the cloud stands, for sliding and hills
${RAY}
uniform vec3 u_sun;       // geographic, unit
uniform vec3 u_sunRay;    // the same in the rays' own axes
uniform int u_steps;
uniform bool u_quick;     // the view moves: what only shows at rest is left out
uniform float u_grain;    // how much of a step one sample answers for: a view at rest is walked many times, its samples lie closer
uniform float u_pixel;    // how wide a small pixel is per km of distance
uniform float u_nearKm;   // cloud nearer than this is thinned: no view is ever plain fog
uniform float u_seed;
uniform float u_dense;    // seen from close by, a cloud is as solid as from below: more than its thinness from space says
uniform float u_rim;      // how much darker cloud is at the Earth's edge
uniform float u_reach;    // the horizon, km: cloud there melts into the air
uniform samplerCube u_world; // top, density, base, low cloud underneath
uniform float u_taller;     // how much taller than life the map draws its hills, less one
uniform float u_rough;      // halves the world's picture is still short of its full size
uniform samplerCube u_low;   // where low cloud starts, the ground, the freezing height, the peaks around
uniform sampler2D u_close;   // the same as u_world, 2 km dots
uniform sampler2D u_sure;    // how sure a base is there
uniform sampler3D u_rain;    // radar echo over a wide square
uniform sampler3D u_rainNear;// and over a close one
uniform sampler3D u_noise;
uniform float u_clouds;  // 0..1: how much of the clouds is wanted, and of the rain; 0 leaves that part out
uniform float u_wet;
uniform float u_classic; // 1: the rain wears the weather radar's own colours
uniform samplerCube u_radarWorld; // echo from anywhere in the world: strength, and how high it reaches
uniform sampler2D u_radarClose;   // the same over a square of its own, 2 km dots
uniform float u_radarOn;          // 1 when there is any, 2 when the close one is there too
struct Square { vec3 c; vec3 e; vec3 n; vec2 per; float on; };
uniform Square u_closeAt, u_rainAt, u_rainNearAt, u_radarAt;

vec3 onSquare(Square s, vec3 d) { // u, v, and how much it counts here
  float z = dot(d, s.c);
  if (s.on <= 0.0 || z < 0.2) return vec3(0.0);
  vec2 q = vec2(dot(d, s.e), dot(d, s.n)) / z * s.per, a = abs(q);
  return vec3(q * 0.5 + 0.5, s.on * (1.0 - smoothstep(0.86, 0.985, max(a.x, a.y))));
}
const float TOP = ${TOP_KM.toFixed(3)}, TAU = ${TAU_MAX.toFixed(1)};

// the column over a spot: top, density, base (km), low cloud underneath
float inClose(vec3 sq, float ragged);
vec4 column(vec3 d, float blur, float ragged) {
  vec4 w = textureLod(u_world, d, max(0.0, blur - u_rough));
  vec3 q = onSquare(u_closeAt, d);
  float k = inClose(q, ragged);
  if (k > 0.0) w = mix(w, textureLod(u_close, q.xy, blur), k);
  return w * vec4(TOP, TAU, TOP, 1.0);
}
${look.color}
${look.dense}
${look.shape}
float beyond(vec3 d, float h, float dots) { // where the 3D radar of the United States does not look
  if (u_radarOn < 0.5) return 0.0;
  vec2 v = textureLod(u_radarWorld, d, max(0.0, dots - 1.0)).rg;
  if (u_radarOn > 1.5) { vec3 q = onSquare(u_radarAt, d); if (q.z > 0.0) v = mix(v, textureLod(u_radarClose, q.xy, 0.0).rg, q.z); }
  return shaped(v.r * ${(255 / ECHO.scale).toFixed(2)}, v.g * TOP, h);
}
float echo(vec3 d, float h, float dots) {
  if (u_wet <= 0.0) return 0.0;
  float z = (h - ${VOLUME.z0.toFixed(2)}) / ${(VOLUME.dz * VOLUME.nz).toFixed(2)} + ${(0.5 / VOLUME.nz).toFixed(5)};
  float far_ = beyond(d, h, dots);
  if (z > 1.0) return far_;
  z = max(z, ${(0.5 / VOLUME.nz).toFixed(5)});
  vec3 q = onSquare(u_rainNearAt, d);
  float v = 0.0;
  if (q.z < 1.0) { vec3 p = onSquare(u_rainAt, d); if (p.z > 0.0) v = p.z * textureLod(u_rain, vec3(p.xy, z), 0.0).r; }
  if (q.z > 0.0) v = mix(v, textureLod(u_rainNear, vec3(q.xy, z), 0.0).r, q.z);
  return max(v * ${(255 / ECHO.scale).toFixed(2)}, far_); // dBZ
}
// rain by strength: deep blue, sea green, gold, ember, violet. One hue a step, no traffic lights.
vec3 rainColor(float dbz) {
  vec3 c = mix(vec3(0.16, 0.42, 0.86), vec3(0.10, 0.80, 0.90), smoothstep(8.0, 24.0, dbz));
  c = mix(c, vec3(0.98, 0.72, 0.22), smoothstep(26.0, 40.0, dbz));
  c = mix(c, vec3(1.00, 0.27, 0.10), smoothstep(40.0, 51.0, dbz));
  return mix(c, vec3(0.86, 0.20, 0.72), smoothstep(53.0, 63.0, dbz));
}
// the noise repeats; read along three unlike slants its pattern never lines up with itself or the map
const mat3 TURN = mat3(0.36, 0.48, -0.80, -0.80, 0.60, 0.00, 0.48, 0.64, 0.60);
const mat3 TURN2 = mat3(0.80, -0.36, 0.48, 0.00, 0.80, 0.60, -0.60, -0.48, 0.64);
// one block of noise over and over shows as rows and tiles. So it is read from a place that changes with where_, a slow
// hill of its own; between two places the two are mixed: near each other all is as it was, far off nothing comes back.
vec4 never(vec3 x, float where_) {
  float i = where_ * 11.0, k = floor(i), f = smoothstep(0.25, 0.75, i - k);
  vec3 a = fract(vec3(0.7549, 0.5698, 0.4301) * k), b = fract(vec3(0.7549, 0.5698, 0.4301) * (k + 1.0));
  return f <= 0.0 ? textureLod(u_noise, x + a, 0.0) : f >= 1.0 ? textureLod(u_noise, x + b, 0.0) : mix(textureLod(u_noise, x + a, 0.0), textureLod(u_noise, x + b, 0.0), f);
}
// how much the close-up counts: it fades out over its outer half, along a ragged line, so its edge is nowhere to be seen
float inClose(vec3 sq, float ragged) {
  vec2 a = abs(sq.xy * 2.0 - 1.0);
  return sq.z > 0.0 ? u_closeAt.on * (1.0 - smoothstep(0.50, 0.97, max(a.x, a.y) + (ragged - 0.5) * 0.5 * smoothstep(0.35, 0.6, max(a.x, a.y)))) : 0.0;
}
float share(float lo, float hi, float a, float b) { // how much of lo..hi lies in a..b
  return clamp((min(hi, b) - max(lo, a)) / max(hi - lo, 1e-4), 0.0, 1.0);
}

// Where the map draws hills taller than life, cloud as low as they are goes up with them, so a peak and the cloud on it
// stay together. Over flat land and 8 km above the peaks nothing is moved: there the planes stand at their true height too.
// From a height as drawn back to the real one; peaks: how high the hills around here reach.
float real(float h, float peaks) {
  float k = min(u_taller, 6.0 / max(peaks, 0.1)), g = k * peaks;
  return h <= peaks * (1.0 + k) ? h / (1.0 + k) : h >= peaks + 8.0 ? h : (h - g * (1.0 + peaks / 8.0)) / (1.0 - g / 8.0);
}

void main() {
  o_color = vec4(0.0); o_far = vec4(1.0);
  vec3 rd = normalize(u_fwd + v_ndc.x * u_right + v_ndc.y * u_up);
  vec2 span = between(rd, ${SHELL_KM.toFixed(1)});
  float len = span.y - span.x;
  if (len <= 0.0) return;
  // steps grow with distance: fine where you are, coarse at the horizon
  float n = float(u_steps), a = clamp(log(len / (0.25 * span.x + 3.0) + 1.0), 0.05, 6.0), ea = exp(a) - 1.0;
  float jitter = fract(${GRAIN} + u_seed);
  vec3 sum = vec3(0.0);
  float clear = 1.0, far = 0.0, weight = 0.0;
  float ahead = dot(rd, u_sunRay); // light thrown on: brightest toward the sun (silver edges), a little back at it
  float glow = 0.75 + 0.55 * pow(0.5 + 0.5 * ahead, 6.0) + 0.18 * pow(0.5 - 0.5 * ahead, 3.0);
  float t0 = span.x;
  vec4 here = place(rd, t0);
  for (int i = 0; i < u_steps; i++) {
    float t1 = span.x + len * (exp(a * (float(i) + 1.0) / n) - 1.0) / ea, ds = t1 - t0, t = t0 + ds * jitter;
    vec4 next = place(rd, t1), p = place(rd, t);
    vec3 d = p.xyz; vec4 e = textureLod(u_low, d, 0.0) * TOP; // low cloud's start, ground, freezing height, the peaks around
    float high = p.w; p.w = real(high, e.a);
    float lo = real(min(here.w, next.w), e.a) - 0.03, hi = real(max(here.w, next.w), e.a) + 0.03;
    float px = max(t * u_pixel, ds * u_grain); // what one sample stands for, km
    float dots = log2(max(1.0, px / 9.0));
    vec4 c = u_clouds > 0.0 ? column(d, dots + 1.0, 0.5) : vec4(0.0);
    // rain first: it hangs under the cloud as well as in it
    float dbz = p.w < 17.0 ? echo(d, clamp(p.w, lo, hi), dots) : 0.0;
        // only where there can be something: over the top, under the base and beside it nothing more is read
    if ((c.y > 0.01 && lo < c.x + 1.6 && hi > c.z - 2.0) || dbz > 9.0 || (c.a > 0.02 && lo < e.x + 1.0 && hi > e.x - 0.1)) {
      float core2 = c.y > 0.01 && p.w < 17.0 && u_height > 5.0 ? smoothstep(5.0, 16.0, u_height) * smoothstep(14.0, 32.0, echo(d, 2.6, dots)) : 0.0; // cloud over rain is thinned, so the rain shows through it
      vec3 q = d * (R + high), q1 = TURN * q, q2 = q1.yzx * vec3(1.0, 0.94, 1.07);
      // the billows: big ones about 9 km across, small ones 2; gone where a pixel is wider than they are
      vec3 sq = onSquare(u_closeAt, d);
      vec4 slow = textureLod(u_noise, q2 * 0.0037, 0.0); // hills some 70 to 270 km across: where the noise is read, and where the close-up ends
      float fine = inClose(sq, slow.a), big = 1.0 - smoothstep(mix(0.6, 0.45, fine), mix(2.0, 1.5, fine), px), small = 1.0 - smoothstep(0.35, 1.8, px), tiny = 1.0 - smoothstep(0.06, 0.4, px);
      vec4 n0 = big > 0.0 ? textureLod(u_noise, q2.zxy * 0.0131, 0.0) : vec4(0.5); // bends the pattern, so it is never seen to repeat
      vec4 n1 = big > 0.0 ? never(q1 * 0.043 + (n0.gba - 0.5) * 0.9, slow.g) : vec4(0.5), n2 = small > 0.0 ? textureLod(u_noise, TURN2 * q * 0.171 + n1.gba * 1.1, 0.0) : vec4(0.5);
      vec4 n3 = tiny > 0.0 && !u_quick ? textureLod(u_noise, q1.zxy * 0.83 + n2.bga * 0.4, 0.0) : vec4(0.5);
      float puff = 0.5 + ((n1.r - 0.5) * 1.1 + (n0.r - 0.5) * 0.6) * big + (n2.r - 0.5) * 0.75 * small + (n3.r - 0.5) * 0.4 * tiny;
      // the column is read a little to the side, by a different way at every height: the wall of a storm bulges, it isn't cut with a knife
      float bulge = (0.8 + 2.0 * smoothstep(2.5, 8.0, c.x - c.z)) * max(big, 0.0);
      // outside the close-up a dot is 13 km wide: its edges are as ragged as inside, never more than half a dot off
      vec3 away = ((n1.gba - 0.5) * 2.0 + (n2.gba - 0.5) * 0.8 * small) * bulge + ((n0.gba - 0.5) * 16.0 + (n1.gba - 0.5) * 9.0 * big) * (1.0 - fine) * (1.0 - smoothstep(6.0, 14.0, px));
      if (u_clouds > 0.0) c = column(normalize(q + away - d * dot(away, d)), dots, slow.a);
      float thick = max(c.x - c.z, 0.25), heap = smoothstep(2.0, 6.5, thick) * smoothstep(0.5, 2.0, c.y); // a tower, not a sheet
      float ice = smoothstep(4.2, 7.5, c.z) * (1.0 - heap); // thin and high: streaks along the wind, not lumps
      if (ice > 0.0 && big > 0.0) { // streaks: long one way, short across, the way turning slowly from place to place
        vec3 east = normalize(vec3(-d.y, d.x, 1e-4)), north = cross(d, east); float way = (slow.b - 0.5) * 5.0, cw = cos(way), sw = sin(way);
        vec3 s = vec3(dot(q, east * cw + north * sw) * 0.021, dot(q, north * cw - east * sw) * 0.10, p.w * 0.12) + (n0.gbr - 0.5) * 0.8; puff = mix(puff, 0.5 + (never(s, slow.g).g - 0.5) * 1.5 * big + (n2.g - 0.5) * 0.5 * small, ice * 0.8); }
      float lift = (puff - 0.5) * 2.0;
      float top = c.x + lift * mix(0.35, 1.5, heap) * (1.0 - 0.6 * ice);
      float sure = fine > 0.0 ? fine * textureLod(u_sure, sq.xy, 0.0).r : 0.0;
      // a base an airport measured is flat and sharp; an estimated one is soft and uneven
      float soft = mix(0.42, 0.05, sure), base = c.z + (n2.g - 0.5) * mix(0.55, 0.08, sure) * small;
      float in1 = share(lo, hi, base - soft, max(top, base + 0.15));
      if (in1 > 0.0) { float edge = mix(1.0, smoothstep(-soft, soft + 0.02, p.w - base), clamp(0.6 / max(hi - lo, 0.01), 0.0, 1.0)); in1 *= mix(1.0, edge, 0.85); }
      // thin places open up, dense ones stay whole; on average nothing is added
      float open = 1.0 - smoothstep(0.25, 2.2, c.y), cut = mix(0.18, 0.62, open);
      float wisp = mix(1.0, smoothstep(cut - 0.22, cut + 0.30, puff) / mix(0.92, 0.42, open), max(big, small));
      float cloud = c.y / thick * in1 * wisp * u_dense;
      // tops of towers are denser than their middles look from outside
      float up = clamp((p.w - base) / thick, 0.0, 1.0);
      cloud *= mix(1.0, 0.75 + 0.5 * up, heap) * (1.0 - 0.9 * core2);
      // low cloud the satellites can't see, from the model: always soft
      float under = c.a > 0.02 ? c.a * 0.9 * share(lo, hi, e.x, e.x + 0.7) * smoothstep(0.42, 0.68, puff) * 2.0 : 0.0;
      float wet = dbz > 9.0 ? smoothstep(9.0, 48.0, dbz) : 0.0, streak = 1.0;
      if (wet > 0.0 && small > 0.0 && p.w < base) streak = mix(1.0, 0.45 + 1.1 * textureLod(u_noise, vec3(q.xy * 0.45, q.z * 0.45) + n1.rgb * 0.1, 0.0).b, small);
      cloud *= u_clouds; under *= u_clouds;
      float fall = (u_classic > 0.5 ? (wet > 0.0 ? classicDense(dbz) : 0.0) : wet * (0.08 + 0.75 * wet)) * streak * (0.6 + 0.8 * puff) * u_wet;
      float near = smoothstep(0.0, 1.0, t / u_nearKm);
      float sig = (cloud + under + fall) * near * (1.0 - smoothstep(mix(0.7, 0.3, smoothstep(8.0, 60.0, u_height)), mix(1.25, 0.95, smoothstep(8.0, 60.0, u_height)), t / u_reach));
      if (sig > 1e-4) {
        float mu = dot(d, u_sun), day = smoothstep(-0.12, 0.10, mu), low = 1.0 - smoothstep(0.02, 0.38, mu);
        // the way to the sun: through the rest of this cloud, and past the taller ones beside it
        float slope = 0.45 + 0.55 * max(mu, 0.0), over = max(0.0, top - p.w) * (c.y / thick) / slope * 0.9;
        vec3 flat_ = u_sun - d * mu;
        if (day > 0.0 && u_clouds > 0.0) {
          float reachKm = clamp(px * 2.0, 3.5, 60.0), rise = mu / max(length(flat_), 0.05);
          vec3 s = flat_ / max(length(flat_), 0.05);
          vec4 c1 = column(normalize(q + s * reachKm), dots, slow.a);
          over += max(0.0, min(c1.x - max(p.w, c1.z), 3.0) - reachKm * rise) * c1.y / max(c1.x - c1.z, 0.25) * 0.9;
          if (!u_quick) { vec4 c2 = column(normalize(q + s * reachKm * 3.0), dots + 0.5, slow.a); over += max(0.0, min(c2.x - max(p.w, c2.z), 5.0) - reachKm * 3.0 * rise) * c2.y / max(c2.x - c2.z, 0.25) * 0.6; }
        }
        over *= 1.0 + 0.35 * (u_dense - 1.0); // as solid as it is drawn
        over -= (puff - 0.5) * 2.4 * max(big, small); // the side of a billow that is turned out
        float sunlit = 0.50 * exp(-max(over, 0.0) * 1.25) + 0.50 * exp(-max(over, 0.0) * 0.20); // the second: light that has bounced about inside
        vec3 sun = mix(vec3(1.00, 0.985, 0.955), vec3(1.02, 0.56, 0.32), low * low);
        float sky = 0.35 + 0.65 * smoothstep(0.0, 1.0, up);
        sun *= mix(vec3(1.0), vec3(0.88, 0.95, 1.04), ice); // ice is cooler than water
        vec3 dark = mix(vec3(0.20, 0.27, 0.40), vec3(0.42, 0.53, 0.72), sky) * mix(vec3(1.0), vec3(0.95, 0.72, 0.68), low * low);
        vec3 col = mix(dark, sun, clamp(sunlit * glow * 1.12, 0.0, 1.04)) * day + mix(vec3(0.27, 0.32, 0.46), vec3(0.50, 0.57, 0.74), sky * exp(-max(over, 0.0) * 0.5)) * (1.0 - day);
        // rain glows through the cloud it falls in, by day and by night
        float wetShare = fall / max(cloud + under + fall, 1e-5);
        float core = clamp(wetShare * 1.3 + wet * 0.5, 0.0, 0.94) * step(9.0, dbz);
        vec3 drop_ = mix(vec3(0.34, 0.41, 0.52), u_classic > 0.5 ? classicColor(dbz) : rainColor(dbz), u_classic > 0.5 ? 1.0 : mix(1.0, 0.15 + 0.30 * smoothstep(8.0, 45.0, t), smoothstep(14.0, 6.0, u_height))); // a shaft right in front of you is grey, not a chart
        col = mix(col, drop_ * (0.62 + 0.34 * day * sunlit + 0.26 * wet), core);
        // far off, air stands between
        float haze = (1.0 - exp(-t / mix(130.0, 420.0, smoothstep(6.0, 40.0, u_height)))) * (1.0 - smoothstep(20.0, 160.0, u_height));
        col = mix(col, mix(vec3(0.24, 0.29, 0.42), vec3(0.62, 0.72, 0.86), day), haze * mix(0.85, 0.7, smoothstep(6.0, 40.0, u_height)));
        // the map lays its own bright air over the Earth's edge: cloud there leaves room for it
        col *= 1.0 - u_rim * smoothstep(0.55, 1.0, 1.0 - abs(dot(d, rd)));
        float aStep = 1.0 - exp(-sig * ds);
        sum += clear * aStep * col;
        far += clear * aStep * t; weight += clear * aStep;
        clear *= 1.0 - aStep;
        if (clear < 0.02) break;
      }
    }
    t0 = t1; here = next;
  }
  // a little more contrast than a plain sum: veils stay veils, thick cloud is cloud
  float seen = 1.0 - clear, hidden = mix(seen, seen * seen * (3.0 - 2.0 * seen), 0.65);
  o_color = vec4(sum * (hidden / max(seen, 1e-4)), hidden);
  // in two bytes: one alone is 5% of the distance, and low cloud would be cut up by the ground right behind it
  // where there is nothing it is the ground's own distance: slid under a moving camera, clear sky then goes along with the cloud beside it
  float f = clamp(log2((far + 0.02 * span.y) / (weight + 0.02) * 16.0 + 1.0) / 20.0, 0.0, 1.0) * 255.0;
  o_far = vec4(floor(f) / 255.0, fract(f), 0.0, 1.0);
}`;

/** Second pass, still small: the walk's grain out. */
export const SMOOTH = `#version 300 es
precision highp float;
in vec2 v_ndc;
layout(location = 0) out vec4 o_color;
layout(location = 1) out vec4 o_far;
uniform vec2 u_part;
uniform float u_tight; // one of several walks: their mean takes the grain out, this only softens
uniform sampler2D u_colorIn, u_farIn;
void main() {
  vec2 px = 1.0 / vec2(textureSize(u_colorIn, 0)), uv = min((v_ndc * 0.5 + 0.5) * u_part, u_part - 1.5 * px);
  vec4 c = vec4(0.0); float f = 0.0, w = 0.0, all = 0.0;
  for (int i = 0; i < 9; i++) {
    vec2 o = vec2(float(i % 3 - 1), float(i / 3 - 1)); float k = (i % 2 == 0 ? (i == 4 ? 4.0 + 12.0 * u_tight : 1.0) : 2.0); all += k;
    vec2 q = min(max(uv + o * px, vec2(0.0)), u_part - 0.5 * px);
    vec4 s = texture(u_colorIn, q); c += s * k; vec2 e = texture(u_farIn, q).rg; float near = (s.a + 0.004) * k; f += (e.r + e.g / 255.0) * near; w += near;
  }
  o_color = c / all; o_far = vec4(f / w, 0.0, 0.0, 1.0);
}`;

/**
 * The air behind everything, laid only where the map has drawn nothing: low
 * down the map leaves a dark strip between the last of its ground and its sky
 * (it draws its sky from a line that its ground does not quite reach), and from
 * higher up there is no air at all beyond the Earth's edge, only black.
 */
export const AIR = (flat: boolean): string => `#version 300 es
${flat ? "#define FLAT" : ""}
precision highp float;
in vec2 v_ndc;
out vec4 o;
uniform vec3 u_at, u_fwd, u_right, u_up, u_sunRay;
uniform vec3 u_horizon; // the colour of the map's own sky where it meets the ground
uniform float u_height, u_alpha;
uniform float u_low;    // 0 on the globe, 1 as it turns into the flat map: from there on the map has a sky of its own to go on from
uniform bool u_haze;    // the thin air over the farthest ground, which takes the hard edge off its last tiles
const float R = ${EARTH_KM.toFixed(4)};
void main() {
  vec3 rd = normalize(u_fwd + v_ndc.x * u_right + v_ndc.y * u_up);
#ifdef FLAT
  float rise = rd.z, over = 0.0, low = 1.0;
  vec3 col = u_horizon;
#else
  float low = u_low;
  float rise = dot(u_at, rd), over = (1.0 - low) * (rise < 0.0 ? (R + u_height) * sqrt(max(0.0, 1.0 - rise * rise)) - R : u_height); // how high above the sea this look passes
  vec3 col = mix(mix(vec3(0.05, 0.07, 0.13), vec3(0.50, 0.59, 0.70), smoothstep(-0.15, 0.12, dot(u_at, u_sunRay))), u_horizon, low);
#endif
  if (u_haze) { float d = max(-rise, 0.004), h = 0.8 * (1.0 - exp(-u_height / d / 70.0)) * (1.0 - smoothstep(0.02, 0.06, d)) * step(rise, -0.013) * low * u_alpha; o = vec4(col * h, h); return; }
  // low down by day the sky is blue all the way up, not black a hand's width above the ground; from 40 km it is black
  float day = smoothstep(-0.10, 0.10, dot(${flat ? "vec3(0.0, 0.0, 1.0)" : "u_at"}, u_sunRay)), deep = (1.0 - smoothstep(9.0, 40.0, u_height)) * day, up = max(rise, 0.0);
  col = mix(col, vec3(0.16, 0.31, 0.58) * (1.0 - 0.45 * smoothstep(3.0, 14.0, u_height)), deep * (1.0 - exp(-up * 5.0)));
  float a = exp(-max(over, 0.0) / mix(5.5, 60.0, deep) - up * mix(12.0, 0.9, deep)) * (1.0 - smoothstep(60.0, 240.0, u_height)) * u_alpha;
  o = vec4(col * a, a);
}`;

/** Third pass, at the screen's own sharpness: the clouds slid under this frame's camera, over the map, behind its hills. */
export const JOIN = (flat: boolean): string => `#version 300 es
${flat ? "#define FLAT" : ""}
precision highp float;
in vec2 v_ndc;
out vec4 o;
uniform vec3 u_fwd, u_right, u_up;
uniform vec3 u_moved;  // this camera less the one the clouds were walked from, km, in the rays' axes
uniform vec3 u_fwd0, u_right0, u_up0; // that camera's; right and up over their length squared
uniform vec3 u_deep0;
uniform vec2 u_part;
uniform vec3 u_top;     // straight up, globe
uniform float u_lowDown; // 0 from 40 km up, 1 below 12
uniform vec2 u_edge;     // how far below level the horizon lies (sine), and how much that matters: 0 from far out
uniform float u_alpha;
uniform vec4 u_z, u_w; // clip z and w along a ray
uniform float u_hills; // the end of the hills' own range of depths; 0 = no hills
uniform sampler2D u_colorIn, u_farIn;
void main() {
  vec3 rd = normalize(u_fwd + v_ndc.x * u_right + v_ndc.y * u_up);
  vec2 px = 1.0 / vec2(textureSize(u_colorIn, 0)), uv = min((v_ndc * 0.5 + 0.5) * u_part, u_part - px);
  float km = 0.0;
  for (int i = 0; i < 3; i++) {
    km = (exp2(textureLod(u_farIn, uv, 0.0).r * 20.0) - 1.0) / 16.0;
    vec3 v = u_moved + rd * km, off = v / max(dot(v, u_deep0), 1e-5) - u_fwd0;
    uv = min(clamp(vec2(dot(off, u_right0), dot(off, u_up0)) * 0.5 + 0.5, 0.0, 1.0) * u_part, u_part - px);
  }
  vec4 c = textureLod(u_colorIn, uv, 0.0);
  if (c.a < 0.003) discard;
  // low down the ground stays readable through whatever you are in; the sky may be full of cloud, and a sea of cloud further off is one
  float lift = ${flat ? "rd.z" : "dot(rd, u_top)"}, cover = mix(${COVER.toFixed(2)}, max(mix(0.62, 0.90, smoothstep(-0.12, 0.0, lift)), mix(0.62, 0.95, smoothstep(5.0, 16.0, km))), u_lowDown);
  // toward the horizon and past it there is no ground left to read: seen through the cloud its edge would only be a hard line
  cover = mix(cover, 0.985, u_edge.y * smoothstep(-u_edge.x - 0.12, -u_edge.x - 0.01, lift));
  o = c * (cover * u_alpha);
  gl_FragDepth = 0.0;
  if (u_hills > 0.0) { vec3 v = rd * km * 0.985; float w = u_w.x + dot(u_w.yzw, v), z = u_z.x + dot(u_z.yzw, v); gl_FragDepth = clamp(z / max(w, 1e-6) * 0.5 + 0.5, 0.0, 1.0) * u_hills; }
}`;
