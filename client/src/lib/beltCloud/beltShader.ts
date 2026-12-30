// beltShader - the space radiation cloud's two shaders (GLSL ES 3.00), kept as
// plain strings so a test or a script can compile them without the page.
//
// One full-canvas triangle; every pixel walks its line of sight through the
// field (beltField.json, NASA AE-8/AP-8) around a tilted, off-centre magnetic
// dipole and adds up a glowing gas. The Earth stops the walk, so the cloud
// really goes behind the planet and in front of it.
//
// WHERE the gas is and how dense comes from the field times today's satellite
// counts (u_gain, u_gainP). The SMOKE in it (u_noise) only moves gas around: it
// thins one place by as much as it thickens the next, so on average every shell
// is as bright as the counts say. The panel says so.
//
// SEE-THROUGH: the cloud is light added over the map, hardly any cover (u_cover),
// so satellites, planes and the map's own layers stay readable under it.

export const BELT_STEPS = 44;
/** no gas shows farther out than this, Earth radii, even on the fullest day (a test holds it to the field) */
export const BELT_LIT_R = 7.9;
/** how much of the gas the smoke may move around (0 = perfectly smooth), and what the smoke noise averages (scripts and the test measure it) */
export const SMOKE = 0.9, SMOKE_MEAN = 0.47;
/** the most the cloud may cover of what is behind it; the rest is light added on top */
export const BELT_COVER = 0.22;

export const BELT_VERT = `#version 300 es
out vec2 v_ndc;
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  v_ndc = p;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

/** GLSL: even grain over the pixels, 0..53; its fract() spreads a walk's first step (the 3D clouds use it too) */
export const GRAIN = "52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))";

export const BELT_FRAG = `#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 v_ndc;
layout(location = 0) out vec4 o_front; // nearer than the Earth
layout(location = 1) out vec4 o_back;  // beyond it
uniform vec3 u_cam;    // camera, Earth radii from the magnetic centre, z = magnetic north
uniform vec3 u_fwd;    // line of sight = fwd + ndc.x * right + ndc.y * up
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_earth;  // the Earth's centre in the same frame
uniform float u_rMax;
uniform vec4 u_gain;   // today against the field, in field units: electrons in the inner belt, the gap, the outer belt, at GOES height
uniform float u_gainP; // the same for the protons
uniform float u_near;  // nearer than this the gas is thinned, Earth radii
uniform float u_dense; // thinner when close, so the planet stays the subject
uniform vec3 u_light;  // where the light on the smoke comes from (decoration)
uniform sampler2D u_field; // r: electrons, g: protons; x = log distance, y = |sin latitude|
uniform sampler3D u_noise;

vec2 hit(vec3 ro, vec3 rd, float r) { // near and far distance to a sphere at the origin; y < x = missed
  float b = dot(ro, rd), c = dot(ro, ro) - r * r, d = b * b - c;
  if (d < 0.0) return vec2(1.0, 0.0);
  float s = sqrt(d);
  return vec2(-b - s, -b + s);
}

void main() {
  vec3 rd = normalize(u_fwd + v_ndc.x * u_right + v_ndc.y * u_up);
  vec2 span = hit(u_cam, rd, ${BELT_LIT_R.toFixed(1)});
  float t = max(span.x, 0.0), tEnd = span.y;
  o_front = o_back = vec4(0.0);
  if (tEnd <= t) return;
  // everything short of the Earth's middle goes to one picture, the rest to
  // the other; the second pass cuts the Earth out of the far one at full
  // sharpness, so a small soft picture never leaves a ragged globe
  float tMid = -dot(u_cam - u_earth, rd);
  // the Earth is solid: well inside its disc nothing beyond it is ever shown
  bool blocked = hit(u_cam - u_earth, rd, 0.93).y > 0.0;
  bool far = false;

  float logR = 1.0 / log(u_rMax);
  // a fixed per-pixel offset hides the steps
  float jitter = fract(${GRAIN});
  vec3 sum = vec3(0.0);
  float clear = 1.0;
  for (int i = 0; i < ${BELT_STEPS}; i++) {
    vec3 p = u_cam + rd * t;
    float r = max(length(p), 1.0);
    float ds = 0.115 * r;
    if (i == 0) { t += ds * jitter; p = u_cam + rd * t; r = max(length(p), 1.0); }
    if (t >= tEnd) break;
    if (!far && t > tMid) { if (blocked) break; far = true; o_front = vec4(sum, 1.0 - clear); sum = vec3(0.0); clear = 1.0; }
    float s = abs(p.z) / r;
    vec2 f = texture(u_field, vec2(log(r) * logR, s)).rg;
    if (f.x > 0.25 || f.y > 0.3) {
      float L = r / max(1.0 - s * s, 0.02);
      float outer = smoothstep(2.3, 3.0, L);
      float gain = mix(mix(u_gain.x, u_gain.y, smoothstep(1.6, 2.2, L)), mix(u_gain.z, u_gain.w, smoothstep(4.5, 6.6, L)), outer);
      float e = clamp(f.x + gain * step(0.004, f.x), 0.0, 1.0);
      e = pow(smoothstep(0.42, 1.0, e), 1.5) * mix(0.55, 1.0, outer);
      float q = pow(smoothstep(0.35, 1.0, f.y + u_gainP * step(0.004, f.y)), 1.4);
      if (e + q > 0.0015) { // the smoke's six reads only where there is gas
      // smoke: strands that follow the field lines, torn and curled by a slow
      // swirl (reading the noise at a place another noise has pushed)
      vec3 swirl = texture(u_noise, p * 0.13).rgb; // three unlike noises in one read
      float puff = swirl.r;
      vec3 w = p + (swirl - 0.5) * 2.6;
      vec2 dir = p.xy / max(length(p.xy), 1e-3);
      float strand = texture(u_noise, vec3(dir * 0.62, log(L) * 1.1) + (w - p) * 0.05).r;
      float curl = 1.0 - abs(2.0 * texture(u_noise, w * 0.21 + 0.11).r - 1.0); // bright along thin sheets: wisps
      float fine = 1.0 - abs(2.0 * texture(u_noise, w * 0.52 + 0.63).r - 1.0);
      float n = smoothstep(0.54, 0.84, strand * 0.30 + puff * 0.22 + curl * 0.30 + fine * 0.24);
      float wisp = ${(1 - SMOKE).toFixed(2)} + ${(SMOKE / SMOKE_MEAN).toFixed(3)} * n; // 1 on average
      e *= wisp; q *= wisp;
      // the gas around the camera itself is thinned, so the view is never fog
      float near = smoothstep(0.0, 1.0, t / u_near);
      float sigE = 0.20 * e * (0.6 + 0.4 * outer) * near * u_dense, sigQ = 0.46 * q * near * u_dense, sig = sigE + sigQ;
      if (sig > 0.002) {
        // a little relief: the side of each puff turned to the light is brighter
        float lit = 0.5 + 2.6 * (puff - texture(u_noise, (p + u_light * 0.6) * 0.13).r);
        vec3 blue = mix(vec3(0.05, 0.16, 0.85), vec3(0.32, 0.86, 1.15), smoothstep(0.05, 1.1, e));
        vec3 amber = mix(vec3(0.95, 0.22, 0.05), vec3(1.25, 0.70, 0.24), smoothstep(0.10, 1.3, q));
        float a = 1.0 - exp(-sig * min(ds, tEnd - t));
        sum += clear * a * mix(0.62, 1.28, clamp(lit, 0.0, 1.0)) * (blue * sigE + amber * sigQ) / sig;
        clear *= 1.0 - a;
      }
      }
    }
    t += ds;
  }
  if (far) o_back = vec4(sum, 1.0 - clear); else o_front = vec4(sum, 1.0 - clear);
}`;

/**
 * Second pass, still small: takes the walk's grain out, and lays the near gas
 * over the far once for all, so the full-size pass reads one picture a dot.
 */
export const BELT_SMOOTH = `#version 300 es
precision highp float;
in vec2 v_ndc;
layout(location = 0) out vec4 o_front; // the near gas alone, for over the Earth
layout(location = 1) out vec4 o_both;  // near over far, for beside it
uniform vec2 u_part; // the share of the small pictures in use this frame
uniform sampler2D u_front;
uniform sampler2D u_back;
vec4 soft(sampler2D s, vec2 uv) { // four neighbours
  vec2 px = 1.0 / vec2(textureSize(s, 0)), d = 0.75 * px;
  uv = min(uv * u_part, u_part - 1.5 * px); // never past the part drawn
  return 0.25 * (texture(s, uv + d) + texture(s, uv - d) + texture(s, uv + vec2(d.x, -d.y)) + texture(s, uv + vec2(-d.x, d.y)));
}
void main() {
  vec2 uv = v_ndc * 0.5 + 0.5;
  o_front = soft(u_front, uv);
  vec4 back = soft(u_back, uv);
  o_both = o_front + back * (1.0 - o_front.a);
}`;

/** Third pass, at the screen's own sharpness: the gas slid under this frame's camera, the Earth's disc cut out of the far part. */
export const BELT_JOIN = `#version 300 es
precision highp float;
in vec2 v_ndc;
out vec4 o;
uniform vec3 u_cam;
uniform vec3 u_fwd;
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_earth;
uniform float u_alpha;
uniform float u_ground; // how much of the near gas is kept over the map itself
uniform vec2 u_part;
// the camera the small pictures were made with; they are made fewer times than
// the view moves, and slid to where the gas is now in between
uniform vec3 u_cam0;
uniform vec3 u_fwd0;
uniform vec3 u_right0; // over its length squared
uniform vec3 u_up0;    // the same
uniform vec3 u_deep0;  // dot(point - cam0, deep0) = 1 on the plane of fwd0
uniform sampler2D u_front;
uniform sampler2D u_back; // near over far
void main() {
  vec3 rd = normalize(u_fwd + v_ndc.x * u_right + v_ndc.y * u_up), ro = u_cam - u_earth;
  float b = dot(ro, rd), miss = sqrt(max(dot(ro, ro) - b * b, 0.0)); // how far the line of sight passes from the Earth's middle
  float edge = max(fwidth(miss), 1e-5);
  float earth = b < 0.0 ? 1.0 - smoothstep(1.0 - edge, 1.0 + edge, miss) : 0.0;
  vec3 v = u_cam + rd * max(-b, 0.05) - u_cam0; // the point of this line of sight nearest the Earth's middle
  vec3 off = v / max(dot(v, u_deep0), 1e-4) - u_fwd0;
  vec2 px = 1.0 / vec2(textureSize(u_front, 0));
  vec2 uv = min(clamp(vec2(dot(off, u_right0), dot(off, u_up0)) * 0.5 + 0.5, 0.0, 1.0) * u_part, u_part - px);
  vec4 c = vec4(0.0);
  if (earth > 0.0) c += textureLod(u_front, uv, 0.0) * (u_ground * earth);
  if (earth < 1.0) c += textureLod(u_back, uv, 0.0) * (1.0 - earth);
  o = vec4(c.rgb, c.a * ${BELT_COVER.toFixed(2)}) * u_alpha; // premultiplied: light over the map, hardly any cover
}`;

/** The height scale: one box at a time, a line or a row of the sheet the words were written on. Page pixels, y down. */
export const BELT_MARK_VERT = `#version 300 es
uniform vec2 u_page;
uniform vec2 u_from;
uniform vec4 u_sides;  // the box's two sides
uniform vec4 u_words4; // corner and size on the sheet
out vec2 v_uv;
void main() {
  vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  vec2 p = u_from + u_sides.xy * c.x + u_sides.zw * c.y;
  v_uv = u_words4.xy + u_words4.zw * c;
  gl_Position = vec4(p.x / u_page.x * 2.0 - 1.0, 1.0 - p.y / u_page.y * 2.0, 0.0, 1.0);
}`;
export const BELT_MARK_FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 o;
uniform sampler2D u_words;
uniform vec2 u_plain; // 1 = a plain line; how strong
uniform float u_alpha;
void main() {
  o = (u_plain.x > 0.5 ? vec4(0.84, 0.89, 0.96, 1.0) * u_plain.y : texture(u_words, v_uv)) * u_alpha;
}`;
