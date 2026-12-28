// THE LOOK OF A WALL. Pictures of real-sized wall pieces (kits.ts) carry the material, the window reveals and the rooms;
// light is worked out per pixel: sun with its shadow (cityLight.ts), sky light that fades in narrow streets, panes that
// mirror sky and clouds, and haze with distance. From afar the pictures shrink to their average instead of flickering.
import { kitAt } from "./kits.ts";
import { PHOTO_GLSL } from "./photo.ts";
export const KIT_MAX = 32;

/** shared by walls, roofs and the ground's shadow */
const LIGHT = `
uniform highp sampler2DShadow uSunDepth; uniform sampler2D uHigh, uSky; uniform mat4 uSunMat; uniform vec4 uHighBox; uniform vec3 uSun, uCam; uniform float uLit;
float hash(vec2 p) { p = fract(p * vec2(0.1031, 0.1030)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x * 7.13); }
float soft(vec2 p) { vec2 i = floor(p), f = p - i; f = f * f * (3.0 - 2.0 * f); return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + 1.0), f.x), f.y); }
/** 1 in the sun, 0 in shadow, soft at the edge */
float sunAt(vec3 p, vec3 n) {
  vec3 q = (uSunMat * vec4(p + n * 1.6, 1.0)).xyz * 0.5 + 0.5;
  vec2 e = min(q.xy, 1.0 - q.xy); float inside = clamp(min(e.x, e.y) * 14.0, 0.0, 1.0) * uLit;
  if (inside <= 0.0) return 1.0;
  // the chip compares and blends four neighbours in one look; two looks half a step apart round the corners
  vec2 t = vec2(0.6, 0.35) / float(textureSize(uSunDepth, 0).x); float z = q.z - 0.0012;
  return mix(1.0, (textureLod(uSunDepth, vec3(q.xy + t, z), 0.0) + textureLod(uSunDepth, vec3(q.xy - t, z), 0.0)) * 0.5, inside);
}
/** how much sky a point sees, from the average height around it: streets between towers are dim */
float skyAt(vec3 p, vec3 n) {
  float o = 0.0;
  for (int i = 0; i < 2; i++) {
    float r = i == 0 ? 16.0 : 60.0; vec2 u = (p.xy + n.xy * r - uHighBox.xy) * uHighBox.zw;
    vec2 e = min(u, 1.0 - u); if (min(e.x, e.y) <= 0.0) continue;
    float h = textureLod(uHigh, u, i == 0 ? 2.2 : 4.2).r - p.z; o += clamp(h / (r * 1.5), 0.0, 1.0) * 0.40;
  }
  return 1.0 - o * uLit;
}
vec3 haze(vec3 c, vec3 p) { vec3 v = p - uCam; float d = length(v), f = 1.0 - exp(-d / 24000.0 * exp(-max(p.z, 0.0) / 900.0)); c = mix(c, vec3(dot(c, vec3(0.30, 0.59, 0.11))) * vec3(0.97, 1.0, 1.04), 0.40 * smoothstep(1500.0, 9000.0, d)); return mix(c, vec3(0.55, 0.61, 0.68), f); }
vec3 film(vec3 c) { c *= 0.80; c = max(mix(vec3(dot(c, vec3(0.30, 0.59, 0.11))), c, 1.06), 0.0); return clamp((c * (2.51 * c + 0.02)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0); }
vec3 srgb(vec3 c) { return mix(c * 12.92, 1.055 * pow(max(c, vec3(1e-5)), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
vec3 linear(vec3 c) { return c * (c * (c * 0.305306011 + 0.682171111) + 0.012522878); }
`;
const HEAD = `precision highp float; precision highp int; precision highp sampler2DArray; precision highp sampler2D;
`;
export const VERT = `${HEAD}
in vec3 position; in vec2 uv; in float aGround; in float aTop; in vec4 aNormal; in vec4 aWall; in vec4 aGlass; in vec4 aMate, aRect; in vec2 aPlan;
uniform mat4 modelMatrix, viewMatrix, projectionMatrix; uniform float uExag, uGrow; flat out vec4 vMate, vRect; out vec2 vPlan;
invariant gl_Position; out vec3 vTrue; out vec3 vN; out vec2 vUv; out vec3 vWall; out float vH; out float vTop; out vec3 vPos; flat out int vStyle; flat out int vKit; flat out float vSeed; flat out vec2 vHue;
void main() {
  vN = aNormal.xyz; vUv = uv; vWall = aWall.rgb; vStyle = int(aGlass.a * 255.0 + 0.5); vKit = int(aGlass.r * 255.0 + 0.5); vSeed = floor(aNormal.w * 127.0 + 0.5); vHue = aGlass.gb; vH = position.z; vTop = aTop * 0.1;
  vec4 w = modelMatrix * vec4(position.xy, position.z * (position.z > 0.0 ? uGrow : 1.0) + aGround * uExag, 1.0);
  vPos = w.xyz; vTrue = vec3(w.xy, position.z + aGround); vMate = vec4((modelMatrix * vec4(aMate.xy, 0.0, 1.0)).xy, aMate.zw); vRect = aRect; vPlan = aPlan; gl_Position = projectionMatrix * viewMatrix * w;
}`;
export const FRAG = `${HEAD}
uniform sampler2DArray uWalls, uRelief; uniform sampler2D uRoof; uniform float uHasRoof, uHasWalls, uMirrorM, uPhotoOn; uniform vec4 uKit[${KIT_MAX}]; uniform vec3 uMean[${KIT_MAX}];
in vec3 vTrue; flat in vec4 vMate, vRect; in vec2 vPlan; in vec3 vN; in vec2 vUv; in vec3 vWall; in float vH; in float vTop; in vec3 vPos; flat in int vStyle; flat in int vKit; flat in float vSeed; flat in vec2 vHue;
out vec4 outColor;
${LIGHT}
${PHOTO_GLSL}
/** what a pane mirrors: the buildings really standing across from it, as tall as the height picture says, else sky and clouds */
vec3 mirrored(vec3 d, vec3 p, vec3 n) {
  float el = asin(clamp(abs(d.z), 0.0, 1.0)) / 1.5708, az = atan(d.y, d.x) / 6.28318 + 0.5;
  vec3 s = linear(textureGrad(uSky, vec2(az, 1.0 - clamp(el, 0.004, 0.996)), vec2(0.004, 0.0), vec2(0.0, 0.004)).rgb) * 1.15;
  float flat_ = max(length(d.xy), 0.05), hit = 0.0; vec3 q = p;
  for (int i = 0; i < 3 && hit < 0.5; i++) {
    float r = i == 0 ? 26.0 : i == 1 ? 75.0 : 210.0; q = p + d * (r / flat_);
    vec2 u = (q.xy - uHighBox.xy) * uHighBox.zw, e = min(u, 1.0 - u); if (min(e.x, e.y) <= 0.0) break;
    hit = smoothstep(-3.0, 3.0, textureLod(uHigh, u, 1.0).r - q.z);
  }
  // looking down it is always town, paler the farther off; no hard line where the horizon lies
  float low = smoothstep(0.05, -0.16, d.z), away = 1.0 - exp(-p.z * flat_ / max(-d.z, 0.02) / 2600.0); hit = max(hit, low);
  vec2 lot = floor(q.xy / 27.0); float a = hash(lot), b = hash(lot + 31.0), w = 0.62 + 0.5 * hash(floor(vec2((q.x + q.y) / 3.0, q.z / 3.6)));
  vec3 town = a < 0.16 ? vec3(0.17, 0.115, 0.085) : a < 0.48 ? vec3(0.30, 0.235, 0.155) : a < 0.78 ? vec3(0.23, 0.225, 0.215) : vec3(0.085, 0.12, 0.155);
  town *= (b < 0.5 ? 0.42 : 1.15) * mix(1.0, w, 0.7);
  return mix(s, mix(town, vec3(0.30, 0.36, 0.44), low * away * 0.8), hit * uLit);
}
void main() {
  vec3 n = normalize(vN), view = normalize(vPos - uCam); if (!gl_FrontFacing) n = -n;
  vec3 px_ = dFdx(vTrue), py_ = dFdy(vTrue); vec2 ux = dFdx(vUv), uy = dFdy(vUv);
  if (uPhotoOn > 0.5) {
    vec4 ph = vec4(0.0); if (vRect.z > 0.0) ph = photoWall(vTrue, n, vPlan, vRect, vMate, px_, py_); else if (n.z > 0.5) ph = photoAt(vTrue, px_, py_); else ph = photoShape(vTrue, n, px_, py_);
    if (ph.a > 0.3) { outColor = vec4(srgb(haze(linear(crisp(ph.rgb)), vPos)), 1.0); return; }
  }
  vec3 c; float sunN = max(dot(n, uSun), 0.0), sky = skyAt(vPos, n), sun = sunN > 0.0 ? sunAt(vPos, n) : 0.0;
  vec3 SUN = mix(vec3(2.50, 2.10, 1.60), vec3(0.62, 0.60, 0.56), uPhotoOn), SKY = mix(vec3(0.26, 0.32, 0.43), vec3(0.62, 0.64, 0.68), uPhotoOn); const vec3 STREET = vec3(0.24, 0.22, 0.20);
  if ((vStyle & 128) != 0) {
    vec3 a;
    if (uHasRoof > 0.5 && (vStyle & 4) == 0) {
      // the photo has its own sun and shadow in it: keep the roof's shade and marks, take most of its light and tint out
      vec3 t = linear(textureGrad(uRoof, vec2(vUv.x, 1.0 - vUv.y), vec2(ux.x, -ux.y), vec2(uy.x, -uy.y)).rgb); float l = dot(t, vec3(0.30, 0.59, 0.11)), flat_ = 0.30 * pow(l + 0.004, 0.46); t.g = min(t.g, (t.r + t.b) * 0.51); t.b = min(t.b, t.r * 1.25 + 0.004); a = mix(vec3(l), t, 0.60) / (l + 0.01) * flat_ * vec3(1.02, 1.0, 0.98);
    }
    else {
      float k = hash(vec2(vSeed, 5.0)); a = k < 0.42 ? vec3(0.20, 0.19, 0.175) : k < 0.76 ? vec3(0.10, 0.098, 0.095) : k < 0.86 ? vec3(0.36, 0.35, 0.33) : vec3(0.17, 0.11, 0.085);
      a *= (0.80 + 0.40 * soft(vPos.xy / 7.0)) * (0.88 + 0.24 * soft(vPos.xy / 1.7));
    }
    c = a * (SKY * sky * 0.95 + SUN * sunN * sun);
  } else {
    vec4 kit = uKit[vKit]; vec3 dir = vec3(-n.y, n.x, 0.0); float along = dot(dir.xy, uSun.xy) / max(length(uSun.xy), 0.01);
    vec3 wall = linear(vWall), glow = SKY * sky * (0.78 + 0.22 * n.z) + STREET * (1.0 - 0.5 * clamp(vH / 120.0, 0.0, 1.0)) * (0.35 + 0.65 * sky);
    float bake = 2.0 * sunN * sun;
    if (vUv.x >= 0.0 && uHasWalls > 0.5 && vH > -0.5) {
      float layer = float(vKit); vec2 p = vUv / 4.0 + floor(vec2(mod(vSeed, 4.0), mod(vSeed, 3.0))) * 0.25, dx = ux / 4.0, dy = uy / 4.0; float mirror = kit.z, floors = 0.0;
      if (kit.w >= 0.0 && vH < 5.0 && vTop > 9.0) { vec4 b = uKit[int(kit.w)]; layer = kit.w; vec2 s = vec2(kit.x / b.x, kit.y / b.y); p = vec2(vUv.x * s.x / 4.0 + mod(vSeed, 4.0) * 0.25, (vH / b.y + mod(vSeed, 4.0)) / 4.0); dx *= s; dy *= s; mirror = b.z; }
      // every four bays and four floors start somewhere else in the picture, so its blinds and lamps do not line up in rows
      vec2 lot = floor(p); p += floor(vec2(hash(lot + vSeed), hash(lot + vSeed + 41.0)) * 4.0) * 0.25;
      vec3 at = vec3(p.x, 1.0 - p.y, layer); dx.y = -dx.y; dy.y = -dy.y; vec4 t = textureGrad(uWalls, at, dx, dy); vec3 a = linear(t.rgb); vec2 r = textureGrad(uRelief, at, dx, dy).rg;
      float g = t.a, lit = mix(r.r, r.g, smoothstep(-0.75, 0.75, along)) * 2.0;
      vec3 tint = clamp(mix(vec3(1.0), wall / max(uMean[vKit], vec3(0.02)), vHue.x), 0.18, 2.6); if (layer != float(vKit)) tint = vec3(1.0);
      float px = max(length(dx), length(dy)) * 4.0, near = clamp(1.6 - 2.2 * px, 0.0, 1.0); vec2 cell = floor(p * 4.0 + 0.001);
      vec3 paint = a * tint; float hi = max(paint.r, max(paint.g, paint.b)), lo = min(paint.r, min(paint.g, paint.b)); // weathered walls are never vivid
      paint = mix(paint, vec3(dot(paint, vec3(0.30, 0.59, 0.11))), clamp((hi - lo) / max(hi, 0.01) - 0.44, 0.0, 0.5) * 1.15);
      vec3 solid = paint * (glow + SUN * bake * lit * 0.5) * (0.93 + 0.14 * hash(vec2(vSeed, 9.0)));
      // every pane hangs a little differently, so a wall of glass never mirrors as one sheet
      float h1 = hash(cell + vSeed * 7.0), h2 = hash(cell + vSeed * 13.0 + 5.0); vec3 pn = normalize(n + (dir * (h1 - 0.5) + vec3(0.0, 0.0, 1.0) * (h2 - 0.5)) * 0.012 * near);
      vec3 rf = reflect(view, pn);
      // colored glass: the source's color keeps its hue, whatever its brightness
      float gl = max(dot(wall, vec3(0.30, 0.59, 0.11)), 0.02); vec3 hue = mix(vec3(0.86, 0.97, 1.06), clamp(pow(wall / gl, vec3(0.62)), 0.5, 1.6), vHue.y); float body = mix(1.0, clamp(0.45 + 1.6 * sqrt(gl), 0.5, 1.35), vHue.y);
      float fr = mirror + (1.0 - mirror) * pow(1.0 - clamp(abs(dot(view, pn)), 0.0, 1.0), 5.0);
      float coat = 1.0 - 1.6 * mirror; c = solid;
      if (g > 0.02) { vec3 inside = a * hue * coat * (0.22 * sky + 0.06) * (0.94 + 0.12 * h1 * near) + a * coat * SUN * bake * 0.09;
      float off = length(vPos - uCam), plain = smoothstep(uMirrorM, uMirrorM + 600.0, off); // from afar a pane only shows sky above and town below
      vec3 shine = plain < 1.0 ? mirrored(rf, vPos, n) : vec3(0.0); if (plain > 0.0) shine = mix(shine, mix(vec3(0.17, 0.19, 0.22), vec3(0.42, 0.56, 0.74), smoothstep(-0.12, 0.10, rf.z)), plain); float spark = pow(max(dot(rf, uSun), 0.0), 900.0) * 14.0 * sun;
      c = mix(solid, mix(inside, shine * hue * body, fr) + SUN * spark * mirror * (1.0 - uPhotoOn), g);
      }
    } else c = wall * (glow + SUN * bake * 0.5) * (0.92 + 0.12 * hash(floor(vPos.xy + vPos.z)));
    // coping and cornice: a pale band with its shadow line under the roof edge
    float edge = vTop - vH; if ((vStyle & 8) == 0 && kit.z < 0.2 && vTop > 6.0 && edge < 1.1) { float band = smoothstep(1.1, 1.0, edge); vec3 trim = mix(wall, vec3(0.50, 0.46, 0.39), 0.6) * (glow + SUN * bake * 0.5); c = mix(c, trim * (edge > 0.85 ? 0.55 : 1.0), band); }
    if ((vStyle & 8) == 0) c *= 0.62 + 0.38 * smoothstep(0.0, 5.0, vH);
  }
  outColor = vec4(srgb(film(haze(c, vPos))), 1.0);
  if (uPhotoOn > 0.5) { bool own = vKit >= ${kitAt("pale_bands")} && (vStyle & 128) == 0; vec3 o = outColor.rgb; o = mix(vec3(dot(o, vec3(0.3, 0.59, 0.11))), o, 0.70); outColor.rgb = mix(vec3(0.47, 0.48, 0.49), o, own ? 1.0 : 0.90) * vec3(0.92, 0.90, 0.87); float l = dot(outColor.rgb, vec3(0.3, 0.59, 0.11)); outColor.rgb *= mix(1.0, 0.60 / max(l, 0.01), 0.8 * smoothstep(0.56, 0.80, l)); }
}`;

/** heights from above and depth from the sun: the two small pictures the light is worked out from */
export const DEPTH_VERT = `${HEAD}
in vec3 position; in float aGround; uniform mat4 modelMatrix, viewMatrix, projectionMatrix; uniform float uExag; invariant gl_Position; out float vZ;
void main() { vec4 w = modelMatrix * vec4(position.xy, position.z * 1.0 + aGround * uExag, 1.0); vZ = w.z; gl_Position = projectionMatrix * viewMatrix * w; }`;
export const DEPTH_FRAG = `${HEAD}
in float vZ; out vec4 outColor; void main() { outColor = vec4(vZ, 0.0, 0.0, 1.0); }`;

/** the ground is the map's own photo: darker where a building keeps sun or sky away, and between buildings, where the photo is
 *  mostly the shadow of the day it was taken, part asphalt. The color is laid over what is left of the photo (alpha). */
export const SHADE_VERT = `${HEAD}
in vec3 position; uniform mat4 modelMatrix, viewMatrix, projectionMatrix; uniform float uExag; out vec3 vPos; out vec3 vTrue;
void main() { vec4 w = modelMatrix * vec4(position.xy, position.z * uExag, 1.0); vPos = w.xyz; vTrue = vec3(w.xy, position.z); w.z += 0.35; gl_Position = projectionMatrix * viewMatrix * w; }`;
export const SHADE_FRAG = `${HEAD}
in vec3 vPos; in vec3 vTrue; out vec4 outColor; uniform float uPhotoOn;
${LIGHT}
${PHOTO_GLSL}
void main() { vec3 n = vec3(0.0, 0.0, 1.0); vec3 px_ = dFdx(vTrue), py_ = dFdy(vTrue); vec4 ph = vec4(0.0); if (uPhotoOn > 0.5) ph = photoAt(vTrue, px_, py_); vec4 real = vec4(srgb(haze(linear(crisp(ph.rgb)), vPos)), 0.0); if (ph.a > 0.97) { outColor = real; return; }
  float s = sunAt(vPos, n), k = skyAt(vPos + vec3(0.0, 0.0, 0.5), n); 
  vec2 e = min((vPos.xy - uHighBox.xy) * uHighBox.zw, 1.0 - (vPos.xy - uHighBox.xy) * uHighBox.zw); float in_ = smoothstep(0.0, 0.06, min(e.x, e.y)), built = 0.0;
  for (int i = 0; i < 4; i++) { vec2 q = vPos.xy + (i == 0 ? vec2(17.0, 9.0) : i == 1 ? vec2(-9.0, 17.0) : i == 2 ? vec2(-17.0, -9.0) : vec2(9.0, -17.0)); built += smoothstep(3.0, 14.0, textureLod(uHigh, (q - uHighBox.xy) * uHighBox.zw, 1.5).r - vPos.z); }
  float m = 0.80 * in_ * uLit * smoothstep(0.4, 1.6, built), road = mix(0.125, 0.105, uPhotoOn) * (0.86 + 0.28 * soft(vPos.xy / 9.0));
  outColor = vec4(srgb(film(haze(road * vec3(1.0, 0.99, 0.97) * mix(vec3(0.30, 0.34, 0.42) * k + vec3(2.0, 1.75, 1.42) * s, vec3(0.62, 0.64, 0.67) * (0.45 + 0.55 * k) + 0.5 * s, uPhotoOn), vPos))) * m, mix(0.66, 1.0, s) * mix(0.75, 1.0, k) * (1.0 - m));
  outColor = mix(outColor, real, ph.a); }`;
