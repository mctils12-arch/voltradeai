// Walls are drawn, not photographed: windows are worked out per pixel from the wall's size and the building's age, so
// they stay sharp at any zoom and cost no download. From afar they melt into their average colour instead of flickering.
export const VERT = `
attribute float aGround; attribute vec4 aNormal; attribute vec4 aWall; attribute vec4 aGlass;
uniform float uExag, uGrow;
varying vec3 vN; varying vec2 vUv; varying vec3 vWall; varying vec3 vGlass; varying float vShare; varying float vH; varying vec3 vPos; flat varying int vStyle; flat varying float vSeed;
void main() {
  vN = aNormal.xyz; vUv = uv; vWall = aWall.rgb; vShare = aWall.a; vGlass = aGlass.rgb; vStyle = int(aGlass.a * 255.0 + 0.5); vSeed = aNormal.w; vH = position.z;
  vec4 w = modelMatrix * vec4(position.xy, position.z * (position.z > 0.0 ? uGrow : 1.0) + aGround * uExag, 1.0);
  vPos = w.xyz; gl_Position = projectionMatrix * viewMatrix * w;
}`;
export const FRAG = `
precision highp float;
uniform sampler2D uRoof; uniform float uHasRoof; uniform vec3 uSun; uniform vec3 uCam;
varying vec3 vN; varying vec2 vUv; varying vec3 vWall; varying vec3 vGlass; varying float vShare; varying float vH; varying vec3 vPos; flat varying int vStyle; flat varying float vSeed;
float hash(vec2 p) { p = fract(p * vec2(0.1031, 0.1030) + vSeed * 0.37); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x * 7.13); }
float band(float x, float a, float b, float w) { return smoothstep(a - w, a + w, x) - smoothstep(b - w, b + w, x); }
void main() {
  vec3 n = normalize(vN); int era = vStyle & 3; float sun = max(dot(n, uSun), 0.0); vec3 c;
  if ((vStyle & 128) != 0) {
    vec3 plain = mix(vWall, vec3(0.70, 0.69, 0.67), 0.7);
    c = uHasRoof > 0.5 && (vStyle & 4) == 0 ? texture2D(uRoof, vec2(vUv.x, 1.0 - vUv.y)).rgb * (0.80 + 0.28 * sun) : plain * 0.96;
  } else {
    vec3 light = vec3(0.62, 0.65, 0.71) + sun * vec3(0.62, 0.55, 0.45);
    float ao = 0.66 + 0.34 * (1.0 - exp(-max(vH, 0.0) / 14.0));
    vec3 wall = vWall * light;
    vec3 view = normalize(vPos - uCam), refl = reflect(view, n);
    float up = clamp(vH / 150.0, 0.0, 1.0), sky = clamp(refl.z * 1.6 + 0.25 + 0.35 * up, 0.0, 1.0);
    vec3 pane = vGlass * (0.55 + 0.2 * up) + mix(vec3(0.20, 0.22, 0.25), vec3(0.56, 0.68, 0.82), sky) * (0.22 + 0.42 * pow(1.0 - abs(dot(view, n)), 3.0)) + sun * vec3(0.06, 0.05, 0.03);
    if (vUv.x >= 0.0) {
      vec2 f = fract(vUv), fw = max(fwidth(vUv), vec2(1e-4)), w = min(fw * 0.75, vec2(0.5));
      vec4 box = era == 0 ? vec4(0.27, 0.73, 0.28, 0.82) : era == 1 ? vec4(0.14, 0.86, 0.32, 0.86) : (vShare > 0.6 ? vec4(0.035, 0.965, 0.10, 0.985) : vec4(0.12, 0.88, 0.22, 0.92));
      float win = band(f.x, box.x, box.y, w.x) * band(f.y, box.z, box.w, w.y);
      float fade = clamp(1.45 - 2.4 * max(fw.x, fw.y), 0.0, 1.0);
      float share = (box.y - box.x) * (box.w - box.z);
      win = mix(share, win, fade) * step(0.0, vH);
      float h = hash(floor(vUv));
      vec3 p = pane * mix(1.0, 0.80 + 0.40 * h, fade);
      // a sill under old windows, a thin floor line on new ones
      float edge = fade * (era == 0 ? band(f.y, box.z - 0.07, box.z, w.y) * band(f.x, box.x - 0.05, box.y + 0.05, w.x) : 0.0);
      wall *= 1.0 + 0.16 * edge - 0.05 * fade * hash(floor(vUv) + 17.0);
      c = mix(wall, p, win);
    } else c = wall;
    c *= ao;
  }
  gl_FragColor = vec4(c, 1.0);
}`;
