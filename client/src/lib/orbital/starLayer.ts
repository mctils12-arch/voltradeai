// THE STARS BEHIND A LOCKED SATELLITE — the 9,096 real stars of the Yale
// Bright Star Catalog (celestial/starCatalog), each where it stands in the sky
// at the map's simulated time, in its own colour and brightness.
//
// A custom layer in the map's OWN WebGL context: a second full-screen context
// (what the celestial sky uses) is what cost integrated chips theirs. One draw
// of 9,096 points from a buffer uploaded once; per frame it sets two matrices'
// worth of uniforms. Off a lock it draws nothing and asks for no frame, and
// the catalog (107 KB) is fetched at the first lock, not with the page.
//
// The Earth hides the stars behind it by arithmetic, in the shader: a star is
// a direction, and the ray from the camera along it either meets the globe or
// not. So the layer's place in the style's order does not matter.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { applyFeatureCap } from "../../render/layerContract";
import { globeHalf } from "./globeCenterElevation";
import { skyToGlobe } from "../celestial/starSky";
import { starIntensity, starSizePx, type StarCatalog } from "../celestial/starCatalog";

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

export const STAR_VERT = `#version 300 es
precision highp float;
in vec3 a_dir;    // J2000 sky direction
in vec4 a_color;  // rgb, brightness
in float a_size;  // px
uniform mat4 u_matrix;  // sky direction -> clip (at infinity)
uniform vec3 u_camera;  // the camera, in the sky's frame, Earth radii
uniform float u_ratio;
uniform float u_opacity;
out vec4 v_color;
void main() {
  gl_Position = u_matrix * vec4(a_dir, 0.0);
  gl_Position.z = 0.0;
  // closest the line of sight comes to the Earth's centre (1 = the ground); the air dims the last bit
  float along = dot(u_camera, a_dir);
  float miss = sqrt(max(0.0, dot(u_camera, u_camera) - along * along));
  float seen = along >= 0.0 ? 1.0 : smoothstep(1.0, 1.014, miss);
  float a = a_color.a * u_opacity * seen;
  if (a <= 0.004) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  gl_PointSize = a_size * u_ratio;
  v_color = vec4(a_color.rgb, a);
}`;
export const STAR_FRAG = `#version 300 es
precision mediump float;
in vec4 v_color;
out vec4 o;
void main() {
  float d = length(gl_PointCoord - 0.5) * 2.0;
  float a = v_color.a * (1.0 - smoothstep(0.25, 1.0, d));
  o = vec4(mix(v_color.rgb, vec3(1.0), 0.35 * (1.0 - d)) * a, a);
}`;

const FADE_MS = 700;

// ── Law IV budget declaration ───────────────────────────────────────────────
// One static buffer: the whole Bright Star Catalog (9,096) at STAR_VERT_STRIDE
// floats a star, about 0.3 MB. No textures, no second canvas.
export const STAR_VERT_STRIDE = 8;
export const maxFeatures = 10_000;
export const vramBudget = 1; // MB

export class StarLayer implements CustomLayerInterface {
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;
  private map: MapLibreMap | null = null;
  private gl: AnyGl | null = null;
  private program: WebGLProgram | null = null;
  private buffer: WebGLBuffer | null = null;
  private loc: { dir: number; color: number; size: number; matrix: WebGLUniformLocation | null; camera: WebGLUniformLocation | null; ratio: WebGLUniformLocation | null; opacity: WebGLUniformLocation | null } | null = null;
  private data: Float32Array | null = null;
  private count = 0;
  private shown = false;
  private opacity = 0;
  private last = NaN;
  private fails = 0;
  private loading = false;

  constructor(readonly id: string, private readonly o: { now(): number; time(): number; load(): Promise<StarCatalog | null>; wanted(): boolean }) {}

  /** The lock is on (true) or over: the stars fade in and out with it. */
  setShown(on: boolean): void {
    if (on === this.shown) return;
    this.shown = on;
    this.last = NaN;
    if (on && !this.data && !this.loading && this.o.wanted()) {
      this.loading = true;
      this.o.load().then((c) => { this.loading = false; if (c) this.take(c); }, (e) => { this.loading = false; console.debug("[stars] not loaded", e); });
    }
    this.map?.triggerRepaint();
  }

  /** interleaved: direction, rgb + brightness, size */
  take(c: StarCatalog): void {
    // a bigger catalog loses its faintest stars, and says so
    const kept = applyFeatureCap("stars", Array.from({ length: c.count }, (_, i) => i), { maxFeatures }, (i) => -c.mag[i]).kept;
    const d = new Float32Array(kept.length * STAR_VERT_STRIDE);
    kept.forEach((i, at) => {
      d.set([c.dirEq[i * 3], c.dirEq[i * 3 + 1], c.dirEq[i * 3 + 2],
        c.rgb[i * 3] / 255, c.rgb[i * 3 + 1] / 255, c.rgb[i * 3 + 2] / 255, starIntensity(c.mag[i]), 1.7 * starSizePx(c.mag[i]) + 0.8], at * STAR_VERT_STRIDE);
    });
    this.data = d; this.count = kept.length; this.last = NaN;
    if (this.buffer && this.gl) { this.gl.deleteBuffer(this.buffer); this.buffer = null; }
    this.map?.triggerRepaint();
  }

  onAdd(map: MapLibreMap, gl: AnyGl): void { this.map = map; this.gl = gl; this.program = null; this.buffer = null; this.fails = 0; }
  onRemove(_map: MapLibreMap | null, gl: AnyGl): void {
    if (this.program) gl.deleteProgram(this.program);
    if (this.buffer) gl.deleteBuffer(this.buffer);
    this.program = null; this.buffer = null; this.loc = null; this.map = null; this.gl = null;
  }
  dispose(): void { if (this.gl) this.onRemove(null, this.gl); this.data = null; this.shown = false; this.opacity = 0; }

  render(gl: AnyGl, _args: CustomRenderMethodInput): void {
    if ((!this.shown && this.opacity <= 0) || !this.data || this.fails >= 3) return;
    const now = this.o.now(), dt = Number.isFinite(this.last) ? Math.max(0, now - this.last) : 0;
    this.last = now;
    const goal = this.shown && this.o.wanted() ? 1 : 0;
    this.opacity = goal > this.opacity ? Math.min(goal, this.opacity + dt / FADE_MS) : Math.max(goal, this.opacity - dt / FADE_MS);
    if (this.opacity !== goal) this.map?.triggerRepaint();
    if (this.opacity <= 0) return;
    try { this.draw(gl); this.fails = 0; } catch (e) { this.fails++; this.program = null; this.buffer = null; console.error("[stars] draw", e); }
  }

  private draw(gl: AnyGl): void {
    const u = starUniforms(this.map?.transform, this.o.time());
    if (!u) return; // the flat map has no sky behind it
    if (!this.program) this.compile(gl);
    const l = this.loc!;
    gl.useProgram(this.program);
    if (!this.buffer) {
      this.buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
      gl.bufferData(gl.ARRAY_BUFFER, this.data!, gl.STATIC_DRAW);
    } else gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    const attr = [[l.dir, 3, 0], [l.color, 4, 12], [l.size, 1, 28]] as const;
    attr.forEach(([a, n, at]) => { gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, n, gl.FLOAT, false, STAR_VERT_STRIDE * 4, at); });
    gl.uniformMatrix4fv(l.matrix, false, u.matrix);
    gl.uniform3fv(l.camera, u.camera);
    gl.uniform1f(l.ratio, (gl.drawingBufferHeight || 1) / Math.max(1, this.map?.getCanvas().clientHeight ?? 1));
    gl.uniform1f(l.opacity, this.opacity);
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.STENCIL_TEST);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.POINTS, 0, this.count);
    attr.forEach(([a]) => gl.disableVertexAttribArray(a));
  }

  private compile(gl: AnyGl): void {
    const mk = (type: number, src: string): WebGLShader => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
      return s;
    };
    const p = gl.createProgram()!, v = mk(gl.VERTEX_SHADER, STAR_VERT), f = mk(gl.FRAGMENT_SHADER, STAR_FRAG);
    gl.attachShader(p, v); gl.attachShader(p, f); gl.linkProgram(p); gl.deleteShader(v); gl.deleteShader(f);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) ?? "link");
    this.program = p;
    const u = (n: string) => gl.getUniformLocation(p, n);
    this.loc = { dir: gl.getAttribLocation(p, "a_dir"), color: gl.getAttribLocation(p, "a_color"), size: gl.getAttribLocation(p, "a_size"),
      matrix: u("u_matrix"), camera: u("u_camera"), ratio: u("u_ratio"), opacity: u("u_opacity") };
  }
}

/** The globe's own matrix and camera, turned into the sky's frame. Null when the map is drawn flat. */
export function starUniforms(transform: unknown, dateMs: number): { matrix: Float32Array; camera: Float32Array } | null {
  const g = globeHalf(transform);
  if (!g?._globeViewProjMatrixNoCorrection || (transform as { isGlobeRendering?: boolean }).isGlobeRendering === false) return null;
  const m = g._globeViewProjMatrixNoCorrection, s = skyToGlobe(dateMs), c = g._cameraPosition;
  const matrix = new Float32Array(16), camera = new Float32Array(3);
  // directions only: the globe's scale (its radius in px) divides out, so the numbers stay small
  const k = 1 / (Math.hypot(m[3], m[7], m[11]) || 1);
  for (let i = 0; i < 3; i++) {
    const [x, y, z] = [s[i * 3], s[i * 3 + 1], s[i * 3 + 2]];
    for (let r = 0; r < 4; r++) matrix[i * 4 + r] = k * (m[r] * x + m[4 + r] * y + m[8 + r] * z);
    camera[i] = c[0] * x + c[1] * y + c[2] * z;
  }
  matrix[15] = 1;
  return { matrix, camera };
}
