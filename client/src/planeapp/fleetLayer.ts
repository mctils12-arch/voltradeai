// Every plane below the 3D zoom, drawn in one pass by the graphics chip: the
// website's own icons, colours and sizes, moved along by the shader. A new answer
// costs one buffer upload and a frame costs nothing on the main thread.
import type { CustomLayerInterface, CustomRenderMethodInput, Map as MlMap } from "maplibre-gl";
import { AIR_3D_MIN_ZOOM, BAND_COLORS } from "@/lib/air/airLayer";
import { STALE_BAND_COLORS } from "@/lib/air/globalFeed";
import { FrameProjection, VT_PROJECT_3D_GLSL, VT_PROJ_ELEV_GLSL, customLayerTransition, projectFrameToScreen } from "@/lib/glElev";
import { mercatorToSphere } from "@/lib/orbital/occlusion";
import { WEB_MERCATOR_CIRCUMFERENCE_M } from "@/lib/lod";
import { registerIcons } from "@/lib/mapIcons";
import { seedMetresPerDevicePixel } from "@/lib/air/airLayer";
import { FLEET_EASE_SEC, FLEET_GLIDE_SEC, FLEET_ICONS, PLANE_STRIDE, drawnAt, type FleetFrame } from "./fleetCore";

const CELL = 40;
/** the website's icon-size, times its 40 px icon: CSS pixels */
export function iconPx(zoom: number): number {
  const s: [number, number][] = [[2, 0.32], [5, 0.42], [7, 0.55]];
  if (zoom <= 2) return CELL * s[0][1];
  for (let i = 1; i < s.length; i++) if (zoom <= s[i][0]) return CELL * (s[i - 1][1] + ((zoom - s[i - 1][0]) / (s[i][0] - s[i - 1][0])) * (s[i][1] - s[i - 1][1]));
  return CELL * s[2][1];
}
/** far out the website keeps 35% of the planes; the rest arrive over half a zoom level */
export const keepShare = (zoom: number): number => 0.35 + 0.66 * Math.min(1, Math.max(0, (zoom - 4.3) / 0.5));

export const FLEET_VERT = (prelude: string, define: string): string => `#version 300 es
${prelude}
${define}
${VT_PROJ_ELEV_GLSL}
${VT_PROJECT_3D_GLSL}
in vec2 a_c;     // corner: x right, y nose, each -1 to 1
in vec4 a_pos;   // mercator x, y, heading, style (band + 3 when old)
in vec4 a_misc;  // icon, rank, mercator per second x, y
in vec3 a_time;  // time of the fix, what is left to correct x, y
uniform float u_now, u_swap, u_half, u_mppSeed, u_keep;
uniform vec2 u_viewportPx;
uniform vec4 u_colors[6];
out vec2 v_uv;
out vec4 v_color;
void gone() { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); v_color = vec4(0.0); v_uv = vec2(0.0); }
void main() {
  if (a_misc.y >= u_keep) { gone(); return; }
  float age = clamp(u_now - a_time.x, 0.0, ${FLEET_GLIDE_SEC.toFixed(1)});
  float k = clamp((u_now - u_swap) / ${FLEET_EASE_SEC.toFixed(2)}, 0.0, 1.0);
  k = 1.0 - k * k * (3.0 - 2.0 * k);
  vec2 xy = vec2(fract(a_pos.x + a_misc.z * age + a_time.y * k), clamp(a_pos.y + a_misc.w * age + a_time.z * k, 0.0, 1.0));
#ifdef GLOBE
  // the far side of the globe, the same test the website's plane layer uses
  if (u_projection_transition > 0.0 && u_projection_clipping_plane.w < 0.0) {
    vec3 p = projectToSphere(xy);
    vec3 cam = u_projection_clipping_plane.xyz * (-1.0 / u_projection_clipping_plane.w);
    vec3 v = p - cam;
    float t = -dot(cam, v) / dot(v, v);
    if (t > 0.0 && t < 1.0) { vec3 c = cam + t * v; if (dot(c, c) < 0.998001) { gone(); return; } }
  }
#endif
  vec4 at = vtProject3D(xy, 0.0);
  if (at.w <= 0.0) { gone(); return; }
  float mPerMerc = ${WEB_MERCATOR_CIRCUMFERENCE_M.toFixed(3)} / cosh(${Math.PI} * (1.0 - 2.0 * xy.y));
  float stepM = max(u_mppSeed * 20.0, 1.0), stepMerc = stepM / mPerMerc;
  vec4 e = vtProject3D(xy + vec2(stepMerc, 0.0), 0.0), n = vtProject3D(xy - vec2(0.0, stepMerc), 0.0);
  vec2 o = at.xy / at.w;
  float pxPerM = max(length((e.xy / e.w - o) * u_viewportPx * 0.5), length((n.xy / n.w - o) * u_viewportPx * 0.5)) / stepM;
  if (!(pxPerM > 0.0)) { gone(); return; }
  vec2 m = a_c * u_half / pxPerM;
  float h = radians(a_pos.z), s = sin(h), c = cos(h);
  vec2 en = vec2(m.x * c + m.y * s, m.y * c - m.x * s);
  gl_Position = vtProject3D(xy + vec2(en.x, -en.y) / mPerMerc, 0.0);
  v_uv = vec2((a_misc.x + 0.5 + 0.5 * a_c.x) / ${FLEET_ICONS.length.toFixed(1)}, 0.5 - 0.5 * a_c.y);
  v_color = u_colors[int(a_pos.w + 0.5)];
}`;
export const FLEET_FRAG = `#version 300 es
precision mediump float;
uniform sampler2D u_atlas;
uniform float u_alpha;
in vec2 v_uv;
in vec4 v_color;
out vec4 o;
void main() {
  float d = texture(u_atlas, v_uv).a, a = clamp((d - 0.75) / max(fwidth(d), 0.001) + 0.5, 0.0, 1.0);
  if (a < 0.02) discard;
  o = vec4(v_color.rgb, v_color.a * a * u_alpha);
}`;

const rgba = (hex: string): number[] => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).concat(0.95);
const COLORS = new Float32Array([...BAND_COLORS.flat(), ...rgba(STALE_BAND_COLORS.ground), ...rgba(STALE_BAND_COLORS.low), ...rgba(STALE_BAND_COLORS.cruise)]);
const UNIFORMS = ["u_now", "u_swap", "u_half", "u_mppSeed", "u_keep", "u_viewportPx", "u_colors", "u_atlas", "u_alpha", "u_projection_matrix", "u_projection_tile_mercator_coords", "u_projection_clipping_plane", "u_projection_transition", "u_projection_fallback_matrix"] as const;

type Picture = Pick<ImageData, "width" | "data">;
/** square pictures of one size, side by side in one */
export function sideBySide(pictures: readonly Picture[]): { size: number; px: Uint8Array } {
  const size = pictures[0].width, n = pictures.length, px = new Uint8Array(size * size * n * 4);
  pictures.forEach((img, at) => { for (let y = 0; y < size; y++) px.set(img.data.subarray(y * size * 4, (y + 1) * size * 4), (y * size * n + at * size) * 4); });
  return { size, px };
}
/** the four icons exactly as the website registers them: distance fields, the edge at alpha 0.75 (lib/mapIcons.ts) */
function atlas(): { size: number; px: Uint8Array } {
  const pictures: ImageData[] = [];
  registerIcons({
    hasImage: (name: string) => !FLEET_ICONS.includes(name),
    addImage: (name: string, img: ImageData) => { pictures[FLEET_ICONS.indexOf(name)] = img; },
  });
  return sideBySide(pictures);
}

export class FleetLayer implements CustomLayerInterface {
  readonly id = "fleet"; readonly type = "custom" as const; readonly renderingMode = "2d" as const;
  private map: MlMap | null = null;
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private variant = "";
  private u = {} as Record<(typeof UNIFORMS)[number], WebGLUniformLocation | null>;
  private a = { c: -1, pos: -1, misc: -1, time: -1 };
  private quad: WebGLBuffer | null = null;
  private buf: WebGLBuffer | null = null;
  private tex: WebGLTexture | null = null;
  private frame: FleetFrame | null = null;
  private dirty = false;
  private failed = 0;
  /** 1, or less while one plane is selected and the others step back */
  private strength = 1; private strengthTo = 1; private strengthAt = 0;
  private readonly fp = new FrameProjection(); private readonly clip = new Float32Array(4);
  /** now: seconds on the clock the fleet was packed with */
  constructor(private now: () => number) {}

  setFrame(f: FleetFrame): void { this.frame = f; this.dirty = true; this.failed = 0; this.map?.triggerRepaint(); }
  /** one plane is selected: the rest fade back */
  stepBack(on: boolean): void { this.strength = this.strengthNow(); this.strengthTo = on ? 0.3 : 1; this.strengthAt = this.now(); this.map?.triggerRepaint(); }
  private strengthNow(): number { return this.strength + (this.strengthTo - this.strength) * Math.min(1, Math.max(0, (this.now() - this.strengthAt) / 0.3)); }
  get seq(): number { return this.frame?.seq ?? 0; }
  /** is a correction still being eased in (so every frame counts)? */
  easing(): boolean { const t = this.now(); return (!!this.frame && t - this.frame.at < FLEET_EASE_SEC) || t - this.strengthAt < 0.35; }

  onAdd(map: MlMap, gl: WebGLRenderingContext | WebGL2RenderingContext): void { this.map = map; this.gl = gl as WebGL2RenderingContext; this.forget(); }
  onRemove(): void { this.drop(); this.map = null; }
  dispose(): void { this.drop(); this.map = null; this.gl = null; }
  private forget(): void { this.program = null; this.variant = ""; this.quad = this.buf = null; this.tex = null; this.dirty = !!this.frame; }
  private drop(): void {
    const gl = this.gl;
    try { if (gl) { gl.deleteProgram(this.program); gl.deleteBuffer(this.quad); gl.deleteBuffer(this.buf); gl.deleteTexture(this.tex); } } catch (e) { console.warn("planes: the graphics context was already gone", e); }
    this.forget();
  }

  render(gl: WebGLRenderingContext | WebGL2RenderingContext, args: CustomRenderMethodInput): void {
    if (!this.map) return;
    // also with no planes to draw: the names over the map are placed with it
    const pd = args.defaultProjectionData; this.fp.capture(pd as Parameters<FrameProjection["capture"]>[0], customLayerTransition(this.map, pd)); this.clip.set(pd.clippingPlane as number[]);
    if (!this.frame?.count || this.failed > 4) return;
    try { this.draw(gl as WebGL2RenderingContext, args); }
    catch (e) { this.failed++; this.drop(); console.error("planes: drawing failed, starting it again", e); }
  }
  private draw(gl: WebGL2RenderingContext, args: CustomRenderMethodInput): void {
    const map = this.map!, f = this.frame!, zoom = map.getZoom(), sd = args.shaderData, pd = args.defaultProjectionData;
    if (!this.program || this.variant !== sd.variantName) this.compile(gl, sd.vertexShaderPrelude, sd.define, sd.variantName);
    if (!this.quad) { this.quad = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.quad); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW); }
    if (!this.buf) this.buf = gl.createBuffer();
    const u = this.u, t = customLayerTransition(map, pd), w = gl.drawingBufferWidth || 1, h = gl.drawingBufferHeight || 1, ratio = w / (map.getCanvas().clientWidth || w);
    gl.useProgram(this.program);
    gl.activeTexture(gl.TEXTURE0);
    if (!this.tex) {
      this.tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, this.tex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
      const { size, px } = atlas();
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, size * FLEET_ICONS.length, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, 1); gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    } else gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.uniform1i(u.u_atlas, 0);
    gl.uniformMatrix4fv(u.u_projection_matrix, false, pd.mainMatrix as Float32Array);
    gl.uniform4fv(u.u_projection_tile_mercator_coords, pd.tileMercatorCoords as number[]);
    gl.uniform4fv(u.u_projection_clipping_plane, pd.clippingPlane as number[]);
    gl.uniform1f(u.u_projection_transition, t);
    gl.uniformMatrix4fv(u.u_projection_fallback_matrix, false, pd.fallbackMatrix as Float32Array);
    gl.uniform1f(u.u_now, this.now()); gl.uniform1f(u.u_swap, f.at);
    gl.uniform1f(u.u_mppSeed, seedMetresPerDevicePixel(map, w, zoom)); gl.uniform1f(u.u_keep, keepShare(zoom));
    gl.uniform2f(u.u_viewportPx, w, h); gl.uniform4fv(u.u_colors, COLORS);

    const on = (loc: number, size: number, stride: number, off: number, div: number) => { if (loc < 0) return; gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, off); gl.vertexAttribDivisor(loc, div); };
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad); on(this.a.c, 2, 0, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    if (this.dirty) { gl.bufferData(gl.ARRAY_BUFFER, f.inst, gl.DYNAMIC_DRAW); this.dirty = false; }
    const S = PLANE_STRIDE * 4; on(this.a.pos, 4, S, 0, 1); on(this.a.misc, 4, S, 16, 1); on(this.a.time, 3, S, 32, 1);
    gl.disable(gl.CULL_FACE); gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    // the 3D shapes take over from here on
    if (zoom < AIR_3D_MIN_ZOOM) { gl.uniform1f(u.u_alpha, this.strengthNow()); gl.uniform1f(u.u_half, (iconPx(zoom) / 2) * ratio); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, f.count); }
    // leave MapLibre's own state as it was
    for (const loc of Object.values(this.a)) if (loc >= 0) { gl.vertexAttribDivisor(loc, 0); gl.disableVertexAttribArray(loc); }
  }
  private compile(gl: WebGL2RenderingContext, prelude: string, define: string, variant: string): void {
    if (this.program) gl.deleteProgram(this.program);
    const p = gl.createProgram()!;
    for (const [type, src] of [[gl.VERTEX_SHADER, FLEET_VERT(prelude, define)], [gl.FRAGMENT_SHADER, FLEET_FRAG]] as const) {
      const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(`shader: ${gl.getShaderInfoLog(s)}`);
      gl.attachShader(p, s); gl.deleteShader(s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`link: ${gl.getProgramInfoLog(p)}`);
    this.program = p; this.variant = variant;
    for (const n of UNIFORMS) this.u[n] = gl.getUniformLocation(p, n);
    this.a = { c: gl.getAttribLocation(p, "a_c"), pos: gl.getAttribLocation(p, "a_pos"), misc: gl.getAttribLocation(p, "a_misc"), time: gl.getAttribLocation(p, "a_time") };
  }

  /** where a spot on the ground was in the last drawn frame; null when it is behind the camera or the globe */
  spot(mx: number, my: number, w: number, h: number): { x: number; y: number } | null {
    if (!this.fp.valid) return null;
    if (this.fp.t > 0 && this.clip[3] < 0) { // the shader's own test for the far side
      const k = -1 / this.clip[3], c = [this.clip[0] * k, this.clip[1] * k, this.clip[2] * k], p = mercatorToSphere(mx, my, 0), v = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
      const t = -(c[0] * v[0] + c[1] * v[1] + c[2] * v[2]) / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
      if (t > 0 && t < 1 && Math.hypot(c[0] + t * v[0], c[1] + t * v[1], c[2] + t * v[2]) < 0.999) return null;
    }
    return projectFrameToScreen(this.fp, mx, my, 0, w, h);
  }

  /** the drawn plane nearest a tap, as an index into the last frame, or -1 */
  pick(x: number, y: number, tol: number): number {
    const f = this.frame, map = this.map;
    if (!f || !map || !this.fp.valid) return -1;
    const el = map.getCanvas(), w = el.clientWidth || 1, h = el.clientHeight || 1, keep = keepShare(map.getZoom()), now = this.now();
    // only this side of the globe: near the point under the finger
    const at = map.unproject([x, y]), rad = Math.PI / 180, unit = (lat: number, lon: number) => [Math.cos(lat * rad) * Math.cos(lon * rad), Math.cos(lat * rad) * Math.sin(lon * rad), Math.sin(lat * rad)];
    const c = unit(at.lat, at.lng);
    let best = -1, bd = tol;
    for (let i = 0; i < f.count; i++) {
      if (f.inst[i * PLANE_STRIDE + 5] >= keep) continue;
      const p = drawnAt(f.inst, i, now, f.at), s = projectFrameToScreen(this.fp, p.x, p.y, 0, w, h);
      if (!s) continue;
      const d = Math.hypot(s.x - x, s.y - y);
      if (d >= bd) continue;
      const v = unit((2 * Math.atan(Math.exp(Math.PI * (1 - 2 * p.y))) - Math.PI / 2) / rad, p.x * 360 - 180);
      if (v[0] * c[0] + v[1] * c[1] + v[2] * c[2] < 0.7) continue;
      best = i; bd = d;
    }
    return best;
  }
}
/** Law IV budget: 25,000 planes at 44 bytes, and one 160 by 40 texture */
export const maxFeatures = 25_000;
export const vramBudget = 2;
