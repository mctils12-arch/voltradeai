// CableDepthView - with the ocean drained and the cables on: the sea put back
// as clear glass at its real level, each cable on the sea floor below it, a
// faint wall from the surface down to the cable, and the depth in words.
//
// One custom layer in the map's own 3D pass, tested against the terrain's
// depth, so islands stand up through the water. Labels are Canvas 2D.
//
// Law I: geometry is rebuilt in the frame loop, only after the view has moved
// a good part of its own size or new floor tiles have landed; a still map draws
// nothing. Law IV: at most MAX_SAMPLES points; dispose() frees everything.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { surfacePixelRatio } from "../deviceTier.ts";
import { groundElevationPeek, prefetchElevation } from "../elevation.ts";
import { FrameProjection, VT_PROJECT_3D_GLSL, customLayerTransition, projectFrameToScreen } from "../glElev.ts";
import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { getUnits } from "../units.ts";
import { MAX_SAMPLES, MIN_DEPTH_M, depthFade, depthMarks, depthText, runsInView, type CableLine, type DepthMark } from "./cableDepthModel.ts";

export const CABLE_DEPTH_LAYER_ID = "cable-depth-view";
export const maxFeatures = MAX_SAMPLES;
export const vramBudget = 8; // MB
const REBUILD_MS = 250;
const MISSING_MS = 1000; // while floor tiles are still on their way
const SEA_CELLS = 40;
const STRIDE = 11; // pos xyz, other xyz, side, rgba
const CABLE = [0.30, 0.95, 1.0] as const;

const LINE_VERT = `
in vec3 a_pos; in vec3 a_other; in float a_side; in vec4 a_color;
uniform vec2 u_size; uniform float u_px;
out vec4 v_color;
void main() {
  vec4 p = vtProject3D(a_pos.xy, a_pos.z);
  if (a_side != 0.0) {
    vec4 q = vtProject3D(a_other.xy, a_other.z);
    vec2 d = (q.xy / max(q.w, 1e-6) - p.xy / max(p.w, 1e-6)) * u_size;
    float l = length(d);
    vec2 n = l > 1e-4 ? vec2(-d.y, d.x) / l : vec2(0.0, 1.0);
    p.xy += n * a_side * u_px * 2.0 / u_size * p.w;
  }
  v_color = a_color;
  gl_Position = p;
}`;
const LINE_FRAG = `#version 300 es
precision highp float;
in vec4 v_color; uniform float u_alpha; out vec4 o;
void main() { o = vec4(v_color.rgb, 1.0) * v_color.a * u_alpha; }`;
const SEA_VERT = `
in vec2 a_uv;
uniform vec4 u_rect; // centre xy, half size xy, mercator
out vec2 v_uv; out float v_w;
void main() {
  v_uv = a_uv;
  gl_Position = vtProject3D(u_rect.xy + a_uv * u_rect.zw, 0.0);
  v_w = gl_Position.w;
}`;
// clear water: thin where you look down into it, a soft sheen toward the horizon
const SEA_FRAG = `#version 300 es
precision highp float;
in vec2 v_uv; in float v_w; uniform float u_alpha; uniform float u_mid; uniform float u_waves; out vec4 o;
float hash(vec2 p) { p = fract(p * vec2(0.1031, 0.1030)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x * 57.0); }
float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
void main() {
  float far = smoothstep(0.75, 2.4, v_w / u_mid);
  vec2 p = v_uv * u_waves;
  float wave = noise(p * vec2(0.9, 3.4));
  float glint = smoothstep(0.50, 0.95, wave) * (1.0 - 0.7 * far);
  float edge = 1.0 - smoothstep(0.82, 1.0, length(v_uv));
  float a = (mix(0.26, 0.66, far) + glint * 0.05) * edge * u_alpha;
  vec3 c = mix(vec3(0.05, 0.30, 0.50), vec3(0.36, 0.60, 0.80), far * 0.8) + glint * 0.16;
  o = vec4(c * a, a);
}`;

interface Prog { program: WebGLProgram; at: Record<string, WebGLUniformLocation | null> }

export class CableDepthView implements CustomLayerInterface {
  readonly id = CABLE_DEPTH_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "3d" as const;

  private readonly map: MapLibreMap;
  private readonly lines: readonly CableLine[];
  private readonly labels: HTMLCanvasElement;
  private readonly unregister: Array<() => void> = [];
  private readonly proj = new FrameProjection();
  private gl: WebGL2RenderingContext | null = null;
  private variant = "";
  private line: Prog | null = null;
  private sea: Prog | null = null;
  private buf: WebGLBuffer | null = null;
  private seaBuf: WebGLBuffer | null = null;
  private data: Float32Array = new Float32Array(0);
  private upload = false;
  private wallVerts = 0;
  private marks: DepthMark[] = [];
  private exag = 1;
  private built: { lon: number; lat: number; zoom: number; exag: number; missing: number } | null = null;
  private builtAt = -1e9;
  private labelKey = "";
  private disposed = false;
  samples = 0;
  error: string | null = null;

  constructor(o: { map: MapLibreMap; lines: readonly CableLine[]; loop?: FrameLoop }) {
    this.map = o.map; this.lines = o.lines;
    this.labels = document.createElement("canvas");
    this.labels.className = "vt-cable-depth";
    this.labels.setAttribute("aria-hidden", "true");
    Object.assign(this.labels.style, { position: "absolute", left: "0", top: "0", width: "100%", height: "100%", pointerEvents: "none" });
    this.map.getCanvas().insertAdjacentElement("afterend", this.labels);
    this.unregister.push(
      (o.loop ?? frameCore()).register(() => this.tick(), PRIORITY.STREAM, { label: "cableDepth.build" }),
      registerLayer({ id: CABLE_DEPTH_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  state(): { samples: number; marks: number; missing: number; error: string | null } {
    return { samples: this.samples, marks: this.marks.length, missing: this.built?.missing ?? -1, error: this.error };
  }

  onAdd(_map: MapLibreMap, gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    this.gl = gl as WebGL2RenderingContext;
    this.buf = gl.createBuffer(); this.seaBuf = gl.createBuffer();
    const cell: number[] = [];
    for (let y = 0; y < SEA_CELLS; y++) for (let x = 0; x < SEA_CELLS; x++) {
      const a = (x / SEA_CELLS) * 2 - 1, b = ((x + 1) / SEA_CELLS) * 2 - 1, c = (y / SEA_CELLS) * 2 - 1, d = ((y + 1) / SEA_CELLS) * 2 - 1;
      cell.push(a, c, b, c, a, d, a, d, b, c, b, d);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.seaBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cell), gl.STATIC_DRAW);
  }

  /** how far around the middle of the view the water and the cables reach, km */
  private reachKm(zoom: number, lat: number): number {
    const perPx = (40075 * Math.cos((lat * Math.PI) / 180)) / (512 * 2 ** zoom), el = this.map.getContainer();
    return Math.max(el.clientWidth, el.clientHeight) * perPx * 1.6;
  }

  private tick(): void {
    if (this.disposed) return;
    const now = performance.now();
    if (now - this.builtAt < REBUILD_MS) return;
    const c = this.map.getCenter(), zoom = this.map.getZoom(), b = this.built, reach = this.reachKm(zoom, c.lat);
    const exag = (this.map.getTerrain() as { exaggeration?: number } | null)?.exaggeration ?? 0;
    if (depthFade(zoom) <= 0 || !(exag > 0)) return;
    const moved = !b || b.exag !== exag || Math.abs(b.zoom - zoom) > 0.35 || Math.hypot(b.lon - c.lng, b.lat - c.lat) * 111 > reach * 0.25;
    if (!moved && (!b.missing || now - this.builtAt < MISSING_MS)) return;
    this.builtAt = now;
    this.build(c.lng, c.lat, zoom, reach, exag);
    if (moved || this.built!.missing !== b?.missing) this.map.triggerRepaint();
  }

  private build(lon: number, lat: number, zoom: number, reach: number, exag: number): void {
    const runs = runsInView(this.lines, { lon, lat, radiusKm: reach }, Math.max(0.4, reach / 140));
    const pts = runs.flatMap((r) => Array.from(r.lon, (x, i) => ({ lon: x, lat: r.lat[i] })));
    prefetchElevation(pts, { center: { lon, lat }, max: 40 });
    let missing = 0;
    const floors = runs.map((r) => Array.from(r.lon, (x, i) => { const e = groundElevationPeek(x, r.lat[i]); if (e === null) missing++; return e ?? NaN; }));
    const wall: number[] = [], ribbon: number[] = [];
    const vert = (out: number[], p: readonly number[], q: readonly number[], side: number, rgb: readonly number[], a: number): void => { out.push(p[0], p[1], p[2], q[0], q[1], q[2], side, rgb[0], rgb[1], rgb[2], a); };
    const strip = (p: readonly number[], q: readonly number[], rgb: readonly number[], a: number, w: number): void => {
      vert(ribbon, p, q, w, rgb, a); vert(ribbon, p, q, -w, rgb, a); vert(ribbon, q, p, -w, rgb, a);
      vert(ribbon, q, p, -w, rgb, a); vert(ribbon, p, q, -w, rgb, a); vert(ribbon, q, p, w, rgb, a);
    };
    runs.forEach((r, k) => {
      for (let i = 0; i + 1 < r.lon.length; i++) {
        const a = floors[k][i], b = floors[k][i + 1];
        if (!(a < 0) || !(b < 0)) continue;
        const m = lonLatToMercator(r.lon[i], r.lat[i]), n = lonLatToMercator(r.lon[i + 1], r.lat[i + 1]);
        const lift = 12 * exag, pa = [m.x, m.y, a * exag + lift], pb = [n.x, n.y, b * exag + lift], ta = [m.x, m.y, 0], tb = [n.x, n.y, 0];
        strip(pa, pb, CABLE, 1, 1);
        if (-a < MIN_DEPTH_M || -b < MIN_DEPTH_M) continue;
        strip(ta, tb, [0.85, 0.96, 1], 0.5, 0.35); // the waterline over the cable
        const lo = 0.46, hi = 0.16;
        vert(wall, ta, ta, 0, CABLE, hi); vert(wall, tb, tb, 0, CABLE, hi); vert(wall, pa, pa, 0, CABLE, lo);
        vert(wall, pa, pa, 0, CABLE, lo); vert(wall, tb, tb, 0, CABLE, hi); vert(wall, pb, pb, 0, CABLE, lo);
      }
    });
    this.marks = depthMarks(runs, floors, reach / 9);
    for (const d of this.marks) { const m = lonLatToMercator(d.lon, d.lat); strip([m.x, m.y, 0], [m.x, m.y, -d.depthM * exag], [0.92, 0.97, 1], 0.75, 0.5); }
    this.data = Float32Array.from(wall.concat(ribbon));
    this.wallVerts = wall.length / STRIDE;
    this.upload = true;
    this.samples = pts.length;
    this.exag = exag;
    this.built = { lon, lat, zoom, exag, missing };
    this.labelKey = "";
  }

  private compile(gl: WebGL2RenderingContext, prelude: string, define: string): void {
    const make = (vert: string, frag: string, names: readonly string[]): Prog => {
      const p = gl.createProgram()!;
      for (const [type, src] of [[gl.VERTEX_SHADER, `#version 300 es\n${prelude}\n${define}\n${VT_PROJECT_3D_GLSL}\n${vert}`], [gl.FRAGMENT_SHADER, frag]] as const) {
        const s = gl.createShader(type)!;
        gl.shaderSource(s, src); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(`cable depth shader: ${gl.getShaderInfoLog(s)}`);
        gl.attachShader(p, s); gl.deleteShader(s);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`cable depth program: ${gl.getProgramInfoLog(p)}`);
      return { program: p, at: Object.fromEntries([...names, "u_projection_matrix", "u_projection_fallback_matrix", "u_projection_transition", "u_projection_tile_mercator_coords", "u_projection_clipping_plane"].map((n) => [n, gl.getUniformLocation(p, n)])) };
    };
    for (const p of [this.line, this.sea]) if (p) gl.deleteProgram(p.program);
    this.line = make(LINE_VERT, LINE_FRAG, ["u_size", "u_px", "u_alpha"]);
    this.sea = make(SEA_VERT, SEA_FRAG, ["u_rect", "u_alpha", "u_mid", "u_waves"]);
  }

  render(raw: WebGLRenderingContext | WebGL2RenderingContext, args: CustomRenderMethodInput): void {
    const gl = raw as WebGL2RenderingContext;
    if (this.disposed || this.error) return;
    const alpha = this.map.getTerrain() ? depthFade(this.map.getZoom()) : 0;
    if (alpha <= 0 || !this.built) { this.drawLabels(0); return; }
    const sd = args.shaderData, pd = args.defaultProjectionData;
    try { if (this.variant !== sd.variantName) { this.compile(gl, sd.vertexShaderPrelude, sd.define); this.variant = sd.variantName; } } catch (e) { this.error = String(e); console.warn("[VT] cable depth:", e); return; }
    this.proj.capture(pd, customLayerTransition(this.map, pd));
    const use = (p: Prog): void => {
      gl.useProgram(p.program);
      gl.uniformMatrix4fv(p.at.u_projection_matrix, false, this.proj.main);
      if (p.at.u_projection_fallback_matrix) gl.uniformMatrix4fv(p.at.u_projection_fallback_matrix, false, this.proj.fallback);
      if (p.at.u_projection_transition) gl.uniform1f(p.at.u_projection_transition, this.proj.t);
      if (p.at.u_projection_tile_mercator_coords) gl.uniform4fv(p.at.u_projection_tile_mercator_coords, pd.tileMercatorCoords);
      if (p.at.u_projection_clipping_plane) gl.uniform4fv(p.at.u_projection_clipping_plane, pd.clippingPlane);
      gl.uniform1f(p.at.u_alpha, alpha);
    };
    const el = this.map.getContainer(), w = el.clientWidth, h = el.clientHeight, b = this.built;
    gl.bindVertexArray(null);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.CULL_FACE); gl.disable(gl.STENCIL_TEST);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(false);
    const range = (this.map as unknown as { painter?: { depthRangeFor3D?: [number, number] } }).painter?.depthRangeFor3D ?? [0, 1];
    gl.depthRange(range[0], range[1]);

    if (this.data.length) {
      use(this.line!);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
      if (this.upload) { gl.bufferData(gl.ARRAY_BUFFER, this.data, gl.DYNAMIC_DRAW); this.upload = false; }
      gl.uniform2f(this.line!.at.u_size, w, h);
      const on = this.attribs(gl, this.line!.program, [["a_pos", 3], ["a_other", 3], ["a_side", 1], ["a_color", 4]], STRIDE);
      const total = this.data.length / STRIDE, cables = total - this.wallVerts;
      if (this.wallVerts) gl.drawArrays(gl.TRIANGLES, 0, this.wallVerts);
      // the cable: a soft glow that shows through hills, then the bright line where nothing is in the way
      gl.disable(gl.DEPTH_TEST);
      gl.uniform1f(this.line!.at.u_px, 4.5); gl.uniform1f(this.line!.at.u_alpha, alpha * 0.16); gl.drawArrays(gl.TRIANGLES, this.wallVerts, cables);
      gl.uniform1f(this.line!.at.u_px, 1.4); gl.uniform1f(this.line!.at.u_alpha, alpha * 0.30); gl.drawArrays(gl.TRIANGLES, this.wallVerts, cables);
      gl.enable(gl.DEPTH_TEST);
      gl.uniform1f(this.line!.at.u_alpha, alpha); gl.drawArrays(gl.TRIANGLES, this.wallVerts, cables);
      for (const i of on) gl.disableVertexAttribArray(i);
    }

    // the sea surface last: everything below it is seen through it
    use(this.sea!);
    const c = this.map.getCenter(), m = lonLatToMercator(c.lng, c.lat), half = (this.reachKm(b.zoom, b.lat) * 2.2) / (40075 * Math.cos((c.lat * Math.PI) / 180));
    gl.bindBuffer(gl.ARRAY_BUFFER, this.seaBuf);
    const on = this.attribs(gl, this.sea!.program, [["a_uv", 2]], 2);
    gl.uniform4f(this.sea!.at.u_rect, m.x, m.y, half, half);
    gl.uniform1f(this.sea!.at.u_mid, this.midW(m.x, m.y));
    gl.uniform1f(this.sea!.at.u_waves, 260);
    gl.drawArrays(gl.TRIANGLES, 0, SEA_CELLS * SEA_CELLS * 6);
    for (const i of on) gl.disableVertexAttribArray(i);
    gl.depthRange(0, 1);
    this.drawLabels(alpha);
  }

  /** the middle of the view's own depth, so the sheen starts beyond it at any zoom */
  private midW(x: number, y: number): number {
    const M = this.proj.t > 0 && this.proj.t < 0.999 ? null : this.proj.main;
    if (!M) { const F = this.proj.fallback; return Math.abs(F[3] * x + F[7] * y + F[15]) || 1; }
    if (this.proj.t === 0) return Math.abs(M[3] * x + M[7] * y + M[15]) || 1;
    const sx = x * Math.PI * 2 + Math.PI, sy = 2 * Math.atan(Math.exp(Math.PI - y * Math.PI * 2)) - Math.PI / 2, l = Math.cos(sy);
    return Math.abs(M[3] * Math.sin(sx) * l + M[7] * Math.sin(sy) + M[11] * Math.cos(sx) * l + M[15]) || 1;
  }

  private attribs(gl: WebGL2RenderingContext, program: WebGLProgram, list: ReadonlyArray<readonly [string, number]>, stride: number): number[] {
    const on: number[] = [];
    let at = 0;
    for (const [name, size] of list) {
      const i = gl.getAttribLocation(program, name);
      if (i >= 0) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, size, gl.FLOAT, false, stride * 4, at * 4); gl.vertexAttribDivisor(i, 0); on.push(i); }
      at += size;
    }
    return on;
  }

  private drawLabels(alpha: number): void {
    const el = this.map.getContainer(), w = el.clientWidth, h = el.clientHeight, dpr = surfacePixelRatio();
    let key = `${w},${h},${alpha.toFixed(2)},${getUnits()}`;
    if (alpha > 0) for (let i = 0; i < 16; i++) key += `,${this.proj.main[i]}`;
    if (key === this.labelKey) return;
    this.labelKey = key;
    const cw = Math.round(w * dpr), ch = Math.round(h * dpr);
    if (this.labels.width !== cw || this.labels.height !== ch) { this.labels.width = cw; this.labels.height = ch; }
    const ctx = this.labels.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (alpha <= 0) return;
    ctx.globalAlpha = alpha; ctx.textBaseline = "middle"; ctx.textAlign = "center"; ctx.lineJoin = "round";
    const units = getUnits(), named = new Set<string>(), taken: Array<[number, number, number, number]> = [];
    for (const d of this.marks) {
      const m = lonLatToMercator(d.lon, d.lat), top = projectFrameToScreen(this.proj, m.x, m.y, 0, w, h), foot = projectFrameToScreen(this.proj, m.x, m.y, -d.depthM * this.exag, w, h);
      if (!top || !foot || foot.x < 40 || foot.x > w - 40 || top.y < 30 || foot.y > h - 20) continue;
      const lines = d.name && !named.has(d.name) ? [d.name, depthText(d.depthM, units)] : [depthText(d.depthM, units)];
      ctx.font = "600 12px Inter, system-ui, sans-serif";
      const tw = Math.max(...lines.map((t) => ctx.measureText(t).width)), y = top.y - 8 - lines.length * 14;
      const box: [number, number, number, number] = [top.x - tw / 2 - 6, y, top.x + tw / 2 + 6, top.y];
      if (taken.some((t) => t[0] < box[2] && t[2] > box[0] && t[1] < box[3] && t[3] > box[1])) continue;
      taken.push(box); named.add(d.name); // each cable's name once, on the first mark that shows
      ctx.fillStyle = "rgba(232,244,255,0.95)";
      ctx.beginPath(); ctx.arc(top.x, top.y, 2, 0, 7); ctx.fill();
      ctx.fillStyle = "#4df2ff"; ctx.beginPath(); ctx.arc(foot.x, foot.y, 3.2, 0, 7); ctx.fill();
      lines.forEach((t, i) => {
        ctx.font = i === lines.length - 1 ? "600 12px Inter, system-ui, sans-serif" : "11px Inter, system-ui, sans-serif";
        ctx.lineWidth = 3.5; ctx.strokeStyle = "rgba(4,10,20,0.85)"; ctx.strokeText(t, top.x, y + 7 + i * 14);
        ctx.fillStyle = i === lines.length - 1 ? "#ffffff" : "#a9ecff"; ctx.fillText(t, top.x, y + 7 + i * 14);
      });
    }
    ctx.globalAlpha = 1;
  }

  /** Law IV teardown: idempotent. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const u of this.unregister.splice(0)) u();
    try { if (this.map.getLayer(this.id)) this.map.removeLayer(this.id); } catch (e) { void e; /* the map went first */ }
    const gl = this.gl;
    if (gl) { for (const p of [this.line, this.sea]) if (p) gl.deleteProgram(p.program); gl.deleteBuffer(this.buf); gl.deleteBuffer(this.seaBuf); }
    this.line = this.sea = null; this.gl = null;
    this.labels.remove();
    this.data = new Float32Array(0);
  }
}
