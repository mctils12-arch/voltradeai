// The airspace gas on the graphics chip.
//
//  prerender: every shelf's sides are added up into a small picture of "km
//             looked through", one channel a kind. Skipped while the camera and
//             the ground stand still, so a resting map redrawn for a moving
//             plane costs one plain picture.
//  render:    that picture tints the map, then the shelves' edges are drawn at
//             the window's own sharpness on top.
//
// Law IV: gasMegabytes() on the chip, dispose() frees the lot. A lost context
// drops the handles and the next frame makes them again from the corners.

import type { CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { craftShaderKind } from "../models/programCache.ts";
import { FrameProjection, customLayerTransition, inDoubles, projectFrameToScreen } from "../glElev.ts";
import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { EDGE_FRAG, EDGE_VERT, LAY_FRAG, LAY_VERT, THROUGH_FRAG, TINT_FRAG, TOP_VERT, WALL_VERT } from "./gasShader.ts";
import { GAS_STRIDE, NOISE_N, flatRays, gasBoxes, gasGeometry, gasNoise, gasOrder, globeRays, insideOf, runShows, standOf, type GasBoxes, type GasGeometry, type GasRays, type GasRun, type GasShelf } from "./gasModel.ts";

type Gl = WebGL2RenderingContext;
interface Pass { p: WebGLProgram; u: (n: string) => WebGLUniformLocation | null }

/** the most pixels the see-through picture has: a phone's window whole, a computer's at about half */
export const GAS_PIXELS = 420_000;
/** MB on the chip: 20 bytes a corner, 4 an index, 8 a pixel of each of the two pictures, the noise */
export const gasMegabytes = (corners: number, indices: number): number => (corners * GAS_STRIDE * 4 + indices * 4 + GAS_PIXELS * 16 + NOISE_N ** 3 * 1.15) / 2 ** 20;
/** after this many failed frames it stops trying; the map goes on */
const MAX_ERRORS = 5;

export interface GasLook { colors: readonly [string, string, string, string]; /** how thick each kind's gas is */ dense: readonly [number, number, number, number] }

const rgb = (h: string): [number, number, number] => { const n = parseInt(h.slice(1), 16); return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255]; };

interface TerrainInside { getFramebuffer?: (k: string) => { colorAttachment?: { get?: () => WebGLTexture | null } } }
interface MapInside { terrain?: TerrainInside | null; painter?: { terrainFacilitator?: { renderTime?: number } } }

export class GasMesh {
  readonly frameProj = new FrameProjection();
  renderErrors = 0;
  lastError: string | null = null;
  /** how often the see-through picture was made, and how often it was only laid down again */
  made = 0; laid = 0;

  private geo: GasGeometry | null = null;
  private boxes: GasBoxes | null = null;
  private gl: Gl | null = null;
  private passes: { top: Pass; wall: Pass; tint: Pass; lay: Pass; edge: Pass } | null = null;
  private vbo: WebGLBuffer | null = null; private ibo: WebGLBuffer | null = null;
  private vaoTop: WebGLVertexArrayObject | null = null; private vaoEdge: WebGLVertexArrayObject | null = null; private vaoNone: WebGLVertexArrayObject | null = null;
  /** km looked through, and the gas as it is laid down */
  private pics: { tex: WebGLTexture; fbo: WebGLFramebuffer }[] = [];
  private noise: WebGLTexture | null = null;
  private seen: GasRun[] = [];
  /** km up; a transition area's fade */
  private upKm = 0; private faint = 1;
  private pw = 0; private ph = 0;
  private dirty = true; private key = ""; private disposed = false;
  private readonly inside = new Float32Array(5);
  private g: GasRays | null = null; private f: GasRays | null = null; private t = 0; private farKm = 1000;
  private readonly colors: Float32Array;

  private readonly label: string; private readonly map: MapLibreMap; private readonly look: GasLook;
  constructor(label: string, map: MapLibreMap, look: GasLook) {
    this.label = label; this.map = map; this.look = look;
    this.colors = Float32Array.from(look.colors.flatMap(rgb));
  }

  setShelves(shelves: readonly GasShelf[]): void {
    if (this.disposed) return;
    const kept = gasOrder(shelves);
    this.geo = gasGeometry(kept); this.boxes = gasBoxes(kept);
    this.dirty = true; this.key = "";
  }
  cornerCount(): number { return this.geo?.count ?? 0; }
  triangleCount(): number { return this.geo ? this.geo.tops.length / 3 : 0; }

  /** CSS px of a place as the last frame drew it, for taps; null before the first frame or behind the camera */
  projector(): ((lon: number, lat: number, altM: number) => { x: number; y: number } | null) | null {
    if (!this.frameProj.valid) return null;
    const el = this.map.getContainer(), w = el.clientWidth || 1, h = el.clientHeight || 1;
    return (lon, lat, altM) => { const m = lonLatToMercator(lon, lat); return projectFrameToScreen(this.frameProj, m.x, m.y, altM, w, h); };
  }

  onAdd(gl: WebGLRenderingContext | Gl): void { this.gl = gl as Gl; }
  onRemove(gl: WebGLRenderingContext | Gl): void { this.drop(gl as Gl); }

  private ready(): boolean { return !this.disposed && !!this.geo && this.geo.count > 0 && this.renderErrors <= MAX_ERRORS; }

  /** the camera, and the see-through picture when it is another one */
  prerender(glIn: WebGLRenderingContext | Gl, args: CustomRenderMethodInput, alpha: number, faint = 1): void {
    if (!this.ready()) return;
    const gl = glIn as Gl;
    try {
      const raw = args.defaultProjectionData, t = customLayerTransition(this.map, raw), pd = inDoubles(this.map, raw);
      this.frameProj.capture(pd, t);
      if (alpha < 0.004) return;
      this.setup(gl, args);
      this.t = t;
      this.g = t > 0 ? globeRays(pd.mainMatrix) : null;
      this.f = t < 1 ? flatRays(t > 0 ? pd.fallbackMatrix : pd.mainMatrix) : null;
      const one = this.g ?? this.f, geo = this.geo!;
      if (!one) return;
      const at = standOf(one, !!this.g), R = 6371, up = Math.max(0, at.altM / 1000);
      // the horizon, and as far past it as something 6 km up can still show
      this.upKm = up; this.farKm = Math.sqrt(up * (2 * R + up)) + 280; this.faint = faint;
      insideOf(geo, this.boxes!, at, this.inside, faint);
      const W = gl.drawingBufferWidth, H = gl.drawingBufferHeight, el = this.map.getContainer();
      const k = Math.min(1, (el.clientWidth || W) / W, Math.sqrt(GAS_PIXELS / (W * H))), w = Math.max(8, Math.round(W * k)), h = Math.max(8, Math.round(H * k));
      const m = this.map as unknown as MapInside;
      let key = `${w},${h},${t},${faint},${m.terrain ? m.painter?.terrainFacilitator?.renderTime ?? Math.random() : 0}`;
      for (let i = 0; i < 16; i++) key += `,${pd.mainMatrix[i]}`;
      if (key === this.key) return;
      this.key = key; this.made++;
      this.seen = geo.runs.filter((r) => (!r.faint || faint > 0.004) && runShows(r, one, !!this.g));
      this.size(gl, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.pics[0].fbo);
      gl.viewport(0, 0, w, h);
      this.begin(gl);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.blendFunc(gl.ONE, gl.ONE);
      const { top, wall, tint } = this.passes!;
      gl.useProgram(top.p); this.camera(gl, top, args, w, h);
      gl.bindVertexArray(this.vaoTop);
      for (const side of [1, 0]) { gl.uniform1f(top.u("u_side"), side); gl.uniform1f(top.u("u_turn"), side ? 1 : -1); for (const [a, b] of spans(this.seen, "i0", "i1")) gl.drawElements(gl.TRIANGLES, b - a, gl.UNSIGNED_INT, a * 4); }
      gl.useProgram(wall.p); this.camera(gl, wall, args, w, h);
      gl.uniform1f(wall.u("u_turn"), 1);
      this.edges(gl);
      // and what that looks like
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.pics[1].fbo);
      gl.disable(gl.BLEND);
      gl.useProgram(tint.p); this.camera(gl, tint, args, w, h);
      gl.bindVertexArray(this.vaoNone);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_3D, this.noise); gl.uniform1i(tint.u("u_noise"), 2);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.pics[0].tex); gl.uniform1i(tint.u("u_through"), 0);
      gl.uniform4f(tint.u("u_inside"), this.inside[0], this.inside[1], this.inside[2], this.inside[3]); gl.uniform1f(tint.u("u_insideOpen"), this.inside[4]);
      gl.uniform3fv(tint.u("u_color"), this.colors); gl.uniform4f(tint.u("u_dense"), ...this.look.dense);
      // the grain keeps about the same size on the screen: two sizes of it, one fading into the other as one goes down
      const size = Math.log2(Math.min(4096, Math.max(6, this.viewKm(one, w, h) * 0.75))), lo = Math.floor(size);
      gl.uniform3f(tint.u("u_grain"), 2 ** lo, 2 ** (lo + 1), size - lo);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_3D, null);
      this.end(gl);
    } catch (e) { this.failed(gl, e); }
  }
  /** km across the window where one looks */
  private viewKm(r: GasRays, w: number, h: number): number {
    const l = (v: readonly number[]): number => Math.hypot(v[0], v[1], v[2]), down = Math.max(0.12, -(this.g ? (r.fwd[0] * r.eye[0] + r.fwd[1] * r.eye[1] + r.fwd[2] * r.eye[2]) / (l(r.fwd) * l(r.eye)) : r.fwd[2] / l(r.fwd)));
    return (2 * l(w > h ? r.right : r.up) / l(r.fwd)) * (Math.max(1, this.upKm) / down);
  }
  private edges(gl: Gl): void {
    // from a corner to the next: the run's first corner is where the buffer starts
    for (const [a, b] of spans(this.seen, "v0", "v1")) {
      if (b - a < 2) continue;
      gl.bindVertexArray(this.vaoEdge); gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      const B = GAS_STRIDE * 4, o = a * B;
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, B, o); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, B, o + 8); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, B, o + B);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, b - a - 1);
    }
  }

  render(glIn: WebGLRenderingContext | Gl, args: CustomRenderMethodInput, alpha: number): void {
    if (!this.ready() || alpha < 0.004 || !this.passes || !this.key || !(this.g ?? this.f)) return;
    const gl = glIn as Gl;
    try {
      const W = gl.drawingBufferWidth, H = gl.drawingBufferHeight, { lay, edge } = this.passes;
      this.begin(gl);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(lay.p);
      gl.bindVertexArray(this.vaoNone);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.pics[1].tex); gl.uniform1i(lay.u("u_gas"), 0);
      gl.uniform1f(lay.u("u_alpha"), alpha);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.useProgram(edge.p); this.camera(gl, edge, args, W, H);
      const one = (this.g ?? this.f)!, len = (v: readonly number[]): number => Math.hypot(v[0], v[1], v[2]);
      const css = W / (this.map.getContainer().clientWidth || W);
      gl.uniform1f(edge.u("u_pxKm"), H / 2 / (len(one.up) * one.km) / css);
      gl.uniform3fv(edge.u("u_color"), this.colors);
      gl.uniform1f(edge.u("u_faint"), this.faint);
      for (const [line, wide, strong, glow] of [[1, 1.1, 0.45, 0], [2, 1.0, 0.4, 0], [0, 1.4, 0.85, 7]] as const) {
        gl.uniform1i(edge.u("u_line"), line); gl.uniform1f(edge.u("u_wide"), wide * css); gl.uniform1f(edge.u("u_strong"), strong * alpha); gl.uniform1f(edge.u("u_glow"), glow * css);
        this.edges(gl);
      }
      this.end(gl);
      this.laid++;
    } catch (e) { this.failed(gl, e); }
  }

  // ── the parts ─────────────────────────────────────────────────────────────
  private begin(gl: Gl): void {
    for (const c of [gl.DEPTH_TEST, gl.STENCIL_TEST, gl.CULL_FACE, gl.SCISSOR_TEST]) gl.disable(c);
    gl.colorMask(true, true, true, true); gl.depthMask(false); gl.frontFace(gl.CCW);
    gl.enable(gl.BLEND); gl.blendEquation(gl.FUNC_ADD);
  }
  private end(gl: Gl): void {
    gl.bindVertexArray(null);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, null); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /** MapLibre's own matrices for the corners, and the rays read out of them for the ground */
  private camera(gl: Gl, p: Pass, args: CustomRenderMethodInput, w: number, h: number): void {
    const pd = args.defaultProjectionData, { g, f } = this, v3 = (n: string, v: readonly number[] | undefined): void => { if (v) gl.uniform3f(p.u(n), v[0], v[1], v[2]); };
    gl.uniformMatrix4fv(p.u("u_projection_matrix"), false, pd.mainMatrix as Float32List);
    gl.uniform4f(p.u("u_projection_tile_mercator_coords"), ...(pd.tileMercatorCoords as [number, number, number, number]));
    gl.uniform4f(p.u("u_projection_clipping_plane"), ...(pd.clippingPlane as [number, number, number, number]));
    gl.uniform1f(p.u("u_projection_transition"), this.t);
    gl.uniformMatrix4fv(p.u("u_projection_fallback_matrix"), false, pd.fallbackMatrix as Float32List);
    gl.uniform2f(p.u("u_size"), w, h);
    gl.uniform1f(p.u("u_t"), this.t); gl.uniform1f(p.u("u_far"), this.farKm);
    v3("u_gEye", g?.eye); v3("u_gFwd", g?.fwd); v3("u_gRight", g?.right); v3("u_gUp", g?.up);
    if (g) gl.uniform1f(p.u("u_gC"), g.eye[0] ** 2 + g.eye[1] ** 2 + g.eye[2] ** 2 - 1);
    v3("u_fFwd", f?.fwd); v3("u_fRight", f?.right); v3("u_fUp", f?.up);
    if (f) { gl.uniform1f(p.u("u_fZ"), f.eye[2]); gl.uniform2f(p.u("u_fEye"), f.eye[0], f.eye[1]); }
    gl.uniform1f(p.u("u_faint"), this.faint);
    gl.uniform2f(p.u("u_km"), g?.km ?? 1, f?.km ?? 1);
    const one = (g ?? f)!;
    gl.uniform2f(p.u("u_z"), one.z0, one.z1);
    // the 3D terrain's own depths: MapLibre keeps them for hiding labels behind hills
    let depths: WebGLTexture | null = null;
    try { depths = (this.map as unknown as MapInside).terrain?.getFramebuffer?.("depth")?.colorAttachment?.get?.() ?? null; } catch (e) { this.lastError = `terrain depths: ${String(e)}`; }
    gl.uniform1i(p.u("u_terrain"), depths ? 1 : 0); gl.uniform1i(p.u("u_depths"), 1);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, depths); gl.activeTexture(gl.TEXTURE0);
  }

  private pass(gl: Gl, vert: string, frag: string): Pass {
    const p = gl.createProgram()!;
    for (const [type, src] of [[gl.VERTEX_SHADER, vert], [gl.FRAGMENT_SHADER, frag]] as const) {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(p, s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(`${this.label}: ${gl.getShaderInfoLog(s)}`);
      gl.deleteShader(s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(`${this.label}: ${gl.getProgramInfoLog(p)}`);
    const known = new Map<string, WebGLUniformLocation | null>();
    return { p, u: (n) => { let u = known.get(n); if (u === undefined) { u = gl.getUniformLocation(p, n); known.set(n, u); } return u; } };
  }

  private setup(gl: Gl, args: CustomRenderMethodInput): void {
    if (!this.passes) {
      const sd = craftShaderKind(gl, this.map, args.shaderData), at = [sd.vertexShaderPrelude, sd.define] as const;
      if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float")) throw new Error(`${this.label}: no half float pictures`);
      this.passes = { top: this.pass(gl, TOP_VERT(...at), THROUGH_FRAG), wall: this.pass(gl, WALL_VERT(...at), THROUGH_FRAG), tint: this.pass(gl, LAY_VERT, TINT_FRAG), lay: this.pass(gl, LAY_VERT, LAY_FRAG), edge: this.pass(gl, EDGE_VERT(...at), EDGE_FRAG) };
    }
    if (!this.vbo) {
      this.vbo = gl.createBuffer(); this.ibo = gl.createBuffer(); this.vaoTop = gl.createVertexArray(); this.vaoEdge = gl.createVertexArray(); this.vaoNone = gl.createVertexArray();
      const B = GAS_STRIDE * 4;
      for (const [vao, by] of [[this.vaoTop, 0], [this.vaoEdge, 1]] as const) {
        gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
        const put = (loc: number, n: number, off: number): void => { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, n, gl.FLOAT, false, B, off); gl.vertexAttribDivisor(loc, by); };
        put(0, 2, 0); put(1, 3, 8);
        if (by) put(2, 2, B); else gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
      }
      gl.bindVertexArray(null); this.dirty = true;
    }
    if (this.dirty && this.geo) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo); gl.bufferData(gl.ARRAY_BUFFER, this.geo.corners, gl.STATIC_DRAW);
      gl.bindVertexArray(this.vaoTop); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.geo.tops, gl.STATIC_DRAW); gl.bindVertexArray(null);
      this.dirty = false; this.key = "";
    }
  }

  private size(gl: Gl, w: number, h: number): void {
    gl.activeTexture(gl.TEXTURE0); gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    if (!this.noise) {
      this.noise = gl.createTexture(); gl.bindTexture(gl.TEXTURE_3D, this.noise);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, NOISE_N, NOISE_N, NOISE_N, 0, gl.RED, gl.UNSIGNED_BYTE, gasNoise());
      gl.generateMipmap(gl.TEXTURE_3D);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      for (const a of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, a, gl.REPEAT);
      gl.bindTexture(gl.TEXTURE_3D, null);
    }
    if (this.pics.length && this.pw === w && this.ph === h) return;
    this.pw = w; this.ph = h;
    if (!this.pics.length) this.pics = [0, 1].map(() => ({ tex: gl.createTexture()!, fbo: gl.createFramebuffer()! }));
    for (const { tex, fbo } of this.pics) {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE && !gl.isContextLost()) throw new Error(`${this.label}: the see-through picture can't be drawn into`);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  private failed(gl: Gl, e: unknown): void {
    this.renderErrors++; this.lastError = String(e); this.drop(gl);
    // eslint-disable-next-line no-console
    console.error(`${this.label}: render failure ${this.renderErrors} (the map continues):`, e);
  }
  private drop(gl: Gl | null): void {
    if (!gl) return;
    try {
      for (const b of [this.vbo, this.ibo]) if (b) gl.deleteBuffer(b);
      for (const v of [this.vaoTop, this.vaoEdge, this.vaoNone]) if (v) gl.deleteVertexArray(v);
      if (this.passes) for (const p of Object.values(this.passes)) gl.deleteProgram(p.p);
      for (const { tex, fbo } of this.pics) { gl.deleteTexture(tex); gl.deleteFramebuffer(fbo); }
      if (this.noise) gl.deleteTexture(this.noise);
    } catch (e) { this.lastError = `GL free (context lost?): ${String(e)}`; }
    this.vbo = this.ibo = null; this.vaoTop = this.vaoEdge = this.vaoNone = null; this.passes = null; this.pics = []; this.noise = null;
    this.pw = this.ph = 0; this.dirty = true; this.key = "";
  }
  /** Law IV: idempotent, safe on a lost context */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.drop(this.gl); this.gl = null; this.geo = null; this.boxes = null;
  }
}

/** runs that follow one another are drawn in one go */
export function spans<K extends string>(runs: readonly Record<K, number>[], from: K, to: K): [number, number][] {
  const out: [number, number][] = [];
  for (const r of runs) { const last = out[out.length - 1]; if (last && last[1] === r[from]) last[1] = r[to]; else if (r[to] > r[from]) out.push([r[from], r[to]]); }
  return out;
}
