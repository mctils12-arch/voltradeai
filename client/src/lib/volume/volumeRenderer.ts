// THE SHARED VOLUME RENDERER (Map Master Prompt Part 19.2 / 19.5 step 2).
//
// Every renderKind "volume" layer — translucent slabs, columns or shells at
// their real floor and ceiling — draws through one VolumeMesh. Before this
// file the GPS interference cloud and the aurora shell each carried their own
// copy of the same shaders, program compile, buffer upload, draw state,
// failure handling and teardown; a fix to one silently missed the other. A
// layer now owns only what is its own (its data, its fade target, its pick
// rule) and hands the mesh world-space geometry.
//
// Geometry contract: interleaved Float32 vertices of VOLUME_STRIDE floats —
// mercator x, mercator y, height in metres, then r, g, b, a (0..1) — and
// Uint32 triangle indices. vtProject3D (glElev) places each vertex at its
// height in the current projection phase, so the same buffer draws on the
// globe and on the flat map; the camera transforms it every frame and it is
// never rebuilt on a camera event (Law I). Only the runs of it that are in
// view are drawn (volumeParts.ts).
//
// Draw state (the flight curtains' rule, kept for every volume): blended,
// both faces, no depth write and no depth test — the terrain-off depth buffer
// fails every fragment at far camera distances — with the far side of the
// globe culled in the vertex shader instead.
//
// The arrays go to the graphics chip once. A layer that can build them again
// says how, and they are let go of after that; without it they stay, for a lost
// graphics context.
//
// Law IV: dispose() frees every GL object and the CPU arrays; it is
// idempotent and safe after the GL context is lost.

import type { CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { craftShaderKind } from "../models/programCache.ts";
import { VT_PROJ_ELEV_GLSL, VT_PROJECT_3D_GLSL, FrameProjection, customLayerTransition, projectFrameToScreen } from "../glElev.ts";
import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { drawnRuns, partsOf, type VolumeParts } from "./volumeParts.ts";
import { cameraAltitudeKmFromMap, lodOpacity, type LodEnvelope, type MapLike } from "../lod.ts";

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

/** floats per vertex: mercator x, y, height (m), r, g, b, a */
export const VOLUME_STRIDE = 7;
/** below this alpha a volume is invisible: the frame's projection is still
 *  captured (picks stay correct) but nothing is drawn */
export const VOLUME_MIN_DRAW_ALPHA = 0.004;
/** after this many render failures the mesh stops trying (the map continues) */
export const VOLUME_MAX_RENDER_ERRORS = 5;

// vtProject3D (glElev) places a mercator point at a height in metres in the
// current projection phase; the far-side cull is flightTrackLayer's.
export const VOLUME_VERT_SRC = (prelude: string, define: string): string => `#version 300 es
${prelude}
${define}
${VT_PROJ_ELEV_GLSL}
${VT_PROJECT_3D_GLSL}
in vec3 a_pos;
in vec4 a_color;
uniform float u_alpha;
out vec4 v_color;
out float v_cull;
void main() {
  v_cull = 0.0;
#ifdef GLOBE
  if (u_projection_transition > 0.0 && u_projection_clipping_plane.w < 0.0) {
    vec3 p = projectToSphere(a_pos.xy) * (1.0 + a_pos.z / GLOBE_RADIUS);
    vec3 cam = u_projection_clipping_plane.xyz * (-1.0 / u_projection_clipping_plane.w);
    vec3 v = p - cam;
    float t = -dot(cam, v) / dot(v, v);
    if (t > 0.0 && t < 1.0) {
      vec3 closest = cam + t * v;
      if (dot(closest, closest) < 0.998001) v_cull = 1.0;
    }
  }
#endif
  gl_Position = vtProject3D(a_pos.xy, a_pos.z);
  v_color = vec4(a_color.rgb, a_color.a * u_alpha);
}`;

export const VOLUME_FRAG_SRC = `#version 300 es
precision mediump float;
in vec4 v_color;
in float v_cull;
out vec4 o;
void main() {
  if (v_cull > 0.01) discard;
  o = v_color;
}`;

/** The LOD director's opacity target for a volume, read per frame (never on a
 *  camera event). camKm is null when the map cannot say its altitude. */
export function volumeLodTarget(map: MapLibreMap, lod: LodEnvelope): { camKm: number | null; target: number } {
  let camKm: number | null = null;
  try { camKm = cameraAltitudeKmFromMap(map as unknown as MapLike); } catch { camKm = null; }
  return { camKm, target: lodOpacity(lod, camKm) };
}

export class VolumeMesh {
  /** the projection the last frame drew with; picks and harness taps use it */
  readonly frameProj = new FrameProjection();
  /** render failures (shader/GL), visible to tests, the harness and the perf HUD */
  renderErrors = 0;
  /** the last swallowed teardown error, said rather than hidden */
  lastError: string | null = null;

  private readonly label: string;
  private readonly map: MapLibreMap;
  private verts: Float32Array | null = null;
  private indices: Uint32Array | null = null;
  private again: (() => { verts: Float32Array; indices: Uint32Array }) | null = null;
  private corners = 0;
  private parts: VolumeParts | null = null;
  private readonly runs: number[] = [];
  private dirty = false;
  private gl: AnyGl | null = null;
  private program: WebGLProgram | null = null;
  private variant: string | null = null;
  private vbo: WebGLBuffer | null = null;
  private ibo: WebGLBuffer | null = null;
  private loc = { pos: -1, color: -1 };
  private u: Record<string, WebGLUniformLocation | null> = {};
  private disposed = false;

  /** label names the owning layer in errors ("GnssCloudLayer", ...) */
  constructor(label: string, map: MapLibreMap) {
    this.label = label;
    this.map = map;
  }

  /** Swap in new world-space geometry; uploaded on the next render. With `again`, which builds the very same
   *  arrays, they aren't kept after that. */
  setGeometry(verts: Float32Array, indices: Uint32Array, again?: () => { verts: Float32Array; indices: Uint32Array }): void {
    if (this.disposed) return;
    if (verts.length % VOLUME_STRIDE !== 0) throw new Error(`${this.label}: vertex array is not a multiple of ${VOLUME_STRIDE} floats`);
    this.verts = verts;
    this.indices = indices;
    this.again = again ?? null;
    this.corners = indices.length;
    this.parts = partsOf(verts, indices, VOLUME_STRIDE);
    this.dirty = true;
  }

  /** triangles currently held (0 = nothing to draw) */
  triangleCount(): number { return Math.floor(this.corners / 3); }

  /** CSS px (map container) of a lon/lat at a height as the last frame drew
   *  it; null before the first frame, behind the camera or off screen. */
  screenPoint(lon: number, lat: number, altM: number, onScreenOnly = true): { x: number; y: number } | null {
    if (!this.frameProj.valid) return null;
    const el = this.map.getContainer();
    const w = el.clientWidth || 1, h = el.clientHeight || 1;
    const m = lonLatToMercator(lon, lat);
    const p = projectFrameToScreen(this.frameProj, m.x, m.y, altM, w, h);
    if (!p) return null;
    if (onScreenOnly && !(p.x >= 0 && p.x <= w && p.y >= 0 && p.y <= h)) return null;
    return p;
  }

  /** A projector for a layer's CPU pick, bound to the last frame's projection
   *  (null before the first frame). */
  projector(): ((lon: number, lat: number, altM: number) => { x: number; y: number } | null) | null {
    if (!this.frameProj.valid) return null;
    return (lon, lat, altM) => this.screenPoint(lon, lat, altM, false);
  }

  // ── CustomLayerInterface halves the owning layer forwards ─────────────────
  onAdd(gl: AnyGl): void { this.gl = gl; }
  onRemove(gl: AnyGl): void { this.dropGl(gl); }

  render(glIn: AnyGl, args: CustomRenderMethodInput, alpha: number): void {
    if (this.disposed || this.corners === 0 || this.renderErrors > VOLUME_MAX_RENDER_ERRORS) return;
    const gl = glIn as WebGL2RenderingContext;
    try {
      const sd = craftShaderKind(gl, this.map, args.shaderData); // one program for globe and flat: a zoom across never waits for a new one
      if (!this.program || this.variant !== sd.variantName) {
        this.compile(gl, sd.vertexShaderPrelude, sd.define, sd.variantName);
        if (this.verts) this.dirty = true; // arrays that are gone are on the chip, and a program doesn't change them
      }
      if (!this.program) return;
      if (!this.vbo) { this.vbo = gl.createBuffer(); this.dirty = true; }
      if (!this.ibo) { this.ibo = gl.createBuffer(); this.dirty = true; }
      gl.useProgram(this.program);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
      if (this.dirty) {
        const g = this.verts && this.indices ? { verts: this.verts, indices: this.indices } : this.again?.();
        if (!g) return;
        gl.bufferData(gl.ARRAY_BUFFER, g.verts, gl.STATIC_DRAW);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, g.indices, gl.STATIC_DRAW);
        this.dirty = false;
        if (this.again) this.verts = this.indices = null;
      }
      const pd = args.defaultProjectionData;
      const t = customLayerTransition(this.map, pd);
      this.frameProj.capture(pd, t);
      if (alpha < VOLUME_MIN_DRAW_ALPHA || !this.parts) return; // faded out: projection kept, nothing drawn
      const pieces = drawnRuns(this.parts, this.frameProj.main, this.frameProj.fallback, t, this.runs, pd.clippingPlane); // what is in view, in the same order
      if (pieces === 0) return;
      if (this.u.matrix) gl.uniformMatrix4fv(this.u.matrix, false, pd.mainMatrix);
      if (this.u.tile) gl.uniform4f(this.u.tile, pd.tileMercatorCoords[0], pd.tileMercatorCoords[1], pd.tileMercatorCoords[2], pd.tileMercatorCoords[3]);
      if (this.u.clip) gl.uniform4f(this.u.clip, pd.clippingPlane[0], pd.clippingPlane[1], pd.clippingPlane[2], pd.clippingPlane[3]);
      if (this.u.trans) gl.uniform1f(this.u.trans, t);
      if (this.u.fallback) gl.uniformMatrix4fv(this.u.fallback, false, pd.fallbackMatrix);
      if (this.u.alpha) gl.uniform1f(this.u.alpha, alpha);
      const stride = VOLUME_STRIDE * 4;
      gl.enableVertexAttribArray(this.loc.pos);
      gl.vertexAttribPointer(this.loc.pos, 3, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(this.loc.color);
      gl.vertexAttribPointer(this.loc.color, 4, gl.FLOAT, false, stride, 12);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      for (let i = 0; i < pieces; i++) gl.drawElements(gl.TRIANGLES, this.runs[i * 2 + 1], gl.UNSIGNED_INT, this.runs[i * 2] * 4);
      gl.disableVertexAttribArray(this.loc.pos);
      gl.disableVertexAttribArray(this.loc.color);
    } catch (e) {
      this.renderErrors++;
      this.dropGl(gl);
      // eslint-disable-next-line no-console
      console.error(`${this.label}: render failure ${this.renderErrors} (GL objects dropped; map continues):`, e);
    }
  }

  private compile(gl: WebGL2RenderingContext, prelude: string, define: string, variant: string): void {
    if (this.program) gl.deleteProgram(this.program);
    this.program = null;
    const mk = (type: number, src: string): WebGLShader => {
      const sh = gl.createShader(type);
      if (!sh) throw new Error(`${this.label}: createShader failed`);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error(`${this.label}: shader compile failed: ` + log);
      }
      return sh;
    };
    const vs = mk(gl.VERTEX_SHADER, VOLUME_VERT_SRC(prelude, define));
    const fs = mk(gl.FRAGMENT_SHADER, VOLUME_FRAG_SRC);
    const p = gl.createProgram();
    if (!p) throw new Error(`${this.label}: createProgram failed`);
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(p);
      gl.deleteProgram(p);
      throw new Error(`${this.label}: program link failed: ` + log);
    }
    this.program = p;
    this.variant = variant;
    this.loc = { pos: gl.getAttribLocation(p, "a_pos"), color: gl.getAttribLocation(p, "a_color") };
    this.u = {
      alpha: gl.getUniformLocation(p, "u_alpha"),
      matrix: gl.getUniformLocation(p, "u_projection_matrix"),
      tile: gl.getUniformLocation(p, "u_projection_tile_mercator_coords"),
      clip: gl.getUniformLocation(p, "u_projection_clipping_plane"),
      trans: gl.getUniformLocation(p, "u_projection_transition"),
      fallback: gl.getUniformLocation(p, "u_projection_fallback_matrix"),
    };
  }

  private dropGl(gl: AnyGl | null): void {
    if (!gl) return;
    try {
      if (this.vbo) gl.deleteBuffer(this.vbo);
      if (this.ibo) gl.deleteBuffer(this.ibo);
      if (this.program) gl.deleteProgram(this.program);
    } catch (e) { this.lastError = `GL free (context lost?): ${String(e)}`; }
    this.vbo = this.ibo = null;
    this.program = null;
    this.variant = null;
    this.dirty = true;
  }

  /** Law IV teardown: idempotent; frees GL objects and the CPU arrays. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.dropGl(this.gl);
    this.gl = null;
    this.verts = this.indices = this.parts = this.again = null;
    this.corners = 0;
  }
}
