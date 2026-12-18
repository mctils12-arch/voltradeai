// AURORA ON THE IONOSPHERE SHELL — the drawn half (Map Master Prompt Part
// 19.4). See auroraShellModel.ts for what the shell means; this file only
// takes the spaceweather payload the layer's effect already polls and draws it.
//
// Law I: no map.on(...) here. A landed payload is only stored (setPayload is a
// data tick: it sets a target); RENDER rebuilds the world-space geometry once
// per stored payload, never on a camera event, and the LOD fade is a lerp read
// per frame. The shell is transformed by the camera each frame (vtProject3D,
// the GPS cloud's projection and shader).
// Law IV: maxFeatures and vramBudget are declared in the model; dispose()
// unregisters the frame callbacks, deletes every GL object and leaves the
// live registry. The layer does no network read of its own.
// Law V: the effect's status row carries the forecast's own valid time and the
// observed Kp; this layer reports what it drew and whether the LOD hid it.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { FrameProjection, customLayerTransition, projectFrameToScreen } from "../glElev.ts";
import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { cameraAltitudeKmFromMap, lodOpacity, type MapLike } from "../lod.ts";
import { GC_VERT_SRC, GC_FRAG_SRC } from "../gnssCloud/gnssCloudLayer.ts";
import {
  auroraCellsOf, buildShellGeometry, maxFeatures, pickCell, vramBudget, SHELL_STRIDE,
  AURORA_CEIL_M, AURORA_LAYER_ID, AURORA_LOD, type AuroraCell,
} from "./auroraShellModel.ts";

export { maxFeatures, vramBudget };

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

const FADE_HALF_LIFE_MS = 120;

export class AuroraShellLayer implements CustomLayerInterface {
  readonly id = AURORA_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly unregister: Array<() => void> = [];
  private readonly frameProj = new FrameProjection();
  /** a payload that landed and waits for RENDER; undefined = nothing new */
  private pending: unknown = undefined;
  private cells: AuroraCell[] = [];
  private total = 0;
  private capped = false;
  private verts: Float32Array | null = null;
  private indices: Uint32Array | null = null;
  private dirty = false;
  private alpha = 0;
  private alphaTarget = 1;
  private camKm: number | null = null;
  private gl: AnyGl | null = null;
  private program: WebGLProgram | null = null;
  private variant: string | null = null;
  private vbo: WebGLBuffer | null = null;
  private ibo: WebGLBuffer | null = null;
  private loc = { pos: -1, color: -1 };
  private u: Record<string, WebGLUniformLocation | null> = {};
  private disposed = false;
  private hidden: boolean | null = null;
  private readonly onHiddenChange: (hidden: boolean) => void;
  renderErrors = 0;
  lastError: string | null = null;

  /** onHiddenChange fires from the frame loop (never a map event) when the
   *  camera crosses the LOD envelope's floor, so the layer row can say the
   *  shell is hidden rather than drop it silently. */
  constructor(opts: { map: MapLibreMap; loop?: FrameLoop; onHiddenChange?: (hidden: boolean) => void }) {
    this.map = opts.map;
    this.onHiddenChange = opts.onHiddenChange ?? (() => {});
    this.loop = opts.loop ?? frameCore();
    this.unregister.push(
      this.loop.register((dt) => this.renderTick(dt), PRIORITY.RENDER, { label: "auroraShell.render" }),
      registerLayer({ id: AURORA_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  /** Store the newest /api/data/spaceweather payload; drawn on the next RENDER. */
  setPayload(d: unknown): void {
    if (this.disposed) return;
    this.pending = d ?? null;
  }

  getCells(): readonly AuroraCell[] { return this.cells; }
  /** cells in the payload and whether the cap dropped the faintest */
  getCounts(): { drawn: number; total: number; capped: boolean } { return { drawn: this.cells.length, total: this.total, capped: this.capped }; }
  /** the camera altitude the last frame read (km), for the row's LOD note */
  getCameraKm(): number | null { return this.camKm; }
  getAlpha(): number { return this.alpha; }

  private renderTick(dt: number): void {
    if (this.disposed) return;
    let repaint = false;
    if (this.pending !== undefined) {
      const r = auroraCellsOf(this.pending);
      this.cells = r.cells;
      this.total = r.total;
      this.capped = r.capped;
      const g = buildShellGeometry(this.cells);
      this.verts = g.verts;
      this.indices = g.indices;
      this.dirty = true;
      this.pending = undefined;
      setGauge("auroraShell.cells", this.cells.length);
      repaint = true;
    }
    try { this.camKm = cameraAltitudeKmFromMap(this.map as unknown as MapLike); } catch { this.camKm = null; }
    this.alphaTarget = lodOpacity(AURORA_LOD, this.camKm);
    const hidden = this.alphaTarget <= 0;
    if (hidden !== this.hidden) {
      this.hidden = hidden;
      try { this.onHiddenChange(hidden); } catch (e) { this.lastError = `onHiddenChange: ${String(e)}`; }
    }
    if (Math.abs(this.alpha - this.alphaTarget) > 0.004) {
      this.alpha = lerpTowards(this.alpha, this.alphaTarget, FADE_HALF_LIFE_MS, dt);
      repaint = true;
    }
    if (repaint) {
      try { this.map.triggerRepaint(); } catch (e) { this.lastError = `repaint: ${String(e)}`; }
    }
  }

  /** CPU pick against the projection the last frame drew with; null while faded out. */
  pickAt(x: number, y: number): AuroraCell | null {
    if (!this.frameProj.valid || this.cells.length === 0 || this.alpha < 0.05) return null;
    const el = this.map.getContainer();
    const w = el.clientWidth || 1, h = el.clientHeight || 1;
    const k = pickCell(this.cells, (lon, lat, alt) => {
      const m = lonLatToMercator(lon, lat);
      return projectFrameToScreen(this.frameProj, m.x, m.y, alt, w, h);
    }, x, y);
    return k >= 0 ? this.cells[k] : null;
  }

  /** CSS px of cell k's top-face centre as the last frame drew it (harness taps here). */
  cellScreenPoint(k: number): { x: number; y: number } | null {
    const c = this.cells[k];
    if (!c || !this.frameProj.valid) return null;
    const el = this.map.getContainer();
    const w = el.clientWidth || 1, h = el.clientHeight || 1;
    const m = lonLatToMercator(c.west + c.deg / 2, Math.min(85, c.south + c.deg / 2));
    const p = projectFrameToScreen(this.frameProj, m.x, m.y, AURORA_CEIL_M, w, h);
    return p && p.x >= 0 && p.x <= w && p.y >= 0 && p.y <= h ? p : null;
  }

  // ── CustomLayerInterface ──────────────────────────────────────────────────
  onAdd(_map: MapLibreMap, gl: AnyGl): void { this.gl = gl; }
  onRemove(_map: MapLibreMap, gl: AnyGl): void { this.dropGl(gl); }

  render(glIn: AnyGl, args: CustomRenderMethodInput): void {
    if (this.disposed || !this.verts || !this.indices || this.indices.length === 0 || this.renderErrors > 5) return;
    const gl = glIn as WebGL2RenderingContext;
    try {
      const sd = args.shaderData;
      if (!this.program || this.variant !== sd.variantName) {
        this.compile(gl, sd.vertexShaderPrelude, sd.define, sd.variantName);
        this.dirty = true;
      }
      if (!this.program) return;
      if (!this.vbo) { this.vbo = gl.createBuffer(); this.dirty = true; }
      if (!this.ibo) { this.ibo = gl.createBuffer(); this.dirty = true; }
      gl.useProgram(this.program);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
      if (this.dirty) {
        gl.bufferData(gl.ARRAY_BUFFER, this.verts, gl.STATIC_DRAW);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.indices, gl.STATIC_DRAW);
        this.dirty = false;
      }
      const pd = args.defaultProjectionData;
      const t = customLayerTransition(this.map, pd);
      this.frameProj.capture(pd, t);
      if (this.alpha < 0.004) return; // faded out by the LOD envelope: projection kept, nothing drawn
      if (this.u.matrix) gl.uniformMatrix4fv(this.u.matrix, false, pd.mainMatrix);
      if (this.u.tile) gl.uniform4f(this.u.tile, pd.tileMercatorCoords[0], pd.tileMercatorCoords[1], pd.tileMercatorCoords[2], pd.tileMercatorCoords[3]);
      if (this.u.clip) gl.uniform4f(this.u.clip, pd.clippingPlane[0], pd.clippingPlane[1], pd.clippingPlane[2], pd.clippingPlane[3]);
      if (this.u.trans) gl.uniform1f(this.u.trans, t);
      if (this.u.fallback) gl.uniformMatrix4fv(this.u.fallback, false, pd.fallbackMatrix);
      if (this.u.alpha) gl.uniform1f(this.u.alpha, this.alpha);
      const stride = SHELL_STRIDE * 4;
      gl.enableVertexAttribArray(this.loc.pos);
      gl.vertexAttribPointer(this.loc.pos, 3, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(this.loc.color);
      gl.vertexAttribPointer(this.loc.color, 4, gl.FLOAT, false, stride, 12);
      // translucent volume: blended, both faces, no depth write or test (the
      // GPS cloud's rule); the far side of the globe is culled in the shader
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      gl.drawElements(gl.TRIANGLES, this.indices.length, gl.UNSIGNED_INT, 0);
      gl.disableVertexAttribArray(this.loc.pos);
      gl.disableVertexAttribArray(this.loc.color);
    } catch (e) {
      this.renderErrors++;
      this.dropGl(gl);
      // eslint-disable-next-line no-console
      console.error(`AuroraShellLayer: render failure ${this.renderErrors} (GL objects dropped; map continues):`, e);
    }
  }

  private compile(gl: WebGL2RenderingContext, prelude: string, define: string, variant: string): void {
    if (this.program) gl.deleteProgram(this.program);
    this.program = null;
    const mk = (type: number, src: string): WebGLShader => {
      const sh = gl.createShader(type);
      if (!sh) throw new Error("AuroraShellLayer: createShader failed");
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error("AuroraShellLayer: shader compile failed: " + log);
      }
      return sh;
    };
    const vs = mk(gl.VERTEX_SHADER, GC_VERT_SRC(prelude, define));
    const fs = mk(gl.FRAGMENT_SHADER, GC_FRAG_SRC);
    const p = gl.createProgram();
    if (!p) throw new Error("AuroraShellLayer: createProgram failed");
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(p);
      gl.deleteProgram(p);
      throw new Error("AuroraShellLayer: program link failed: " + log);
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

  /** Law IV teardown: idempotent; frees GL, CPU buffers and the frame callback. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const u of this.unregister.splice(0)) u();
    try {
      if (this.map.getLayer(AURORA_LAYER_ID)) this.map.removeLayer(AURORA_LAYER_ID);
    } catch (e) { this.lastError = `remove (map torn down first?): ${String(e)}`; }
    this.dropGl(this.gl);
    this.gl = null;
    this.verts = this.indices = null;
    this.cells = [];
    this.pending = undefined;
    setGauge("auroraShell.cells", 0);
  }
}
