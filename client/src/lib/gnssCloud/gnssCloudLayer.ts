// GPS INTERFERENCE CLOUD — the drawn half (Map Master Prompt Part 19.3, the
// first renderKind "volume" layer). See gnssCloudModel.ts for what the slabs
// mean; this file only reads, builds and draws them.
//
// Law I: no map.on(...) at all. The camera is polled in the one frameCore
// loop (STREAM decides a read; an answer that lands is only stored), the
// geometry is rebuilt in RENDER only when a new answer was stored — never on
// a camera event — and the fade is a lerp toward a target. The slabs are
// world-space geometry transformed by the camera each frame (vtProject3D, the
// same globe/mercator projection the flight curtains use).
// Law IV: maxFeatures (the server's slab cap) and vramBudget are declared in
// the model; dispose() unregisters the frame callbacks, aborts the read,
// deletes every GL object and leaves the live registry.
// Law V: the answer's age travels with the state; the status line and the
// card say how old the newest report is.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { cameraQueryBBox, needsRefetch, CameraTargetTracker, type BBox, type CameraPose } from "../air/replayCamera.ts";
import { serverBbox } from "../replay/gnssReplay.ts";
import { VT_PROJ_ELEV_GLSL, VT_PROJECT_3D_GLSL, FrameProjection, customLayerTransition, projectFrameToScreen } from "../glElev.ts";
import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { cameraAltitudeKmFromMap, lodOpacity, type MapLike } from "../lod.ts";
import {
  asGnssCloudAnswer, buildSlabGeometry, maxFeatures, pickSlab, slabsOf, vramBudget, SLAB_STRIDE,
  GNSS_CLOUD_LAYER_ID, GNSS_CLOUD_LOD, type GnssCloudAnswer, type Slab,
} from "./gnssCloudModel.ts";

export { maxFeatures, vramBudget };

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;
type FetchLike = (url: string, init?: { signal?: AbortSignal }) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

/** the live cloud is the span before now; the server buckets to the minute */
export const CLOUD_REFRESH_MS = 60_000;
const MIN_FETCH_INTERVAL_MS = 400;
const FADE_HALF_LIFE_MS = 90;

export function gnssCloudUrl(box: BBox, zoom: number): string {
  return `/api/data/gnss_cloud?bbox=${encodeURIComponent(serverBbox(box))}&zoom=${zoom.toFixed(2)}`;
}

export interface GnssCloudState {
  data: GnssCloudAnswer | null;
  loading: boolean;
  error: string | null;
  /** wall-clock ms the drawn answer was received */
  receivedAt: number | null;
}

// ── shaders ─────────────────────────────────────────────────────────────────
// vtProject3D (glElev) places a mercator point at a height in metres in the
// current projection phase; the far-side cull is flightTrackLayer's.
export const GC_VERT_SRC = (prelude: string, define: string): string => `#version 300 es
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

export const GC_FRAG_SRC = `#version 300 es
precision mediump float;
in vec4 v_color;
in float v_cull;
out vec4 o;
void main() {
  if (v_cull > 0.01) discard;
  o = v_color;
}`;

export class GnssCloudLayer implements CustomLayerInterface {
  readonly id = GNSS_CLOUD_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly fetchImpl: FetchLike;
  private readonly onState: (s: GnssCloudState) => void;
  private readonly tracker = new CameraTargetTracker();
  private readonly unregister: Array<() => void> = [];
  private readonly frameProj = new FrameProjection();
  private state: GnssCloudState = { data: null, loading: false, error: null, receivedAt: null };
  private ac: AbortController | null = null;
  private fetched: { query: BBox; capped: boolean; zoomCell: number; at: number } | null = null;
  private inFlight = false;
  private lastFetchAt = -Infinity;
  /** an answer that landed and waits for RENDER; null = clear */
  private pending: GnssCloudAnswer | null | undefined = undefined;
  private slabs: Slab[] = [];
  private verts: Float32Array | null = null;
  private indices: Uint32Array | null = null;
  private dirty = false;
  private alpha = 0;
  private alphaTarget = 1;
  private gl: AnyGl | null = null;
  private program: WebGLProgram | null = null;
  private variant: string | null = null;
  private vbo: WebGLBuffer | null = null;
  private ibo: WebGLBuffer | null = null;
  private loc = { pos: -1, color: -1 };
  private u: Record<string, WebGLUniformLocation | null> = {};
  private disposed = false;
  /** render failures (shader/GL), visible to tests and the perf HUD */
  renderErrors = 0;
  /** the last swallowed teardown/repaint error, said rather than hidden */
  lastError: string | null = null;

  constructor(opts: { map: MapLibreMap; onState: (s: GnssCloudState) => void; fetchImpl?: FetchLike; loop?: FrameLoop }) {
    this.map = opts.map;
    this.onState = opts.onState;
    this.fetchImpl = opts.fetchImpl ?? ((u, i) => fetch(u, i));
    this.loop = opts.loop ?? frameCore();
    this.unregister.push(
      this.loop.register((_dt, now) => this.streamTick(now), PRIORITY.STREAM, { label: "gnssCloud.stream" }),
      this.loop.register((dt) => this.renderTick(dt), PRIORITY.RENDER, { label: "gnssCloud.render" }),
      registerLayer({ id: GNSS_CLOUD_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  getState(): GnssCloudState { return this.state; }
  getSlabs(): readonly Slab[] { return this.slabs; }

  private patch(p: Partial<GnssCloudState>): void {
    this.state = { ...this.state, ...p };
    this.onState(this.state);
  }

  private readPose(): CameraPose {
    const c = this.map.getCenter();
    return { lon: c.lng, lat: c.lat, zoom: this.map.getZoom(), pitch: this.map.getPitch(), bearing: this.map.getBearing() };
  }

  /** STREAM: the view's destination or the minute changed -> one abortable read */
  private streamTick(now: number): void {
    if (this.disposed) return;
    const el = this.map.getContainer();
    const target = this.tracker.update(this.readPose(), now);
    if (!target) return; // the camera is moving: its destination is not known yet
    const boxes = cameraQueryBBox(target, { widthPx: el.clientWidth || 1, heightPx: el.clientHeight || 1 });
    const zoomCell = target.zoom < 3 ? 0 : target.zoom < 5 ? 1 : 2;
    const f = this.fetched;
    const viewOk = !!f && !needsRefetch(f, boxes) && f.zoomCell === zoomCell;
    if (viewOk && now - f!.at < CLOUD_REFRESH_MS) return;
    if (this.inFlight || now - this.lastFetchAt < MIN_FETCH_INTERVAL_MS) return;
    const query = viewOk ? f!.query : boxes.query;
    this.lastFetchAt = now;
    this.inFlight = true;
    const ac = new AbortController();
    this.ac = ac;
    this.patch({ loading: true });
    this.fetchImpl(gnssCloudUrl(query, target.zoom), { signal: ac.signal })
      .then(async (r) => ({ ok: r.ok, status: r.status, d: await r.json() }))
      .then(({ ok, status, d }) => {
        if (this.disposed || ac.signal.aborted) return;
        this.inFlight = false;
        this.fetched = { query, capped: false, zoomCell, at: now };
        const a = ok ? asGnssCloudAnswer(d) : null;
        if (!a) {
          const err = (d && typeof d === "object" && "error" in d && typeof (d as { error: unknown }).error === "string")
            ? (d as { error: string }).error : `request failed (${status})`;
          // never leave an older answer up as if it were now's
          this.pending = null;
          this.patch({ loading: false, error: err, data: null, receivedAt: null });
          return;
        }
        this.fetched.capped = a.capped;
        this.pending = a;
        this.patch({ loading: false, error: null, data: a, receivedAt: Date.now() });
      })
      .catch((e: unknown) => {
        if (this.disposed || ac.signal.aborted) return;
        this.inFlight = false;
        this.fetched = { query, capped: false, zoomCell, at: now };
        this.patch({ loading: false, error: e instanceof Error ? e.message : "network error" });
      });
  }

  /** RENDER: rebuild the world-space geometry once per landed answer; fade */
  private renderTick(dt: number): void {
    if (this.disposed) return;
    let repaint = false;
    if (this.pending !== undefined) {
      this.slabs = slabsOf(this.pending);
      const g = buildSlabGeometry(this.slabs);
      this.verts = g.verts;
      this.indices = g.indices;
      this.dirty = true;
      this.pending = undefined;
      this.alpha = Math.min(this.alpha, 0.35); // new slabs fade in from faint, never pop
      setGauge("gnssCloud.slabs", this.slabs.length);
      repaint = true;
    }
    // LOD director envelope (registry lod): read per frame, never on a camera event
    let camKm: number | null = null;
    try { camKm = cameraAltitudeKmFromMap(this.map as unknown as MapLike); } catch { camKm = null; }
    this.alphaTarget = lodOpacity(GNSS_CLOUD_LOD, camKm);
    if (Math.abs(this.alpha - this.alphaTarget) > 0.004) {
      this.alpha = lerpTowards(this.alpha, this.alphaTarget, FADE_HALF_LIFE_MS, dt);
      repaint = true;
    }
    if (repaint) {
      try { this.map.triggerRepaint(); } catch (e) { this.lastError = `repaint: ${String(e)}`; }
    }
  }

  /** CPU pick against the projection the last frame drew with. */
  pickAt(x: number, y: number): Slab | null {
    if (!this.frameProj.valid || this.slabs.length === 0) return null;
    const el = this.map.getContainer();
    const w = el.clientWidth || 1, h = el.clientHeight || 1;
    const project = (lon: number, lat: number, alt: number) => {
      const merc = lonLatToMercator(lon, lat);
      return projectFrameToScreen(this.frameProj, merc.x, merc.y, alt, w, h);
    };
    const k = pickSlab(this.slabs, project, x, y);
    return k >= 0 ? this.slabs[k] : null;
  }

  /** CSS px (map container) of slab k's top-face centre as the last frame
   *  drew it; null off screen / behind the globe / before the first frame.
   *  The harness taps here. */
  slabScreenPoint(k: number): { x: number; y: number } | null {
    const s = this.slabs[k];
    if (!s || !this.frameProj.valid) return null;
    const el = this.map.getContainer();
    const w = el.clientWidth || 1, h = el.clientHeight || 1;
    const c = slabCentre(s);
    const m = lonLatToMercator(c.lon, c.lat);
    const p = projectFrameToScreen(this.frameProj, m.x, m.y, s.ceilM, w, h);
    return p && p.x >= 0 && p.x <= w && p.y >= 0 && p.y <= h ? p : null;
  }

  // ── CustomLayerInterface ──────────────────────────────────────────────────
  onAdd(_map: MapLibreMap, gl: AnyGl): void {
    this.gl = gl;
  }

  onRemove(_map: MapLibreMap, gl: AnyGl): void {
    this.dropGl(gl);
  }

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
      if (this.u.matrix) gl.uniformMatrix4fv(this.u.matrix, false, pd.mainMatrix);
      if (this.u.tile) gl.uniform4f(this.u.tile, pd.tileMercatorCoords[0], pd.tileMercatorCoords[1], pd.tileMercatorCoords[2], pd.tileMercatorCoords[3]);
      if (this.u.clip) gl.uniform4f(this.u.clip, pd.clippingPlane[0], pd.clippingPlane[1], pd.clippingPlane[2], pd.clippingPlane[3]);
      if (this.u.trans) gl.uniform1f(this.u.trans, t);
      if (this.u.fallback) gl.uniformMatrix4fv(this.u.fallback, false, pd.fallbackMatrix);
      if (this.u.alpha) gl.uniform1f(this.u.alpha, this.alpha);
      const stride = SLAB_STRIDE * 4;
      gl.enableVertexAttribArray(this.loc.pos);
      gl.vertexAttribPointer(this.loc.pos, 3, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(this.loc.color);
      gl.vertexAttribPointer(this.loc.color, 4, gl.FLOAT, false, stride, 12);
      // translucent volumes: blended, both faces, never written to depth and
      // not depth-tested (the flight curtains' rule: the terrain-off depth
      // buffer fails every fragment at far camera distances); the far side
      // of the globe is culled in the shader instead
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
      console.error(`GnssCloudLayer: render failure ${this.renderErrors} (GL objects dropped; map continues):`, e);
    }
  }

  private compile(gl: WebGL2RenderingContext, prelude: string, define: string, variant: string): void {
    if (this.program) gl.deleteProgram(this.program);
    this.program = null;
    const mk = (type: number, src: string): WebGLShader => {
      const sh = gl.createShader(type);
      if (!sh) throw new Error("GnssCloudLayer: createShader failed");
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error("GnssCloudLayer: shader compile failed: " + log);
      }
      return sh;
    };
    const vs = mk(gl.VERTEX_SHADER, GC_VERT_SRC(prelude, define));
    const fs = mk(gl.FRAGMENT_SHADER, GC_FRAG_SRC);
    const p = gl.createProgram();
    if (!p) throw new Error("GnssCloudLayer: createProgram failed");
    gl.attachShader(p, vs);
    gl.attachShader(p, fs);
    gl.linkProgram(p);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(p);
      gl.deleteProgram(p);
      throw new Error("GnssCloudLayer: program link failed: " + log);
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

  /** Law IV teardown: idempotent; frees GL, CPU buffers, the read and the frame callbacks. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.ac?.abort();
    for (const u of this.unregister.splice(0)) u();
    try {
      if (this.map.getLayer(GNSS_CLOUD_LAYER_ID)) this.map.removeLayer(GNSS_CLOUD_LAYER_ID); // calls onRemove
    } catch (e) { this.lastError = `remove (map torn down first?): ${String(e)}`; }
    this.dropGl(this.gl);
    this.gl = null;
    this.verts = this.indices = null;
    this.slabs = [];
    this.pending = undefined;
    setGauge("gnssCloud.slabs", 0);
  }
}

/** for tests: the lon/lat of a slab's centre (used by the harness to tap it) */
export function slabCentre(s: Slab): { lon: number; lat: number } {
  return { lon: s.west + s.deg / 2, lat: Math.min(89.9, s.south + s.deg / 2) };
}
