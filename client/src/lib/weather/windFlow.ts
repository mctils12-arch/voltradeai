// windFlow — the moving wind: small arrows with fading tails that follow the
// real wind over the map.
//
// Drawn on its OWN transparent canvas above the map, not inside it. The map
// itself then stays still while the wind moves: with many layers and 3D
// terrain on, asking MapLibre to redraw every frame is what costs the frame
// rate, and this never does. A do-nothing custom layer (ProjectionTap) hands us
// the exact projection MapLibre just drew with, so the arrows stay glued to
// the ground while the map pans, tilts, turns or bends into a globe.
//
// Law I: the paths are world geometry, built once per map tile (off-thread)
// and only transformed by the camera. The frame loop decides which tiles are
// wanted; no map event recomputes anything.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { surfacePixelRatio } from "../deviceTier";
import { FrameProjection, VT_PROJECT_3D_GLSL, VT_PROJ_ELEV_GLSL, customLayerTransition, projectFrameClip } from "../glElev";
import { FLOW_SEGS, FLOW_STRIDE, streakPx, type FlowTile } from "./field.ts";

/** Law IV: hard caps. 40 tiles x 169 streaks x 14 segments x 44 B is about 4 MB. */
export const maxFeatures = 8_000;
export const vramBudget = 8;

const MAX_TILES = 40;
/** the canvas never holds more than this, whatever the screen (about 1080p) */
const MAX_PIXELS = 2_200_000;
const FADE_IN_MS = 600;
const FADE_OUT_MS = 350;
/** one pass of an arrow along its path */
const PERIOD_S = 2.8;
export const FLOW_MAX_LEVEL = 13;

// ── which tiles are on screen (pure) ────────────────────────────────────────

export interface FlowTileId {
  z: number;
  /** may lie outside 0..2^z on a flat map that repeats */
  x: number;
  y: number;
}
/** a tile in view, and how much farther from the camera its nearest part is than the view's centre (1 = as near) */
export interface SeenTile extends FlowTileId { far: number }

/** past this the ground is squeezed into a few pixels near the horizon: no arrows there */
export const FAR_LIMIT = 2.6;

export interface ViewInput {
  fp: FrameProjection;
  /** MapLibre's horizon plane; w = 0 on a flat map */
  plane: ArrayLike<number>;
  centerX: number;
  centerY: number;
  level: number;
  globe: boolean;
}

/** Tiles of `level` with any part in view, nearest the centre first. Tested by projecting a 5x5 net of each candidate. */
export function visibleTiles(v: ViewInput, cap = MAX_TILES): SeenTile[] {
  const n = 2 ** v.level, cx = Math.floor(v.centerX * n), cy = Math.floor(v.centerY * n);
  const reach = v.level <= 2 ? n : 5;
  const clip = new Float64Array(4);
  projectFrameClip(v.fp, v.centerX, v.centerY, 0, clip);
  const wc = Math.max(1e-9, clip[2]);
  const out: Array<SeenTile & { d: number }> = [];
  const seen = new Set<string>();
  for (let y = Math.max(0, cy - reach); y <= Math.min(n - 1, cy + reach); y++) {
    for (let dx = -reach; dx <= reach; dx++) {
      const x = v.globe ? ((cx + dx) % n + n) % n : cx + dx;
      const key = `${x}/${y}`;
      if (seen.has(key)) continue;
      seen.add(key);
      let far = x === cx && y === cy ? 1 : Infinity;
      for (let j = 0; j <= 4; j++) {
        for (let i = 0; i <= 4; i++) {
          const mx = (x + i / 4) / n, my = Math.min(0.9999, Math.max(0.0001, (y + j / 4) / n));
          if (v.globe && horizonSide(mx, my, v.plane) < 0) continue;
          projectFrameClip(v.fp, mx, my, 0, clip);
          const w = clip[2];
          if (w > 0 && Math.abs(clip[0]) < w * 1.02 && Math.abs(clip[1]) < w * 1.02) far = Math.min(far, w / wc);
        }
      }
      if (far < FAR_LIMIT) out.push({ z: v.level, x, y, far, d: Math.hypot(dx, y - cy) });
    }
  }
  return out.sort((a, b) => a.d - b.d).slice(0, cap).map(({ z, x, y, far }) => ({ z, x, y, far }));
}

/**
 * How far a point is on our side of the horizon: 1 at the point right under the
 * camera, 0 on the horizon, negative behind it (MapLibre's own clipping plane,
 * scaled so the number means the same at every zoom).
 */
export function horizonSide(mx: number, my: number, plane: ArrayLike<number>): number {
  const top = Math.hypot(plane[0], plane[1], plane[2]) + plane[3];
  if (!(top > 0)) return 1; // flat map
  const lon = mx * 2 * Math.PI + Math.PI, lat = 2 * Math.atan(Math.exp(Math.PI - my * 2 * Math.PI)) - Math.PI / 2;
  const c = Math.cos(lat);
  return (Math.sin(lon) * c * plane[0] + Math.sin(lat) * plane[1] + Math.cos(lon) * c * plane[2] + plane[3]) / top;
}

/** the tile level whose 512 px tiles are nearest their own size on screen */
export const flowLevel = (zoom: number): number => Math.max(0, Math.min(FLOW_MAX_LEVEL, Math.round(zoom)));

// ── shaders ─────────────────────────────────────────────────────────────────

export const FLOW_VERT = (prelude: string, define: string): string => `#version 300 es
${prelude}
${define}
${VT_PROJ_ELEV_GLSL}
${VT_PROJECT_3D_GLSL}
in vec2 a_corner;   // x: 0 start / 1 end of the segment, y: side -1 / +1
in vec4 a_seg;      // both ends, in tiles from the tile's corner
in vec4 a_flow;     // along-A, along-B, phase, hash
in vec2 a_wind;     // speed kt, seed row
in float a_ele;     // ground height under the streak, metres
uniform vec3 u_tile;       // corner x, corner y, size (mercator)
uniform vec2 u_viewport;   // CSS px
uniform float u_px;        // CSS px per tile-scale px (the zoom within the level)
uniform float u_time;
uniform float u_still;     // 1: no motion (reduced-motion setting)
uniform float u_density;   // share of streaks drawn, 0-1
uniform float u_wc;        // clip w at the view centre: distance from the camera
uniform float u_tail;      // tail length, px
uniform float u_cosc;      // cosine of the latitude at the view centre
out float v_behind;        // px behind the arrow's tip (negative: ahead of it)
out float v_side;          // px off the centre line
out float v_alpha;
const float HALF_W = 5.0;
void main() {
  float len = (26.0 + 120.0 * (1.0 - exp(-a_wind.x / 26.0))) * u_px;
  float t = u_still > 0.5 ? 0.62 : fract(u_time / ${PERIOD_S.toFixed(1)} + a_flow.z);
  float tip = u_still > 0.5 ? 0.92 : mix(0.12, 1.0, t);
  float along = mix(a_flow.x, a_flow.y, a_corner.x);
  v_behind = (tip - along) * len;
  v_side = a_corner.y * HALF_W;
  v_alpha = u_still > 0.5 ? 1.0 : smoothstep(0.0, 0.18, t) * (1.0 - smoothstep(0.78, 1.0, t));
  float keep = u_density;
  vec2 A = u_tile.xy + a_seg.xy * u_tile.z, B = u_tile.xy + a_seg.zw * u_tile.z;
#ifdef GLOBE
  if (u_projection_transition > 0.0) {
    // measured at the segment's middle, so all four corners agree on whether it is drawn
    vec2 mid = (A + B) * 0.5;
    vec3 s = projectToSphere(mid, mid);
    // 1 right under the camera, 0 on the horizon, at any zoom
    float facing = (dot(s, u_projection_clipping_plane.xyz) + u_projection_clipping_plane.w)
      / max(1e-9, length(u_projection_clipping_plane.xyz) + u_projection_clipping_plane.w);
    v_alpha *= smoothstep(0.02, 0.3, facing);
    // map tiles shrink toward the poles on a globe: thin the arrows out so they stay evenly spread
    float squeeze = sqrt(max(0.0, 1.0 - s.y * s.y)) / max(0.05, u_cosc);
    keep *= min(1.0, squeeze * squeeze);
  }
#endif
  v_alpha *= smoothstep(2.0, 6.0, a_wind.x);
  // parts of the path the arrow is nowhere near: skip the projection work
  if (v_alpha <= 0.002 || tip < a_flow.x - 0.02 || (tip - a_flow.y) * len > u_tail) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec4 cA = vtProject3D(A, a_ele), cB = vtProject3D(B, a_ele);
  vec4 c = mix(cA, cB, a_corner.x);
  // on a tilted map the far ground is squeezed together: fewer arrows there, so the picture stays even
  float far = max(1.0, c.w / u_wc);
  keep /= far * far * far;
  v_alpha *= smoothstep(a_flow.w - 0.001, a_flow.w + 0.06, keep * 1.07) * (1.0 - smoothstep(1.7, ${FAR_LIMIT.toFixed(1)}, far));
  if (cA.w <= 0.0 || cB.w <= 0.0 || v_alpha <= 0.002) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec2 d = (cB.xy / cB.w - cA.xy / cA.w) * u_viewport;
  float L = length(d);
  d = L < 1e-5 ? vec2(1.0, 0.0) : d / L;
  // far ground on a tilted map: arrows shrink with the ground instead of piling up at the horizon
  vec2 off = vec2(-d.y, d.x) * v_side + d * (a_corner.x * 2.0 - 1.0) * 0.5;
  gl_Position = vec4(c.xy / c.w + off * 2.0 / u_viewport, 0.0, 1.0);
}`;

export const FLOW_FRAG = `#version 300 es
precision highp float;
in float v_behind;
in float v_side;
in float v_alpha;
uniform float u_alpha;
uniform float u_tail;
out vec4 o;
// half width of the arrow, px, at a distance behind its tip
float profile(float b, float grow) {
  float head = 7.0;
  if (b < head) return b / head * (3.4 + grow);
  return 1.05 * (1.0 - 0.55 * smoothstep(8.0, u_tail, b)) + grow;
}
void main() {
  if (v_behind < -1.0) discard;
  float b = max(v_behind, 0.0), s = abs(v_side);
  float tail = 1.0 - smoothstep(10.0, u_tail, b);
  float core = 1.0 - smoothstep(-0.5, 0.6, s - profile(b, 0.0));
  // a thin dark edge keeps white arrows readable over snow, cloud and warm colours
  float rim = 1.0 - smoothstep(-0.6, 0.9, s - profile(b, 1.1));
  float a = max(core, rim * 0.42) * tail * v_alpha * u_alpha;
  if (a < 0.004) discard;
  o = vec4(vec3(1.0) * core * tail * v_alpha * u_alpha, a); // premultiplied
}`;

// ── the probe ───────────────────────────────────────────────────────────────

/**
 * A custom layer that draws nothing: MapLibre calls it with the projection of
 * the frame it is drawing, and we keep it. Both the arrows and the number
 * labels read the view from here.
 */
export class ProjectionTap implements CustomLayerInterface {
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;
  readonly fp = new FrameProjection();
  readonly plane = new Float32Array(4);
  readonly tileMerc = new Float32Array(4);
  readonly cam = { x: 0.5, y: 0.5, zoom: 0, lat: 0 };
  prelude = "";
  define = "";
  variant = "";
  /** goes up with every frame the map draws */
  frame = 0;
  onFrame: (() => void) | null = null;
  private map: MapLibreMap | null = null;

  constructor(readonly id: string) {}
  onAdd(map: MapLibreMap): void { this.map = map; }
  onRemove(): void { this.map = null; this.fp.valid = false; }
  render(_gl: WebGLRenderingContext | WebGL2RenderingContext, args: CustomRenderMethodInput): void {
    const map = this.map;
    if (!map) return;
    const pd = args.defaultProjectionData;
    this.fp.capture(pd, customLayerTransition(map, pd));
    this.plane.set(pd.clippingPlane as ArrayLike<number>);
    this.tileMerc.set(pd.tileMercatorCoords as ArrayLike<number>);
    this.prelude = args.shaderData.vertexShaderPrelude;
    this.define = args.shaderData.define;
    this.variant = args.shaderData.variantName;
    const c = map.getCenter();
    const s = Math.sin((Math.max(-85, Math.min(85, c.lat)) * Math.PI) / 180);
    this.cam.x = (c.lng + 180) / 360;
    this.cam.y = 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
    this.cam.zoom = map.getZoom();
    this.cam.lat = c.lat;
    this.frame++;
    this.onFrame?.();
  }
  tilesInView(cap?: number): SeenTile[] {
    return visibleTiles({
      fp: this.fp, plane: this.plane, centerX: this.cam.x, centerY: this.cam.y, level: flowLevel(this.cam.zoom), globe: this.fp.t > 0,
    }, cap);
  }
}

// ── the canvas ──────────────────────────────────────────────────────────────

interface LiveTile {
  id: FlowTileId;
  data: FlowTile;
  buf: WebGLBuffer | null;
  ele: Float32Array;
  eleBuf: WebGLBuffer | null;
  eleDirty: boolean;
  eleAt: number;
  bornAt: number;
  dyingAt: number | null;
}

export interface WindFlowOptions {
  /** builds one tile's streaks (off-thread); null = no wind loaded */
  fetchTile(z: number, x: number, y: number, perSide: number): Promise<FlowTile | null>;
  /** ground height in metres as drawn (exaggeration included), or null when the terrain is off or not loaded */
  groundAt?: (lon: number, lat: number) => number | null;
  /** streaks per tile side at a tile level, before thinning */
  perSide(z: number): number;
  reducedMotion: boolean;
}

export class WindFlow {
  readonly canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private variant = "";
  private readonly loc: Record<string, WebGLUniformLocation | null> = {};
  private corner: WebGLBuffer | null = null;
  private readonly tiles = new Map<string, LiveTile>();
  private readonly pending = new Set<string>();
  private epoch = 0;
  private lastDraw = 0;
  private lost = false;
  private readonly clip = new Float64Array(4);
  private alpha = 1;
  private wantHidden = false;
  /** share of streaks drawn; the frame governor lowers it on a struggling device */
  density = 1;
  drawn = 0;

  constructor(host: HTMLElement, before: Element | null, private readonly tap: ProjectionTap, private readonly o: WindFlowOptions) {
    const c = document.createElement("canvas");
    c.setAttribute("aria-hidden", "true");
    c.dataset.vtWindFlow = "";
    c.style.cssText = "position:absolute;inset:0;width:100%;height:100%;pointer-events:none";
    host.insertBefore(c, before);
    this.canvas = c;
    c.addEventListener("webglcontextlost", this.onLost);
    c.addEventListener("webglcontextrestored", this.onRestored);
    this.gl = c.getContext("webgl2", { alpha: true, antialias: false, depth: false, stencil: false, premultipliedAlpha: true, powerPreference: "low-power" });
  }

  private readonly onLost = (e: Event) => { e.preventDefault(); this.lost = true; };
  private readonly onRestored = () => {
    this.lost = false;
    this.program = null; this.corner = null; this.variant = "";
    this.tiles.forEach((t) => { t.buf = null; t.eleBuf = null; t.eleDirty = true; });
  };

  setAlpha(a: number): void { this.alpha = a; }
  setHidden(h: boolean): void { this.wantHidden = h; this.canvas.style.display = h ? "none" : ""; }

  /** new wind data: fade the old streaks out and build new ones */
  refresh(nowMs: number): void {
    this.epoch++;
    this.pending.clear();
    this.tiles.forEach((t) => { t.dyingAt ??= nowMs; });
    const old = Array.from(this.tiles.values());
    this.tiles.clear();
    old.forEach((t, i) => this.tiles.set(`old${this.epoch}:${i}`, t));
  }

  /** STREAM step of the frame loop: build the tiles in view, retire the rest. */
  setTiles(ids: readonly FlowTileId[], nowMs: number): void {
    const want = new Set(ids.map((t) => `${t.z}/${t.x}/${t.y}`));
    this.tiles.forEach((t, k) => { if (!want.has(k)) t.dyingAt ??= nowMs; else if (t.dyingAt !== null) { t.dyingAt = null; t.bornAt = nowMs - FADE_IN_MS / 2; } });
    for (const id of ids) {
      const key = `${id.z}/${id.x}/${id.y}`;
      if (this.tiles.has(key) || this.pending.has(key)) continue;
      this.pending.add(key);
      const epoch = this.epoch, n = 2 ** id.z;
      this.o.fetchTile(id.z, ((id.x % n) + n) % n, id.y, this.o.perSide(id.z)).then((data) => {
        if (epoch !== this.epoch) return;
        this.pending.delete(key);
        if (!data) return;
        const at = performance.now();
        this.tiles.set(key, {
          id, data, buf: null, ele: new Float32Array(data.count * FLOW_SEGS), eleBuf: null, eleDirty: true, eleAt: -1e9, bornAt: at, dyingAt: null,
        });
      }, () => { if (epoch === this.epoch) this.pending.delete(key); });
    }
  }

  /** Lift each streak to the ground under it. A few tiles a frame; asked again every 2 s because terrain sharpens as it loads. */
  sampleGround(nowMs: number): void {
    if (!this.o.groundAt || this.wantHidden) return;
    let budget = 1;
    this.tiles.forEach((t) => {
      if (budget <= 0 || nowMs - t.eleAt < 2_000 || t.dyingAt !== null) return;
      budget--;
      t.eleAt = nowMs + (t.id.x & 7) * 40;
      for (let s = 0; s < t.data.count; s++) {
        const h = this.o.groundAt!(t.data.seeds[s * 2], t.data.seeds[s * 2 + 1]);
        const e = h === null || !Number.isFinite(h) ? 0 : Math.max(0, h) + 20;
        if (Math.abs(t.ele[s * FLOW_SEGS] - e) < 5) continue;
        t.ele.fill(e, s * FLOW_SEGS, (s + 1) * FLOW_SEGS);
        t.eleDirty = true;
      }
    });
  }

  /** drop the lift when terrain goes off */
  flatten(): void { this.tiles.forEach((t) => { t.ele.fill(0); t.eleDirty = true; }); }

  /** RENDER step. `minGapMs` skips a frame the probe has already drawn, and paces an idle map. */
  draw(nowMs: number, minGapMs = 0): void {
    const gl = this.gl;
    if (!gl || this.lost || this.wantHidden || !this.tap.fp.valid || nowMs - this.lastDraw < minGapMs) return;
    this.lastDraw = nowMs;
    const cw = this.canvas.clientWidth, ch = this.canvas.clientHeight;
    if (!cw || !ch) return;
    const dpr = Math.min(surfacePixelRatio(), Math.sqrt(MAX_PIXELS / (cw * ch)));
    const W = Math.round(cw * dpr), H = Math.round(ch * dpr);
    if (this.canvas.width !== W || this.canvas.height !== H) { this.canvas.width = W; this.canvas.height = H; }
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    this.drawn = 0;
    if (!this.tiles.size || this.alpha <= 0) return;
    if (this.tap.variant !== this.variant && this.program) { gl.deleteProgram(this.program); this.program = null; }
    if (!this.program) this.compile(gl);
    if (!this.program) return;
    gl.useProgram(this.program);
    gl.uniformMatrix4fv(this.loc.u_projection_matrix, false, this.tap.fp.main);
    gl.uniformMatrix4fv(this.loc.u_projection_fallback_matrix, false, this.tap.fp.fallback);
    gl.uniform4fv(this.loc.u_projection_tile_mercator_coords, this.tap.tileMerc);
    gl.uniform4fv(this.loc.u_projection_clipping_plane, this.tap.plane);
    gl.uniform1f(this.loc.u_projection_transition, this.tap.fp.t);
    gl.uniform2f(this.loc.u_viewport, cw, ch);
    gl.uniform1f(this.loc.u_time, (nowMs / 1000) % 1000);
    gl.uniform1f(this.loc.u_still, this.o.reducedMotion ? 1 : 0);
    gl.uniform1f(this.loc.u_density, this.density);
    gl.uniform1f(this.loc.u_cosc, Math.cos((this.tap.cam.lat * Math.PI) / 180));
    projectFrameClip(this.tap.fp, this.tap.cam.x, this.tap.cam.y, 0, this.clip);
    gl.uniform1f(this.loc.u_wc, Math.max(1e-9, this.clip[2]));
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.corner ??= this.makeCorners(gl);
    this.tiles.forEach((t, key) => {
      let a = Math.min(1, (nowMs - t.bornAt) / FADE_IN_MS);
      if (t.dyingAt !== null) {
        a *= 1 - (nowMs - t.dyingAt) / FADE_OUT_MS;
        if (a <= 0) { this.free(gl, t); this.tiles.delete(key); return; }
      }
      if (!t.data.count) return;
      const size = 1 / 2 ** t.id.z, px = 2 ** (this.tap.cam.zoom - t.id.z);
      gl.uniform3f(this.loc.u_tile, t.id.x * size, t.id.y * size, size);
      gl.uniform1f(this.loc.u_px, px);
      gl.uniform1f(this.loc.u_tail, streakPx(24) * 0.72 * px);
      gl.uniform1f(this.loc.u_alpha, Math.max(0, a) * this.alpha);
      this.bindTile(gl, t);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, t.data.count * FLOW_SEGS);
      this.drawn += t.data.count;
    });
  }

  private makeCorners(gl: WebGL2RenderingContext): WebGLBuffer | null {
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, -1, 0, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
    return b;
  }

  private bindTile(gl: WebGL2RenderingContext, t: LiveTile): void {
    if (!t.buf) {
      t.buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, t.buf);
      gl.bufferData(gl.ARRAY_BUFFER, t.data.data, gl.STATIC_DRAW);
    }
    if (!t.eleBuf || t.eleDirty) {
      t.eleBuf ??= gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, t.eleBuf);
      gl.bufferData(gl.ARRAY_BUFFER, t.ele, gl.DYNAMIC_DRAW);
      t.eleDirty = false;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.corner);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, t.buf);
    const s = FLOW_STRIDE * 4;
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, s, 0); gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, s, 16); gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, s, 32); gl.vertexAttribDivisor(3, 1);
    gl.bindBuffer(gl.ARRAY_BUFFER, t.eleBuf);
    gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 1, gl.FLOAT, false, 4, 0); gl.vertexAttribDivisor(4, 1);
  }

  private compile(gl: WebGL2RenderingContext): void {
    const mk = (type: number, src: string) => {
      const sh = gl.createShader(type)!;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(`windFlow: ${gl.getShaderInfoLog(sh)}`);
      return sh;
    };
    const p = gl.createProgram()!;
    gl.attachShader(p, mk(gl.VERTEX_SHADER, FLOW_VERT(this.tap.prelude, this.tap.define)));
    gl.attachShader(p, mk(gl.FRAGMENT_SHADER, FLOW_FRAG));
    ["a_corner", "a_seg", "a_flow", "a_wind", "a_ele"].forEach((n, i) => gl.bindAttribLocation(p, i, n));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`windFlow: ${gl.getProgramInfoLog(p)}`);
    for (const n of ["u_projection_matrix", "u_projection_fallback_matrix", "u_projection_tile_mercator_coords", "u_projection_clipping_plane",
      "u_projection_transition", "u_viewport", "u_time", "u_still", "u_density", "u_cosc", "u_wc", "u_tile", "u_px", "u_tail", "u_alpha"]) this.loc[n] = gl.getUniformLocation(p, n);
    this.program = p;
    this.variant = this.tap.variant;
  }

  private free(gl: WebGL2RenderingContext, t: LiveTile): void {
    if (t.buf) gl.deleteBuffer(t.buf);
    if (t.eleBuf) gl.deleteBuffer(t.eleBuf);
  }

  /** Law IV: frees every buffer, the program, the context and the canvas. Safe to call twice. */
  dispose(): void {
    this.epoch++;
    const gl = this.gl;
    this.gl = null;
    if (gl) {
      this.tiles.forEach((t) => this.free(gl, t));
      if (this.corner) gl.deleteBuffer(this.corner);
      if (this.program) gl.deleteProgram(this.program);
      gl.getExtension("WEBGL_lose_context")?.loseContext();
    }
    this.tiles.clear();
    this.pending.clear();
    this.canvas.removeEventListener("webglcontextlost", this.onLost);
    this.canvas.removeEventListener("webglcontextrestored", this.onRestored);
    this.canvas.remove();
  }
}
