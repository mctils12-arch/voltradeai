// POLE CAPS — the globe's north/south caps without the "fan" (human
// 2026-12-10, screenshot of the Arctic: "the north and south pole problem
// you see the poles like i dont want it to look like this").
//
// WHY THE FAN EXISTS: web-mercator imagery stops at ±85.0511°. On the globe
// MapLibre closes the hole by extending each top-row (bottom-row) tile to a
// single pole vertex, so every edge PIXEL is stretched into a long thin wedge
// that converges on the pole — the radial streak fan in the screenshot. No
// imagery exists up there to draw; the wedges are those few edge pixels.
//
// WHAT THIS DRAWS INSTEAD: a cap mesh over the same ±85.05°→90° region,
// drawn directly above the base imagery (so it hides the fan and nothing
// else). Its colour at the 85.05° edge is the imagery's OWN edge row,
// sampled once from the level-0 tile, so the seam matches; moving poleward
// the colour is smoothed across longitude and finally converges on the
// edge's mean — a soft, streak-free cap. Honest by construction: it is a
// smoothed continuation of real edge colour, presented as the
// no-imagery-here region it is, never invented polar detail. When the base
// imagery is hidden (night / minimal presets) the cap is the dark base.
//
// GLOBE ONLY: in the flat map these latitudes are off the map. The cap fades
// with MapLibre's own globeness so the globe→flat morph never pops.
//
// Projection: unit-sphere positions on the CPU in MapLibre's globe frame
// (x = sin(lon)·cos(lat), y = sin(lat), z = cos(lon)·cos(lat)), times the
// layer's main matrix; far-side clipping uses MapLibre's own clipping-plane
// z (globeComputeClippingZ), so the cap hides behind the planet exactly as
// the imagery does.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { customLayerTransition } from "./glElev";

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;
export type Rgb = [number, number, number];

/** mercator's latitude limit — where real imagery ends */
export const MERC_MAX_LAT = 85.05112878;
/** longitude segments around each cap */
export const CAP_LON_SEGMENTS = 128;
/** rings from the imagery edge to the pole, and how much each is smoothed:
 *  [latitude, longitude-blur radius in segments, pull toward the mean 0..1] */
export const CAP_RINGS: ReadonlyArray<readonly [number, number, number]> = [
  [MERC_MAX_LAT, 1, 0],
  [85.8, 4, 0.1],
  [87.0, 10, 0.35],
  [88.5, 24, 0.7],
  [90.0, 0, 1],
];
/** the dark base colour (matches the style's background) */
export const DARK_CAP: Rgb = [5, 10, 19];

/** circular box blur of a colour ring (radius in samples) */
export function blurRing(ring: Rgb[], radius: number): Rgb[] {
  const n = ring.length;
  if (radius <= 0 || n === 0) return ring.map((c) => [c[0], c[1], c[2]] as Rgb);
  const out: Rgb[] = [];
  const w = 2 * radius + 1;
  for (let i = 0; i < n; i++) {
    let r = 0, g = 0, b = 0;
    for (let k = -radius; k <= radius; k++) {
      const c = ring[((i + k) % n + n) % n];
      r += c[0]; g += c[1]; b += c[2];
    }
    out.push([r / w, g / w, b / w]);
  }
  return out;
}

export function meanColor(ring: Rgb[]): Rgb {
  if (!ring.length) return [...DARK_CAP] as Rgb;
  let r = 0, g = 0, b = 0;
  for (const c of ring) { r += c[0]; g += c[1]; b += c[2]; }
  return [r / ring.length, g / ring.length, b / ring.length];
}

/** resample an edge row (any length) to `n` longitude bins by averaging */
export function binRow(row: Rgb[], n: number): Rgb[] {
  if (!row.length) return Array.from({ length: n }, () => [...DARK_CAP] as Rgb);
  const out: Rgb[] = [];
  for (let i = 0; i < n; i++) {
    const a = Math.floor((i * row.length) / n);
    const b = Math.max(a + 1, Math.floor(((i + 1) * row.length) / n));
    const slice = row.slice(a, b);
    out.push(meanColor(slice));
  }
  return out;
}

/** unit-sphere position in MapLibre's globe frame */
export function spherePos(lonDeg: number, latDeg: number): [number, number, number] {
  const lon = (lonDeg * Math.PI) / 180, lat = (latDeg * Math.PI) / 180;
  const c = Math.cos(lat);
  return [Math.sin(lon) * c, Math.sin(lat), Math.cos(lon) * c];
}

/** floats per vertex: xyz + rgba */
export const CAP_STRIDE = 7;

/**
 * One cap as an indexed triangle mesh. `edge` = the imagery's edge colours
 * west→east starting at lon −180 (CAP_LON_SEGMENTS of them).
 */
export function buildCapMesh(edge: Rgb[], north: boolean): { verts: Float32Array; indices: Uint16Array } {
  const n = CAP_LON_SEGMENTS;
  const mean = meanColor(edge);
  const rings = CAP_RINGS.length;
  const cols = n + 1; // duplicate seam column so the ring closes cleanly
  const verts = new Float32Array(rings * cols * CAP_STRIDE);
  let o = 0;
  for (let r = 0; r < rings; r++) {
    const [lat, blur, pull] = CAP_RINGS[r];
    const ring = blurRing(edge, blur);
    for (let j = 0; j < cols; j++) {
      const lon = -180 + (360 * j) / n;
      const c = ring[j % n] || mean;
      const p = spherePos(lon, north ? lat : -lat);
      verts[o++] = p[0]; verts[o++] = p[1]; verts[o++] = p[2];
      verts[o++] = (c[0] + (mean[0] - c[0]) * pull) / 255;
      verts[o++] = (c[1] + (mean[1] - c[1]) * pull) / 255;
      verts[o++] = (c[2] + (mean[2] - c[2]) * pull) / 255;
      verts[o++] = 1;
    }
  }
  const idx: number[] = [];
  for (let r = 0; r < rings - 1; r++) {
    for (let j = 0; j < n; j++) {
      const a = r * cols + j, b = a + 1, c = a + cols, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  }
  return { verts, indices: new Uint16Array(idx) };
}

/**
 * The imagery's edge rows from its level-0 tile (one 256² image covering
 * the whole mercator world): north = rows 0..2, south = the last three.
 * Resolves null when the tile cannot be read (network, CORS) — the caller
 * keeps the dark cap.
 */
export async function sampleEdgeRows(tileUrl: string, signal?: AbortSignal): Promise<{ north: Rgb[]; south: Rgb[] } | null> {
  try {
    const r = await fetch(tileUrl, { signal, mode: "cors" });
    if (!r.ok) return null;
    const bmp = await createImageBitmap(await r.blob());
    const w = bmp.width, h = bmp.height;
    const canvas: OffscreenCanvas | HTMLCanvasElement = typeof OffscreenCanvas !== "undefined"
      ? new OffscreenCanvas(w, h)
      : Object.assign(document.createElement("canvas"), { width: w, height: h });
    const ctx = (canvas as any).getContext("2d", { willReadFrequently: true }) as CanvasRenderingContext2D | null;
    if (!ctx) return null;
    ctx.drawImage(bmp, 0, 0);
    bmp.close?.();
    const rows = (y0: number): Rgb[] => {
      const d = ctx.getImageData(0, y0, w, 3).data;
      const out: Rgb[] = [];
      for (let x = 0; x < w; x++) {
        let rr = 0, gg = 0, bb = 0;
        for (let k = 0; k < 3; k++) { const i = (k * w + x) * 4; rr += d[i]; gg += d[i + 1]; bb += d[i + 2]; }
        out.push([rr / 3, gg / 3, bb / 3]);
      }
      return out;
    };
    return { north: rows(0), south: rows(h - 3) };
  } catch {
    return null;
  }
}

const VERT = `#version 300 es
precision highp float;
uniform mat4 u_matrix;
uniform vec4 u_clip;
in vec3 a_pos;
in vec4 a_color;
out vec4 v_color;
void main() {
  vec4 p = u_matrix * vec4(a_pos, 1.0);
  // MapLibre's globeComputeClippingZ: the far hemisphere clips like the imagery
  p.z = (1.0 - (dot(a_pos, u_clip.xyz) + u_clip.w)) * p.w;
  gl_Position = p;
  v_color = a_color;
}`;

const FRAG = `#version 300 es
precision mediump float;
uniform float u_alpha;
in vec4 v_color;
out vec4 o;
void main() { o = vec4(v_color.rgb, v_color.a * u_alpha); }`;

export class PoleCapLayer implements CustomLayerInterface {
  readonly id: string;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private map: MapLibreMap | null = null;
  private glRef: AnyGl | null = null;
  private program: WebGLProgram | null = null;
  private vbo: WebGLBuffer | null = null;
  private ibo: WebGLBuffer | null = null;
  private aPos = -1;
  private aColor = -1;
  private uMatrix: WebGLUniformLocation | null = null;
  private uClip: WebGLUniformLocation | null = null;
  private uAlpha: WebGLUniformLocation | null = null;
  private verts: Float32Array;
  private indices: Uint16Array;
  private northCount = 0;
  private dirty = true;
  private failed = 0;
  private sampled: { north: Rgb[]; south: Rgb[] } | null = null;
  private dark = false;

  constructor(id = "pole-caps") {
    this.id = id;
    const flat = Array.from({ length: CAP_LON_SEGMENTS }, () => [...DARK_CAP] as Rgb);
    const m = this.combine(flat, flat);
    this.verts = m.verts; this.indices = m.indices;
  }

  /** the imagery's edge rows (from sampleEdgeRows); null keeps the dark cap */
  setEdgeRows(rows: { north: Rgb[]; south: Rgb[] } | null): void {
    this.sampled = rows;
    this.rebuild();
  }

  /** base imagery hidden (night/minimal presets): cap = the dark base */
  setDark(dark: boolean): void {
    if (dark === this.dark) return;
    this.dark = dark;
    this.rebuild();
  }

  private rebuild(): void {
    const dark = Array.from({ length: CAP_LON_SEGMENTS }, () => [...DARK_CAP] as Rgb);
    const s = !this.dark && this.sampled ? this.sampled : null;
    const m = this.combine(s ? binRow(s.north, CAP_LON_SEGMENTS) : dark, s ? binRow(s.south, CAP_LON_SEGMENTS) : dark);
    this.verts = m.verts; this.indices = m.indices;
    this.dirty = true;
    this.map?.triggerRepaint();
  }

  private combine(northEdge: Rgb[], southEdge: Rgb[]): { verts: Float32Array; indices: Uint16Array } {
    const n = buildCapMesh(northEdge, true);
    const s = buildCapMesh(southEdge, false);
    const vCount = n.verts.length / CAP_STRIDE;
    const verts = new Float32Array(n.verts.length + s.verts.length);
    verts.set(n.verts, 0); verts.set(s.verts, n.verts.length);
    const indices = new Uint16Array(n.indices.length + s.indices.length);
    indices.set(n.indices, 0);
    for (let i = 0; i < s.indices.length; i++) indices[n.indices.length + i] = s.indices[i] + vCount;
    this.northCount = n.indices.length;
    return { verts, indices };
  }

  onAdd(map: MapLibreMap, gl: AnyGl): void {
    this.map = map;
    this.glRef = gl;
    this.dirty = true;
  }

  onRemove(_map: MapLibreMap, gl: AnyGl): void {
    try {
      if (this.program) gl.deleteProgram(this.program);
      if (this.vbo) gl.deleteBuffer(this.vbo);
      if (this.ibo) gl.deleteBuffer(this.ibo);
    } catch (err) {
      // a lost context invalidates the handles anyway — dropping them is the teardown
      console.debug("PoleCapLayer: GL delete on a lost context", err);
    }
    this.program = null; this.vbo = null; this.ibo = null;
    this.dirty = true;
    this.map = null;
  }

  /** Law IV explicit teardown */
  dispose(): void {
    const gl = this.glRef;
    this.glRef = null;
    if (gl) this.onRemove(null as unknown as MapLibreMap, gl);
  }

  /** triangles in the north cap (the rest are the south cap) — for tests */
  getNorthIndexCount(): number { return this.northCount; }

  render(gl: AnyGl, args: CustomRenderMethodInput): void {
    if (this.failed >= 3) return;
    const pd = args.defaultProjectionData;
    const t = customLayerTransition(this.map, pd);
    // globe only: fade in over the last stretch of the flat→globe morph
    const alpha = Math.min(1, Math.max(0, (t - 0.9) / 0.1));
    if (alpha <= 0) return;
    try {
      if (!this.program) this.compile(gl);
      if (!this.program) return;
      gl.useProgram(this.program);
      gl.uniformMatrix4fv(this.uMatrix, false, pd.mainMatrix as Float32Array);
      gl.uniform4f(this.uClip, pd.clippingPlane[0], pd.clippingPlane[1], pd.clippingPlane[2], pd.clippingPlane[3]);
      gl.uniform1f(this.uAlpha, alpha);
      if (!this.vbo) this.vbo = gl.createBuffer();
      if (!this.ibo) this.ibo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
      if (this.dirty) {
        gl.bufferData(gl.ARRAY_BUFFER, this.verts, gl.STATIC_DRAW);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.indices, gl.STATIC_DRAW);
        this.dirty = false;
      }
      const stride = CAP_STRIDE * 4;
      gl.enableVertexAttribArray(this.aPos);
      gl.vertexAttribPointer(this.aPos, 3, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(this.aColor);
      gl.vertexAttribPointer(this.aColor, 4, gl.FLOAT, false, stride, 12);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.DEPTH_TEST);
      gl.drawElements(gl.TRIANGLES, this.indices.length, gl.UNSIGNED_SHORT, 0);
      gl.disableVertexAttribArray(this.aPos);
      gl.disableVertexAttribArray(this.aColor);
      this.failed = 0;
    } catch (e) {
      this.failed++;
      try { if (this.program) gl.deleteProgram(this.program); } catch (err2) { console.debug("PoleCapLayer: delete after failure", err2); }
      this.program = null; this.vbo = null; this.ibo = null; this.dirty = true;
      // eslint-disable-next-line no-console
      console.error(`PoleCapLayer: render failure ${this.failed}/3 (map continues):`, e);
    }
  }

  private compile(gl: AnyGl): void {
    const mk = (type: number, src: string): WebGLShader => {
      const sh = gl.createShader(type);
      if (!sh) throw new Error("PoleCapLayer: createShader failed");
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error("PoleCapLayer: shader compile failed: " + log);
      }
      return sh;
    };
    const vs = mk(gl.VERTEX_SHADER, VERT);
    const fs = mk(gl.FRAGMENT_SHADER, FRAG);
    const p = gl.createProgram();
    if (!p) throw new Error("PoleCapLayer: createProgram failed");
    gl.attachShader(p, vs); gl.attachShader(p, fs);
    gl.linkProgram(p);
    gl.deleteShader(vs); gl.deleteShader(fs);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(p);
      gl.deleteProgram(p);
      throw new Error("PoleCapLayer: link failed: " + log);
    }
    this.program = p;
    this.aPos = gl.getAttribLocation(p, "a_pos");
    this.aColor = gl.getAttribLocation(p, "a_color");
    this.uMatrix = gl.getUniformLocation(p, "u_matrix");
    this.uClip = gl.getUniformLocation(p, "u_clip");
    this.uAlpha = gl.getUniformLocation(p, "u_alpha");
  }
}

// ── Law IV budget declaration ──────────────────────────────────────────────
// two caps × 5 rings × 129 columns = 1,290 vertices, ~2.5k triangles; fixed.
export const maxFeatures = 2;
export const vramBudget = 1; // MB
