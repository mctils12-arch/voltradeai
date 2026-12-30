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
// REAL IMAGERY (2026-12-10, human: "built it but it must work seamlessly
// with the map and get updated with the sat imagery"): when the server has
// baked a polar image (server/polarImagery.ts — NASA Blue Marble with that
// day's VIIRS pass composited over it, in each pole's own polar
// stereographic projection), the cap DRAPES it: each vertex carries its
// texture coordinate from shared/polarStereo.ts, the same formula the bake
// used to ask for the image, so the picture lands on the ground it shows.
// The textured cap starts at 84° and fades in to full opacity by 85.05°,
// blending over the last degree of the map's own imagery instead of
// butting against it — no seam line. The edge-colour fill below is the
// fallback while no image has arrived (or when the bake failed).
//
// FALLBACK — a cap mesh over the same ±85.05°→90° region,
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
// The sea around the poles takes the same blue as the photo's (lib/seaTone.ts):
// the edge row and the baked "map" picture are in Esri's own colours.
//
// Projection: unit-sphere positions on the CPU in MapLibre's globe frame
// (x = sin(lon)·cos(lat), y = sin(lat), z = cos(lon)·cos(lat)), times the
// layer's main matrix; far-side clipping uses MapLibre's own clipping-plane
// z (globeComputeClippingZ), so the cap hides behind the planet exactly as
// the imagery does.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { beginProgram, takeProgram } from "./models/programCache";
import { customLayerTransition } from "./glElev";
import { SEA_GLSL, seaTone, seaUniforms, setSea } from "./seaTone";
import { polarUv, POLAR_IMAGE_HALF_M, type Pole } from "../../../shared/polarStereo";

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

/** What the map knows about each pole's baked image (the response headers). */
export type PolarImageInfo = { date: string; daily: number; variant: "map" | "daily" };

/**
 * The imagery date's hover-note suffix naming the poles' source and freshness
 * (Law V). Empty under the night base or before any polar image has arrived.
 * Kept here, next to the cap that draws the image, so the page's status bar
 * stays a short render block.
 */
export function polarImageryNote(info: Partial<Record<Pole, PolarImageInfo>>, night: boolean): string {
  const pInfo = info.north || info.south;
  if (night || !pInfo) return "";
  if (pInfo.variant === "daily") {
    return ` · Poles above 85°: the VIIRS pass of ${pInfo.date} in NASA's polar projection` +
      ` (north ${Math.round((info.north?.daily ?? 0) * 100)}%, south ${Math.round((info.south?.daily ?? 0) * 100)}% from that pass; Blue Marble where the satellite saw no daylight), colour-matched to the map's tiles for that day.`;
  }
  return " · Poles above 85°: NASA Blue Marble shaded relief (cloud-free monthly mosaic, polar projection), colour-matched to this imagery at the 85° edge.";
}
export type Rgb = [number, number, number];
/** NASA's sea is matched to Esri's colours by channel, not depth by depth: it lies wider around the scale. */
const POLAR_SEA_REACH = [30, 70] as const;

/** mercator's latitude limit — where real imagery ends */
export const MERC_MAX_LAT = 85.05112878;
/** longitude segments around each cap */
export const CAP_LON_SEGMENTS = 128;
/** rings from below the imagery edge to the pole:
 *  [latitude, fallback longitude-blur radius in segments, fallback pull toward
 *   the mean 0..1, textured-cap opacity, fallback opacity].
 *  Below 85.05° only the TEXTURED cap draws (fading in over the map's own
 *  imagery); the edge-colour fallback starts exactly at the edge. */
export const CAP_RINGS: ReadonlyArray<readonly [number, number, number, number, number]> = [
  [84.0, 1, 0, 0, 0],
  [84.35, 1, 0, 0.2, 0],
  [84.7, 1, 0, 0.6, 0],
  [MERC_MAX_LAT, 1, 0, 1, 1],
  [85.8, 4, 0.1, 1, 1],
  [86.5, 8, 0.25, 1, 1],
  [87.3, 14, 0.45, 1, 1],
  [88.0, 20, 0.6, 1, 1],
  [88.7, 28, 0.75, 1, 1],
  [89.4, 40, 0.9, 1, 1],
  [90.0, 0, 1, 1, 1],
];
/** first ring of the edge-colour fallback (the mercator edge) */
export const CAP_FALLBACK_FIRST_RING = 3;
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

/** floats per vertex: xyz + fallback rgb + fallback alpha + uv + textured alpha */
export const CAP_STRIDE = 10;

/**
 * One cap as an indexed triangle mesh. `edge` = the imagery's edge colours
 * west→east starting at lon −180 (CAP_LON_SEGMENTS of them).
 */
export function buildCapMesh(edge: Rgb[], north: boolean, halfM = POLAR_IMAGE_HALF_M): { verts: Float32Array; indices: Uint16Array } {
  const n = CAP_LON_SEGMENTS;
  const mean = meanColor(edge);
  const rings = CAP_RINGS.length;
  const cols = n + 1; // duplicate seam column so the ring closes cleanly
  const verts = new Float32Array(rings * cols * CAP_STRIDE);
  let o = 0;
  for (let r = 0; r < rings; r++) {
    const [lat, blur, pull, texAlpha, fbAlpha] = CAP_RINGS[r];
    const ring = blurRing(edge, blur);
    const pole: Pole = north ? "north" : "south";
    for (let j = 0; j < cols; j++) {
      const lon = -180 + (360 * j) / n;
      const c = ring[j % n] || mean;
      const sLat = north ? lat : -lat;
      const p = spherePos(lon, sLat);
      const uv = polarUv(pole, lon, sLat, halfM);
      verts[o++] = p[0]; verts[o++] = p[1]; verts[o++] = p[2];
      verts[o++] = (c[0] + (mean[0] - c[0]) * pull) / 255;
      verts[o++] = (c[1] + (mean[1] - c[1]) * pull) / 255;
      verts[o++] = (c[2] + (mean[2] - c[2]) * pull) / 255;
      verts[o++] = fbAlpha;
      verts[o++] = uv[0]; verts[o++] = uv[1];
      verts[o++] = texAlpha;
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
in vec2 a_uv;
in float a_texAlpha;
out vec4 v_color;
out vec2 v_uv;
out float v_texAlpha;
void main() {
  vec4 p = u_matrix * vec4(a_pos, 1.0);
  // MapLibre's globeComputeClippingZ: the far hemisphere clips like the imagery
  p.z = (1.0 - (dot(a_pos, u_clip.xyz) + u_clip.w)) * p.w;
  gl_Position = p;
  v_color = a_color;
  v_uv = a_uv;
  v_texAlpha = a_texAlpha;
}`;

const FRAG = `#version 300 es
precision mediump float;
uniform float u_alpha;
uniform float u_hasTex;
uniform sampler2D u_tex;
in vec4 v_color;
in vec2 v_uv;
in float v_texAlpha;
out vec4 o;
uniform float u_sea;${SEA_GLSL}
void main() {
  if (u_hasTex > 0.5) {
    vec3 c = texture(u_tex, v_uv).rgb;
    o = vec4(u_sea > 0.5 ? seaTone(c, c, c) : c, v_texAlpha * u_alpha);
  } else {
    o = vec4(v_color.rgb, v_color.a * u_alpha);
  }
}`;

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
  private uHasTex: WebGLUniformLocation | null = null;
  private uTex: WebGLUniformLocation | null = null;
  private uSea: WebGLUniformLocation | null = null;
  private sea: ReturnType<typeof seaUniforms> | null = null;
  /** poles whose picture is in Esri's colours */
  private esri: Record<Pole, boolean> = { north: false, south: false };
  private aUv = -1;
  private aTexAlpha = -1;
  /** per-pole baked image: the bitmap waiting for upload, and its GL texture */
  private images: Record<Pole, ImageBitmap | null> = { north: null, south: null };
  private textures: Record<Pole, WebGLTexture | null> = { north: null, south: null };
  private texDirty: Record<Pole, boolean> = { north: false, south: false };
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
    const toned = (row: Rgb[]) => row.map((c) => [...seaTone(c, 0)] as Rgb);
    this.sampled = rows && { north: toned(rows.north), south: toned(rows.south) };
    this.rebuild();
  }

  /**
   * The baked polar image for one pole (server/polarImagery.ts), or null to
   * fall back to the edge-colour cap. Uploaded on the next frame (one
   * texture upload per pole, never per frame). `esri`: it is matched to
   * Esri's colours, so its sea takes the tone the photo's sea is shown in.
   */
  setImage(pole: Pole, image: ImageBitmap | null, esri = false): void {
    this.esri[pole] = esri;
    const old = this.images[pole];
    if (old && old !== image) old.close?.();
    this.images[pole] = image;
    this.texDirty[pole] = true;
    this.map?.triggerRepaint();
  }

  /** true once a baked image is on the GPU for that pole */
  hasImage(pole: Pole): boolean { return !!this.images[pole]; }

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
    // only the wide map shows it: begun now, it is there when the first zoom out needs it
    beginProgram(gl, VERT, FRAG);
  }

  onRemove(_map: MapLibreMap, gl: AnyGl): void {
    try {
      if (this.program) gl.deleteProgram(this.program);
      if (this.vbo) gl.deleteBuffer(this.vbo);
      if (this.ibo) gl.deleteBuffer(this.ibo);
      for (const p of ["north", "south"] as Pole[]) if (this.textures[p]) gl.deleteTexture(this.textures[p]);
    } catch (err) {
      // a lost context invalidates the handles anyway — dropping them is the teardown
      console.debug("PoleCapLayer: GL delete on a lost context", err);
    }
    this.program = null; this.vbo = null; this.ibo = null;
    this.textures = { north: null, south: null };
    // a re-add re-uploads the images still held
    this.texDirty = { north: !!this.images.north, south: !!this.images.south };
    this.dirty = true;
    this.map = null;
  }

  /** Law IV explicit teardown */
  dispose(): void {
    const gl = this.glRef;
    this.glRef = null;
    if (gl) this.onRemove(null as unknown as MapLibreMap, gl);
    for (const p of ["north", "south"] as Pole[]) { this.images[p]?.close?.(); this.images[p] = null; }
  }

  /** upload a pending baked image (mipmapped, anisotropic — Law II.9) */
  private uploadTexture(gl: AnyGl, pole: Pole): void {
    this.texDirty[pole] = false;
    const img = this.images[pole];
    if (!img) {
      if (this.textures[pole]) gl.deleteTexture(this.textures[pole]);
      this.textures[pole] = null;
      return;
    }
    const tex = this.textures[pole] ?? gl.createTexture();
    this.textures[pole] = tex;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
    if (aniso) {
      // MapLibre asked for it when the map was made; asking again waits for the picture just handed over (0.08 s)
      const max = (this.map as unknown as { painter?: { context?: { extTextureFilterAnisotropicMax?: number } } } | null)?.painter?.context?.extTextureFilterAnisotropicMax
        ?? gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) as number;
      gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, max);
    }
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
      for (const p of ["north", "south"] as Pole[]) if (this.texDirty[p]) this.uploadTexture(gl, p);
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
      gl.enableVertexAttribArray(this.aUv);
      gl.vertexAttribPointer(this.aUv, 2, gl.FLOAT, false, stride, 28);
      gl.enableVertexAttribArray(this.aTexAlpha);
      gl.vertexAttribPointer(this.aTexAlpha, 1, gl.FLOAT, false, stride, 36);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.DEPTH_TEST);
      gl.activeTexture(gl.TEXTURE0);
      gl.uniform1i(this.uTex, 0);
      if (this.sea) setSea(gl, this.sea, 0, POLAR_SEA_REACH);
      // one draw per pole: each cap samples its own baked image (or falls back)
      const parts: Array<[Pole, number, number]> = [
        ["north", 0, this.northCount],
        ["south", this.northCount, this.indices.length - this.northCount],
      ];
      for (const [pole, first, count] of parts) {
        const tex = this.dark ? null : this.textures[pole];
        gl.uniform1f(this.uHasTex, tex ? 1 : 0);
        gl.uniform1f(this.uSea, this.esri[pole] ? 1 : 0);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, first * 2);
      }
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.disableVertexAttribArray(this.aPos);
      gl.disableVertexAttribArray(this.aColor);
      gl.disableVertexAttribArray(this.aUv);
      gl.disableVertexAttribArray(this.aTexAlpha);
      this.failed = 0;
    } catch (e) {
      this.failed++;
      try { if (this.program) gl.deleteProgram(this.program); } catch (err2) { console.debug("PoleCapLayer: delete after failure", err2); }
      this.program = null; this.vbo = null; this.ibo = null; this.dirty = true;
      this.textures = { north: null, south: null };
      this.texDirty = { north: !!this.images.north, south: !!this.images.south };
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
    let p = takeProgram(gl, VERT, FRAG);
    if (!p) {
      const vs = mk(gl.VERTEX_SHADER, VERT);
      const fs = mk(gl.FRAGMENT_SHADER, FRAG);
      const fresh = gl.createProgram();
      if (!fresh) throw new Error("PoleCapLayer: createProgram failed");
      gl.attachShader(fresh, vs); gl.attachShader(fresh, fs);
      gl.linkProgram(fresh);
      gl.deleteShader(vs); gl.deleteShader(fs);
      if (!gl.getProgramParameter(fresh, gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(fresh);
        gl.deleteProgram(fresh);
        throw new Error("PoleCapLayer: link failed: " + log);
      }
      p = fresh;
    }
    this.program = p;
    this.aPos = gl.getAttribLocation(p, "a_pos");
    this.aColor = gl.getAttribLocation(p, "a_color");
    this.uMatrix = gl.getUniformLocation(p, "u_matrix");
    this.uClip = gl.getUniformLocation(p, "u_clip");
    this.uAlpha = gl.getUniformLocation(p, "u_alpha");
    this.uHasTex = gl.getUniformLocation(p, "u_hasTex");
    this.uTex = gl.getUniformLocation(p, "u_tex");
    this.uSea = gl.getUniformLocation(p, "u_sea");
    this.sea = seaUniforms(gl, p);
    this.aUv = gl.getAttribLocation(p, "a_uv");
    this.aTexAlpha = gl.getAttribLocation(p, "a_texAlpha");
  }
}

// ── Law IV budget declaration ──────────────────────────────────────────────
// two caps × 11 rings × 129 columns = 2,838 vertices, ~5k triangles; fixed.
// Two 2048² RGBA textures with mips ≈ 2 × 22 MB.
export const maxFeatures = 2;
export const vramBudget = 48; // MB
