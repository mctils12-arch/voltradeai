// beltRenderer - the graphics half of the space radiation cloud: the gas worked
// out small into two pictures, smoothed, then joined, with the height scale, over whatever
// is already drawn. Works in any WebGL2 context: the map's own while the map is
// up, and one of its own in the space view.
//
// WHY IN THE MAP'S PICTURE: a second canvas the size of the window over the map,
// and page elements for the labels, cost 5 to 6 ms a frame at 2560 x 1305 on a
// laptop (measured 2026-12-28: labels 3, the canvas and its join 3, the gas
// itself under half a millisecond). Drawn here the whole cloud costs what one
// plain see-through colour over the window costs, which is the least it can.
//
// It leaves the context's state as it likes; MapLibre resets its own after every
// custom layer (setDirty, setBaseState).

import { getUnits } from "../units.ts";
import { BELT_FRAG, BELT_JOIN, BELT_MARK_FRAG, BELT_MARK_VERT, BELT_SMOOTH, BELT_VERT } from "./beltShader.ts";
import {
  BELT_PEAK_KM, EARTH_R_KM, FIELD, HEIGHT_MARKS, fieldTexels, markReading, markText, projectPose, scaleAxis, smokeTexels, uniformsOf,
  type BeltGains, type BeltPose, type BeltReading, type V3,
} from "./beltModel.ts";

/** pixels walked at most, computer and phone */
export const MAX_PIXELS = { wide: 230_000, narrow: 90_000 } as const;
const NOISE = 48;
const UNIFORMS = ["cam", "fwd", "right", "up", "earth", "light", "near", "dense", "ground", "rMax", "gain", "gainP", "alpha", "field", "noise", "front", "back", "part", "cam0", "fwd0", "right0", "up0", "deep0", "words", "words4", "page", "from", "sides", "plain"] as const;
interface Pass { program: WebGLProgram; at: Record<string, WebGLUniformLocation | null> }

/** the gas is worked out this much past the edges, so there is some to slide in */
const MARGIN = 1.06;
/** how far the camera may go before the last gas can't be slid under it any more */
const SLIDE = { turn: 0.06, zoom: 1.06 } as const;

type Gl = WebGL2RenderingContext;

export class BeltRenderer {
  error: string | null = null;
  draws = 0;
  /** times the gas was worked out */
  gasDraws = 0;
  private gas!: Pass;
  private smooth!: Pass;
  private join!: Pass;
  private mark!: Pass;
  private vao: WebGLVertexArrayObject | null = null;
  private targets: WebGLFramebuffer[] = []; // the walk's, the smooth one's
  private pictures: WebGLTexture[] = [];
  private textures: WebGLTexture[] = [];
  private small = { w: 0, h: 0 };
  /** the pose the small pictures were made for, and the share of them in use */
  private made: { pose: BeltPose; u: ReturnType<typeof uniformsOf>; pw: number; ph: number } | null = null;
  private words = new Map<string, { row: number; width: number }>();
  private wordsFor: { phone: boolean; dpr: number; units: string; reading: BeltReading | null } | null = null;
  private texts: string[][] = [];
  private sheet = { w: 1, h: 1, dpr: 1 };

  private readonly gl: Gl;
  constructor(gl: Gl) {
    this.gl = gl;
    try { this.setup(gl); } catch (e) { this.error = String(e); this.dispose(); } // nothing half made is left behind
  }

  private setup(gl: Gl): void {
    const shader = (type: number, src: string): WebGLShader => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) { const why = gl.getShaderInfoLog(s); gl.deleteShader(s); throw new Error(`belt shader: ${why}`); }
      return s;
    };
    const pass = (vert: string, frag: string): Pass => {
      const both = [shader(gl.VERTEX_SHADER, vert), shader(gl.FRAGMENT_SHADER, frag)], p = gl.createProgram()!;
      for (const s of both) { gl.attachShader(p, s); gl.deleteShader(s); }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) { const why = gl.getProgramInfoLog(p); gl.deleteProgram(p); throw new Error(`belt program: ${why}`); }
      return { program: p, at: Object.fromEntries(UNIFORMS.map((n) => [n, gl.getUniformLocation(p, `u_${n}`)])) };
    };
    this.gas = pass(BELT_VERT, BELT_FRAG);
    this.smooth = pass(BELT_VERT, BELT_SMOOTH);
    this.join = pass(BELT_VERT, BELT_JOIN);
    this.mark = pass(BELT_MARK_VERT, BELT_MARK_FRAG);
    this.vao = gl.createVertexArray();
    this.unpack(gl);
    const tex = (target: number, wrap: number): WebGLTexture => {
      const t = gl.createTexture()!;
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(target, t);
      for (const f of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(target, f, gl.LINEAR);
      gl.texParameteri(target, gl.TEXTURE_WRAP_S, wrap); gl.texParameteri(target, gl.TEXTURE_WRAP_T, wrap);
      if (target === gl.TEXTURE_3D) gl.texParameteri(target, gl.TEXTURE_WRAP_R, wrap);
      this.textures.push(t);
      return t;
    };
    tex(gl.TEXTURE_2D, gl.CLAMP_TO_EDGE); // 0: the field
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, FIELD.nr, FIELD.ns, 0, gl.RG, gl.UNSIGNED_BYTE, fieldTexels());
    tex(gl.TEXTURE_3D, gl.REPEAT); // 1: the smoke
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, NOISE, NOISE, NOISE, 0, gl.RGBA, gl.UNSIGNED_BYTE, smokeTexels(NOISE));
    gl.bindTexture(gl.TEXTURE_3D, null);
    tex(gl.TEXTURE_2D, gl.CLAMP_TO_EDGE); // 2: the words of the height scale
    this.pictures = [0, 1, 2, 3].map(() => tex(gl.TEXTURE_2D, gl.CLAMP_TO_EDGE)); // near, far; near, near over far
    this.targets = [gl.createFramebuffer()!, gl.createFramebuffer()!];
    gl.useProgram(this.gas.program);
    gl.uniform1i(this.gas.at.field, 0); gl.uniform1i(this.gas.at.noise, 1); gl.uniform1f(this.gas.at.rMax, FIELD.rMax);
    for (const p of [this.smooth, this.join]) { gl.useProgram(p.program); gl.uniform1i(p.at.front, 0); gl.uniform1i(p.at.back, 1); }
    gl.useProgram(this.mark.program);
    gl.uniform1i(this.mark.at.words, 0);
  }

  private unpack(gl: Gl): void {
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
  }
  private begin(gl: Gl, blend: boolean): void {
    gl.bindVertexArray(this.vao);
    for (const c of [gl.DEPTH_TEST, gl.STENCIL_TEST, gl.CULL_FACE, gl.SCISSOR_TEST]) gl.disable(c);
    gl.colorMask(true, true, true, true);
    if (blend) { gl.enable(gl.BLEND); gl.blendEquation(gl.FUNC_ADD); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); } else gl.disable(gl.BLEND);
  }
  private use(gl: Gl, unit: number, target: number, t: WebGLTexture | null): void { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(target, t); }

  /** the small pictures, made again only when the window's size changes */
  private size(gl: Gl, w: number, h: number): void {
    if (this.small.w === w && this.small.h === h) return;
    this.small = { w, h };
    this.unpack(gl);
    this.pictures.forEach((t, i) => {
      this.use(gl, 0, gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.targets[i >> 1]);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + (i & 1), gl.TEXTURE_2D, t, 0);
      if (i & 1) gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    });
  }
  private fit(w: number, h: number): { w: number; h: number } {
    const k = Math.min(1, Math.sqrt((w < 700 ? MAX_PIXELS.narrow : MAX_PIXELS.wide) / Math.max(1, w * h)));
    return { w: Math.max(1, Math.round(w * k)), h: Math.max(1, Math.round(h * k)) };
  }

  /** does the gas have to be worked out again, or can the last one be slid under this camera? */
  stale(pose: BeltPose, w: number, h: number): boolean {
    const a = this.made?.pose.cam, b = pose.cam, f = this.fit(w, h);
    if (!a || this.small.w !== f.w || this.small.h !== f.h) return true;
    const la = Math.hypot(a[0], a[1], a[2]), lb = Math.hypot(b[0], b[1], b[2]);
    return Math.max(la / lb, lb / la) > SLIDE.zoom || Math.acos(Math.min(1, (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (la * lb))) > SLIDE.turn;
  }

  /**
   * Works the gas out for this camera with a share of the pictures' pixels.
   * Leaves its own framebuffer bound.
   */
  gasPass(pose: BeltPose, w: number, h: number, gains: BeltGains, share: number): void {
    const gl = this.gl, f = this.fit(w, h), u = uniformsOf(pose);
    const wide = { ...u, right: u.right.map((v) => v * MARGIN) as unknown as V3, up: u.up.map((v) => v * MARGIN) as unknown as V3 };
    this.begin(gl, false);
    this.size(gl, f.w, f.h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.targets[0]);
    // while the view moves only a corner of the pictures is used: fewer pixels, no new memory
    const side = Math.sqrt(Math.min(1, Math.max(0.05, share))), pw = Math.max(8, Math.round(f.w * side)), ph = Math.max(8, Math.round(f.h * side));
    this.made = { pose, u: wide, pw, ph };
    const at = this.gas.at;
    gl.useProgram(this.gas.program);
    this.camera(gl, this.gas, wide);
    gl.uniform3f(at.light, u.light[0], u.light[1], u.light[2]);
    gl.uniform1f(at.near, u.near); gl.uniform1f(at.dense, u.dense);
    gl.uniform4f(at.gain, ...gains.electrons); gl.uniform1f(at.gainP, gains.protons);
    this.use(gl, 1, gl.TEXTURE_3D, this.textures[1]); this.use(gl, 0, gl.TEXTURE_2D, this.textures[0]);
    gl.viewport(0, 0, pw, ph);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.use(gl, 1, gl.TEXTURE_3D, null);
    // the grain out, near over far, still small
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.targets[1]);
    gl.useProgram(this.smooth.program);
    gl.uniform2f(this.smooth.at.part, pw / f.w, ph / f.h);
    this.use(gl, 1, gl.TEXTURE_2D, this.pictures[1]); this.use(gl, 0, gl.TEXTURE_2D, this.pictures[0]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.use(gl, 1, gl.TEXTURE_2D, null); this.use(gl, 0, gl.TEXTURE_2D, null);
    this.gasDraws++;
  }

  /** Lays the gas, slid to this camera, over what the bound framebuffer holds. vw, vh: its size in dots. */
  joinPass(pose: BeltPose, vw: number, vh: number, alpha: number): void {
    const m = this.made, gl = this.gl;
    if (!m) return;
    const at = this.join.at, u = uniformsOf(pose), sq = (v: V3): number => v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    const r = m.u.right, up = m.u.up, n: V3 = [r[1] * up[2] - r[2] * up[1], r[2] * up[0] - r[0] * up[2], r[0] * up[1] - r[1] * up[0]];
    const deep = n[0] * m.u.fwd[0] + n[1] * m.u.fwd[1] + n[2] * m.u.fwd[2], r2 = sq(r), u2 = sq(up);
    this.begin(gl, true);
    gl.useProgram(this.join.program);
    this.camera(gl, this.join, u);
    gl.uniform3f(at.cam0, m.u.cam[0], m.u.cam[1], m.u.cam[2]); gl.uniform3f(at.fwd0, m.u.fwd[0], m.u.fwd[1], m.u.fwd[2]);
    gl.uniform3f(at.right0, r[0] / r2, r[1] / r2, r[2] / r2); gl.uniform3f(at.up0, up[0] / u2, up[1] / u2, up[2] / u2);
    gl.uniform3f(at.deep0, n[0] / deep, n[1] / deep, n[2] / deep);
    gl.uniform1f(at.ground, u.ground); gl.uniform1f(at.alpha, alpha);
    gl.uniform2f(at.part, m.pw / this.small.w, m.ph / this.small.h);
    this.use(gl, 1, gl.TEXTURE_2D, this.pictures[3]); this.use(gl, 0, gl.TEXTURE_2D, this.pictures[2]);
    gl.viewport(0, 0, vw, vh);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.use(gl, 1, gl.TEXTURE_2D, null); this.use(gl, 0, gl.TEXTURE_2D, null);
    this.draws++;
  }

  private camera(gl: Gl, pass: Pass, u: ReturnType<typeof uniformsOf>): void {
    for (const n of ["cam", "fwd", "right", "up", "earth"] as const) gl.uniform3f(pass.at[n], u[n][0], u[n][1], u[n][2]);
  }

  /** The heights beside the cloud: a line, its marks and their words. Answers how many marks show. w, h: page pixels. */
  scalePass(pose: BeltPose, w: number, h: number, vw: number, vh: number, alpha: number, reading: BeltReading | null, keep: readonly Box[] = []): number {
    const gl = this.gl;
    this.write(gl, w < 600, Math.min(3, vw / w), reading);
    const l = layoutHeightScale(pose, w, h, this.texts, (t) => this.words.get(t)?.width ?? t.length * 7, keep);
    if (!l) return 0;
    this.begin(gl, true);
    gl.useProgram(this.mark.program);
    this.use(gl, 0, gl.TEXTURE_2D, this.textures[2]);
    gl.viewport(0, 0, vw, vh);
    const at = this.mark.at;
    gl.uniform2f(at.page, w, h); gl.uniform1f(at.alpha, alpha);
    const dot = w / vw; // one dot of the screen, in page pixels
    /** a box from (x, y) along (ax, ay) and (bx, by); a row of the word sheet, or plain colour when row < 0 */
    const box = (x: number, y: number, ax: number, ay: number, bx: number, by: number, row: number, strong: number): void => {
      gl.uniform2f(at.from, x, y); gl.uniform4f(at.sides, ax, ay, bx, by);
      gl.uniform4f(at.words4, 0, Math.max(0, row) * ROW_PX * this.sheet.dpr / this.sheet.h, (Math.abs(ax) * this.sheet.dpr) / this.sheet.w, (ROW_PX * this.sheet.dpr) / this.sheet.h);
      gl.uniform2f(at.plain, row < 0 ? 1 : 0, strong);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    };
    const thin = Math.max(1, Math.round(1 / dot)) * dot, dx = l.to.x - l.from.x, dy = l.to.y - l.from.y;
    box(l.from.x, l.from.y, dx, dy, (-dy / l.len) * thin, (dx / l.len) * thin, -1, 0.55);
    let shown = 0;
    for (const m of l.labels) {
      if (!m) continue;
      const word = this.words.get(m.text);
      box(m.x, m.y - 5, thin, 0, 0, 10, -1, 0.7);
      const down = m.ty > m.y, y0 = down ? m.y : m.ty + 8, y1 = down ? m.ty - 8 : m.y;
      if (y1 > y0) box(m.x, y0, thin, 0, 0, y1 - y0, -1, 0.4);
      // whole dots, so the words stay sharp
      if (word) box(Math.round((m.tx - PAD) / dot) * dot, Math.round((m.ty - ROW_PX / 2) / dot) * dot, word.width + 2 * PAD, 0, 0, ROW_PX, word.row, 1);
      shown++;
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
    return shown;
  }

  /** every text the scale can need, written once onto one sheet; again only when a reading, the units or the screen changes */
  private write(gl: Gl, phone: boolean, dpr: number, reading: BeltReading | null): void {
    const units = getUnits(), had = this.wordsFor;
    if (had && had.phone === phone && had.dpr === dpr && had.units === units && had.reading === reading) return;
    this.wordsFor = { phone, dpr, units, reading };
    this.texts = HEIGHT_MARKS.map((m) => labelTexts(m, units, phone, reading));
    const texts = this.texts.flat();
    this.words.clear();
    const c = document.createElement("canvas"), pen = c.getContext("2d", { willReadFrequently: true });
    if (!pen) return;
    const font = `${phone ? 11 : 12}px Inter, system-ui, sans-serif`;
    pen.font = font;
    let wide = 1;
    texts.forEach((t, row) => { const width = pen.measureText(t).width; wide = Math.max(wide, width); this.words.set(t, { row, width }); });
    c.width = Math.ceil((wide + 2 * PAD) * dpr); c.height = Math.ceil(texts.length * ROW_PX * dpr);
    pen.scale(dpr, dpr);
    pen.font = font; pen.textBaseline = "middle"; pen.lineJoin = "round"; pen.lineWidth = 3;
    texts.forEach((t, row) => {
      const y = (row + 0.5) * ROW_PX;
      pen.strokeStyle = "rgba(4,8,16,0.8)"; pen.strokeText(t, PAD, y);
      pen.fillStyle = "rgba(232,240,252,0.95)"; pen.fillText(t, PAD, y);
    });
    this.sheet = { w: c.width, h: c.height, dpr };
    this.unpack(gl);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    this.use(gl, 0, gl.TEXTURE_2D, this.textures[2]);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, c);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  }

  /** gives everything back; the context itself is its owner's */
  dispose(): void {
    const gl = this.gl;
    for (const p of [this.gas, this.smooth, this.join, this.mark]) if (p) gl.deleteProgram(p.program);
    for (const t of this.textures.splice(0)) gl.deleteTexture(t);
    for (const t of this.targets.splice(0)) gl.deleteFramebuffer(t);
    gl.deleteVertexArray(this.vao);
    this.made = null;
  }
}

const ROW_PX = 20, PAD = 4;
/** a mark's text with what the satellites counted there, then without */
export function labelTexts(m: (typeof HEIGHT_MARKS)[number], units: ReturnType<typeof getUnits>, phone: boolean, reading: BeltReading | null): string[] {
  const counted = phone ? null : markReading(m, reading), name = markText(m, units, phone);
  return counted ? [`${name} · ${counted}`, name] : [name];
}

const FAR_ROWS = 24;
interface Pt { x: number; y: number }
/** a part of the page that words stay out of, in page pixels */
export interface Box { left: number; top: number; right: number; bottom: number }
export interface ScaleLabel extends Pt { text: string; tx: number; ty: number; width: number }
/** Where the line, the marks and their text go, in page pixels; null when the line would point nearly at the viewer, or when none of its marks has a place for its words (a phone with the globe filling it). */
export function layoutHeightScale(pose: BeltPose, w: number, h: number, texts: readonly string[][], widthOf: (text: string) => number, keep: readonly Box[] = []): { from: Pt; to: Pt; len: number; labels: Array<ScaleLabel | null> } | null {
  const axis = scaleAxis(pose);
  const at = (km: number): Pt | null => {
    const r = 1 + km / EARTH_R_KM, p = projectPose(pose, [axis[0] * r, axis[1] * r, axis[2] * r]);
    return p && { x: ((p.x + 1) / 2) * w, y: ((1 - p.y) / 2) * h };
  };
  // starts at the ground, or where it first comes out from behind the globe's edge
  let from: Pt | null = null;
  for (let km = 0; km < BELT_PEAK_KM.inner && !(from = at(km)); km += 50);
  const to = at(HEIGHT_MARKS[HEIGHT_MARKS.length - 1].km);
  if (!from || !to) return null;
  const len = Math.hypot(to.x - from.x, to.y - from.y), phone = w < 600, step = phone ? 20 : 18;
  if (len < 90) return null;
  // on a nearly level line every row keeps one height, so a gentle tilt can't push one label into the next
  const level = Math.abs(to.y - from.y) < 60, top = Math.min(from.y, to.y), bottom = Math.max(from.y, to.y);
  const placed: ScaleLabel[] = [];
  /** would the line run through text there? */
  const crossed = (tx: number, width: number, ty: number): boolean => {
    const a = Math.max(tx, Math.min(from!.x, to.x)), b = Math.min(tx + width, Math.max(from!.x, to.x));
    if (a > b) return false;
    const y = (x: number): number => (Math.abs(to.x - from!.x) < 1 ? NaN : from!.y + ((x - from!.x) / (to.x - from!.x)) * (to.y - from!.y));
    const ya = y(a), yb = y(b);
    return Number.isNaN(ya) ? ty + 7 > top && ty - 7 < bottom : Math.max(ya, yb) > ty - 7 && Math.min(ya, yb) < ty + 7;
  };
  const mid = projectPose(pose, [0, 0, 0]);
  const globe = mid ? { x: ((mid.x + 1) / 2) * w, y: ((1 - mid.y) / 2) * h, r: Math.hypot(from.x - ((mid.x + 1) / 2) * w, from.y - ((1 - mid.y) / 2) * h) } : null;
  const onGlobe = (tx: number, width: number, ty: number): boolean => {
    if (!globe) return false;
    return Math.hypot(Math.max(tx, Math.min(globe.x, tx + width)) - globe.x, ty - globe.y) < globe.r + 4;
  };
  const labels = HEIGHT_MARKS.map((m, i): ScaleLabel | null => {
    const p = at(m.km);
    if (!p || p.x < 4 || p.x > w || p.y < 20 || p.y > h - 20) return null;
    if (m.minor && len < 1400) return null; // hard against the ground until close in
    if (keep.some((k) => p.x > k.left && p.x < k.right && p.y > k.top && p.y < k.bottom)) return null; // its mark is under a panel
    // Text ends at its mark and runs outward, on the first free row near it: above, below, further above... Beside a
    // panel it slides toward the mark, still over it. Only when no row near does, one further off, then one over the globe.
    for (const [first, last, overGlobe] of [[0, 6, false], [6, FAR_ROWS, false], [0, FAR_ROWS, true]] as const) for (const text of texts[i]) {
      const width = widthOf(text), end = Math.max(6, p.x - width + 4);
      for (let row = first; row < last; row++) {
        const ty = (!level ? p.y : row % 2 ? bottom : top) + (row % 2 ? 1 : -1) * step * (1 + (row >> 1));
        if (ty < 10 || ty > h - 10) continue;
        const beside = keep.filter((k) => ty - 9 < k.bottom && ty + 9 > k.top);
        const tx = beside.reduce((x, k) => (x < k.right + 4 && x + width > k.left - 4 ? k.right + 6 : x), end);
        if (tx > end && (tx > p.x - 4 || tx + width > w - 6 || (!overGlobe && onGlobe(tx, width, ty)))) continue;
        if (crossed(tx, width, ty) || beside.some((k) => tx < k.right + 4 && tx + width > k.left - 4) || placed.some((o) => Math.abs(o.ty - ty) < 16 && tx < o.tx + o.width + 12 && o.tx < tx + width + 12)) continue;
        if (row >= 6 && placed.some((o) => p.x > o.tx - 6 && p.x < o.tx + o.width + 6 && (o.ty - p.y) * (o.ty - ty) < 0)) continue; // its long stem would run through other words
        const label = { ...p, text, width, tx, ty };
        placed.push(label);
        return label;
      }
    }
    return null; // no free place: left out, never written over another
  });
  return placed.length ? { from, to, len, labels } : null;
}
