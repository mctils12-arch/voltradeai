// beltView - draws the space radiation cloud over the map and over the space
// view, with the same camera in both, so zooming out carries it through.
//
// WHY ITS OWN CANVAS and not one more pass in the map's: the cloud is soft, so
// it is worked out at a fraction of the screen's pixels and stretched, and only
// when the camera moves. The map redraws for planes, tiles and clocks many
// times a second; none of that touches this canvas. The map side is a custom
// layer that draws nothing: it hands over the frame's own matrix, so the cloud
// and the globe move in the same frame (Law I: no map events here).
//
// Law IV: at most MAX_PIXELS are walked, about 2 MB of textures; dispose()
// frees the lot and gives the graphics context back.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { customLayerTransition } from "../glElev.ts";
import { surfacePixelRatio } from "../deviceTier.ts";
import { lodOpacity } from "../lod.ts";
import { getUnits } from "../units.ts";
import { BELT_FRAG, BELT_JOIN, BELT_VERT } from "./beltShader.ts";
import {
  BELT_LAYER_ID, BELT_LOD, BELT_PEAK_KM, EARTH_R_KM, FIELD, HEIGHT_MARKS, fieldTexels, gainsOf, markReading, markText, NO_GAINS, poseFromGlobeMatrix, poseFromSpace, projectPose,
  scaleAxis, smokeTexels, uniformsOf, type BeltGains, type BeltPose, type BeltReading, type SpaceEarth, type V3,
} from "./beltModel.ts";

/** one cloud */
export const maxFeatures = 1;
export const vramBudget = 24; // MB: two small pictures, the noise, and a canvas the size of the map
/** pixels walked per frame at most, computer and phone */
export const MAX_PIXELS = { wide: 230_000, narrow: 90_000 } as const;
const NOISE = 48;
const FADE_HALF_LIFE_MS = 140;

const UNIFORMS = ["cam", "fwd", "right", "up", "earth", "light", "near", "dense", "ground", "rMax", "gain", "gainP", "alpha", "field", "noise", "front", "back", "part", "cam0", "fwd0", "right0", "up0", "deep0"] as const;
interface Pass { program: WebGLProgram; at: Record<string, WebGLUniformLocation | null> }

/**
 * While the view moves the gas is worked out 20 times a second with fewer
 * pixels, slid with the camera in every frame between, and worked out once in
 * full when the view stops. How many pixels: as many as this device's graphics
 * chip does in gasMs, by its own clock; without that clock, by frame length.
 */
const MOVING = { everyMs: 50, turn: 0.06, zoom: 1.06, start: 0.16, min: 0.06, max: 0.6, gasMs: 2.5, slowMs: 22, fastMs: 18, settleMs: 160 } as const;

/** the gas is worked out this much past the edges, so there is some to slide in */
const MARGIN = 1.06;

/** The graphics half: the gas worked out small into two pictures, then joined at full size. */
export class BeltRenderer {
  readonly canvas: HTMLCanvasElement;
  error: string | null = null;
  draws = 0;
  private gl: WebGL2RenderingContext | null;
  private gas!: Pass;
  private join!: Pass;
  private target: WebGLFramebuffer | null = null;
  private pictures: WebGLTexture[] = [];
  private small = { w: 0, h: 0 };
  /** the pose the small pictures were made for, and the share of them in use */
  private made: { pose: BeltPose; u: ReturnType<typeof uniformsOf>; pw: number; ph: number } | null = null;
  private clock: { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null = null;
  private asked: { query: WebGLQuery; share: number } | null = null;
  /** gas worked out so far, and what the last timed one took on the graphics chip */
  gasDraws = 0;
  gasMs: number | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false, powerPreference: "low-power" });
    if (!this.gl) { this.error = "no WebGL2"; return; }
    try { this.setup(this.gl); } catch (e) { this.error = String(e); this.gl = null; }
  }

  private setup(gl: WebGL2RenderingContext): void {
    const shader = (type: number, src: string): WebGLShader => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(`belt shader: ${gl.getShaderInfoLog(s)}`);
      return s;
    };
    const pass = (frag: string): Pass => {
      const p = gl.createProgram()!;
      for (const s of [shader(gl.VERTEX_SHADER, BELT_VERT), shader(gl.FRAGMENT_SHADER, frag)]) { gl.attachShader(p, s); gl.deleteShader(s); }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`belt program: ${gl.getProgramInfoLog(p)}`);
      return { program: p, at: Object.fromEntries(UNIFORMS.map((n) => [n, gl.getUniformLocation(p, `u_${n}`)])) };
    };
    this.gas = pass(BELT_FRAG);
    this.join = pass(BELT_JOIN);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const tex = (unit: number, target: number, wrap: number): WebGLTexture => {
      const t = gl.createTexture()!;
      gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(target, t);
      for (const f of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(target, f, gl.LINEAR);
      gl.texParameteri(target, gl.TEXTURE_WRAP_S, wrap); gl.texParameteri(target, gl.TEXTURE_WRAP_T, wrap);
      if (target === gl.TEXTURE_3D) gl.texParameteri(target, gl.TEXTURE_WRAP_R, wrap);
      return t;
    };
    tex(0, gl.TEXTURE_2D, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG8, FIELD.nr, FIELD.ns, 0, gl.RG, gl.UNSIGNED_BYTE, fieldTexels());
    tex(1, gl.TEXTURE_3D, gl.REPEAT);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, NOISE, NOISE, NOISE, 0, gl.RGBA, gl.UNSIGNED_BYTE, smokeTexels(NOISE));
    this.pictures = [tex(2, gl.TEXTURE_2D, gl.CLAMP_TO_EDGE), tex(3, gl.TEXTURE_2D, gl.CLAMP_TO_EDGE)];
    this.target = gl.createFramebuffer();
    gl.useProgram(this.gas.program);
    gl.uniform1i(this.gas.at.field, 0); gl.uniform1i(this.gas.at.noise, 1); gl.uniform1f(this.gas.at.rMax, FIELD.rMax);
    gl.useProgram(this.join.program);
    gl.uniform1i(this.join.at.front, 2); gl.uniform1i(this.join.at.back, 3);
    this.clock = gl.getExtension("EXT_disjoint_timer_query_webgl2");
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
    gl.clearColor(0, 0, 0, 0);
  }

  /** the two small pictures, made again only when the window's size changes */
  private size(gl: WebGL2RenderingContext, w: number, h: number): void {
    if (this.small.w === w && this.small.h === h) return;
    this.small = { w, h };
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.target);
    this.pictures.forEach((t, i) => {
      gl.activeTexture(gl.TEXTURE2 + i); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0);
    });
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
  }

  /** does the gas have to be worked out again, or can the last one be slid under this camera? */
  stale(pose: BeltPose, w: number, h: number): boolean {
    const a = this.made?.pose.cam, b = pose.cam;
    if (!a || this.small.w !== this.fit(w, h).w || this.small.h !== this.fit(w, h).h) return true;
    const la = Math.hypot(a[0], a[1], a[2]), lb = Math.hypot(b[0], b[1], b[2]);
    return Math.max(la / lb, lb / la) > MOVING.zoom || Math.acos(Math.min(1, (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (la * lb))) > MOVING.turn;
  }
  private fit(w: number, h: number): { w: number; h: number } {
    const k = Math.min(1, Math.sqrt((w < 700 ? MAX_PIXELS.narrow : MAX_PIXELS.wide) / Math.max(1, w * h)));
    return { w: Math.max(1, Math.round(w * k)), h: Math.max(1, Math.round(h * k)) };
  }

  /** gas: work it out again, with this share of the pictures' pixels; null slides the last one. Answers a new timing, once. */
  draw(pose: BeltPose | null, w: number, h: number, alpha: number, gains: BeltGains, dpr = 1, gas: number | null = 1): { ms: number; share: number } | null {
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return null;
    const cw = Math.max(1, Math.round(w * dpr)), ch = Math.max(1, Math.round(h * dpr));
    if (this.canvas.width !== cw || this.canvas.height !== ch) { this.canvas.width = cw; this.canvas.height = ch; }
    if (!pose || !(alpha > 0)) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.clear(gl.COLOR_BUFFER_BIT); return null; }
    const u = uniformsOf(pose), wide = { ...u, right: u.right.map((v) => v * MARGIN) as unknown as V3, up: u.up.map((v) => v * MARGIN) as unknown as V3 }, timing = this.readClock(gl);
    if (gas !== null || !this.made) {
      const f = this.fit(w, h);
      this.size(gl, f.w, f.h);
      // while the view moves only a corner of the pictures is used: fewer pixels, no new memory
      const side = Math.sqrt(Math.min(1, Math.max(0.05, gas ?? 1))), pw = Math.max(8, Math.round(f.w * side)), ph = Math.max(8, Math.round(f.h * side));
      this.made = { pose, u: wide, pw, ph };
      gl.useProgram(this.gas.program);
      this.camera(gl, this.gas, wide);
      gl.uniform3f(this.gas.at.light, u.light[0], u.light[1], u.light[2]);
      gl.uniform1f(this.gas.at.near, u.near); gl.uniform1f(this.gas.at.dense, u.dense);
      gl.uniform4f(this.gas.at.gain, ...gains.electrons); gl.uniform1f(this.gas.at.gainP, gains.protons);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.target);
      gl.viewport(0, 0, pw, ph);
      const q = this.clock && !this.asked ? gl.createQuery() : null;
      if (q) gl.beginQuery(this.clock!.TIME_ELAPSED_EXT, q);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (q) { gl.endQuery(this.clock!.TIME_ELAPSED_EXT); this.asked = { query: q, share: gas ?? 1 }; }
      this.gasDraws++;
    }
    const m = this.made, at = this.join.at, sq = (v: V3): number => v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    const r = m.u.right, up = m.u.up, n: V3 = [r[1] * up[2] - r[2] * up[1], r[2] * up[0] - r[0] * up[2], r[0] * up[1] - r[1] * up[0]];
    const deep = n[0] * m.u.fwd[0] + n[1] * m.u.fwd[1] + n[2] * m.u.fwd[2], r2 = sq(r), u2 = sq(up);
    gl.useProgram(this.join.program);
    this.camera(gl, this.join, u);
    gl.uniform3f(at.cam0, m.u.cam[0], m.u.cam[1], m.u.cam[2]); gl.uniform3f(at.fwd0, m.u.fwd[0], m.u.fwd[1], m.u.fwd[2]);
    gl.uniform3f(at.right0, r[0] / r2, r[1] / r2, r[2] / r2); gl.uniform3f(at.up0, up[0] / u2, up[1] / u2, up[2] / u2);
    gl.uniform3f(at.deep0, n[0] / deep, n[1] / deep, n[2] / deep);
    gl.uniform1f(at.ground, u.ground); gl.uniform1f(at.alpha, alpha);
    gl.uniform2f(at.part, m.pw / this.small.w, m.ph / this.small.h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, cw, ch);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.draws++;
    return timing;
  }

  private camera(gl: WebGL2RenderingContext, pass: Pass, u: ReturnType<typeof uniformsOf>): void {
    for (const n of ["cam", "fwd", "right", "up", "earth"] as const) gl.uniform3f(pass.at[n], u[n][0], u[n][1], u[n][2]);
  }

  /** the graphics chip's own time for the last asked gas, once it is known; never waits for it */
  private readClock(gl: WebGL2RenderingContext): { ms: number; share: number } | null {
    const a = this.asked;
    if (!a || !gl.getQueryParameter(a.query, gl.QUERY_RESULT_AVAILABLE)) return null;
    const ms = gl.getParameter(this.clock!.GPU_DISJOINT_EXT) ? null : (gl.getQueryParameter(a.query, gl.QUERY_RESULT) as number) / 1e6;
    gl.deleteQuery(a.query);
    this.asked = null;
    if (ms === null) return null;
    this.gasMs = ms;
    return { ms, share: a.share };
  }

  dispose(): void {
    this.gl?.getExtension("WEBGL_lose_context")?.loseContext();
    this.gl = null;
    this.canvas.remove();
  }
}

const FONT = (phone: boolean): string => `${phone ? 11 : 12}px Inter, system-ui, sans-serif`;

/**
 * Heights written beside the cloud, on a line out from the magnetic equator.
 * Page elements that are only moved, never drawn again: a second canvas the
 * size of the map cost 5 ms a frame on a laptop (measured 2026-12-28), these
 * do not show in the reading.
 */
export class HeightScale {
  readonly root = document.createElement("div");
  private readonly line = this.part("height:1px;background:rgba(214,228,246,0.55)");
  private readonly marks = HEIGHT_MARKS.map(() => ({
    tick: this.part("width:1px;height:10px;margin-top:-5px;background:rgba(214,228,246,0.7)"),
    lead: this.part("width:1px;height:1px;background:rgba(214,228,246,0.4)"),
    text: this.part("white-space:nowrap;line-height:16px;margin-top:-8px;color:rgba(232,240,252,0.95);text-shadow:0 0 3px #04080f,0 0 3px #04080f,0 1px 2px #04080f"),
  }));
  private readonly widths = new Map<string, number>();
  private readonly pen = document.createElement("canvas").getContext("2d");

  constructor() {
    this.root.className = "vt-belt-scale";
    this.root.setAttribute("aria-hidden", "true");
    this.root.style.cssText = "position:absolute;inset:0;overflow:hidden;pointer-events:none;contain:strict";
  }
  private part(css: string): HTMLElement {
    const e = document.createElement("div");
    e.style.cssText = `position:absolute;left:0;top:0;width:1px;transform-origin:0 0;display:none;will-change:transform;${css}`;
    this.root.append(e);
    return e;
  }
  private put(e: HTMLElement, transform: string | null): void {
    const d = transform === null ? "none" : "block";
    if (e.style.display !== d) e.style.display = d;
    if (transform !== null) e.style.transform = transform;
  }
  private width(text: string, phone: boolean): number {
    const key = `${phone}${text}`;
    let v = this.widths.get(key);
    if (v === undefined) { if (this.widths.size > 60) this.widths.clear(); if (this.pen) this.pen.font = FONT(phone); this.widths.set(key, (v = this.pen?.measureText(text).width ?? text.length * 7)); }
    return v;
  }

  /** moves the labels to where the camera sees them; answers how many show */
  place(pose: BeltPose | null, w: number, h: number, alpha: number, reading: BeltReading | null): number {
    const layout = pose ? layoutHeightScale(pose, w, h, reading, (t) => this.width(t, w < 600)) : null;
    this.root.style.opacity = layout ? String(alpha) : "0";
    this.put(this.line, layout && `translate(${layout.from.x}px,${layout.from.y}px) rotate(${Math.atan2(layout.to.y - layout.from.y, layout.to.x - layout.from.x)}rad) scaleX(${layout.len})`);
    const font = FONT(w < 600);
    this.marks.forEach((m, i) => {
      const l = layout?.labels[i] ?? null;
      this.put(m.tick, l && `translate(${l.x}px,${l.y}px)`);
      this.put(m.lead, l && `translate(${l.x}px,${l.ty < l.y ? l.ty + 8 : l.y}px) scaleY(${Math.max(1, Math.abs(l.ty - l.y) - 8)})`);
      this.put(m.text, l && `translate(${l.tx}px,${l.ty}px)`);
      if (l && m.text.textContent !== l.text) m.text.textContent = l.text;
      if (m.text.style.font !== font) m.text.style.font = font;
      m.text.style.lineHeight = "16px"; m.text.style.width = "auto";
    });
    return layout ? layout.labels.filter(Boolean).length : 0;
  }
}

interface Pt { x: number; y: number }
export interface ScaleLabel extends Pt { text: string; tx: number; ty: number; width: number }
/** Where the line, the marks and their text go, in page pixels; null when the line would point nearly at the viewer. */
export function layoutHeightScale(pose: BeltPose, w: number, h: number, reading: BeltReading | null, widthOf: (text: string) => number): { from: Pt; to: Pt; len: number; labels: Array<ScaleLabel | null> } | null {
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
  const len = Math.hypot(to.x - from.x, to.y - from.y), phone = w < 600, step = phone ? 20 : 18, units = getUnits();
  if (len < 90) return null;
  // on a nearly level line every row keeps one height, so a gentle tilt can't push one label into the next
  const level = Math.abs(to.y - from.y) < 60, top = Math.min(from.y, to.y), bottom = Math.max(from.y, to.y);
  const placed: ScaleLabel[] = [];
  const labels = HEIGHT_MARKS.map((m): ScaleLabel | null => {
    const p = at(m.km);
    if (!p || p.x < 4 || p.x > w || p.y < 20 || p.y > h - 20) return null;
    if (m.minor && len < 1400) return null; // hard against the ground until close in
    // text starts at its mark and runs outward, clear of the globe, on the first free row
    const counted = phone ? null : markReading(m, reading), name = markText(m, units, phone);
    for (const text of counted ? [`${name} · ${counted}`, name] : [name]) {
      const width = widthOf(text), tx = Math.max(6, p.x - width + 4);
      for (let row = 0; row < 6; row++) { // above, below, further above, further below...
        const ty = (!level ? p.y : row % 2 ? bottom : top) + (row % 2 ? 1 : -1) * step * (1 + (row >> 1));
        if (ty < 10 || ty > h - 10 || placed.some((o) => Math.abs(o.ty - ty) < 16 && tx < o.tx + o.width + 12 && o.tx < tx + width + 12)) continue;
        const label = { ...p, text, width, tx, ty };
        placed.push(label);
        return label;
      }
    }
    return null; // no free place: left out, never written over another
  });
  return { from, to, len, labels };
}

/** the share of the pixels to work out while moving, from what a share took on the graphics chip */
export function fitShare(share: number, ms: number): number {
  return Math.min(MOVING.max, Math.max(MOVING.min, share * Math.min(1.5, Math.max(0.1, MOVING.gasMs / Math.max(0.05, ms)))));
}

export type BeltHidden = "below" | "flat" | null;

export class BeltView implements CustomLayerInterface {
  readonly id = BELT_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly renderer: BeltRenderer;
  private readonly scale = new HeightScale();
  private readonly inSpace: () => boolean;
  private readonly spaceState: () => SpaceEarth | null;
  private readonly onHidden: (why: BeltHidden) => void;
  private readonly unregister: Array<() => void> = [];
  private pose: BeltPose | null = null;
  private w = 1;
  private h = 1;
  private alpha = 0;
  private target = 0;
  private reading: BeltReading | null = null;
  private gains = [0, 0, 0, 0, 0]; // eased toward the counts
  private gainsTo = [0, 0, 0, 0, 0];
  private share: number = MOVING.start; // of the still picture's pixels, while moving
  private movedAt = -1e9;
  private gasAt = -1e9;
  private sharp = true;
  private relabel = false;
  private hidden: BeltHidden | undefined;
  private lastKey = "";
  private disposed = false;
  marks = 0;
  drawMs = 0;

  constructor(o: { map: MapLibreMap; inSpace: () => boolean; spaceState?: () => SpaceEarth | null; onHidden?: (why: BeltHidden) => void; loop?: FrameLoop }) {
    this.map = o.map; this.inSpace = o.inSpace; this.spaceState = o.spaceState ?? (() => null); this.onHidden = o.onHidden ?? (() => {});
    this.loop = o.loop ?? frameCore();
    const make = (cls: string): HTMLCanvasElement => {
      const c = document.createElement("canvas");
      c.className = cls;
      c.setAttribute("aria-hidden", "true");
      Object.assign(c.style, { position: "absolute", left: "0", top: "0", width: "100%", height: "100%", pointerEvents: "none" });
      return c;
    };
    const cloud = make("vt-belt-cloud");
    // right above the map's picture, under its markers and every panel
    const mapCanvas = this.map.getCanvas();
    mapCanvas.insertAdjacentElement("afterend", this.scale.root);
    mapCanvas.insertAdjacentElement("afterend", cloud);
    this.renderer = new BeltRenderer(cloud);
    this.unregister.push(
      this.loop.register((dt) => this.tick(dt), PRIORITY.RENDER, { label: "radiationBelts.render" }),
      registerLayer({ id: BELT_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  get error(): string | null { return this.renderer.error; }
  state(): { alpha: number; hidden: BeltHidden; draws: number; marks: number; drawMs: number; gains: number[]; share: number; gasDraws: number; gasMs: number | null; error: string | null } {
    return { alpha: this.alpha, hidden: this.hidden ?? null, draws: this.renderer.draws, marks: this.marks, drawMs: this.drawMs, gains: [...this.gains], share: this.sharp ? 1 : this.share, gasDraws: this.renderer.gasDraws, gasMs: this.renderer.gasMs, error: this.renderer.error };
  }

  /** today's counts (data tick: sets a target only) */
  setReading(r: BeltReading | null): void { const g = gainsOf(r); this.reading = r; this.gainsTo = [...g.electrons, g.protons]; this.relabel = true; }

  // ── the map's side: the frame's matrix, nothing drawn ─────────────────────
  render(_gl: WebGLRenderingContext | WebGL2RenderingContext, args: CustomRenderMethodInput): void {
    if (this.disposed || this.inSpace()) return;
    const pd = args.defaultProjectionData, m = pd.mainMatrix, el = this.map.getContainer();
    const globe = customLayerTransition(this.map, pd) > 0.999;
    let key = globe ? `${el.clientWidth},${el.clientHeight}` : "flat";
    if (globe) for (let i = 0; i < 16; i++) key += `,${m[i]}`;
    if (key === this.lastKey) return;
    this.lastKey = key;
    this.show(globe ? poseFromGlobeMatrix(m) : null, el.clientWidth, el.clientHeight, globe ? null : "flat");
  }

  /** the space view's side: its own camera, read once a frame while it is up */
  private followSpace(): void {
    const el = this.map.getContainer(), w = el.clientWidth, h = el.clientHeight, s = this.spaceState(), a = s?.anchor;
    const earth = s?.bodies.find((b) => b.id === "earth");
    const key = `space,${w},${h},${a ? [a.visible, a.dxPx, a.dyPx, a.rollDeg, a.subLatDeg, a.subLonDeg].join() : ""},${earth?.layoutDistM}`;
    if (key === this.lastKey) return;
    this.lastKey = key;
    this.show(poseFromSpace(s, w, h), w, h, null);
  }

  private show(pose: BeltPose | null, w: number, h: number, why: BeltHidden): void {
    const altKm = pose ? (Math.hypot(pose.cam[0], pose.cam[1], pose.cam[2]) - 1) * EARTH_R_KM : null;
    this.target = pose ? lodOpacity(BELT_LOD, altKm) : 0;
    const hidden: BeltHidden = why ?? (this.target > 0 || this.inSpace() ? null : "below");
    if (hidden !== this.hidden) { this.hidden = hidden; this.onHidden(hidden); }
    // a view that is fading out keeps its last camera
    if (pose) { this.pose = pose; this.w = Math.max(1, w); this.h = Math.max(1, h); }
    this.movedAt = performance.now(); this.sharp = false;
    if (this.alpha > 0 || this.target > 0) this.paint();
  }

  private tick(dt: number): void {
    if (this.disposed) return;
    if (this.inSpace()) this.followSpace();
    let moved = false;
    if (Math.abs(this.alpha - this.target) > 0.004) { this.alpha = lerpTowards(this.alpha, this.target, FADE_HALF_LIFE_MS, dt); moved = true; }
    else if (this.alpha !== this.target) { this.alpha = this.target; moved = true; }
    if (this.relabel) { this.relabel = false; moved = true; }
    for (let i = 0; i < 5; i++) if (Math.abs(this.gains[i] - this.gainsTo[i]) > 0.002) { this.gains[i] = lerpTowards(this.gains[i], this.gainsTo[i], 300, dt); moved = true; }
    if (!this.sharp) {
      // no graphics clock: the frame's own length says what this device can spare
      if (this.renderer.gasMs !== null) { /* fitShare has it */ }
      else if (dt > MOVING.slowMs) this.share = Math.max(MOVING.min, this.share * 0.8);
      else if (dt < MOVING.fastMs) this.share = Math.min(MOVING.max, this.share * 1.02);
      if (performance.now() - this.movedAt > MOVING.settleMs) { this.sharp = true; moved = true; }
    }
    if (moved) this.paint();
  }

  private paint(): void {
    const t0 = performance.now(), on = this.alpha > 0.004 && this.pose;
    // one picture dot per page pixel at most: the gas is soft, and only the Earth's cut edge would gain
    const dpr = Math.min(1, surfacePixelRatio());
    // moving: work the gas out again only every so often, or when the camera has gone too far to slide it
    const now = !on || this.sharp || t0 - this.gasAt >= MOVING.everyMs || this.renderer.stale(this.pose!, this.w, this.h);
    if (now) this.gasAt = t0;
    const timed = this.renderer.draw(on ? this.pose : null, this.w, this.h, this.alpha, on ? { electrons: this.gains.slice(0, 4) as unknown as BeltGains["electrons"], protons: this.gains[4] } : NO_GAINS, dpr, now ? (this.sharp ? 1 : this.share) : null);
    if (timed) this.share = fitShare(timed.share, timed.ms);
    this.marks = this.scale.place(on ? this.pose : null, this.w, this.h, this.alpha, this.reading);
    this.drawMs = performance.now() - t0;
    setGauge("radiationBelts.drawMs", this.drawMs);
  }

  /** Law IV teardown: idempotent. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const u of this.unregister.splice(0)) u();
    try { if (this.map.getLayer(this.id)) this.map.removeLayer(this.id); } catch (e) { void e; /* the map went first */ }
    this.renderer.dispose();
    this.scale.root.remove();
    this.pose = null;
  }
}
