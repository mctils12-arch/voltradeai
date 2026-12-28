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

const UNIFORMS = ["cam", "fwd", "right", "up", "earth", "light", "near", "dense", "ground", "rMax", "gain", "gainP", "alpha", "field", "noise", "front", "back", "part"] as const;
interface Pass { program: WebGLProgram; at: Record<string, WebGLUniformLocation | null> }

/** While the view moves the gas is worked out with fewer pixels, then once more in full when it stops. */
const MOVING = { start: 0.16, min: 0.06, max: 0.4, slowMs: 22, fastMs: 18, settleMs: 160 } as const;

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

  draw(pose: BeltPose | null, w: number, h: number, alpha: number, gains: BeltGains, dpr = 1, share = 1): void {
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return;
    const cw = Math.max(1, Math.round(w * dpr)), ch = Math.max(1, Math.round(h * dpr));
    if (this.canvas.width !== cw || this.canvas.height !== ch) { this.canvas.width = cw; this.canvas.height = ch; }
    if (!pose || !(alpha > 0)) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.clear(gl.COLOR_BUFFER_BIT); return; }
    const k = Math.min(1, Math.sqrt((w < 700 ? MAX_PIXELS.narrow : MAX_PIXELS.wide) / Math.max(1, w * h)));
    this.size(gl, Math.max(1, Math.round(w * k)), Math.max(1, Math.round(h * k)));
    // while the view moves only a corner of the pictures is used: fewer pixels, no new memory
    const side = Math.sqrt(Math.min(1, Math.max(0.05, share))), pw = Math.max(8, Math.round(this.small.w * side)), ph = Math.max(8, Math.round(this.small.h * side));
    const u = uniformsOf(pose);
    for (const pass of [this.gas, this.join]) {
      gl.useProgram(pass.program);
      for (const n of ["cam", "fwd", "right", "up", "earth", "light"] as const) gl.uniform3f(pass.at[n], u[n][0], u[n][1], u[n][2]);
      gl.uniform1f(pass.at.near, u.near); gl.uniform1f(pass.at.dense, u.dense); gl.uniform1f(pass.at.ground, u.ground);
      gl.uniform1f(pass.at.alpha, alpha); gl.uniform4f(pass.at.gain, ...gains.electrons); gl.uniform1f(pass.at.gainP, gains.protons);
      gl.uniform2f(pass.at.part, pw / this.small.w, ph / this.small.h);
      const first = pass === this.gas;
      gl.bindFramebuffer(gl.FRAMEBUFFER, first ? this.target : null);
      gl.viewport(0, 0, first ? pw : cw, first ? ph : ch);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    this.draws++;
  }

  dispose(): void {
    this.gl?.getExtension("WEBGL_lose_context")?.loseContext();
    this.gl = null;
    this.canvas.remove();
  }
}

/** Heights written beside the cloud, on a line out from the magnetic equator. Canvas 2D, only when the camera moved. */
export function drawHeightScale(ctx: CanvasRenderingContext2D, w: number, h: number, pose: BeltPose, alpha: number, reading: BeltReading | null = null): number {
  ctx.clearRect(0, 0, w, h);
  const axis = scaleAxis(pose);
  const at = (km: number): { x: number; y: number } | null => {
    const r = 1 + km / EARTH_R_KM, p = projectPose(pose, [axis[0] * r, axis[1] * r, axis[2] * r]);
    return p && { x: ((p.x + 1) / 2) * w, y: ((1 - p.y) / 2) * h };
  };
  // starts at the ground, or where it first comes out from behind the globe's edge
  let from: { x: number; y: number } | null = null;
  for (let km = 0; km < BELT_PEAK_KM.inner && !(from = at(km)); km += 50);
  const to = at(HEIGHT_MARKS[HEIGHT_MARKS.length - 1].km);
  // no line when it would point nearly at the viewer
  if (!from || !to || Math.hypot(to.x - from.x, to.y - from.y) < 90) return 0;
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = "rgba(214,228,246,0.55)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(from.x, from.y); ctx.lineTo(to.x, to.y); ctx.stroke();
  const len = Math.hypot(to.x - from.x, to.y - from.y), nx = -(to.y - from.y) / len, ny = (to.x - from.x) / len;
  const phone = w < 600;
  ctx.font = `${phone ? 11 : 12}px Inter, system-ui, sans-serif`; ctx.textBaseline = "middle";
  let shown = 0;
  const ends = Array<number>(6).fill(1e9), step = phone ? 20 : 18; // where each row of text ends: above, below, further above, further below...
  const units = getUnits();
  // on a nearly level line every row keeps one height, so a gentle tilt can't push one label into the next
  const level = Math.abs(to.y - from.y) < 60, top = Math.min(from.y, to.y), bottom = Math.max(from.y, to.y);
  for (const m of HEIGHT_MARKS) {
    const p = at(m.km);
    if (!p || p.x < 4 || p.x > w || p.y < 20 || p.y > h - 20) continue;
    if (m.minor && len < 1400) continue; // hard against the ground until close in
    ctx.beginPath(); ctx.moveTo(p.x - nx * 5, p.y - ny * 5); ctx.lineTo(p.x + nx * 5, p.y + ny * 5); ctx.stroke();
    // text starts at its mark and runs outward, clear of the globe, on the first free row
    const counted = phone ? null : markReading(m, reading), name = markText(m, units, phone);
    const place = (text: string): { text: string; tx: number; tw: number; row: number } => { const tw = ctx.measureText(text).width, tx = Math.max(6, p.x - tw + 4); return { text, tx, tw, row: ends.findIndex((e) => e > tx + tw) }; };
    let l = place(counted ? `${name} · ${counted}` : name);
    if (l.row < 0 && counted) l = place(name);
    if (l.row < 0) continue; // no free row: left out, never written over another
    const { text, tx, row } = l, side = row % 2 ? 1 : -1;
    ends[row] = tx - 12;
    const ty = (!level ? p.y : side < 0 ? top : bottom) + side * step * (1 + (row >> 1));
    ctx.beginPath(); ctx.moveTo(p.x, p.y + side * 6); ctx.lineTo(p.x, ty - side * 8); ctx.stroke();
    ctx.lineWidth = 3; ctx.strokeStyle = "rgba(4,8,16,0.8)"; ctx.strokeText(text, tx, ty);
    ctx.fillStyle = "rgba(232,240,252,0.95)"; ctx.fillText(text, tx, ty);
    ctx.lineWidth = 1; ctx.strokeStyle = "rgba(214,228,246,0.55)";
    shown++;
  }
  ctx.globalAlpha = 1;
  return shown;
}

export type BeltHidden = "below" | "flat" | null;

export class BeltView implements CustomLayerInterface {
  readonly id = BELT_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly renderer: BeltRenderer;
  private readonly scale: HTMLCanvasElement;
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
    this.scale = make("vt-belt-scale");
    // right above the map's picture, under its markers and every panel
    const mapCanvas = this.map.getCanvas();
    mapCanvas.insertAdjacentElement("afterend", this.scale);
    mapCanvas.insertAdjacentElement("afterend", cloud);
    this.renderer = new BeltRenderer(cloud);
    this.unregister.push(
      this.loop.register((dt) => this.tick(dt), PRIORITY.RENDER, { label: "radiationBelts.render" }),
      registerLayer({ id: BELT_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  get error(): string | null { return this.renderer.error; }
  state(): { alpha: number; hidden: BeltHidden; draws: number; marks: number; drawMs: number; gains: number[]; share: number; error: string | null } {
    return { alpha: this.alpha, hidden: this.hidden ?? null, draws: this.renderer.draws, marks: this.marks, drawMs: this.drawMs, gains: [...this.gains], share: this.sharp ? 1 : this.share, error: this.renderer.error };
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
      // the frame's own length says what this device can spare: give pixels back at once when it runs long
      if (dt > MOVING.slowMs) this.share = Math.max(MOVING.min, this.share * 0.8);
      else if (dt < MOVING.fastMs) this.share = Math.min(MOVING.max, this.share * 1.02);
      if (performance.now() - this.movedAt > MOVING.settleMs) { this.sharp = true; moved = true; }
    }
    if (moved) this.paint();
  }

  private paint(): void {
    const t0 = performance.now(), on = this.alpha > 0.004 && this.pose;
    const dpr = surfacePixelRatio();
    this.renderer.draw(on ? this.pose : null, this.w, this.h, this.alpha, on ? { electrons: this.gains.slice(0, 4) as unknown as BeltGains["electrons"], protons: this.gains[4] } : NO_GAINS, dpr, this.sharp ? 1 : this.share);
    const cw = Math.round(this.w * dpr), ch = Math.round(this.h * dpr);
    if (this.scale.width !== cw || this.scale.height !== ch) { this.scale.width = cw; this.scale.height = ch; }
    const ctx = this.scale.getContext("2d");
    if (ctx) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.marks = on ? drawHeightScale(ctx, this.w, this.h, this.pose!, this.alpha, this.reading) : (ctx.clearRect(0, 0, this.w, this.h), 0);
    }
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
    this.scale.remove();
    this.pose = null;
  }
}
