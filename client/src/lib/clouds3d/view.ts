// view - the 3D clouds as one layer of the map: decides what to ask for, when
// to walk the clouds again, and lays them into the map's own picture.
//
// Nothing is worked out on a map event (Law I): the map hands a camera with
// every frame it draws, and this looks whether it is another one. At rest the
// clouds are walked once, in full, and then only laid down again when the map
// redraws for something else; the data changes every few minutes at most.
//
// Law IV: one cloud, megabytes(budget) on the graphics chip, dispose() frees
// the lot and closes the worker.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { subsolarPoint } from "../celestial/ephemeris.ts";
import { customLayerTransition, inDoubles } from "../glElev.ts";
import { flatPose, globePose, groundAt, under, type CloudPose } from "./camera.ts";
import { EARTH_KM, RAD, dirOf, frameAt, kmBetween, lonLatOf, type Frame, type V3 } from "./geo.ts";
import { HEIGHTS, GRID } from "./radar.ts";
import { Pace, type Effort } from "./pace.ts";
import { BUDGET, CloudRenderer, megabytes, movedKm, type Budget, type Parts } from "./renderer.ts";
import type { RainLook } from "./rainLook.ts";
import type { Look } from "./satellites.ts";
import type { BaseReport } from "./bases.ts";
import { RAIN_WIDE, type Ask, type SpotReading, type Told } from "./worker.ts";

export const CLOUD_LAYER_ID = "clouds-3d-view";
/** one sky */
export const maxFeatures = 1;
/** MB: the largest set of pictures (a computer's) */
export const vramBudget = Math.ceil(megabytes(BUDGET.wide));

const FADE_MS = 160, SETTLE_MS = 170, REFRESH_MS = 10 * 60_000, SWAP_MS = 260, DRAG_MS = 700;
/** from this height down one gets the satellites' full sharpness where one looks */
const CLOSE_KM = 3400;
/** the sun moves a quarter of a degree a minute: light worked out again this often at most */
const SUN_MS = 4 * 60_000;

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;
export interface WorkerLike { postMessage(m: Ask, t?: Transferable[]): void; terminate(): void; onmessage: ((e: MessageEvent<Told>) => void) | null; onerror: ((e: ErrorEvent) => void) | null }

/** echoes from radars outside this layer's own: n x n dots of two bytes, dBZ x 3 and the height it reaches as a share of 19.1 km */
export type RadarTold =
  | { type: "radarFace"; face: number; n: number; dots: Uint8Array }
  | { type: "radarClose"; frame: Frame; n: number; dots: Uint8Array };

export interface CloudTimes {
  skyMs: number | null; modelMs: number | null;
  close: { name: string; atMs: number } | null;
  rainMs: number | null; rainLevels: number;
  basesMs: number | null; stations: number;
  /** what could not be read this time (the rest is still drawn) */
  failed: Partial<Record<"world" | "close" | "rain" | "bases", string>>;
}

export interface CloudViewOptions {
  map: MapLibreMap;
  worker: WorkerLike;
  hidden?: () => boolean;
  onTimes?: (t: CloudTimes) => void;
  loadBases?: () => Promise<BaseReport | null>;
  loop?: FrameLoop;
  budget?: Budget;
  /** the weather radar's own colours and shapes */
  look?: RainLook;
  /** what to start with; default: clouds with their own rain */
  parts?: Parts;
  /** the graphics chip lost its pictures: radar data has to be handed over once more */
  onLost?: () => void;
  /** where one looks at rest, for whoever brings radar data of their own: frame is null from far away */
  onAim?: (a: { lon: number; lat: number; heightKm: number; frame: Frame | null }) => void;
  /** a phone on mobile data gets fewer radar heights, less often */
  lean?: boolean;
  now?: () => number;
}

export class CloudView implements CustomLayerInterface {
  readonly id = CLOUD_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "3d" as const;
  readonly budget: Budget;
  readonly pace = new Pace();
  private effort: Effort = this.pace.effort;

  private readonly o: CloudViewOptions;
  private readonly map: MapLibreMap;
  private readonly now: () => number;
  private readonly unregister: Array<() => void> = [];
  private r: CloudRenderer | null = null;
  private inbox: Array<Told | RadarTold> = [];
  private pose: CloudPose | null = null;
  private w = 1; private h = 1;
  private key = "";
  private movedAt = -1e9; private walkedAt = -1e9; private swapAt = -1e9;
  private sharp = false; private pass = 0; private fresh = false; private changed = false;
  private alpha = 0; private strength = 1;
  /** what is wanted, each as set; the walk gets their share of the stronger one, laying them down does the rest */
  private parts: Parts = { clouds: 1, rain: 1, classic: false };
  private sun: V3 = [1, 0, 0]; private sunAt = -1e15;
  private askedAt = -1e15; private rainAskedAt = -1e15;
  private frame: Frame | null = null; private frameAtLonLat: [number, number] = [0, 0];
  private rainFor = ""; private due = false; private aimedAt = -1e9;
  private spots = new Map<number, (r: SpotReading | null) => void>(); private spotId = 0;
  private disposed = false;
  readonly times: CloudTimes = { skyMs: null, modelMs: null, close: null, rainMs: null, rainLevels: 0, basesMs: null, stations: 0, failed: {} };
  error: string | null = null;
  drawMs = 0;

  constructor(o: CloudViewOptions) {
    this.o = o; this.map = o.map; this.now = o.now ?? (() => Date.now());
    if (o.parts) { this.parts = { ...o.parts }; this.strength = Math.max(o.parts.clouds, o.parts.rain); }
    const el = o.map.getContainer();
    this.budget = o.budget ?? BUDGET[Math.min(el.clientWidth, el.clientHeight) < 600 && Math.max(el.clientWidth, el.clientHeight) < 1100 ? "narrow" : "wide"];
    const canvas = this.map.getCanvas(), again = (): void => { this.r = null; this.error = null; this.fresh = false; this.inbox = []; this.frame = null; this.rainFor = ""; this.sharp = false; this.movedAt = performance.now(); this.ask(true); this.o.onLost?.(); };
    canvas.addEventListener("webglcontextrestored", again);
    const loop = o.loop ?? frameCore();
    this.unregister.push(
      () => canvas.removeEventListener("webglcontextrestored", again),
      loop.register((dt) => this.tick(dt), PRIORITY.RENDER, { label: "clouds3d.render" }),
      registerLayer({ id: CLOUD_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
    o.worker.onmessage = (e) => this.hear(e.data);
    o.worker.onerror = (e) => { this.times.failed.world = e.message || "the cloud worker stopped"; this.said(); };
    this.ask();
  }

  state(): Record<string, unknown> { return { alpha: this.alpha, ready: this.r?.ready ?? false, walks: this.r?.walks ?? 0, draws: this.r?.draws ?? 0, drawMs: this.drawMs, sharp: this.sharp, effort: this.pace.level, fresh: this.fresh, waiting: this.inbox.length + (this.due ? 1 : 0), height: this.pose?.heightKm ?? null, times: this.times, error: this.error }; }

  /** 0..1, the row's own slider, when one row stands for all of it */
  setStrength(v: number): void { this.show({ clouds: v, rain: v, classic: this.parts.classic }); }
  /** How much of the clouds and of the rain is wanted, 0..1, and in whose colours the rain is. At 0 a part is neither walked nor fetched. */
  show(p: Parts): void {
    const was = this.parts, top = Math.max(p.clouds, p.rain), on = (a: number, b: number): boolean => a > 0 !== b > 0;
    if (p.clouds === was.clouds && p.rain === was.rain && p.classic === was.classic) return;
    // the same share of each: only laid down thinner, nothing is walked again
    const again = p.classic !== was.classic || on(p.clouds, was.clouds) || on(p.rain, was.rain) || Math.abs(p.clouds * Math.max(was.clouds, was.rain) - was.clouds * top) > 1e-6 || Math.abs(p.rain * Math.max(was.clouds, was.rain) - was.rain * top) > 1e-6;
    this.parts = { ...p }; this.strength = top;
    if (this.r) this.r.parts = this.shares();
    if (p.clouds > 0 && !(was.clouds > 0)) this.ask(!this.r?.hasWorld);
    if (again) this.redraw(); else this.map.triggerRepaint();
  }
  private shares(): Parts { const p = this.parts, top = Math.max(p.clouds, p.rain, 1e-6); return { clouds: p.clouds / top, rain: p.rain / top, classic: p.classic }; }
  /** Radar data from elsewhere, one face of the world or a square; null takes it away. Each picture may be handed over once. */
  radar(m: RadarTold | null): void {
    if (this.disposed) return;
    if (!m) { this.inbox = this.inbox.filter((x) => x.type !== "radarFace" && x.type !== "radarClose"); this.r?.drop("radarWorld"); this.r?.drop("radarClose"); this.redraw(); return; }
    this.take(m);
  }

  /** what stands over a spot; null when the data isn't there yet */
  spot(lon: number, lat: number): Promise<SpotReading | null> {
    if (this.disposed) return Promise.resolve(null);
    const id = ++this.spotId;
    return new Promise((done) => { this.spots.set(id, done); this.o.worker.postMessage({ type: "spot", id, lon, lat }); });
  }

  // ── what to ask for ───────────────────────────────────────────────────────
  private ask(again = false): void {
    const t = this.now();
    this.askedAt = performance.now();
    this.o.worker.postMessage({ type: "world", atMs: t, n: this.budget.world, again, look: this.look(), ...(this.parts.clouds > 0 ? {} : { clouds: false }) });
    this.rainFor = ""; if (!(this.parts.clouds > 0)) return;
    void this.o.loadBases?.().then((report) => {
      if (this.disposed || !report) return;
      this.times.basesMs = report.time; this.times.stations = report.rows.length; delete this.times.failed.bases;
      this.o.worker.postMessage({ type: "bases", report, nowMs: t }); this.said();
    }, () => { this.times.failed.bases = "airport reports did not answer"; this.said(); });
    if (this.frame) this.askClose();
  }
  /** where one looks and how far round it one can see: that part is fetched first */
  private look(): Look | undefined {
    let lon: number, lat: number, km: number;
    if (this.pose) { [lon, lat] = under(this.pose); km = this.pose.heightKm; } else {
      const c = this.map.getCenter?.(), z = this.map.getZoom?.();
      if (!c || z == null) return undefined;
      lon = c.lng; lat = c.lat; km = (1.5 * this.map.getContainer().clientHeight * 40_000 * Math.cos(lat * RAD)) / (512 * 2 ** z);
    }
    return { lon, lat, deg: Math.min(80, Math.max(18, Math.acos(EARTH_KM / (EARTH_KM + km)) / RAD + 4)) };
  }
  private askClose(): void { if (!(this.parts.clouds > 0)) return; this.due = true; const [lon, lat] = this.frameAtLonLat; this.o.worker.postMessage({ type: "close", atMs: this.now(), frame: this.frame!, lon, lat, n: this.budget.close }); }

  /** Is another close-up due for where we look? Asked at rest, and now and then on a long drag, so its edge is never reached. */
  private aim(moving = false): void {
    this.aimedAt = performance.now();
    const p = this.pose!, here = under(p), eye = dirOf(here[0], here[1]);
    let at: V3 | null = null;
    // the middle of the ground in view: a low camera looking far ahead keeps the ground before it, not the horizon
    for (const y of [0, -0.35, -0.7, -1]) { at = groundAt(p, 0, y); if (at) break; }
    at ??= eye;
    const half = Math.min(1300, Math.max(330, p.heightKm * 0.95)), d = kmBetween(at, eye), most = half * 0.55;
    if (d > most) { const k = most / d; at = [0, 1, 2].map((i) => eye[i] + (at![i] - eye[i]) * k) as unknown as V3; const l = Math.hypot(at[0], at[1], at[2]); at = [at[0] / l, at[1] / l, at[2] / l]; }
    const [lon, lat] = lonLatOf(at), was = this.frame, halfWas = was ? was.halfX * EARTH_KM : 0;
    if (moving && (!was || this.due || p.heightKm > CLOSE_KM || kmBetween(at, was.c) < halfWas * 0.45)) return;
    if (p.heightKm > CLOSE_KM) { if (was) { this.frame = null; this.r?.drop("close"); this.r?.drop("rainNear"); this.times.close = null; this.redraw(); this.said(); } }
    else if (!was || kmBetween(at, was.c) > halfWas * 0.3 || half > halfWas * 1.5 || half < halfWas * 0.55) { this.frame = frameAt(lon, lat, half); this.frameAtLonLat = [lon, lat]; this.askClose(); }
    if (this.parts.rain > 0) this.aimRain(lon, lat, p.heightKm);
    this.o.onAim?.({ lon, lat, heightKm: p.heightKm, frame: this.frame });
  }
  private aimRain(lon: number, lat: number, heightKm: number): void {
    const over = lon > GRID.west - 6 && lon < GRID.west + GRID.w * GRID.step + 6 && lat > GRID.north - GRID.h * GRID.step - 5 && lat < GRID.north + 5;
    const seen = heightKm < CLOSE_KM ? over : heightKm < 30000 && lon > -150 && lon < -45 && lat > 0 && lat < 65;
    if (!seen) return;
    const close = heightKm < CLOSE_KM && !!this.frame, half = Math.min(this.budget.rainNear, Math.max(260, heightKm * 0.8));
    const levels = this.o.lean || this.budget === BUDGET.narrow ? 6 : close ? HEIGHTS.first.length + HEIGHTS.more.length : 6;
    const near = close ? { frame: frameAt(lon, lat, half), n: this.budget.rainNear } : null, slot = Math.floor(this.now() / (this.o.lean ? 900_000 : 600_000));
    const key = `${slot},${levels},${near ? `${this.frame!.c.map((v) => v.toFixed(3)).join()}` : ""}`;
    if (key === this.rainFor) return;
    this.rainFor = key; this.rainAskedAt = performance.now();
    this.o.worker.postMessage({ type: "rain", atMs: this.now(), levels, wide: { frame: RAIN_WIDE, w: this.budget.rain[0], h: this.budget.rain[1] }, near });
  }

  private hear(m: Told): void {
    if (this.disposed) return;
    switch (m.type) {
      case "spot": this.spots.get(m.id)?.(m.reading); this.spots.delete(m.id); return;
      case "noClose": this.due = false; this.r?.drop("close"); this.times.close = null; this.redraw(); this.said(); return;
      case "failed": if (m.what === "close") this.due = false; this.times.failed[m.what] = m.why; if (m.what === "rain") this.rainFor = ""; console.warn(`[VT] 3D clouds, ${m.what}:`, m.why); this.said(); return;
      case "world": this.times.skyMs = m.skyMs; this.times.modelMs = m.modelMs; delete this.times.failed.world; this.said(); return;
      case "close": this.due = false; if (!this.frame) return; delete this.times.failed.close; break;
      case "rain": if (m.which === "rainNear" && !this.frame) return; this.times.rainMs = m.atMs; this.times.rainLevels = m.levels; delete this.times.failed.rain; this.said(); break;
      default: break;
    }
    this.take(m);
  }
  private take(m: Told | RadarTold): void {
    const name = (x: Told | RadarTold): string => (x.type === "face" ? `${x.which}${x.face},${x.n}` : x.type === "radarFace" ? `radar${x.face}` : x.type === "rain" ? x.which : x.type), key = name(m);
    this.inbox = this.inbox.filter((x) => name(x) !== key);
    this.inbox.push(m);
    this.map.triggerRepaint();
  }
  /** one picture to the graphics chip a frame: none is big enough to be felt alone */
  private unload(r: CloudRenderer): void {
    let light = 0;
    while (this.inbox.length && light < 2) {
      const m = this.inbox.shift()!;
      if (m.type === "noise") r.setNoise(m.dots);
      else if (m.type === "face") { r.setFace(m.which, m.face, m.dots, m.n); if (m.which === "low" || m.n < 512) light -= 0.8; }
      else if (m.type === "close") { r.setClose(m.frame, m.dots, m.sure); this.times.close = m.name && m.atMs ? { name: m.name, atMs: m.atMs } : null; this.said(); light++; }
      else if (m.type === "radarFace") { r.setRadarFace(m.face, m.dots, m.n); light -= 0.5; }
      else if (m.type === "radarClose") r.setRadarClose(m.frame, m.dots, m.n);
      else if (m.type === "rain") { r.setRain(m.which, m.frame, m.block); light++; }
      light++;
    }
    if (r.ready && !this.inbox.length) this.redraw(); // a new picture fades in once all of it is there
    else this.map.triggerRepaint();
  }
  private redraw(): void { this.fresh = false; this.pass = 0; this.changed = true; this.map.triggerRepaint(); }
  private said(): void { this.o.onTimes?.(this.times); }

  // ── the map's side ────────────────────────────────────────────────────────
  onRemove(): void { this.r?.dispose(); this.r = null; }

  prerender(gl: AnyGl, args: CustomRenderMethodInput): void {
    if (this.disposed || this.o.hidden?.()) return;
    const raw = args.defaultProjectionData, globe = customLayerTransition(this.map, raw), pd = inDoubles(this.map, raw), flat = globe < 0.5, m = flat ? (globe > 0 || raw.projectionTransition > 0 ? pd.fallbackMatrix : pd.mainMatrix) : pd.mainMatrix;
    const el = this.map.getContainer();
    const taller = Math.max(0, ((this.map as unknown as { getTerrain?: () => { exaggeration?: number } | null }).getTerrain?.()?.exaggeration ?? 1) - 1);
    let key = `${el.clientWidth},${el.clientHeight},${flat},${taller}`;
    for (let i = 0; i < 16; i++) key += `,${m[i]}`;
    if (key !== this.key) {
      this.key = key;
      const p = flat ? flatPose(m) : globePose(m);
      if (p && p.heightKm > -0.5) { p.heightKm = Math.max(0.002, p.heightKm); this.pose = p; this.w = Math.max(1, el.clientWidth); this.h = Math.max(1, el.clientHeight); }
      this.movedAt = performance.now(); this.sharp = false; this.fresh = false; this.pass = 0;
    }
    if (this.error || gl.isContextLost()) return;
    if (!this.r) {
      if ("texStorage3D" in gl) { this.r = new CloudRenderer(gl, this.budget, this.o.look); this.r.parts = this.shares(); this.error = this.r.error; } else this.error = "no WebGL2";
      if (this.error) { console.warn("[VT] 3D clouds:", this.error); this.said(); return; }
    }
    this.r!.taller = taller; this.r!.low = Math.min(1, Math.max(0, (1 - globe) / 0.04));
    if (this.inbox.length) this.unload(this.r!);
    if (!this.pose || !this.r!.ready) return;
    if (this.r!.made(this.pose.flat)) this.work(this.r!);
    else if (this.r!.error) { this.error = this.r!.error; console.warn("[VT] 3D clouds:", this.error); this.said(); }
    else this.map.triggerRepaint();
  }

  private work(r: CloudRenderer): void {
    const now = performance.now(), p = this.pose!;
    if (this.fresh || (!this.sharp && now - this.walkedAt < this.pace.effort.everyMs && !this.jumped(r, p))) return;
    if (this.now() - this.sunAt > SUN_MS || this.now() < this.sunAt) { this.sunAt = this.now(); const s = subsolarPoint(this.sunAt); this.sun = dirOf(s.lonDeg, s.latDeg); }
    // at rest, or when the data changed, the new picture fades in over the old
    const fade = (this.sharp && this.pass === 0) || this.changed;
    if (this.changed) this.pass = 0;
    // one resting picture is walked in one size throughout; how often it is walked may still be cut short
    if (!this.sharp || this.pass === 0) this.effort = this.pace.effort;
    r.work(p, this.w, this.h, this.sun, this.sharp, fade, this.sharp ? this.pass : 0, this.effort);
    if (fade) this.swapAt = now;
    this.walkedAt = now; this.changed = false;
    if (this.sharp && ++this.pass >= this.pace.effort.passes) this.fresh = true; else if (this.sharp) this.map.triggerRepaint();
  }
  /** too far for the last picture to be slid under this camera */
  private jumped(r: CloudRenderer, p: CloudPose): boolean {
    const s = r.shown;
    if (!s || s.flat !== p.flat) return true;
    const d = movedKm(s, p), turn = Math.hypot(p.fwd[0] - s.fwd[0], p.fwd[1] - s.fwd[1], p.fwd[2] - s.fwd[2]);
    return Math.hypot(d[0], d[1], d[2]) > 0.04 * Math.max(1, p.heightKm) || turn > 0.03;
  }

  render(gl: AnyGl): void {
    if (this.disposed || this.o.hidden?.() || !this.r || this.error || !this.pose || !this.r.shown || this.alpha < 0.004) return;
    const t0 = performance.now(), painter = (this.map as unknown as { painter?: { depthRangeFor3D?: [number, number] } }).painter;
    const hills = (this.map as unknown as { getTerrain?: () => unknown }).getTerrain?.() ? painter?.depthRangeFor3D?.[1] ?? 0 : 0;
    const sky = (this.map as unknown as { style?: { sky?: { properties?: { get?: (k: string) => { r: number; g: number; b: number } | undefined } } } }).style?.sky?.properties?.get?.("horizon-color");
    if (sky && Number.isFinite(sky.r)) this.r.horizon = [sky.r, sky.g, sky.b];
    this.r.lay(this.pose, gl.drawingBufferWidth, gl.drawingBufferHeight, this.alpha * this.strength, Math.min(1, (t0 - this.swapAt) / SWAP_MS), hills, this.sun);
    this.drawMs = performance.now() - t0;
    setGauge("clouds3d.drawMs", this.drawMs);
  }

  private tick(dt: number): void {
    if (this.disposed) return;
    const now = performance.now(), on = this.r?.ready && !this.error ? 1 : 0;
    let again = false;
    // the clouds give way first when frames come slowly
    if (this.fresh || !on || this.o.hidden?.()) this.pace.pause(); else this.pace.frame(now);
    if (this.alpha !== on) { this.alpha = Math.abs(this.alpha - on) < 0.004 ? on : lerpTowards(this.alpha, on, FADE_MS, dt); again = true; }
    if (now - this.swapAt < SWAP_MS + 40) again = true;
    if (!this.sharp && this.pose && now - this.movedAt > SETTLE_MS) { this.sharp = true; this.pass = 0; again = true; this.aim(); }
    else if (!this.sharp && this.pose && this.frame && now - this.aimedAt > DRAG_MS) this.aim(true);
    if (this.parts.clouds > 0 && now - this.askedAt > REFRESH_MS && !this.o.hidden?.()) this.ask();
    if (this.sharp && this.pose && this.rainFor === "" && now - this.rainAskedAt > 20_000) this.aim();
    if (this.sharp && this.now() - this.sunAt > SUN_MS) this.redraw();
    if (again && !this.o.hidden?.()) this.map.triggerRepaint();
  }

  /** Law IV teardown: idempotent. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const u of this.unregister.splice(0)) u();
    this.o.worker.terminate();
    for (const done of this.spots.values()) done(null);
    this.spots.clear(); this.inbox = [];
    try { if (this.map.getLayer(this.id)) this.map.removeLayer(this.id); } catch (e) { void e; /* the map went first */ }
    this.r?.dispose(); this.r = null; this.pose = null;
  }
}
