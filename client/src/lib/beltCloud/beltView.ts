// beltView - draws the space radiation cloud over the map and over the space
// view, with the same camera in both, so zooming out carries it through.
//
// Over the map it is one more layer in the map's own picture (beltRenderer.ts
// says why): layers put on after it draw on top of it, and it moves in the same
// frame as the globe (Law I: no map events here). The costly part, the gas, is
// worked out small, 20 times a second while the view moves and not at all while
// it rests, however often the map redraws for planes or satellites. The space
// view hides the map, so there the same drawing gets a canvas of its own, made
// on the first way out and given back on the way in.
//
// Law IV: at most MAX_PIXELS are walked, about 3 MB of textures; dispose()
// frees the lot.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { holdGl, releaseGl } from "../glContexts.ts";
import { customLayerTransition } from "../glElev.ts";
import { surfacePixelRatio } from "../deviceTier.ts";
import { lodOpacity } from "../lod.ts";
import { BeltRenderer, type Box } from "./beltRenderer.ts";
import { BELT_FADE, BELT_LAYER_ID, EARTH_R_KM, gainsOf, poseFromGlobeMatrix, poseFromSpace, type BeltGains, type BeltPose, type BeltReading, type SpaceEarth } from "./beltModel.ts";

/** one cloud */
export const maxFeatures = 1;
export const vramBudget = 24; // MB: two small pictures, the noise, the words, and in the space view a canvas of its own
const FADE_HALF_LIFE_MS = 140;

/**
 * While the view moves the gas is worked out 20 times a second with a quarter
 * of the pixels, slid with the camera in every frame between, and worked out
 * once in full when the view stops.
 */
export const MOVING = { everyMs: 50, share: 0.25, settleMs: 160 } as const;

/** what stands on the map where the heights are written: they go round it */
const KEEP_OUT = ".vt-device-mark, .vt-map-search, .vt-legend-float, .vt-map-statusbar, .vt-site-card, .vt-layer-panel, .vt-analyst-panel, .vt-timescrub-panel";
const KEEP_EVERY_MS = 500;

/** Can it be seen? The legend fades out and the panels step aside by style alone, and keep their boxes. */
export function seen(e: Element, style: (e: Element) => Pick<CSSStyleDeclaration, "opacity" | "visibility"> = getComputedStyle): boolean {
  if (style(e).visibility !== "visible") return false; // handed down by what holds it
  let o = 1;
  for (let x: Element | null = e; x && o > 0.05; x = x.parentElement) o *= Number(style(x).opacity);
  return o > 0.05;
}

export type BeltHidden = "below" | "flat" | null;
type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

/** the space view's own canvas, over the map's */
interface OwnCanvas { canvas: HTMLCanvasElement; gl: WebGL2RenderingContext; renderer: BeltRenderer }

export class BeltView implements CustomLayerInterface {
  readonly id = BELT_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly inSpace: () => boolean;
  private readonly spaceState: () => SpaceEarth | null;
  private readonly onHidden: (why: BeltHidden) => void;
  private readonly unregister: Array<() => void> = [];
  private onMap: BeltRenderer | null = null;
  private own: OwnCanvas | null = null;
  private pose: BeltPose | null = null;
  private w = 1;
  private h = 1;
  private alpha = 0;
  private target = 0;
  private reading: BeltReading | null = null;
  private gains = [0, 0, 0, 0, 0]; // eased toward the counts
  private gainsTo = [0, 0, 0, 0, 0];
  private movedAt = -1e9;
  private gasAt = -1e9;
  private sharp = true; // the view rests
  private fresh = false; // the gas is worked out in full for this view
  private hidden: BeltHidden | undefined;
  private lastKey = "";
  private wasSpace = false;
  private refused = false; // no canvas of our own to be had on this visit to space: not asked for again every frame
  private keep: Box[] = [];
  private keepAt = -1e9;
  private disposed = false;
  error: string | null = null;
  marks = 0;
  drawMs = 0;

  constructor(o: { map: MapLibreMap; inSpace: () => boolean; spaceState?: () => SpaceEarth | null; onHidden?: (why: BeltHidden) => void; loop?: FrameLoop }) {
    this.map = o.map; this.inSpace = o.inSpace; this.spaceState = o.spaceState ?? (() => null); this.onHidden = o.onHidden ?? (() => {});
    this.loop = o.loop ?? frameCore();
    // a lost graphics context takes the programs and textures with it: build them again
    const canvas = this.map.getCanvas(), again = (): void => { this.onMap = null; this.fresh = false; this.error = null; if (this.hidden !== undefined) this.onHidden(this.hidden); };
    canvas.addEventListener("webglcontextrestored", again);
    this.unregister.push(
      () => canvas.removeEventListener("webglcontextrestored", again),
      this.loop.register((dt) => this.tick(dt), PRIORITY.RENDER, { label: "radiationBelts.render" }),
      registerLayer({ id: BELT_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  state(): { alpha: number; hidden: BeltHidden; draws: number; marks: number; drawMs: number; gains: number[]; share: number; gasDraws: number; own: boolean; error: string | null } {
    const r = this.own?.renderer ?? this.onMap;
    return { alpha: this.alpha, hidden: this.hidden ?? null, draws: r?.draws ?? 0, marks: this.marks, drawMs: this.drawMs, gains: [...this.gains], share: this.sharp ? 1 : MOVING.share, gasDraws: r?.gasDraws ?? 0, own: this.own !== null, error: this.error };
  }

  /** today's counts (data tick: sets a target only) */
  setReading(r: BeltReading | null): void { const g = gainsOf(r); this.reading = r; this.gainsTo = [...g.electrons, g.protons]; this.repaint(); }

  // ── the map's side ────────────────────────────────────────────────────────
  onRemove(): void { this.onMap?.dispose(); this.onMap = null; }

  /** before the map draws: this frame's camera, and the gas when it is due */
  prerender(gl: AnyGl, args: CustomRenderMethodInput): void {
    if (this.disposed || this.inSpace()) return;
    const pd = args.defaultProjectionData, m = pd.mainMatrix, el = this.map.getContainer();
    const globe = customLayerTransition(this.map, pd) > 0.999;
    let key = globe ? `${el.clientWidth},${el.clientHeight}` : "flat";
    if (globe) for (let i = 0; i < 16; i++) key += `,${m[i]}`;
    if (key !== this.lastKey) { this.lastKey = key; this.look(globe ? poseFromGlobeMatrix(m) : null, el.clientWidth, el.clientHeight, globe ? null : "flat"); }
    if (!this.visible() || this.error || gl.isContextLost()) return; // lost: not a fault of ours, it comes back
    if (!this.onMap) {
      if ("drawBuffers" in gl) { this.onMap = new BeltRenderer(gl); this.error = this.onMap.error; } else this.error = "no WebGL2";
      if (this.error) { console.warn("[VT] radiation belts:", this.error); this.onHidden(this.hidden ?? null); return; } // the row says so
    }
    if (this.onMap) this.work(this.onMap);
  }

  /** the cloud and its heights, over the layers drawn before it */
  render(gl: AnyGl): void {
    if (this.disposed || this.inSpace() || !this.onMap || this.error || !this.visible()) return;
    const t0 = performance.now();
    this.lay(this.onMap, gl.drawingBufferWidth, gl.drawingBufferHeight);
    this.drawMs = performance.now() - t0;
    setGauge("radiationBelts.drawMs", this.drawMs);
  }

  // ── both sides ────────────────────────────────────────────────────────────
  private visible(): boolean { return this.alpha > 0.004 && this.pose !== null; }

  private look(pose: BeltPose | null, w: number, h: number, why: BeltHidden): void {
    const altKm = pose ? (Math.hypot(pose.cam[0], pose.cam[1], pose.cam[2]) - 1) * EARTH_R_KM : null;
    this.target = pose ? lodOpacity(BELT_FADE, altKm) : 0;
    const hidden: BeltHidden = why ?? (this.target > 0 || this.inSpace() ? null : "below");
    if (hidden !== this.hidden) { this.hidden = hidden; this.onHidden(hidden); }
    // a view that is fading out keeps its last camera
    if (pose) { this.pose = pose; this.w = Math.max(1, w); this.h = Math.max(1, h); }
    this.movedAt = performance.now(); this.sharp = this.fresh = false;
  }

  /** the gas, when it is due: at rest once in full, on the move every so often or when the camera has gone too far to slide it */
  private work(r: BeltRenderer): void {
    const now = performance.now(), pose = this.pose!;
    if (this.sharp ? this.fresh && !r.stale(pose, this.w, this.h) : now - this.gasAt < MOVING.everyMs && !r.stale(pose, this.w, this.h)) return;
    const gains: BeltGains = { electrons: [this.gains[0], this.gains[1], this.gains[2], this.gains[3]], protons: this.gains[4] };
    r.gasPass(pose, this.w, this.h, gains, this.sharp ? 1 : MOVING.share);
    this.gasAt = now; this.fresh = this.sharp;
  }

  private lay(r: BeltRenderer, vw: number, vh: number): void {
    r.joinPass(this.pose!, vw, vh, this.alpha);
    this.marks = r.scalePass(this.pose!, this.w, this.h, vw, vh, this.alpha, this.reading, this.keep);
  }

  /** where the page's own panels and buttons stand, twice a second; true when that changed */
  private lookAround(): boolean {
    const now = performance.now();
    if (now - this.keepAt < KEEP_EVERY_MS) return false;
    this.keepAt = now;
    const el = this.map.getContainer(), page = el.closest?.(".vt-map-page");
    if (!page) return false;
    const m = el.getBoundingClientRect(), was = JSON.stringify(this.keep);
    this.keep = [...page.querySelectorAll(KEEP_OUT)].filter((e) => seen(e)).map((e) => e.getBoundingClientRect()).filter((b) => b.width > 1 && b.height > 1)
      .map((b) => ({ left: Math.round(b.left - m.left), top: Math.round(b.top - m.top), right: Math.round(b.right - m.left), bottom: Math.round(b.bottom - m.top) }));
    return JSON.stringify(this.keep) !== was;
  }

  private repaint(): void { this.fresh = false; if (!this.inSpace()) this.map.triggerRepaint(); }

  private tick(dt: number): void {
    if (this.disposed) return;
    const space = this.inSpace();
    let changed = false;
    if (space !== this.wasSpace) {
      this.wasSpace = space; this.refused = false;
      // near the Earth the space view still shows the map's last picture, with this cloud in it: one more without it
      if (space) this.map.triggerRepaint();
    }
    if (Math.abs(this.alpha - this.target) > 0.004) { this.alpha = lerpTowards(this.alpha, this.target, FADE_HALF_LIFE_MS, dt); changed = true; }
    else if (this.alpha !== this.target) { this.alpha = this.target; changed = true; }
    for (let i = 0; i < 5; i++) if (Math.abs(this.gains[i] - this.gainsTo[i]) > 0.002) { this.gains[i] = lerpTowards(this.gains[i], this.gainsTo[i], 300, dt); this.fresh = false; changed = true; }
    if (!this.sharp && performance.now() - this.movedAt > MOVING.settleMs) { this.sharp = true; changed = true; }
    if (this.visible() && this.lookAround()) changed = true;
    if (space) this.spaceFrame(changed);
    else {
      if (this.own) this.closeOwn();
      if (changed) this.map.triggerRepaint();
    }
  }

  // ── the space view's side: its own camera, read once a frame while it is up ─
  private spaceFrame(changed: boolean): void {
    const el = this.map.getContainer(), w = el.clientWidth, h = el.clientHeight, s = this.spaceState(), a = s?.anchor;
    const earth = s?.bodies.find((b) => b.id === "earth");
    const key = `space,${w},${h},${a ? [a.visible, a.dxPx, a.dyPx, a.rollDeg, a.subLatDeg, a.subLonDeg].join() : ""},${earth?.layoutDistM}`;
    if (key !== this.lastKey) { this.lastKey = key; this.look(poseFromSpace(s, w, h), w, h, null); changed = true; }
    if (!changed) return;
    if (!this.visible()) { if (this.own) this.own.canvas.style.display = "none"; return; }
    if (this.own?.gl.isContextLost()) { this.closeOwn(); this.refused = true; }
    const o = this.own ?? (this.refused ? null : this.openOwn());
    if (!o) return;
    const dpr = Math.min(1.5, surfacePixelRatio()), cw = Math.round(this.w * dpr), ch = Math.round(this.h * dpr);
    if (o.canvas.width !== cw || o.canvas.height !== ch) { o.canvas.width = cw; o.canvas.height = ch; }
    o.canvas.style.display = "";
    this.work(o.renderer);
    o.gl.bindFramebuffer(o.gl.FRAMEBUFFER, null);
    o.gl.clearColor(0, 0, 0, 0); o.gl.clear(o.gl.COLOR_BUFFER_BIT);
    this.lay(o.renderer, cw, ch);
  }

  private openOwn(): OwnCanvas | null {
    const canvas = document.createElement("canvas");
    canvas.className = "vt-belt-cloud";
    canvas.setAttribute("aria-hidden", "true");
    Object.assign(canvas.style, { position: "absolute", left: "0", top: "0", width: "100%", height: "100%", pointerEvents: "none" });
    const gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false, powerPreference: "low-power" });
    if (!gl) { this.refused = true; return null; }
    holdGl(gl, "radiation cloud");
    const renderer = new BeltRenderer(gl);
    if (renderer.error) { this.refused = true; console.warn("[VT] radiation belts in space:", renderer.error); releaseGl(gl); return null; }
    // right above the map's picture, under its markers and every panel
    this.map.getCanvas().insertAdjacentElement("afterend", canvas);
    this.fresh = false;
    return (this.own = { canvas, gl, renderer });
  }
  private closeOwn(): void {
    this.own?.renderer.dispose();
    releaseGl(this.own?.gl);
    this.own?.canvas.remove();
    this.own = null;
    this.lastKey = ""; this.fresh = false;
  }

  /** Law IV teardown: idempotent. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const u of this.unregister.splice(0)) u();
    try { if (this.map.getLayer(this.id)) this.map.removeLayer(this.id); } catch (e) { void e; /* the map went first */ }
    this.onMap?.dispose(); this.onMap = null;
    if (this.own) this.closeOwn();
    this.pose = null;
  }
}
