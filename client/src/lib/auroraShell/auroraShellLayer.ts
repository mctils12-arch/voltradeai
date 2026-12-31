// AURORA ON THE IONOSPHERE SHELL — the drawn half (Map Master Prompt Part
// 19.4). See auroraShellModel.ts for what the glow means; this file only takes
// the spaceweather payload the layer's effect already polls and decides when
// the renderer (auroraGlowRenderer.ts) has to work.
//
// Law I: no map.on(...) here. A landed payload is only stored (setPayload is a
// data tick: it sets a target); the frame lays the forecast out once per
// payload. The glow is worked out when this frame's camera differs from the
// last one's, once more in full when the view comes to rest, and not at all
// while it rests, however often the map redraws for planes or satellites. The
// LOD fade is a lerp read per frame.
// Law IV: maxFeatures and vramBudget are declared in the model; dispose()
// unregisters the frame callbacks, deletes every GL object and leaves the
// live registry. The layer does no network read of its own.
// Law V: the effect's status row carries the forecast's own valid time and the
// observed Kp; this layer reports what it drew and whether the LOD hid it.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { customLayerTransition, inDoubles } from "../glElev.ts";
import { lodOpacity } from "../lod.ts";
import { volumeLodTarget } from "../volume/volumeRenderer.ts";
import { AuroraGlowRenderer } from "./auroraGlowRenderer.ts";
import {
  auroraCellsOf, cellIndex, glowPose, litBox, litPatches, maxFeatures, pickCell, projectGlow, vramBudget,
  AURORA_LAYER_ID, AURORA_LOD, type AuroraCell, type Box, type GlowPose,
} from "./auroraShellModel.ts";

export { maxFeatures, vramBudget };

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

const FADE_HALF_LIFE_MS = 120;
/** the view counts as at rest after this long without a new camera */
export const SETTLE_MS = 160;
/** how often programs still being built are asked for */
const BUILD_POLL_MS = 60;

export class AuroraShellLayer implements CustomLayerInterface {
  readonly id = AURORA_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly unregister: Array<() => void> = [];
  private r: AuroraGlowRenderer | null = null;
  /** a payload that landed and waits for RENDER; undefined = nothing new */
  private pending: unknown = undefined;
  private cells: AuroraCell[] = [];
  private index: ReadonlyMap<string, number> = new Map();
  private patches = new Float32Array(0);
  private total = 0;
  private capped = false;
  /** the chart on the graphics chip is not of these cells yet */
  private stale = false;
  private pose: GlowPose | null = null;
  private w = 1;
  private h = 1;
  /** the last frame's matrix, and flat or globe behind it */
  private readonly last = new Float64Array(17);
  private box: Box | null = null;
  private movedAt = -1e9;
  private sharp = true; // the view rests
  private fresh = false; // the glow is worked out for this view
  private building = false;
  private askedAt = -1e9;
  private alpha = 0;
  private alphaTarget = 1;
  private camKm: number | null = null;
  private disposed = false;
  private hidden: boolean | null = null;
  private readonly onHiddenChange: (hidden: boolean) => void;
  lastError: string | null = null;
  /** render failures (shader/GL), visible to tests, the harness and the perf HUD */
  renderErrors = 0;

  /** onHiddenChange fires from the frame loop (never a map event) when the
   *  camera crosses the LOD envelope's floor, so the layer row can say the
   *  lights are hidden rather than drop them silently. */
  constructor(opts: { map: MapLibreMap; loop?: FrameLoop; onHiddenChange?: (hidden: boolean) => void }) {
    this.map = opts.map;
    this.onHiddenChange = opts.onHiddenChange ?? (() => {});
    this.loop = opts.loop ?? frameCore();
    // a lost graphics context takes the programs and pictures with it: everything is made again
    const canvas = this.map.getCanvas?.(), again = (): void => { this.r = null; this.building = false; this.stale = true; this.fresh = false; this.renderErrors = 0; this.lastError = null; this.repaint(); };
    canvas?.addEventListener("webglcontextrestored", again);
    this.unregister.push(
      () => canvas?.removeEventListener("webglcontextrestored", again),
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
  /** what the drawing did so far (tests, the harness and speed runs read it) */
  getWork(): { walks: number; draws: number; charts: number; sharp: boolean; box: Box | null; building: boolean } {
    return { walks: this.r?.walks ?? 0, draws: this.r?.draws ?? 0, charts: this.r?.charts ?? 0, sharp: this.sharp, box: this.box, building: this.building };
  }

  private repaint(): void {
    try { this.map.triggerRepaint(); } catch (e) { this.lastError = `repaint: ${String(e)}`; }
  }

  private renderTick(dt: number): void {
    if (this.disposed) return;
    let repaint = false;
    if (this.pending !== undefined) {
      const r = auroraCellsOf(this.pending);
      const same = r.cells.length === this.cells.length && r.cells.every((c, i) => { const o = this.cells[i]; return c.west === o.west && c.south === o.south && c.p === o.p && c.deg === o.deg; });
      this.pending = undefined;
      this.total = r.total;
      this.capped = r.capped;
      if (!same) { // the forecast is asked for more often than it changes
        this.cells = r.cells;
        this.index = cellIndex(r.cells);
        this.patches = litPatches(r.cells);
        this.box = this.pose ? litBox(this.pose, this.patches) : null;
        this.stale = true; this.fresh = false;
        setGauge("auroraShell.cells", this.cells.length);
        repaint = true;
      }
    }
    // the height out of the frame's own matrix (lib/lod.ts reads it double on a phone's dense screen); before the first frame, the map's word
    const lod = this.pose ? { camKm: this.pose.heightKm, target: lodOpacity(AURORA_LOD, this.pose.heightKm) } : volumeLodTarget(this.map, AURORA_LOD);
    this.camKm = lod.camKm;
    this.alphaTarget = lod.target;
    const hidden = this.alphaTarget <= 0;
    if (hidden !== this.hidden) {
      this.hidden = hidden;
      try { this.onHiddenChange(hidden); } catch (e) { this.lastError = `onHiddenChange: ${String(e)}`; }
    }
    if (Math.abs(this.alpha - this.alphaTarget) > 0.004) {
      this.alpha = lerpTowards(this.alpha, this.alphaTarget, FADE_HALF_LIFE_MS, dt);
      repaint = true;
    } else if (this.alpha !== this.alphaTarget) { this.alpha = this.alphaTarget; repaint = true; }
    const now = performance.now();
    if (!this.sharp && now - this.movedAt > SETTLE_MS) { this.sharp = true; this.fresh = false; if (this.visible()) repaint = true; }
    // the programs are built elsewhere: look again now and then, without redrawing the map for it
    if (this.building && this.r && now - this.askedAt > BUILD_POLL_MS) {
      this.askedAt = now;
      if (this.r.ready(this.pose?.flat ?? false) || this.r.error) { this.building = false; repaint = true; }
    }
    if (repaint) this.repaint();
  }

  private visible(): boolean { return this.alpha > 0.004 && this.pose !== null && this.box !== null; }

  /** The cell under a point of the map (CSS px), by the camera the last frame drew with; null while faded out. */
  pickAt(x: number, y: number): AuroraCell | null {
    if (!this.pose || this.cells.length === 0 || this.alpha < 0.05) return null;
    const k = pickCell(this.cells, this.index, this.pose, (x / this.w) * 2 - 1, 1 - (y / this.h) * 2);
    return k >= 0 ? this.cells[k] : null;
  }

  /** CSS px of the middle of cell k's light as the last frame drew it (the harness taps here). */
  cellScreenPoint(k: number): { x: number; y: number } | null {
    const c = this.cells[k];
    if (!c || !this.pose) return null;
    const p = projectGlow(this.pose, c.west + c.deg / 2, c.south + c.deg / 2, 150);
    return p && Math.abs(p.x) <= 1 && Math.abs(p.y) <= 1 ? { x: ((p.x + 1) / 2) * this.w, y: ((1 - p.y) / 2) * this.h } : null;
  }

  // ── CustomLayerInterface ──────────────────────────────────────────────────
  onAdd(_map: MapLibreMap, gl: AnyGl): void { this.open(gl); }
  onRemove(): void { this.r?.dispose(); this.r = null; this.building = false; this.stale = true; this.fresh = false; }

  /** the programs start to be built the moment the layer is switched on */
  private open(gl: AnyGl): void {
    if (this.r || this.disposed || this.renderErrors > 0) return;
    if (!("drawBuffers" in gl)) { this.fail("no WebGL2"); return; }
    this.r = new AuroraGlowRenderer(gl);
    this.building = !this.r.ready(false);
    if (this.r.error) this.fail(this.r.error);
  }
  private fail(why: string): void {
    this.renderErrors++;
    this.lastError = why;
    this.building = false;
    // eslint-disable-next-line no-console
    console.error("AuroraShellLayer: the glow can't be drawn (the map continues):", why);
    try { this.onHiddenChange(this.hidden ?? false); } catch (e) { this.lastError = `onHiddenChange: ${String(e)}`; } // the row says so
  }

  /** before the map draws: this frame's camera, and the glow when it is due */
  prerender(gl: AnyGl, args: CustomRenderMethodInput): void {
    if (this.disposed) return;
    const raw = args.defaultProjectionData, globe = customLayerTransition(this.map, raw), flat = globe < 0.5, pd = inDoubles(this.map, raw);
    const m = flat && raw.projectionTransition > 0 ? pd.fallbackMatrix : pd.mainMatrix, last = this.last;
    let moved = last[16] !== (flat ? 1 : 2); // a window of another size has another matrix too
    for (let i = 0; i < 16 && !moved; i++) moved = m[i] !== last[i];
    if (moved) {
      for (let i = 0; i < 16; i++) last[i] = m[i];
      last[16] = flat ? 1 : 2;
      const p = glowPose(m, flat), el = this.map.getContainer();
      if (p) { this.pose = p; this.w = Math.max(1, el.clientWidth); this.h = Math.max(1, el.clientHeight); this.box = litBox(p, this.patches); }
      this.movedAt = performance.now(); this.sharp = false; this.fresh = false;
    }
    if (gl.isContextLost() || this.renderErrors > 0 || !this.visible() || (this.fresh && !this.stale)) return; // lost: not a fault of ours, it comes back
    this.open(gl);
    const r = this.r;
    if (!r) return;
    if (!r.ready(this.pose!.flat)) { if (r.error) this.fail(r.error); else this.building = true; return; }
    if (this.stale) { r.setCells(this.cells, Math.min(this.w, this.h) < 600 && Math.max(this.w, this.h) < 1100); this.stale = false; }
    r.walk(this.pose!, this.w, this.h, this.box!, this.sharp);
    this.fresh = true;
  }

  /** the glow, over the layers drawn before it */
  render(gl: AnyGl): void {
    if (this.disposed || !this.r || this.renderErrors > 0 || !this.visible() || this.stale) return;
    this.r.join(this.pose!, gl.drawingBufferWidth, gl.drawingBufferHeight, this.alpha);
  }

  /** Law IV teardown: idempotent; frees GL, CPU buffers and the frame callback. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const u of this.unregister.splice(0)) u();
    try {
      if (this.map.getLayer(AURORA_LAYER_ID)) this.map.removeLayer(AURORA_LAYER_ID);
    } catch (e) { this.lastError = `remove (map torn down first?): ${String(e)}`; }
    this.r?.dispose(); this.r = null;
    this.cells = [];
    this.index = new Map();
    this.patches = new Float32Array(0);
    this.pose = null; this.box = null;
    this.pending = undefined;
    setGauge("auroraShell.cells", 0);
  }
}
