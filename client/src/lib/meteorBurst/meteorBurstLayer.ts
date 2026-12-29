// LARGE METEORS AT THEIR BURST ALTITUDE — the drawn half (Map Master Prompt
// Part 19.5 step 5). See meteorBurstModel.ts for what is drawn and why; this
// file only takes the /api/data/meteors payload the meteors effect already
// polls and draws it through the shared volume renderer.
//
// Law I: no map.on(...) here. A landed payload is only stored (setPayload is a
// data tick: it sets a target); RENDER rebuilds the world-space geometry once
// per stored payload, never on a camera event, and the fade-in is a lerp read
// per frame.
// Law IV: maxFeatures and vramBudget are declared in the model; dispose()
// unregisters the frame callback, deletes every GL object and leaves the
// live registry. The layer does no network read of its own.
// Law V: the meteors effect's status row carries the catalogue's counts and
// says how many events have no published altitude.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { VolumeMesh, VOLUME_STRIDE } from "../volume/volumeRenderer.ts";
import {
  buildBurstGeometry, burstsOf, entryPath, maxFeatures, pickBurst, vramBudget,
  BURST_STRIDE, METEOR_BURST_LAYER_ID, type Burst,
} from "./meteorBurstModel.ts";

export { maxFeatures, vramBudget };

// the burst buffer is the shared volume renderer's vertex layout
if (BURST_STRIDE !== VOLUME_STRIDE) throw new Error("meteorBurst: BURST_STRIDE must equal VOLUME_STRIDE");

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

const FADE_HALF_LIFE_MS = 120;

export class MeteorBurstLayer implements CustomLayerInterface {
  readonly id = METEOR_BURST_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly unregister: Array<() => void> = [];
  private readonly mesh: VolumeMesh;
  /** a payload that landed and waits for RENDER; undefined = nothing new */
  private pending: unknown = undefined;
  private bursts: Burst[] = [];
  private unplaced = 0;
  private alpha = 0;
  private disposed = false;
  lastError: string | null = null;
  /** render failures (shader/GL), visible to tests, the harness and the perf HUD */
  get renderErrors(): number { return this.mesh.renderErrors; }

  constructor(opts: { map: MapLibreMap; loop?: FrameLoop }) {
    this.map = opts.map;
    this.loop = opts.loop ?? frameCore();
    this.mesh = new VolumeMesh("MeteorBurstLayer", this.map);
    this.unregister.push(
      this.loop.register((dt) => this.renderTick(dt), PRIORITY.RENDER, { label: "meteorBurst.render" }),
      registerLayer({ id: METEOR_BURST_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  /** Store the newest /api/data/meteors payload; drawn on the next RENDER. */
  setPayload(d: unknown): void {
    if (this.disposed) return;
    this.pending = d ?? null;
  }

  getBursts(): readonly Burst[] { return this.bursts; }
  getUnplaced(): number { return this.unplaced; }
  getAlpha(): number { return this.alpha; }

  private renderTick(dt: number): void {
    if (this.disposed) return;
    let repaint = false;
    if (this.pending !== undefined) {
      const r = burstsOf(this.pending);
      this.bursts = r.bursts;
      this.unplaced = r.unplaced;
      const g = buildBurstGeometry(this.bursts);
      this.mesh.setGeometry(g.verts, g.indices);
      this.pending = undefined;
      setGauge("meteorBurst.bursts", this.bursts.length);
      repaint = true;
    }
    if (Math.abs(this.alpha - 1) > 0.004) {
      this.alpha = lerpTowards(this.alpha, 1, FADE_HALF_LIFE_MS, dt);
      repaint = true;
    }
    if (repaint) {
      try { this.map.triggerRepaint(); } catch (e) { this.lastError = `repaint: ${String(e)}`; }
    }
  }

  /** CPU pick against the projection the last frame drew with; null while faded in. */
  pickAt(x: number, y: number): Burst | null {
    const project = this.mesh.projector();
    if (!project || this.bursts.length === 0 || this.alpha < 0.05) return null;
    const k = pickBurst(this.bursts, project, x, y);
    return k >= 0 ? this.bursts[k] : null;
  }

  /** CSS px of burst k's centre (at its altitude) as the last frame drew it (harness taps here). */
  burstScreenPoint(k: number): { x: number; y: number } | null {
    const b = this.bursts[k];
    return b ? this.mesh.screenPoint(b.lo, b.la, b.altM) : null;
  }

  /** CSS px of the top of burst k's entry path (100 km) as the last frame drew it; null when it has no path. */
  pathTopScreenPoint(k: number): { x: number; y: number } | null {
    const b = this.bursts[k];
    const path = b ? entryPath(b) : null;
    if (!path) return null;
    const top = path[path.length - 1];
    return this.mesh.screenPoint(top.lon, top.lat, top.altM);
  }

  /** CSS px of burst k's ground point as the last frame drew it. */
  groundScreenPoint(k: number): { x: number; y: number } | null {
    const b = this.bursts[k];
    return b ? this.mesh.screenPoint(b.lo, b.la, 0) : null;
  }

  // ── CustomLayerInterface: drawing is the shared volume renderer's ─────────
  onAdd(_map: MapLibreMap, gl: AnyGl): void { this.mesh.onAdd(gl); }
  onRemove(_map: MapLibreMap, gl: AnyGl): void { this.mesh.onRemove(gl); }
  render(gl: AnyGl, args: CustomRenderMethodInput): void {
    if (this.disposed) return;
    this.mesh.render(gl, args, this.alpha);
  }

  /** Law IV teardown: idempotent; frees GL, CPU buffers and the frame callback. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const u of this.unregister.splice(0)) u();
    try {
      if (this.map.getLayer(METEOR_BURST_LAYER_ID)) this.map.removeLayer(METEOR_BURST_LAYER_ID);
    } catch (e) { this.lastError = `remove (map torn down first?): ${String(e)}`; }
    this.mesh.dispose();
    this.bursts = [];
    this.pending = undefined;
    setGauge("meteorBurst.bursts", 0);
  }
}
