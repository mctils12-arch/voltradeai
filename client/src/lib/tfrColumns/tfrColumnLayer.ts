// FLIGHT RESTRICTIONS AT THEIR PUBLISHED LIMITS — the drawn half (Map Master
// Prompt Part 19.5 step 5, the low-airspace family). See tfrColumnModel.ts
// for what is drawn and why; this file only takes the rows the flight
// restrictions effect already parsed and draws them as see-through gas
// (lib/airGas).
//
// Law I: no map.on(...) here. Landed rows are only stored (setRows is a data
// tick: it sets a target); RENDER rebuilds the world-space geometry once per
// stored answer, never on a camera event, and the fade-in is a lerp read per
// frame.
// Law IV: maxFeatures and vramBudget are declared in the model; dispose()
// unregisters the frame callback, deletes every GL object and leaves the live
// registry. The layer does no network read of its own.
// Law V: the flight restrictions row carries the columns' counts and says how
// many areas and notices stay flat, and why.
// Ground under above-ground limits (open_questions tc1): when rows land, the
// terrain tiles under the areas that need ground are asked for once (a data
// tick may start a read; it draws nothing); the frame loop then re-reads the
// cached ground every GROUND_CHECK_MS for at most GROUND_WAIT_MS and rebuilds
// ONCE per newly answered set — never on a camera event. A tile that fails
// leaves its limit drawn from sea level and the row says so.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { GasMesh } from "../airGas/gasRenderer.ts";
import type { FlightRestriction } from "../air/flightRestrictions.ts";
import { groundElevationPeek, prefetchElevation } from "../elevation.ts";
import {
  columnsOf, gasShelvesOf, maxFeatures, pickColumn, vramBudget,
  TFR_COLUMN_LAYER_ID, TFR_GAS_KINDS, type GroundLookup, type TfrColumn, type TfrColumnsResult,
} from "./tfrColumnModel.ts";

export { maxFeatures, vramBudget };

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

/** ms a frame for making the shapes of a landed file */
const BUILD_MS = 6;
const FADE_HALF_LIFE_MS = 120;
const EMPTY: TfrColumnsResult = { columns: [], flatAreas: 0, unpairedRows: 0, feedRows: 0, aboveGround: 0, onGround: 0, groundAsked: true, groundNeeded: [], capped: 0 };
/** how often the frame loop re-reads the cached ground while some is missing */
export const GROUND_CHECK_MS = 500;
/** how long after rows land it keeps re-reading (a failed tile stays failed) */
export const GROUND_WAIT_MS = 60_000;

export class TfrColumnLayer implements CustomLayerInterface {
  readonly id = TFR_COLUMN_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly unregister: Array<() => void> = [];
  readonly gas: GasMesh;
  /** rows that landed and wait for RENDER; undefined = nothing new */
  private pending: readonly FlightRestriction[] | undefined = undefined;
  private result: TfrColumnsResult = EMPTY;
  private rows: readonly FlightRestriction[] = [];
  private alpha = 0;
  private working = false;
  private disposed = false;
  private readonly ground: GroundLookup;
  private readonly prefetch: (pts: ReadonlyArray<{ lon: number; lat: number }>) => void;
  private readonly onResult: ((r: TfrColumnsResult) => void) | null;
  private sinceCheck = 0;
  private waited = 0;
  lastError: string | null = null;
  /** render failures (shader/GL), visible to tests, the harness and the perf HUD */
  get renderErrors(): number { return this.gas.renderErrors; }

  constructor(opts: {
    map: MapLibreMap; loop?: FrameLoop;
    /** the measured ground at a point (default: the terrain tiles already cached) */
    ground?: GroundLookup;
    /** ask for the ground under these points (default: the terrain tile queue) */
    prefetch?: (pts: ReadonlyArray<{ lon: number; lat: number }>) => void;
    /** told after every rebuild (the flight restrictions row re-reads its counts) */
    onResult?: (r: TfrColumnsResult) => void;
  }) {
    this.map = opts.map;
    this.loop = opts.loop ?? frameCore();
    this.ground = opts.ground ?? groundElevationPeek;
    this.prefetch = opts.prefetch ?? ((pts) => prefetchElevation(pts, { lane: "track" }));
    this.onResult = opts.onResult ?? null;
    this.gas = new GasMesh("TfrColumnLayer", this.map, TFR_GAS_KINDS);
    this.unregister.push(
      this.loop.register((dt) => this.renderTick(dt), PRIORITY.RENDER, { label: "tfrColumns.render" }),
      registerLayer({ id: TFR_COLUMN_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  /** Store the rows the layer drew on the surface; raised on the next RENDER. */
  setRows(rows: readonly FlightRestriction[]): void {
    if (this.disposed) return;
    this.pending = rows;
  }

  private rebuild(): void {
    this.result = columnsOf(this.rows, this.ground);
    this.gas.setShelves(gasShelvesOf(this.result.columns));
    setGauge("tfrColumns.columns", this.result.columns.length);
    setGauge("tfrColumns.groundNeeded", this.result.groundNeeded.length);
    if (this.onResult) {
      try { this.onResult(this.result); } catch (e) { this.lastError = `onResult: ${String(e)}`; }
    }
  }

  getResult(): TfrColumnsResult { return this.result; }
  getColumns(): readonly TfrColumn[] { return this.result.columns; }
  getAlpha(): number { return this.alpha; }

  private renderTick(dt: number): void {
    if (this.disposed) return;
    let repaint = false;
    if (this.pending !== undefined) {
      this.rows = this.pending;
      this.pending = undefined;
      this.rebuild();
      this.sinceCheck = 0;
      this.waited = 0;
      if (this.result.groundNeeded.length) {
        try { this.prefetch(this.result.groundNeeded.map(([lon, lat]) => ({ lon, lat }))); } catch (e) { this.lastError = `prefetch: ${String(e)}`; }
      }
      repaint = true;
    } else if (this.result.groundNeeded.length && this.waited < GROUND_WAIT_MS) {
      this.sinceCheck += dt;
      this.waited += dt;
      if (this.sinceCheck >= GROUND_CHECK_MS) {
        this.sinceCheck = 0;
        // rebuild only when some missing ground has arrived since the last build
        if (this.result.groundNeeded.some(([lon, lat]) => this.ground(lon, lat) != null)) {
          this.rebuild();
          repaint = true;
        }
      }
    }
    // the shapes are made a slice a frame, and only then fade in
    const working = this.working; this.working = !this.gas.step(BUILD_MS);
    if (working && !this.working) repaint = true;
    if (!this.working && Math.abs(this.alpha - 1) > 0.004) {
      this.alpha = lerpTowards(this.alpha, 1, FADE_HALF_LIFE_MS, dt);
      repaint = true;
    }
    if (repaint) {
      try { this.map.triggerRepaint(); } catch (e) { this.lastError = `repaint: ${String(e)}`; }
    }
  }

  /** CPU pick against the projection the last frame drew with; null while fading in. */
  pickAt(x: number, y: number): TfrColumn | null {
    const project = this.gas.projector();
    const cols = this.result.columns;
    if (!project || cols.length === 0 || this.alpha < 0.05) return null;
    const k = pickColumn(cols, project, x, y);
    return k >= 0 ? cols[k] : null;
  }

  /** CSS px of column k's outline centre at height `altM` as the last frame drew it (harness taps here). */
  screenPointAt(k: number, altM: number): { x: number; y: number } | null {
    const c = this.result.columns[k];
    if (!c || c.ring.length < 2) return null;
    let lon = 0, lat = 0;
    const n = c.ring.length - 1;
    for (let i = 0; i < n; i++) { lon += c.ring[i][0]; lat += c.ring[i][1]; }
    return this.gas.projector()?.(lon / n, lat / n, altM) ?? null;
  }

  // ── CustomLayerInterface ──────────────────────────────────────────────────
  onAdd(_map: MapLibreMap, gl: AnyGl): void { this.gas.onAdd(gl); }
  onRemove(_map: MapLibreMap, gl: AnyGl): void { this.gas.onRemove(gl); }
  prerender(gl: AnyGl, args: CustomRenderMethodInput): void { if (!this.disposed) this.gas.prerender(gl, args, this.alpha); }
  render(gl: AnyGl, args: CustomRenderMethodInput): void { if (!this.disposed) this.gas.render(gl, args, this.alpha); }

  /** Law IV teardown: idempotent; frees GL, CPU buffers and the frame callback. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const u of this.unregister.splice(0)) u();
    try {
      if (this.map.getLayer(TFR_COLUMN_LAYER_ID)) this.map.removeLayer(TFR_COLUMN_LAYER_ID);
    } catch (e) { this.lastError = `remove (map torn down first?): ${String(e)}`; }
    this.gas.dispose();
    this.result = EMPTY;
    this.pending = undefined;
    this.rows = [];
    setGauge("tfrColumns.columns", 0);
    setGauge("tfrColumns.groundNeeded", 0);
  }
}
