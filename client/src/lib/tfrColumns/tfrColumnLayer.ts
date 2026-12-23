// FLIGHT RESTRICTIONS AT THEIR PUBLISHED LIMITS — the drawn half (Map Master
// Prompt Part 19.5 step 5, the low-airspace family). See tfrColumnModel.ts
// for what is drawn and why; this file only takes the rows the flight
// restrictions effect already parsed and draws them through the shared
// volume renderer.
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

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { VolumeMesh, VOLUME_STRIDE } from "../volume/volumeRenderer.ts";
import type { FlightRestriction } from "../air/flightRestrictions.ts";
import {
  buildColumnGeometry, columnsOf, maxFeatures, pickColumn, vramBudget,
  TFR_COLUMN_LAYER_ID, TFR_COLUMN_STRIDE, type TfrColumn, type TfrColumnsResult,
} from "./tfrColumnModel.ts";

export { maxFeatures, vramBudget };

// the column buffer is the shared volume renderer's vertex layout
if (TFR_COLUMN_STRIDE !== VOLUME_STRIDE) throw new Error("tfrColumns: TFR_COLUMN_STRIDE must equal VOLUME_STRIDE");

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

const FADE_HALF_LIFE_MS = 120;
const EMPTY: TfrColumnsResult = { columns: [], flatAreas: 0, unpairedRows: 0, feedRows: 0, aboveGround: 0, capped: 0 };

export class TfrColumnLayer implements CustomLayerInterface {
  readonly id = TFR_COLUMN_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly unregister: Array<() => void> = [];
  private readonly mesh: VolumeMesh;
  /** rows that landed and wait for RENDER; undefined = nothing new */
  private pending: readonly FlightRestriction[] | undefined = undefined;
  private result: TfrColumnsResult = EMPTY;
  private alpha = 0;
  private disposed = false;
  lastError: string | null = null;
  /** render failures (shader/GL), visible to tests, the harness and the perf HUD */
  get renderErrors(): number { return this.mesh.renderErrors; }

  constructor(opts: { map: MapLibreMap; loop?: FrameLoop }) {
    this.map = opts.map;
    this.loop = opts.loop ?? frameCore();
    this.mesh = new VolumeMesh("TfrColumnLayer", this.map);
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

  getResult(): TfrColumnsResult { return this.result; }
  getColumns(): readonly TfrColumn[] { return this.result.columns; }
  getAlpha(): number { return this.alpha; }

  private renderTick(dt: number): void {
    if (this.disposed) return;
    let repaint = false;
    if (this.pending !== undefined) {
      this.result = columnsOf(this.pending);
      const g = buildColumnGeometry(this.result.columns);
      this.mesh.setGeometry(g.verts, g.indices);
      this.pending = undefined;
      setGauge("tfrColumns.columns", this.result.columns.length);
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

  /** CPU pick against the projection the last frame drew with; null while fading in. */
  pickAt(x: number, y: number): TfrColumn | null {
    const project = this.mesh.projector();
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
    return this.mesh.screenPoint(lon / n, lat / n, altM);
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
      if (this.map.getLayer(TFR_COLUMN_LAYER_ID)) this.map.removeLayer(TFR_COLUMN_LAYER_ID);
    } catch (e) { this.lastError = `remove (map torn down first?): ${String(e)}`; }
    this.mesh.dispose();
    this.result = EMPTY;
    this.pending = undefined;
    setGauge("tfrColumns.columns", 0);
  }
}
