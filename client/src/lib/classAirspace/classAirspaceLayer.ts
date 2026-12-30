// CONTROLLED AIRSPACE AT ITS PUBLISHED LIMITS — the drawn half (Map Master
// Prompt Part 19.5 step 5, the low-airspace family). See classAirspaceModel.ts
// for what is drawn and why; this file only takes the file the class airspace
// effect already fetched and draws it through the shared volume renderer.
//
// Law I: no map.on(...) here. A landed file is only stored (setDoc is a data
// tick: it sets a target); RENDER builds the world-space geometry once per
// stored file, never on a camera event, and the fade-in is a lerp read per
// frame.
// Law IV: maxFeatures and vramBudget are declared in the model (shelves are
// capped and walls thinned to MAX_TOTAL_CORNERS); dispose() unregisters the
// frame callback, deletes every GL object and leaves the live registry. The
// layer does no network read of its own.
// Law V: the class airspace row carries the shelf counts, the FAA data date
// and what was left out, and why.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { VolumeMesh, VOLUME_STRIDE } from "../volume/volumeRenderer.ts";
import {
  buildColumnGeometry, columnsOf, maxFeatures, pickColumn, vramBudget,
  CLASS_AIRSPACE_LAYER_ID, CLASS_AIRSPACE_STRIDE, type CaColumn, type CaColumnsResult, type CaDoc,
} from "./classAirspaceModel.ts";

export { maxFeatures, vramBudget };

// the column buffer is the shared volume renderer's vertex layout
if (CLASS_AIRSPACE_STRIDE !== VOLUME_STRIDE) throw new Error("classAirspace: CLASS_AIRSPACE_STRIDE must equal VOLUME_STRIDE");

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

const FADE_HALF_LIFE_MS = 160;
const EMPTY: CaColumnsResult = { columns: [], skipped: 0, capped: 0, corners: 0, thinnedForBudget: false, byClass: { B: 0, C: 0, D: 0, E: 0 }, outlinedOnly: 0, sheets: 0, sheetCorners: 0, sheetsThinned: false };

export class ClassAirspaceLayer implements CustomLayerInterface {
  readonly id = CLASS_AIRSPACE_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly unregister: Array<() => void> = [];
  private readonly mesh: VolumeMesh;
  /** a file that landed and waits for RENDER; undefined = nothing new */
  private pending: CaColumnsResult | (() => CaColumnsResult) | undefined = undefined;
  private result: CaColumnsResult = EMPTY;
  private alpha = 0;
  private disposed = false;
  private readonly onResult: ((r: CaColumnsResult) => void) | null;
  lastError: string | null = null;
  /** render failures (shader/GL), visible to tests, the harness and the perf HUD */
  get renderErrors(): number { return this.mesh.renderErrors; }

  constructor(opts: {
    map: MapLibreMap; loop?: FrameLoop;
    /** told after every rebuild (the class airspace row re-reads its counts) */
    onResult?: (r: CaColumnsResult) => void;
  }) {
    this.map = opts.map;
    this.loop = opts.loop ?? frameCore();
    this.onResult = opts.onResult ?? null;
    this.mesh = new VolumeMesh("ClassAirspaceLayer", this.map);
    this.unregister.push(
      this.loop.register((dt) => this.renderTick(dt), PRIORITY.RENDER, { label: "classAirspace.render" }),
      registerLayer({ id: CLASS_AIRSPACE_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  /** Store the file; its columns are raised on the next RENDER. `ready`: columnsOf(doc), if the caller has it already
   *  (then the file itself isn't held here). */
  setDoc(doc: CaDoc | null, ready?: CaColumnsResult): void {
    if (this.disposed) return;
    this.pending = ready ?? (() => columnsOf(doc));
  }

  getResult(): CaColumnsResult { return this.result; }
  getColumns(): readonly CaColumn[] { return this.result.columns; }
  getAlpha(): number { return this.alpha; }

  private renderTick(dt: number): void {
    if (this.disposed) return;
    let repaint = false;
    if (this.pending !== undefined) {
      this.result = typeof this.pending === "function" ? this.pending() : this.pending;
      this.pending = undefined;
      const g = buildColumnGeometry(this.result.columns);
      const { columns } = this.result;
      this.mesh.setGeometry(g.verts, g.indices, () => buildColumnGeometry(columns)); // 30 MB, on the chip from the first frame on
      setGauge("classAirspace.columns", this.result.columns.length);
      setGauge("classAirspace.corners", this.result.corners);
      setGauge("classAirspace.sheets", this.result.sheets);
      setGauge("classAirspace.sheetCorners", this.result.sheetCorners);
      if (this.onResult) {
        try { this.onResult(this.result); } catch (e) { this.lastError = `onResult: ${String(e)}`; }
      }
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
  pickAt(x: number, y: number): CaColumn | null {
    const project = this.mesh.projector();
    const cols = this.result.columns;
    if (!project || cols.length === 0 || this.alpha < 0.05) return null;
    const k = pickColumn(cols, project, x, y);
    return k >= 0 ? cols[k] : null;
  }

  /** CSS px of column k's outer ring centre at height `altM` as the last frame drew it (harness taps here). */
  screenPointAt(k: number, altM: number): { x: number; y: number } | null {
    const ring = this.result.columns[k]?.rings[0];
    if (!ring || ring.length < 4) return null;
    let lon = 0, lat = 0;
    const n = ring.length / 2 - 1;
    for (let i = 0; i < n; i++) { lon += ring[i * 2]; lat += ring[i * 2 + 1]; }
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
      if (this.map.getLayer(CLASS_AIRSPACE_LAYER_ID)) this.map.removeLayer(CLASS_AIRSPACE_LAYER_ID);
    } catch (e) { this.lastError = `remove (map torn down first?): ${String(e)}`; }
    this.mesh.dispose();
    this.result = EMPTY;
    this.pending = undefined;
    setGauge("classAirspace.columns", 0);
    setGauge("classAirspace.corners", 0);
    setGauge("classAirspace.sheets", 0);
    setGauge("classAirspace.sheetCorners", 0);
  }
}
