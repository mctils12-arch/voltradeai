// CONTROLLED AIRSPACE AT ITS PUBLISHED LIMITS — the drawn half (Map Master
// Prompt Part 19.5 step 5, the low-airspace family). See classAirspaceModel.ts
// for what is drawn and why; this file only takes the file the class airspace
// effect already fetched and draws it as see-through gas (lib/airGas).
//
// Law I: no map.on(...) here. A landed file is only stored (setDoc is a data
// tick: it sets a target); RENDER builds the world-space geometry once per
// stored file, never on a camera event, and the fade-in is a lerp read per
// frame.
// Law IV: maxFeatures and vramBudget are declared in the model (shelves are
// capped and rings thinned to MAX_TOTAL_CORNERS); dispose() unregisters the
// frame callback, deletes every GL object and leaves the live registry. The
// layer does no network read of its own.
// Law V: the class airspace row carries the shelf counts, the FAA data date
// and what was left out, and why.
//
// SHEET ENVELOPE (open_questions e5a, 2026-12-29): the transition areas' gas
// fades out above CLASS_AIRSPACE_SHEET_LOD's camera height, where the height it
// shows is under a pixel and the surface outlines (MapLibre line layers) already
// say where they are. The target is read per frame from the camera (the LOD
// director's math), never on a camera event; B/C/D shelves are never touched.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { volumeLodTarget } from "../volume/volumeRenderer.ts";
import { GasMesh } from "../airGas/gasRenderer.ts";
import {
  columnsOf, gasShelvesOf, GAS_KINDS, maxFeatures, pickColumn, vramBudget,
  CLASS_AIRSPACE_LAYER_ID, CLASS_AIRSPACE_SHEET_LOD, type CaColumn, type CaColumnsResult, type CaDoc,
} from "./classAirspaceModel.ts";

export { maxFeatures, vramBudget };

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

/** ms a frame for making the shapes of a landed file */
const BUILD_MS = 6;
const FADE_HALF_LIFE_MS = 160;
const EMPTY: CaColumnsResult = { columns: [], skipped: 0, capped: 0, corners: 0, thinnedForBudget: false, byClass: { B: 0, C: 0, D: 0, E: 0 }, openSurface: 0, sheets: 0, sheetCorners: 0, sheetsThinned: false };

export class ClassAirspaceLayer implements CustomLayerInterface {
  readonly id = CLASS_AIRSPACE_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly unregister: Array<() => void> = [];
  readonly gas: GasMesh;
  /** a file that landed and waits for RENDER; undefined = nothing new */
  private pending: CaDoc | null | undefined = undefined;
  private result: CaColumnsResult = EMPTY;
  private alpha = 0;
  private working = false;
  /** the sheets' own fade: the layer's fade-in times the envelope target, lerped per frame */
  private sheetAlpha = 0;
  private disposed = false;
  private readonly onResult: ((r: CaColumnsResult) => void) | null;
  lastError: string | null = null;
  /** render failures (shader/GL), visible to tests, the harness and the perf HUD */
  get renderErrors(): number { return this.gas.renderErrors; }

  constructor(opts: {
    map: MapLibreMap; loop?: FrameLoop;
    /** told after every rebuild (the class airspace row re-reads its counts) */
    onResult?: (r: CaColumnsResult) => void;
  }) {
    this.map = opts.map;
    this.loop = opts.loop ?? frameCore();
    this.onResult = opts.onResult ?? null;
    this.gas = new GasMesh("ClassAirspaceLayer", this.map, GAS_KINDS);
    this.unregister.push(
      this.loop.register((dt) => this.renderTick(dt), PRIORITY.RENDER, { label: "classAirspace.render" }),
      registerLayer({ id: CLASS_AIRSPACE_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  /** Store the file; its columns are raised on the next RENDER. */
  setDoc(doc: CaDoc | null): void {
    if (this.disposed) return;
    this.pending = doc;
  }

  getResult(): CaColumnsResult { return this.result; }
  getColumns(): readonly CaColumn[] { return this.result.columns; }
  getAlpha(): number { return this.alpha; }
  /** the sheets' drawn opacity (0 above the envelope: not drawn at all) */
  getSheetAlpha(): number { return this.sheetAlpha; }

  private renderTick(dt: number): void {
    if (this.disposed) return;
    let repaint = false;
    if (this.pending !== undefined) {
      this.result = columnsOf(this.pending);
      this.pending = undefined;
      this.gas.setShelves(gasShelvesOf(this.result.columns));
      setGauge("classAirspace.columns", this.result.columns.length);
      setGauge("classAirspace.corners", this.result.corners);
      setGauge("classAirspace.sheets", this.result.sheets);
      setGauge("classAirspace.sheetCorners", this.result.sheetCorners);
      if (this.onResult) {
        try { this.onResult(this.result); } catch (e) { this.lastError = `onResult: ${String(e)}`; }
      }
      repaint = true;
    }
    // the shapes are made a slice a frame, and only then fade in
    const working = this.working; this.working = !this.gas.step(BUILD_MS);
    if (working && !this.working) repaint = true;
    if (!this.working && Math.abs(this.alpha - 1) > 0.004) {
      this.alpha = lerpTowards(this.alpha, 1, FADE_HALF_LIFE_MS, dt);
      repaint = true;
    }
    if (this.result.sheets > 0) {
      const sheetTarget = this.alpha * volumeLodTarget(this.map, CLASS_AIRSPACE_SHEET_LOD).target;
      if (Math.abs(this.sheetAlpha - sheetTarget) > 0.004) {
        this.sheetAlpha = lerpTowards(this.sheetAlpha, sheetTarget, FADE_HALF_LIFE_MS, dt);
        repaint = true;
      } else if (sheetTarget === 0 && this.sheetAlpha !== 0) {
        this.sheetAlpha = 0;
        repaint = true;
      }
    } else this.sheetAlpha = 0;
    if (repaint) {
      try { this.map.triggerRepaint(); } catch (e) { this.lastError = `repaint: ${String(e)}`; }
    }
  }

  /** CPU pick against the projection the last frame drew with; null while fading in. */
  pickAt(x: number, y: number): CaColumn | null {
    const project = this.gas.projector();
    // a sheet faded out by its envelope is not there to tap
    const cols = this.sheetAlpha < 0.05 ? this.result.columns.filter((c) => !c.sheet) : this.result.columns;
    if (!project || cols.length === 0 || this.alpha < 0.05) return null;
    const k = pickColumn(cols, project, x, y);
    return k >= 0 ? cols[k] : null;
  }

  /** CSS px of a place at a height as the last frame drew it */
  screenPoint(lon: number, lat: number, altM: number): { x: number; y: number } | null { return this.gas.projector()?.(lon, lat, altM) ?? null; }
  /** CSS px of column k's outer ring centre at height `altM` as the last frame drew it (harness taps here). */
  screenPointAt(k: number, altM: number): { x: number; y: number } | null {
    const ring = this.result.columns[k]?.rings[0];
    if (!ring || ring.length < 2) return null;
    let lon = 0, lat = 0;
    const n = ring.length - 1;
    for (let i = 0; i < n; i++) { lon += ring[i][0]; lat += ring[i][1]; }
    return this.screenPoint(lon / n, lat / n, altM);
  }

  // ── CustomLayerInterface ──────────────────────────────────────────────────
  onAdd(_map: MapLibreMap, gl: AnyGl): void { this.gas.onAdd(gl); }
  onRemove(_map: MapLibreMap, gl: AnyGl): void { this.gas.onRemove(gl); }
  prerender(gl: AnyGl, args: CustomRenderMethodInput): void {
    // the transition areas' share of the layer's own opacity, in 64 steps: the see-through picture is remade for each
    if (!this.disposed) this.gas.prerender(gl, args, this.alpha, this.alpha > 0 ? Math.round((this.sheetAlpha / this.alpha) * 64) / 64 : 0);
  }
  render(gl: AnyGl, args: CustomRenderMethodInput): void { if (!this.disposed) this.gas.render(gl, args, this.alpha); }

  /** Law IV teardown: idempotent; frees GL, CPU buffers and the frame callback. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const u of this.unregister.splice(0)) u();
    try {
      if (this.map.getLayer(CLASS_AIRSPACE_LAYER_ID)) this.map.removeLayer(CLASS_AIRSPACE_LAYER_ID);
    } catch (e) { this.lastError = `remove (map torn down first?): ${String(e)}`; }
    this.gas.dispose();
    this.sheetAlpha = 0;
    this.result = EMPTY;
    this.pending = undefined;
    setGauge("classAirspace.columns", 0);
    setGauge("classAirspace.corners", 0);
    setGauge("classAirspace.sheets", 0);
    setGauge("classAirspace.sheetCorners", 0);
  }
}
