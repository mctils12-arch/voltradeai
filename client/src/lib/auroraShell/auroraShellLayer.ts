// AURORA ON THE IONOSPHERE SHELL — the drawn half (Map Master Prompt Part
// 19.4). See auroraShellModel.ts for what the shell means; this file only
// takes the spaceweather payload the layer's effect already polls and draws it.
//
// Law I: no map.on(...) here. A landed payload is only stored (setPayload is a
// data tick: it sets a target); RENDER rebuilds the world-space geometry once
// per stored payload, never on a camera event, and the LOD fade is a lerp read
// per frame. The shell is transformed by the camera each frame through the
// shared volume renderer (lib/volume/volumeRenderer.ts), the same mesh the GPS
// cloud draws with.
// Law IV: maxFeatures and vramBudget are declared in the model; dispose()
// unregisters the frame callbacks, deletes every GL object and leaves the
// live registry. The layer does no network read of its own.
// Law V: the effect's status row carries the forecast's own valid time and the
// observed Kp; this layer reports what it drew and whether the LOD hid it.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { VolumeMesh, VOLUME_STRIDE, volumeLodTarget } from "../volume/volumeRenderer.ts";
import {
  auroraCellsOf, buildShellGeometry, maxFeatures, pickCell, vramBudget, SHELL_STRIDE,
  AURORA_CEIL_M, AURORA_LAYER_ID, AURORA_LOD, type AuroraCell,
} from "./auroraShellModel.ts";

export { maxFeatures, vramBudget };

// the shell buffer is the shared volume renderer's vertex layout
if (SHELL_STRIDE !== VOLUME_STRIDE) throw new Error("auroraShell: SHELL_STRIDE must equal VOLUME_STRIDE");

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;

const FADE_HALF_LIFE_MS = 120;

export class AuroraShellLayer implements CustomLayerInterface {
  readonly id = AURORA_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly unregister: Array<() => void> = [];
  private readonly mesh: VolumeMesh;
  /** a payload that landed and waits for RENDER; undefined = nothing new */
  private pending: unknown = undefined;
  private cells: AuroraCell[] = [];
  private total = 0;
  private capped = false;
  private alpha = 0;
  private alphaTarget = 1;
  private camKm: number | null = null;
  private disposed = false;
  private hidden: boolean | null = null;
  private readonly onHiddenChange: (hidden: boolean) => void;
  lastError: string | null = null;
  /** render failures (shader/GL), visible to tests, the harness and the perf HUD */
  get renderErrors(): number { return this.mesh.renderErrors; }

  /** onHiddenChange fires from the frame loop (never a map event) when the
   *  camera crosses the LOD envelope's floor, so the layer row can say the
   *  shell is hidden rather than drop it silently. */
  constructor(opts: { map: MapLibreMap; loop?: FrameLoop; onHiddenChange?: (hidden: boolean) => void }) {
    this.map = opts.map;
    this.onHiddenChange = opts.onHiddenChange ?? (() => {});
    this.loop = opts.loop ?? frameCore();
    this.mesh = new VolumeMesh("AuroraShellLayer", this.map);
    this.unregister.push(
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

  private renderTick(dt: number): void {
    if (this.disposed) return;
    let repaint = false;
    if (this.pending !== undefined) {
      const r = auroraCellsOf(this.pending);
      this.cells = r.cells;
      this.total = r.total;
      this.capped = r.capped;
      const g = buildShellGeometry(this.cells);
      this.mesh.setGeometry(g.verts, g.indices);
      this.pending = undefined;
      setGauge("auroraShell.cells", this.cells.length);
      repaint = true;
    }
    const lod = volumeLodTarget(this.map, AURORA_LOD);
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
    }
    if (repaint) {
      try { this.map.triggerRepaint(); } catch (e) { this.lastError = `repaint: ${String(e)}`; }
    }
  }

  /** CPU pick against the projection the last frame drew with; null while faded out. */
  pickAt(x: number, y: number): AuroraCell | null {
    const project = this.mesh.projector();
    if (!project || this.cells.length === 0 || this.alpha < 0.05) return null;
    const k = pickCell(this.cells, project, x, y);
    return k >= 0 ? this.cells[k] : null;
  }

  /** CSS px of cell k's top-face centre as the last frame drew it (harness taps here). */
  cellScreenPoint(k: number): { x: number; y: number } | null {
    const c = this.cells[k];
    if (!c) return null;
    return this.mesh.screenPoint(c.west + c.deg / 2, Math.min(85, c.south + c.deg / 2), AURORA_CEIL_M);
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
      if (this.map.getLayer(AURORA_LAYER_ID)) this.map.removeLayer(AURORA_LAYER_ID);
    } catch (e) { this.lastError = `remove (map torn down first?): ${String(e)}`; }
    this.mesh.dispose();
    this.cells = [];
    this.pending = undefined;
    setGauge("auroraShell.cells", 0);
  }
}
