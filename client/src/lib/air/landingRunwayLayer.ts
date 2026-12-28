// THE LANDING RUNWAY, LIT ON THE MAP (2026-12-28, human request: "at least at clt have the plane
// shown what runway it landed on"): while the card of a plane that is landing or taxiing in is open,
// its runway is drawn as a bright line with a soft edge, over the FAA airport diagram when that can
// be placed (airportDiagram.ts). Built like procedureLayer.ts: native MapLibre layers, no map
// events, opacity as targets that MapLibre eases, a cheap frame-loop check that puts the layers
// back after a basemap change, and dispose() that removes everything and frees the picture.
// Law IV: one line and at most one 1400 px picture.

import type { FrameLoop } from "../../render/frameCore.js";
import { PRIORITY } from "../../render/frameCore.js";
import type { ProcMapLike } from "./procedureLayer.js";

export const maxFeatures = 1;
export const vramBudget = 9; // MB: one 1400 px picture and one line
export const RUNWAY_FADE_MS = 400;
export const DIAGRAM_OPACITY = 0.62;
export const SRC_RUNWAY = "vt-landing-runway";
export const LYR_GLOW = "vt-landing-runway-glow";
export const LYR_CORE = "vt-landing-runway-core";
export const SRC_DIAGRAM = "vt-landing-diagram";
export const LYR_DIAGRAM = "vt-landing-diagram";
const CHECK_EVERY_FRAMES = 30;
const LAYERS = [LYR_CORE, LYR_GLOW, LYR_DIAGRAM];

export type RunwayLine = [[number, number], [number, number]]; // [lon, lat] of both ends
export interface DiagramPicture { canvas: { width: number; height: number }; corners: Array<[number, number]> }

export class LandingRunwayLayer {
  private line: RunwayLine | null = null;
  private pic: DiagramPicture | null = null;
  private gone = false;
  private frames = 0;
  private off: (() => void) | null = null;

  constructor(private readonly map: ProcMapLike, private readonly o: { loop?: FrameLoop | null; color?: (token: string) => string; onError?: (where: string, e: unknown) => void } = {}) {
    if (o.loop) this.off = o.loop.register(() => { if (++this.frames % CHECK_EVERY_FRAMES === 0) this.ensure(); }, PRIORITY.STREAM, { label: "landing-runway" });
  }

  setRunway(line: RunwayLine | null): void {
    if (this.gone) return;
    this.line = line;
    this.ensure();
    this.safe("data", () => (this.map.getSource(SRC_RUNWAY) as { setData?: (d: unknown) => void } | undefined)?.setData?.(this.data()));
    this.targets();
  }
  /** the picture must be drawn already; the caller frees it after dispose() */
  setDiagram(pic: DiagramPicture | null): void {
    if (this.gone) return;
    this.safe("diagram", () => { if (this.map.getLayer(LYR_DIAGRAM)) this.map.removeLayer(LYR_DIAGRAM); if (this.map.getSource(SRC_DIAGRAM)) this.map.removeSource(SRC_DIAGRAM); });
    this.pic = pic;
    this.ensure();
    this.targets();
  }
  dispose(): void {
    if (this.gone) return;
    this.gone = true;
    this.off?.(); this.off = null;
    for (const id of LAYERS) this.safe("remove", () => { if (this.map.getLayer(id)) this.map.removeLayer(id); });
    for (const id of [SRC_RUNWAY, SRC_DIAGRAM]) this.safe("remove", () => { if (this.map.getSource(id)) this.map.removeSource(id); });
    this.line = null; this.pic = null;
  }

  private data() { return { type: "FeatureCollection", features: this.line ? [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: this.line } }] : [] }; }
  private safe(where: string, fn: () => void) { try { fn(); } catch (e: unknown) { this.o.onError?.(where, e); } }
  private targets() {
    const paint = (id: string, prop: string, v: number) => this.safe("paint", () => { if (this.map.getLayer(id)) this.map.setPaintProperty(id, prop, v); });
    paint(LYR_CORE, "line-opacity", this.line ? 0.95 : 0);
    paint(LYR_GLOW, "line-opacity", this.line ? 0.45 : 0);
    paint(LYR_DIAGRAM, "raster-opacity", this.line && this.pic ? DIAGRAM_OPACITY : 0);
  }
  private ensure(): void {
    if (this.gone) return;
    const m = this.map;
    if (m.getLayer(LYR_CORE) && m.getLayer(LYR_GLOW) && (!this.pic || m.getLayer(LYR_DIAGRAM))) return;
    this.safe("ensure", () => {
      const accent = this.o.color ? this.o.color("--accent") : "white";
      const fade = { duration: RUNWAY_FADE_MS, delay: 0 };
      // a runway is about 45 m wide: the line keeps that width close up and stays visible from far
      const width = (near: number, far: number) => ["interpolate", ["exponential", 2], ["zoom"], 9, far, 13, far * 1.4, 18, near];
      if (!m.getSource(SRC_RUNWAY)) m.addSource(SRC_RUNWAY, { type: "geojson", data: this.data() });
      if (!m.getLayer(LYR_GLOW)) m.addLayer({ id: LYR_GLOW, type: "line", source: SRC_RUNWAY, layout: { "line-cap": "round" }, paint: { "line-color": accent, "line-width": width(150, 12), "line-blur": width(60, 8), "line-opacity": 0, "line-opacity-transition": fade } });
      if (!m.getLayer(LYR_CORE)) m.addLayer({ id: LYR_CORE, type: "line", source: SRC_RUNWAY, layout: { "line-cap": "butt" }, paint: { "line-color": accent, "line-width": width(92, 4), "line-opacity": 0, "line-opacity-transition": fade } });
      if (this.pic && !m.getLayer(LYR_DIAGRAM)) {
        if (!m.getSource(SRC_DIAGRAM)) m.addSource(SRC_DIAGRAM, { type: "canvas", canvas: this.pic.canvas, coordinates: this.pic.corners, animate: false });
        m.addLayer({ id: LYR_DIAGRAM, type: "raster", source: SRC_DIAGRAM, paint: { "raster-opacity": 0, "raster-opacity-transition": fade, "raster-fade-duration": 0 } }, LYR_GLOW);
      }
      this.targets();
    });
  }
}
