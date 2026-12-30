// THE GROUND SPOT: where a followed satellite is overhead right now.
//
// Owner, 2026-12-28: "I dont like the way the ground dot looks at weird angle".
// It was one 5 px dot lying flat on the ground: seen at a slant it turned into
// a sliver, and with the satellite drawn hundreds of kilometres above it
// nothing said that the two belong together. Now a target that always faces the
// reader, and a dashed line straight up to the satellite. It only marks the
// place: nothing about it moves the camera.

import type { Map as MapLibreMap } from "maplibre-gl";
import { ArcLayer } from "./arcLayer.js";
import { GroundDotLayer } from "./groundDotLayer.js";
import { ARC_GAP } from "./orbitArc.js";
import { lonLatToMercator } from "./satBuffer.js";

export interface Overhead { lonDeg: number; latDeg: number; altKm: number }

const LINE_ID = "sat-nadir-line", DOT_ID = "sat-nadir-pt";

export const DASHES = 14;
/** The dashed line from the ground straight up to the craft, as arcLayer points. It ends below the craft, clear of its picture. */
export function plumbLine(foot: { x: number; y: number; m: number }, altKm: number): Float32Array {
  const top = Math.max(foot.m, altKm * 1000) - foot.m, out: number[] = [];
  for (let i = 0; i < DASHES; i++) {
    out.push(foot.x, foot.y, foot.m + (top * i) / DASHES, foot.x, foot.y, foot.m + (top * (i + 0.6)) / DASHES, foot.x, foot.y, ARC_GAP);
  }
  return new Float32Array(out);
}

type MarkMap = Pick<MapLibreMap, "addLayer" | "getLayer" | "removeLayer" | "getCenter" | "getTerrain" | "queryTerrainElevation"> & { style?: unknown };

/** how often the 3D ground is asked for its height, and how softly the mark rides it: mountains pass under it at 7 km a second */
const ASK_MS = 200, EASE_MS = 250;

export class GroundMark {
  private line: ArcLayer | null = null;
  private dot: GroundDotLayer | null = null;
  private shown = false;
  private ground: { m: number; to: number; at: number; asked: number } | null = null;
  /** `under`: the first layer that has to stay in front of the mark; `registry`: re-added by the page after a lost graphics context */
  constructor(private readonly map: MarkMap, private readonly under: string, private readonly registry: Map<string, unknown>) {}

  /** Once per frame: the craft it stands under, or null for no mark. Dot and line are drawn from this very position, in this frame. */
  show(at: Overhead | null, now: number = performance.now()): void {
    if (!at && !this.shown) return;
    this.shown = !!at;
    if (!at) { this.ground = null; this.line?.setArcs(null); this.dot?.set(null); return; }
    if (!this.dot || !this.map.getLayer(DOT_ID)) this.add();
    const p = lonLatToMercator(at.lonDeg, at.latDeg);
    // on the flat map the world repeats: the copy the reader is looking at
    const x = p.x + Math.round((this.map.getCenter().lng + 180) / 360 - p.x);
    const foot = { x, y: p.y, m: this.groundUnder(at, now) };
    const px = Math.round(2 * Math.min(3, (globalThis as { devicePixelRatio?: number }).devicePixelRatio || 1));
    this.line?.setArcs([{ pts: plumbLine(foot, at.altKm), color: [1, 0.82, 0.4, 0.9], widthPx: px }]);
    this.dot?.set(foot);
  }

  dispose(): void {
    this.shown = false;
    this.ground = null;
    for (const [id, layer] of [[LINE_ID, this.line], [DOT_ID, this.dot]] as const) {
      this.registry.delete(id);
      if (this.map.style && this.map.getLayer(id)) this.map.removeLayer(id); // leaving the page removes the map first
      layer?.dispose();
    }
    this.line = null;
    this.dot = null;
  }

  /** metres the 3D ground is drawn at under the craft; 0 on the flat map and the plain globe */
  private groundUnder(at: Overhead, now: number): number {
    if (!this.map.getTerrain()) { this.ground = null; return 0; }
    const g = this.ground;
    if (!g || now - g.asked >= ASK_MS) {
      const h = this.map.queryTerrainElevation([at.lonDeg, at.latDeg]), to = h != null && Number.isFinite(h) ? h : g?.to ?? 0;
      if (!g) { this.ground = { m: to, to, at: now, asked: now }; return to; }
      g.to = to; g.asked = now;
    }
    g.m += (g.to - g.m) * (1 - Math.exp(-Math.max(0, now - g.at) / EASE_MS));
    g.at = now;
    return g.m;
  }

  private add(): void {
    const before = this.map.getLayer(this.under) ? this.under : undefined;
    this.dot ??= new GroundDotLayer(DOT_ID);
    this.line ??= new ArcLayer({ id: LINE_ID });
    for (const l of [this.dot, this.line]) { // the line over the dot
      if (!this.map.getLayer(l.id)) this.map.addLayer(l, before);
      this.registry.set(l.id, l);
    }
  }
}
