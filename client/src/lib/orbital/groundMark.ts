// THE GROUND SPOT: where a followed satellite is overhead right now.
//
// Owner, 2026-12-28: "I dont like the way the ground dot looks at weird angle".
// It was one 5 px dot lying flat on the ground: seen at a slant it turned into
// a sliver, and with the satellite drawn hundreds of kilometres above it
// nothing said that the two belong together. Now a target that always faces the
// reader, and a dashed line straight up to the satellite. It only marks the
// place: nothing about it moves the camera.

import type { CircleLayerSpecification, GeoJSONSource, Map as MapLibreMap } from "maplibre-gl";
import { ArcLayer } from "./arcLayer.js";
import { ARC_GAP } from "./orbitArc.js";
import { lonLatToMercator } from "./satBuffer.js";

export interface Overhead { lonDeg: number; latDeg: number; altKm: number }

const SOURCE = "sat-nadir";
const LINE_ID = "sat-nadir-line";
const AMBER = "#ffd166", DARK = "#0b1220";
/** faces the reader at any tilt, and keeps its size however far away the ground is */
const FACING = { "circle-pitch-alignment": "viewport", "circle-pitch-scale": "viewport" } as const;
export const GROUND_MARK_LAYERS: CircleLayerSpecification[] = [
  { id: "sat-nadir-shade", type: "circle", source: SOURCE, paint: { ...FACING, "circle-radius": 15, "circle-color": DARK, "circle-opacity": 0.45 } },
  { id: "sat-nadir-ring", type: "circle", source: SOURCE, paint: { ...FACING, "circle-radius": 11, "circle-opacity": 0, "circle-stroke-width": 2, "circle-stroke-color": AMBER } },
  { id: "sat-nadir-pt", type: "circle", source: SOURCE, paint: { ...FACING, "circle-radius": 4.5, "circle-color": AMBER, "circle-stroke-width": 1.5, "circle-stroke-color": DARK } },
];

export const DASHES = 14;
/** The dashed line from the ground straight up to the craft, as arcLayer points. It ends below the craft, clear of its picture. */
export function plumbLine(at: Overhead): Float32Array {
  const m = lonLatToMercator(at.lonDeg, at.latDeg), top = Math.max(0, at.altKm) * 1000, out: number[] = [];
  for (let i = 0; i < DASHES; i++) {
    out.push(m.x, m.y, (top * i) / DASHES, m.x, m.y, (top * (i + 0.6)) / DASHES, m.x, m.y, ARC_GAP);
  }
  return new Float32Array(out);
}

type MarkMap = Pick<MapLibreMap, "addSource" | "getSource" | "addLayer" | "getLayer" | "removeLayer" | "removeSource"> & { style?: unknown };

export class GroundMark {
  private line: ArcLayer | null = null;
  private shown = false;
  /** `under`: the first layer that has to stay in front of the mark; `registry`: re-added by the page after a lost graphics context */
  constructor(private readonly map: MarkMap, private readonly under: string, private readonly registry: Map<string, unknown>) {}

  /** Once per frame: the craft it stands under, or null for no mark. */
  show(at: Overhead | null): void {
    if (!at && !this.shown) return;
    this.shown = !!at;
    if (at && !this.map.getSource(SOURCE)) this.add();
    const point = at && { type: "Feature" as const, geometry: { type: "Point" as const, coordinates: [at.lonDeg, at.latDeg] }, properties: {} };
    (this.map.getSource(SOURCE) as GeoJSONSource | undefined)?.setData({ type: "FeatureCollection", features: point ? [point] : [] });
    const px = Math.round(2 * Math.min(3, (globalThis as { devicePixelRatio?: number }).devicePixelRatio || 1));
    this.line?.setArcs(at ? [{ pts: plumbLine(at), color: [1, 0.82, 0.4, 0.9], widthPx: px }] : null);
  }

  dispose(): void {
    this.shown = false;
    this.registry.delete(LINE_ID);
    if (this.map.style) { // leaving the page removes the map first
      for (const id of [LINE_ID, ...GROUND_MARK_LAYERS.map((l) => l.id)]) if (this.map.getLayer(id)) this.map.removeLayer(id);
      if (this.map.getSource(SOURCE)) this.map.removeSource(SOURCE);
    }
    this.line?.dispose();
    this.line = null;
  }

  private add(): void {
    const before = this.map.getLayer(this.under) ? this.under : undefined;
    this.map.addSource(SOURCE, { type: "geojson", data: { type: "FeatureCollection", features: [] } });
    for (const l of GROUND_MARK_LAYERS) this.map.addLayer(l, before);
    if (!this.line) this.line = new ArcLayer({ id: LINE_ID });
    if (!this.map.getLayer(LINE_ID)) this.map.addLayer(this.line, before);
    this.registry.set(LINE_ID, this.line);
  }
}
