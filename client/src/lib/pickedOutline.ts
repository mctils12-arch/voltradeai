// The outline of a picked area. Drawn from the area's own source by its own
// fields, so it is whole across map tiles and needs no copy of the shape.

import type { LinePickFeature } from "./linePick";

const ID = "vt-picked-area";
export interface OutlineMap {
  addLayer(layer: unknown): unknown;
  getLayer(id: string): unknown;
  removeLayer(id: string): unknown;
}
/** the fields that tell this area from its neighbours: its short plain values */
export function areaFilter(p: Record<string, unknown> | null | undefined): unknown[] {
  const own = Object.entries(p ?? {}).filter(([, v]) => typeof v === "number" || typeof v === "boolean" || (typeof v === "string" && v.length < 200)).slice(0, 12);
  return ["all", ...own.map(([k, v]) => ["==", ["get", k], v])];
}
/** Draws it; the answer takes it away. */
export function outlinePicked(map: OutlineMap, f: LinePickFeature | undefined): () => void {
  const src = f as (LinePickFeature & { source?: string; sourceLayer?: string }) | undefined;
  const off = () => { if (map.getLayer(ID)) map.removeLayer(ID); };
  if (!src?.source) return off;
  off();
  try {
    map.addLayer({
      id: ID, type: "line", source: src.source, ...(src.sourceLayer ? { "source-layer": src.sourceLayer } : {}),
      filter: areaFilter(src.properties),
      paint: { "line-color": "#ffffff", "line-width": 3, "line-opacity": 0.95 },
    });
  } catch (err) { console.warn("[VT] picked area not outlined:", err); } // its source has just gone
  return () => { try { off(); } catch (err) { console.warn("[VT] outline already gone:", err); } };
}
