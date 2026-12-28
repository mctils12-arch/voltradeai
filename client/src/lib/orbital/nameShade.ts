// NO PLACE NAME SHOWS THROUGH A SATELLITE: while one is locked and drawn large,
// the names on the ground behind it make way.
//
// The satellite is solid, but its solar wings have real gaps, and a white name
// read in pieces through them made the whole craft look see-through (seen on
// the space station over Argentina, 2026-12-28). The map already keeps names
// clear of each other. An unseen marker as large as the drawn craft, on top of
// the name layers, joins that: names under it fade out and come back by the
// map's own rules, and nothing is measured or drawn here.

import type { GeoJSONSource, Map as MapLibreMap, SymbolLayerSpecification } from "maplibre-gl";

export const SHADE_ID = "sat-name-shade";
/** the marker picture's side, px; it is empty, only its size counts */
const SIDE = 64;
/** a craft reaches this much of its half size across the names, the corners of its box are empty sky */
const FILL = 0.8;
/** a craft crosses about 2 px of its own size between two moves */
const EVERY_MS = 250;

export const SHADE_LAYER: SymbolLayerSpecification = {
  id: SHADE_ID, type: "symbol", source: SHADE_ID,
  layout: {
    "icon-image": SHADE_ID, "icon-size": ["get", "size"], "icon-allow-overlap": true, "icon-ignore-placement": false, "icon-padding": 0,
    "icon-pitch-alignment": "viewport", "icon-rotation-alignment": "viewport",
  },
  paint: { "icon-opacity": 0 },
};

type ShadeMap = Pick<MapLibreMap, "addSource" | "getSource" | "addLayer" | "getLayer" | "moveLayer" | "getLayersOrder" | "removeLayer" | "removeSource" | "addImage" | "hasImage" | "removeImage" | "unproject"> & {
  style?: unknown; transform: { centerPoint: { x: number; y: number } };
};

export class NameShade {
  private shown = false;
  private movedAt = -Infinity;
  constructor(private readonly map: ShadeMap) {}

  /** Once per frame: half the drawn size of the locked craft, px (it stands in the middle of the view), or null. */
  show(radiusPx: number | null, now: number): void {
    const on = radiusPx != null && radiusPx > 0;
    if (on ? now - this.movedAt < EVERY_MS : !this.shown) return;
    this.movedAt = on ? now : -Infinity;
    this.shown = on;
    if (on) this.ready();
    const at = on ? this.map.unproject(this.map.transform.centerPoint as never) : null;
    const spot = at && radiusPx != null && Number.isFinite(at.lng) && Number.isFinite(at.lat)
      ? [{ type: "Feature" as const, geometry: { type: "Point" as const, coordinates: [at.lng, at.lat] }, properties: { size: (2 * radiusPx * FILL) / SIDE } }] : [];
    (this.map.getSource(SHADE_ID) as GeoJSONSource | undefined)?.setData({ type: "FeatureCollection", features: spot });
  }

  dispose(): void {
    this.shown = false;
    if (!this.map.style) return; // leaving the page removes the map first
    if (this.map.getLayer(SHADE_ID)) this.map.removeLayer(SHADE_ID);
    if (this.map.getSource(SHADE_ID)) this.map.removeSource(SHADE_ID);
    if (this.map.hasImage(SHADE_ID)) this.map.removeImage(SHADE_ID);
  }

  /** The map gives room from the top layer down, so the marker has to stay above the names, also those switched on later. */
  private ready(): void {
    if (!this.map.hasImage(SHADE_ID)) this.map.addImage(SHADE_ID, { width: SIDE, height: SIDE, data: new Uint8Array(SIDE * SIDE * 4) });
    if (!this.map.getSource(SHADE_ID)) this.map.addSource(SHADE_ID, { type: "geojson", data: { type: "FeatureCollection", features: [] } });
    if (!this.map.getLayer(SHADE_ID)) this.map.addLayer(SHADE_LAYER);
    else if (this.map.getLayersOrder().at(-1) !== SHADE_ID) this.map.moveLayer(SHADE_ID);
  }
}
