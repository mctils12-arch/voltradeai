// Every airport by name on the plane page's map (Mike, 2026-12-28: "I just
// wanted to see all airports not have big banners"): a dot for each field, and
// the names as the map comes closer, the busiest first. Two files the build
// writes from the site's own list (script/planePage.ts): the large and medium
// airports at once, the small fields once the map is close enough to show them.
import type { GeoJSONSource, LayerSpecification, Map as MlMap } from "maplibre-gl";
import { tokenColor } from "@/lib/designTokens";
import { shortCode, type AirportRow } from "./airports";

const AIRPORTS = "planes-airports", FIELDS = "planes-fields", NEAR_FROM = 5;
type Expr = unknown[];
/** the zoom an airport is named from: the busiest at once, the large from 5, the rest from 7 (a filter sees whole zooms only) */
const near: Expr = [">=", ["zoom"], ["match", ["get", "size"], 2, 3, 1, 5, 7]];
/** private strips are named after the fields the public uses */
const PUBLIC_USE: Expr = ["==", ["get", "p"], 1];

export function airportLayers(): LayerSpecification[] {
  const blue = tokenColor("--accent-bright");
  const paint = { "text-color": blue, "text-halo-color": "rgba(3,7,13,0.95)", "text-halo-width": 1.3 };
  /** a dot for an airport: quiet from far out, ringed from close up */
  const dot = (r: [number, number, number], o: number) => ({
    "circle-radius": ["interpolate", ["linear"], ["zoom"], 2, r[0], 6, r[1], 10, r[2]], "circle-color": ["step", ["zoom"], blue, 7, "rgba(3,7,13,0.8)"],
    "circle-opacity": ["interpolate", ["linear"], ["zoom"], 2, o, 7, 1], "circle-stroke-color": blue, "circle-stroke-width": ["step", ["zoom"], 0, 7, 1.3],
  });
  const text = { "text-font": ["Open Sans Semibold"], "text-variable-anchor": ["top", "bottom", "left", "right"], "text-radial-offset": 0.5, "text-max-width": 9 };
  const named = (from: number): Expr => ["step", ["zoom"], ["get", "n"], from, ["concat", ["get", "n"], "\n", ["get", "c"]]];
  return [
    { id: `${FIELDS}-strips`, type: "symbol", source: FIELDS, minzoom: 10.5, filter: ["!", PUBLIC_USE], layout: { ...text, "text-field": named(0), "text-size": 11 }, paint },
    { id: `${FIELDS}-dot`, type: "circle", source: FIELDS, minzoom: 6, paint: dot([0.9, 1.1, 3], 0.6) },
    { id: `${AIRPORTS}-dot`, type: "circle", source: AIRPORTS, minzoom: 2, paint: dot([0.9, 1.7, 4], 0.75) },
    { id: `${FIELDS}-name`, type: "symbol", source: FIELDS, minzoom: 8, filter: PUBLIC_USE, layout: { ...text, "text-field": named(10.5), "text-size": 11 }, paint },
    { id: `${AIRPORTS}-name`, type: "symbol", source: AIRPORTS, minzoom: 3, filter: near,
      layout: { ...text, "text-field": named(9.5), "text-size": ["interpolate", ["linear"], ["zoom"], 3, 10, 9, 12.5], "symbol-sort-key": ["-", 2, ["get", "size"]] }, paint },
  ] as unknown as LayerSpecification[];
}

export const airportFeatures = (rows: readonly AirportRow[]) => ({
  type: "FeatureCollection" as const,
  features: rows.map(([code, n, la, lo, size, now]) => ({ type: "Feature" as const, properties: { c: shortCode(now ?? code), n, size }, geometry: { type: "Point" as const, coordinates: [lo, la] } })),
});

/** Puts them on the map, under the planes. Returns the undo. */
export function addAirportNames(map: MlMap): () => void {
  const empty = { type: "FeatureCollection" as const, features: [] };
  let gone = false, asked = false;
  for (const id of [AIRPORTS, FIELDS]) if (!map.getSource(id)) map.addSource(id, { type: "geojson", data: empty, maxzoom: 12, attribution: "Airports: OurAirports (public domain)" });
  const planes = ["aircraft-veclines", "aircraft-sym", "aircraft-sym-lo", "aircraft-3d"].find((id) => map.getLayer(id));
  for (const l of airportLayers()) if (!map.getLayer(l.id)) map.addLayer(l, planes);
  fetch("/planeapp/airports.json").then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json() as Promise<AirportRow[]>; })
    .then((rows) => { if (!gone) (map.getSource(AIRPORTS) as GeoJSONSource | undefined)?.setData(airportFeatures(rows)); })
    .catch((e) => console.warn("planes: the airport names didn't load", e));
  // the small ones are read and cut into tiles by the map's own worker, once
  const close = () => {
    if (asked || map.getZoom() < NEAR_FROM - 0.5) return;
    asked = true; map.off("moveend", close);
    (map.getSource(FIELDS) as GeoJSONSource | undefined)?.setData("/planeapp/fields.json");
  };
  map.on("moveend", close); close();
  return () => {
    gone = true; map.off("moveend", close);
    try { // the map itself may be gone already
      for (const l of airportLayers()) if (map.getLayer(l.id)) map.removeLayer(l.id);
      for (const id of [AIRPORTS, FIELDS]) if (map.getSource(id)) map.removeSource(id);
    } catch (e) { console.warn("planes: the airport names were already off the map", e); }
  };
}
