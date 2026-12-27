// What the website's map shows around the planes: place names, state lines, roads
// and airports. Same sources and looks as there; one button turns them all off.
import maplibregl, { type LayerSpecification, type Map as MlMap } from "maplibre-gl";
import { Protocol } from "pmtiles";
import { tokenColor } from "@/lib/designTokens";
import { PLACES_WATER_FILE, waterLabelFilter, type PlacesWaterData } from "@/lib/placesWater";
import { ROAD_LAYER_ID, ROAD_CASING_LAYER_ID, ROAD_LABEL_LAYER_ID, ROAD_SOURCE_ID, ROAD_TILES, roadLayerDefs } from "@/lib/roads";
import { tilePath } from "@/lib/tilePath";

export const GLYPHS = "https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf";
export const LABEL_FONT = ["Open Sans Semibold"];
const HALO = "rgba(3,7,13,0.95)";
type Expr = unknown[];
const shown: Expr = ["<=", ["to-number", ["get", "r"], 9], ["zoom"]];
const kind = (...k: string[]): Expr => ["match", ["get", "kind"], k, true, false];
/** small river islands wait two zooms longer than towns, and islands that are no more are left out */
const standing: Expr = ["any", kind("city"), ["all", ["<=", ["+", 2, ["to-number", ["get", "r"], 9]], ["zoom"]], ["!", ["in", "(historical)", ["to-string", ["get", "name"]]]]]];
const text = (color: string) => ({ "text-color": color, "text-halo-color": HALO, "text-halo-width": 1.3 });
const place = { source: "places", "source-layer": "places" };
const name = {
  "text-field": ["get", "name"], "text-font": LABEL_FONT, "text-max-width": 8, "text-offset": [0, 0.6],
  "text-size": ["interpolate", ["linear"], ["zoom"], 2, ["match", ["get", "kind"], "country", 13, "water", 11, 9], 8, ["match", ["get", "kind"], "country", 16, "water", 13, 12]],
};
const AIRPORTS = "airports";

/** bottom to top */
export function detailLayers(water: PlacesWaterData | null = null): LayerSpecification[] {
  const roads = roadLayerDefs().filter((d) => [ROAD_CASING_LAYER_ID, ROAD_LAYER_ID, ROAD_LABEL_LAYER_ID].includes(String(d.id)));
  return [
    { id: "states", type: "line", source: "states", minzoom: 2, paint: { "line-color": "rgba(179,194,216,0.38)", "line-width": ["interpolate", ["linear"], ["zoom"], 3, 0.5, 8, 1.1], "line-opacity": ["interpolate", ["linear"], ["zoom"], 2, 0, 3, 0.55, 4, 1] } },
    ...roads.filter((d) => d.type === "line"),
    { id: "places-dot", type: "circle", ...place, filter: ["all", shown, kind("city")], paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 3, 1.2, 10, 3], "circle-color": "rgba(226,232,240,0.9)", "circle-stroke-color": "rgba(8,12,20,0.9)", "circle-stroke-width": 0.6 } },
    // the map gives the first claim to a spot to the topmost layer: airports and countries before towns and roads
    ...roads.filter((d) => d.type === "symbol"),
    { id: "places-water", type: "symbol", ...place, layout: { ...name, "text-offset": [0, 0] }, filter: waterLabelFilter(shown, water), paint: text("rgba(125,211,252,0.95)") },
    { id: "places-city", type: "symbol", ...place, layout: name, filter: ["all", shown, kind("city", "island"), standing], paint: text("rgba(226,232,240,0.98)") },
    { id: "airports-dot", type: "circle", source: AIRPORTS, minzoom: 5, filter: ["any", ["==", ["get", "big"], 1], [">=", ["zoom"], 7.5]], paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 5, 2, 10, 4], "circle-color": "rgba(3,7,13,0.8)", "circle-stroke-color": tokenColor("--accent-bright"), "circle-stroke-width": 1.4 } },
    { id: "airports-name", type: "symbol", source: AIRPORTS, minzoom: 5.5, filter: ["any", ["==", ["get", "big"], 1], [">=", ["zoom"], 8]],
      layout: { "text-field": ["step", ["zoom"], ["get", "code"], 9, ["concat", ["get", "code"], "\n", ["get", "name"]]], "text-font": LABEL_FONT, "text-size": 11, "text-anchor": "top", "text-offset": [0, 0.5], "text-max-width": 11, "symbol-sort-key": ["-", 1, ["get", "big"]] }, paint: text(tokenColor("--accent-bright")) },
    { id: "places-admin", type: "symbol", ...place, layout: name, filter: ["all", shown, kind("country", "state")], paint: text("rgba(248,250,252,1)") },
  ] as unknown as LayerSpecification[];
}

/** the shared airport list, as the build wrote it: [code, name, lat, lon, 1 for a large one] */
export type AirportRow = [string, string, number, number, 0 | 1];
export const airportFeatures = (rows: readonly AirportRow[]) => ({
  type: "FeatureCollection" as const,
  features: rows.map(([code, n, la, lo, big]) => ({ type: "Feature" as const, properties: { code, name: n, big }, geometry: { type: "Point" as const, coordinates: [lo, la] } })),
});

let protocol = false, water: PlacesWaterData | null = null;
/** Put the layers in, under `before`, or show and hide them when they are there already.
 *  Nothing is fetched until they are first shown. */
export function showDetails(map: MlMap, on: boolean, base: string, before: string): void {
  if (!on || map.getLayer("states")) {
    for (const l of detailLayers()) if (map.getLayer(l.id)) map.setLayoutProperty(l.id, "visibility", on ? "visible" : "none");
    return;
  }
  if (!protocol) { protocol = true; maplibregl.addProtocol("pmtiles", new Protocol().tile); }
  const tiles = (file: string) => ({ type: "vector" as const, url: `pmtiles://${base}${tilePath(file)}` });
  if (!map.getSource("states")) map.addSource("states", { type: "geojson", data: `${base}/api/data/boundaries_admin1` });
  if (!map.getSource("places")) map.addSource("places", tiles("places.pmtiles"));
  if (!map.getSource(ROAD_SOURCE_ID)) map.addSource(ROAD_SOURCE_ID, tiles(ROAD_TILES));
  if (!map.getSource(AIRPORTS)) map.addSource(AIRPORTS, { type: "geojson", data: airportFeatures([]) });
  for (const l of detailLayers(water)) map.addLayer(l, map.getLayer(before) ? before : undefined);
  const json = async (path: string): Promise<unknown> => { const r = await fetch(base + path); if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); };
  json("/planeapp/airports.json").then((d) => (map.getSource(AIRPORTS) as maplibregl.GeoJSONSource | undefined)?.setData(airportFeatures(d as AirportRow[])))
    .catch((e) => console.warn("planes: the airport names didn't load", e));
  if (!water) json(tilePath(PLACES_WATER_FILE)).then((d) => {
    water = d as PlacesWaterData;
    if (map.getLayer("places-water")) map.setFilter("places-water", waterLabelFilter(shown, water) as maplibregl.FilterSpecification);
  }).catch((e) => console.warn("planes: the check on water names didn't load", e));
}
