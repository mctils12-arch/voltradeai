// What the website's map shows around the planes: place names, state lines, roads
// and airports. Same sources and looks as there; one button turns them all off.
import maplibregl, { type LayerSpecification, type Map as MlMap } from "maplibre-gl";
import { Protocol } from "pmtiles";
import { tokenColor } from "@/lib/designTokens";
import { PLACES_WATER_FILE, waterLabelFilter, type PlacesWaterData } from "@/lib/placesWater";
import { ROAD_LAYER_ID, ROAD_CASING_LAYER_ID, ROAD_LABEL_LAYER_ID, ROAD_SOURCE_ID, ROAD_TILES, roadLayerDefs } from "@/lib/roads";
import { tilePath } from "@/lib/tilePath";
import { shortCode, type AirportRow } from "./airports";

/** left, top, right, bottom on the screen */
export type Box = [number, number, number, number];

export const GLYPHS = "https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf";
export const LABEL_FONT = ["Open Sans Semibold"];
const HALO = "rgba(3,7,13,0.95)";
type Expr = unknown[];
const shown: Expr = ["<=", ["to-number", ["get", "r"], 9], ["zoom"]];
/** water waits three zooms longer than on the site's map: around Charlotte its coves and creeks took the room of the towns */
const SMALL_WATER = ["Cove", "Creek", "Branch", "Slough", "Pond", "Hole", "Fork", "Run", "Gut", "Lagoon"];
const wet: Expr = ["all", ["<=", ["to-number", ["get", "r"], 9], ["-", ["zoom"], 3]], ["any", [">=", ["zoom"], 12], ["!", ["any", ...SMALL_WATER.map((w) => ["in", ` ${w}`, ["to-string", ["get", "name"]]])]]]];
/** towns wait one zoom longer than on the site's map: here the airports come first */
const town: Expr = ["<=", ["+", 1, ["to-number", ["get", "r"], 9]], ["zoom"]];
const kind = (...k: string[]): Expr => ["match", ["get", "kind"], k, true, false];
/** small river islands wait two zooms longer than towns, and islands that are no more are left out */
const standing: Expr = ["any", kind("city"), ["all", ["<=", ["+", 4, ["to-number", ["get", "r"], 9]], ["zoom"]], ["!", ["in", "(historical)", ["to-string", ["get", "name"]]]]]];
const text = (color: string) => ({ "text-color": color, "text-halo-color": HALO, "text-halo-width": 1.3 });
const place = { source: "places", "source-layer": "places" };
const name = {
  "text-field": ["get", "name"], "text-font": LABEL_FONT, "text-max-width": 8, "text-offset": [0, 0.6],
  "text-size": ["interpolate", ["linear"], ["zoom"], 2, ["match", ["get", "kind"], "country", 13, "water", 11, 9], 8, ["match", ["get", "kind"], "country", 16, "water", 13, 12]],
};
const AIRPORTS = "airports", COVER = "cover";
/** the side of one clear square of the cover */
export const COVER_PX = 24;
/** US states and Canadian provinces: letters, where the name stands (GeoNames), and the name. A list of
 *  their own because the place tiles leave some of them out from far away. */
export const STATE_LABELS: readonly { short: string; name: string; at: [number, number] }[] = `AL -86.75 32.75 Alabama, AK -150.00 64.00 Alaska, AB -117.47 52.28 Alberta, AZ -111.50 34.50 Arizona, AR -92.50 34.75 Arkansas, BC -125.00 54.00 British Columbia,
CA -119.75 37.25 California, CO -105.50 39.00 Colorado, CT -72.67 41.67 Connecticut, DE -75.50 39.00 Delaware, FL -82.50 28.75 Florida, GA -83.50 32.75 Georgia,
HI -156.38 20.79 Hawaii, ID -114.25 44.50 Idaho, IL -89.25 40.00 Illinois, IN -86.25 40.00 Indiana, IA -93.50 42.00 Iowa, KS -98.50 38.50 Kansas,
KY -84.88 38.20 Kentucky, LA -92.00 31.00 Louisiana, ME -69.25 45.50 Maine, MB -97.00 55.00 Manitoba, MD -76.75 39.00 Maryland, MA -71.11 42.37 Massachusetts,
MI -85.50 44.25 Michigan, MN -94.25 46.25 Minnesota, MS -89.75 32.75 Mississippi, MO -92.50 38.25 Missouri, MT -109.75 47.00 Montana, NE -99.75 41.50 Nebraska,
NV -116.75 39.25 Nevada, NB -66.00 46.50 New Brunswick, NH -71.50 43.67 New Hampshire, NJ -74.50 40.17 New Jersey, NM -106.00 34.50 New Mexico, NY -75.50 43.00 New York,
NL -56.00 52.00 Newfoundland and Labrador, NC -80.00 35.50 North Carolina, ND -100.00 47.50 North Dakota, NT -121.50 69.50 Northwest Territories, NS -63.00 45.00 Nova Scotia, NU -100.08 66.03 Nunavut,
OH -83.00 40.25 Ohio, OK -97.50 35.49 Oklahoma, ON -84.50 49.25 Ontario, OR -120.50 44.00 Oregon, PA -77.70 40.80 Pennsylvania, PE -63.30 46.40 Prince Edward Island,
QC -72.00 52.00 Quebec, RI -71.50 41.75 Rhode Island, SK -106.00 54.00 Saskatchewan, SC -81.00 34.00 South Carolina, SD -100.25 44.50 South Dakota, TN -86.25 35.75 Tennessee,
TX -99.25 31.25 Texas, UT -111.75 39.25 Utah, VT -72.75 44.00 Vermont, VA -77.45 37.55 Virginia, WA -120.50 47.50 Washington, WV -80.50 38.50 West Virginia,
WI -90.00 44.50 Wisconsin, WY -107.50 43.00 Wyoming, YT -135.00 63.00 Yukon`
  .split(/,\s+/).map((x) => { const [short, lon, lat, ...n] = x.split(" "); return { short, name: n.join(" "), at: [Number(lon), Number(lat)] }; });
const stateFeatures = () => ({ type: "FeatureCollection" as const, features: STATE_LABELS.map((s) => ({ type: "Feature" as const, properties: { short: s.short, name: s.name }, geometry: { type: "Point" as const, coordinates: s.at } })) });
const STATE_NAMES = "state-names";
const HOME: Expr = ["match", ["get", "cc"], ["US", "CA"], true, false];

/** the zoom an airport is named from: the busiest at once, the large from 5, the rest from 7 (a filter sees whole zooms only) */
const near: Expr = [">=", ["zoom"], ["match", ["get", "size"], 2, 2, 1, 5, 7]];
/** private strips are named a zoom after the fields the public uses */
const PUBLIC_USE: Expr = ["==", ["get", "p"], 1], FIELDS = "fields", NEAR_FROM = 5, blue = tokenColor("--accent-bright");
/** a dot for an airport: quiet from far out, ringed from close up */
const dot = (r: [number, number, number], o: number) => ({ "circle-radius": ["interpolate", ["linear"], ["zoom"], 2, r[0], 6, r[1], 10, r[2]], "circle-color": ["step", ["zoom"], blue, 7, "rgba(3,7,13,0.8)"], "circle-opacity": ["interpolate", ["linear"], ["zoom"], 2, o, 7, 1], "circle-stroke-color": blue, "circle-stroke-width": ["step", ["zoom"], 0, 7, 1.3] });
const portText = { "text-font": LABEL_FONT, "text-variable-anchor": ["top", "bottom", "left", "right"], "text-radial-offset": 0.5, "text-max-width": 9 };

const stateText = { "text-font": LABEL_FONT, "text-letter-spacing": 0.06, "text-max-width": 7, "text-size": ["interpolate", ["linear"], ["zoom"], 3, 10.5, 7, 14] };
const statePaint = { "text-color": "rgba(214,224,240,0.86)", "text-halo-color": HALO, "text-halo-width": 1.2 };

/** bottom to top */
export function detailLayers(water: PlacesWaterData | null = null): LayerSpecification[] {
  const roads = roadLayerDefs().filter((d) => [ROAD_CASING_LAYER_ID, ROAD_LAYER_ID, ROAD_LABEL_LAYER_ID].includes(String(d.id)))
    // from far out, a whole flight on the screen, the main roads were the loudest thing on the map
    .map((d): Record<string, unknown> => ({ ...d, minzoom: Math.max(6, Number(d.minzoom ?? 0)) }));
  return [
    // the finer lines take over up close, where these would cut corners
    { id: "states", type: "line", source: "states", minzoom: 2, filter: ["any", ["<", ["zoom"], NEAR_FROM], ["!", ["in", ["get", "iso3"], ["literal", ["USA", "CAN", "MEX"]]]]], paint: { "line-color": "rgba(214,224,240,0.6)", "line-width": ["interpolate", ["linear"], ["zoom"], 2.5, 0.6, 5, 0.9, 8, 1.3], "line-opacity": ["interpolate", ["linear"], ["zoom"], 2, 0, 2.6, 0.75, 4, 1] } },
    { id: "lines", type: "line", source: "lines", minzoom: NEAR_FROM, layout: { "line-join": "round" }, paint: { "line-color": ["match", ["get", "k"], "border", "rgba(226,232,240,0.85)", "rgba(214,224,240,0.6)"], "line-width": ["interpolate", ["linear"], ["zoom"], 5, 0.9, 8, 1.3] } },
    ...roads.filter((d) => d.type === "line"),
    { id: "places-dot", type: "circle", ...place, filter: ["all", town, kind("city")], paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 3, 1, 10, 2], "circle-color": "rgba(226,232,240,0.7)", "circle-stroke-color": "rgba(8,12,20,0.9)", "circle-stroke-width": 0.6 } },
    // the map gives the first claim to a spot to the topmost layer: airports first, then states, towns and roads
    ...roads.filter((d) => d.type === "symbol"),
    // private strips come last: a town's name is worth more than theirs
    { id: "strips-name", type: "symbol", source: FIELDS, minzoom: 10.5, filter: ["!", PUBLIC_USE], layout: { ...portText, "text-field": ["concat", ["get", "n"], "\n", ["get", "c"]], "text-size": 11 }, paint: text(blue) },
    { id: "places-water", type: "symbol", ...place, layout: { ...name, "text-offset": [0, 0] }, filter: waterLabelFilter(wet, water), paint: text("rgba(125,211,252,0.95)") },
    { id: "places-city", type: "symbol", ...place, layout: name, filter: ["all", town, kind("city", "island"), standing], paint: text("rgba(202,213,228,0.92)") },
    { id: "places-state", type: "symbol", ...place, minzoom: 2.8, filter: ["all", kind("state"), ["!", HOME], shown], maxzoom: 8, layout: { ...stateText, "text-field": ["case", ["==", ["slice", ["get", "name"], 0, 10], "Estado de "], ["slice", ["get", "name"], 10], ["get", "name"]] }, paint: statePaint },
    // two letters from far out, the whole name from closer
    { id: "home-state", type: "symbol", source: STATE_NAMES, minzoom: 2.3, maxzoom: 8.5, layout: { ...stateText, "text-field": ["step", ["zoom"], ["get", "short"], 4.6, ["get", "name"]] }, paint: statePaint },
    // every airport has a dot; the names come in as the map comes closer, the large ones first
    { id: "fields-dot", type: "circle", source: FIELDS, minzoom: 6, paint: dot([0.9, 1.1, 3], 0.6) },
    { id: "airports-dot", type: "circle", source: AIRPORTS, minzoom: 2, paint: dot([0.9, 1.7, 4], 0.75) },
    { id: "fields-name", type: "symbol", source: FIELDS, minzoom: 8, filter: PUBLIC_USE, layout: { ...portText, "text-field": ["step", ["zoom"], ["get", "n"], 10.5, ["concat", ["get", "n"], "\n", ["get", "c"]]], "text-size": 11 }, paint: text(blue) },
    { id: "airports-name", type: "symbol", source: AIRPORTS, minzoom: 2.3, filter: near,
      layout: { ...portText, "text-field": ["step", ["zoom"], ["get", "name"], 9.5, ["concat", ["get", "name"], "\n", ["get", "code"]]], "text-size": ["interpolate", ["linear"], ["zoom"], 3, 10, 9, 12.5], "symbol-sort-key": ["-", 2, ["get", "size"]] }, paint: text(blue) },
    { id: "places-admin", type: "symbol", ...place, layout: { ...name, "text-field": ["step", ["zoom"], ["get", "name"], 3.2, ["case", HOME, "", ["get", "name"]]] }, filter: ["all", shown, kind("country")], paint: text("rgba(248,250,252,1)") },
    // last, so it is placed first: clear squares under the page's own labels and buttons, which no name can then share
    { id: COVER, type: "symbol", source: COVER, layout: { "icon-image": COVER, "icon-allow-overlap": true, "icon-padding": 0 } },
  ] as unknown as LayerSpecification[];
}

export const airportFeatures = (rows: readonly AirportRow[]) => ({
  type: "FeatureCollection" as const,
  features: rows.map(([code, n, la, lo, size, now]) => ({ type: "Feature" as const, properties: { code: shortCode(now ?? code), id: code, name: n, size }, geometry: { type: "Point" as const, coordinates: [lo, la] } })),
});

let protocol = false, water: PlacesWaterData | null = null;
/** Put the layers in, the lines and dots under `before` and the names under `over`, or show and hide them when they are there already.
 *  Nothing is fetched until they are first shown. */
export function showDetails(map: MlMap, on: boolean, base: string, before: string, over: string, airports: () => Promise<readonly AirportRow[]>): void {
  if (!on || map.getLayer("states")) {
    for (const l of detailLayers()) if (map.getLayer(l.id)) map.setLayoutProperty(l.id, "visibility", on ? "visible" : "none");
    return;
  }
  if (!protocol) { protocol = true; maplibregl.addProtocol("pmtiles", new Protocol().tile); }
  const tiles = (file: string) => ({ type: "vector" as const, url: `pmtiles://${base}${tilePath(file)}` });
  if (!map.getSource("states")) map.addSource("states", { type: "geojson", data: `${base}/api/data/boundaries_admin1` });
  if (!map.getSource(STATE_NAMES)) map.addSource(STATE_NAMES, { type: "geojson", data: stateFeatures() });
  if (!map.getSource("places")) map.addSource("places", tiles("places.pmtiles"));
  if (!map.getSource(ROAD_SOURCE_ID)) map.addSource(ROAD_SOURCE_ID, tiles(ROAD_TILES));
  if (!map.getSource(AIRPORTS)) map.addSource(AIRPORTS, { type: "geojson", data: airportFeatures([]) });
  // read and cut into tiles by the map's own worker, and not before the map is close enough to show them
  if (!map.getSource(FIELDS)) map.addSource(FIELDS, { type: "geojson", data: { type: "FeatureCollection", features: [] }, maxzoom: 12 });
  if (!map.getSource("lines")) map.addSource("lines", { type: "geojson", data: { type: "FeatureCollection", features: [] }, maxzoom: 12, tolerance: 0.2 });
  const close = () => { if (map.getZoom() < NEAR_FROM - 0.5) return; map.off("zoom", close); for (const [id, file] of [["lines", "lines"], [FIELDS, "fields"]]) (map.getSource(id) as maplibregl.GeoJSONSource | undefined)?.setData(`${base}/planeapp/${file}.json`); };
  map.on("zoom", close); close();
  if (!map.getSource(COVER)) map.addSource(COVER, { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  if (!map.hasImage(COVER)) map.addImage(COVER, { width: COVER_PX, height: COVER_PX, data: new Uint8Array(COVER_PX * COVER_PX * 4) });
  for (const l of detailLayers(water)) { const b = l.type === "symbol" ? over : before; map.addLayer(l, map.getLayer(b) ? b : undefined); }
  const json = async (path: string): Promise<unknown> => { const r = await fetch(base + path); if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); };
  airports().then((d) => (map.getSource(AIRPORTS) as maplibregl.GeoJSONSource | undefined)?.setData(airportFeatures(d)))
    .catch((e) => console.warn("planes: the airport names didn't load", e));
  if (!water) json(tilePath(PLACES_WATER_FILE)).then((d) => {
    water = d as PlacesWaterData;
    if (map.getLayer("places-water")) map.setFilter("places-water", waterLabelFilter(wet, water) as maplibregl.FilterSpecification);
  }).catch((e) => console.warn("planes: the check on water names didn't load", e));
}
/** the centers of the clear squares that fill these boxes */
export function coverPoints(boxes: readonly Box[]): [number, number][] {
  const line = (a: number, b: number) => { const n = Math.max(1, Math.ceil((b - a) / COVER_PX)), step = n > 1 ? (b - a - COVER_PX) / (n - 1) : 0; return Array.from({ length: n }, (_, i) => (n > 1 ? a + COVER_PX / 2 + i * step : (a + b) / 2)); };
  return boxes.flatMap(([l, t, r, b]) => line(l, r).flatMap((x) => line(t, b).map((y): [number, number] => [x, y])));
}
/** keep the map's names out of these boxes: a name half under a label or a button can't be read */
export function coverNames(map: MlMap, boxes: readonly Box[]): void {
  const s = map.getSource(COVER) as maplibregl.GeoJSONSource | undefined; if (!s) return;
  // a point beside the globe has no place on it, and no name either
  const at = coverPoints(boxes).flatMap(([x, y]) => { const c = map.unproject([x, y]), p = map.project(c); return Math.hypot(p.x - x, p.y - y) < 3 ? [[c.lng, c.lat]] : []; });
  s.setData({ type: "FeatureCollection", features: at.map((coordinates) => ({ type: "Feature", properties: {}, geometry: { type: "Point", coordinates } })) });
}
/** the ends of the shown flight have a label of their own, so the map leaves theirs out */
export function hideAirports(map: MlMap, codes: readonly string[]): void {
  const not = ["literal", codes], filter = codes.length ? ["all", near, ["!", ["in", ["get", "id"], not]], ["!", ["in", ["get", "code"], not]]] : near;
  if (map.getLayer("airports-name")) map.setFilter("airports-name", filter as maplibregl.FilterSpecification);
}
