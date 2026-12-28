// layerSymbols: which map symbol stands for a layer in the Layers list, and for an open card.
//
// The Layers list used stock interface icons (waves for a dam, a pin for a port), so nothing in the
// list looked like what the switch puts on the map. A layer that draws a registry symbol
// (lib/mapIcons.ts) now shows that symbol in its row, and the card a tap opens shows the very symbol
// that was tapped, in its class colour. One drawing on the map, in the legend, in the list and on the card.
//
// Layers that colour by class show one plain example here; the legend explains the classes.
// Rasters, lines and areas have no symbol and keep their interface icon.
import { AIRCRAFT_ICON, POWER_FUEL_ICON, SITE_ICON, VESSEL_ICON } from "./mapIcons.ts";
import { tokenColor } from "./designTokens.ts";

export interface MapSymbol { icon: string; color: string }

const BLUE = tokenColor("--accent"), SKY = tokenColor("--accent-bright"), GREEN = tokenColor("--accent-green");
const RED = tokenColor("--accent-red"), PURPLE = tokenColor("--accent-purple");
const PLAIN = "#e2e8f0"; // the legend's neutral, for a layer whose colour means a class

const LAYER_SYMBOL: Readonly<Record<string, MapSymbol>> = {
  aircraft: { icon: AIRCRAFT_ICON.jet, color: BLUE },
  vessels: { icon: VESSEL_ICON.cargo, color: GREEN },
  cable_ships: { icon: "vt-cable-ship", color: "#38bdf8" },
  trains: { icon: "vt-train", color: "#2dd4bf" },
  flight_restrictions: { icon: "vt-airspace", color: RED },
  sites: { icon: SITE_ICON.port, color: GREEN },
  powerplants: { icon: "vt-power", color: "#fbbf24" },
  powergrid_hifld_plants: { icon: "vt-power", color: "#fbbf24" },
  powergrid_hifld_sub: { icon: "vt-substation", color: "#fbbf24" },
  plant_operations: { icon: "vt-power", color: GREEN },
  nrc_reactor_status: { icon: POWER_FUEL_ICON.nuclear, color: GREEN },
  nukefacilities: { icon: "vt-nukefacility", color: "#fbbf24" },
  military_installations: { icon: "vt-military", color: "#a3b18a" },
  faa_airports: { icon: "vt-airport", color: PLAIN },
  airport_wx: { icon: "vt-wxbarb-15", color: GREEN },
  border_waits: { icon: "vt-bordercrossing", color: PLAIN },
  coal_terminals: { icon: "vt-coalpile", color: "#94a3b8" },
  iron_ore_mines: { icon: "vt-oremine", color: "#ff8a5c" },
  critical_minerals: { icon: "vt-cm-ree", color: PLAIN },
  iron_steel_plants: { icon: SITE_ICON.steel_mill, color: PLAIN },
  steel_raw_materials: { icon: SITE_ICON.steel_mill, color: "#94a3b8" },
  chemicals: { icon: "vt-flask", color: "#2dd4bf" },
  lng_shipyards: { icon: "vt-shipyard", color: PLAIN },
  submarine_cables: { icon: "vt-cable-landing", color: "#f8fafc" },
  offshore_platforms: { icon: "vt-plat-fixed", color: "#fbbf24" },
  asset_events: { icon: "vt-incident-liquid", color: tokenColor("--accent-orange") },
  refineries: { icon: "vt-refinery", color: "#fbbf24" },
  data_centers: { icon: "vt-data-center", color: "#38bdf8" },
  wind_turbines: { icon: "vt-wind-turbine", color: PLAIN },
  dams: { icon: "vt-dam-concrete", color: PLAIN },
  comm_towers: { icon: "vt-tower-lattice", color: PLAIN },
  coal_mine_features: { icon: "vt-minepit", color: "#94a3b8" },
  fires: { icon: "vt-fire", color: "#ff8a3d" },
  fire_perimeters: { icon: "vt-fire-perimeter", color: "#ff5a3d" },
  methane_plumes: { icon: "vt-plume", color: GREEN },
  rivergauges: { icon: "vt-gauge", color: PLAIN },
  snow_depth: { icon: "vt-snow-gauge", color: "#bae6fd" },
  storm_reports: { icon: "vt-svr-tornado", color: PLAIN },
  hurricanes: { icon: "vt-tc-hurricane", color: PLAIN },
  lightning: { icon: "vt-lightning", color: "#fde047" },
  meteors: { icon: "vt-meteor", color: SKY },
  earthquakes: { icon: "vt-quake", color: "#ffd23f" },
  quakehistory: { icon: "vt-quake", color: "#94a3b8" },
  volcanoes: { icon: "vt-volcano", color: "#ff8a3d" },
  buoys: { icon: "vt-buoy", color: "#22d3ee" },
  tide_gauges: { icon: "vt-tide-gauge", color: PLAIN },
  air_monitors: { icon: "vt-aq-monitor", color: GREEN },
  ocean_sensors: { icon: "vt-argo-float", color: "#fbbf24" },
  plate_readers: { icon: "vt-plate-reader", color: PLAIN },
  infra_events: { icon: "vt-infra-event", color: RED },
  superfund: { icon: "vt-superfund", color: "#fbbf24" },
  pfas: { icon: "vt-pfas", color: PURPLE },
  waterviolators: { icon: "vt-outfall", color: "#fb923c" },
  radiation: { icon: "vt-radiation", color: GREEN },
  nukeaccidents: { icon: "vt-meltdown", color: "#fb923c" },
  nucleartests: { icon: "vt-nuke-air", color: "#fb923c" },
};
const CAMERA: MapSymbol = { icon: "vt-camera", color: "#38bdf8" };

/** The symbol a layer's row shows, or null for a layer that draws no symbol. */
export function layerSymbol(id: string): MapSymbol | null {
  if (id.startsWith("cameras_")) return CAMERA;
  return Object.prototype.hasOwnProperty.call(LAYER_SYMBOL, id) ? LAYER_SYMBOL[id] : null;
}
export const layerSymbolIds = (): string[] => Object.keys(LAYER_SYMBOL);

// ── the tapped symbol ──
type Rgba = { r: number; g: number; b: number; a: number };
const hex2 = (v: number) => Math.round(Math.max(0, Math.min(1, v)) * 255).toString(16).padStart(2, "0");

/** The symbol a clicked feature was drawn with. maplibre hands a queried feature its layer with the
 *  style already worked out for that feature: icon-image is the image drawn, icon-color its colour. */
export function symbolOfFeature(feature: unknown): MapSymbol | null {
  const layer = (feature as { layer?: { type?: string; layout?: Record<string, unknown>; paint?: Record<string, unknown> } } | null | undefined)?.layer;
  if (!layer || layer.type !== "symbol") return null;
  const image = layer.layout?.["icon-image"] as { name?: string } | string | undefined;
  const id = typeof image === "string" ? image : image?.name;
  if (!id || !id.startsWith("vt-")) return null;
  const [icon, own] = id.split("^")[0].split("~");                 // "^": the standing picture of the tilted map
  if (own) return { icon, color: own };                       // a two-tone picture carries its colour in its name
  const c = layer.paint?.["icon-color"] as Rgba | string | undefined;
  if (typeof c === "string") return { icon, color: c };
  if (!c || !(c.a > 0)) return { icon, color: PLAIN };
  return { icon, color: `#${hex2(c.r / c.a)}${hex2(c.g / c.a)}${hex2(c.b / c.a)}` };   // maplibre's colours are premultiplied
}
