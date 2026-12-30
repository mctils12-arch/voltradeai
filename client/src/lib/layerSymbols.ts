// layerSymbols: which map symbol stands for a layer in the Layers list, and for an open card.
//
// The Layers list used stock interface icons (waves for a dam, a pin for a port), so nothing in the
// list looked like what the switch puts on the map. A layer that draws a registry symbol
// (lib/mapIcons.ts) now shows that symbol in its row, and the card a tap opens shows the very symbol
// that was tapped, in its class colour. One drawing on the map, in the legend, in the list and on the card.
//
// Every row is a coloured symbol (Mike, 2026-12-29: "I like the colored symbols"). A layer that colours
// by class shows one of its own classes here, never a gray or a white; the legend explains the classes.
// Rasters, lines, areas and data pages put no symbol on the map: theirs are drawn for the row alone
// (lib/rowShapes.ts), in the same hand.
import { AIRCRAFT_ICON, POWER_FUEL_ICON, SITE_ICON, VESSEL_ICON } from "./mapIcons.ts";
import { tokenColor } from "./designTokens.ts";

export interface MapSymbol { icon: string; color: string }

const BLUE = tokenColor("--accent"), SKY = tokenColor("--accent-bright"), GREEN = tokenColor("--accent-green");
const RED = tokenColor("--accent-red"), PURPLE = tokenColor("--accent-purple");
const PLAIN = "#e2e8f0"; // the legend's neutral: a tapped symbol maplibre gives no colour for
const ORANGE = tokenColor("--accent-orange"), POWER = "#fbbf24";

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
  military_installations: { icon: "vt-military", color: "#9bbf4a" },
  faa_airports: { icon: "vt-airport", color: "#facc15" },
  airport_wx: { icon: "vt-row-windsock", color: GREEN },
  border_waits: { icon: "vt-bordercrossing", color: GREEN },
  coal_terminals: { icon: "vt-coalpile", color: "#f59e0b" },
  iron_ore_mines: { icon: "vt-oremine", color: "#ff8a5c" },
  critical_minerals: { icon: "vt-cm-ree", color: "#22c55e" },
  iron_steel_plants: { icon: SITE_ICON.steel_mill, color: "#f97316" },
  steel_raw_materials: { icon: SITE_ICON.steel_mill, color: "#22d3ee" },
  chemicals: { icon: "vt-flask", color: "#2dd4bf" },
  lng_shipyards: { icon: "vt-shipyard", color: "#60a5fa" },
  submarine_cables: { icon: "vt-cable-landing", color: "#22d3ee" },
  offshore_platforms: { icon: "vt-plat-fixed", color: "#fbbf24" },
  asset_events: { icon: "vt-incident-liquid", color: tokenColor("--accent-orange") },
  refineries: { icon: "vt-refinery", color: "#fbbf24" },
  data_centers: { icon: "vt-data-center", color: "#38bdf8" },
  wind_turbines: { icon: "vt-wind-turbine", color: "#34d399" },
  dams: { icon: "vt-dam-concrete", color: BLUE },
  comm_towers: { icon: "vt-tower-lattice", color: "#38bdf8" },
  coal_mine_features: { icon: "vt-minepit", color: "#f59e0b" },
  fires: { icon: "vt-fire", color: "#ff8a3d" },
  fire_perimeters: { icon: "vt-fire-perimeter", color: "#ff5a3d" },
  methane_plumes: { icon: "vt-plume", color: GREEN },
  rivergauges: { icon: "vt-gauge", color: "#36a2ff" },
  snow_depth: { icon: "vt-snow-gauge", color: "#bae6fd" },
  storm_reports: { icon: "vt-svr-tornado", color: PURPLE },
  hurricanes: { icon: "vt-tc-hurricane", color: "#ff8f20" },
  lightning: { icon: "vt-lightning", color: "#fde047" },
  meteors: { icon: "vt-meteor", color: SKY },
  earthquakes: { icon: "vt-quake", color: "#ffd23f" },
  quakehistory: { icon: "vt-quake", color: "#ff8c42" },
  volcanoes: { icon: "vt-volcano", color: "#ff8a3d" },
  buoys: { icon: "vt-buoy", color: "#22d3ee" },
  tide_gauges: { icon: "vt-tide-gauge", color: "#fbbf24" },
  air_monitors: { icon: "vt-aq-monitor", color: GREEN },
  ocean_sensors: { icon: "vt-argo-float", color: "#38bdf8" },
  plate_readers: { icon: "vt-plate-reader", color: "#fb7185" },
  infra_events: { icon: "vt-infra-event", color: RED },
  superfund: { icon: "vt-superfund", color: "#fbbf24" },
  pfas: { icon: "vt-pfas", color: PURPLE },
  waterviolators: { icon: "vt-outfall", color: "#fb923c" },
  radiation: { icon: "vt-radiation", color: GREEN },
  nukeaccidents: { icon: "vt-meltdown", color: "#fb923c" },
  nucleartests: { icon: "vt-nuke-air", color: "#fb923c" },
  // drawn for the row (lib/rowShapes.ts)
  imagery: { icon: "vt-row-photo", color: "#38bdf8" },
  terrain: { icon: "vt-row-mountains", color: "#d2a35c" },
  seafloor: { icon: "vt-row-seafloor", color: "#22d3ee" },
  seafloor_confidence: { icon: "vt-row-sonar", color: "#2dd4bf" },
  daynight: { icon: "vt-row-daynight", color: "#fde047" },
  weather: { icon: "vt-row-rain", color: BLUE },
  clouds_3d: { icon: "vt-row-cloudstack", color: "#a5b4fc" },
  weather_temp: { icon: "vt-row-thermo", color: RED },
  weather_wind: { icon: "vt-row-wind", color: "#67e8f9" },
  boundaries: { icon: "vt-row-flag", color: ORANGE },
  boundaries_admin1: { icon: "vt-row-states", color: PURPLE },
  timezones: { icon: "vt-row-clock", color: SKY },
  places: { icon: "vt-row-pin", color: RED },
  roads: { icon: "vt-row-road", color: "#fbbf24" },
  celestial_paths: { icon: "vt-row-orbit", color: PURPLE },
  rail_network: { icon: "vt-row-rails", color: "#2dd4bf" },
  orbital_sats: { icon: "vt-row-satellite", color: "#38bdf8" },
  space_junk: { icon: "vt-row-debris", color: "#fb923c" },
  class_airspace: { icon: "vt-row-airspace", color: BLUE },
  gnss_cloud: { icon: "vt-row-jammed", color: RED },
  cancerrates: { icon: "vt-row-ribbon", color: "#f472b6" },
  floodzones: { icon: "vt-row-houseflood", color: "#38bdf8" },
  powergrid: { icon: "vt-row-pylon", color: POWER },
  pipelines: { icon: "vt-row-pipe", color: "#fb923c" },
  grid_demand: { icon: "vt-row-bulb", color: "#fde047" },
  grid_generation: { icon: "vt-row-generator", color: GREEN },
  nightlights: { icon: "vt-row-night", color: "#fde047" },
  aerosol: { icon: "vt-row-haze", color: "#f59e0b" },
  vegetation: { icon: "vt-row-leaf", color: GREEN },
  soilmoisture: { icon: "vt-row-soil", color: "#c08457" },
  ocean_salinity: { icon: "vt-row-salt", color: "#67e8f9" },
  sst: { icon: "vt-row-seatemp", color: "#fb7185" },
  no2: { icon: "vt-row-smokestack", color: "#fb923c" },
  so2: { icon: "vt-row-molecule", color: "#facc15" },
  floods: { icon: "vt-row-flood", color: BLUE },
  biomass: { icon: "vt-row-tree", color: "#22c55e" },
  firetemp: { icon: "vt-row-firetemp", color: "#f97316" },
  alerts: { icon: "vt-row-alert", color: "#facc15" },
  spaceweather: { icon: "vt-row-sunflare", color: "#fbbf24" },
  radiation_belts: { icon: "vt-row-belts", color: PURPLE },
  surfacewater: { icon: "vt-row-lake", color: "#38bdf8" },
  forest: { icon: "vt-row-forest", color: "#34d399" },
  insider: { icon: "vt-row-insider", color: "#38bdf8" },
  earnings: { icon: "vt-row-report", color: GREEN },
  shortvol: { icon: "vt-row-short", color: RED },
  ats_summary: { icon: "vt-row-exchange", color: PURPLE },
  midas: { icon: "vt-row-magnifier", color: "#22d3ee" },
  fleet_utilization: { icon: "vt-row-hangar", color: SKY },
  occ_volume: { icon: "vt-row-payoff", color: ORANGE },
  secftd: { icon: "vt-row-failed", color: "#fb7185" },
  attention: { icon: "vt-row-eye", color: "#2dd4bf" },
  cot: { icon: "vt-row-scale", color: "#fbbf24" },
  tff: { icon: "vt-row-candles", color: GREEN },
  treasury_auctions: { icon: "vt-row-gavel", color: "#fb923c" },
  treasury_dts: { icon: "vt-row-banknote", color: GREEN },
  fda_events: { icon: "vt-row-pill", color: "#f472b6" },
  clinical_trials: { icon: "vt-row-testtube", color: "#2dd4bf" },
  vehicle_complaints: { icon: "vt-row-car", color: "#60a5fa" },
  bank_failures: { icon: "vt-row-brokenbank", color: RED },
  contracts: { icon: "vt-row-contract", color: PURPLE },
  shadowstats: { icon: "vt-row-darkship", color: "#fb923c" },
  portdwell: { icon: "vt-row-anchor", color: BLUE },
  graph: { icon: "vt-row-graph", color: SKY },
  tank_fill: { icon: "vt-row-tank", color: "#fbbf24" },
};
const CAMERA: MapSymbol = { icon: "vt-camera", color: "#38bdf8" };

/** a layer newer than this page, until it is drawn */
export const UNDRAWN: MapSymbol = { icon: "vt-row-layers", color: BLUE };

/** The symbol a layer's row shows. Every row has one: a family's members share the family's. */
export function layerSymbol(id: string): MapSymbol {
  if (Object.prototype.hasOwnProperty.call(LAYER_SYMBOL, id)) return LAYER_SYMBOL[id];
  if (id.startsWith("cameras_")) return CAMERA;
  return id.startsWith("powergrid") ? LAYER_SYMBOL.powergrid : UNDRAWN;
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
