// "5,381 platforms" beside a layer's name. A layer with no word of its own used to show its code ("5,381 offshore_platforms").
//
// Hermetic. `npx tsx --test client/src/lib/layerUnit.test.ts` runs it over every layer in the registry.

const UNIT: Readonly<Record<string, string>> = {
  aircraft: "aircraft", vessels: "ships", cable_ships: "cable ships", orbital_sats: "satellites", airport_wx: "airports", nukefacilities: "facilities",
  military_installations: "installations", superfund: "sites", nucleartests: "tests", quakehistory: "quakes", waterviolators: "facilities",
  pfas: "water systems", cancerrates: "counties", radiation: "monitors", nukeaccidents: "events", floodzones: "zones", submarine_cables: "cables",
  pipelines: "pipelines", offshore_platforms: "platforms", refineries: "refineries", critical_minerals: "sites", steel_raw_materials: "countries",
  rivergauges: "gauges", alerts: "alerts", tide_gauges: "gauges", boundaries: "countries", boundaries_admin1: "states and provinces", timezones: "zones", places: "places", roads: "roads", gnss_cloud: "layers",
};
/** What one count of this layer counts; a layer with no word here says "shown". */
export function layerUnit(id: string): string {
  return UNIT[id] ?? (id.startsWith("cameras_") ? "cameras" : id.startsWith("powergrid_hifld_sub") ? "substations" : id.startsWith("powergrid_hifld_plants") ? "plants" : "shown");
}
const SAME = /(aircraft|shown|elevated|watchlist|top fails|series)$/;
/** "1 gauge", "12 gauges", "none right now". */
export function countText(n: number, unit: string): string {
  if (n === 0) return "none right now";
  const one = n !== 1 || SAME.test(unit) ? unit : unit.replace(/ies$/, "y").replace(/([^s])s$/, "$1");
  return `${n.toLocaleString("en-US")} ${one}`;
}
/** One of a layer's things, from the layer's name: "Wind turbines" -> "Wind turbine". */
export const oneOf = (layerName: string): string =>
  /&|(gas|series|status|counties|states)$/i.test(layerName) ? layerName : layerName.replace(/ies$/, "y").replace(/([^s])s$/, "$1");
