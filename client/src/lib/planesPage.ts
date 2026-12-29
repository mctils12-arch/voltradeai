// THE PLANE PAGE IS THE SITE'S MAP (owner 2026-12-28: "It should look like my
// website but for mobile and show the renders of the planes it shouldn't be
// something new"). /planeapp/ draws DataMapPage itself, so every map fix is
// there too. What differs is here: which layers it lists and opens with, where
// it remembers them, and the few calls its own screens make on the map.
import { MAP_VIEW_KEY, bootMapView, parseMapView, type BootView, type KVStore } from "./mapViewMemory";
import type { FlightRow } from "./air/pastFlight";

export const PLANES_PATH = "/planeapp/";
/** what goes with planes: the ground, names and lines, the sky's rules, airports and weather */
export const PLANES_LAYERS: ReadonlySet<string> = new Set([
  "imagery", "terrain", "boundaries", "boundaries_admin1", "places", "roads", "timezones",
  "aircraft", "flight_restrictions", "class_airspace", "gnss_cloud", "faa_airports", "airport_wx",
  "weather", "weather_wind", "alerts", "storm_reports",
]);
export const PLANES_FIRST_VISIT: readonly string[] = ["imagery", "aircraft", "boundaries", "boundaries_admin1", "places"];
/** a key of its own: what is on here never changes the main map, nor the other way round */
export const PLANES_VIEW_KEY = "vt-planes-view";
export const planesStore = (s: KVStore): KVStore => {
  const k = (key: string) => (key === MAP_VIEW_KEY ? PLANES_VIEW_KEY : key);
  return { getItem: (key) => s.getItem(k(key)), setItem: (key, v) => s.setItem(k(key), v) };
};
export const planesOnly = <T extends { id: string }>(layers: readonly T[]): T[] => layers.filter((l) => PLANES_LAYERS.has(l.id));

export function bootPlanesView(s: KVStore, opts: { allOff: boolean; safe: boolean }): BootView {
  let rec: ReturnType<typeof parseMapView> = null;
  try { rec = parseMapView(s.getItem(PLANES_VIEW_KEY)); } catch { /* no storage: the first view */ }
  const v = bootMapView(rec && { ...rec, layers: rec.layers.filter((id) => PLANES_LAYERS.has(id)) }, opts);
  return v.restored || opts.allOff ? v : { ...v, layers: Object.fromEntries(PLANES_FIRST_VISIT.map((id) => [id, true])) };
}

export interface PlaneToOpen { hex: string; reg?: string | null; callsign?: string | null; type?: string | null }
/** what the page's own screens can ask of the map */
export interface PlanesMapApi {
  map: unknown;
  /** the site's own card; with `flightAt` (seconds) that past flight goes on the map as well */
  open(p: PlaneToOpen, flightAt?: number): void;
  /** one step back: the card folds to its bar, then the selection ends */
  back(): void;
}
export interface PlanesHost {
  ready(api: PlanesMapApi | null): void;
  /** how much of a selection is open: 0 none, 1 its bar, 2 its card */
  depth(n: 0 | 1 | 2): void;
}

const SAME_FLIGHT_S = 45 * 60;
/** the row of the card's flight log that is the flight seen at this time: two records name its start a little differently */
export function flightAt(rows: readonly FlightRow[], t: number): FlightRow | null {
  let best: FlightRow | null = null, off = Infinity;
  for (const r of rows) {
    const d = t >= r.start_t && t <= r.end_t ? Math.min(SAME_FLIGHT_S, t - r.start_t) : Math.abs(r.start_t - t);
    if (d <= SAME_FLIGHT_S && d < off) { best = r; off = d; }
  }
  return best;
}
