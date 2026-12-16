// PLACES WATER LABELS — bay/cove/hole names drawn only where there is water
// (Mike, Map Master Prompt Part 17, 2026-12-15: "Nye Cove", "Haw Cove",
// "Willis Run Bay", "Wilson Hole", "Jakes Hole" render on dry land in West
// Virginia/Kentucky).
//
// WHY. The places tile (GeoNames, CC BY) files many Appalachian valleys —
// "cove" and "hole" are valley words there — under the water feature class,
// so they were labeled as water. Others are real water too small to see at
// the zoom the label appeared (a pool in a river, a reservoir arm), and the
// label sat below its point, over land.
//
// WHAT. scripts/places_water_check.mjs reads every water label against JRC
// Global Surface Water (the map's own Surface water tiles) and the AWS
// terrarium DEM, and writes client/public/tiles/places_water.json:
//   drop_names  — no mapped water within 150 m and above sea level: not water.
//   small_names — on water, but under 5% water within 1 km: labeled from z12.
// Both are keyed by country + name (the tile has no ids or coordinate
// properties), and a name is listed only when EVERY label with that name in
// that country qualifies — a real water body never loses its label to a
// namesake valley. Water labels are also centred on their point now (they
// were offset below it, onto the shore).

export interface PlacesWaterData {
  drop_names: Record<string, string[]>;
  small_names: Record<string, string[]>;
}

/** zoom from which a small water body's label is shown */
export const SMALL_WATER_MIN_ZOOM = 12;

export const PLACES_WATER_FILE = "places_water.json";

const keysOf = (m: Record<string, string[]> | undefined): string[] => {
  const out: string[] = [];
  for (const [cc, names] of Object.entries(m ?? {})) for (const n of names) out.push(`${cc}|${n}`);
  return out;
};

/** "US|Nye Cove" — the key the filter matches on */
export const waterKeyExpr = ["concat", ["to-string", ["get", "cc"]], "|", ["to-string", ["get", "name"]]];

/** The places-water layer filter: the rank gate, kind water, not dropped,
 *  and small water only from SMALL_WATER_MIN_ZOOM. `data` null = the check
 *  file has not loaded (or failed): the rank gate alone, as before. */
export function waterLabelFilter(showByZoom: unknown, data: PlacesWaterData | null): unknown[] {
  const f: unknown[] = ["all", showByZoom, ["==", ["get", "kind"], "water"]];
  if (!data) return f;
  const drop = keysOf(data.drop_names);
  const small = keysOf(data.small_names);
  if (drop.length) f.push(["!", ["match", waterKeyExpr, drop, true, false]]);
  if (small.length) f.push(["any", [">=", ["zoom"], SMALL_WATER_MIN_ZOOM], ["!", ["match", waterKeyExpr, small, true, false]]]);
  return f;
}

/** Pure mirror of the filter for one feature (tests; card wording). */
export function waterLabelShown(p: { cc?: string; name?: string }, zoom: number, data: PlacesWaterData): boolean {
  const k = `${p.cc ?? ""}|${p.name ?? ""}`;
  if (keysOf(data.drop_names).includes(k)) return false;
  if (zoom < SMALL_WATER_MIN_ZOOM && keysOf(data.small_names).includes(k)) return false;
  return true;
}
