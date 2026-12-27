/**
 * heightLegend.ts — the legend's "By height" section (Map Master Prompt
 * Part 19.2 last bullet / 19.5 step 2, second half: "The legend groups
 * layers by band, top to bottom, so a viewer can tell what sits at which
 * height").
 *
 * Pure: takes the served registry rows (each carries the `band` block the
 * registry ratchet requires, server/layersRegistry.test.ts) and the on/off
 * map, and returns the rows the legend draws, top to bottom in
 * HEIGHT_BANDS order. Nothing here decides a height: the band, its basis
 * and its note are the registry's own words, shown as they are.
 *
 * Honesty rules the rows keep:
 *  - only layers that are ON are listed (the legend explains what is drawn);
 *  - surface layers collapse to one count line: they are the default and
 *    listing dozens of names would bury the few that leave the ground;
 *  - "unplaced" layers (panel lists with no map geometry) are never put at
 *    a height: they get their own count line, "not on the map";
 *  - every listed layer carries its basis word (measured / modelled /
 *    propagated / declared / nominal), and the registry's note, which says
 *    when a layer is still drawn flat on the surface for now;
 *  - band ranges go through lib/units.ts (UNITS PREFERENCE), never a
 *    hardcoded "m" / "ft" string.
 *  - the section is worth drawing only when at least one ON layer sits off
 *    the surface; otherwise every drawn thing is on the ground and the
 *    section would say nothing.
 */
import { HEIGHT_BANDS, type HeightBandId, type HeightBasis, type LayerBand } from "../../../shared/heightBands";
import { fmtAltitudeCompact, fmtKm, type UnitSystem } from "./units";

export interface HeightLegendLayer {
  id: string;
  name: string;
  band?: LayerBand;
}

export interface HeightLegendEntry {
  id: string;
  name: string;
  basis: HeightBasis;
  note: string | null;
}

export interface HeightLegendRow {
  band: HeightBandId;
  label: string;
  /** the band's own limits, formatted in the viewer's unit system */
  range: string;
  /** layers listed by name (every band except surface / unplaced) */
  layers: HeightLegendEntry[];
  /** surface / unplaced / undeclared rows: how many ON layers, not names */
  count: number;
}

/** Above this the compact altitude ("106k ft") stops reading well and the
 *  range switches to a distance (km / mi). 20 km sits inside the upper
 *  atmosphere band, so flight levels stay in feet / km and orbit in mi / km. */
const COMPACT_LIMIT_M = 20_000;

/** One height in the viewer's units: compact altitude low, distance high. */
export function fmtBandHeight(m: number, system: UnitSystem): string {
  if (m === 0) return "ground";
  return Math.abs(m) < COMPACT_LIMIT_M
    ? fmtAltitudeCompact(m, system)
    : fmtKm(m / 1000, 0, system);
}

/** The band's span as one short phrase, from HEIGHT_BANDS' own limits. */
export function bandRange(id: HeightBandId, system: UnitSystem): string {
  const def = HEIGHT_BANDS.find((b) => b.id === id);
  if (!def) return "";
  switch (id) {
    case "sky": return "on the sky sphere, not a height";
    case "unplaced": return "panel lists, no map position";
    case "surface": return "on the ground or sea surface";
    case "underground": return "below the ground or sea surface";
    default:
      break;
  }
  if (def.floorM != null && def.ceilM == null) return `above ${fmtBandHeight(def.floorM, system)}`;
  if (def.floorM != null && def.ceilM != null) {
    return `${fmtBandHeight(def.floorM, system)} to ${fmtBandHeight(def.ceilM, system)}`;
  }
  return "";
}

/** Rows for the ON layers, top to bottom; [] when nothing sits off the
 *  surface (the section is then not drawn). */
export function bandLegendRows(
  layers: readonly HeightLegendLayer[],
  enabled: Readonly<Record<string, boolean>>,
  system: UnitSystem,
): HeightLegendRow[] {
  const byBand = new Map<HeightBandId, HeightLegendEntry[]>();
  let undeclared = 0;
  for (const l of layers) {
    if (!enabled[l.id]) continue;
    const b = l.band;
    if (!b || !HEIGHT_BANDS.some((d) => d.id === b.id)) { undeclared++; continue; }
    const list = byBand.get(b.id) ?? [];
    list.push({ id: l.id, name: l.name, basis: b.basis, note: b.note ?? null });
    byBand.set(b.id, list);
  }
  const offSurface = [...byBand.keys()].some((id) => id !== "surface" && id !== "unplaced");
  if (!offSurface) return [];
  const rows: HeightLegendRow[] = [];
  for (const def of HEIGHT_BANDS) {
    const list = byBand.get(def.id);
    if (!list || list.length === 0) continue;
    const collapse = def.id === "surface" || def.id === "unplaced";
    rows.push({
      band: def.id,
      label: def.label,
      range: bandRange(def.id, system),
      layers: collapse ? [] : list.slice().sort((a, b) => a.name.localeCompare(b.name)),
      count: list.length,
    });
  }
  if (undeclared > 0) {
    // an older cached registry mid-deploy: say so rather than guess a band
    rows.push({ band: "unplaced", label: "Height not declared", range: "registry row has no band yet", layers: [], count: undeclared });
  }
  return rows;
}
