// gridHandoff — one power-grid source per zoom band, so "every layer on"
// does not draw the grid ~170 times.
//
// SCALE program, human directive 2026-12-14 ("every layer on, plus 3D
// terrain, still pans and zooms smoothly … never solve it by blocking layers
// or forcing layers off"). Measured on the live site with every layer on:
// 1,014 of the map's 1,101 style layers were power grid: ~170 PMTiles
// sources (each continent's master file + one per state / province /
// country), 6 style layers each, every one loading and drawing its own
// low-zoom tiles over the same ground (research/scale_program.md,
// 2026-12-14 baseline).
//
// The data makes most of that redundant. Each continent's MASTER file
// covers all of its regions from z0 up to its own max zoom (read from the
// PMTiles headers on R2, 2026-12-14):
//   US grid_us z0-9 · Canada grid_canada z0-9 · South America
//   grid_southamerica z0-10 · Europe grid_europe z0-9 · Asia power_asia z0-8
// (2026-12-27: the first four are scripts/build_grid_overview.sh files with
// every mapped line in them; the power_us / power_europe files they replace had
// about two thirds of their line length thrown away to fit a tile size, which
// drew as loose pieces at every zoom. Asia still draws its old file, whole at
// z7-8 and thinned below, with ASIA_FAR under it at z0-6.)
// Each REGION file covers its own area from z0 up to z10-13, with the detail.
//
// The rule, per continent (MapLibre: a layer shows at minzoom <= zoom <
// maxzoom; a source with no showing layer loads no tiles):
//   · master ON  → its regions' layers start at HANDOFF = master max zoom + 1.
//     Below that the master already draws those regions from the file built
//     for that zoom; above it the regions take over with their full detail.
//   · master ON and EVERY region ON → the master also stops at HANDOFF, so the
//     two never draw the same line twice above it.
//   · master OFF → regions show from their own minzoom, as before.
// Nothing is turned off: every toggle stays on and every line is reachable by
// zooming — only duplicate draws of the same ground are removed. Overlap is
// kept wherever a region is off, so the master still fills it at every zoom.
//
// Pure (no MapLibre import) so node:test drives it.

export interface GridFamily {
  /** registry id of the continent-wide toggle */
  master: string;
  /** map source id the master draws from */
  masterSource: string;
  /** the master's PMTiles file */
  file: string;
  /** max zoom stored in that file */
  masterMaxzoom: number;
}

/** keyed by the region-code prefix scheme the registry uses */
export const GRID_FAMILIES = {
  us: { master: "powergrid", masterSource: "powergrid_us", file: "grid_us.pmtiles", masterMaxzoom: 9 },
  ca: { master: "powergrid_canada", masterSource: "powergrid_canada_src", file: "grid_canada.pmtiles", masterMaxzoom: 9 },
  sa: { master: "powergrid_southamerica", masterSource: "powergrid_southamerica_src", file: "grid_southamerica.pmtiles", masterMaxzoom: 10 },
  eu: { master: "powergrid_europe", masterSource: "powergrid_europe_src", file: "grid_europe.pmtiles", masterMaxzoom: 9 },
  as: { master: "powergrid_asia", masterSource: "powergrid_asia_src", file: "power_asia.pmtiles", masterMaxzoom: 8 },
} as const satisfies Record<string, GridFamily>;

/**
 * Asia's far-out file (2026-12-27, scripts/build_grid_asia_far.sh): the big lines
 * whole at zooms 0-6 for the countries a free OSM extract covers. It is drawn
 * UNDER power_asia, with the same toggle, and stops where power_asia is whole.
 */
export const ASIA_FAR = { source: "powergrid_asia_far", file: "grid_asia_far.pmtiles", maxzoom: 7 } as const;

export type GridFamilyKey = keyof typeof GRID_FAMILIES;

/** first zoom at which a family's regions take over from its master */
export function handoffZoom(fam: GridFamilyKey): number {
  return GRID_FAMILIES[fam].masterMaxzoom + 1;
}

/** MapLibre's own zoom ceiling: "no maxzoom" */
export const NO_MAXZOOM = 24;

export interface GridZoomPlan {
  /** extra floor for every region layer of this family (0 = none) */
  regionFloor: number;
  /** maxzoom for the master's layers (NO_MAXZOOM = draws at every zoom) */
  masterMaxzoom: number;
}

/**
 * The zoom plan for one continent from which of its toggles are on.
 * `regionsOn` / `regionsTotal` count the family's per-region toggles.
 */
export function gridZoomPlan(fam: GridFamilyKey, masterOn: boolean, regionsOn: number, regionsTotal: number): GridZoomPlan {
  if (!masterOn) return { regionFloor: 0, masterMaxzoom: NO_MAXZOOM };
  const h = handoffZoom(fam);
  const allRegions = regionsTotal > 0 && regionsOn >= regionsTotal;
  return { regionFloor: h, masterMaxzoom: allRegions ? h : NO_MAXZOOM };
}

/** a region layer's zoom range: its own minzoom, raised to the floor */
export function regionLayerZoom(ownMinzoom: number | undefined, plan: GridZoomPlan): [number, number] {
  return [Math.max(ownMinzoom ?? 0, plan.regionFloor), NO_MAXZOOM];
}

/** a master layer's zoom range: its own minzoom, capped by the plan.
 *  A master layer whose own minzoom is at or above the cap would never
 *  show; the regions cover that band (they are all on), so it stays hidden. */
export function masterLayerZoom(ownMinzoom: number | undefined, plan: GridZoomPlan): [number, number] {
  // min clamped to max (an empty band) rather than min > max, which MapLibre
  // does not promise to accept
  return [Math.min(ownMinzoom ?? 0, plan.masterMaxzoom), plan.masterMaxzoom];
}

/** the family a per-region registry id belongs to (null for masters, HIFLD
 *  and anything else). US states are `powergrid_<2>`; the others carry their
 *  family prefix: `powergrid_ca_on`, `powergrid_as_gcc`. */
export function regionFamily(id: string): GridFamilyKey | null {
  const m = /^powergrid_(?:(ca|sa|eu|as)_[a-z]{2,3}|([a-z]{2}))$/.exec(id);
  if (!m) return null;
  return (m[1] as GridFamilyKey | undefined) ?? (m[2] ? "us" : null);
}

/**
 * Which OSM grid sources draw ANY layer at `zoom`, given the enabled
 * registry ids and every id the registry lists — the structural budget the
 * all-layers regression guard pins (gridHandoff.test.ts). Uses the lowest
 * own-minzoom of the six sublayers (hv: none), so "draws" means "its source
 * loads tiles at this zoom".
 */
export function gridSourcesDrawing(enabled: Iterable<string>, registryIds: Iterable<string>, zoom: number): string[] {
  const on = new Set(enabled);
  const all = [...registryIds];
  const out: string[] = [];
  for (const fam of Object.keys(GRID_FAMILIES) as GridFamilyKey[]) {
    const f = GRID_FAMILIES[fam];
    const total = all.filter((id) => regionFamily(id) === fam).length;
    const regions = [...on].filter((id) => regionFamily(id) === fam);
    const plan = gridZoomPlan(fam, on.has(f.master), regions.length, total);
    if (on.has(f.master)) {
      const [lo, hi] = masterLayerZoom(undefined, plan);
      if (zoom >= lo && zoom < hi) out.push(f.masterSource);
    }
    for (const id of regions) {
      const [lo, hi] = regionLayerZoom(undefined, plan);
      if (zoom >= lo && zoom < hi) out.push(id);
    }
  }
  return out;
}
