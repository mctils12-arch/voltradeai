// FULL-COVERAGE OVERLAYS — the environmental rasters that tint the whole map
// (Mike, Map Master Prompt Part 17, 2026-12-15: "A uniform green overlay
// covered the land with satellite off (likely soil moisture, NDVI or GEDI
// biomass). Make each full-coverage environmental layer say on its legend
// entry what it is, so it is identifiable at a glance.").
//
// One list, read by the legend's "Covering the map" section and its head
// line, so a layer that paints everything is always named where the eye
// goes first — even with the legend collapsed. The descriptions say what the
// product IS (source, quantity, cadence); they make no claim about the
// palette beyond what the layer's own legend chip already shows.

export interface FullCoverage {
  id: string;
  /** short name, as the legend chip says it */
  name: string;
  /** what it is, one line */
  what: string;
}

export const FULL_COVERAGE: readonly FullCoverage[] = [
  { id: "vegetation", name: "Vegetation (NDVI)", what: "VIIRS 8-day vegetation index — tints all land" },
  { id: "soilmoisture", name: "Soil moisture (SMAP)", what: "SMAP L4 root-zone soil moisture — tints all land" },
  { id: "ocean_salinity", name: "Ocean salinity", what: "How salty the sea surface is, NASA satellite and NOAA model estimate — tints all open water" },
  { id: "biomass", name: "Biomass density (GEDI)", what: "GEDI L4B above-ground biomass, 2019-2023 mean — tints forested land" },
  { id: "forest", name: "Forest extent (JRC)", what: "JRC forest cover 2020 — tints every forested area" },
  { id: "surfacewater", name: "Surface water (JRC)", what: "JRC water occurrence 1984-2021 — tints every lake and river" },
  { id: "aerosol", name: "Aerosol optical depth", what: "MODIS daily aerosol optical depth — tints wide areas where retrieved" },
  { id: "no2", name: "NO₂ (TROPOMI)", what: "Sentinel-5P daily nitrogen dioxide — tints wide areas" },
  { id: "so2", name: "SO₂ (OMPS)", what: "OMPS daily sulfur dioxide — tints wide areas" },
  { id: "nightlights", name: "Night lights", what: "VIIRS daily radiance — darkens and lights the whole map" },
  { id: "floods", name: "Flood/water extent", what: "MODIS 3-day water extent — tints water everywhere" },
];

/** The full-coverage overlays that are on, in list order. */
export function activeFullCoverage(enabled: Record<string, boolean | undefined>): FullCoverage[] {
  return FULL_COVERAGE.filter((f) => !!enabled[f.id]);
}

/** The legend head's line, short enough for the collapsed head: "" with
 *  none on, "covering the map: Vegetation (NDVI)", or "… Vegetation (NDVI) +2"
 *  (the open legend lists every one). */
export function fullCoverageHeadline(on: readonly FullCoverage[]): string {
  if (!on.length) return "";
  return `covering the map: ${on[0].name}${on.length > 1 ? ` +${on.length - 1}` : ""}`;
}
