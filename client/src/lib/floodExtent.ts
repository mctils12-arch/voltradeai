// floodExtent.ts - the "Flood / water extent" layer: which NASA picture it is,
// what its colours mean and what its row says (one place for all three).
//
// 2026-12-30: NASA ended the MODIS flood picture (last day 2026-12-16; the Terra
// satellite stopped on Dec 1) and names VIIRS as its successor. Same service,
// same tile grid, same colours; read from the NOAA-20 and NOAA-21 satellites.
import type { GibsLayerSpec } from "./gibs";

export const GIBS_FLOODS: GibsLayerSpec = { layer: "VIIRS_Combined_Flood_3-Day", tileMatrixSet: "GoogleMapsCompatible_Level9", ext: "png" };

/** The picture's own classes (NASA LANCE flood product user guide, rev. F, 11 Dec 2025, table of values:
 *  1 surface water, 2 recurring flood, 3 flood, 255 insufficient data), in the colours NASA draws. */
export const FLOOD_LEGEND: ReadonlyArray<{ color: string; label: string }> = [
  { color: "#31d3f4", label: "Water that is usually there" },
  { color: "#ffff00", label: "Floods often at this time of year" },
  { color: "#ff1e1e", label: "Flood" },
  { color: "#b0b0b0", label: "Not seen (cloud)" },
];

export const FLOOD_ATTRIBUTION = "Flood/water extent (3-day) · VIIRS NOAA-20 and NOAA-21 · NASA GIBS/ESDIS (public domain)";
export const floodNote = (dateISO: string): string =>
  `Water seen by satellite in the 3 days to ${dateISO} (UTC) · NASA GIBS/VIIRS. Rivers, lakes and the sea are light blue; red is water where there usually is none. Gray was not seen, mostly for cloud`;
