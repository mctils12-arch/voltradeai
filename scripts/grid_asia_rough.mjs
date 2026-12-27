#!/usr/bin/env node
// The backbone of Russia, Iran, Iraq, the Gulf and Central Asia for zooms 0-3.
//
// No OSM extract of these countries is within reach of the build (see
// build_grid_asia_far.sh), but MapYourGrid's site publishes a simplified world
// picture of OSM's lines. Its 310 kV-and-up set is drawn here, at the zooms where
// its simplification does not show: measured against OSM's own lines in India and
// Japan, 91-93% of it runs within about 6 km of a real one, a pixel or so below zoom 4.
// On the map at zoom 4.8 it sat visibly beside them, so it is not in the file from 4.
// The source gives a voltage band, not the line's voltage, so none is written: the
// click card says the line has no voltage tag instead of naming a wrong one.
//
//   node scripts/grid_asia_rough.mjs <power_lines_high.geojson> <out.ndjson>
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Coverage, inRing, lengthKm, missingParts } from "./grid_overview_fill.mjs";

export const ROUGH_COUNTRIES = ["RUS", "IRN", "IRQ", "SAU", "ARE", "QAT", "KWT", "OMN", "YEM", "JOR", "SYR", "LBN", "ISR", "PSX", "KAZ", "UZB", "TKM", "KGZ", "TJK", "AFG", "ARM", "AZE"];
/** where the full lines are drawn already: the China box and Pakistan's (w, s, e, n) */
const FULL = [[73.5, 18, 135.1, 53.6], [60.8, 23.7, 77.8, 37.1]];
export const ROUGH_MAXZOOM = 3;

export function roughArea(world, isoOf) {
  const rings = [];
  for (const f of world.features) {
    if (!ROUGH_COUNTRIES.includes(isoOf(f))) continue;
    for (const poly of f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates) {
      const r = poly[0], xs = r.map((p) => p[0]), ys = r.map((p) => p[1]);
      rings.push({ r, b: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)] });
    }
  }
  const box = (p, b) => p[0] >= b[0] && p[0] <= b[2] && p[1] >= b[1] && p[1] <= b[3];
  return (p) => !FULL.some((b) => box(p, b)) && rings.some(({ r, b }) => box(p, b) && inRing(p, r));
}

function main([src, dst]) {
  const world = JSON.parse(readFileSync(path.join(import.meta.dirname, "..", "datacore", "boundaries", "ne_110m_admin0.json"), "utf8"));
  const wanted = roughArea(world, (f) => ISO(f.properties)), walker = new Coverage(10000);
  const cover = { walk: (c) => walker.walk(c), has: (p) => !wanted(p) };
  const out = []; let km = 0;
  for (const f of JSON.parse(readFileSync(src, "utf8")).features) for (const line of f.geometry.coordinates) for (const coordinates of missingParts(line, 310000, cover, { minKm: 0.5 })) {
    km += lengthKm(coordinates);
    out.push(JSON.stringify({ type: "Feature", tippecanoe: { maxzoom: ROUGH_MAXZOOM }, properties: { power: "line", rough: 1, v: 310000, t: 1 }, geometry: { type: "LineString", coordinates } }));
  }
  writeFileSync(dst, out.join("\n") + "\n");
  console.log(`simplified backbone: ${out.length} lines, ${Math.round(km)} km`);
}
const ISO = (p) => p.iso3 ?? p.ISO_A3 ?? p.ADM0_A3 ?? p.adm0_a3;
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main(process.argv.slice(2));
