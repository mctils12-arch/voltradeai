// Writes client/src/lib/gridFiles.json: for each regional power grid file its last zoom and its box (west, south, east, north),
// from datacore/dataset_manifests.json. Run after the grid files are rebuilt: node scripts/grid_files.mjs
// client/src/lib/gridSets.test.ts fails when the two differ.
import { readFileSync, writeFileSync } from "node:fs";

export function gridFiles(manifests) {
  const out = {};
  for (const [id, d] of Object.entries(manifests.datasets)) {
    if (!/^powergrid_(us|canada|southamerica|europe|asia)$/.test(id)) continue;
    for (const [stem, a] of Object.entries(d.archives ?? {})) {
      const [w, s, e, n] = a.bounds;
      out[stem.replace(/^power_/, "")] = [a.maxzoom, Math.floor(w * 100) / 100, Math.floor(s * 100) / 100, Math.ceil(e * 100) / 100, Math.ceil(n * 100) / 100];
    }
  }
  return Object.fromEntries(Object.entries(out).sort(([a], [b]) => (a < b ? -1 : 1)));
}

export const asText = (files) => `{\n${Object.entries(files).map(([k, v]) => `  ${JSON.stringify(k)}: ${JSON.stringify(v)}`).join(",\n")}\n}\n`;

if (import.meta.url === `file://${process.argv[1]}`)
  writeFileSync("client/src/lib/gridFiles.json", asText(gridFiles(JSON.parse(readFileSync("datacore/dataset_manifests.json", "utf8")))));
