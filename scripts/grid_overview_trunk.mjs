#!/usr/bin/env node
// GRID OVERVIEW, step 2: one drawn line per corridor for the far-out zooms (0-6).
//
// A corridor often holds two to six circuits, each its own way in OSM, a few
// tens of metres apart: far below one screen pixel at zoom 6, yet every one is
// drawn. A line is left out of the far-out set ONLY when lines already kept, of
// the same or a higher voltage, run within a pixel of it (at zoom 6) along its
// whole length, so leaving it out changes no pixel's worth of the network. A
// line with any part of its own stays whole. From zoom 7 every circuit is drawn.
//
//   node scripts/grid_overview_trunk.mjs <trunk.nd> <out.nd>
import { createReadStream, createWriteStream } from "node:fs";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";

export const TRUNK_ZOOM = 6;
const CELLS = 2 ** TRUNK_ZOOM * 512 * 2; // half a pixel of a 512 px tile

export function toCells([lng, lat]) {
  const s = Math.sin((lat * Math.PI) / 180);
  return [((lng + 180) / 360) * CELLS, (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * CELLS];
}
/** the half-pixel cells a line runs through, sampled twice per cell */
export function cellsOf(coords) {
  const out = []; let last = -1;
  const put = (x, y) => { const k = Math.floor(y) * CELLS + Math.floor(x); if (k !== last) { out.push(k); last = k; } };
  let a = toCells(coords[0]); put(...a);
  for (let i = 1; i < coords.length; i++) {
    const b = toCells(coords[i]), n = Math.max(1, Math.ceil(Math.max(Math.abs(b[0] - a[0]), Math.abs(b[1] - a[1])) * 2));
    for (let k = 1; k <= n; k++) put(a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n);
    a = b;
  }
  return out;
}
const NEAR = [0, 1, -1, CELLS, -CELLS, CELLS + 1, CELLS - 1, -CELLS + 1, -CELLS - 1];

/** rows: { v, coords, raw }. Returns the rows kept, highest voltage and longest first. */
export function oneLinePerCorridor(rows) {
  const cls = (v) => (v >= 230000 ? 1 : 0); // the two classes the map draws at these zooms
  for (const r of rows) r.cells = cellsOf(r.coords);
  rows.sort((a, b) => cls(b.v) - cls(a.v) || b.cells.length - a.cells.length || b.v - a.v);
  const taken = new Set(), kept = [];
  for (const r of rows) {
    if (r.cells.every((c) => NEAR.some((d) => taken.has(c + d)))) continue;
    for (const c of r.cells) taken.add(c);
    kept.push(r);
  }
  return kept;
}

async function main([src, dst]) {
  const rows = [];
  for await (const line of createInterface({ input: createReadStream(src) })) if (line) { const f = JSON.parse(line); rows.push({ v: f.properties.v, coords: f.geometry.coordinates, raw: line }); }
  const total = rows.length, kept = oneLinePerCorridor(rows), out = createWriteStream(dst);
  for (const r of kept) out.write(r.raw + "\n");
  out.end(); console.log(`far-out set: ${kept.length} of ${total} lines (the rest run within a pixel of one of them)`);
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main(process.argv.slice(2));
