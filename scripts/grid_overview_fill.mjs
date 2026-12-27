#!/usr/bin/env node
// GRID OVERVIEW, optional step between 1 and 2: the parts of a second source's
// lines that the region files do NOT have.
//
// One region file can be short (Tennessee's was thinned when it was cut). A
// second source fills it, but only where the first has nothing: a filler line
// is cut to the stretches with no region line of its own class or a higher one
// (or one with no voltage tag) alongside, so nothing is drawn twice. A stretch
// runs on to the first point where the region's own line is beside it. No line
// is made up: every point written is a point of the second source.
//
//   node scripts/grid_overview_fill.mjs <dir> <filler-prefix> [--min-kv=100] [--within=<ring.json>] [--tol=150] [--min-km=1]
// --min-kv=all also takes lines under 100 kV and lines whose voltage is not known;
// --within keeps to one outline (scripts/grid_fill_tennessee.json).
// <dir> holds the regions' *.detail.ndjson; <filler-prefix> is the filler's own
// step 1 output, kept outside <dir>. Writes <dir>/zz_fill_<name>.{detail,trunk}.ndjson and .stats.json
import { createReadStream, createWriteStream, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
import path from "node:path";
import { pathToFileURL } from "node:url";

const M = 111320; // metres in a degree of latitude
export const tier = (v) => (v >= 230000 ? 2 : v >= 100000 ? 1 : 0);
export function lengthKm(c) {
  let s = 0;
  for (let i = 1; i < c.length; i++) s += Math.hypot((c[i][0] - c[i - 1][0]) * Math.cos(((c[i][1] + c[i - 1][1]) * Math.PI) / 360), c[i][1] - c[i - 1][1]);
  return (s * M) / 1000;
}
/** is a point inside a ring (null = no limit) */
export function inRing(p, ring) {
  if (!ring) return true;
  let odd = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if (yi > p[1] !== yj > p[1] && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) odd = !odd;
  }
  return odd;
}

/** where the region files already have a line, per class, on a grid of `tol` metres */
export class Coverage {
  constructor(tol) { this.tol = tol; this.sets = [new Set(), new Set(), new Set()]; }
  cell(p) { const y = Math.floor((p[1] * M) / this.tol), x = Math.floor((p[0] * M * Math.cos((Math.round(p[1]) * Math.PI) / 180)) / this.tol); return [x, y]; }
  /** points along a line, at most half a cell apart */
  *walk(c) {
    yield c[0];
    for (let i = 1; i < c.length; i++) {
      const n = Math.max(1, Math.ceil((lengthKm([c[i - 1], c[i]]) * 2000) / this.tol));
      for (let k = 1; k <= n; k++) yield [c[i - 1][0] + ((c[i][0] - c[i - 1][0]) * k) / n, c[i - 1][1] + ((c[i][1] - c[i - 1][1]) * k) / n];
    }
  }
  /** a line counts for its own class and those below; one with no voltage tag counts for all */
  add(c, v) { const top = v < 0 ? 2 : tier(v); for (const p of this.walk(c)) { const [x, y] = this.cell(p), k = y * 1e7 + x; for (let t = 0; t <= top; t++) this.sets[t].add(k); } }
  has(p, v) { const [x, y] = this.cell(p), s = this.sets[tier(v)]; for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) if (s.has((y + j) * 1e7 + x + i)) return true; return false; }
}

/** the stretches of `coords` with nothing in `cover` beside them, each carried on to the covered points at its ends */
export function missingParts(coords, v, cover, { minKm = 1, ring = null } = {}) {
  const pts = [...cover.walk(coords)], out = []; let run = null;
  for (let i = 0; i < pts.length; i++) {
    const open = inRing(pts[i], ring) && !cover.has(pts[i], v);
    if (open) { if (!run) run = i > 0 && inRing(pts[i - 1], ring) ? [pts[i - 1]] : []; run.push(pts[i]); }
    else if (run) { if (inRing(pts[i], ring)) run.push(pts[i]); out.push(run); run = null; }
  }
  if (run) out.push(run);
  return out.filter((l) => l.length > 1 && lengthKm(l) >= minKm).map(straighten);
}
/** drop the points `walk` put in between: those on the straight line between their neighbours */
function straighten(l) {
  const out = [l[0]];
  for (let i = 1; i < l.length - 1; i++) {
    const a = out[out.length - 1], b = l[i], c = l[i + 1];
    const cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (Math.abs(cross) > 1e-9 * Math.max(1e-6, Math.hypot(c[0] - a[0], c[1] - a[1]))) out.push(b);
  }
  out.push(l[l.length - 1]);
  return out.map((p) => p.map((n) => Math.round(n * 1e6) / 1e6));
}

const rows = (f) => createInterface({ input: createReadStream(f) });
async function main(argv) {
  const [dir, prefix] = argv.filter((a) => !a.startsWith("--")), opt = Object.fromEntries(argv.filter((a) => a.startsWith("--")).map((a) => a.slice(2).split("=")));
  const minV = opt["min-kv"] === "all" ? -1 : Number(opt["min-kv"] ?? 100) * 1000, minKm = Number(opt["min-km"] ?? 1);
  const ring = opt.within ? JSON.parse(readFileSync(opt.within, "utf8")).ring : null;
  const xs = ring?.map((p) => p[0]), ys = ring?.map((p) => p[1]), box = ring && [Math.min(...xs) - 0.1, Math.min(...ys) - 0.1, Math.max(...xs) + 0.1, Math.max(...ys) + 0.1];
  const near = (p) => !box || (p[0] >= box[0] && p[0] <= box[2] && p[1] >= box[1] && p[1] <= box[3]);
  const cover = new Coverage(Number(opt.tol ?? 150)), name = path.basename(prefix);
  for (const f of readdirSync(dir).filter((f) => f.endsWith(".detail.ndjson") && f !== `zz_fill_${name}.detail.ndjson`)) for await (const l of rows(path.join(dir, f))) {
    const o = JSON.parse(l), { v, power } = o.properties;
    // a street-side line with no voltage tag says nothing about a transmission line beside it
    if (o.geometry.type !== "LineString" || (v >= 0 && v < minV) || (v < 0 && power === "minor_line")) continue;
    if (!o.geometry.coordinates.some(near)) continue;
    cover.add(o.geometry.coordinates, v);
  }
  const base = path.join(dir, `zz_fill_${name}`), det = createWriteStream(`${base}.detail.ndjson`), tr = createWriteStream(`${base}.trunk.ndjson`), km = {};
  let joined = 0;
  for await (const l of rows(`${prefix}.detail.ndjson`)) {
    const o = JSON.parse(l), v = o.properties.v; if (o.geometry.type !== "LineString" || v < minV) continue;
    for (const coordinates of missingParts(o.geometry.coordinates, v, cover, { minKm, ring })) {
      joined++; const cls = ["low", "mv", "hv"][tier(v)]; km[cls] = (km[cls] || 0) + lengthKm(coordinates);
      const { power, name: n, operator, voltage, source } = o.properties, geometry = { type: "LineString", coordinates };
      det.write(JSON.stringify({ type: "Feature", properties: o.properties, geometry }) + "\n");
      if (v >= 100000) tr.write(JSON.stringify({ type: "Feature", properties: { power, name: n, operator, voltage, source, v, t: 1 }, geometry }) + "\n");
    }
  }
  det.end(); tr.end(); for (const k in km) km[k] = Math.round(km[k]);
  writeFileSync(`${base}.stats.json`, JSON.stringify({ file: `${name}.pmtiles (only where the region files have no line)`, joined, km }));
  console.log(`filled from ${name}: ${joined} stretches, km ${JSON.stringify(km)}`);
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main(process.argv.slice(2));
