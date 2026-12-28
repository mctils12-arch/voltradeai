#!/usr/bin/env node
/**
 * landing_world_build.mjs: the outline map behind the landing page's stocks
 * section (client/public/landing/world.json).
 *
 * Source: Natural Earth 1:50m land and countries (public domain), as packed by
 * the npm package world-atlas@2. It is a build-time input only, so it is not a
 * dependency of the site: point --atlas at a folder holding land-50m.json and
 * countries-50m.json, and --topojson at a topojson-client build.
 *
 * Kept small on purpose (a visitor downloads it once): points closer than TOL
 * degrees to a straight line go, as do islands under MIN_AREA square degrees.
 * Antarctica is left out: this flat map ends at 57 south, below every city it
 * joins. Coordinates are tenths of a degree, each point stored as the step
 * from the one before: { land: [ring, ...], borders: [line, ...] }.
 *
 *   node scripts/landing_world_build.mjs --atlas DIR --topojson DIR
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const TOL = 0.14, MIN_AREA = 0.6, SOUTH = -57;
const arg = (n) => process.argv[process.argv.indexOf(n) + 1];
const { feature, mesh } = await import(pathToFileURL(path.resolve(arg("--topojson"), "src/index.js")).href);
const read = (f) => JSON.parse(fs.readFileSync(path.join(arg("--atlas"), f), "utf8"));

/** Ramer-Douglas-Peucker on [lon, lat] points. */
function thin(pts, tol) {
  if (pts.length < 3) return pts;
  const keep = new Uint8Array(pts.length); keep[0] = keep[pts.length - 1] = 1;
  const stack = [[0, pts.length - 1]];
  while (stack.length) {
    const [a, b] = stack.pop();
    const [x0, y0] = pts[a], dx = pts[b][0] - x0, dy = pts[b][1] - y0, len = Math.hypot(dx, dy);
    let far = -1, at = 0;
    for (let i = a + 1; i < b; i++) {
      const px = pts[i][0] - x0, py = pts[i][1] - y0;
      const d = len < 1e-9 ? Math.hypot(px, py) : Math.abs(px * dy - py * dx) / len;
      if (d > far) { far = d; at = i; }
    }
    if (far > tol) { keep[at] = 1; stack.push([a, at], [at, b]); }
  }
  return pts.filter((_, i) => keep[i]);
}
/** A shape that crosses the date line (eastern Russia, Fiji) jumps from 180 to
 *  -180 in the source. Carried on past 180 instead, it draws as one shape. */
function unwrap(pts) {
  let turn = 0;
  return pts.map(([lon, lat], i) => {
    if (i) { const step = lon - pts[i - 1][0]; if (step > 180) turn -= 360; else if (step < -180) turn += 360; }
    return [lon + turn, lat];
  });
}
const area = (r) => Math.abs(r.reduce((s, p, i) => { const q = r[(i + 1) % r.length]; return s + p[0] * q[1] - q[0] * p[1]; }, 0)) / 2;
/** tenths of a degree, first point absolute, then steps; repeats dropped */
function pack(pts) {
  const out = []; let px = 0, py = 0;
  pts.forEach(([lon, lat], i) => {
    const x = Math.round(lon * 10), y = Math.round(lat * 10);
    if (i && x === px && y === py) return;
    out.push(x - px, y - py); px = x; py = y;
  });
  return out;
}

const landTopo = read("land-50m.json"), cTopo = read("countries-50m.json");
const geo = feature(landTopo, landTopo.objects.land);
const polys = (geo.features ?? [geo]).flatMap((f) => f.geometry.type === "Polygon" ? [f.geometry.coordinates] : f.geometry.coordinates);
const land = polys.flat()
  .filter((r) => Math.max(...r.map((p) => p[1])) > SOUTH).map(unwrap).filter((r) => area(r) >= MIN_AREA)
  .map((r) => pack(thin(r, TOL))).filter((r) => r.length >= 8);
const borders = mesh(cTopo, cTopo.objects.countries, (a, b) => a !== b).coordinates
  .map((l) => pack(thin(unwrap(l), TOL))).filter((l) => l.length >= 4);

const out = path.join(path.dirname(fileURLToPath(import.meta.url)), "../client/public/landing/world.json");
fs.writeFileSync(out, JSON.stringify({ source: "Natural Earth 1:50m (public domain)", land, borders }));
const n = (a) => a.reduce((s, r) => s + r.length / 2, 0);
console.log(`${land.length} land rings (${n(land)} points), ${borders.length} borders (${n(borders)} points), ${fs.statSync(out).size} bytes`);
