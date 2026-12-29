// QC-2 airports index (human directive 2026-08-11: "the plane need to take
// off from an airport at its height and the land at an airport at the
// height we need software for that"). Loads the pruned OurAirports dataset
// (datacore/aircraft/airports_min.json — 72k open fields worldwide with
// elevations, public-domain dedication; built by scripts/build_airports.mjs)
// into a degree-grid for fast nearest-airport lookups. Lazy singleton: the
// 6.5MB JSON parses once on first use, never at server boot.

import fs from "fs";
import path from "path";
import { repoDataPath } from "./repoFiles";
import { registerHeapGauge } from "./heapDiag";
import { idleRelease } from "./idleTtl"; // memory audit 2026-11-03 A3

export interface Airport {
  id: string;            // OurAirports ident (ICAO-style where assigned)
  n: string;             // name
  la: number; lo: number;
  el: number | null;     // field elevation METERS (null = not published)
  ty: "L" | "M" | "S" | "W" | "H"; // large/medium/small/seaplane/heliport
  ic?: string;           // the code flight plans use now, where OurAirports keeps an older or own ident
}

export interface AirportMatch extends Airport { dist_km: number }

const GRID_DEG = 0.5;

let grid: Map<string, Airport[]> | null = null;
let byIdent: Map<string, Airport> | null = null;
let loadedCount = 0;
// memory audit 2026-11-03 A0: lazy dataset — loaded=false means it costs nothing yet
registerHeapGauge("airportsIndex", () => ({ entries: loadedCount, grid_cells: grid?.size ?? 0, loaded: grid !== null }));
// memory audit 2026-11-03 A3: the loaded grid is ~22 MB (measured) and only
// needed while trips/window/flight-plan code is asking — released after
// VOLTRADE_IDLE_TTL_MIN unused (idleTtl.ts); the next lookup reloads through
// loadAirports() exactly as the first one did (the gauge reads loaded:false
// in between). Every public entry point records a use.
const airportsIdle = idleRelease("airportsIndex",
  () => { grid = null; byIdent = null; loadedCount = 0; },
  () => grid !== null);

function cellKey(la: number, lo: number): string {
  return `${Math.floor(la / GRID_DEG)}|${Math.floor(lo / GRID_DEG)}`;
}

/** Records a use, loading on demand (first call, or the first after an idle release). */
function ensureLoaded(): void {
  if (!grid) loadAirports();
  else airportsIdle.touch();
}

export function loadAirports(jsonPath?: string): number {
  airportsIdle.touch();
  if (grid) return loadedCount;
  // repoDataPath (R14 class): dev reads the repo tree, Railway reads the
  // dist/ copy the build ships — never a bare cwd join.
  const p = jsonPath || repoDataPath(path.join("datacore", "aircraft", "airports_min.json"));
  try {
    const d = JSON.parse(fs.readFileSync(p, "utf-8"));
    grid = new Map();
    byIdent = new Map();
    for (const a of d.airports || []) {
      const k = cellKey(a.la, a.lo);
      const arr = grid.get(k) || [];
      arr.push(a);
      grid.set(k, arr);
      if (a.id) byIdent.set(String(a.id).toUpperCase(), a);
    }
    // KDJT is Palm Beach, which the list still calls KPBI: an ident always wins over a second code
    for (const a of d.airports || []) if (a.ic && !byIdent.has(a.ic)) byIdent.set(a.ic, a);
    loadedCount = (d.airports || []).length;
  } catch (e: any) {
    console.error("[airports] load:", e?.message || e);
    grid = new Map(); // degrade to no-matches, never throw at call sites
    byIdent = new Map();
    loadedCount = 0;
  }
  return loadedCount;
}

export function haversineKm(la1: number, lo1: number, la2: number, lo2: number): number {
  const R = 6371;
  const dLa = (la2 - la1) * Math.PI / 180;
  const dLo = (lo2 - lo1) * Math.PI / 180;
  const a = Math.sin(dLa / 2) ** 2
    + Math.cos(la1 * Math.PI / 180) * Math.cos(la2 * Math.PI / 180) * Math.sin(dLo / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

/** Nearest open airport within maxKm (default 6 — generous for big fields'
 *  reference-point offset, tight enough to reject mid-route points).
 *  `types` restricts matches (fixed-wing trips shouldn't "land" at a
 *  heliport by proximity accident — pass ["L","M","S","W"]). */
export function nearestAirport(
  la: number, lo: number, maxKm = 6,
  types?: ReadonlyArray<Airport["ty"]>,
): AirportMatch | null {
  ensureLoaded();
  if (!grid || !Number.isFinite(la) || !Number.isFinite(lo)) return null;
  const span = Math.ceil(maxKm / 111 / GRID_DEG) + 1;
  const cla = Math.floor(la / GRID_DEG), clo = Math.floor(lo / GRID_DEG);
  let best: AirportMatch | null = null;
  for (let dy = -span; dy <= span; dy++) {
    for (let dx = -span; dx <= span; dx++) {
      const arr = grid.get(`${cla + dy}|${clo + dx}`);
      if (!arr) continue;
      for (const a of arr) {
        if (types && !types.includes(a.ty)) continue;
        const d = haversineKm(la, lo, a.la, a.lo);
        if (d <= maxKm && (!best || d < best.dist_km)) best = { ...a, dist_km: +d.toFixed(2) };
      }
    }
  }
  return best;
}

/** Exact lookup by OurAirports ident or the airport's current code (ICAO code where one is assigned, e.g.
 *  "KSFO"; FAA LID for small US fields). FLIGHT PROGRAM 2026-09-28: resolves
 *  the departure/arrival aerodromes named in FAA SWIM flight plans. */
export function airportByIdent(id: string): Airport | null {
  ensureLoaded();
  if (!byIdent || !id) return null;
  return byIdent.get(id.trim().toUpperCase()) || null;
}

/** The position of every large and medium airport (the fields airline,
 *  cargo and business traffic uses) — a static stand-in for "where aircraft
 *  are" for a caller that has no live answer yet (sweepFailover.ts orders
 *  its first discs by it). Returns [] when the dataset cannot be read. */
export function majorAirportPoints(): Array<{ lat: number; lon: number; large: boolean }> {
  ensureLoaded();
  const out: Array<{ lat: number; lon: number; large: boolean }> = [];
  if (!grid) return out;
  for (const cell of Array.from(grid.values())) {
    for (const a of cell) {
      if (a.ty === "L" || a.ty === "M") out.push({ lat: a.la, lon: a.lo, large: a.ty === "L" });
    }
  }
  return out;
}

/** test hook */
export function _resetAirports(): void { grid = null; byIdent = null; loadedCount = 0; }
