// bases - measured cloud bases from the world's airports (server/airportWx.ts,
// GET /api/data/cloud-bases) spread over the ground around each one.
//
// An airport measures the sky above itself. How far that holds depends on the
// day, so its word fades: full within 15 km, half at about 50, gone at 90.
// Past that the drawing uses an estimate and shows it softer.
//
// Most US airports measure with a laser that stops at 12,000 ft: "clear" there
// means no cloud BELOW that. So a clear report never removes high cloud.
// Not for flying. Pure.

import { dirOf, kmBetween, type V3 } from "./geo.ts";
import type { BaseField } from "./satellites.ts";
import { M_PER_FT } from "../units.ts";

/** id, lat, lon, base in ft above the airport (null = none reported), cover code, airport's height in m, time (ms) */
export type BaseRow = [string, number, number, number | null, string | null, number, number];
export interface BaseReport { time: number; rows: BaseRow[]; error?: string | null }
export interface Station { id: string; dir: V3; lat: number; lon: number; baseFt: number | null; cover: string | null; baseM: number | null; atMs: number }

export const BASE_REACH = { full: 15, half: 50, none: 90 } as const;
/** a report older than this says nothing about the sky now */
export const BASE_MAX_AGE_MS = 100 * 60_000;

export const stationsOf = (r: BaseReport, nowMs: number): Station[] => r.rows
  .filter((x) => nowMs - x[6] < BASE_MAX_AGE_MS && Number.isFinite(x[1]) && Number.isFinite(x[2]))
  .map(([id, lat, lon, ft, cover, elev, at]) => ({ id, lat, lon, dir: dirOf(lon, lat), baseFt: ft, cover, baseM: ft == null ? null : elev + ft * M_PER_FT, atMs: at }));

/** 1 at the airport to 0 at the end of its reach */
export const trustAt = (km: number): number => { const t = Math.min(1, Math.max(0, (BASE_REACH.none - km) / (BASE_REACH.none - BASE_REACH.full))); return t * t * (3 - 2 * t); };

/** Every airport in reach, weighed by nearness. Cells of one degree keep the search short. */
export function baseField(stations: readonly Station[]): BaseField {
  const cells = new Map<number, Station[]>(), key = (x: number, y: number): number => y * 1000 + ((x % 360) + 360) % 360;
  for (const s of stations) if (s.baseM != null) { const k = key(Math.floor(s.lon), Math.floor(s.lat)), c = cells.get(k); if (c) c.push(s); else cells.set(k, [s]); }
  return (lon, lat) => {
    const d = dirOf(lon, lat), y0 = Math.floor(lat), x0 = Math.floor(lon), wide = Math.min(4, Math.ceil(0.85 / Math.max(0.1, Math.cos((lat * Math.PI) / 180))));
    let sum = 0, w = 0, best = 0;
    for (let y = y0 - 1; y <= y0 + 1; y++) for (let x = x0 - wide; x <= x0 + wide; x++) {
      const c = cells.get(key(x, y));
      if (c) for (const s of c) { const km = kmBetween(d, s.dir), t = trustAt(km); if (t > 0) { const k = t / (4 + km * km * 0.05); sum += s.baseM! * k; w += k; if (t > best) best = t; } }
    }
    return w > 0 ? { base: sum / w, trust: best } : null;
  };
}

/** The airport that speaks for a spot, whatever it reports (also "no cloud below 12,000 ft"). */
export function nearestStation(stations: readonly Station[], lon: number, lat: number): { station: Station; km: number } | null {
  const d = dirOf(lon, lat);
  let best: Station | null = null, km: number = BASE_REACH.half;
  for (const s of stations) { if (Math.abs(s.lat - lat) > 0.6) continue; const k = kmBetween(d, s.dir); if (k < km) { km = k; best = s; } }
  return best ? { station: best, km } : null;
}
