// SHIPS KEEP MOVING, TOO (owner, 2026-12-28, on a call: "if there's ways that we can do that, like the same thing with the
// plane"). A ship stood where its last report put it, up to 20 minutes, and took the next one in a step. Now it goes on from
// its report at its own speed and course, closes on a new report over some seconds, and its card says when that is worked out.
//
// HOW LONG, measured by cutting gaps into recorded tracks (research/experiments.md, 2026-12-28). In the narrow water off
// Gothenburg, 69 ships: after 5 minutes half are within 0.34 km (standing still: 1.3), after 10 within 1.0 (2.1), and from
// about 12 minutes on standing still is the better guess. On open water a ship is within 0.3 km after 10 minutes. Fast ferries
// and pilot boats turn too often: 2 minutes. Under 1 knot it lies still: its course is noise.

import { FleetMotion, type FleetAt } from './air/fleetMotion.js';

export const SHIP_LIMIT_SEC = 600;
export const SHIP_FAST_LIMIT_SEC = 120;
export const SHIP_MIN_KT = 1;
export const SHIP_FAST_KT = 30;
/** a ship under way reports every few seconds, but our sources are read once a minute: older than this is a gap */
export const SHIP_GAP_SEC = 120;
/** at anchor or moored it reports every 3 minutes */
export const SHIP_STILL_GAP_SEC = 480;
export const SHIP_STEP_MS = 1000;
/** below this zoom a minute's sailing is a few pixels */
export const SHIP_GLIDE_MIN_ZOOM = 10;
/** ground this high is land, m: a harbor's own water can read a little above 0 */
export const SHIP_LAND_M = 5;
const KT = 0.514444, LAND_STEP_SEC = 15;

export interface MovingShip { mmsi: string; lat: number; lon: number; sog?: number | null; cog?: number | null; shiptype?: number | null; /** seconds old at the payload's time */ age?: number | null }

/** A feed answer as the page gets it: more fields than these, passed on untouched. */
export type LiveShipRow = MovingShip & Record<string, unknown>;
export interface LiveShipAnswer { vessels?: LiveShipRow[]; time?: unknown }

/** Seconds a ship is carried on from its report; 0 = it stays there. */
export function shipLimitSec(v: Pick<MovingShip, 'sog' | 'cog' | 'shiptype'>): number {
  if (v.sog == null || v.cog == null || !(v.sog >= SHIP_MIN_KT) || v.sog > 70) return 0;
  const t = v.shiptype ?? 0;
  return v.sog >= SHIP_FAST_KT || (t >= 40 && t <= 50) ? SHIP_FAST_LIMIT_SEC : SHIP_LIMIT_SEC; // 40 to 49 high-speed craft, 50 pilot boats
}

/** The line under a ship's readouts; null while its position is as good as live. */
export function shipWord(ageSec: number, limitSec: number, underWay: boolean): string | null {
  if (!(ageSec > (underWay ? SHIP_GAP_SEC : SHIP_STILL_GAP_SEC))) return null;
  return `${ageSec < limitSec ? 'Estimated, last' : 'Last known position,'} heard ${Math.round(ageSec / 60)} min ago`;
}

interface Row { icao24: string; lon: number; lat: number; heading: number | null; velocity_ms: number | null; ageMs: number; ship: MovingShip }

export class ShipMotion {
  private readonly fleet = new FleetMotion<Row>({ limitSec: (r, moves) => (moves ? shipLimitSec(r.ship) : 0), easeMaxSec: 90, catchupSec: 20 });
  private readonly spot: FleetAt = { lon: 0, lat: 0, altM: null, ageSec: 0 };

  /** A feed answer; `ageMs` = how old a ship's report is now (null = not said: it stays where it was reported).
   *  `groundAt` = the ground's height where it is known: a ship in a gap stops short of land. */
  take(ships: readonly MovingShip[], nowMs: number, ageMs: (v: MovingShip) => number | null, groundAt?: (lon: number, lat: number) => number | null): void {
    const rows: Row[] = [];
    for (const v of ships) {
      if (v?.mmsi == null) continue;
      const age = ageMs(v);
      rows.push({ icao24: String(v.mmsi), lon: v.lon, lat: v.lat, heading: age == null ? null : v.cog ?? null, velocity_ms: v.sog == null ? null : v.sog * KT, ageMs: age ?? 0, ship: v });
    }
    this.fleet.take(rows, nowMs, { ageMs: (r) => r.ageMs, carry: false });
    if (!groundAt) return;
    for (const r of rows) {
      const limit = this.fleet.limitOf(r.icao24);
      if (r.ageMs < (SHIP_GAP_SEC * 1000) / 2 || !(limit > 0)) continue;
      const rad = ((r.heading ?? 0) * Math.PI) / 180, k = (r.velocity_ms ?? 0) / 111_195, dLat = k * Math.cos(rad), dLon = (k * Math.sin(rad)) / Math.max(0.05, Math.cos((r.lat * Math.PI) / 180));
      for (let s = LAND_STEP_SEC; s <= limit; s += LAND_STEP_SEC) {
        const g = groundAt(r.lon + dLon * s, r.lat + dLat * s);
        if (g != null && g > SHIP_LAND_M) { this.fleet.stopAfter(r.icao24, s - LAND_STEP_SEC); break; }
      }
    }
  }

  drawn(nowMs: number): void { this.fleet.drawn(nowMs); }
  clear(): void { this.fleet.clear(); }
  get size(): number { return this.fleet.size; }

  /** Where a ship is drawn at a moment; null = not held. */
  at(mmsi: string, nowMs: number, out: FleetAt = this.spot): FleetAt | null { return this.fleet.at(mmsi, nowMs, out); }
  /** The same ship where it is drawn now. */
  placed<T extends MovingShip>(v: T, nowMs: number): T {
    const p = this.at(String(v.mmsi), nowMs);
    return p && (p.lon !== v.lon || p.lat !== v.lat) ? { ...v, lon: p.lon > 180 ? p.lon - 360 : p.lon < -180 ? p.lon + 360 : p.lon, lat: p.lat } : v;
  }
  word(mmsi: string, nowMs: number): string | null {
    const p = this.at(mmsi, nowMs), r = this.fleet.rowOf(mmsi);
    return p && r ? shipWord(p.ageSec, this.fleet.limitOf(mmsi), shipLimitSec(r.ship) > 0) : null;
  }
}
