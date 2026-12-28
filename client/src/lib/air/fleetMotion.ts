// EVERY OTHER PLANE KEEPS MOVING, TOO (owner, 2026-12-28; the tapped one has planeMotion). Until now a feed answer put
// each plane down where it had BEEN up to a minute earlier, glided it for 25 s and froze it, and the next answer moved
// it in one step. Now each is flown on from its own report, at that report's own time, by gapFlight's rules, and a new
// report is closed on over a few seconds instead of jumped to. One that drops out of the answers flies on until its
// report is 2 minutes old, then it goes.
//
// COST: one pass per answer and one per step (300 ms) over the planes held; nothing per frame. The map's own shader
// carries each plane along its line between two steps. No DOM, no map, no clock of its own.

import { reckonLimitSec } from './planeMotion.js';
import { glideDegPerSec } from './airGlide.js';
import { groundSeconds, heightAfter, secondsToField, usableClimb } from './gapFlight.js';
import { distMeters } from './trackModel.js';

export interface FleetRow {
  icao24?: string | null; lon: number; lat: number; altitude_m?: number | null; heading?: number | null;
  velocity_ms?: number | null; vertical_rate_ms?: number | null; on_ground?: boolean | null; seen_pos?: number | null;
  /** carried on without a report in the newest answer */
  gap?: boolean;
}

/** A feed answer as the page gets it: more fields than these, passed on untouched. */
export type LiveAirRow = FleetRow & Record<string, unknown>;
export interface LiveAirAnswer { aircraft?: LiveAirRow[]; global?: unknown; time?: unknown }

/** a correction never takes longer, and one that would is closed in FLEET_CATCHUP_SEC */
export const FLEET_EASE_MAX_SEC = 12;
export const FLEET_EASE_MIN_SEC = 1.5;
export const FLEET_CATCHUP_SEC = 4;
/** farther off than this it is put there at once */
export const FLEET_SNAP_M = 60_000;
/** not drawn for this long (hidden tab, far zoom): put there at once */
export const FLEET_STALE_MS = 2_000;

interface Craft<T> {
  row: T;
  lon: number; lat: number; altM: number | null;
  dLon: number; dLat: number; climb: number;
  /** when the report was true, ms in the caller's monotonic clock */
  atMs: number;
  limitSec: number; touchSec: number;
  offLon: number; offLat: number; offAlt: number; easeFrom: number; easeMs: number;
  answer: number;
}
export interface FleetAt { lon: number; lat: number; altM: number | null; ageSec: number }

const lonDiff = (a: number, b: number): number => { const d = a - b; return d > 180 ? d - 360 : d < -180 ? d + 360 : d; };

/** Ships run on the same rules, slower and for longer (lib/vesselMotion). */
export interface FleetRules<T> { limitSec: (r: T, moves: boolean) => number; easeMaxSec: number; catchupSec: number }

export class FleetMotion<T extends FleetRow = FleetRow> {
  constructor(private readonly rules: FleetRules<T> = { limitSec: (r, moves) => reckonLimitSec(r.velocity_ms, moves), easeMaxSec: FLEET_EASE_MAX_SEC, catchupSec: FLEET_CATCHUP_SEC }) {}
  private readonly held = new Map<string, Craft<T>>();
  private answer = 0;
  private drawnMs = -Infinity;

  get size(): number { return this.held.size; }
  clear(): void { this.held.clear(); this.drawnMs = -Infinity; }
  /** the planes were put on the screen at this time */
  drawn(nowMs: number): void { this.drawnMs = nowMs; }

  private place(c: Craft<T>, nowMs: number, out: FleetAt): FleetAt {
    const age = Math.max(0, (nowMs - c.atMs) / 1000), t = Math.min(age, c.limitSec), s = groundSeconds(t, c.touchSec);
    const u = c.easeMs > 0 ? Math.min(1, Math.max(0, (nowMs - c.easeFrom) / c.easeMs)) : 1, e = 1 - u * u * (3 - 2 * u);
    out.lon = c.lon + c.dLon * s + c.offLon * e;
    out.lat = c.lat + c.dLat * s + c.offLat * e;
    out.altM = c.altM == null ? null : heightAfter(c.altM, c.climb, t, c.touchSec) + c.offAlt * e;
    out.ageSec = age;
    return out;
  }

  /**
   * A feed answer. `ageMs` = how old a row's report is now (null = not said: taken as now). `fieldAt` = the ground's
   * height, asked only for planes coming down that could reach it. `carry` = keep the ones this answer no longer has.
   * Returns the rows to draw: the answer's own, then the carried ones.
   */
  take(rows: readonly T[], nowMs: number, o: {
    ageMs: (r: T) => number | null; fieldAt?: (lon: number, lat: number) => number | null; carry: boolean;
  }): T[] {
    const n = ++this.answer, fresh = nowMs - this.drawnMs <= FLEET_STALE_MS, was: FleetAt = { lon: 0, lat: 0, altM: null, ageSec: 0 };
    const out: T[] = rows as T[];
    for (const r of rows) {
      const id = r?.icao24; if (!id || !Number.isFinite(r.lon) || !Number.isFinite(r.lat)) continue;
      const atMs = nowMs - Math.max(0, o.ageMs(r) ?? 0), c = this.held.get(id);
      if (c) {
        c.answer = n;
        // the same report again keeps its first time (an answer's clock is whole seconds); an older one is no news
        if ((r.lon === c.lon && r.lat === c.lat && c.limitSec > 0) || atMs < c.atMs - 500) { c.row = r; continue; }
        this.place(c, nowMs, was);
      }
      const v = glideDegPerSec(r.lat, r.heading, r.velocity_ms, r.on_ground), age = (nowMs - atMs) / 1000;
      let limitSec = this.rules.limitSec(r, v != null);
      if (!c && age > limitSec) limitSec = 0; // first seen already too old: drawn where it was
      const climb = limitSec > 0 ? usableClimb(r.vertical_rate_ms, r.on_ground) : 0;
      const altM = r.on_ground ? 0 : r.altitude_m ?? null;
      let touchSec = Infinity;
      if (climb < 0 && altM != null && altM + climb * limitSec < 5000 && o.fieldAt) {
        touchSec = secondsToField(altM, climb, o.fieldAt(r.lon + v!.dLon * limitSec, r.lat + v!.dLat * limitSec));
        if (touchSec < limitSec) touchSec = secondsToField(altM, climb, o.fieldAt(r.lon + v!.dLon * touchSec, r.lat + v!.dLat * touchSec));
      }
      const next = c ?? ({} as Craft<T>); // the same record for as long as the plane is held: nothing for the browser to clear away
      next.row = r; next.lon = r.lon; next.lat = r.lat; next.altM = altM; next.dLon = v?.dLon ?? 0; next.dLat = v?.dLat ?? 0; next.climb = climb;
      next.atMs = atMs; next.limitSec = limitSec; next.touchSec = touchSec;
      next.offLon = next.offLat = next.offAlt = 0; next.easeFrom = nowMs; next.easeMs = 0; next.answer = n;
      if (c && fresh) {
        const to = this.place(next, nowMs, SCRATCH), gap = distMeters(was.lat, was.lon, to.lat, to.lon);
        if (gap < FLEET_SNAP_M) {
          next.offLon = lonDiff(was.lon, to.lon); next.offLat = was.lat - to.lat;
          next.offAlt = was.altM != null && to.altM != null && !r.on_ground ? was.altM - to.altM : 0;
          const speed = limitSec > 0 ? r.velocity_ms ?? 0 : 0;
          // slow enough that a plane that got ahead of itself waits, and never flies backward
          const sec = speed > 0 ? (2 * gap) / speed : FLEET_EASE_MIN_SEC;
          next.easeMs = 1000 * (sec > this.rules.easeMaxSec ? this.rules.catchupSec : Math.max(FLEET_EASE_MIN_SEC, sec));
        }
      }
      if (!c) this.held.set(id, next);
    }
    let all = out;
    this.held.forEach((c, id) => {
      if (c.answer === n) return;
      const age = (nowMs - c.atMs) / 1000;
      if (!o.carry || !(c.limitSec > 0) || c.row.on_ground || age >= c.limitSec) { this.held.delete(id); return; }
      if (all === out) all = out.slice();
      const newest = rows.length ? o.ageMs({ ...c.row, seen_pos: 0 }) : null;
      all.push({ ...c.row, gap: true, seen_pos: Math.max(0, age - (newest ?? 0) / 1000) }); // as old as it is, in this answer's own clock
    });
    return all;
  }

  /** It goes no farther than this many seconds from its report. */
  stopAfter(id: string, sec: number): void { const c = this.held.get(id); if (c && sec < c.limitSec) c.limitSec = sec; }
  /** How long it is carried on, s; 0 = it stands. */
  limitOf(id: string): number { return this.held.get(id)?.limitSec ?? 0; }

  rowOf(id: string): T | undefined { return this.held.get(id)?.row; }

  /** Where a plane is drawn now; null = not held. */
  at(id: string | null | undefined, nowMs: number, out: FleetAt = { lon: 0, lat: 0, altM: null, ageSec: 0 }): FleetAt | null {
    const c = id ? this.held.get(id) : undefined;
    return c ? this.place(c, nowMs, out) : null;
  }

  /** The row where it is drawn now (the same row when it is not held). */
  placed(r: T, nowMs: number): T {
    const p = this.at(r.icao24, nowMs, SCRATCH);
    return p ? { ...r, lon: wrap(p.lon), lat: p.lat, ...(r.on_ground || p.altM == null ? {} : { altitude_m: p.altM }) } : r;
  }
}
const SCRATCH: FleetAt = { lon: 0, lat: 0, altM: null, ageSec: 0 };
const wrap = (x: number): number => (x > 180 ? x - 360 : x < -180 ? x + 360 : x);
