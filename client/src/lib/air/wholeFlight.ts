// THE WHOLE FLIGHT OF THE SELECTED PLANE, FROM ITS DEPARTURE (2026-12-27).
//
// THE REPORT (owner): "It should show where it came from not just from where I
// clicked." Measured on production: a jet from San Francisco to Washington,
// 20 minutes from landing, had 8 fixes in our archive covering 473 s, so its
// trail began over West Virginia. Our archive holds an ordinary plane only
// while something was asking about its area.
//
// TWO SOURCES, IN THIS ORDER, AND THEY NEVER LOOK ALIKE:
//   1. RECORDED: the day as adsb.lol's receiver network heard it (GET
//      /api/data/aircraft/daytrace/:hex), used only where our own archive has
//      nothing. Real fixes: the ordinary coloured trail.
//   2. NOT RECORDED: from the departure airport along the filed route to the
//      first recorded fix. Gray and dashed, like the filed route ahead of the
//      plane (leadInRoute.ts draws it).
//
// The plane page (client/src/planeapp) draws the same two parts with the same
// rules; these are its functions on this page's types. Pure but for the fetch.

import { distMeters, FLIGHT_SPLIT_GAP_SEC, trimToCurrentFlight, trimToCurrentFlightWithAirborne, type RawTrackPoint, type TrackSample } from "./trackModel";
import type { FlightPlan, PlanPoint } from "./flightPlan";

/** a fix of the other recording is taken only where ours has none this close:
 *  two clocks side by side would draw a zigzag */
export const FILL_SEC = 90;
/** spacing kept of the day trace (it has a fix every few seconds) */
export const DAY_THIN_SEC = 20;
const CRUISE_M = 3000, SILENT_MAX_SEC = 10 * 3600;
/** a trail that starts this near the airport starts at the departure */
const AT_AIRPORT_M = 4000;
/** without filed heights the climb is drawn over this distance */
const CLIMB_M = 200_000;

/** The day trace's rows as track points, thinned to DAY_THIN_SEC. */
export function dayPoints(body: unknown): RawTrackPoint[] {
  const rows = (body as { rows?: unknown })?.rows;
  if (!Array.isArray(rows)) return [];
  const out: RawTrackPoint[] = [];
  let last = -Infinity;
  for (const r of rows) {
    if (!Array.isArray(r)) continue;
    const [t, la, lo, al] = r as [number, number, number, number | null];
    if (!Number.isFinite(t) || !Number.isFinite(la) || !Number.isFinite(lo) || t - last < DAY_THIN_SEC) continue;
    last = t;
    out.push(al != null && Number.isFinite(al) ? { t, la, lo, al } : { t, la, lo });
  }
  return out;
}

/** the server answers from memory this long (DAY_TRACE_TTL_MS in server/aircraftDayTrace.ts) */
export const DAY_HELD_MS = 10 * 60_000;
/** a hole this long between the day's last fix and our first one after it is worth a second read */
const HOLE_SEC = 180;
/** reads of one plane's day per selection: they count against a daily limit */
export const DAY_READS_MAX = 3;

/** One plane's day: its fixes, and when the server read them (ms). */
export interface DayTrace { pts: RawTrackPoint[]; at: number }

export async function loadDayTrace(hex: string, f: typeof fetch = fetch): Promise<DayTrace> {
  const r = await f(`/api/data/aircraft/daytrace/${encodeURIComponent(hex.toLowerCase())}`);
  if (!r.ok) throw new Error(`daytrace ${r.status}`);
  const body = await r.json(), at = Number((body as { at?: unknown })?.at);
  return { pts: dayPoints(body), at: Number.isFinite(at) ? at : Date.now() };
}

/** True when the day is worth reading again: it ends before our own fixes begin,
 *  as one the server read some minutes before the plane was picked does, and the
 *  server would read it afresh by now. Without this the trail kept that hole. */
export function dayTraceDue(own: readonly RawTrackPoint[], day: DayTrace, reads: number, nowMs = Date.now()): boolean {
  const end = day.pts[day.pts.length - 1]?.t as number | undefined;
  if (end == null || reads >= DAY_READS_MAX || nowMs - day.at < DAY_HELD_MS) return false;
  let before = -Infinity, after = Infinity;
  for (const p of own) { const t = p.t as number; if (t <= end) before = Math.max(before, t); else after = Math.min(after, t); }
  return after < Infinity && after - Math.max(before, end) > HOLE_SEC;
}

/** Our fixes, plus the other recording's where ours has nothing near. */
export function fillFixes(main: readonly RawTrackPoint[], extra: readonly RawTrackPoint[]): RawTrackPoint[] {
  if (!main.length) return extra.slice();
  if (!extra.length) return main.slice();
  let i = 0;
  const add = extra.filter((p) => {
    const t = p.t as number;
    while (i < main.length - 1 && Math.abs((main[i + 1].t as number) - t) <= Math.abs((main[i].t as number) - t)) i++;
    return Math.abs((main[i].t as number) - t) > FILL_SEC;
  });
  return main.concat(add).sort((a, b) => (a.t as number) - (b.t as number));
}

const mPerS = (a: RawTrackPoint, b: RawTrackPoint): number =>
  distMeters(a.la, a.lo, b.la, b.lo) / Math.max(1, Math.abs((b.t as number) - (a.t as number)));

/** Both sides of a silence are one flight when the plane was high before and
 *  after it and covered the ground between at close to its own speed: an ocean
 *  without receivers. A landing in between costs at least half an hour. */
function sameFlight(all: readonly RawTrackPoint[], i: number): boolean {
  const a = all[i - 1], b = all[i], dt = (b.t as number) - (a.t as number);
  if (!(dt > 0 && dt < SILENT_MAX_SEC) || (a.al ?? 0) < CRUISE_M || (b.al ?? 0) < CRUISE_M) return false;
  const fast = Math.max(all[i - 2] ? mPerS(all[i - 2], a) : 0, all[i + 1] ? mPerS(b, all[i + 1]) : 0);
  const v = mPerS(a, b);
  return v > Math.max(110, Math.min(fast, 300) * 0.82) && v < 350;
}

/** The newest flight from its first fix. trackModel ends a flight at any long
 *  silence; this goes on past a silence that was in the middle of it. */
export function currentFlight(raw: RawTrackPoint[]): RawTrackPoint[] {
  const all = raw.filter((p) => Number.isFinite(p.t));
  if (all.length < 2) return raw;
  let out = trimToCurrentFlightWithAirborne(all), i = all.indexOf(out[0]);
  while (i > 0 && sameFlight(all, i)) {
    const before = trimToCurrentFlight(all.slice(0, i)), k = all.indexOf(before[0]);
    if (k < 0 || k >= i) break;
    out = before.concat(out);
    i = k;
  }
  return out;
}

/** A silence too long to draw across becomes a break: the curtain ends at the
 *  last fix before it and starts at the first fix after it. */
export function breakSilences(flight: RawTrackPoint[]): RawTrackPoint[] {
  const out: RawTrackPoint[] = [];
  for (let i = 0; i < flight.length; i++) {
    const a = flight[i - 1], b = flight[i];
    if (a && (b.t as number) - (a.t as number) > FLIGHT_SPLIT_GAP_SEC) {
      out.push({ t: (a.t as number) + 1, la: a.la, lo: a.lo }, { t: (b.t as number) - 1, la: b.la, lo: b.lo });
    }
    out.push(b);
  }
  return out.length === flight.length ? flight : out;
}

/** The point `f` of the way along the great circle from a to b. */
function between(a: { lat: number; lon: number }, b: { lat: number; lon: number }, f: number): { lat: number; lon: number } {
  const r = Math.PI / 180, unit = (s: { lat: number; lon: number }) =>
    [Math.cos(s.lat * r) * Math.cos(s.lon * r), Math.cos(s.lat * r) * Math.sin(s.lon * r), Math.sin(s.lat * r)];
  const p = unit(a), q = unit(b);
  const w = Math.acos(Math.min(1, Math.max(-1, p[0] * q[0] + p[1] * q[1] + p[2] * q[2])));
  if (w < 1e-9) return { lat: a.lat, lon: a.lon };
  const k1 = Math.sin((1 - f) * w) / Math.sin(w), k2 = Math.sin(f * w) / Math.sin(w);
  const v = [0, 1, 2].map((j) => p[j] * k1 + q[j] * k2);
  return { lat: Math.atan2(v[2], Math.hypot(v[0], v[1])) / r, lon: Math.atan2(v[1], v[0]) / r };
}

/** The part before the first recorded fix: the departure airport, the filed
 *  points on the way there, the fix. Null when the recording shows the
 *  departure itself, or a take-off somewhere else (then the plan is another
 *  flight's). Every point is marked estimated, so it is drawn dashed. */
export function leadInPoints(plan: FlightPlan | null, samples: readonly TrackSample[]): PlanPoint[] | null {
  const o = plan?.origin, s = samples[0];
  if (!o || !s || s.gap || !Number.isFinite(s.altM)) return null;
  const far = distMeters(o.lat, o.lon, s.lat, s.lon);
  if (far < AT_AIRPORT_M) return null;
  const later = samples.find((x) => x.t >= s.t + 180);
  if (far > 60_000 && s.altM < 1200 && later && !later.gap && later.altM > s.altM + 150) return null;
  const pt = (lat: number, lon: number, altM: number | null, name: string | null = null): PlanPoint => ({ lat, lon, altM, altEstimated: true, name });
  // the route as filed: a re-planned one starts at the plane
  const route = plan!.originalPoints ?? plan!.points;
  const via: PlanPoint[] = [];
  let left = far;
  for (const p of route) {
    // each one nearer the plane than the last, none far to the side or past
    // it, so the line never overshoots and doubles back
    const gone = distMeters(o.lat, o.lon, p.lat, p.lon), rest = distMeters(p.lat, p.lon, s.lat, s.lon);
    if (gone < 2000 || rest < 2000 || rest >= left || gone + rest > far * 1.06 + 20_000) continue;
    via.push(pt(p.lat, p.lon, p.altM));
    left = rest;
  }
  const end = pt(s.lat, s.lon, s.altM);
  const next = via.find((p) => p.altM != null) ?? end;
  const d = distMeters(o.lat, o.lon, next.lat, next.lon);
  // no filed height near the airport: a climb, then level, never one ramp across the country
  if (d > CLIMB_M * 1.25 && (via[0] ?? end) === next) {
    const c = between(o, next, CLIMB_M / d);
    via.unshift(pt(c.lat, c.lon, next.altM));
  }
  return [pt(o.lat, o.lon, o.elevM ?? 0), ...via, end];
}
