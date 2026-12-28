// pastFlights.ts: recorded positions -> flights, stand to stand (2026-12-28).
//
// Used twice on the same positions: by the day-file builder, which writes every
// aircraft's flights of the day into the file (so a plane's last 30 days can be
// listed as "MIA to LGA" from 30 small reads), and by past-track for the one
// picked flight. Pure. Imports carry .ts so the builder's workers can load it.
import { ByteReader, ByteWriter, SKY_GAP_SEC, hexKey, keyHex, type SkyAlt, type SkyFix } from "./skyDay.ts";

export type CallFix = SkyFix & { c: string };
export interface PastFlight {
  /** first and last position given: leaving the stand, and stopping again */
  from_t: number; to_t: number;
  takeoff_t: number; landing_t: number;
  callsign: string;
  /** true = the record holds the ground part, not only the air */
  start_seen: boolean; end_seen: boolean;
  a: number; b: number;
}
/** on the ground this long between two times in the air = two flights */
export const TURN_SEC = 300;
/** a silence on the ground under this flight's own new callsign: the taxi out, unheard */
export const TAXI_HOLE_SEC = 45 * 60;
/** standing this long within PARKED_M = parked */
export const PARKED_SEC = 600;
export const PARKED_M = 60;
/** a silence in the cruise (an ocean, a desert) is the same flight up to this long */
export const CRUISE_HOLE_SEC = 9 * 3600;
export const LOW_FT = 6_000;

function distM(a: SkyFix, b: SkyFix): number {
  const y = (b.la - a.la) * 111_320, x = (b.lo - a.lo) * 111_320 * Math.cos((a.la * Math.PI) / 180);
  return Math.hypot(x, y);
}
/** Pure: is this silence between two airborne positions still the same flight? */
export function sameFlight(p: CallFix, q: CallFix): boolean {
  const dt = q.t - p.t;
  if (dt <= SKY_GAP_SEC) return true;
  const hi = (f: SkyFix) => typeof f.alt === "number" && f.alt > LOW_FT;
  if (dt > CRUISE_HOLE_SEC || (p.c && q.c && p.c !== q.c)) return false;
  if (!hi(p) && !hi(q)) return false;           // low, silent, low again: it landed in between
  if (dt <= 45 * 60) return true;
  const ms = distM(p, q) / dt;
  return hi(p) && hi(q) && ms > 90 && ms < 340; // it covered the distance an aircraft would
}

/** Pure: sorted positions -> flights, each from its stand to its stand where the record shows them. */
export function splitFlights(f: CallFix[]): PastFlight[] {
  const air: Array<[number, number]> = [];
  let last = -1;
  for (let k = 0; k < f.length; k++) {
    if (f[k].alt === "ground") continue;
    if (last < 0) air.push([k, k]);
    else {
      let g = -1; // first ground position since the last airborne one
      if (k > last + 1) g = last + 1;
      const split = g >= 0 ? f[k].t - f[last].t > TURN_SEC : !sameFlight(f[last], f[k]);
      if (split) air.push([k, k]); else air[air.length - 1][1] = k;
    }
    last = k;
  }
  const out: PastFlight[] = [];
  air.forEach(([i, j], n) => {
    if (f[j].t - f[i].t < 60) return; // a blip, not a flight
    const floor = n ? air[n - 1][1] + 1 : 0, ceil = n + 1 < air.length ? air[n + 1][0] - 1 : f.length - 1;
    let a = i, b = j;
    const names = new Map<string, number>();
    for (let k = i; k <= j; k++) if (f[k].c) names.set(f[k].c, (names.get(f[k].c) ?? 0) + 1);
    let callsign = "", most = 0;
    names.forEach((v, k) => { if (v > most) { most = v; callsign = k; } });
    const before = n ? f[air[n - 1][1]].c : "";
    const taxiHole = (k: number) => !!callsign && callsign !== before && f[k].c === callsign && f[k + 1].t - f[k].t <= TAXI_HOLE_SEC;
    // back over the taxi out: until the stand (a long stay), or a silence
    for (let k = i - 1, stay = i - 1; k >= floor && (f[k + 1].t - f[k].t <= PARKED_SEC || taxiHole(k)); k--) {
      if (distM(f[k], f[stay]) > PARKED_M) stay = k;
      a = k;
      if (f[stay].t - f[k].t >= PARKED_SEC) { a = stay; break; }
    }
    for (let k = j + 1, stay = j + 1; k <= ceil && f[k].t - f[k - 1].t <= PARKED_SEC; k++) {
      if (distM(f[k], f[stay]) > PARKED_M) stay = k;
      b = k;
      if (f[k].t - f[stay].t >= PARKED_SEC) { b = stay; break; }
    }
    out.push({ from_t: f[a].t, to_t: f[b].t, takeoff_t: f[i].t, landing_t: f[j].t, callsign, start_seen: a < i, end_seen: b > j, a, b });
  });
  return out;
}
/** the flight that shares the most time with [from, to] */
export function pickFlight(all: PastFlight[], from: number, to: number): PastFlight | null {
  let best: PastFlight | null = null, most = 0;
  for (const x of all) {
    const o = Math.min(to, x.to_t) - Math.max(from, x.from_t);
    if (o > most) { most = o; best = x; }
  }
  return best;
}

// ── the day file's flight list ─────────────────────────────────────────────
export const FLIGHT_SLOTS = 1024;
export const flightSlot = (hex: string): number => hexKey(hex) % FLIGHT_SLOTS;

export interface FlightEnd { la: number; lo: number; alt: SkyAlt }
export interface DayFlight {
  from_t: number; to_t: number; takeoff_t: number; landing_t: number; callsign: string;
  start_seen: boolean; end_seen: boolean;
  /** airport ident at each end, "" when it was not heard near one */
  from: string; to: string;
  /** first and last position in the air */
  start: FlightEnd; end: FlightEnd;
}
export interface HexFlights { hex: string; flags: number; flights: DayFlight[] }

const end = (f: SkyFix): FlightEnd => ({ la: f.la, lo: f.lo, alt: f.alt });
export function dayFlights(f: CallFix[]): DayFlight[] {
  return splitFlights(f).map((x) => {
    const i = f.findIndex((p) => p.t === x.takeoff_t), j = f.findIndex((p) => p.t === x.landing_t);
    return { from_t: x.from_t, to_t: x.to_t, takeoff_t: x.takeoff_t, landing_t: x.landing_t, callsign: x.callsign, start_seen: x.start_seen, end_seen: x.end_seen, from: "", to: "", start: end(f[i]), end: end(f[j]) };
  });
}

/** a flight already in the air when the record starts, or still when it ends, says nothing about a field below it */
export const CUT_SEC = 60;
const zAlt = (a: SkyAlt): number => (a === "ground" ? 0 : a == null ? 1 : Math.max(2, Math.round(a / 100) + 22));
const unAlt = (c: number): SkyAlt => (c === 0 ? "ground" : c === 1 ? null : (c - 22) * 100);
export function encodeFlights(w: ByteWriter, h: HexFlights, t0: number): void {
  w.u(hexKey(h.hex)); w.u(h.flags); w.u(h.flights.length);
  for (const x of h.flights) {
    const [a, b, c, d] = [x.from_t, x.takeoff_t, x.landing_t, x.to_t].map(Math.round);
    w.u(a - t0); w.u(b - a); w.u(c - b); w.u(d - c); w.u((x.start_seen ? 1 : 0) + (x.end_seen ? 2 : 0));
    w.s(x.callsign); w.s(x.from); w.s(x.to);
    for (const e of [x.start, x.end]) { w.z(Math.round(e.la * 1000)); w.z(Math.round(e.lo * 1000)); w.u(zAlt(e.alt)); }
  }
}
export function decodeFlights(raw: Buffer, t0: number, want: string): HexFlights | null {
  const r = new ByteReader(raw);
  while (r.more) {
    const hex = keyHex(r.u()), flags = r.u(), n = r.u(), flights: DayFlight[] = [];
    for (let k = 0; k < n; k++) {
      const from_t = t0 + r.u(), takeoff_t = from_t + r.u(), landing_t = takeoff_t + r.u(), to_t = landing_t + r.u(), g = r.u();
      const callsign = r.s(), from = r.s(), to = r.s();
      const e = (): FlightEnd => ({ la: r.z() / 1000, lo: r.z() / 1000, alt: unAlt(r.u()) });
      flights.push({ from_t, to_t, takeoff_t, landing_t, callsign, start_seen: (g & 1) === 1, end_seen: (g & 2) === 2, from, to, start: e(), end: e() });
    }
    if (hex === want) return { hex, flags, flights };
  }
  return null;
}

/** is q the rest of p? (midnight UTC cuts a flight into two days) */
export function partOfSame(p: DayFlight, q: DayFlight): boolean {
  if (p.end_seen || q.start_seen) return false;
  return sameFlight({ ...p.end, t: p.landing_t, c: p.callsign }, { ...q.start, t: q.takeoff_t, c: q.callsign });
}
/** Pure: day lists, oldest first -> one list with the flights over midnight joined */
export function joinFlights(days: DayFlight[][]): DayFlight[] {
  const out: DayFlight[] = [];
  for (const x of days.flat()) {
    const p = out[out.length - 1];
    if (p && partOfSame(p, x)) out[out.length - 1] = { ...p, to_t: x.to_t, landing_t: x.landing_t, end_seen: x.end_seen, to: x.to, end: x.end, callsign: p.callsign || x.callsign };
    else out.push(x);
  }
  return out;
}
