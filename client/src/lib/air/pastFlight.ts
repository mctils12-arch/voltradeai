// pastFlight.ts: one flight a plane has flown, as the map and the card show it (2026-12-28).
//
// Mike: "when I click on a past flight it get weird it should just show me the past flight not what it
// currently doing". Picking a row switches the whole map to that flight (datamap.tsx openPastFlight): its own
// track, the plane where it was at the time bar's moment, its own number, height and speed, and the recorded
// planes around it (pastSky.ts). This file is the pure half: the list's rows, the recorded track as the track
// model reads it, and what is said where the record has a hole. Nothing here fills a hole.
//
// Two records. adsb.lol's daily archive holds the flight gate to gate (server/pastSky.ts); a day it does not
// have yet falls back to our own archive (server/aircraftTrips.ts), a position every few minutes.

import { FLIGHT_SPLIT_GAP_SEC, type RawTrackPoint } from "./trackModel.ts";
import type { TripLike } from "../detailCard.ts";

export interface PastAirport { id?: string | null; name?: string | null }

/** one row of the flight log, whichever record it came from */
export interface FlightRow {
  /** the row's key, and the moment its line names: the takeoff */
  start_t: number;
  end_t: number;
  duration_s: number;
  callsigns: string[];
  from: PastAirport | null;
  to: PastAirport | null;
  /** the ground at that end was not recorded, and no airport is known for it */
  startMissing: boolean;
  endMissing: boolean;
  source: "recorded" | "own";
}

interface OwnTrip extends TripLike { callsigns?: (string | null)[] | null }
interface RecordedFlight {
  from_t: number; to_t: number; takeoff_t: number; landing_t: number; callsign?: string | null;
  from_airport: PastAirport | null; to_airport: PastAirport | null; start_seen: boolean; end_seen: boolean;
}
export interface PastFlightsAnswer { recorded?: boolean; status?: string; flights?: RecordedFlight[] }

/** the name people use for an airport: "KMIA" is MIA. A made-up record id ("US-12876") is no name. */
export function airportCode(a: PastAirport | null | undefined): string | null {
  const id = (a?.id ?? "").trim().toUpperCase();
  if (!/^[A-Z0-9]{3,4}$/.test(id)) return null;
  return /^K[A-Z]{3}$/.test(id) ? id.slice(1) : id;
}

/** "MIA to LGA"; with one end known "From MIA" / "To LGA"; with none, the flight's number says more */
export function flightRoute(r: Pick<FlightRow, "from" | "to" | "callsigns">): string {
  const a = airportCode(r.from), b = airportCode(r.to);
  if (a && b) return `${a} to ${b}`;
  if (a) return `From ${a}`;
  if (b) return `To ${b}`;
  return r.callsigns[0] || "Airports not recorded";
}

/** the missing part, in plain words, or null when the flight is whole */
export function flightMissing(r: Pick<FlightRow, "startMissing" | "endMissing">): string | null {
  if (r.startMissing && r.endMissing) return "Start and end not recorded";
  if (r.startMissing) return "Start not recorded";
  if (r.endMissing) return "End not recorded";
  return null;
}

/** "2 h 26 min", "42 min" */
export function flightLength(sec: number): string {
  const m = Math.max(0, Math.round(sec / 60)), h = Math.floor(m / 60);
  return h ? `${h} h${m % 60 ? ` ${m % 60} min` : ""}` : `${m} min`;
}

const names = (l: (string | null | undefined)[]): string[] => [...new Set(l.map((c) => (c || "").trim()).filter(Boolean))];

function ownRow(t: OwnTrip): FlightRow {
  const q = String(t.quality || "");
  return {
    start_t: t.start_t, end_t: t.end_t ?? t.start_t + t.duration_s, duration_s: t.duration_s, callsigns: names(t.callsigns ?? []),
    from: t.from_airport ?? null, to: t.to_airport ?? null,
    startMissing: !airportCode(t.from_airport) && (q === "partial_start" || q === "partial_both"),
    endMissing: !airportCode(t.to_airport) && (q === "signal_lost_airborne" || q === "partial_both"),
    source: "own",
  };
}
function recordedRow(f: RecordedFlight): FlightRow {
  return {
    start_t: f.takeoff_t, end_t: f.landing_t, duration_s: f.landing_t - f.takeoff_t, callsigns: names([f.callsign]),
    from: f.from_airport, to: f.to_airport,
    startMissing: !f.start_seen && !airportCode(f.from_airport), endMissing: !f.end_seen && !airportCode(f.to_airport),
    source: "recorded",
  };
}

/** Both records as one list, newest first. Where they hold the same flight the gate-to-gate one is the row: ours
 *  often joined it in mid-air, and cut one flight in two where it lost it. */
export function flightRows(own: OwnTrip[], recorded: PastFlightsAnswer | null | undefined): FlightRow[] {
  const rec = (recorded?.flights ?? []).filter((f) => f && f.landing_t > f.takeoff_t).map(recordedRow);
  // a plane is in one flight at a time: ten shared minutes, or half of a short one, are the same flight. Ours often ends
  // long after the landing, so its own length says little
  const same = (o: FlightRow) => rec.some((r) => Math.min(o.end_t, r.end_t) - Math.max(o.start_t, r.start_t) > Math.min(600, 0.5 * Math.min(o.end_t - o.start_t, r.end_t - r.start_t)));
  // a flight our own record has only just picked up read "0 min, start and end not recorded"
  const scrap = (o: FlightRow) => o.duration_s < 120 && !airportCode(o.from) && !airportCode(o.to);
  return own.filter((t) => t.is_flight !== false).map(ownRow).filter((o) => !scrap(o) && !same(o)).concat(rec).sort((a, b) => b.start_t - a.start_t);
}

// ── the flight itself ──────────────────────────────────────────────────────

/** /api/data/aircraft/past-track, as far as the map reads it */
export interface PastTrackAnswer {
  recorded?: boolean; status?: string; reason?: string; callsign?: string | null; rg?: string | null; ty?: string | null;
  points?: [number, number, number, number | null][]; gaps?: number[];
  flight?: { from_t: number; to_t: number; takeoff_t: number; landing_t: number; from_airport: PastAirport | null; to_airport: PastAirport | null } | null;
  credit?: { text: string; url: string; licence: string } | null;
}
export interface PastTrack {
  /** null height with `ground` = standing or taxiing; a `silent` pair = the edges of a hole in the record */
  points: RawTrackPoint[];
  callsign: string | null;
  type: string | null;
  takeoffT: number;
  /** one plain sentence on what the record does not hold, or null */
  note: string | null;
  credit: { text: string; url: string } | null;
}

/** the two edges of a hole: the line ends at the last position before it and starts at the first after it */
const hole = (a: RawTrackPoint, b: RawTrackPoint): RawTrackPoint[] => [
  { t: (a.t as number) + 0.4, la: a.la, lo: a.lo, silent: true }, { t: (b.t as number) - 0.4, la: b.la, lo: b.lo, silent: true }];

/** our own archive's positions, with its long silences marked the same way */
export function ownPastPoints(points: readonly RawTrackPoint[]): RawTrackPoint[] {
  const out: RawTrackPoint[] = [];
  points.forEach((p, k) => {
    const a = points[k - 1];
    if (a && (p.t as number) - (a.t as number) > FLIGHT_SPLIT_GAP_SEC) out.push(...hole(a, p));
    out.push(p);
  });
  return out;
}

/** null for anything that is not a drawable answer: the caller then asks our own archive */
export function readPastTrack(d: PastTrackAnswer | null | undefined): PastTrack | null {
  if (!d || d.recorded !== true || d.status === "none" || !Array.isArray(d.points) || d.points.length < 2 || !d.flight) return null;
  const holes = new Set(d.gaps ?? []), points: RawTrackPoint[] = [];
  d.points.forEach(([t, la, lo, al], k) => {
    const p = d.points![k - 1];
    if (p && holes.has(t)) points.push(...hole({ t: p[0], la: p[1], lo: p[2] }, { t, la, lo }));
    points.push(al == null ? { t, la, lo, al: null, ground: true } : { t, la, lo, al });
  });
  return {
    points, callsign: (d.callsign || "").trim() || null, type: d.ty || null, takeoffT: d.flight.takeoff_t, note: d.reason ?? null,
    credit: d.credit ? { text: d.credit.text, url: d.credit.url } : null,
  };
}

/** A plane on the ground sends no height: it stands at the ground's own. Unknown yet = the first or last height it
 *  sent in the air, until the ground tile is here (the caller paints again then). */
export function standOnGround(points: readonly RawTrackPoint[], groundM: (lon: number, lat: number) => number | null): RawTrackPoint[] {
  if (!points.some((p) => p.ground)) return points as RawTrackPoint[];
  const air = points.filter((p) => p.al != null), t0 = air[0]?.t ?? 0;
  const near = (t: number) => (t <= t0 ? air[0] : air[air.length - 1])?.al ?? 0;
  return points.map((p) => (p.ground ? { ...p, al: groundM(p.lo, p.la) ?? near(p.t ?? 0) } : p));
}

/** Our own feeds and archive keep a plane on the ground as height 0: marked as what it is, so that standOnGround gives it
 *  the field's height. Read as a height, a landing in Charlotte ended with 748 ft in seconds, nose down, at -3746 fpm. */
export function groundMarks(points: RawTrackPoint[]): RawTrackPoint[] {
  return points.some((p) => p.al === 0) ? points.map((p) => (p.al === 0 ? { ...p, al: null, ground: true } : p)) : points;
}

/** What was last heard at this moment: the position before it, whether the plane stood on the ground there, and
 *  whether the record is silent now. In a silence the plane is held where it was last heard, never moved along a
 *  line nobody recorded. */
export function heardAt(points: readonly RawTrackPoint[], t: number): { la: number; lo: number; al: number | null; ground: boolean; silent: boolean } | null {
  let lo = 0, hi = points.length - 1;
  if (hi < 0 || (points[0].t ?? 0) > t) return null;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if ((points[m].t ?? 0) <= t) lo = m; else hi = m; }
  if ((points[hi].t ?? 0) <= t) lo = hi;
  const silent = !!points[lo].silent;
  while (lo > 0 && points[lo].silent) lo--;
  const p = points[lo];
  return { la: p.la, lo: p.lo, al: p.al ?? null, ground: !!p.ground, silent };
}

/** [[west, south], [east, north]] of a track, the short way over the date line; null without positions */
export function trackBounds(points: readonly RawTrackPoint[]): [[number, number], [number, number]] | null {
  if (!points.length) return null;
  let w = Infinity, e = -Infinity, s = 90, n = -90, last = points[0].lo;
  for (const p of points) {
    let x = p.lo;
    while (x - last > 180) x -= 360;
    while (x - last < -180) x += 360;
    last = x;
    w = Math.min(w, x); e = Math.max(e, x); s = Math.min(s, p.la); n = Math.max(n, p.la);
  }
  return [[w, s], [e, n]];
}

export interface Free { left: number; top: number; right: number; bottom: number }
/** The camera that has the whole trip in view. `pad` is what the card and the time bar take, `clear` what stands along
 *  the edges of the rest (a phone's search field and way back, its Legend button and scale). A tilted map draws its
 *  near half larger than its far half, so the trip's middle is not the middle of its picture: on a phone Miami lay
 *  behind the time bar (seen 2026-12-28). The camera stands 1.5 map heights off, the map library's own lens. */
export function tripView(b: [[number, number], [number, number]], view: { w: number; h: number }, pad: Free, o: { pitch?: number; clear?: Free; maxZoom?: number } = {}): { center: [number, number]; zoom: number } {
  const y = (lat: number) => 0.5 - Math.log(Math.tan(Math.PI / 4 + (Math.max(-85, Math.min(85, lat)) * Math.PI) / 360)) / (2 * Math.PI);
  const c = o.clear ?? { left: 0, top: 0, right: 0, bottom: 0 }, y0 = y(b[1][1]), y1 = y(b[0][1]);
  const dx = Math.max(1e-9, (b[1][0] - b[0][0]) / 360), dy = Math.max(1e-9, y1 - y0);
  const p = ((o.pitch ?? 0) * Math.PI) / 180, D = 1.5 * Math.max(1, view.h);
  // from the middle of the free part up and down to the trip's two ends on screen: room for the tag and the plane itself
  const half = Math.max(40, view.h - pad.top - pad.bottom) / 2, up = Math.max(30, half - c.top) * 0.86, down = Math.max(30, half - c.bottom) * 0.86;
  const side = Math.max(40, (view.w - pad.left - pad.right) / 2 - Math.max(c.left, c.right)) * 0.8;
  // the same two ends on the ground, in pixels of a flat map
  const north = (up * D) / Math.max(1, D * Math.cos(p) - up * Math.sin(p)), south = (down * D) / (D * Math.cos(p) + down * Math.sin(p));
  const near = D / Math.max(1, D - south * Math.sin(p)); // how much larger the near end is drawn
  const zoom = Math.min(o.maxZoom ?? 11, Math.log2(Math.min((2 * side) / near / dx, (north + south) / dy) / 512));
  const mid = y0 + (dy * north) / (north + south);
  const lat = (Math.atan(Math.exp((0.5 - mid) * 2 * Math.PI)) * 360) / Math.PI - 90, lng = (b[0][0] + b[1][0]) / 2;
  return { center: [((lng + 540) % 360) - 180, lat], zoom: Math.max(1, zoom) };
}
