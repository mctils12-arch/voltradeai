// The owner's saved planes as one list: what each is doing now, and where it
// has been. Pure: the server's answers in, plain values out.
import { flightEta } from "@/lib/air/flightEta";
import { airportCode, normalizePlan } from "@/lib/air/flightPlan";
import { M_PER_FT } from "@/lib/units";
import { airportName, filedEnds } from "./airports";
import { list, record } from "./api";
import { KT_PER_MS, duration } from "./data";
import type { Trip, TripPort } from "./plane";

export const MY_FLEET_POLL_MS = 60_000;
export interface MyPlane {
  hex: string | null; reg: string; type: string;
  state: "air" | "ground" | "quiet";
  lat: number | null; lon: number | null; altFt: number | null; trackDeg: number | null; gsMs: number | null;
  callsign: string;
  /** when its position was last heard, ms */
  seenMs: number | null;
  flights: Trip[];
}
/** null: this visitor isn't the owner, so the server sent no list */
export type MyFleet = MyPlane[] | null;
export interface Filed { reg: string; hex: string | null; from: string; to: string; leavesMs: number; landsMs: number | null }

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
export const portLabel = (p: TripPort | null | undefined): string => (p ? airportName(p.id ?? "", p.n ?? "") : "");

/** The site names the airport nearest a recording's first and last fix, even when the plane was
 *  high above it. Only an end that was seen near the ground is an airport it used. */
const START_SEEN = /^(complete|signal_lost_airborne)$/, END_SEEN = /^(complete|partial_start)$/, JOIN_S = 4 * 3600, OPEN_S = 3600, STAY_S = 3 * 86_400, NEAR_KM = 50;
type Recorded = Trip & { quality?: string; off_t?: number; on_t?: number; from?: unknown; to?: unknown };
/** flights newest first, with pieces of one flight that lost signal in the air put back together */
export function recorded(rows: unknown): Trip[] {
  const out: Recorded[] = [];
  // from take-off to landing: the time parked before and after belongs to no flight
  const flown = (list(rows) as Recorded[]).filter((x) => x.is_flight !== false && Number.isFinite(x.start_t) && Number.isFinite(x.end_t)).map((x) => { const a = num(x.off_t) ?? x.start_t, b = num(x.on_t) ?? x.end_t; return { ...x, start_t: a, end_t: b, duration_s: b - a }; });
  for (const f of flown.sort((a, b) => a.start_t - b.start_t)) {
    const q = f.quality, t: Recorded = q == null ? { ...f, began: true, ended: true } : { began: START_SEEN.test(q), ended: END_SEEN.test(q), ...f, from_airport: START_SEEN.test(q) ? f.from_airport : null, to_airport: END_SEEN.test(q) ? f.to_airport : null };
    const was = out[out.length - 1], same = was && !was.to_airport && !t.from_airport && t.start_t - was.end_t < JOIN_S && (was.callsigns ?? []).some((c) => (t.callsigns ?? []).includes(c));
    if (same) Object.assign(was, { end_t: t.end_t, duration_s: t.end_t - was.start_t, to_airport: t.to_airport, to: t.to, ended: t.ended }); else out.push(t);
  }
  // a flight first heard close to where the plane had landed last left from there
  out.forEach((t, i) => {
    const home = out[i - 1]?.to_airport, first = record(t.from), la = num(first.la), lo = num(first.lo), h = portAt(home);
    if (!t.from_airport && h && la != null && lo != null && t.start_t - out[i - 1].end_t < STAY_S && Math.hypot(la - h.lat, (lo - h.lon) * Math.cos((la * Math.PI) / 180)) * 111.2 < NEAR_KM) t.from_airport = home!;
  });
  return out.reverse();
}

/** the saved list first (it is there at once), the flights when they arrive */
export function myFleet(trackedAnswer: unknown, fleetAnswer: unknown, typeOf: (hex: string) => string): MyFleet {
  const t = record(trackedAnswer);
  if (t.owner_only === true) return null;
  const more = new Map(list(record(fleetAnswer).aircraft).map((a) => [String(record(a).tail ?? ""), record(a)]));
  const rank = { air: 0, ground: 1, quiet: 2 };
  return list(t.planes).map((x): MyPlane => {
    const p = record(x), reg = String(p.reg ?? ""), m = more.get(reg) ?? {}, live = record(m.live), pos = record(p.last_pos);
    const hex = (String(m.hex ?? p.hex ?? "").toLowerCase() || null), has = num(live.lat) != null; // the site keeps a position for ten minutes
    const altM = num(live.alt_m), seen = num(live.seen_t), flights = recorded(m.flights);
    return {
      hex, reg, type: (hex ? typeOf(hex) : "") || String(m.type ?? ""), state: !has ? "quiet" : live.on_ground === true ? "ground" : "air",
      lat: num(live.lat) ?? num(pos.la), lon: num(live.lon) ?? num(pos.lo), altFt: altM == null ? null : Math.round(altM / M_PER_FT / 25) * 25,
      trackDeg: num(live.track_deg), gsMs: num(live.gs_ms), callsign: String(live.callsign ?? "").trim(),
      seenMs: Math.max(seen == null ? 0 : seen * 1000, num(p.last_seen) ?? 0, (flights[0]?.end_t ?? 0) * 1000) || null,
      flights,
    };
  }).filter((p) => p.reg).sort((a, b) => rank[a.state] - rank[b.state] || (b.seenMs ?? 0) - (a.seenMs ?? 0) || a.reg.localeCompare(b.reg));
}
/** the recorded flight a plane in the air is still on. Under the same flight number it may have been
 *  silent for hours: over the sea nobody hears it */
export const openTrip = (p: MyPlane): Trip | null => { const t = p.flights[0]; return p.state === "air" && t && !t.to_airport && (p.seenMs ?? 0) / 1000 - t.end_t < (p.callsign && (t.callsigns ?? []).includes(p.callsign) ? JOIN_S : OPEN_S) ? t : null; };
export const flying = (f: MyFleet): MyPlane[] => (f ?? []).filter((p) => p.state === "air");

/** "Teterboro to Charlotte Douglas", as much of it as was seen */
export function tripWords(t: Trip): string {
  const a = portLabel(t.from_airport), b = portLabel(t.to_airport);
  return a && b ? `${a} to ${b}` : b ? `To ${b}` : a ? `From ${a}` : "Seen in the air only";
}
const clockOf = (s: number): string => new Intl.DateTimeFormat("en-US", { hour: "numeric", minute: "2-digit" }).format(s * 1000);
/** how long it took when both ends were recorded, else the one time that is known */
export const tripTime = (t: Trip): string => (t.began && t.ended ? duration(t.end_t - t.start_t) : t.ended ? `Landed ${clockOf(t.end_t)}` : t.began ? `Left ${clockOf(t.start_t)}` : `Seen ${clockOf(t.start_t)}`);
/** what the recording shows of its times, for the schedule */
export const tripState = (t: Trip): string => (t.began && t.ended ? `Landed ${clockOf(t.end_t)}` : t.ended ? `Landed. First seen ${clockOf(t.start_t)}` : t.began ? `Landing not recorded. Last seen ${clockOf(t.end_t)}` : `Seen in the air until ${clockOf(t.end_t)}`);
export interface PastFlight { plane: MyPlane; trip: Trip }
/** everyone's finished flights, newest first */
export const pastFlights = (f: MyFleet, max = 60): PastFlight[] => (f ?? []).flatMap((plane) => plane.flights.map((trip) => ({ plane, trip }))).sort((a, b) => b.trip.start_t - a.trip.start_t).slice(0, max);
type Spot = { lat: number; lon: number };
const portAt = (p: TripPort | null | undefined): Spot | null => { const lat = num(p?.la), lon = num(p?.lo); return lat == null || lon == null ? null : { lat, lon }; };
/** the trips between two known airports, each pair once: what the Past flights map draws */
export const pastEnds = (f: MyFleet): { from: Spot; to: Spot }[] => {
  const seen = new Set<string>();
  return pastFlights(f, 40).flatMap(({ trip: t }) => {
    const from = portAt(t.from_airport), to = portAt(t.to_airport), key = `${t.from_airport?.id}|${t.to_airport?.id}`;
    if (!from || !to || t.from_airport!.id === t.to_airport!.id || seen.has(key)) return []; seen.add(key); return [{ from, to }];
  });
};
/** where a plane that isn't flying is, or was last seen to land */
export const restsAt = (p: MyPlane): Spot | null => (p.lat != null && p.lon != null ? { lat: p.lat, lon: p.lon } : portAt(p.flights[0]?.to_airport));

const planPort = (v: unknown): string => { const a = record(v); return airportName(String(a.icao ?? a.iata ?? ""), String(a.name ?? "")); };

/** where a flying plane is going, from GET /api/data/aircraft/plan/:hex. sure: filed, not guessed */
export interface Leg { from: string; to: string; toCode: string; landsMs: number | null; sure: boolean }
export function legOf(p: MyPlane, answer: unknown, now: number): Leg | null {
  const plan = normalizePlan(answer);
  if (!plan || plan.source === "NONE" || (!plan.destination && !plan.origin)) return null;
  const at = p.lat == null || p.lon == null ? null : flightEta(plan, { lat: p.lat, lon: p.lon, gsKt: p.gsMs == null ? null : p.gsMs * KT_PER_MS, onGround: p.state !== "air" }, now);
  const [a, b] = filedEnds(plan.label);
  return { from: plan.origin ? planPort(plan.origin) : a, to: plan.destination ? planPort(plan.destination) : b, toCode: airportCode(plan.destination) ?? b, landsMs: at?.etaMs ?? null, sure: plan.source === "FILED_FAA" };
}
export const legWords = (l: Leg): string => (l.from && l.to ? `${l.from} to ${l.to}` : l.to ? `To ${l.to}` : `From ${l.from}`);
/** where a plane is about now: its last fix carried on at its own speed */
export function carried(p: MyPlane, now: number): { lat: number; lon: number } | null {
  if (p.lat == null || p.lon == null) return null;
  const s = p.state === "air" && p.seenMs ? Math.max(0, Math.min(180, (now - p.seenMs) / 1000)) : 0, m = s * (p.gsMs ?? 0), a = ((p.trackDeg ?? 0) * Math.PI) / 180;
  return { lat: p.lat + (m * Math.cos(a)) / 111_320, lon: p.lon + (m * Math.sin(a)) / (111_320 * Math.cos((p.lat * Math.PI) / 180)) };
}

/** a plane's filed flight that has not left yet, from GET /api/data/aircraft/filed/:tail */
export function filedAhead(p: Pick<MyPlane, "reg" | "hex">, answer: unknown, now: number): Filed | null {
  const d = record(answer), f = record(d.filed), leavesMs = num(f.departureMs);
  if (d.source !== "FILED_FAA" || leavesMs == null || leavesMs < now) return null;
  const from = planPort(d.origin), to = planPort(d.destination);
  return from && to ? { reg: p.reg, hex: p.hex, from, to, leavesMs, landsMs: num(f.arrivalMs) } : null;
}

/** one line of the schedule: what was recorded, what is in the air, what is filed */
/** began: t is when it left, not only when it was first seen */
export interface Stop { t: number; began: boolean; reg: string; hex: string | null; type: string; words: string; state: "air" | "filed" | "done"; endMs: number | null; trip: Trip | null; /** in the air: t is on the recording, not only now */ open?: boolean }
export function stops(f: MyFleet, legs: ReadonlyMap<string, Leg | null>, filed: readonly Filed[]): Stop[] {
  const out: Stop[] = [];
  for (const p of f ?? []) {
    const base = { reg: p.reg, hex: p.hex, type: p.type }, leg = legs.get(p.reg);
    // the flight still under way is the newest recorded one, when that reaches up to now
    const open = openTrip(p);
    if (p.state === "air") out.push({ ...base, t: open ? open.start_t * 1000 : p.seenMs ?? 0, began: !!open?.began, words: leg ? legWords(leg) : open?.from_airport ? `From ${portLabel(open.from_airport)}` : "In the air, route not known", state: "air", endMs: leg?.landsMs ?? null, trip: null, open: !!open });
    for (const t of p.flights) if (t !== open) out.push({ ...base, t: (t.began || !t.ended ? t.start_t : t.end_t) * 1000, began: !!t.began, words: tripWords(t), state: "done", endMs: t.end_t * 1000, trip: t });
  }
  for (const x of filed) out.push({ t: x.leavesMs, began: true, reg: x.reg, hex: x.hex, type: (f ?? []).find((p) => p.reg === x.reg)?.type ?? "", words: `${x.from} to ${x.to}`, state: "filed", endMs: x.landsMs, trip: null });
  return out.sort((a, b) => a.t - b.t);
}
