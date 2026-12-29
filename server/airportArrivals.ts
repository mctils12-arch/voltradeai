// AIRPORT ARRIVALS (2026-12-28, human request: "when a plane lands far, meaning on
// the far runway of clt near 485, it takes longer to tax back ... is there a way to
// know where the terminals are and then show the eta ... and at least at clt have the
// plane shown what runway it landed on").
//
// Pure bookkeeping over real position reports for ONE airport: which runway a plane
// landed on, when it touched down, when it stopped at a gate or on a ramp and which
// one, and from those timed taxis how long the next one should take. No request is
// made here (server/cltGround.ts asks; every other path's fixes arrive over
// aircraftFixBus.ts) and nothing about a runway is an ATC assignment: it is read from
// the plane's own positions against the FAA's published runway ends (runwayDetect.ts).
//
// CHECKED against recorded days (adsb.lol's public archive, Nov 30 to Dec 27 2026):
// the runway called 2 to 6 nm out was the runway the plane rolled on in all 3,221 of the
// 20,054 landings whose approach and rollout were both recorded.
//
// WHAT COUNTS AS A TIMED TAXI. Touchdown and the stop must both have been SEEN: no hole
// longer than MAX_HOLE_MS between the fixes on either side of the touchdown, and none
// longer than that just before the stop. A restart, a feed outage or a lost signal
// therefore leaves a landing without a taxi time, never with a long one.

import { isScheduledAirlineFlight } from "./filedPlanPrivacy";
import { hiddenVersion, isHidden, nothingHidden } from "./hiddenAircraft";
import { classifyRunwayFix, runwayEnds, type RunwayEnd } from "./runwayDetect";
import type { LL } from "./cifp";

export interface AirportSpec {
  icao: string; name: string; tz: string; elev_ft: number;
  center: { lat: number; lon: number };
  source: Record<string, string>;
  runways: Array<{ id: string; lat: number; lon: number }>;
  strips: Array<{ key: string; name: string; ends: string[] }>;
  /** between the runways nearest the terminal: a landed plane inside it has reached the terminal's side */
  terminal_side: { west: number; east: number; south: number; north: number };
  areas: Array<{ key: string; name: string; kind: "terminal" | "ramp"; box?: [number, number, number, number] }>;
  gates: Array<[string, number, number]>;
  prior?: ArrivalPrior;
}
/** Touchdown to the terminal's side, minutes, from recorded days: used until this log has enough of its own. */
export interface ArrivalPrior {
  what: string; source: string; days: number; from: string; to: string; landings: number;
  by_runway: Record<string, Spread>;
}
export interface Spread { n: number; p10: number; p25: number; p50: number; p75: number; p90: number }

export interface ArrivalFix {
  hex: string; reg?: string | null; type?: string | null; callsign?: string | null;
  lat: number; lon: number; altFt: number | null; onGround: boolean;
  gsKt: number | null; trk: number | null; vsFpm?: number | null;
  /** the fix's own time, unix ms */
  t: number;
}

export interface Landing {
  hex: string; reg: string | null; type: string | null; callsign: string | null;
  runway: string;
  /** unix ms; `down_err_s` = half the hole it was worked out inside */
  down_at: number; down_err_s: number;
  /** when it reached the terminal's side; null when that fell in a hole. `side_seen` = it has been heard there */
  side_at: number | null; side_seen: boolean;
  /** stopped at a gate or on a ramp */
  parked_at: number | null; place: string | null; area: string | null;
  /** where it stopped, lat lon: a ramp holds several hangars, and a plane's own spot tells them apart later */
  spot?: [number, number];
  /** seconds from touchdown to the stop; null when either end was not seen */
  taxi_s: number | null;
  /** why there is no taxi time */
  note: string | null;
}

export const AREA_NM = 10;
/** the longest hole between two fixes that an end of a taxi may sit in */
export const MAX_HOLE_MS = 60_000;
/** a final-approach reading older than this no longer names the runway */
export const FINAL_FRESH_MS = 4 * 60_000;
export const GATE_M = 75;
/** a plane that moves less than this is standing still (position noise at the gate) */
export const STILL_M = 30;
/** standing at a gate or on a ramp this long is parked, not held */
export const PARKED_MS = 3 * 60_000;
/** a landing not seen to park within this is closed without a taxi time */
export const GIVE_UP_MS = 75 * 60_000;
/** a landed plane unheard for this long is no longer called taxiing */
export const QUIET_MS = 5 * 60_000;
/** taxi samples needed before this log's own time replaces the recorded days' */
export const MIN_OWN = 20;
export const KEEP_DAYS = 60;
const MS_PER_M_KT = 0.514444;
const M_PER_NM = 1852;
/** touchdown is about this far past the threshold */
const TOUCH_PAST_M = 450;

export const metres = (aLat: number, aLon: number, bLat: number, bLon: number): number =>
  Math.hypot((bLat - aLat) * 110_540, (bLon - aLon) * 111_320 * Math.cos((aLat * Math.PI) / 180));

/** the published runway ends of a spec, in runwayDetect.ts's form */
export function specEnds(spec: AirportSpec): RunwayEnd[] {
  const m = new Map(spec.runways.map((r) => [`RW${r.id}`, { id: `RW${r.id}`, ll: { lat: r.lat, lon: r.lon } as LL, bearingMag: null, lengthFt: null }]));
  return runwayEnds({ runways: m as never, magVar: 0 });
}

/** The gate or ramp at a position: the nearest gate within GATE_M, else the ramp whose box holds it. */
export function placeAt(spec: AirportSpec, lat: number, lon: number): { place: string; area: string } | null {
  let best: { id: string; d: number } | null = null;
  for (const [id, la, lo] of spec.gates) {
    const d = metres(lat, lon, la, lo);
    if (d <= GATE_M && (!best || d < best.d)) best = { id, d };
  }
  if (best) return { place: `gate ${best.id}`, area: best.id[0] };
  for (const a of spec.areas) {
    if (a.box && lat >= a.box[0] && lon >= a.box[1] && lat <= a.box[2] && lon <= a.box[3]) return { place: a.name, area: a.key };
  }
  return null;
}
export const onTerminalSide = (s: AirportSpec, lat: number, lon: number): boolean =>
  lon > s.terminal_side.west && lon < s.terminal_side.east && lat > s.terminal_side.south && lat < s.terminal_side.north;

export const stripOf = (spec: AirportSpec, runway: string) => spec.strips.find((s) => s.ends.includes(runway)) ?? null;

interface Track {
  last: ArrivalFix;
  final: { runway: string; t: number; distM: number; gsKt: number | null } | null;
  /** the landing this plane is taxiing in from */
  open: Landing | null;
  /** where it has been standing, since when, and the hole before the first fix there */
  still: { lat: number; lon: number; since: number; hole: number } | null;
}

const landingShown = (l: Landing): boolean => !isHidden({ hex: l.hex, registration: l.reg, callsign: l.callsign }, l.down_at / 1000);

export class ArrivalTracker {
  private readonly planes = new Map<string, Track>();
  private done: Landing[] = [];
  /** when a plane was last seen well above the field: an earlier landing is over by then */
  private readonly aloft = new Map<string, number>();
  private ends: RunwayEnd[];
  /** `onClose` receives each landing once, when it has parked or been given up */
  constructor(readonly spec: AirportSpec, private readonly onClose: (l: Landing) => void = () => {}) { this.ends = specEnds(spec); }

  /** the FAA's current runway ends (a renumbered or new runway), when that file is loaded */
  setEnds(ends: RunwayEnd[] | null | undefined): void { if (ends && ends.length >= 2) this.ends = ends; }
  runways(): RunwayEnd[] { return this.ends; }
  /** closed landings read back from disk at start */
  restore(rows: Landing[]): void { this.done = [...rows, ...this.done].sort((a, b) => a.down_at - b.down_at); }
  /** closed landings, oldest first, without those of a hidden aircraft (hiddenAircraft.ts) */
  history(): readonly Landing[] {
    if (nothingHidden()) return this.done;
    const last = this.done[this.done.length - 1], key = `${hiddenVersion()}|${this.done.length}|${this.done[0]?.down_at}|${last?.down_at}|${last?.hex}`;
    if (this.shown?.key !== key) this.shown = { key, rows: this.done.filter(landingShown) };
    return this.shown.rows;
  }
  private shown: { key: string; rows: Landing[] } | null = null;
  taxiing(): Landing[] { return Array.from(this.planes.values()).flatMap((p) => (p.open && landingShown(p.open) ? [p.open] : [])); }

  private close(tr: Track, note: string | null): void {
    const l = tr.open;
    if (!l) return;
    if (note && l.taxi_s == null) l.note = note;
    tr.open = null;
    this.done.push(l);
    this.onClose(l);
  }

  /** One position report. Reports must be in time order per plane; an older one is ignored. */
  push(f: ArrivalFix): void {
    if (metres(this.spec.center.lat, this.spec.center.lon, f.lat, f.lon) > AREA_NM * M_PER_NM) return;
    const tr = this.planes.get(f.hex);
    if (!tr) {
      const nu: Track = { last: f, final: null, open: null, still: null };
      this.planes.set(f.hex, nu);
      this.noteFinal(nu, f);
      return;
    }
    if (f.t <= tr.last.t) return;
    const prev = tr.last;
    tr.last = f;
    if (tr.open && f.t - tr.open.down_at > GIVE_UP_MS) this.close(tr, "not seen to park");
    if (!f.onGround) {
      const agl = f.altFt == null ? null : f.altFt - this.spec.elev_ft;
      // airborne again after a landing: it left without being seen to park
      if (tr.open && agl != null && agl > 500) this.close(tr, "took off again before it was seen to park");
      if (agl != null && agl > 500) this.aloft.set(f.hex, f.t);
      tr.still = null;
      this.noteFinal(tr, f);
      return;
    }
    if (!tr.open && !prev.onGround) this.touchdown(tr, prev, f);
    if (tr.open) this.taxi(tr, prev, f);
  }

  private noteFinal(tr: Track, f: ArrivalFix): void {
    const m = classifyRunwayFix({ lat: f.lat, lon: f.lon, altFt: f.altFt, onGround: f.onGround, gsKt: f.gsKt, trk: f.trk, vsFpm: f.vsFpm }, this.ends, { elevFt: this.spec.elev_ft, recentlyAirborne: true });
    if (m?.state === "ON_FINAL") tr.final = { runway: m.runway, t: f.t, distM: -m.alongM, gsKt: f.gsKt };
    else if (m?.state === "LANDING_ROLL" && !f.onGround) tr.final = { runway: m.runway, t: f.t, distM: Math.max(0, -m.alongM), gsKt: f.gsKt };
    // climbing away (a go-around, or a plane that only passed): the approach is over
    else if (f.altFt != null && f.altFt - this.spec.elev_ft > 1_500 && (f.vsFpm ?? 0) > 500) tr.final = null;
  }

  private touchdown(tr: Track, prev: ArrivalFix, f: ArrivalFix): void {
    const roll = classifyRunwayFix({ lat: f.lat, lon: f.lon, altFt: null, onGround: true, gsKt: f.gsKt, trk: f.trk }, this.ends, { elevFt: this.spec.elev_ft, recentlyAirborne: true });
    const fresh = tr.final && f.t - tr.final.t <= FINAL_FRESH_MS ? tr.final : null;
    // the runway it is rolling on is the proof; the approach names it when the roll was not seen
    const runway = roll?.state === "LANDING_ROLL" ? roll.runway : fresh?.runway ?? null;
    if (!runway) return;
    let at = (prev.t + f.t) / 2;
    if (fresh) {
      const v = Math.max(80, fresh.gsKt ?? 130) * MS_PER_M_KT;
      at = fresh.t + ((fresh.distM + TOUCH_PAST_M) / v) * 1000;
    }
    at = Math.round(Math.min(f.t, Math.max(prev.t, at)));
    tr.open = {
      hex: f.hex, reg: f.reg ?? prev.reg ?? null, type: f.type ?? prev.type ?? null, callsign: f.callsign || prev.callsign || null,
      runway, down_at: at, down_err_s: Math.round((f.t - prev.t) / 2000),
      side_at: null, side_seen: false, parked_at: null, place: null, area: null, taxi_s: null, note: null,
    };
    tr.final = null;
    tr.still = null;
  }

  private taxi(tr: Track, prev: ArrivalFix, f: ArrivalFix): void {
    const l = tr.open as Landing;
    // (after a hole it may have been there for some time already: then the moment is not known)
    if (!l.side_seen && onTerminalSide(this.spec, f.lat, f.lon)) { l.side_seen = true; if (f.t - prev.t <= MAX_HOLE_MS) l.side_at = f.t; }
    if (!tr.still || metres(tr.still.lat, tr.still.lon, f.lat, f.lon) > STILL_M) {
      tr.still = { lat: f.lat, lon: f.lon, since: f.t, hole: f.t - prev.t };
    }
    this.settle(tr, f.t);
  }

  /** has it stood at a gate or on a ramp long enough to be parked? */
  private settle(tr: Track, now: number): void {
    const l = tr.open, s = tr.still;
    if (!l || !s || now - s.since < PARKED_MS) return;
    const at = placeAt(this.spec, s.lat, s.lon);
    if (!at) return;
    l.parked_at = s.since; l.place = at.place; l.area = at.area;
    l.spot = [Math.round(s.lat * 1e5) / 1e5, Math.round(s.lon * 1e5) / 1e5];
    if (s.hole > MAX_HOLE_MS) this.close(tr, "the stop fell in a gap in the feed");
    else if (l.down_err_s * 2000 > MAX_HOLE_MS) this.close(tr, "the touchdown fell in a gap in the feed");
    else { l.taxi_s = Math.round((s.since - l.down_at) / 1000); this.close(tr, null); }
  }

  /** Low on final and then silent while the feed kept working: it landed, and its rollout was not heard. */
  private unheard(tr: Track, now: number, feedOkAt: number | null): void {
    const f = tr.last, fin = tr.final;
    if (!fin || fin.t !== f.t || now - f.t < PARKED_MS || feedOkAt == null || feedOkAt - f.t < PARKED_MS) return;
    if (f.altFt == null || f.altFt - this.spec.elev_ft > 600 || fin.distM > 2 * M_PER_NM) return;
    const v = Math.max(80, fin.gsKt ?? 130) * MS_PER_M_KT;
    tr.open = {
      hex: f.hex, reg: f.reg ?? null, type: f.type ?? null, callsign: f.callsign || null, runway: fin.runway,
      down_at: Math.round(f.t + ((fin.distM + TOUCH_PAST_M) / v) * 1000), down_err_s: 90,
      side_at: null, side_seen: false, parked_at: null, place: null, area: null, taxi_s: null, note: null,
    };
    tr.final = null; tr.still = null;
  }

  /** Time passing without fixes. `feedOkAt` = when the airport's feed last answered: a plane
   *  that went quiet standing at its gate (transponder off) has parked only if the feed kept working. */
  tick(now: number, feedOkAt: number | null): void {
    for (const [k, tr] of Array.from(this.planes)) {
      if (tr.final && !tr.open && !tr.last.onGround) this.unheard(tr, now, feedOkAt);
      if (tr.open) {
        const quietAtGate = tr.still && now - tr.last.t >= PARKED_MS && feedOkAt != null && feedOkAt - tr.last.t >= PARKED_MS
          && placeAt(this.spec, tr.still.lat, tr.still.lon) != null && (tr.last.gsKt == null || tr.last.gsKt <= 3);
        if (quietAtGate) this.settle(tr, now);
        if (tr.open && now - tr.open.down_at > GIVE_UP_MS) this.close(tr, "not seen to park");
      }
      if (!tr.open && now - tr.last.t > 30 * 60_000) this.planes.delete(k);
    }
    for (const [k, t] of Array.from(this.aloft)) if (now - t > 12 * 3600_000) this.aloft.delete(k);
    const cut = now - KEEP_DAYS * 86_400_000;
    let i = 0;
    while (i < this.done.length && this.done[i].down_at < cut) i++;
    if (i) this.done.splice(0, i);
  }

  /** the newest landing of a plane (still taxiing, or closed within the last 12 hours); none once it has flown again */
  latest(hex: string, now: number): Landing | null {
    if (isHidden({ hex })) return null;
    const open = this.planes.get(hex)?.open;
    if (open) return landingShown(open) ? open : null;
    for (let i = this.done.length - 1; i >= 0 && now - this.done[i].down_at < 12 * 3600_000; i--) if (this.done[i].hex === hex) return (this.aloft.get(hex) ?? 0) > this.done[i].down_at || !landingShown(this.done[i]) ? null : this.done[i];
    return null;
  }
  /** landed, not parked yet, and still being heard: a plane that went quiet is not claimed to be moving */
  moving(now: number): Landing[] {
    return Array.from(this.planes.values()).flatMap((p) => (p.open && now - p.last.t <= QUIET_MS && landingShown(p.open) ? [p.open] : [])).sort((a, b) => b.down_at - a.down_at);
  }
  /** what the plane last called itself */
  callsign(hex: string): string | null { return this.flying(hex)?.last.callsign || null; }
  private flying(hex: string): Track | undefined { const tr = this.planes.get(hex); return tr && !isHidden({ hex, registration: tr.last.reg, callsign: tr.last.callsign }) ? tr : undefined; }
  /** a plane on final now: its runway and when it should touch down */
  onFinal(hex: string, now: number): { runway: string; lands_at: number } | null {
    const tr = this.flying(hex);
    if (!tr?.final || tr.open || tr.last.onGround || now - tr.final.t > FINAL_FRESH_MS) return null;
    const v = Math.max(80, tr.final.gsKt ?? 130) * MS_PER_M_KT;
    const lands_at = Math.round(tr.final.t + ((tr.final.distM + TOUCH_PAST_M) / v) * 1000);
    // the last seconds are often not heard: the approach stands until a minute after it should be down
    return now > Math.max(tr.final.t, lands_at) + 60_000 ? null : { runway: tr.final.runway, lands_at };
  }
}

// ── how long the taxi takes ────────────────────────────────────────────────

export function spread(values: number[]): Spread | null {
  if (!values.length) return null;
  const v = values.slice().sort((a, b) => a - b);
  const q = (p: number) => { const i = (v.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i); return Math.round((v[lo] + (v[hi] - v[lo]) * (i - lo)) * 10) / 10; };
  return { n: v.length, p10: q(0.1), p25: q(0.25), p50: q(0.5), p75: q(0.75), p90: q(0.9) };
}

/** hour of day (0 to 23) at the airport */
export function localHour(ms: number, tz: string): number {
  return Number(new Intl.DateTimeFormat("en-US", { timeZone: tz, hour: "numeric", hourCycle: "h23" }).format(ms));
}

/** the letters an airline's flight number starts with ("AAL1586" → "AAL"); null for a tail number */
/** the scheduled airline of a flight number, by the table filed plans use: null for a tail number, a
 *  charter, a fractional or company operator, and a code that table does not name */
export const airlineOf = (cs: string | null | undefined): string | null => (isScheduledAirlineFlight(cs) ? String(cs).trim().toUpperCase().slice(0, 3) : null);

/** Where this plane usually parks: its own last stops first, then its airline's. null = not known yet. */
export function likelyArea(rows: readonly Landing[], who: { hex: string; callsign: string | null }): string | null {
  const top = (list: Landing[], min: number): string | null => {
    const c = new Map<string, number>();
    for (const l of list) if (l.area) c.set(l.area, (c.get(l.area) ?? 0) + 1);
    const best = Array.from(c).sort((a, b) => b[1] - a[1])[0];
    const all = Array.from(c.values()).reduce((a, b) => a + b, 0);
    return best && best[1] >= min && best[1] / all >= 0.6 ? best[0] : null;
  };
  const al = airlineOf(who.callsign);
  return top(rows.filter((l) => l.hex === who.hex), al ? 5 : 2) ?? (al ? top(rows.filter((l) => airlineOf(l.callsign) === al), MIN_OWN) : null);
}

export interface TaxiEstimate {
  /** "gate" = this log's own timed taxis to a stop; "side" = recorded days, only as far as the terminal's side */
  to: "gate" | "ramp" | "side";
  words: string;
  at: number; early: number; late: number;
  minutes: Spread;
  basis: string;
}

/** When a plane down at `downAt` on `runway` should be in. Own timed taxis once there are
 *  MIN_OWN for this runway (and area, and time of day, as each has enough); before that the
 *  recorded days' time to the terminal's side, for planes that go there. null = nothing honest to say. */
export function estimateTaxi(spec: AirportSpec, rows: readonly Landing[], q: { runway: string; downAt: number; area: string | null; airline: boolean }): TaxiEstimate | null {
  const timed = rows.filter((l) => l.taxi_s != null && l.runway === q.runway);
  const areaSpec = spec.areas.find((a) => a.key === q.area) ?? null;
  const kind = areaSpec?.kind ?? (q.airline ? "terminal" : null);
  const kindOf = (l: Landing) => spec.areas.find((a) => a.key === l.area)?.kind;
  const sameKind = kind ? timed.filter((l) => kindOf(l) === kind) : [];
  const sameArea = q.area ? sameKind.filter((l) => l.area === q.area) : [];
  const h = localHour(q.downAt, spec.tz);
  const nearHour = (list: Landing[]) => list.filter((l) => { const d = Math.abs(localHour(l.down_at, spec.tz) - h); return Math.min(d, 24 - d) <= 1; });
  const pick = [nearHour(sameArea), sameArea, nearHour(sameKind), sameKind].findIndex((l) => l.length >= MIN_OWN);
  const mk = (s: Spread, to: TaxiEstimate["to"], words: string, basis: string): TaxiEstimate => ({
    to, words, minutes: s, basis,
    at: q.downAt + Math.round(s.p50 * 60_000), early: q.downAt + Math.round(s.p25 * 60_000), late: q.downAt + Math.round(s.p75 * 60_000),
  });
  if (pick >= 0) {
    const list = [nearHour(sameArea), sameArea, nearHour(sameKind), sameKind][pick];
    const s = spread(list.map((l) => (l.taxi_s as number) / 60)) as Spread;
    const where = pick < 2 && areaSpec ? areaSpec.name : kind === "terminal" ? "the gates" : "the ramps";
    return mk(s, kind === "ramp" ? "ramp" : "gate", kind === "ramp" ? "On the ramp" : "At the gate", `${s.n} timed landings on ${q.runway} to ${where}${pick % 2 === 0 ? " around this hour" : ""}`);
  }
  const p = spec.prior?.by_runway[q.runway];
  if (!p || p.n < MIN_OWN || kind !== "terminal") return null;
  const s = mk(p, "side", "Terminal side", `${p.n} recorded landings`);
  // those days had holes in the signal, so their spread reads too narrow: a minute either way at least
  s.early = q.downAt + Math.round(Math.min(p.p10, p.p50 - 1) * 60_000);
  s.late = q.downAt + Math.round(Math.max(p.p90, p.p50 + 1) * 60_000);
  return s;
}
