// pastSky.ts: a past flight as it was, and the real planes around it (2026-12-28).
//
//   GET /api/data/aircraft/past-track?hex&from&to[&max]
//     the picked aircraft's whole flight, gate to gate, out of adsb.lol's daily
//     archive. from/to only have to touch the flight: a trip our own archive
//     joined in mid-air comes back with its real start and end.
//   GET /api/data/aircraft/past-flights?hex[&days=30]
//     its flights of the last days, each with both airports, takeoff and landing.
//   GET /api/data/aircraft/past-sky?bbox=w,s,e,n&from&to[&zoom&max&exclude]
//     the other aircraft recorded in that area and time, in the Time Machine's
//     own track shape (aircraftWindow.ts WindowHex), so the map can move them
//     on the past flight's clock.
//
// All answer { recorded: true, status: "full" | "thin" | "none", reason? }.
// "none" is said, never drawn as an empty sky. Nothing is estimated: every
// position was broadcast and recorded.
//
// WHO SEES WHAT. Until the FAA's own privacy list is in place, a visitor gets
// scheduled airline flights only (filedPlanPrivacy.ts holds the rule and the
// reason), minus any aircraft the archive marks as in a privacy program. The
// signed-in owner gets everything. Every answer leaves with `no-store`.
//
// WHERE IT RUNS. In a helper process (skyReader.ts) that starts when somebody asks
// and ends a minute after the last answer: this file is not loaded into the server
// that runs the trading loop. skyRoutes.ts is the server's side.
//
// COST. No upstream is asked on a timer. A day file is read by range
// (skyStore.ts); past-track reads one small range of the public archive per
// aircraft and day and keeps the last few.
import { airportByIdent } from "./airportsIndex";
import { readWindow, type WindowBBox, type WindowHex, type WindowResult } from "./aircraftWindow";
import { isScheduledAirlineFlight } from "./filedPlanPrivacy";
import { hexKey, keyHex, markGaps, parseTraceFile, pieceFixes, scanBlock, SKY_CREDIT, SKY_FLAG, SKY_GAP_SEC, thinTrack, type SkyAlt, type SkyFix, type SkyPart, type SkyPiece, type SourceTrace } from "./skyDay";
import { CRUISE_HOLE_SEC, CUT_SEC, LOW_FT, joinFlights, pickFlight, splitFlights, type CallFix, type DayFlight, type PastFlight } from "./pastFlights";
import { airportNear, type PastAirport } from "./pastAirport";
import { mergeTraces } from "./skyFill";
import { SkyStore, type OpenDay, type SkyBlockRef } from "./skyStore";
import { isHidden, nothingHidden } from "./hiddenAircraft";

export type PastStatus = "full" | "thin" | "none";
export interface PastCredit { text: string; url: string; licence: string }
export type PastPoint = [number, number, number, number | null];

const DAY = 86_400;
/** the block of addresses that US registrations map onto (shared/nNumber.ts) */
const isUsAddress = (hex: string): boolean => /^a[0-9a-d]/.test(hex);
/** below this zoom a pixel is about as wide as the coarse level's tolerance */
export const PAST_SKY_FINE_ZOOM = 6.5;
/** most fine blocks one answer may open; past it the coarse level answers */
export const PAST_SKY_FINE_BLOCKS = 120;
export const PAST_SKY_COARSE_BLOCKS = 240;
/** 00:00 UTC of the day a time is in */
const edge = (t: number): number => Math.floor(t / DAY) * DAY;

export const dayOf = (sec: number): string => new Date(sec * 1000).toISOString().slice(0, 10);
export const daysBetween = (from: number, to: number): string[] => {
  const out: string[] = [];
  for (let d = Math.floor(from / DAY) * DAY; d <= to; d += DAY) out.push(dayOf(d));
  return out;
};
const metres = (a: SkyAlt): number | null => (typeof a === "number" ? Math.round(a * 0.3048) : null);

// ── who may be shown ──────────────────────────────────────────────────────
export function visitorMaySee(callsign: string, flags: number): boolean {
  return (flags & (SKY_FLAG.ladd | SKY_FLAG.pia)) === 0 && isScheduledAirlineFlight(callsign);
}
export const HELD_REASON = "Past private and charter flights are held back for now; scheduled airline flights are shown.";

// ── the source's own full trace, by range ──────────────────────────────────
export type FetchLike = (url: string, init: { headers: Record<string, string>; signal: AbortSignal }) => Promise<globalThis.Response>;
export const TRACE_KEEP = 24;
export const TRACE_MAX_BYTES = 4 * 1024 * 1024;

/** a member of the day's archive, which may run over the end of one part into the next */
export function partRanges(parts: SkyPart[], off: number, size: number): Array<{ url: string; from: number; to: number }> {
  const out: Array<{ url: string; from: number; to: number }> = [];
  let base = 0;
  for (const p of parts) {
    const a = Math.max(off, base), b = Math.min(off + size, base + p.size);
    if (b > a) out.push({ url: p.url, from: a - base, to: b - base - 1 });
    base += p.size;
  }
  return out;
}

export class PastSky {
  private traces = new Map<string, SourceTrace | null>();
  readonly store: SkyStore;
  private readonly fetchImpl: FetchLike;
  constructor(o: { store?: SkyStore; fetchImpl?: FetchLike } = {}) {
    this.store = o.store ?? new SkyStore();
    this.fetchImpl = o.fetchImpl ?? ((u, i) => fetch(u, { ...i, headers: { ...i.headers, "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" } }));
  }
  kept(): number { return this.traces.size; }

  /** one aircraft's whole day; null = it was not heard that day, or it may not be shown (hiddenAircraft.ts) */
  private async dayTrace(d: OpenDay, hex: string): Promise<SourceTrace | null> {
    if (isHidden({ hex }, d.h.t0)) return null;
    const tr = await this.readTrace(d, hex);
    return tr && isHidden({ hex, registration: tr.rg }, d.h.t0) ? null : tr;
  }
  private async readTrace(d: OpenDay, hex: string): Promise<SourceTrace | null> {
    const k = `${d.h.day}|${hex}`;
    const hit = this.traces.get(k);
    if (hit !== undefined) { this.traces.delete(k); this.traces.set(k, hit); return hit; }
    const read = async (copy: 1 | 2, parts: SkyPart[]): Promise<SourceTrace | null> => {
      const at = await this.store.trace(d, hex, copy);
      if (!at) return null;
      if (at.size > TRACE_MAX_BYTES) throw new Error("trace too large");
      const body: Buffer[] = [];
      for (const r of partRanges(parts, at.off, at.size)) {
        const res = await this.fetchImpl(r.url, { headers: { range: `bytes=${r.from}-${r.to}` }, signal: AbortSignal.timeout(12_000) });
        if (res.status !== 206) { await res.body?.cancel(); throw new Error(`archive answered ${res.status}`); }
        body.push(Buffer.from(await res.arrayBuffer()));
      }
      const got = parseTraceFile(Buffer.concat(body));
      if (!got || got.hex !== hex) throw new Error("archive returned another aircraft");
      return got;
    };
    const x = d.h.extra;
    const tr = x ? mergeTraces(await read(1, d.h.source.parts), await read(2, x.parts), d.h.t0, x.windows) : await read(1, d.h.source.parts);
    this.traces.set(k, tr);
    while (this.traces.size > TRACE_KEEP) this.traces.delete(this.traces.keys().next().value as string);
    return tr;
  }

  async track(q: { hex: string; from: number; to: number; max: number; owner: boolean }): Promise<PastTrackAnswer> {
    const none = (reason: string): PastTrackAnswer => ({ recorded: true, status: "none", reason, hex: q.hex, points: [], flight: null, credit: null });
    const loaded = new Map<string, SourceTrace | null>();
    let meta: SourceTrace | null = null;
    const load = async (day: string): Promise<boolean> => {
      if (loaded.has(day)) return false;
      const d = await this.store.open(day);
      if (!d) return false;
      const tr = await this.dayTrace(d, q.hex);
      loaded.set(day, tr);
      meta = meta ?? tr;
      return !!tr;
    };
    for (const day of daysBetween(q.from, q.to)) await load(day);
    if (!loaded.size) return none("The full record of that day isn't on the site yet.");
    let fixes: CallFix[] = [], pick: PastFlight | null = null;
    // a flight that runs over midnight UTC is finished from the next (or the previous) day
    for (let turn = 0; turn < 3; turn++) {
      fixes = Array.from(loaded.entries()).sort((a, b) => (a[0] < b[0] ? -1 : 1)).flatMap(([, tr]) => tr?.fixes ?? []);
      pick = pickFlight(splitFlights(fixes), q.from, q.to);
      if (!pick) break;
      const first = Array.from(loaded.keys()).sort()[0], end = Array.from(loaded.keys()).sort().pop() as string;
      const t0 = Date.parse(`${first}T00:00:00Z`) / 1000, t1 = Date.parse(`${end}T00:00:00Z`) / 1000 + DAY;
      let more = false;
      // over an ocean the last position before midnight can be hours old
      const reach = (seen: boolean, f: CallFix) => (!seen && typeof f.alt === "number" && f.alt > LOW_FT ? CRUISE_HOLE_SEC : SKY_GAP_SEC);
      if (pick.from_t - t0 < reach(pick.start_seen, fixes[pick.a])) more = (await load(dayOf(t0 - DAY))) || more;
      if (t1 - pick.to_t < reach(pick.end_seen, fixes[pick.b])) more = (await load(dayOf(t1 + 1))) || more;
      if (!more) break;
    }
    const m = meta as SourceTrace | null;
    if (!pick || !m || isHidden({ hex: q.hex, registration: m.rg, callsign: pick.callsign }, pick.from_t)) return none("No flight of this aircraft was recorded at that time.");
    if (!q.owner && !visitorMaySee(pick.callsign, m.flags)) return none(HELD_REASON);
    const own = markGaps(fixes.slice(pick.a, pick.b + 1).map((f) => ({ t: f.t, la: f.la, lo: f.lo, alt: f.alt })));
    // the picked flight stays as fine as the screen can show; widen only to fit `max`
    let pts = own;
    for (let tol = 8; pts.length > q.max && tol < 2000; tol *= 2) pts = thinTrack(own, { airM: tol, groundM: Math.min(tol / 2, 15), altFt: Math.max(25, tol), ground: true });
    const gaps = pts.filter((p) => p.gap).map((p) => round(p.t));
    const start = fixes[pick.a], stop = fixes[pick.b];
    // a silence between two ground positions, or up to the first one in the air, is the taxi
    const spanGap = own.some((p, k) => p.gap && own[k - 1]?.alt !== "ground" && p.alt !== "ground");
    const taxiGap = own.some((p, k) => p.gap && (own[k - 1]?.alt === "ground" || p.alt === "ground"));
    const thin = !pick.start_seen || !pick.end_seen || spanGap;
    const why = [!pick.start_seen ? "its start on the ground was not heard" : "", !pick.end_seen ? "its end on the ground was not heard" : "", spanGap ? "part of the way was out of reach of any receiver" : "", taxiGap ? "part of the taxi was not heard" : ""].filter(Boolean);
    return {
      recorded: true, status: thin ? "thin" : "full", ...(why.length ? { reason: sentence(why) } : {}),
      hex: q.hex, callsign: pick.callsign || undefined, rg: m.rg || undefined, ty: m.ty || undefined,
      points: pts.map(point), ...(gaps.length ? { gaps } : {}), points_recorded: own.length,
      flight: {
        from_t: round(pick.from_t), to_t: round(pick.to_t), takeoff_t: round(pick.takeoff_t), landing_t: round(pick.landing_t),
        from_airport: !pick.start_seen && pick.from_t - edge(pick.from_t) < CUT_SEC ? null : airportNear(start),
        to_airport: !pick.end_seen && edge(pick.to_t) + DAY - pick.to_t < CUT_SEC ? null : airportNear(stop), start_seen: pick.start_seen, end_seen: pick.end_seen,
      },
      credit: { ...SKY_CREDIT },
    };
  }

  /** the flights that may be shown. The list of flights names no registration, and a non-US
   *  address does not give one: it is read from the newest of those days' own record. */
  private async may(hex: string, days: string[], flights: DayFlight[]): Promise<DayFlight[]> {
    if (nothingHidden() || !flights.length) return flights;
    if (!isUsAddress(hex)) {
      const last = flights[flights.length - 1].from_t;
      const d = days.includes(dayOf(last)) ? await this.store.open(dayOf(last)) : null;
      const rg = d ? (await this.readTrace(d, hex))?.rg : null;
      if (rg) flights = flights.filter((x) => !isHidden({ hex, registration: rg }, x.from_t));
    }
    return flights.filter((x) => !isHidden({ hex, callsign: x.callsign }, x.from_t));
  }

  /** the flights of the last `days` recorded days, newest first */
  async flights(q: { hex: string; days: number; nowSec: number; owner: boolean }): Promise<PastFlightsAnswer> {
    const days = daysBetween(q.nowSec - q.days * DAY, q.nowSec).slice(-q.days);
    const got = new Array<{ held: boolean; flags: number; flights: DayFlight[] }>(days.length);
    let next = 0;
    await Promise.all(Array.from({ length: 6 }, async () => {
      while (next < days.length) {
        const i = next++;
        const d = await this.store.open(days[i]);
        const r = d ? await this.store.flights(d, q.hex) : null;
        got[i] = { held: !!d, flags: r?.flags ?? 0, flights: r?.flights ?? [] };
      }
    }));
    const missing = days.filter((_, i) => !got[i].held);
    const flags = got.reduce((s, g) => s | g.flags, 0);
    const name = (id: string): PastAirport | null => { const a = id ? airportByIdent(id) : null; return a ? { id: a.id, name: a.n } : null; };
    const all = await this.may(q.hex, days, joinFlights(got.map((g) => g.flights)));
    const shown = q.owner ? all : all.filter((x) => visitorMaySee(x.callsign, flags));
    const none = missing.length === days.length;
    const why = none ? "The full record of these days isn't on the site yet." : missing.length ? `${days.length - missing.length} of ${days.length} days are on the site.` : all.length > shown.length ? HELD_REASON : undefined;
    return {
      recorded: true, status: none ? "none" : missing.length ? "thin" : "full", ...(why ? { reason: why } : {}), hex: q.hex, days_missing: missing,
      flights: shown.reverse().map((x) => ({ from_t: x.from_t, to_t: x.to_t, takeoff_t: x.takeoff_t, landing_t: x.landing_t, callsign: x.callsign || undefined, from_airport: name(x.from), to_airport: name(x.to), start_seen: x.start_seen, end_seen: x.end_seen })),
      credit: none ? null : { ...SKY_CREDIT },
    };
  }

  async sky(q: { box: WindowBBox; from: number; to: number; zoom: number; max: number; exclude: string | null; owner: boolean }): Promise<PastSkyAnswer> {
    const acc = new Map<number, SkyPiece[]>();
    const win = { ...q.box, from: q.from, to: q.to };
    const heldKeys = new Set<number>(), skip = q.exclude ? hexKey(q.exclude) : -1;
    const shown = q.owner ? undefined : visitorMaySee;
    const gone = (at: number) => (nothingHidden() ? undefined : (key: number, registration: string, callsign: string) => isHidden({ hex: keyHex(key), registration, callsign }, at));
    const breathe = () => new Promise<void>((ok) => setImmediate(ok)); // the trading loop shares this thread
    let have = 0, level: "fine" | "coarse" = "fine";
    const missing: string[] = [];
    const plan: Array<{ d: OpenDay; refs: SkyBlockRef[] }> = [];
    const days = daysBetween(q.from, q.to);
    const open: OpenDay[] = [];
    for (const day of days) { const d = await this.store.open(day); if (d) open.push(d); else missing.push(day); }
    const refs = async (lv: "fine" | "coarse") => {
      plan.length = 0;
      let n = 0;
      for (const d of open) {
        const r = await this.store.refs(d, lv, q.box, Math.floor((q.from - d.h.t0) / 3600), Math.floor((q.to - d.h.t0) / 3600));
        plan.push({ d, refs: r }); n += r.length;
      }
      return n;
    };
    if (q.zoom < PAST_SKY_FINE_ZOOM || (await refs("fine")) > PAST_SKY_FINE_BLOCKS) { level = "coarse"; have = await refs("coarse"); }
    if (level === "coarse" && have > PAST_SKY_COARSE_BLOCKS) return { ...EMPTY, status: "none", reason: "That is too much sky at once; a closer view or a shorter time shows the planes.", level };
    for (const { d, refs: rs } of plan) {
      for await (const { ref, raw } of this.store.blocks(d, rs)) {
        const { pieces, held } = scanBlock(raw, d.h.t0 + ref.hour * 3600, win, shown, gone(d.h.t0 + ref.hour * 3600));
        for (const k of held) heldKeys.add(k);
        for (const a of pieces) { const l = acc.get(a.key); if (l) l.push(a); else if (a.key !== skip) acc.set(a.key, [a]); }
        await breathe();
      }
    }
    acc.forEach((_, k) => heldKeys.delete(k));
    heldKeys.delete(skip);
    // in the air first, then the longest in view; only those are built
    const rank = Array.from(acc.entries(), ([key, l]) => ({ key, l, air: l.some((p) => p.air) ? 1 : 0, span: Math.max(...l.map((p) => p.t1)) - Math.min(...l.map((p) => p.t0)) }));
    rank.sort((a, b) => b.air - a.air || b.span - a.span);
    const hexes: WindowHex[] = [];
    for (const { key, l } of rank.slice(0, q.max)) {
      const pts = joinRuns(l.map(pieceFixes)), last = l.reduce((a, b) => (b.c && b.t1 >= a.t1 ? b : a));
      const gaps = pts.filter((p) => p.gap).map((p) => p.t);
      hexes.push({ i: keyHex(key), rg: last.rg || undefined, c: last.c || undefined, ty: last.ty || undefined, points: pts.map(point), raw_count: pts.length, truncated: false, ...(gaps.length ? { gaps } : {}) });
      if (hexes.length % 100 === 0) await breathe();
    }
    if (!open.length) return { ...EMPTY, status: "none", reason: "The full record of that day isn't on the site yet.", level };
    const why = [missing.length ? `the record of ${missing.join(" and ")} isn't on the site yet` : "", rank.length > q.max ? `${q.max} of ${rank.length} planes are drawn` : ""].filter(Boolean);
    return {
      recorded: true, status: missing.length ? "thin" : "full", ...(why.length ? { reason: sentence(why) } : {}),
      hexes, hexes_seen: rank.length, held_back: heldKeys.size, level, credit: { ...SKY_CREDIT },
    };
  }
}

export interface PastTrackAnswer {
  recorded: true; status: PastStatus; reason?: string; hex: string; callsign?: string; rg?: string; ty?: string;
  points: PastPoint[]; gaps?: number[]; points_recorded?: number;
  flight: null | { from_t: number; to_t: number; takeoff_t: number; landing_t: number; from_airport: PastAirport | null; to_airport: PastAirport | null; start_seen: boolean; end_seen: boolean };
  credit: PastCredit | null;
}
export interface PastFlightsAnswer {
  recorded: true; status: PastStatus; reason?: string; hex: string; days_missing: string[];
  flights: Array<{ from_t: number; to_t: number; takeoff_t: number; landing_t: number; callsign?: string; from_airport: PastAirport | null; to_airport: PastAirport | null; start_seen: boolean; end_seen: boolean }>;
  credit: PastCredit | null;
}
export interface PastSkyAnswer {
  recorded: true; status: PastStatus; reason?: string; hexes: WindowHex[]; hexes_seen: number;
  /** aircraft recorded there that a visitor is not shown (a count, never which) */
  held_back: number; level: "fine" | "coarse" | "own"; credit: PastCredit | null;
}
const EMPTY = { recorded: true as const, hexes: [], hexes_seen: 0, held_back: 0, credit: null };

const round = (t: number): number => Math.round(t);
const point = (p: SkyFix): PastPoint => [round(p.t), +p.la.toFixed(5), +p.lo.toFixed(5), metres(p.alt)];
const sentence = (w: string[]): string => { const s = w.join("; "); return `${s[0].toUpperCase()}${s.slice(1)}.`; };

/** Pure: an aircraft's pieces -> one track. Pieces share their edge positions; a
 *  break stays a break unless another piece holds the two sides joined. */
export function joinRuns(runs: SkyFix[][]): SkyFix[] {
  const joined = new Set<string>(), at = new Map<number, SkyFix>();
  for (const r of runs) r.forEach((p, k) => {
    if (!at.has(p.t)) at.set(p.t, p);
    if (k > 0 && !p.gap) joined.add(`${r[k - 1].t}|${p.t}`);
  });
  const all = Array.from(at.values()).sort((a, b) => a.t - b.t);
  return all.map((p, k) => ({ t: p.t, la: p.la, lo: p.lo, alt: p.alt, ...(k > 0 && !joined.has(`${all[k - 1].t}|${p.t}`) ? { gap: true } : {}) }));
}

// ── our own record, for the hours the daily archive has not reached yet ─────
export async function ownSky(q: { box: WindowBBox; from: number; to: number; zoom: number; max: number; exclude: string | null; owner: boolean },
  read: typeof readWindow = readWindow): Promise<PastSkyAnswer> {
  const r: WindowResult = await read({ kind: "aircraft", bbox: q.box, fromSec: q.from, toSec: q.to, zoom: Math.max(5, q.zoom), closeApproaches: false, caps: { maxHexes: 2_000, maxTotalPoints: 60_000, maxFiles: 24 } });
  const all = r.hexes.filter((h) => h.i !== q.exclude);
  const shown = q.owner ? all : all.filter((h) => visitorMaySee(h.c ?? "", 0));
  if (!shown.length) return { ...EMPTY, status: "none", reason: "The other planes of that time aren't on the site yet.", level: "own", held_back: all.length - shown.length };
  return {
    recorded: true, status: "thin", reason: "Only our own record so far, a position every several minutes; the full one arrives a day later.",
    hexes: shown.slice(0, q.max), hexes_seen: shown.length, held_back: all.length - shown.length, level: "own",
    credit: { text: "Recorded positions: our own archive of community receivers (adsb.lol, adsb.fi, airplanes.live)", url: "https://www.adsb.lol", licence: "ODbL 1.0 and non-commercial rows" },
  };
}

// ── one question ──────────────────────────────────────────────────────────
export type PastAsk =
  | { op: "track"; hex: string; from: number; to: number; max: number; owner: boolean }
  | { op: "flights"; hex: string; days: number; nowSec: number; owner: boolean }
  | { op: "sky"; box: WindowBBox; from: number; to: number; zoom: number; max: number; exclude: string | null; owner: boolean; nowSec: number };
export async function answerPast(past: PastSky, q: PastAsk, own: typeof ownSky = ownSky): Promise<PastTrackAnswer | PastFlightsAnswer | PastSkyAnswer> {
  if (q.op === "track") return past.track(q);
  if (q.op === "flights") return past.flights(q);
  if (q.op !== "sky") throw new Error("unknown question");
  const a = await past.sky(q);
  // the newest day is not published yet: what we recorded ourselves, said to be thin
  if (a.status === "none" && q.from > q.nowSec - 3 * DAY && !(await past.store.open(dayOf(q.from)))) return own(q);
  return a;
}
