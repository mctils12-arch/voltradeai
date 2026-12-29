// aircraftFlightTrack.ts — the WHOLE selected flight for the plane card's
// logged section (GET /api/data/track/aircraft/:hex), 2026-12-06.
//
// THE BUG (owner report, reproduced on production by the UI agent, read-only,
// tail a2605b): the card route returned the NEWEST 500 archived lines of the
// last 48 h (datacoreArchive.recentTrackAsync). A tracked tail is archived
// about every 20 s, so 500 lines cover about 2.8 h: the newest flight (5.02 h,
// 886 fixes) lost its first 126.5 minutes, takeoff and climb included, and it
// got worse the longer the plane was watched. Measured too: 7 of 500 card
// timestamps 5 s+ later than the fix (max 51 s), and the card's altitude a
// median 122 m above the reader's.
//
// WHAT THIS RETURNS INSTEAD:
//   - the whole newest flight (or, with from/to, the flight the flights list
//     names): the fixes are split into flights with the SAME splitter and the
//     SAME fix-time-corrected, de-duplicated series the flights list uses
//     (aircraftTrips.splitTrips over aircraftTrackData.fixFromLine/cleanFixes);
//   - evenly thinned over time to at most `max` points, the first fix
//     (takeoff) and the last fix (landing, or the newest while airborne)
//     always kept; the response says whether it thinned and by what step;
//   - per point the FIX'S OWN time (t; t_src says how it was obtained), the
//     archive's `al` unchanged (barometric when the aircraft sent one), the
//     labelled best altitude (alt_m + alt_kind: geometric where broadcast,
//     else barometric), and pt: "real" | "held".
//
// THE TWO DISCREPANCIES, settled:
//   - timestamp skew: a DEFECT of the old route. The archive's `t` is OUR
//     receive time unless the line says ft:1; the fix is `sp` seconds older.
//     fixFromLine subtracts it (t_src "receive_minus_age").
//   - the 122 m altitude offset: a DOCUMENTED DIFFERENCE. `al` is the
//     barometric pressure altitude (1013.25 hPa standard atmosphere) wherever
//     the aircraft sent one; the reader's alt_m is the GNSS altitude above the
//     WGS84 ellipsoid. In cold air pressure altitude reads high. Both are now
//     on every point, labelled.
//
// CHEAP TO POLL EVERY 30 s: one store per hex holds the cleaned fixes of the
// last STORE_WINDOW_S of local hour files. The first poll reads those files
// once (bloom-filtered); later polls read only the bytes appended to the
// still-growing plain hour file since the last poll, and a closed .gz hour
// file once. Bounded (Law IV): STORE_MAX_HEXES stores, LRU; idle stores
// dropped after STORE_IDLE_MS; STORE_MAX_FIXES per store.
//
// NEVER ESTIMATED: every point is an archived fix. pt "estimated" is
// reserved and never produced here (estimates: /api/data/aircraft/estimate).
import fs from "fs";
import path from "path";
import { archiveBaseDir, streamJsonlLines } from "./datacoreArchive";
import { IntentArchiveDecoder } from "./aircraftIntent";
import { bestAltitude, cleanFixes, fixFromLine, fixScore, type AltKind, type TimeSrc, type TrackFix } from "./aircraftTrackData";
import { scanArchiveRows, splitTrips, type NearestAirportFn, type Trip } from "./aircraftTrips";
import { registerHeapGauge } from "./heapDiag";
import { clearOnHiddenChange, partHidden } from "./hiddenAircraft";

export const FLIGHT_MAX_DEFAULT = 600;
export const FLIGHT_MAX_LIMIT = 2_000;
export const STORE_WINDOW_S = 48 * 3600;
export const STORE_MAX_HEXES = 32;
export const STORE_IDLE_MS = 15 * 60_000;
export const STORE_MAX_FIXES = 20_000;
/** a fix the feed was still re-serving this long after it heard it */
export const HELD_AGE_S = 30;
const HOUR_RE = /^(\d{4}-\d{2}-\d{2})-(\d{2})\.jsonl(\.gz)?$/;

export type PointKind = "real" | "held" | "estimated";
export interface FlightPoint {
  t: number; la: number; lo: number;
  /** the archive's altitude, m: barometric when the aircraft sent one (unchanged meaning) */
  al?: number;
  alt_m: number | null;
  alt_kind: AltKind | null;
  t_src: TimeSrc | "receive";
  pt: PointKind;
}

/** a cleaned fix, the time the archive stamped it (t_rx: our receive time
 *  unless the line said ft:1), and whether the feed was re-serving an old position */
export type StoredFix = TrackFix & { t_rx: number; held?: boolean };

/** `receive` = the archive's own stamp, for a caller that splices these
 *  points into another receive-stamped series (the Time Machine's window
 *  tracks: fleetReplayController asks ?time=receive). */
export function toPoint(f: StoredFix, receive = false): FlightPoint {
  const a = bestAltitude(f);
  return {
    t: receive ? f.t_rx : f.t, la: f.la, lo: f.lo, ...(f.al != null ? { al: f.al } : {}),
    alt_m: a.alt_m, alt_kind: a.alt_kind, t_src: receive ? "receive" : f.t_src, pt: f.held ? "held" : "real",
  };
}

/** Pure: evenly thin over TIME to at most `max` points, keeping the first and
 *  the last fix. Every kept point is a real fix (nothing interpolated). */
export function thinEvenly<T extends { t: number }>(fixes: readonly T[], max: number): { points: T[]; thinned: boolean; step_s: number | null } {
  const n = fixes.length;
  if (n <= max || max < 2) return { points: fixes.slice(), thinned: false, step_s: null };
  const t0 = fixes[0].t, t1 = fixes[n - 1].t;
  const step = (t1 - t0) / (max - 1);
  const out: T[] = [fixes[0]];
  let k = 1;
  for (let i = 1; i < n - 1 && out.length < max - 1; i++) {
    if (fixes[i].t >= t0 + k * step) {
      out.push(fixes[i]);
      // skip targets this fix already covers (a gap): never two picks for one fix
      while (t0 + k * step <= fixes[i].t) k++;
    }
  }
  out.push(fixes[n - 1]);
  return { points: out, thinned: true, step_s: Math.round(step) };
}

// ── the per-hex incremental store ─────────────────────────────────────────
const fileSize = (fp: string): number => { try { return fs.statSync(fp).size; } catch { return 0; } };
interface FileState { offset: number; done: boolean; dec: IntentArchiveDecoder }
interface HexStore { fixes: StoredFix[]; files: Map<string, FileState>; usedAt: number; dropped: number }
export interface PollStats { hit: boolean; files_opened: number; bytes_read: number }

/** Pure: one parsed line (+ its decoded x) -> a stored fix, or null. */
export function storedFix(row: Record<string, unknown>, dec: IntentArchiveDecoder): StoredFix | null {
  const f = fixFromLine(row, dec.feed(row));
  if (!f) return null;
  const sp = typeof row.sp === "number" ? row.sp : null;
  const t_rx = Math.floor(row.t as number);
  return sp != null && sp >= HELD_AGE_S ? { ...f, t_rx, held: true } : { ...f, t_rx };
}

/** Every local hour file's fixes for one hex, optionally bounded (the trips
 *  list and flights older than the store window). Same rows, same cleaning. */
export async function rangeRead(hex: string, baseDir: string, o: { fromSec?: number; toSec?: number; cap?: number } = {}): Promise<StoredFix[]> {
  const out: StoredFix[] = [];
  let cur = "";
  let dec = new IntentArchiveDecoder();
  // a receive-stamped line can be up to sp seconds later than its fix: widen the file pick by 10 min
  await scanArchiveRows("aircraft", [hex], baseDir, { fromSec: o.fromSec, toSec: o.toSec == null ? undefined : o.toSec + 600 }, (row, file) => {
    if (file !== cur) { cur = file; dec = new IntentArchiveDecoder(); } // x chains are per hour file
    const f = storedFix(row, dec);
    if (f) out.push(f);
  });
  let fixes = cleanFixes(out, fixScore).fixes;
  const cap = o.cap ?? STORE_MAX_FIXES;
  if (fixes.length > cap) fixes = fixes.slice(-cap);
  return fixes;
}

export class FlightTrackStore {
  private stores = new Map<string, HexStore>();
  constructor(private readonly baseDir: () => string = archiveBaseDir, private readonly now: () => number = () => Date.now()) {}

  size(): number { return this.stores.size; }

  private evict(nowMs: number): void {
    for (const [h, s] of Array.from(this.stores.entries())) if (nowMs - s.usedAt > STORE_IDLE_MS) this.stores.delete(h);
    while (this.stores.size > STORE_MAX_HEXES) {
      let lru: string | null = null, at = Infinity;
      this.stores.forEach((s, h) => { if (s.usedAt < at) { at = s.usedAt; lru = h; } });
      if (lru == null) break;
      this.stores.delete(lru);
    }
  }

  /** The hex's cleaned fixes over the store window, read incrementally. */
  async poll(hex: string): Promise<{ fixes: StoredFix[]; stats: PollStats; dropped: number }> {
    const nowMs = this.now();
    const fromSec = nowMs / 1000 - STORE_WINDOW_S;
    let s = this.stores.get(hex);
    const hit = !!s;
    if (!s) { s = { fixes: [], files: new Map(), usedAt: nowMs, dropped: 0 }; this.stores.set(hex, s); }
    s.usedAt = nowMs;
    const stats: PollStats = { hit, files_opened: 0, bytes_read: 0 };
    const dir = path.join(this.baseDir(), "aircraft");
    let names: string[] = [];
    try { names = fs.readdirSync(dir).sort(); } catch { names = []; }
    const fresh: StoredFix[] = [];
    const keep = new Set<string>();
    for (const name of names) {
      const m = HOUR_RE.exec(name);
      if (!m) continue;
      const hourSec = Date.parse(`${m[1]}T${m[2]}:00:00Z`) / 1000;
      if (!Number.isFinite(hourSec) || hourSec + 3600 < fromSec) continue;
      keep.add(name);
      const fp = path.join(dir, name);
      let st = s.files.get(name);
      if (m[3]) { // a closed, compressed hour: read once
        if (st?.done) continue;
        const dec = new IntentArchiveDecoder();
        stats.files_opened++;
        stats.bytes_read += fileSize(fp); // 0 when it vanished: the stream below reports that file as failed
        const ok = await streamJsonlLines(fp, true, (line) => { this.take(line, hex, dec, fresh); });
        s.files.set(name, { offset: 0, done: ok, dec });
        continue;
      }
      // a plain hour file: may still be growing; read only the new bytes
      let size = 0;
      try { size = fs.statSync(fp).size; } catch { continue; }
      if (!st) { st = { offset: 0, done: false, dec: new IntentArchiveDecoder() }; s.files.set(name, st); }
      if (size <= st.offset) continue;
      stats.files_opened++;
      const buf = Buffer.alloc(size - st.offset);
      const fd = fs.openSync(fp, "r");
      try { fs.readSync(fd, buf, 0, buf.length, st.offset); } finally { fs.closeSync(fd); }
      const lastNl = buf.lastIndexOf(10);
      if (lastNl < 0) continue; // no complete line yet
      stats.bytes_read += lastNl + 1;
      st.offset += lastNl + 1;
      for (const line of buf.toString("utf8", 0, lastNl).split("\n")) this.take(line, hex, st.dec, fresh);
    }
    for (const k of Array.from(s.files.keys())) if (!keep.has(k)) s.files.delete(k);
    if (fresh.length) {
      const c = cleanFixes([...s.fixes, ...fresh], fixScore);
      s.fixes = c.fixes;
    }
    // the window and the cap
    let cut = 0;
    while (cut < s.fixes.length && s.fixes[cut].t < fromSec) cut++;
    if (s.fixes.length - cut > STORE_MAX_FIXES) { s.dropped += s.fixes.length - cut - STORE_MAX_FIXES; cut = s.fixes.length - STORE_MAX_FIXES; }
    if (cut) s.fixes = s.fixes.slice(cut);
    this.evict(nowMs);
    return { fixes: s.fixes, stats, dropped: s.dropped };
  }

  private take(line: string, hex: string, dec: IntentArchiveDecoder, out: StoredFix[]): void {
    if (!line || !line.includes(hex)) return;
    let r: Record<string, unknown>;
    try { r = JSON.parse(line) as Record<string, unknown>; } catch { return; }
    if (r.i !== hex) return;
    const f = storedFix(r, dec); // decoded even when it is not kept: later lines build on it
    const src = typeof r.pv === "string" ? r.pv : r.ft === 1 ? "adsblol" : null; // as hiddenAircraft.ts reads a line
    if (f && !partHidden(src, { hex, registration: r.rg as string | undefined, callsign: r.c as string | undefined }, f.t)) out.push(f);
  }

  /** test hook */
  clear(): void { this.stores.clear(); }
}

// ── the response ──────────────────────────────────────────────────────────
export interface FlightTrackResponse {
  kind: "aircraft"; id: string;
  points: FlightPoint[];
  count: number;
  note?: string;
  flight: { start_t: number; end_t: number; fixes: number; in_progress: boolean } | null;
  points_total: number;
  thinned: boolean;
  step_s: number | null;
  max_points: number;
  window: { from: number; to: number; source: string };
  cache?: PollStats;
}

/** a flight still open: its last fix is recent and it did not end on the ground */
const IN_PROGRESS_S = 15 * 60;

/** Pure: from a cleaned series, the flight to show (the newest, or the one
 *  [fromSec, toSec] names) and its points, thinned. */
export function flightResponse(hex: string, fixes: readonly StoredFix[], o: {
  max: number; nowSec: number; window: { from: number; to: number; source: string };
  fromSec?: number; toSec?: number; nearest?: NearestAirportFn; receive?: boolean;
}): FlightTrackResponse {
  let pick: StoredFix[] = [];
  let trip: Trip | null = null;
  if (o.fromSec != null && o.toSec != null) {
    const tt = (f: StoredFix) => (o.receive ? f.t_rx : f.t);
    pick = fixes.filter((f) => tt(f) >= o.fromSec! && tt(f) <= o.toSec!);
  } else {
    const trips = splitTrips(fixes as StoredFix[], undefined, undefined, undefined, o.nearest);
    trip = trips.length ? trips[0] : null; // splitTrips sorts newest first
    if (trip) pick = fixes.filter((f) => f.t >= trip!.start_t && f.t <= trip!.end_t);
  }
  const th = thinEvenly(pick, o.max);
  const last = pick[pick.length - 1];
  const flight = pick.length ? {
    start_t: pick[0].t, end_t: last.t, fixes: pick.length,
    in_progress: o.nowSec - last.t <= IN_PROGRESS_S && !last.g,
  } : null;
  const points = th.points.map((f) => toPoint(f, o.receive));
  return {
    kind: "aircraft", id: hex, points, count: points.length,
    ...(points.length ? {} : { note: o.fromSec != null ? "no archived positions in this range" : "no archived flight in the last 48 h for this id" }),
    flight, points_total: pick.length, thinned: th.thinned, step_s: th.step_s, max_points: o.max, window: o.window,
  };
}

export function parseMax(raw: unknown): number {
  const n = parseInt(String(raw ?? ""), 10);
  return Number.isFinite(n) ? Math.min(FLIGHT_MAX_LIMIT, Math.max(2, n)) : FLIGHT_MAX_DEFAULT;
}

const shared = new FlightTrackStore();
clearOnHiddenChange(shared);
registerHeapGauge("aircraftFlightTrack.store", () => ({ entries: shared.size(), cap: STORE_MAX_HEXES }));

/** The route body for kind=aircraft. */
export async function aircraftFlightTrack(hex: string, q: { from?: unknown; to?: unknown; max?: unknown; time?: unknown },
  deps: { store?: FlightTrackStore; nowMs?: number; baseDir?: string; nearest?: NearestAirportFn } = {}): Promise<FlightTrackResponse> {
  const store = deps.store ?? shared;
  const nowMs = deps.nowMs ?? Date.now();
  const max = parseMax(q.max);
  const receive = String(q.time ?? "") === "receive";
  const fromSec = parseInt(String(q.from ?? ""), 10);
  const toSec = parseInt(String(q.to ?? ""), 10);
  if (Number.isFinite(fromSec) && Number.isFinite(toSec) && toSec > fromSec) {
    // a named flight: inside the store's window the store answers; older ones get a bounded read
    if (fromSec >= nowMs / 1000 - STORE_WINDOW_S) {
      const p = await store.poll(hex);
      const r = flightResponse(hex, p.fixes, { max, nowSec: nowMs / 1000, fromSec, toSec, receive, window: { from: fromSec, to: toSec, source: "local hour files (incremental store)" }, nearest: deps.nearest });
      return { ...r, cache: p.stats };
    }
    const fixes = await rangeRead(hex, deps.baseDir ?? archiveBaseDir(), { fromSec: fromSec - 600, toSec });
    return flightResponse(hex, fixes, { max, nowSec: nowMs / 1000, fromSec, toSec, receive, window: { from: fromSec, to: toSec, source: "local hour files (range read)" }, nearest: deps.nearest });
  }
  const p = await store.poll(hex);
  const r = flightResponse(hex, p.fixes, {
    max, nowSec: nowMs / 1000, window: { from: Math.floor(nowMs / 1000 - STORE_WINDOW_S), to: Math.floor(nowMs / 1000), source: "local hour files, last 48 h (incremental store)" }, nearest: deps.nearest,
  });
  return { ...r, cache: p.stats };
}
