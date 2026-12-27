/**
 * chokepointTransits.ts — a persisted hourly record of ships crossing six
 * strait gate lines, counted from our own vessel archive (World Replay
 * program, Part B; the lead's 2026-12-05 decision: the "chokepoint transit
 * counters" the brief named did not exist, so they are built here, as a new
 * DERIVED product from our AIS archive).
 *
 * WHAT IS COUNTED, per gate per UTC hour:
 *   - crossings: distinct vessels (MMSI) whose consecutive archived fixes
 *     (at most MAX_FIX_GAP_SEC apart) lie on opposite sides of the gate line
 *     with the track segment between them crossing it; by direction (the sea
 *     the vessel moved into) and by AIS ship-type class (cargo 70-79, tanker
 *     80-89, passenger 60-69 — ferries, which cross many times a day —, other);
 *   - box_vessels / box_fixes: distinct vessels and fixes inside the gate's
 *     box that hour, whether or not they crossed. This is the receiver-
 *     coverage reading: a gate where we see almost nobody is a gate where
 *     we have no receiver, and its zero means "no coverage", never "closed".
 *   A crossing is counted in the hour of the first fix past the line.
 *   An hour with no vessel file anywhere (local or R2) is written as
 *   state "no_vessel_data", never as zeros.
 *
 * GATE LINES are not ours: each is the limit line two adjacent seas share
 * in IHO S-23 "Limits of Oceans and Seas" (3rd ed., 1953), with the
 * coordinates of the PANGAEA digitization (CC BY 3.0, attribution required):
 *   IHO S-23 (1953); digitized by Sieger 2012, doi:10.1594/PANGAEA.777975, CC BY 3.0
 * Each gate below keeps the S-23 limit beside its coordinates, with the
 * degree values S-23 gives and that the digitized ends match, so a human can
 * check it against the publication (the IHO PDF is a scan; it could not be
 * machine-read when this was written).
 * LEFT OUT, each for its stated reason: Panama (S-23 defines no limit
 * there), the Suez Canal (S-23 defines only the Gulf of Suez entrance, which
 * counts Gulf traffic, not canal transits), Malacca north (the Malacca /
 * Andaman limit is ~400 km long; the Singapore Strait gate covers the route).
 *
 * WHAT IT IS NOT: a signal (no ladder gate passed) or an official transit
 * count. RAW derived counts from terrestrial AIS, which sees only what
 * receivers in range hear.
 *
 * COST (Law IV, B5): one vessel hour file read per hour (streamed; a regex
 * pre-filter keeps only fixes inside the six gate boxes before any parse),
 * at most CHOKEPOINT_HOURS_PER_TICK hours per tick, so a 30-day backfill spreads over
 * hours, not one event-loop stall. The record is ~6 short lines per hour,
 * day files gzipped after 3 days. R2 hours go through the boot cold source,
 * whose cache lives in the container's tmp dir (not the volume).
 *
 * No trading imports (SPINOUT-READY DATA LAYER).
 */
import fs from "fs";
import path from "path";
import zlib from "zlib";
import { archiveBaseDir, streamJsonlLines } from "./datacoreArchive";
import { getColdHourSource, hourName, type ColdHourSource } from "./aircraftWindow";
import { gzipDayFile } from "./gzipDayFile";
import { beat, zonedParts } from "./jobHeartbeat";

export const CHOKEPOINT_STREAM = "chokepoints";
export const GATE_SOURCE =
  "IHO S-23 (1953); digitized by Sieger 2012, doi:10.1594/PANGAEA.777975, CC BY 3.0";

type LatLon = [number, number];
export interface Gate {
  id: string;
  name: string;
  /** the S-23 limit this gate is, with the degree values S-23 gives */
  s23: string;
  /** the limit line's two ends, [lat, lon], from the PANGAEA digitization */
  a: LatLon;
  b: LatLon;
  /** the two seas the line separates, each with a point well inside it */
  seas: [{ name: string; ref: LatLon }, { name: string; ref: LatLon }];
  /** set while a gate's counts are under review: the record keeps counting,
   *  but no surface presents them as traffic and no rule reads them */
  under_review?: { since: string; why: string };
}

export const GATES: readonly Gate[] = [
  {
    id: "hormuz", name: "Strait of Hormuz",
    s23: "Persian Gulf, south-eastern limit (shared with the Gulf of Oman): a line joining Ras Limah (25°57'N) on the coast of Arabia and Ras al Kuh (25°48'N) on the Persian coast",
    a: [25.9431, 56.4583], b: [25.7917, 57.3],
    seas: [{ name: "Persian Gulf", ref: [26.8, 52.05] }, { name: "Gulf of Oman", ref: [24.5, 58.5] }],
  },
  {
    id: "bab_el_mandeb", name: "Bab-el-Mandeb",
    s23: "Red Sea, southern limit (shared with the Gulf of Aden): a line joining Husn Murad (12°40'N, 43°30'E) and Ras Siyan (12°29'N, 43°20'E)",
    a: [12.6722, 43.5056], b: [12.4806, 43.3194],
    seas: [{ name: "Red Sea", ref: [20.0, 38.5] }, { name: "Gulf of Aden", ref: [12.5, 47.5] }],
  },
  {
    id: "gibraltar", name: "Strait of Gibraltar",
    s23: "Strait of Gibraltar, eastern limit (shared with the Alboran Sea): a line joining Europa Point (36°07'N) and Point Almina (35°54'N)",
    a: [36.1106, -5.34444], b: [35.9014, -5.27778],
    seas: [{ name: "Strait of Gibraltar (Atlantic side)", ref: [35.95, -5.75] }, { name: "Mediterranean (Alboran Sea)", ref: [36.0, -4.0] }],
  },
  {
    id: "dover", name: "Strait of Dover",
    s23: "English Channel, eastern limit (shared with the North Sea): a line joining Walde Lighthouse (France, 1°55'E) and Leathercoat Point (England, 51°10'N)",
    a: [50.99, 1.92], b: [51.17, 1.4],
    seas: [{ name: "English Channel", ref: [50.3, -0.5] }, { name: "North Sea", ref: [54.0, 3.0] }],
  },
  {
    id: "bosporus", name: "Bosporus (northern entrance)",
    s23: "Sea of Marmara, north-eastern limit (shared with the Black Sea): a line joining Cape Rumili with Cape Anatoli (41°13'N)",
    a: [41.235, 29.1158], b: [41.2192, 29.1511],
    seas: [{ name: "Bosporus / Sea of Marmara", ref: [41.05, 29.0] }, { name: "Black Sea", ref: [43.0, 34.0] }],
  },
  {
    id: "singapore", name: "Singapore Strait (western entrance)",
    s23: "Singapore Strait, western limit (shared with the Malacca Strait): a line joining Tanjong Piai (1°16'N, 103°31'E) and Little Karimun Island (1°10'N, 103°23'E)",
    a: [1.265, 103.517], b: [1.16528, 103.383],
    seas: [{ name: "Malacca Strait", ref: [2.5, 101.5] }, { name: "Singapore Strait", ref: [1.25, 104.0] }],
    // 2026-12-07: under review from #1969 until two-sided coverage shipped.
    // On 12-05, 1,628 of 1,629 box fixes lay east of the line (the receivers
    // see the Singapore side, almost nothing on the Malacca side); measured
    // two-sided on 12-01/03/05 it is THIN (0 of 72 hours with 2 vessels on
    // each side), which the measure now says by itself, so the flag is gone.
  },
];

export const GATES_LEFT_OUT: ReadonlyArray<{ name: string; why: string }> = [
  { name: "Panama Canal", why: "IHO S-23 defines no limit there, so there is no cited line to count across" },
  { name: "Suez Canal", why: "IHO S-23 defines only the Gulf of Suez entrance, which would count Gulf traffic, not canal transits" },
  { name: "Malacca Strait (north)", why: "its S-23 limit with the Andaman Sea is ~400 km long; the Singapore Strait gate covers the route" },
];

// ── caps ─────────────────────────────────────────────────────────────────────
/** padding around each gate line for the box whose fixes are kept */
export const GATE_BOX_PAD_DEG = 0.25;
/** consecutive fixes further apart than this are not joined into a crossing */
export const MAX_FIX_GAP_SEC = 2 * 3600;
/** hours processed per tick (each one vessel hour file) */
export const CHOKEPOINT_HOURS_PER_TICK = 6;
/** hours newer than this are still being written: not processed yet */
export const CHOKEPOINT_SETTLE_SEC = 15 * 60;
/** how far back the job looks for unprocessed hours (the raw replay window) */
export const CHOKEPOINT_LOOKBACK_DAYS = 30;
/** day files are gzipped once their day is this old */
export const CHOKEPOINT_GZIP_AFTER_DAYS = 3;
export const CHOKEPOINT_TICK_MS = 10 * 60_000;
export const CHOKEPOINT_FIRST_TICK_MS = 3 * 60_000;

// ── receiver coverage (self-contained; thresholds filed in experiments.md
// before the first run, 2026-12-05). A gate-hour "has coverage" when at
// least COVERAGE_MIN_VESSELS distinct vessels are seen in its box; the share
// of such hours over a rolling 7 days, among hours with vessel data, is
// classed thin / partial / covered. Calibrated against the gates where we
// visibly have receivers (Gibraltar, Dover, Singapore), not against any
// third-party count.
export const COVERAGE_MIN_VESSELS = 2;
export const COVERAGE_WINDOW_HOURS = 7 * 24;
export const COVERAGE_THIN_BELOW = 0.25;
export const COVERAGE_COVERED_FROM = 0.9;
export type CoverageClass = "thin" | "partial" | "covered" | "unknown";

/**
 * TWO-SIDED COVERAGE (measurement change, 2026-12-07; filed thresholds kept).
 * An hour's coverage value is the SMALLER of the two per-side vessel counts
 * in the gate box (`box_sides`), so an hour counts toward "covered" only when
 * at least COVERAGE_MIN_VESSELS vessels were seen on EACH side of the line.
 * The first measure (#1965) used the whole box, which a port approach on one
 * side could fill alone: Singapore read "covered" with 1,628 of 1,629 fixes on
 * one side. A line written before the change has no `box_sides` and gives
 * null (not counted); the pass re-counts those hours while their raw hours
 * still exist. The new value can only be lower than the old one, never higher.
 */
export function coverageValue(r: GateHourRecord | undefined): number | null {
  if (!r || r.state !== "ok" || !r.box_sides) return null;
  const v = Object.values(r.box_sides);
  return v.length === 2 ? Math.min(v[0], v[1]) : null;
}

export function coverageClass(boxVessels: ReadonlyArray<number | null>): { cls: CoverageClass; share: number | null; hours: number } {
  const seen = boxVessels.filter((v): v is number => typeof v === "number");
  if (!seen.length) return { cls: "unknown", share: null, hours: 0 };
  const share = seen.filter((v) => v >= COVERAGE_MIN_VESSELS).length / seen.length;
  const cls: CoverageClass = share >= COVERAGE_COVERED_FROM ? "covered" : share < COVERAGE_THIN_BELOW ? "thin" : "partial";
  return { cls, share: Math.round(share * 1000) / 1000, hours: seen.length };
}

// ── geometry (lon as x, lat as y: fine at a strait's scale) ─────────────────
const side = (g: Gate, la: number, lo: number): number => {
  const [ay, ax] = g.a, [by, bx] = g.b;
  const v = (bx - ax) * (la - ay) - (by - ay) * (lo - ax);
  return v > 0 ? 1 : v < 0 ? -1 : 0;
};

/** does the move p → q cross the gate segment (not just its infinite line)? */
export function crossesGate(g: Gate, p: LatLon, q: LatLon): boolean {
  const sp = side(g, p[0], p[1]), sq = side(g, q[0], q[1]);
  if (sp === 0 || sq === 0 || sp === sq) return false;
  // the gate's ends must lie on opposite sides of the move's own line
  const o = (y1: number, x1: number, y2: number, x2: number, y: number, x: number) => {
    const v = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1);
    return v > 0 ? 1 : v < 0 ? -1 : 0;
  };
  const oa = o(p[0], p[1], q[0], q[1], g.a[0], g.a[1]);
  const ob = o(p[0], p[1], q[0], q[1], g.b[0], g.b[1]);
  return oa !== 0 && ob !== 0 && oa !== ob;
}

/** the sea a point is on the side of */
export function seaOf(g: Gate, la: number, lo: number): string | null {
  const s = side(g, la, lo);
  if (s === 0) return null;
  return side(g, g.seas[0].ref[0], g.seas[0].ref[1]) === s ? g.seas[0].name : g.seas[1].name;
}

interface Box { s: number; n: number; w: number; e: number }
export function gateBox(g: Gate, pad = GATE_BOX_PAD_DEG): Box {
  return {
    s: Math.min(g.a[0], g.b[0]) - pad, n: Math.max(g.a[0], g.b[0]) + pad,
    w: Math.min(g.a[1], g.b[1]) - pad, e: Math.max(g.a[1], g.b[1]) + pad,
  };
}
const inBox = (b: Box, la: number, lo: number) => la >= b.s && la <= b.n && lo >= b.w && lo <= b.e;

export type ShipClass = "cargo" | "tanker" | "passenger" | "other";
export function shipClass(st: unknown): ShipClass {
  const n = typeof st === "number" ? st : NaN;
  if (n >= 70 && n <= 79) return "cargo";
  if (n >= 80 && n <= 89) return "tanker";
  if (n >= 60 && n <= 69) return "passenger";
  return "other";
}

// ── one hour ─────────────────────────────────────────────────────────────────
export interface Fix { t: number; i: string; la: number; lo: number; cls: ShipClass }

export interface GateHourOk {
  gate: string; hour: string; t: number; state: "ok"; src: "local" | "r2";
  /** true when the previous hour's last fixes were joined (crossings straddling
   *  the hour boundary are counted); false = they could not be (the previous
   *  hour had no readable vessel file), so `crossings` is a FLOOR */
  carry: boolean;
  crossings: number;
  /** distinct vessels by the sea they moved into */
  dir: Record<string, number>;
  /** distinct vessels by AIS ship-type class */
  class: Record<ShipClass, number>;
  box_vessels: number;
  box_fixes: number;
  /** distinct vessels in the gate box on each side of the line, by sea name
   *  (since 2026-12-07; absent on lines written before) */
  box_sides?: Record<string, number>;
}
export interface GateHourNoData {
  gate: string; hour: string; t: number; state: "no_vessel_data";
  why: "missing" | "fetch_failed" | "unreadable";
  /** passes that tried to read the hour before it was written as no data */
  attempts?: number;
}
export type GateHourRecord = GateHourOk | GateHourNoData;

/** the last fix of each vessel seen in any gate box, carried to the next hour */
export type Carry = Map<string, Fix>;

const LALO_RE = /"la":(-?\d+(?:\.\d+)?),"lo":(-?\d+(?:\.\d+)?)/;

/** Pure: an hour's fixes (any order) + the carry from the previous hour →
 *  one record per gate, and the carry for the next hour. */
export function countHour(hourSec: number, fixes: Fix[], carry: Carry, src: "local" | "r2", gates: readonly Gate[] = GATES, carryJoined = true): { records: GateHourOk[]; carry: Carry } {
  const boxes = gates.map((g) => gateBox(g));
  fixes.sort((x, y) => (x.i < y.i ? -1 : x.i > y.i ? 1 : x.t - y.t));
  const per = gates.map(() => ({ crossed: new Map<string, { sea: string | null; cls: ShipClass }>(), seen: new Set<string>(), sides: new Map<string, Set<string>>(), fixes: 0 }));
  const next: Carry = new Map();
  for (let k = 0; k < fixes.length; k++) {
    const f = fixes[k];
    const prev = k > 0 && fixes[k - 1].i === f.i ? fixes[k - 1] : carry.get(f.i) ?? null;
    gates.forEach((g, gi) => {
      if (!inBox(boxes[gi], f.la, f.lo)) return;
      per[gi].seen.add(f.i);
      per[gi].fixes++;
      const sea = seaOf(g, f.la, f.lo);
      if (sea) {
        let s = per[gi].sides.get(sea);
        if (!s) { s = new Set(); per[gi].sides.set(sea, s); }
        s.add(f.i);
      }
      if (prev && f.t - prev.t <= MAX_FIX_GAP_SEC && f.t >= prev.t && crossesGate(g, [prev.la, prev.lo], [f.la, f.lo])) {
        per[gi].crossed.set(f.i, { sea: seaOf(g, f.la, f.lo), cls: f.cls });
      }
    });
    next.set(f.i, f);
  }
  // vessels not seen this hour keep their carry only while it can still join
  carry.forEach((f, i) => { if (!next.has(i) && hourSec + 3600 - f.t <= MAX_FIX_GAP_SEC) next.set(i, f); });
  const hour = hourName(hourSec).replace(/-(\d\d)$/, "T$1");
  const records = gates.map((g, gi): GateHourOk => {
    const dir: Record<string, number> = { [g.seas[0].name]: 0, [g.seas[1].name]: 0 };
    const cls: Record<ShipClass, number> = { cargo: 0, tanker: 0, passenger: 0, other: 0 };
    per[gi].crossed.forEach((c) => { if (c.sea) dir[c.sea]++; cls[c.cls]++; });
    return {
      gate: g.id, hour, t: hourSec, state: "ok", src, carry: carryJoined, crossings: per[gi].crossed.size, dir, class: cls,
      box_vessels: per[gi].seen.size, box_fixes: per[gi].fixes,
      box_sides: { [g.seas[0].name]: per[gi].sides.get(g.seas[0].name)?.size ?? 0, [g.seas[1].name]: per[gi].sides.get(g.seas[1].name)?.size ?? 0 },
    };
  });
  return { records, carry: next };
}

/** Stream one vessel hour file, keeping only fixes inside a gate box (a regex
 *  reads la/lo before any JSON.parse). null = the file could not be read. */
export async function readGateFixes(fp: string, gz: boolean, gates: readonly Gate[] = GATES): Promise<Fix[] | null> {
  const boxes = gates.map((g) => gateBox(g));
  const out: Fix[] = [];
  const ok = await streamJsonlLines(fp, gz, (line) => {
    const m = LALO_RE.exec(line);
    if (!m) return;
    const la = Number(m[1]), lo = Number(m[2]);
    if (!boxes.some((b) => inBox(b, la, lo))) return;
    let r: Record<string, unknown>;
    try { r = JSON.parse(line); } catch { return; }
    if (typeof r.i !== "string" || typeof r.t !== "number" || !Number.isFinite(r.t)) return;
    out.push({ t: r.t, i: r.i, la, lo, cls: shipClass(r.st) });
  });
  return ok ? out : null;
}

// ── the record on disk ───────────────────────────────────────────────────────
export function chokepointDir(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "chokepoints");
}
const PROGRESS = "_progress.json";
/** a vessel hour that exists but cannot be fetched or read is retried on this
 *  many passes (10 min apart, ~2 h) before it is written as no data */
export const CHOKEPOINT_MAX_ATTEMPTS = 12;
/** a vessel hour leaves the volume only once its whole day is verified in R2
 *  and is at least this old (archiveOffload.ts VESSEL_HOT_TIER_DAYS), so a
 *  written hour is always local or in R2: "missing" is final once settled —
 *  except on a server whose cold tier is not wired, where an hour older than
 *  this may be in R2 and stays retryable */
export const CHOKEPOINT_LOCAL_FLOOR_DAYS = 8;

interface Progress { v: 2; done: number[]; attempts: Record<string, number> }
function loadProgress(dir: string): { done: Set<number>; attempts: Map<number, number> } {
  try {
    const p = JSON.parse(fs.readFileSync(path.join(dir, PROGRESS), "utf8")) as Partial<Progress>;
    const done = new Set(Array.isArray(p.done) ? p.done.filter((x) => Number.isInteger(x)) : []);
    const attempts = new Map<number, number>();
    if (p.attempts && typeof p.attempts === "object") {
      for (const [k, v] of Object.entries(p.attempts)) if (Number.isInteger(Number(k)) && typeof v === "number") attempts.set(Number(k), v);
    }
    return { done, attempts };
  } catch (e: unknown) {
    if ((e as NodeJS.ErrnoException)?.code !== "ENOENT") console.error(`[chokepoints] progress not read: ${e instanceof Error ? e.message : String(e)}`);
    return { done: new Set(), attempts: new Map() };
  }
}
function saveProgress(dir: string, done: Set<number>, attempts: Map<number, number>, minKeep: number): void {
  const kept = Array.from(done).filter((h) => h >= minKeep).sort((a, b) => a - b);
  const att: Record<string, number> = {};
  attempts.forEach((n, h) => { if (h >= minKeep && !done.has(h)) att[String(h)] = n; });
  const tmp = path.join(dir, `${PROGRESS}.${process.pid}.tmp`);
  fs.writeFileSync(tmp, JSON.stringify({ v: 2, done: kept, attempts: att } satisfies Progress));
  fs.renameSync(tmp, path.join(dir, PROGRESS));
}

function appendRecords(dir: string, records: GateHourRecord[]): void {
  if (!records.length) return;
  const day = records[0].hour.slice(0, 10);
  fs.appendFileSync(path.join(dir, `${day}.jsonl`), records.map((r) => JSON.stringify(r)).join("\n") + "\n");
}

// ── THE reader (one for the replay read, the Time Machine and B3's rules) ────
// The writer can append an hour twice: a process exit between appending an
// hour's lines and saving the progress file re-appends that hour on the next
// boot, and a recount after a retry appends it again. The record is therefore
// read LAST-LINE-WINS per (gate, t): a later line for the same gate-hour
// replaces an earlier one. Day files are read .jsonl.gz first, then .jsonl
// (lines appended after a day was compressed are later), so "later" holds
// across compression too.
export const CHOKEPOINT_READ_MAX_DAYS = 31;

export interface RecordRead {
  /** one record per gate-hour inside [fromSec, toSec), sorted by t, then gate order */
  records: GateHourRecord[];
  /** lines that were replaced by a later line for the same gate-hour */
  superseded: number;
  /** lines that could not be read as a record */
  unreadable: number;
  days_read: string[];
}

function dayLines(dir: string, day: string): string[] {
  const out: string[] = [];
  const gzp = path.join(dir, `${day}.jsonl.gz`);
  const plain = path.join(dir, `${day}.jsonl`);
  try { if (fs.existsSync(gzp)) out.push(...zlib.gunzipSync(fs.readFileSync(gzp)).toString("utf8").split("\n")); }
  catch (e: unknown) { console.error(`[chokepoints] ${day}.jsonl.gz not read: ${e instanceof Error ? e.message : String(e)}`); }
  try { if (fs.existsSync(plain)) out.push(...fs.readFileSync(plain, "utf8").split("\n")); }
  catch (e: unknown) { console.error(`[chokepoints] ${day}.jsonl not read: ${e instanceof Error ? e.message : String(e)}`); }
  return out;
}

/** Read the record for [fromSec, toSec), at most CHOKEPOINT_READ_MAX_DAYS
 *  day files, last line wins per gate-hour. */
export function readChokepointRecords(fromSec: number, toSec: number, o: { baseDir?: string; gates?: readonly string[] } = {}): RecordRead {
  const dir = chokepointDir(o.baseDir);
  const want = o.gates ? new Set(o.gates) : null;
  const firstDay = Math.floor(fromSec / 86400) * 86400;
  const lastDay = Math.floor((toSec - 1) / 86400) * 86400;
  const days: string[] = [];
  for (let d = Math.max(firstDay, lastDay - (CHOKEPOINT_READ_MAX_DAYS - 1) * 86400); d <= lastDay; d += 86400) {
    days.push(new Date(d * 1000).toISOString().slice(0, 10));
  }
  const byKey = new Map<string, GateHourRecord>();
  let superseded = 0, unreadable = 0;
  for (const day of days) {
    for (const line of dayLines(dir, day)) {
      if (!line) continue;
      let r: GateHourRecord;
      try { r = JSON.parse(line); } catch { unreadable++; continue; }
      if (!r || typeof r.gate !== "string" || typeof r.t !== "number" || (r.state !== "ok" && r.state !== "no_vessel_data")) { unreadable++; continue; }
      if (r.t < fromSec || r.t >= toSec || (want && !want.has(r.gate))) continue;
      const k = `${r.gate}|${r.t}`;
      if (byKey.has(k)) { superseded++; byKey.delete(k); }
      byKey.set(k, r);
    }
  }
  const order = new Map(GATES.map((g, i) => [g.id, i]));
  const records = Array.from(byKey.values()).sort((a, b) => a.t - b.t || (order.get(a.gate) ?? 99) - (order.get(b.gate) ?? 99));
  return { records, superseded, unreadable, days_read: days };
}

export interface PassDeps {
  baseDir?: string;
  nowMs?: number;
  /** undefined = the boot-registered R2 source; null = local only */
  coldSource?: ColdHourSource | null;
  hoursPerPass?: number;
  /** yields between hours so a backfill never holds the event loop */
  yieldFn?: () => Promise<void>;
}

export interface PassResult { processed: number; ok: number; noData: number; retrying: number; pending: number; crossings: number; carryRebuilt: number; carryLost: number; hoursThisPass: number; recounted: number }

let carry: Carry = new Map();
let carryHour: number | null = null;
export function _resetChokepointsForTests(): void { carry = new Map(); carryHour = null; for (const t of timers) { clearTimeout(t); clearInterval(t); } timers = []; running = false; }

/** during the NYSE regular session (09:30-16:00 ET, weekdays; holidays are
 *  treated as session days, which only slows the backfill) a pass does one
 *  hour, so the live hour keeps up and the backfill waits for the close */
export const CHOKEPOINT_HOURS_PER_PASS_IN_SESSION = 1;
export function inUsSession(nowMs: number): boolean {
  const z = zonedParts(nowMs, "America/New_York");
  if (z.weekday === "Sat" || z.weekday === "Sun") return false;
  return z.minutes >= 9 * 60 + 30 && z.minutes < 16 * 60;
}

type HourLoad =
  | { state: "ok"; fixes: Fix[]; src: "local" | "r2" }
  | { state: "missing"; final: boolean }
  | { state: "retry"; why: "fetch_failed" | "unreadable" };

async function loadHour(h: number, vdir: string, cold: ColdHourSource | null, nowSec: number): Promise<HourLoad> {
  const nm = hourName(h);
  let file: { fp: string; gz: boolean } | null = null;
  let src: "local" | "r2" = "local";
  for (const [name, gz] of [[`${nm}.jsonl`, false], [`${nm}.jsonl.gz`, true]] as const) {
    const fp = path.join(vdir, name);
    if (fs.existsSync(fp)) { file = { fp, gz }; break; }
  }
  if (!file) {
    if (!cold || cold.locate("vessels", h) !== "available") {
      // no file anywhere: final, unless the cold tier is not wired and the
      // hour is old enough to have been moved there
      const final = !!cold || nowSec - h < CHOKEPOINT_LOCAL_FLOOR_DAYS * 86400;
      return { state: "missing", final };
    }
    src = "r2";
    file = await cold.fetch("vessels", h).catch(() => null);
    if (!file) return { state: "retry", why: "fetch_failed" };
  }
  const fixes = await readGateFixes(file.fp, file.gz);
  return fixes ? { state: "ok", fixes, src } : { state: "retry", why: "unreadable" };
}

/** One pass: the oldest unprocessed closed hours in the lookback, up to
 *  hoursPerPass (one during the US session), each counted and appended, or
 *  written as no_vessel_data when final; a fetch or read failure is retried
 *  on later passes, up to CHOKEPOINT_MAX_ATTEMPTS, before it is. */
/** is the raw vessel hour still on the volume or in R2 (not past its retention)? */
function rawHourReadable(h: number, vdir: string, cold: ColdHourSource | null): boolean {
  const nm = hourName(h);
  if (fs.existsSync(path.join(vdir, `${nm}.jsonl`)) || fs.existsSync(path.join(vdir, `${nm}.jsonl.gz`))) return true;
  return !!cold && cold.locate("vessels", h) === "available";
}

export async function runChokepointPass(deps: PassDeps = {}): Promise<PassResult> {
  const nowMs = deps.nowMs ?? Date.now();
  const nowSec = Math.floor(nowMs / 1000);
  const base = deps.baseDir || archiveBaseDir();
  const dir = chokepointDir(base);
  const vdir = path.join(base, "vessels");
  const cold = deps.coldSource === undefined ? getColdHourSource() : deps.coldSource;
  const yieldFn = deps.yieldFn ?? (() => new Promise<void>((r) => setImmediate(r)));
  fs.mkdirSync(dir, { recursive: true });
  const { done, attempts } = loadProgress(dir);
  const lastClosed = Math.floor((nowSec - CHOKEPOINT_SETTLE_SEC) / 3600) * 3600 - 3600;
  const first = Math.floor((nowSec - CHOKEPOINT_LOOKBACK_DAYS * 86400) / 3600) * 3600;
  const todo: number[] = [];
  for (let h = first; h <= lastClosed; h += 3600) if (!done.has(h)) todo.push(h);
  // TWO-SIDED COVERAGE: hours already counted without per-side box counts are
  // counted again (newest first, ahead of the backfill) while their raw hours
  // still exist; the reader keeps the last line per gate-hour, so the new line
  // replaces the old one
  const redo = new Set<number>();
  for (const r of readChokepointRecords(first, lastClosed + 3600 - 1, { baseDir: base }).records) {
    if (r.state === "ok" && !r.box_sides && done.has(r.t) && (attempts.get(r.t) ?? 0) < CHOKEPOINT_MAX_ATTEMPTS && rawHourReadable(r.t, vdir, cold)) redo.add(r.t);
  }
  todo.unshift(...Array.from(redo).sort((x, y) => y - x));
  const perPass = deps.hoursPerPass ?? (inUsSession(nowMs) ? CHOKEPOINT_HOURS_PER_PASS_IN_SESSION : CHOKEPOINT_HOURS_PER_TICK);
  const batch = todo.slice(0, perPass);
  const res: PassResult = { processed: 0, ok: 0, noData: 0, retrying: 0, pending: todo.length - batch.length, crossings: 0, carryRebuilt: 0, carryLost: 0, hoursThisPass: perPass, recounted: 0 };
  const noData = (h: number, why: GateHourNoData["why"], n?: number) => {
    const hour = hourName(h).replace(/-(\d\d)$/, "T$1");
    appendRecords(dir, GATES.map((g): GateHourNoData => ({ gate: g.id, hour, t: h, state: "no_vessel_data", why, ...(n ? { attempts: n } : {}) })));
  };
  for (const h of batch) {
    const got = await loadHour(h, vdir, cold, nowSec);
    // a recount never overwrites a counted hour with "no data": if its raw
    // hour cannot be read now, the old line stays and the hour is tried again
    if (redo.has(h) && got.state !== "ok") {
      attempts.set(h, (attempts.get(h) ?? 0) + 1); // bounded: past the cap the old line simply stays
      saveProgress(dir, done, attempts, first);
      res.retrying++;
      await yieldFn();
      continue;
    }
    if (got.state === "retry" || (got.state === "missing" && !got.final)) {
      const n = (attempts.get(h) ?? 0) + 1;
      carry = new Map(); carryHour = null;
      if (n < CHOKEPOINT_MAX_ATTEMPTS) {
        attempts.set(h, n); // retried next pass: not done, nothing appended
        res.retrying++;
        saveProgress(dir, done, attempts, first);
        await yieldFn();
        continue;
      }
      noData(h, got.state === "retry" ? got.why : "missing", n);
      res.noData++;
    } else if (got.state === "missing") {
      noData(h, "missing");
      res.noData++;
      carry = new Map(); carryHour = null; // a gap breaks the join across hours
    } else {
      let c: Carry;
      let joined: boolean;
      if (carryHour === h - 3600) { c = carry; joined = true; }
      else {
        // a restart (or a gap in this process's own order): rebuild the carry
        // from the previous hour's own file, when there is one
        const prev = await loadHour(h - 3600, vdir, cold, nowSec);
        if (prev.state === "ok") { c = countHour(h - 3600, prev.fixes, new Map(), prev.src).carry; joined = true; res.carryRebuilt++; }
        else { c = new Map(); joined = false; res.carryLost++; }
      }
      const out = countHour(h, got.fixes, c, got.src, GATES, joined);
      appendRecords(dir, out.records);
      if (redo.has(h)) res.recounted++;
      carry = out.carry; carryHour = h;
      res.ok++;
      res.crossings += out.records.reduce((a, r) => a + r.crossings, 0);
    }
    done.add(h);
    attempts.delete(h);
    res.processed++;
    saveProgress(dir, done, attempts, first);
    await yieldFn();
  }
  // compress old day files (merge-safe helper)
  try {
    for (const f of fs.readdirSync(dir)) {
      const m = /^(\d{4}-\d{2}-\d{2})\.jsonl$/.exec(f);
      if (m && nowSec - Date.parse(`${m[1]}T00:00:00Z`) / 1000 > CHOKEPOINT_GZIP_AFTER_DAYS * 86400) gzipDayFile(path.join(dir, f));
    }
  } catch (e: unknown) {
    console.error(`[chokepoints] gzip pass: ${e instanceof Error ? e.message : String(e)}`);
  }
  return res;
}

// ── boot ─────────────────────────────────────────────────────────────────────
export function chokepointsEnabled(env: Record<string, string | undefined> = process.env): boolean {
  const v = String(env.VOLTRADE_CHOKEPOINTS ?? "").trim().toLowerCase();
  return !(v === "off" || v === "0" || v === "false" || v === "no");
}

let timers: Array<ReturnType<typeof setTimeout>> = [];
let running = false;

/** First pass 3 min after boot, then every 10 min. */
export function bootChokepointTransits(env: NodeJS.ProcessEnv = process.env): boolean {
  if (timers.length || !chokepointsEnabled(env)) return false;
  const tick = async () => {
    if (running) return;
    running = true;
    beat("chokepoint_transits", "start");
    try {
      const r = await runChokepointPass();
      beat("chokepoint_transits", "finish", "ok",
        `${r.processed} hours (${r.ok} counted, ${r.noData} with no vessel data, ${r.retrying} to retry), ${r.crossings} crossings, ` +
        `carry rebuilt ${r.carryRebuilt}/lost ${r.carryLost}, ${r.recounted} recounted for two-sided coverage, ${r.pending} still to do (${r.hoursThisPass} h a pass now)`);
    } catch (e: unknown) {
      beat("chokepoint_transits", "finish", "error", e instanceof Error ? e.message : String(e));
    } finally {
      running = false;
    }
  };
  const first = setTimeout(() => { void tick(); }, CHOKEPOINT_FIRST_TICK_MS);
  first.unref?.();
  const every = setInterval(() => { void tick(); }, CHOKEPOINT_TICK_MS);
  every.unref?.();
  timers = [first, every];
  return true;
}
