/**
 * fleetUtilization.ts — corporate-fleet utilization series (BUILD ORDER 3
 * #1, 2026-07-05; the first FUSION product: aircraft position archive x
 * entity spine). GATE 1 (join accuracy) PASSED 2026-07-05 under
 * pre-stated criteria: 20/20 stratified hexes matched independent
 * adsbdb registrations exactly (experiments.md). GATE 2 (utilization x
 * earnings) NOT attempted — nothing here is a SIGNAL.
 *
 * The series: per spine owner (corporations + LLCs), weekly flight
 * counts and airborne hours derived by SESSIONIZING archived airborne
 * points per hex (gap > SESSION_GAP_MIN between consecutive points =
 * new flight). HONESTY built into the numbers:
 *  - the archive samples adaptively (thinned away from sites), so
 *    session hours are LOWER BOUNDS and flight counts can split a long
 *    cruise with a coverage gap into two — the route note says so;
 *  - trustee/leasing registrations (TVPX, banks) hide beneficial
 *    owners — the gate-1 sample surfaced exactly this, so the payload
 *    labels owners as REGISTRANTS, never "the company flying it";
 *  - weeks with no archive coverage are absent, not zero.
 *
 * Same expensive-scan discipline as aircraftEntities: built in the
 * background (aircraftArchiveWarm.ts, every 6 h), the held copy served.
 */
import fs from "fs";
import path from "path";
import zlib from "zlib";
import { archiveBaseDir, RAW_RETENTION_DAYS } from "./datacoreArchive";
import { loadEntitySpine, type SpineRecord } from "./aircraftEntities";
import { resolveOperator, isTrusteeRegistrant, operatorGroup } from "./operatorResolution";
import { passAircraftArchive, passAircraftFiles, type ArchiveRecord } from "./aircraftArchivePass";
import { fleetCoverage, type FleetCoverage, type CoverageUnavailable } from "./fleetCoverage";

export const SESSION_GAP_MIN = 45;
const CORPORATE_TYPES = new Set(["corporation", "llc"]);

export interface HexWeekly {
  /** ISO date of the week's Monday -> {f: flights, h: airborne hours} */
  [weekStart: string]: { f: number; h: number };
}

/** Monday of the week containing epoch-seconds t, as ISO date. */
export function weekStart(tSec: number): string {
  const d = new Date(tSec * 1000);
  const dow = (d.getUTCDay() + 6) % 7; // Mon=0
  d.setUTCDate(d.getUTCDate() - dow);
  return d.toISOString().slice(0, 10);
}

/** Sessionize one hex's sorted airborne timestamps into flights and fold
 *  into weekly buckets. A session's hours = last-first (lower bound); a
 *  session is attributed to the week it STARTED in. `groundSec` (sorted) are
 *  times the aircraft was seen on the ground: a flight ends there, however
 *  short the stop. */
export function foldSessions(timesSec: number[], out: HexWeekly = {}, gapMin = SESSION_GAP_MIN, groundSec: number[] = []): HexWeekly {
  if (!timesSec.length) return out;
  const gap = gapMin * 60;
  let start = timesSec[0];
  let prev = timesSec[0];
  const commit = (s: number, e: number) => {
    const wk = weekStart(s);
    const cur = out[wk] || (out[wk] = { f: 0, h: 0 });
    cur.f += 1;
    cur.h = +(cur.h + (e - s) / 3600).toFixed(2);
  };
  let g = 0;
  for (let i = 1; i < timesSec.length; i++) {
    const t = timesSec[i];
    while (g < groundSec.length && groundSec[g] <= prev) g++;
    if (t - prev > gap || (g < groundSec.length && groundSec[g] < t)) {
      commit(start, prev);
      start = t;
    }
    prev = t;
  }
  commit(start, prev);
  return out;
}

// ── archive scan (airborne timestamps per hex) ──────────────────────────────

export interface HexAcc {
  times: number[];
  calls: string[];
  /** the first time on the ground after each run of airborne points */
  ground: number[];
  /** how many airborne points there were at the last ground time kept */
  landedAt: number;
}

/** Fold one parsed archive record into the per-hex airborne accumulator:
 *  records without a string icao24 / numeric time are skipped, and of the
 *  ground points (`g`) only the first after airborne ones is kept, as the end
 *  of a flight (an aircraft never seen in the air gets no entry). Callsigns
 *  are kept as OCCURRENCES, not distinct strings: one callsign seen twice is
 *  two observations of the same operator (the min-samples rule counts these),
 *  at most 32 per hex. */
export function foldAirborne(acc: Map<string, HexAcc>, r: ArchiveRecord): void {
  if (!r || typeof r.i !== "string" || typeof r.t !== "number") return;
  const hex = r.i.toLowerCase();
  let a = acc.get(hex);
  if (r.g) {
    if (a && a.times.length > a.landedAt) { a.ground.push(r.t); a.landedAt = a.times.length; }
    return;
  }
  if (!a) acc.set(hex, (a = { times: [], calls: [], ground: [], landedAt: 0 }));
  a.times.push(r.t);
  if (r.c && a.calls.length < 32) a.calls.push(r.c as string);
}

async function scanArchive(base: string, acc: Map<string, HexAcc>): Promise<void> {
  await passAircraftArchive(base, [(r) => foldAirborne(acc, r)]);
}

export interface OwnerSeries {
  owner: string;
  /** listed parent group for ticker-level studies (Envoy -> American, ...);
   *  equals owner when no mapping applies */
  group: string;
  /** how airframes joined this series: callsign-resolved operator vs FAA
   *  registrant (BUILD ORDER 4 #1 — basis always labeled, never mixed
   *  silently) */
  resolution: { callsign: number; registrant: number };
  /** airframes whose FAA registrant is a trustee/leasing shell */
  trustee_airframes: number;
  registrant_type: string;
  n_airframes: number;
  weekly: HexWeekly;
}

/** Which owner key a hex's accumulated points join to, and by what basis —
 *  callsign-resolved operator when its archived callsigns carry a known
 *  ICAO prefix (works even for non-US hexes the spine can't match),
 *  otherwise the spine corporate/LLC registrant, otherwise null (doesn't
 *  join any series). Shared by buildFleetSeries (live series) and
 *  preserveWeeklyBeforeRollup (permanent weekly archive below) so the two
 *  can never drift on WHICH hex belongs to WHICH owner. */
function resolveOwnerKey(calls: string[], e: SpineRecord | null | undefined):
    { key: string; rtype: string; basis: "callsign" | "registrant" } | null {
  const op = resolveOperator(calls);
  if (op) return { key: op.operator, rtype: "operator", basis: "callsign" };
  if (e && CORPORATE_TYPES.has(e.registrant_type || "")) return { key: e.owner, rtype: e.registrant_type!, basis: "registrant" };
  return null;
}

/** Full scan -> per-OPERATOR weekly series. */
export async function buildFleetSeries(base = archiveBaseDir(), spineFp?: string): Promise<OwnerSeries[]> {
  if (!fs.existsSync(path.join(base, "aircraft"))) return [];
  const acc = new Map<string, HexAcc>();
  await scanArchive(base, acc);
  return assembleFleetSeries(acc, base, spineFp);
}

/** The per-operator series from an accumulator a pass has filled (here, or
 *  the shared pass in aircraftArchiveWarm.ts), merged with the permanent
 *  weekly archive. Sorts each hex's times in place. */
export function assembleFleetSeries(acc: Map<string, HexAcc>, base = archiveBaseDir(), spineFp?: string): OwnerSeries[] {
  const spine = loadEntitySpine(spineFp);
  const byOwner = new Map<string, OwnerSeries>();
  acc.forEach((a, hex) => {
    const e = spine?.[hex];
    const resolved = resolveOwnerKey(a.calls, e);
    if (!resolved) return;
    const { key, rtype, basis } = resolved;
    a.times.sort((x: number, y: number) => x - y);
    let s = byOwner.get(key);
    if (!s) byOwner.set(key, (s = { owner: key, group: operatorGroup(key), resolution: { callsign: 0, registrant: 0 }, trustee_airframes: 0, registrant_type: rtype, n_airframes: 0, weekly: {} }));
    s.n_airframes++;
    s.resolution[basis]++;
    if (isTrusteeRegistrant(e?.owner)) s.trustee_airframes++;
    a.ground.sort((x: number, y: number) => x - y);
    foldSessions(a.times, s.weekly, SESSION_GAP_MIN, a.ground);
  });

  // Merge in weeks PERMANENTLY PRESERVED before their source raw files aged
  // past datacoreArchive's RAW_RETENTION_DAYS and were deleted (see
  // preserveWeeklyBeforeRollup below) — without this, the scan above can
  // only ever see RAW_RETENTION_DAYS (7 days) of history no matter how long
  // the archive has been running. An owner with ONLY historical weeks (no
  // airframes in the current live window) still appears, honestly labeled.
  const historical = loadWeeklyArchive(base);
  for (const [key, weekly] of Object.entries(historical.owners)) {
    let s = byOwner.get(key);
    if (!s) byOwner.set(key, (s = { owner: key, group: operatorGroup(key), resolution: { callsign: 0, registrant: 0 }, trustee_airframes: 0, registrant_type: "historical-archive-only", n_airframes: 0, weekly: {} }));
    addWeekly(s.weekly, weekly);
  }

  return Array.from(byOwner.values()).sort((a, b) => b.n_airframes - a.n_airframes);
}

// ── permanent weekly archive (survives the 7-day raw-file rollup) ──────────
// buildFleetSeries above can only ever see RAW_RETENTION_DAYS of raw-file
// history — datacoreArchive.rollupOldDaysAsync deletes hour files past that
// window, and its own daily-track summary drops callsigns entirely (can't
// be replayed for operator resolution). Found this session while trying to
// actually run the BUILD ORDER 3d mining design's pre-registered
// "fleet-utilization week-over-week outliers" pass (research/
// open_questions.md, RE-RUN TRIGGER ~2026-08-03 — archive depth alone
// looked ready, but the live series only ever showed ONE week no matter
// how old the archive was). FIX: fold each raw hour file into permanent
// per-owner weekly {f,h} totals BEFORE the generic rollup deletes it,
// merge-add into a small persisted file (weeks are ~52/year x a few
// hundred owners — trivial size, same small-derived-artifact discipline as
// entity_spine.json). Data already rolled up by the PRE-EXISTING rollup
// (everything older than ~7 days as of this fix shipping) is unrecoverably
// lost — this closes the gap going forward only; see the research log for
// the honest re-baselined trigger date.
const WEEKLY_ARCHIVE_NAME = "aircraft_fleet_weekly.json.gz";
// Files this old are certainly already deleted by rollupOldDaysAsync's own
// cutoff (it runs every 6h) — safe to drop from the processed-file
// tracking set below so it doesn't grow forever.
const PROCESSED_PRUNE_DAYS = RAW_RETENTION_DAYS + 3;
const HOUR_FILE_RE = /^(\d{4}-\d{2}-\d{2})-\d{2}\.jsonl(\.gz)?$/;

interface WeeklyArchive {
  /** raw hour filenames already folded in — makes preserveWeeklyBeforeRollup
   *  safe to run twice on the same files (e.g. a crash/restart between this
   *  step and datacoreArchive's rollup delete) without double-counting. */
  processedFiles: string[];
  owners: Record<string, HexWeekly>;
}

function weeklyArchivePath(base: string): string {
  return path.join(base, WEEKLY_ARCHIVE_NAME);
}

function loadWeeklyArchive(base: string): WeeklyArchive {
  try {
    const parsed = JSON.parse(zlib.gunzipSync(fs.readFileSync(weeklyArchivePath(base))).toString());
    return { processedFiles: Array.isArray(parsed.processedFiles) ? parsed.processedFiles : [], owners: parsed.owners || {} };
  } catch {
    return { processedFiles: [], owners: {} };
  }
}

function saveWeeklyArchive(base: string, archive: WeeklyArchive): void {
  fs.writeFileSync(weeklyArchivePath(base), zlib.gzipSync(JSON.stringify(archive)));
}

/** Merge-add `from`'s week buckets into `into` (never overwrite — a week
 *  can legitimately accumulate contributions from multiple rollup ticks
 *  when only PART of its files have aged past retention so far). */
function addWeekly(into: HexWeekly, from: HexWeekly): void {
  for (const [wk, v] of Object.entries(from)) {
    const cur = into[wk] || (into[wk] = { f: 0, h: 0 });
    cur.f += v.f;
    cur.h = +(cur.h + v.h).toFixed(2);
  }
}

/** Fold every raw aircraft hour file older than `retentionDays` that hasn't
 *  already been folded into the permanent weekly archive. Call this BEFORE
 *  datacoreArchive's rollupOldDaysAsync deletes the same files each rollup
 *  tick — the two independently select the identical file set from the
 *  same cutoff, so calling this first is what makes the fold-before-delete
 *  guarantee hold; the processedFiles set makes a second call (before the
 *  delete actually happens) a safe no-op rather than a double-count.
 *  Best-effort background job — never throws, matching the rest of the
 *  archive pipeline's discipline. */
export async function preserveWeeklyBeforeRollup(base = archiveBaseDir(), nowMs = Date.now(), retentionDays = RAW_RETENTION_DAYS, spineFp?: string): Promise<{ filesFolded: number; ownersTouched: number }> {
  const dir = path.join(base, "aircraft");
  let names: string[] = [];
  try { names = fs.readdirSync(dir); } catch { return { filesFolded: 0, ownersTouched: 0 }; }
  const cutoff = nowMs - retentionDays * 86400_000;
  const archive = loadWeeklyArchive(base);
  const processed = new Set(archive.processedFiles);
  const toFold = names.filter((f) => {
    const m = HOUR_FILE_RE.exec(f);
    if (!m || processed.has(f)) return false;
    return Date.parse(m[1] + "T00:00:00Z") < cutoff;
  });
  if (!toFold.length) return { filesFolded: 0, ownersTouched: 0 };

  const spine = loadEntitySpine(spineFp);
  const acc = new Map<string, HexAcc>();
  await passAircraftFiles(toFold.map((f) => path.join(dir, f)), [(r) => foldAirborne(acc, r)]);

  const touched = new Set<string>();
  acc.forEach((a, hex) => {
    const resolved = resolveOwnerKey(a.calls, spine?.[hex]);
    if (!resolved) return;
    a.times.sort((x: number, y: number) => x - y);
    const delta: HexWeekly = {};
    foldSessions(a.times, delta); // by gaps alone, as every total already in this file
    addWeekly(archive.owners[resolved.key] || (archive.owners[resolved.key] = {}), delta);
    touched.add(resolved.key);
  });

  const pruneCutoff = nowMs - PROCESSED_PRUNE_DAYS * 86400_000;
  archive.processedFiles = archive.processedFiles.filter((f) => {
    const m = HOUR_FILE_RE.exec(f);
    return !!m && Date.parse(m[1] + "T00:00:00Z") >= pruneCutoff;
  }).concat(toFold);
  saveWeeklyArchive(base, archive);
  return { filesFolded: toFold.length, ownersTouched: touched.size };
}

// ── held series ─────────────────────────────────────────────────────────────
// Built and installed only by aircraftArchiveWarm.ts's background pass (every
// 6 h). 2026-12-09: fleetSeriesCached (scan-on-first-request, 6 h TTL) was
// removed with its last callers; the routes read peekFleetSeries().
let cache: { at: number; series: OwnerSeries[]; coverage: FleetCoverage | CoverageUnavailable } | null = null;

/** The owners the routes serve (single-airframe registrants excluded). */
export const servedOwners = (series: OwnerSeries[]): OwnerSeries[] => series.filter((s) => s.n_airframes >= 2);

/** The held series without ever starting a scan: null until a pass has
 *  installed one (2026-12-09: the fleet routes answer 503 warming instead of
 *  waiting 26 s for the archive). `coverage` is the archive-wide coverage
 *  index and its breaks (fleetCoverage.ts, 2026-12-18 (fl1)), computed once
 *  per install over every served owner, not only a page's top N. */
export function peekFleetSeries(): { series: OwnerSeries[]; as_of: string; coverage: FleetCoverage | CoverageUnavailable } | null {
  return cache ? { series: cache.series, as_of: new Date(cache.at).toISOString(), coverage: cache.coverage } : null;
}

/** Install a series built by the shared pass (aircraftArchiveWarm.ts). */
export function installFleetSeries(at: number, series: OwnerSeries[]): void {
  let coverage: FleetCoverage | CoverageUnavailable;
  try { coverage = fleetCoverage(servedOwners(series), at); } catch (e: unknown) { coverage = { unavailable: `coverage index failed: ${(e as Error)?.message}` }; }
  cache = { at, series, coverage };
}

export function _resetFleetCache() { cache = null; }
