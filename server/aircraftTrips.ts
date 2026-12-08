// Plane-tracking T2 (human directive 2026-08-08): per-plane TRIP history
// from our own archive. Splits a hex's archived fixes into flights and
// serves them honestly bounded: raw fixes survive RAW_RETENTION_DAYS (30),
// so trips reach back at most that far — the coverage note says so rather
// than implying a full history. Sessionization reconciles the two existing
// splitters (fleetUtilization.foldSessions' 45-min airborne gap;
// trackModel.trimToCurrentFlight's ground-dwell rule): a gap > 45 min
// between consecutive fixes OR a sustained on-ground dwell >= 15 min with
// airborne fixes on both sides starts a new trip.

import fs from "fs";
import path from "path";
import {
  streamJsonlLines, RAW_RETENTION_DAYS,
} from "./datacoreArchive";
import { registerHeapGauge } from "./heapDiag";
import { idleTtlMap } from "./idleTtl"; // memory audit 2026-11-03 A3

export const TRIP_GAP_SEC = 45 * 60;
export const TRIP_GROUND_DWELL_SEC = 15 * 60;
/** fixes below this count are position noise, not a trip worth listing */
export const TRIP_MIN_FIXES = 3;

export interface ArchivedFix {
  t: number; la: number; lo: number;
  al?: number | null; c?: string | null; g?: boolean;
}

export interface Trip {
  start_t: number;
  end_t: number;
  duration_s: number;
  fixes: number;
  from: { la: number; lo: number };
  to: { la: number; lo: number };
  max_alt_m: number | null;
  callsigns: string[];
  bbox: [number, number, number, number]; // [minLon, minLat, maxLon, maxLat]
  quality: TripQuality;      // QC-1 shape classification (2026-08-11)
  quality_basis: string;     // the honest one-line reason
  /** QC-2 (2026-08-11): airport verification — a COMPLETE flight takes off
   *  from a field and lands at one, at plausible field elevation. */
  is_flight: boolean;        // false = ground log (taxi/parked), not a flight
  verified: boolean;         // both endpoints airport+elevation confirmed
  from_airport?: { id: string; n: string; dist_km: number; el: number | null } | null;
  to_airport?: { id: string; n: string; dist_km: number; el: number | null } | null;
}

/** injectable airport resolver (server/airportsIndex.nearestAirport in prod) */
export type NearestAirportFn = (la: number, lo: number) =>
  ({ id: string; n: string; dist_km: number; el: number | null } | null);

/** baro-vs-field tolerance: pressure offsets + reference-point elevation
 *  spread on big fields */
export const QC_FIELD_ELEV_TOLERANCE_M = 350;

/** Pure: does an endpooint fix agree with a field? grounded always agrees;
 *  an altitude agrees when within tolerance of the published elevation;
 *  a field without published elevation can't disagree (null = unverifiable,
 *  not wrong). */
export function endpointAgreesWithField(
  f: ArchivedFix, ap: { el: number | null } | null,
): boolean {
  if (!ap) return false;
  if (f.g || f.al == null) return true;
  if (ap.el == null) return true;
  return Math.abs(f.al - ap.el) <= QC_FIELD_ELEV_TOLERANCE_M;
}

/** Pure: sorted fixes -> trips. Split on hard time gaps and on qualifying
 *  ground dwells (>= dwellSec continuously on-ground/no-altitude, with
 *  airborne fixes before AND after — a parked transponder is not a trip
 *  boundary generator by itself). */
export function splitTrips(
  fixes: ArchivedFix[],
  gapSec = TRIP_GAP_SEC,
  dwellSec = TRIP_GROUND_DWELL_SEC,
  minFixes = TRIP_MIN_FIXES,
  nearest?: NearestAirportFn,
): Trip[] {
  if (!fixes.length) return [];
  const segs: ArchivedFix[][] = [];
  let cur: ArchivedFix[] = [fixes[0]];
  const grounded = (f: ArchivedFix) => !!f.g || f.al == null;
  let dwellStart: number | null = grounded(fixes[0]) ? fixes[0].t : null;
  let sawAirborne = !grounded(fixes[0]);
  for (let i = 1; i < fixes.length; i++) {
    const f = fixes[i];
    const prev = fixes[i - 1];
    let boundary = f.t - prev.t > gapSec;
    if (!boundary && !grounded(f) && dwellStart != null && sawAirborne
        && prev.t - dwellStart >= dwellSec) {
      // airborne again after a sustained ground dwell inside an airborne
      // track: the dwell ends the previous trip; its last fix leads the new
      // one in as the takeoff point (trimToCurrentFlight convention)
      boundary = true;
    }
    if (boundary) {
      segs.push(cur);
      // hard time gap: clean start at f. dwell boundary: the dwell's last
      // fix leads the new trip in as its takeoff point
      cur = f.t - prev.t > gapSec ? [f] : [prev, f];
      sawAirborne = !grounded(f);
      dwellStart = grounded(f) ? f.t : null;
      continue;
    }
    if (grounded(f)) { if (dwellStart == null) dwellStart = f.t; }
    else { dwellStart = null; sawAirborne = true; }
    cur.push(f);
  }
  segs.push(cur);
  const trips: Trip[] = [];
  for (const s of segs) {
    if (s.length < minFixes) continue;
    let maxAlt: number | null = null;
    let minLon = Infinity, minLa = Infinity, maxLon = -Infinity, maxLa = -Infinity;
    const calls = new Set<string>();
    for (const f of s) {
      if (f.al != null && (maxAlt == null || f.al > maxAlt)) maxAlt = f.al;
      if (f.lo < minLon) minLon = f.lo;
      if (f.lo > maxLon) maxLon = f.lo;
      if (f.la < minLa) minLa = f.la;
      if (f.la > maxLa) maxLa = f.la;
      if (f.c) calls.add(f.c);
    }
    const qc = classifyTrip(s);
    // QC-2 airport verification: resolve both endpoints against the field
    // catalog. Only trips whose SHAPE already says the end is low/ground
    // can verify — an endpoint at cruise has no landing to confirm.
    const fromAp = nearest ? nearest(s[0].la, s[0].lo) : null;
    const toAp = nearest ? nearest(s[s.length - 1].la, s[s.length - 1].lo) : null;
    const isFlight = qc.quality !== "taxi_only";
    const verified = isFlight && qc.quality === "complete"
      && endpointAgreesWithField(s[0], fromAp)
      && endpointAgreesWithField(s[s.length - 1], toAp);
    trips.push({
      is_flight: isFlight,
      verified,
      from_airport: fromAp,
      to_airport: toAp,
      start_t: s[0].t,
      end_t: s[s.length - 1].t,
      duration_s: s[s.length - 1].t - s[0].t,
      fixes: s.length,
      from: { la: s[0].la, lo: s[0].lo },
      to: { la: s[s.length - 1].la, lo: s[s.length - 1].lo },
      max_alt_m: maxAlt,
      callsigns: Array.from(calls),
      bbox: [minLon, minLa, maxLon, maxLa],
      quality: qc.quality,
      quality_basis: qc.basis,
    });
  }
  return trips.sort((a, b) => b.start_t - a.start_t); // newest first
}

// ── PER-HOUR-FILE ID BLOOM (2026-10-01) ─────────────────────────────────────
// A cold trips scan streamed + gunzipped every retained hour file (113.8 s
// live, 2026-09-30). The first scan of a CLOSED hour file now also records
// which ids it holds in a small in-memory Bloom filter; later scans (any
// hex) skip files whose filter says "definitely absent". A Bloom filter has
// no false negatives, so results are identical — only the work shrinks.
// Keyed by name+size+mtime so a rewritten file is re-read, built only from a
// stream that completed cleanly, never for the still-growing current hour.
const BLOOM_BITS = 1 << 18; // 32 KB per file
const BLOOM_MAX_FILES = 2000; // ~64 MB hard cap; oldest evicted first
// memory audit 2026-11-03 A3: with RAW_RETENTION_DAYS=30 (~720 hour files per
// kind) this cache sits AT its 64 MB cap and every filter is touched by every
// trips scan, so the whole set goes idle together once nobody asks for trips
// — filters unused for VOLTRADE_IDLE_TTL_MIN are dropped (idleTtl.ts) and
// rebuilt by the next scan exactly as after a deploy (closed hours only, built
// from a stream that completed cleanly — the rebuild path below is the only
// build path there is). FIFO cap eviction unchanged.
//
// PERSISTED FILTERS (2026-12-08, owner report "speed is an issue", the card's
// "loading trip history ... can take a minute"): the in-memory filters died
// on every deploy and after every 12-min idle drop, so the next card paid the
// whole cold scan again (113.8 s live 2026-09-30; warm 0.37 s live today).
// Each filter is now also written once to a sidecar file beside the archive
// (`<archiveBase>_index/<kind>/<hour file>.bloom`, 32 KB + a 24-byte header
// holding the hour file's size and mtime). A scan that misses the memory
// cache loads the sidecar before it would stream the hour file; a sidecar
// whose size/mtime no longer match its hour file is ignored and rebuilt.
// Bounded (Law IV): at most one sidecar per hour file still on disk; sidecars
// of hour files that retention or offload removed are deleted by the scan.
const bloomCache = idleTtlMap<string, Uint8Array>("aircraftTrips.bloomCache");
// memory audit 2026-11-03 A0: bytes = files × 32 KB filter (arithmetic, no walk)
registerHeapGauge("aircraftTrips.bloomCache", () => ({ entries: bloomCache.size, bytes: bloomCache.size * (BLOOM_BITS >> 3), cap: BLOOM_MAX_FILES }));

function bloomHashes(id: string): [number, number, number] {
  let h1 = 0x811c9dc5, h2 = 0x01000193;
  for (let i = 0; i < id.length; i++) {
    const c = id.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = (Math.imul(h2, 31) + c) >>> 0;
  }
  h2 |= 1;
  const m = BLOOM_BITS - 1;
  return [h1 & m, (h1 + h2) & m, (h1 + 2 * h2) & m];
}
export function bloomAdd(b: Uint8Array, id: string): void {
  for (const k of bloomHashes(id)) b[k >> 3] |= 1 << (k & 7);
}
export function bloomMayHave(b: Uint8Array, id: string): boolean {
  for (const k of bloomHashes(id)) if (!(b[k >> 3] & (1 << (k & 7)))) return false;
  return true;
}
export function bloomCacheSize(): number { return bloomCache.size; }
export function _resetBloomCache(): void { bloomCache.clear(); }
const ID_RE = /"i":"([^"]+)"/;

// ── persisted filters (2026-12-08) ──
const SIDECAR_MAGIC = 0x31425456; // "VTB1" little-endian
const SIDECAR_HEADER = 24; // magic u32 | bits u32 | size f64 | mtime f64
const SIDECAR_EXT = ".bloom";
/** where a kind's sidecar filters live: beside the archive, never inside it
 *  (archiveStats and the offload walk the archive's own kind dirs) */
export function bloomIndexDir(baseDir: string, kind: string): string {
  return path.join(`${baseDir}_index`, kind);
}
/** Pure: a filter + the hour file's size/mtime -> the sidecar bytes. */
export function encodeBloomSidecar(size: number, mtimeMs: number, bits: Uint8Array): Buffer {
  const buf = Buffer.alloc(SIDECAR_HEADER + bits.length);
  buf.writeUInt32LE(SIDECAR_MAGIC, 0);
  buf.writeUInt32LE(BLOOM_BITS, 4);
  buf.writeDoubleLE(size, 8);
  buf.writeDoubleLE(mtimeMs, 16);
  buf.set(bits, SIDECAR_HEADER);
  return buf;
}
/** Pure: the filter, only when the sidecar is whole and was built from THIS
 *  version of the hour file (same size and mtime); null otherwise. */
export function decodeBloomSidecar(buf: Buffer, size: number, mtimeMs: number): Uint8Array | null {
  if (buf.length !== SIDECAR_HEADER + (BLOOM_BITS >> 3)) return null;
  if (buf.readUInt32LE(0) !== SIDECAR_MAGIC || buf.readUInt32LE(4) !== BLOOM_BITS) return null;
  if (buf.readDoubleLE(8) !== size || buf.readDoubleLE(16) !== mtimeMs) return null;
  return new Uint8Array(buf.subarray(SIDECAR_HEADER)); // a copy: the read buffer is not kept
}
async function loadBloomSidecar(dir: string, file: string, size: number, mtimeMs: number): Promise<Uint8Array | null> {
  try { return decodeBloomSidecar(await fs.promises.readFile(path.join(dir, file + SIDECAR_EXT)), size, mtimeMs); } catch { return null; }
}
async function saveBloomSidecar(dir: string, file: string, size: number, mtimeMs: number, bits: Uint8Array): Promise<boolean> {
  const fp = path.join(dir, file + SIDECAR_EXT);
  const tmp = `${fp}.${process.pid}.tmp`;
  try {
    await fs.promises.mkdir(dir, { recursive: true });
    await fs.promises.writeFile(tmp, encodeBloomSidecar(size, mtimeMs, bits));
    await fs.promises.rename(tmp, fp); // a reader never sees half a filter
    return true;
  } catch (e: unknown) {
    // the filter still serves from memory; the next cold scan rebuilds it
    console.warn(`[trips] could not persist the id filter for ${file}: ${e instanceof Error ? e.message : String(e)}`);
    await fs.promises.rm(tmp, { force: true }).catch(() => undefined);
    return false;
  }
}
/** Delete sidecars (and stray temp files) whose hour file is gone. Returns how many. */
const PRUNE_EVERY_MS = 10 * 60_000;
const lastPrune = new Map<string, number>(); // index dir -> last prune (ms); bounded at 16
export function _resetBloomPrune(): void { lastPrune.clear(); }
export async function pruneBloomSidecars(baseDir: string, kind: string, hourFiles: ReadonlySet<string>): Promise<number> {
  const dir = bloomIndexDir(baseDir, kind);
  let names: string[] = [];
  try { names = await fs.promises.readdir(dir); } catch { return 0; }
  let n = 0, failed = 0;
  for (const name of names) {
    const keep = name.endsWith(SIDECAR_EXT) && hourFiles.has(name.slice(0, -SIDECAR_EXT.length));
    if (keep) continue;
    try { await fs.promises.unlink(path.join(dir, name)); n++; } catch { failed++; }
  }
  if (failed) console.warn(`[trips] ${failed} orphaned id-filter sidecar(s) in ${dir} could not be deleted; the next prune retries`);
  return n;
}

/** What one archive scan touched (aircraftTrackData.ts reports it). */
export interface ArchiveScanStats {
  /** hour files inside the requested window */
  files_in_window: number;
  /** of those, skipped because their id filter says none of the ids is there */
  files_skipped_by_filter: number;
  /** streamed to the end */
  files_read: number;
  /** stream bailed partway (corrupt/truncated/vanished): rows may be missing */
  files_failed: number;
  /** id filters this scan loaded from their sidecar files instead of streaming the hour file */
  filters_from_disk: number;
}

/** ONE streamed pass over a kind's local hour files for one OR MORE ids
 *  (2026-11-16: the fleet endpoint asks for up to 10 tails — one pass, not
 *  ten). `onRow` gets every parsed line whose `i` is one of `ids`, in file
 *  order, with the file's name — NOT time-filtered (the window only picks
 *  which hour files are read), because a reader that decodes the v4 `x`
 *  block needs each file's earlier lines too. Shares the per-file id filter
 *  with fullTrackAsync (which is this function with one id). */
export async function scanArchiveRows(
  kind: "aircraft" | "vessels" | "trains", ids: readonly string[], baseDir: string,
  opts: { fromSec?: number; toSec?: number },
  onRow: (row: Record<string, unknown>, file: string) => void,
): Promise<ArchiveScanStats> {
  const stats: ArchiveScanStats = { files_in_window: 0, files_skipped_by_filter: 0, files_read: 0, files_failed: 0, filters_from_disk: 0 };
  const dir = path.join(baseDir, kind);
  if (!ids.length || !fs.existsSync(dir)) return stats;
  let files: string[] = [];
  try { files = fs.readdirSync(dir).sort(); } catch { return stats; }
  const one = ids.length === 1 ? ids[0] : null;
  const idSet = new Set(ids);
  const idxDir = bloomIndexDir(baseDir, kind);
  const remember = (key: string, b: Uint8Array) => {
    if (bloomCache.size >= BLOOM_MAX_FILES) {
      const first = bloomCache.keys().next().value;
      if (first !== undefined) bloomCache.delete(first);
    }
    bloomCache.set(key, b);
  };
  for (const f of files) {
    if (!/^\d{4}-\d{2}-\d{2}-\d{2}\.jsonl(\.gz)?$/.test(f)) continue;
    // hour-file prefilter by the requested window (file hour in UTC)
    if (opts.fromSec || opts.toSec) {
      const hourMs = Date.parse(f.slice(0, 13).replace(/-(\d{2})$/, "T$1:00:00Z"));
      if (Number.isFinite(hourMs)) {
        const h0 = hourMs / 1000, h1 = h0 + 3600;
        if (opts.toSec && h0 > opts.toSec) continue;
        if (opts.fromSec && h1 < opts.fromSec) continue;
      }
    }
    stats.files_in_window++;
    const fp = path.join(dir, f);
    let key = "";
    let bloom: Uint8Array | undefined;
    let building: Uint8Array | null = null;
    let size = 0, mtime = 0;
    try {
      const st = fs.statSync(fp);
      size = st.size; mtime = Math.floor(st.mtimeMs);
      key = `${kind}/${f}:${size}:${mtime}`;
      bloom = bloomCache.get(key);
      if (!bloom) {
        const hourMs = Date.parse(f.slice(0, 13).replace(/-(\d{2})$/, "T$1:00:00Z"));
        // closed hours only: the current/previous hour may still be written
        if (Number.isFinite(hourMs) && hourMs + 2 * 3600_000 <= Date.now()) building = new Uint8Array(BLOOM_BITS >> 3);
      }
    } catch { continue; }
    if (!bloom && building) {
      // 2026-12-08: the filter a previous process (or the idle drop) lost, from disk
      const fromDisk = await loadBloomSidecar(idxDir, f, size, mtime);
      if (fromDisk) { bloom = fromDisk; building = null; stats.filters_from_disk++; remember(key, fromDisk); }
    }
    if (bloom) {
      const b = bloom;
      if (!ids.some((id) => bloomMayHave(b, id))) { stats.files_skipped_by_filter++; continue; }
    }
    const ok = await streamJsonlLines(fp, f.endsWith(".gz"), (line) => {
      let lineId: string | null = null;
      if (building || !one) { const m = ID_RE.exec(line); if (m) lineId = m[1]; }
      if (building && lineId) bloomAdd(building, lineId);
      // substring prefilter (one id) or the line's own id (several), then verify
      if (one ? !line.includes(one) : !(lineId && idSet.has(lineId))) return;
      try {
        const r = JSON.parse(line) as Record<string, unknown>;
        if (typeof r.i !== "string" || !idSet.has(r.i)) return;
        onRow(r, f);
      } catch {}
    });
    if (ok) stats.files_read++; else stats.files_failed++;
    if (building && ok) {
      remember(key, building);
      await saveBloomSidecar(idxDir, f, size, mtime, building);
    }
  }
  // sidecars of hour files retention/offload removed: at most every 10 min per kind dir
  const pk = idxDir;
  const nowMs = Date.now();
  if (nowMs - (lastPrune.get(pk) ?? 0) >= PRUNE_EVERY_MS) {
    lastPrune.set(pk, nowMs);
    if (lastPrune.size > 16) lastPrune.delete(lastPrune.keys().next().value as string);
    await pruneBloomSidecars(baseDir, kind, new Set(files));
  }
  return stats;
}

/** Stream a hex's fixes across the WHOLE raw window (all retained days,
 *  not recentTrackAsync's 48h), optionally time-bounded. Keeps callsign,
 *  altitude and ground flag — the trip splitter needs them. */
export async function fullTrackAsync(
  kind: "aircraft" | "vessels" | "trains", id: string, baseDir: string,
  opts: { fromSec?: number; toSec?: number; maxPoints?: number } = {},
): Promise<ArchivedFix[]> {
  const pts: ArchivedFix[] = [];
  await scanArchiveRows(kind, [id], baseDir, opts, (row) => {
    const r = row as { t: number; la: number; lo: number; al?: number | null; c?: string | null; g?: unknown };
    if (opts.fromSec && r.t < opts.fromSec) return;
    if (opts.toSec && r.t > opts.toSec) return;
    pts.push({ t: r.t, la: r.la, lo: r.lo, al: r.al ?? null, c: r.c ?? null, g: !!r.g });
  });
  pts.sort((a, b) => a.t - b.t);
  // t-dedupe (backfill 2026-08-08): the 30s poller and the day-trace
  // backfill both write this hex — a same-second duplicate is the same
  // physical fix; keep the one with altitude when they differ.
  const dedup: ArchivedFix[] = [];
  for (const p of pts) {
    const last = dedup[dedup.length - 1];
    if (last && last.t === p.t) {
      if (last.al == null && p.al != null) dedup[dedup.length - 1] = p;
      continue;
    }
    dedup.push(p);
  }
  const cap = opts.maxPoints ?? 20_000;
  return dedup.length > cap ? dedup.slice(-cap) : dedup;
}

// ── TRIP QUALITY (human directive 2026-08-11: "for it to be one log it
// need a take off airport and a landing one... planes might turn on adsb
// and just taxi around thats not a flight or they might crash we need a
// way to identify these anomaly") ──────────────────────────────────────────
// QC-1 classifies from the track's OWN shape — no external data needed:
// a real flight starts low/ground, climbs, and returns low/ground; a track
// that begins or ends AT ALTITUDE is coverage that started late or a
// signal lost airborne. HONESTY RULE: "signal_lost_airborne" is exactly
// that — receiver coverage ends far more often than aircraft do; this
// module never claims a crash. QC-2 (filed) adds OurAirports (~80k fields
// with elevations, public domain) to name the endpoints and verify field
// elevation.
export type TripQuality =
  | "complete"              // low/ground at both ends with real altitude between
  | "taxi_only"             // never meaningfully above its own low point
  | "partial_start"         // first seen already at altitude (coverage began mid-flight)
  | "signal_lost_airborne"  // last seen at altitude — coverage loss OR anomaly, unresolvable from here
  | "partial_both";         // airborne at both ends (a pass through our coverage)

/** meters above the trip's own minimum that counts as "really airborne" */
export const QC_AIRBORNE_ABOVE_MIN_M = 300;
/** no airport on Earth sits above ~4,400m MSL (La Paz, Daocheng); a trip
 *  whose LOWEST fix is higher than this never came near any possible
 *  ground — its "low point" is cruise, not a landing (test-caught: a
 *  cruise-only pass classified its own minimum as ground) */
export const QC_GROUND_PLAUSIBLE_MAX_M = 4600;

export function classifyTrip(fixes: ArchivedFix[]): { quality: TripQuality; basis: string } {
  const alts = fixes.map((f) => (f.g ? null : f.al)).filter((a): a is number => a != null);
  if (!alts.length) {
    return { quality: "taxi_only", basis: "no airborne altitude ever broadcast — ground movement only" };
  }
  const minAl = Math.min(...alts);
  const maxAl = Math.max(...alts);
  if (maxAl - minAl < QC_AIRBORNE_ABOVE_MIN_M && minAl <= QC_GROUND_PLAUSIBLE_MAX_M) {
    return { quality: "taxi_only", basis: `altitude never rose ${QC_AIRBORNE_ABOVE_MIN_M}m above the track's own low point` };
  }
  const groundPlausible = minAl <= QC_GROUND_PLAUSIBLE_MAX_M;
  const lowAt = (f: ArchivedFix) => !!f.g || f.al == null
    || (groundPlausible && f.al <= minAl + QC_AIRBORNE_ABOVE_MIN_M);
  const startLow = lowAt(fixes[0]);
  const endLow = lowAt(fixes[fixes.length - 1]);
  if (startLow && endLow) return { quality: "complete", basis: "low/ground at both ends with real altitude between" };
  if (!startLow && endLow) return { quality: "partial_start", basis: "first seen already at altitude — coverage began mid-flight" };
  if (startLow && !endLow) {
    return {
      quality: "signal_lost_airborne",
      basis: "last fix at altitude — receiver coverage ends far more often than aircraft do; logged as an anomaly, never asserted as one",
    };
  }
  return { quality: "partial_both", basis: "airborne at both ends — a pass through our coverage window" };
}

/** The honest coverage statement every trips response carries. */
export function tripsCoverage(): { raw_days: number; note: string } {
  return {
    raw_days: RAW_RETENTION_DAYS,
    note: `trips are built from raw archived fixes, retained ${RAW_RETENTION_DAYS} days ` +
      `(older history survives only as per-day coarse polylines without altitude); ` +
      `fix cadence is adaptively thinned 30s-5min, so durations are lower bounds`,
  };
}
