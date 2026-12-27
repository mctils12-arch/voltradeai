/**
 * replayGnss.ts — GPS integrity cells "as of time T" for the Time Machine
 * (World Replay program, Part B step 2, layer 1 of 4).
 *
 * WHAT IT ANSWERS: for one instant T and one view, how many airborne
 * aircraft in each grid cell were broadcasting a position with zero GPS
 * integrity containment (NIC 0) in the span before T, against how many
 * were broadcasting an integrity reading at all. That is the reading GPS
 * jamming leaves in ADS-B (gpsjam.org's method); it is reported as counts,
 * never as a verdict.
 *
 * WHERE THE DATA COMES FROM: the aircraft position archive's hour files
 * (datacoreArchive.ts writes `ni` = nic and `pt` = pos_type on every row
 * since 2026-08-11), local disk first, then the R2 cold tier for an hour
 * that has left the disk (the same ColdHourSource the window read uses).
 * Nothing is read from "now": an hour after T is never opened, an hour past
 * the replay retention is refused and reported as such, a missing hour is a
 * gap. The cells are what the archive held at T, or nothing.
 *
 * THE ROW RULES are gnssIntegrityQuery.ts's (the gate-2 root's own module):
 *   - only rows with a numeric `ni` count (silence is not a zero);
 *   - only broadcast-origin rows (originOfPosType "broadcast": the aircraft
 *     itself reported the figure; mlat/TIS-B rows carry a ground station's
 *     solution and are excluded, per the 2026-08-11 verification);
 *   - airborne only (an aircraft on the ground is below the jammer's line of
 *     sight; the verified signature is a ground-to-cruise gradient).
 *   Counts are returned as numerator and denominator together, per fix and
 *   per aircraft; the client computes any ratio.
 *
 * WHAT IT IS NOT: a jamming map with a predictive claim. The validated
 * signal (ladder gate 2) is the Baltic candidate-vs-control band test in
 * gnssIntegritySignal.ts; these cells are the RAW counts it is built from,
 * labeled RAW.
 *
 * COST (Law IV): one request reads at most two hour files (span <= 1 hour),
 * each parsed once into compact typed arrays and kept in a small LRU, so a
 * playhead moving through an hour re-filters memory instead of re-reading
 * disk. Answers are cached per (playhead bucket, span, cell size, view).
 * Cells are capped; the cap is reported.
 *
 * No trading imports: datacore territory (SPINOUT-READY DATA LAYER).
 */
import fs from "fs";
import path from "path";
import type { Express } from "express";
import { archiveBaseDir, originOfPosType, streamJsonlLines } from "./datacoreArchive";
import { getColdHourSource, hourName, type ColdHourSource } from "./aircraftWindow";
import { parseBbox, inBbox, type Bbox } from "./viewport";
import { bandForRow } from "./gnssIntegrityQuery";

// ── caps ─────────────────────────────────────────────────────────────────────
/** how far back from T a fix still counts as "at T" */
export const GNSS_SPAN_OPTIONS_SEC = [300, 900, 1800, 3600] as const;
export const GNSS_DEFAULT_SPAN_SEC = 900;
/** cells per answer; the busiest-by-NIC-0 cells are kept, the cut is reported */
export const GNSS_MAX_CELLS = 4000;
/** parsed hour files kept in memory (each a few hundred KB of typed arrays) */
export const GNSS_HOUR_CACHE_MAX = 6;
/** answers kept per process */
export const GNSS_ANSWER_CACHE_MAX = 64;
/** an answer whose hours are all closed may be reused this long */
export const GNSS_ANSWER_TTL_MS = 10 * 60_000;
/** …an answer touching the hour still being written, this long */
export const GNSS_OPEN_HOUR_TTL_MS = 30_000;
/** the playhead is bucketed to this before reading (cacheable, and finer is noise) */
export const GNSS_AT_BUCKET_SEC = 60;
/** integrity fields were first written on aircraft rows this day (Phase 2, v1.0.662) */
export const GNSS_FIELDS_SINCE_SEC = Date.UTC(2026, 7, 11) / 1000;
/** nothing is archived before this */
const MIN_AT_SEC = Date.UTC(2026, 0, 1) / 1000;
/** clock-skew allowance for an `at` a little past now */
const MAX_FUTURE_SEC = 60;

/** the cell edge for a zoom: coarse when the whole world is in view */
export function gnssCellDegForZoom(zoom: number): number {
  if (zoom < 3) return 2;
  if (zoom < 5) return 1;
  return 0.5;
}

// ── input ────────────────────────────────────────────────────────────────────
export interface GnssAtQuery {
  atSec: number;
  spanSec: number;
  bbox: Bbox;
  zoom: number;
  cellDeg: number;
}

export type GnssParse = { ok: true; query: GnssAtQuery } | { ok: false; error: string };

/** `at` as unix seconds or an ISO time (the replay manifest's `{at}` is ISO). */
function parseAt(v: unknown): number | null {
  if (typeof v !== "string" || !v.trim()) return null;
  const s = v.trim();
  if (/^\d{9,11}$/.test(s)) return Number(s);
  if (!/^\d{4}-\d{2}-\d{2}T/.test(s)) return null;
  const ms = Date.parse(s);
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
}

export function parseGnssAtQuery(q: Record<string, unknown>, nowMs: number): GnssParse {
  const atRaw = parseAt(q.at);
  if (atRaw === null) return { ok: false, error: "at required (unix seconds or an ISO time)" };
  if (atRaw < MIN_AT_SEC) return { ok: false, error: "at is before the archive began" };
  if (atRaw > Math.floor(nowMs / 1000) + MAX_FUTURE_SEC) return { ok: false, error: "at is in the future" };
  const bbox = parseBbox(q.bbox);
  if (!bbox) return { ok: false, error: "bbox=w,s,e,n required (lon -180..180, lat -90..90, s < n)" };
  let zoom = 5;
  if (q.zoom !== undefined && q.zoom !== "") {
    const z = Number(q.zoom);
    if (!Number.isFinite(z) || z < 0 || z > 22) return { ok: false, error: "zoom must be a number 0..22" };
    zoom = z;
  }
  let spanSec: number = GNSS_DEFAULT_SPAN_SEC;
  if (q.span !== undefined && q.span !== "") {
    const s = Number(q.span);
    if (!(GNSS_SPAN_OPTIONS_SEC as readonly number[]).includes(s)) {
      return { ok: false, error: `span must be one of ${GNSS_SPAN_OPTIONS_SEC.join(", ")} seconds` };
    }
    spanSec = s;
  }
  const atSec = Math.floor(atRaw / GNSS_AT_BUCKET_SEC) * GNSS_AT_BUCKET_SEC;
  return { ok: true, query: { atSec, spanSec, bbox, zoom, cellDeg: gnssCellDegForZoom(zoom) } };
}

// ── one hour, parsed once ────────────────────────────────────────────────────
/** The qualifying fixes of one hour file as parallel typed arrays. */
export interface GnssHour {
  n: number;
  t: Int32Array;
  la: Float32Array;
  lo: Float32Array;
  /** 1 = NIC 0 */
  zero: Uint8Array;
  /** altitude band (gnssIntegrityQuery.bandForRow): see GNSS_BAND_CODE */
  band: Uint8Array;
  /** index into `ids` (distinct aircraft per cell) */
  ac: Uint32Array;
  /** the hour's airframe table (icao24 hex) */
  ids: string[];
  /** airborne broadcast fixes WITHOUT an integrity reading: never counted
   *  in a cell, only reported (silence is not a zero) */
  nt: Int32Array;
  nla: Float32Array;
  nlo: Float32Array;
}

export type HourState = "local" | "r2" | "missing" | "expired" | "future";

export interface MutableHour {
  t: number[]; la: number[]; lo: number[]; zero: number[]; ac: number[]; band: number[];
  nt: number[]; nla: number[]; nlo: number[]; ids: Map<string, number>;
}

/** The row rules (see the header). Exported for tests. */
export function takeGnssRow(h: MutableHour, r: Record<string, unknown>): void {
  if (typeof r.i !== "string" || typeof r.t !== "number" || !Number.isFinite(r.t)) return;
  if (typeof r.la !== "number" || typeof r.lo !== "number" || !Number.isFinite(r.la) || !Number.isFinite(r.lo)) return;
  if (r.g === true) return;
  if (originOfPosType(typeof r.pt === "string" ? r.pt : null) !== "broadcast") return;
  if (typeof r.ni !== "number") { h.nt.push(r.t); h.nla.push(r.la); h.nlo.push(r.lo); return; }
  let id = h.ids.get(r.i);
  if (id === undefined) { id = h.ids.size; h.ids.set(r.i, id); }
  h.t.push(r.t); h.la.push(r.la); h.lo.push(r.lo); h.zero.push(r.ni === 0 ? 1 : 0); h.ac.push(id);
  h.band.push(GNSS_BAND_CODE[bandForRow({ al: typeof r.al === "number" ? r.al : undefined })]);
}

/** The altitude bands the cloud splits by, as stored per fix. The edges are
 *  gnssIntegrityQuery's (low < 3,048 m, mid < 7,620 m, cruise above): the
 *  gate-2 root's own split, so the cloud and the validated test agree. A fix
 *  with no altitude is "unknown" and never drawn in a band. */
export const GNSS_BAND_CODE = { low: 0, mid: 1, cruise: 2, unknown: 3, ground: 3 } as const;
export const GNSS_BAND_NAMES = ["low", "mid", "cruise"] as const;

export function emptyMutableHour(): MutableHour {
  return { t: [], la: [], lo: [], zero: [], ac: [], band: [], nt: [], nla: [], nlo: [], ids: new Map() };
}

export function freezeHour(h: MutableHour): GnssHour {
  return {
    n: h.t.length, t: Int32Array.from(h.t), la: Float32Array.from(h.la), lo: Float32Array.from(h.lo),
    zero: Uint8Array.from(h.zero), ac: Uint32Array.from(h.ac), band: Uint8Array.from(h.band), ids: Array.from(h.ids.keys()),
    nt: Int32Array.from(h.nt), nla: Float32Array.from(h.nla), nlo: Float32Array.from(h.nlo),
  };
}

async function parseHourFile(fp: string, gz: boolean): Promise<GnssHour | null> {
  const h = emptyMutableHour();
  const ok = await streamJsonlLines(fp, gz, (line) => {
    let r: unknown;
    try { r = JSON.parse(line); } catch { return; }
    if (r && typeof r === "object") takeGnssRow(h, r as Record<string, unknown>);
  });
  return ok ? freezeHour(h) : null;
}

const hourCache = new Map<string, GnssHour>(); // key base|hourSec, LRU by insertion order
const answerCache = new Map<string, { at: number; ttl: number; body: GnssAtAnswer }>();
/** tests */
export function _clearGnssCaches(): void { hourCache.clear(); answerCache.clear(); }

export interface HourDeps {
  baseDir: string;
  nowSec: number;
  cold: ColdHourSource | null;
  signal?: AbortSignal;
}

/** Where an hour lives and, if it can be read, its parsed fixes. */
export async function loadGnssHour(hourSec: number, deps: HourDeps): Promise<{ state: HourState; hour: GnssHour | null }> {
  if (hourSec > deps.nowSec) return { state: "future", hour: null };
  const key = `${deps.baseDir}|${hourSec}`;
  const dir = path.join(deps.baseDir, "aircraft");
  const nm = hourName(hourSec);
  const plain = path.join(dir, `${nm}.jsonl`);
  const gzp = path.join(dir, `${nm}.jsonl.gz`);
  // the hour still being written is never cached: it grows until it closes
  const open = hourSec + 3600 > deps.nowSec;
  let state: HourState;
  let file: { fp: string; gz: boolean } | null = null;
  if (fs.existsSync(plain)) { state = "local"; file = { fp: plain, gz: false }; }
  else if (fs.existsSync(gzp)) { state = "local"; file = { fp: gzp, gz: true }; }
  else {
    const where = deps.cold ? deps.cold.locate("aircraft", hourSec) : "absent";
    if (where === "expired") return { state: "expired", hour: null };
    if (where !== "available") return { state: "missing", hour: null };
    state = "r2";
  }
  const cached = !open ? hourCache.get(key) : undefined;
  if (cached) {
    hourCache.delete(key); hourCache.set(key, cached); // refresh LRU position
    return { state, hour: cached };
  }
  if (!file) {
    const got = await deps.cold!.fetch("aircraft", hourSec, deps.signal).catch(() => null);
    if (!got) return { state: "missing", hour: null };
    file = got;
  }
  const hour = await parseHourFile(file.fp, file.gz);
  if (!hour) return { state: "missing", hour: null };
  if (!open) {
    hourCache.set(key, hour);
    while (hourCache.size > GNSS_HOUR_CACHE_MAX) hourCache.delete(hourCache.keys().next().value as string);
  }
  return { state, hour };
}

// ── the answer ───────────────────────────────────────────────────────────────
/** [south, west, fixes, fixes_nic0, aircraft, aircraft_nic0] */
export type GnssCell = [number, number, number, number, number, number];
export const GNSS_CELL_FIELDS = ["south", "west", "fixes", "fixes_nic0", "aircraft", "aircraft_nic0"] as const;

export interface GnssAtAnswer {
  kind: "raw";
  layer: "gnss";
  at: number;
  span_sec: number;
  from: number;
  bbox: [number, number, number, number];
  zoom: number;
  cell_deg: number;
  cell_fields: typeof GNSS_CELL_FIELDS;
  cells: GnssCell[];
  cells_total: number;
  capped: boolean;
  /** qualifying fixes inside the view and span */
  fixes: number;
  /** airborne broadcast fixes in the view and span that carried no integrity reading */
  fixes_without_integrity: number;
  /** the newest fix counted, and how old it is at T (Law V) */
  newest_fix: number | null;
  age_sec: number | null;
  hours: Array<{ hour: number; state: HourState }>;
  /** ok = fixes counted; none = hours held but nothing qualifying in view;
   *  missing / expired = the archive holds nothing for T */
  status: "ok" | "none" | "missing" | "expired";
  note: string;
  basis: string;
  generated_at: string;
}

export const GNSS_BASIS =
  "Counts of airborne aircraft broadcasting ADS-B positions with zero GPS integrity containment (NIC 0) against all " +
  "airborne aircraft broadcasting an integrity reading, per grid cell, in the span before the playhead, from our own " +
  "aircraft archive. Multilateration and TIS-B positions are excluded (a ground station computed them). RAW counts, not " +
  "a jamming verdict: low counts, receiver gaps and individual avionics also produce NIC 0. The validated signal is the " +
  "Baltic candidate-vs-control test on the GNSS integrity page.";

export interface GnssDeps {
  baseDir?: string;
  nowMs?: number;
  /** undefined = the boot-registered R2 source; null = local only */
  coldSource?: ColdHourSource | null;
  signal?: AbortSignal;
}

/** The archive hours a span touches, each located and (when held) parsed. */
async function readSpanHours(
  q: GnssAtQuery, base: string, nowSec: number, cold: ColdHourSource | null, signal?: AbortSignal,
): Promise<{ hours: Array<{ hour: number; state: HourState }>; reads: GnssHour[]; lastHour: number }> {
  const from = q.atSec - q.spanSec;
  const firstHour = Math.floor((from + 1) / 3600) * 3600;
  const lastHour = Math.floor(q.atSec / 3600) * 3600;
  const hours: Array<{ hour: number; state: HourState }> = [];
  const reads: GnssHour[] = [];
  for (let h = firstHour; h <= lastHour; h += 3600) {
    const got = await loadGnssHour(h, { baseDir: base, nowSec, cold, signal });
    hours.push({ hour: h, state: got.state });
    if (got.hour) reads.push(got.hour);
  }
  return { hours, reads, lastHour };
}

export async function buildGnssAt(q: GnssAtQuery, deps: GnssDeps = {}): Promise<GnssAtAnswer> {
  const nowMs = deps.nowMs ?? Date.now();
  const nowSec = Math.floor(nowMs / 1000);
  const base = deps.baseDir ?? archiveBaseDir();
  const cold = deps.coldSource === undefined ? getColdHourSource() : deps.coldSource;
  const bboxArr: [number, number, number, number] = [q.bbox.minLon, q.bbox.minLat, q.bbox.maxLon, q.bbox.maxLat];
  const ckey = `${base}|${q.atSec}|${q.spanSec}|${q.cellDeg}|${bboxArr.join(",")}`;
  const hit = answerCache.get(ckey);
  if (hit && nowMs - hit.at < hit.ttl) return hit.body;

  const from = q.atSec - q.spanSec;
  const { hours, reads, lastHour } = await readSpanHours(q, base, nowSec, cold, deps.signal);

  const cd = q.cellDeg;
  const cells = new Map<string, { s: number; w: number; f: number; fz: number; ac: Set<string>; acz: Set<string> }>();
  let fixes = 0;
  let withoutIntegrity = 0;
  let newest: number | null = null;
  for (const h of reads) {
    for (let k = 0; k < h.nt.length; k++) {
      const t = h.nt[k];
      if (t > from && t <= q.atSec && inBbox(h.nlo[k], h.nla[k], q.bbox)) withoutIntegrity++;
    }
    for (let k = 0; k < h.n; k++) {
      const t = h.t[k];
      if (t <= from || t > q.atSec) continue;
      const la = h.la[k], lo = h.lo[k];
      if (!inBbox(lo, la, q.bbox)) continue;
      const s = Math.floor(la / cd) * cd;
      const w = Math.floor(lo / cd) * cd;
      const key = `${s}|${w}`;
      let c = cells.get(key);
      if (!c) { c = { s, w, f: 0, fz: 0, ac: new Set(), acz: new Set() }; cells.set(key, c); }
      const id = h.ids[h.ac[k]]; // the icao24 hex: one aircraft across two hours is one aircraft
      c.f++;
      c.ac.add(id);
      if (h.zero[k]) { c.fz++; c.acz.add(id); }
      fixes++;
      if (newest === null || t > newest) newest = t;
    }
  }
  const all: GnssCell[] = Array.from(cells.values()).map((c) => [
    +c.s.toFixed(4), +c.w.toFixed(4), c.f, c.fz, c.ac.size, c.acz.size,
  ]);
  all.sort((a, b) => b[5] - a[5] || b[4] - a[4] || a[0] - b[0] || a[1] - b[1]);
  const capped = all.length > GNSS_MAX_CELLS;
  const out = capped ? all.slice(0, GNSS_MAX_CELLS) : all;

  const held = hours.filter((h) => h.state === "local" || h.state === "r2").length;
  const past = hours.filter((h) => h.state !== "future").length;
  let status: GnssAtAnswer["status"];
  const notes: string[] = [];
  if (held === 0) {
    status = hours.some((h) => h.state === "expired") ? "expired" : "missing";
    notes.push(status === "expired"
      ? "this time is older than the aircraft archive's replay retention, so there is nothing to show"
      : "the aircraft archive recorded nothing for this time");
  } else {
    status = fixes > 0 ? "ok" : "none";
    if (held < past) notes.push(`${past - held} of the ${past} archive hours this span touches hold nothing; counts cover the rest`);
    if (fixes === 0) notes.push("no airborne aircraft broadcast an integrity reading in this view in the span before this time");
  }
  if (q.atSec - q.spanSec < GNSS_FIELDS_SINCE_SEC) notes.push("integrity fields are recorded on aircraft rows only since 2026-08-11");
  if (withoutIntegrity > 0) notes.push(`${withoutIntegrity} airborne broadcast fixes in this view and span carried no integrity reading and are not counted`);
  if (!cold) notes.push("the R2 cold tier is not wired on this server: hours held only there count as missing");
  if (capped) notes.push(`showing the ${GNSS_MAX_CELLS} cells with the most NIC 0 aircraft of ${all.length}`);

  const body: GnssAtAnswer = {
    kind: "raw", layer: "gnss", at: q.atSec, span_sec: q.spanSec, from,
    bbox: bboxArr, zoom: q.zoom, cell_deg: cd, cell_fields: GNSS_CELL_FIELDS,
    cells: out, cells_total: all.length, capped, fixes, fixes_without_integrity: withoutIntegrity,
    newest_fix: newest, age_sec: newest === null ? null : q.atSec - newest,
    hours, status, note: notes.join("; "), basis: GNSS_BASIS,
    generated_at: new Date(nowMs).toISOString(),
  };
  const touchesOpenHour = lastHour + 3600 > nowSec;
  if (!deps.signal?.aborted) {
    answerCache.set(ckey, { at: nowMs, ttl: touchesOpenHour ? GNSS_OPEN_HOUR_TTL_MS : GNSS_ANSWER_TTL_MS, body });
    while (answerCache.size > GNSS_ANSWER_CACHE_MAX) answerCache.delete(answerCache.keys().next().value as string);
  }
  return body;
}

export async function gnssAtAnswer(
  rawQuery: Record<string, unknown>, deps: GnssDeps = {},
): Promise<{ status: 200; body: GnssAtAnswer } | { status: 400; body: { error: string } }> {
  const parsed = parseGnssAtQuery(rawQuery, deps.nowMs ?? Date.now());
  if (!parsed.ok) return { status: 400, body: { error: parsed.error } };
  return { status: 200, body: await buildGnssAt(parsed.query, deps) };
}

// ── the altitude-banded cloud (Map Master Prompt Part 19.3) ─────────────────
// The same fixes, the same row rules, split by altitude band so the client
// can stack each cell's share as a slab at the band's real height. One row per
// (cell, band) that held at least one qualifying fix. Fixes without an
// altitude are counted and reported, never placed in a band.

/** [south, west, band (0 low, 1 mid, 2 cruise), fixes, fixes_nic0, aircraft, aircraft_nic0] */
export type GnssBandCell = [number, number, number, number, number, number, number];
export const GNSS_BAND_CELL_FIELDS = ["south", "west", "band", "fixes", "fixes_nic0", "aircraft", "aircraft_nic0"] as const;
/** slabs per answer (Law IV): the busiest-by-NIC-0 are kept, the cut is reported */
export const GNSS_CLOUD_MAX_SLABS = 3000;
/** the band edges in metres, as drawn: low 0-3,048, mid 3,048-7,620,
 *  cruise 7,620 to the top of the flight levels (FL450) */
export const GNSS_BAND_EDGES_M: ReadonlyArray<readonly [number, number]> = [[0, 3048], [3048, 7620], [7620, 13700]];

export interface GnssBandsAnswer extends Omit<GnssAtAnswer, "layer" | "cell_fields" | "cells"> {
  layer: "gnss_cloud";
  cell_fields: typeof GNSS_BAND_CELL_FIELDS;
  cells: GnssBandCell[];
  bands: typeof GNSS_BAND_NAMES;
  band_edges_m: typeof GNSS_BAND_EDGES_M;
  /** qualifying fixes with no altitude: counted in `fixes`, in no band */
  fixes_without_altitude: number;
}

const bandAnswerCache = new Map<string, { at: number; ttl: number; body: GnssBandsAnswer }>();
/** tests */
export function _clearGnssBandCache(): void { bandAnswerCache.clear(); }

export async function buildGnssBandsAt(q: GnssAtQuery, deps: GnssDeps = {}): Promise<GnssBandsAnswer> {
  const nowMs = deps.nowMs ?? Date.now();
  const nowSec = Math.floor(nowMs / 1000);
  const base = deps.baseDir ?? archiveBaseDir();
  const cold = deps.coldSource === undefined ? getColdHourSource() : deps.coldSource;
  const bboxArr: [number, number, number, number] = [q.bbox.minLon, q.bbox.minLat, q.bbox.maxLon, q.bbox.maxLat];
  const ckey = `${base}|${q.atSec}|${q.spanSec}|${q.cellDeg}|${bboxArr.join(",")}`;
  const hit = bandAnswerCache.get(ckey);
  if (hit && nowMs - hit.at < hit.ttl) return hit.body;

  const from = q.atSec - q.spanSec;
  const { hours, reads, lastHour } = await readSpanHours(q, base, nowSec, cold, deps.signal);
  const cd = q.cellDeg;
  const cells = new Map<string, { s: number; w: number; b: number; f: number; fz: number; ac: Set<string>; acz: Set<string> }>();
  let fixes = 0;
  let noAlt = 0;
  let newest: number | null = null;
  for (const h of reads) {
    for (let k = 0; k < h.n; k++) {
      const t = h.t[k];
      if (t <= from || t > q.atSec) continue;
      const la = h.la[k], lo = h.lo[k];
      if (!inBbox(lo, la, q.bbox)) continue;
      fixes++;
      if (newest === null || t > newest) newest = t;
      const b = h.band[k];
      if (b > 2) { noAlt++; continue; }
      const s = Math.floor(la / cd) * cd;
      const w = Math.floor(lo / cd) * cd;
      const key = `${s}|${w}|${b}`;
      let c = cells.get(key);
      if (!c) { c = { s, w, b, f: 0, fz: 0, ac: new Set(), acz: new Set() }; cells.set(key, c); }
      const id = h.ids[h.ac[k]];
      c.f++;
      c.ac.add(id);
      if (h.zero[k]) { c.fz++; c.acz.add(id); }
    }
  }
  const all: GnssBandCell[] = Array.from(cells.values()).map((c) => [
    +c.s.toFixed(4), +c.w.toFixed(4), c.b, c.f, c.fz, c.ac.size, c.acz.size,
  ]);
  all.sort((a, b) => b[6] - a[6] || b[5] - a[5] || a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  const capped = all.length > GNSS_CLOUD_MAX_SLABS;
  const out = capped ? all.slice(0, GNSS_CLOUD_MAX_SLABS) : all;

  const held = hours.filter((h) => h.state === "local" || h.state === "r2").length;
  const past = hours.filter((h) => h.state !== "future").length;
  let status: GnssBandsAnswer["status"];
  const notes: string[] = [];
  if (held === 0) {
    status = hours.some((h) => h.state === "expired") ? "expired" : "missing";
    notes.push(status === "expired"
      ? "this time is older than the aircraft archive's replay retention, so there is nothing to show"
      : "the aircraft archive recorded nothing for this time");
  } else {
    status = fixes > 0 ? "ok" : "none";
    if (held < past) notes.push(`${past - held} of the ${past} archive hours this span touches hold nothing; counts cover the rest`);
    if (fixes === 0) notes.push("no airborne aircraft broadcast an integrity reading in this view in the span before this time");
  }
  if (q.atSec - q.spanSec < GNSS_FIELDS_SINCE_SEC) notes.push("integrity fields are recorded on aircraft rows only since 2026-08-11");
  if (noAlt > 0) notes.push(`${noAlt} fixes carried no altitude and are in no band`);
  if (!cold) notes.push("the R2 cold tier is not wired on this server: hours held only there count as missing");
  if (capped) notes.push(`showing the ${GNSS_CLOUD_MAX_SLABS} slabs with the most NIC 0 aircraft of ${all.length}`);

  const body: GnssBandsAnswer = {
    kind: "raw", layer: "gnss_cloud", at: q.atSec, span_sec: q.spanSec, from,
    bbox: bboxArr, zoom: q.zoom, cell_deg: cd, cell_fields: GNSS_BAND_CELL_FIELDS,
    cells: out, cells_total: all.length, capped, fixes, fixes_without_integrity: 0,
    fixes_without_altitude: noAlt, bands: GNSS_BAND_NAMES, band_edges_m: GNSS_BAND_EDGES_M,
    newest_fix: newest, age_sec: newest === null ? null : q.atSec - newest,
    hours, status, note: notes.join("; "), basis: GNSS_BASIS,
    generated_at: new Date(nowMs).toISOString(),
  };
  const touchesOpenHour = lastHour + 3600 > nowSec;
  if (!deps.signal?.aborted) {
    bandAnswerCache.set(ckey, { at: nowMs, ttl: touchesOpenHour ? GNSS_OPEN_HOUR_TTL_MS : GNSS_ANSWER_TTL_MS, body });
    while (bandAnswerCache.size > GNSS_ANSWER_CACHE_MAX) bandAnswerCache.delete(bandAnswerCache.keys().next().value as string);
  }
  return body;
}

/** `at` defaults to now: the live cloud is "the span before now". */
export async function gnssBandsAnswer(
  rawQuery: Record<string, unknown>, deps: GnssDeps = {},
): Promise<{ status: 200; body: GnssBandsAnswer } | { status: 400; body: { error: string } }> {
  const nowMs = deps.nowMs ?? Date.now();
  const q = { ...rawQuery };
  if (q.at === undefined || q.at === "") q.at = String(Math.floor(nowMs / 1000));
  const parsed = parseGnssAtQuery(q, nowMs);
  if (!parsed.ok) return { status: 400, body: { error: parsed.error } };
  return { status: 200, body: await buildGnssBandsAt(parsed.query, deps) };
}

/** Boot wiring (server/routes.ts calls this once). */
export function registerReplayGnssRoute(app: Express, deps: GnssDeps = {}): void {
  app.get("/api/data/replay/gnss", async (req, res) => {
    const ac = new AbortController();
    res.on("close", () => { if (!res.writableEnded) ac.abort(); });
    try {
      const out = await gnssAtAnswer(req.query as Record<string, unknown>, { ...deps, signal: ac.signal });
      if (ac.signal.aborted) return;
      res.set("Cache-Control", "no-store");
      res.status(out.status).json(out.body);
    } catch (e: unknown) {
      if (!res.headersSent) res.status(500).json({ error: e instanceof Error ? e.message : "gnss replay read failed" });
    }
  });
  // the altitude-banded GPS interference cloud (Part 19.3): same rows, split by band
  app.get("/api/data/gnss_cloud", async (req, res) => {
    const ac = new AbortController();
    res.on("close", () => { if (!res.writableEnded) ac.abort(); });
    try {
      const out = await gnssBandsAnswer(req.query as Record<string, unknown>, { ...deps, signal: ac.signal });
      if (ac.signal.aborted) return;
      res.set("Cache-Control", "no-store");
      res.status(out.status).json(out.body);
    } catch (e: unknown) {
      if (!res.headersSent) res.status(500).json({ error: e instanceof Error ? e.message : "gnss cloud read failed" });
    }
  });
}
