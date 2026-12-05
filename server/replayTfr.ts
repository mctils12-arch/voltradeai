/**
 * replayTfr.ts — US flight restrictions "as of time T" for the Time Machine
 * (World Replay program, Part B step 2, layer 2 of 4).
 *
 * WHAT IT ANSWERS: which restrictions the FAA's public list (tfr.faa.gov)
 * held at our last read at or before T, with the FAA's own outline and the
 * notice's own published period, from this server's record of that list
 * (server/faaTfrArchive.ts: one `listed` line when a notice appears, one
 * `left` line when it goes, read every 30 minutes, day files kept on the
 * volume since the record began 2026-11-22).
 *
 * HOW: replay the record's lines whose `seen` (our read) is at or before T,
 * oldest first: `listed` opens a notice, `detail` completes its outline,
 * `left` closes it. A line read after T is never applied, so nothing from
 * "now" reaches a past playhead. Before the record began there is nothing
 * (status before_record). A day with no file was not recorded (status
 * not_recorded). A stretch between two reads more than 45 minutes apart is a
 * gap in the record (status gap, nothing shown: the record cannot say what
 * changed inside it). Otherwise the state is our last read before T, which
 * is at most 30 minutes old while recording ran normally.
 *
 * BOUNDED (Law IV): the replay reads at most TFR_LOOKBACK_DAYS day files
 * before T. Closed days are parsed once and kept (each a few dozen lines).
 * When the record is older than the lookback, notices listed before the
 * lookback began and still listed now are added from the record's own
 * _open.json (named, outline not in the read) and the answer says it is
 * not complete. Restrictions are capped.
 *
 * RAW, as the FAA published it. Not for flight planning or any operational
 * use. No trading imports (SPINOUT-READY DATA LAYER).
 *
 * NOTE THE AXIS ORDER: the record stores each outline ring as [lat, lon]
 * (faaTfrList.ts mergedRing); this answer gives GeoJSON order [lon, lat].
 */
import fs from "fs";
import path from "path";
import type { Express } from "express";
import {
  faaTfrArchiveDir, faaTfrArchiveView, readFaaTfrArchiveState, readFaaTfrDayLines,
  FAA_TFR_ARCHIVE_STATE_MAX_BYTES,
} from "./faaTfrArchive";
import { parseBbox, type Bbox } from "./viewport";

// ── caps ─────────────────────────────────────────────────────────────────────
/** day files replayed before T (the FAA lists 50-70 notices; a few run for months) */
export const TFR_LOOKBACK_DAYS = 62;
/** restrictions per answer (the record's own reader caps events at 500) */
export const TFR_MAX_RESTRICTIONS = 300;
/** reads are every 30 minutes; a longer silence between two reads is a gap */
export const TFR_READ_INTERVAL_SEC = 1800;
export const TFR_GAP_SEC = 45 * 60;
/** parsed closed day files kept in memory */
export const TFR_DAY_CACHE_MAX = 80;
/** today's file is re-read at most this often */
export const TFR_OPEN_DAY_TTL_MS = 60_000;
/** days after T read only to find the read that closes a gap around T (never applied) */
export const TFR_GAP_LOOKAHEAD_DAYS = 7;
/** the playhead is bucketed to the minute */
export const TFR_AT_BUCKET_SEC = 60;
const DAY_SEC = 86_400;
const MIN_AT_SEC = Date.UTC(2026, 0, 1) / 1000;
const MAX_FUTURE_SEC = 60;

// ── input ────────────────────────────────────────────────────────────────────
export interface TfrAtQuery { atSec: number; bbox: Bbox }
export type TfrParse = { ok: true; query: TfrAtQuery } | { ok: false; error: string };

function parseAt(v: unknown): number | null {
  if (typeof v !== "string" || !v.trim()) return null;
  const s = v.trim();
  if (/^\d{9,11}$/.test(s)) return Number(s);
  if (!/^\d{4}-\d{2}-\d{2}T/.test(s)) return null;
  const ms = Date.parse(s);
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
}

export function parseTfrAtQuery(q: Record<string, unknown>, nowMs: number): TfrParse {
  const at = parseAt(q.at);
  if (at === null) return { ok: false, error: "at required (unix seconds or an ISO time)" };
  if (at < MIN_AT_SEC) return { ok: false, error: "at is before the archive began" };
  if (at > Math.floor(nowMs / 1000) + MAX_FUTURE_SEC) return { ok: false, error: "at is in the future" };
  const bbox = parseBbox(q.bbox);
  if (!bbox) return { ok: false, error: "bbox=w,s,e,n required (lon -180..180, lat -90..90, s < n)" };
  return { ok: true, query: { atSec: Math.floor(at / TFR_AT_BUCKET_SEC) * TFR_AT_BUCKET_SEC, bbox } };
}

// ── one day file, parsed once ────────────────────────────────────────────────
type ListFields = { type: string | null; facility: string | null; state: string | null; description: string | null };
interface RowLite {
  start: number | null; end: number | null;
  /** the rule the FAA's detail file names ("91.137(a)(2)", "99.7"); null = none named */
  rule: string | null;
  /** [lat, lon] rings as recorded */
  rings: Array<Array<[number, number]>> | null;
}
export type TfrLine =
  | { kind: "listed"; seen: number; prev: number | null; backfill: boolean; notice: string; list: ListFields; row: RowLite | null }
  | { kind: "detail"; seen: number; notice: string; row: RowLite }
  | { kind: "left"; seen: number; prev: number | null; notice: string }
  | { kind: "run"; seen: number };

const NOTICE_RE = /^\d\/\d{4}$/;
const sec = (v: unknown): number | null => {
  if (typeof v !== "string") return null;
  const ms = Date.parse(v);
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
};
const str = (v: unknown): string | null => (typeof v === "string" && v ? v.slice(0, 200) : null);
const fin = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

function rowLite(v: unknown): RowLite | null {
  if (!v || typeof v !== "object") return null;
  const r = v as { start?: unknown; end?: unknown; geometry?: { rings?: unknown } | null; faa?: { rule?: unknown } | null };
  let rings: RowLite["rings"] = null;
  const g = r.geometry?.rings;
  if (Array.isArray(g)) {
    const ok = g.filter((ring): ring is Array<[number, number]> => Array.isArray(ring) && ring.length >= 4 &&
      ring.every((p) => Array.isArray(p) && p.length === 2 && fin(p[0]) && fin(p[1]) && Math.abs(p[0]) <= 90 && Math.abs(p[1]) <= 180));
    rings = ok.length ? ok : null;
  }
  return {
    start: fin(r.start) ? Math.floor(r.start / 1000) : null, end: fin(r.end) ? Math.floor(r.end / 1000) : null,
    rule: str(r.faa?.rule)?.slice(0, 40) ?? null, rings,
  };
}

/** One record line -> the fields this read uses, or null. Pure. */
export function parseTfrLine(line: string): TfrLine | null {
  if (!line) return null;
  let r: Record<string, unknown>;
  try { const p = JSON.parse(line); if (!p || typeof p !== "object" || Array.isArray(p)) return null; r = p; } catch { return null; }
  const seen = sec(r.seen);
  if (seen === null) return null;
  if (r.kind === "run") return { kind: "run", seen };
  const notice = typeof r.notice === "string" && NOTICE_RE.test(r.notice) ? r.notice : null;
  if (!notice) return null;
  if (r.kind === "listed") {
    const l = (r.list && typeof r.list === "object" ? r.list : {}) as Record<string, unknown>;
    return {
      kind: "listed", seen, prev: sec(r.prev_read), backfill: r.backfill === true, notice,
      list: { type: str(l.type), facility: str(l.facility), state: str(l.state), description: str(l.description) },
      row: rowLite(r.row),
    };
  }
  if (r.kind === "detail") { const row = rowLite(r.row); return row ? { kind: "detail", seen, notice, row } : null; }
  if (r.kind === "left") return { kind: "left", seen, prev: sec(r.last_listed), notice };
  return null;
}

interface DayParsed { day: string; recorded: boolean; skipped: string | null; lines: TfrLine[]; unreadable: number }
const dayCache = new Map<string, { at: number; open: boolean; v: DayParsed }>();
export function _clearTfrCaches(): void { dayCache.clear(); }

async function readDay(dir: string, day: string, todayDay: string, nowMs: number): Promise<DayParsed> {
  const key = `${dir}|${day}`;
  const hit = dayCache.get(key);
  if (hit && (!hit.open || nowMs - hit.at < TFR_OPEN_DAY_TTL_MS)) {
    dayCache.delete(key); dayCache.set(key, hit);
    return hit.v;
  }
  const got = await readFaaTfrDayLines(dir, day);
  const lines: TfrLine[] = [];
  let unreadable = 0;
  for (const l of got.lines ?? []) {
    if (!l) continue;
    const p = parseTfrLine(l);
    if (p) lines.push(p); else unreadable++;
  }
  lines.sort((a, b) => a.seen - b.seen);
  const v: DayParsed = { day, recorded: got.lines !== null || !!got.skipped, skipped: got.skipped, lines, unreadable };
  const open = day >= todayDay;
  dayCache.set(key, { at: nowMs, open, v });
  while (dayCache.size > TFR_DAY_CACHE_MAX) dayCache.delete(dayCache.keys().next().value as string);
  return v;
}

// ── the answer ───────────────────────────────────────────────────────────────
export interface TfrRestriction {
  notice: string;
  citation: string;
  list: ListFields;
  /** our read that first held it; null = listed before this read's lookback */
  listed_seen: number | null;
  /** the read before that (it appeared between the two); null = none recorded */
  listed_after: number | null;
  /** already on the list when the record began: `listed_seen` says nothing about when it appeared */
  already_listed_at_record_start: boolean;
  published_start: number | null;
  published_end: number | null;
  /** the rule the FAA's detail file names; null = none named (or the file was not read) */
  rule: string | null;
  /** GeoJSON order: one polygon ring list per area with an outline; null = the FAA published none (or not in this read) */
  rings: Array<Array<[number, number]>> | null;
}

export interface TfrAtAnswer {
  kind: "raw";
  layer: "tfr";
  at: number;
  bbox: [number, number, number, number];
  status: "ok" | "before_record" | "not_recorded" | "gap";
  record_started_at: number | null;
  /** first day replayed; complete=false when the record is older than the lookback */
  from_day: string;
  complete: boolean;
  restrictions: TfrRestriction[];
  /** listed at T, all of them (the view only filters which are returned) */
  listed_total: number;
  with_outline: number;
  without_outline: number;
  outside_view: number;
  capped: boolean;
  /** the newest read of ours at or before T that the record shows, and how old it is at T */
  last_read: number | null;
  age_sec: number | null;
  /** reads were every 30 minutes; this is the age bound while the record shows no gap */
  age_max_sec: number | null;
  gap: { from: number; to: number | null } | null;
  note: string;
  basis: string;
  generated_at: string;
}

export const TFR_BASIS =
  "The flight restrictions the FAA's public list (tfr.faa.gov) held at our last read at or before this time, with the " +
  "FAA's own outlines, from this server's record of that list (read every 30 minutes since 2026-11-22). US restrictions " +
  "only; a restriction listed and removed between two reads is not in the record. RAW, as the FAA published it; not for " +
  "flight planning or any operational use.";

export interface TfrDeps {
  baseDir?: string;
  nowMs?: number;
  /** when the record began (ms); undefined = what this process knows, else the oldest day file */
  recordStartedMs?: number | null;
  /** the record's last recorded read (ms); undefined = what this process knows (null = unknown) */
  lastRecordedMs?: number | null;
}

/** the box of GeoJSON-order ([lon, lat]) rings */
function ringBox(rings: Array<Array<[number, number]>>): { w: number; s: number; e: number; n: number } {
  let w = 180, s = 90, e = -180, n = -90;
  for (const r of rings) for (const [lo, la] of r) { if (lo < w) w = lo; if (lo > e) e = lo; if (la < s) s = la; if (la > n) n = la; }
  return { w, s, e, n };
}
function boxMeetsBbox(b: { w: number; s: number; e: number; n: number }, q: Bbox): boolean {
  if (b.n < q.minLat || b.s > q.maxLat) return false;
  if (q.minLon <= q.maxLon) return b.e >= q.minLon && b.w <= q.maxLon;
  return b.e >= q.minLon || b.w <= q.maxLon; // the view crosses the antimeridian
}

async function oldestDayMs(dir: string): Promise<number | null> {
  try {
    const days = (await fs.promises.readdir(dir)).map((f) => /^(\d{4}-\d{2}-\d{2})\.jsonl(\.gz)?$/.exec(f)?.[1]).filter((d): d is string => !!d).sort();
    return days.length ? Date.parse(`${days[0]}T00:00:00Z`) : null;
  } catch { return null; }
}

async function openNowBefore(dir: string, beforeSec: number): Promise<Array<{ notice: string; first_seen: number; list: ListFields; start: number | null; end: number | null }>> {
  const fp = path.join(dir, "_open.json");
  try {
    const st = await fs.promises.stat(fp);
    if (st.size > FAA_TFR_ARCHIVE_STATE_MAX_BYTES) return [];
    const state = readFaaTfrArchiveState(JSON.parse(await fs.promises.readFile(fp, "utf8")));
    if (!state) return [];
    return Object.entries(state.open)
      .filter(([, o]) => o.first_seen / 1000 < beforeSec)
      .map(([notice, o]) => ({
        notice, first_seen: Math.floor(o.first_seen / 1000),
        list: { type: o.entry.type, facility: o.entry.facility, state: o.entry.state, description: o.entry.description },
        start: o.start === null ? null : Math.floor(o.start / 1000), end: o.end === null ? null : Math.floor(o.end / 1000),
      }));
  } catch (e: unknown) {
    // no state file (or unreadable): the answer is already marked incomplete
    console.error(`[replayTfr] _open.json not read: ${e instanceof Error ? e.message.slice(0, 80) : "error"}`);
    return [];
  }
}

const isoDay = (s: number) => new Date(s * 1000).toISOString().slice(0, 10);

export async function buildTfrAt(q: TfrAtQuery, deps: TfrDeps = {}): Promise<TfrAtAnswer> {
  const nowMs = deps.nowMs ?? Date.now();
  const dir = faaTfrArchiveDir(deps.baseDir);
  const T = q.atSec;
  const startedMs = deps.recordStartedMs !== undefined ? deps.recordStartedMs : (faaTfrArchiveView().started_at ?? await oldestDayMs(dir));
  const startedSec = startedMs === null ? null : Math.floor(startedMs / 1000);
  const bboxArr: [number, number, number, number] = [q.bbox.minLon, q.bbox.minLat, q.bbox.maxLon, q.bbox.maxLat];
  const base = {
    kind: "raw" as const, layer: "tfr" as const, at: T, bbox: bboxArr, record_started_at: startedSec,
    basis: TFR_BASIS, generated_at: new Date(nowMs).toISOString(),
  };
  const empty = (status: TfrAtAnswer["status"], note: string, extra: Partial<TfrAtAnswer> = {}): TfrAtAnswer => ({
    ...base, status, from_day: isoDay(T), complete: true, restrictions: [], listed_total: 0, with_outline: 0, without_outline: 0,
    outside_view: 0, capped: false, last_read: null, age_sec: null, age_max_sec: null, gap: null, note, ...extra,
  });
  if (startedSec === null || T < startedSec) {
    return empty("before_record", startedSec === null
      ? "this server holds no record of the FAA's list yet"
      : `the record of the FAA's list began ${new Date(startedSec * 1000).toISOString().slice(0, 16).replace("T", " ")} UTC; there is nothing before it`);
  }

  const todayDay = new Date(nowMs).toISOString().slice(0, 10);
  const tDay = isoDay(T);
  const firstDaySec = Math.max(Date.parse(`${isoDay(startedSec)}T00:00:00Z`) / 1000, Date.parse(`${tDay}T00:00:00Z`) / 1000 - (TFR_LOOKBACK_DAYS - 1) * DAY_SEC);
  const complete = firstDaySec <= startedSec;
  const days: DayParsed[] = [];
  for (let d = firstDaySec; isoDay(d) <= tDay; d += DAY_SEC) days.push(await readDay(dir, isoDay(d), todayDay, nowMs));
  const tDayParsed = days[days.length - 1];

  // replay the reads at or before T, oldest first
  type Open = { listed: Extract<TfrLine, { kind: "listed" }>; row: RowLite | null };
  const open = new Map<string, Open>();
  let lastRead: number | null = null;
  let gap: TfrAtAnswer["gap"] = null;
  const see = (t: number | null) => { if (t !== null && t <= T && (lastRead === null || t > lastRead)) lastRead = t; };
  for (const d of days) {
    for (const l of d.lines) {
      // a read-to-read span that straddles T and is longer than a gap
      const prev = l.kind === "listed" || l.kind === "left" ? l.prev : null;
      if (prev !== null && prev <= T && l.seen > T && l.seen - prev > TFR_GAP_SEC && !gap) gap = { from: prev, to: l.seen };
      if (l.seen > T) { see(prev); continue; }
      see(l.seen); see(prev);
      if (l.kind === "listed") open.set(l.notice, { listed: l, row: l.row });
      else if (l.kind === "detail") { const o = open.get(l.notice); if (o && (!o.row || !o.row.rings)) o.row = l.row; }
      else if (l.kind === "left") open.delete(l.notice);
    }
  }
  // an outage is proven by the first change line after it, which can sit on
  // a later day: look ahead a bounded number of days for the first line
  // with a `prev` read, and use it ONLY to find a gap around T
  if (!gap) {
    outer: for (let k = 1; k <= TFR_GAP_LOOKAHEAD_DAYS; k++) {
      const dSec = Date.parse(`${tDay}T00:00:00Z`) / 1000 + k * DAY_SEC;
      const name = isoDay(dSec);
      if (name > todayDay) break;
      const d = await readDay(dir, name, todayDay, nowMs);
      for (const l of d.lines) {
        const prev = l.kind === "listed" || l.kind === "left" ? l.prev : null;
        if (prev === null) continue;
        if (prev <= T && l.seen - prev > TFR_GAP_SEC) gap = { from: prev, to: l.seen };
        break outer; // the first change line after T decides
      }
    }
  }
  // the recording stopped (or paused) before T: the stretch after its last read is a gap
  const lastRecMs = deps.lastRecordedMs !== undefined ? deps.lastRecordedMs : faaTfrArchiveView().last_recorded_read;
  const lastRecorded = lastRecMs === null ? null : Math.floor(lastRecMs / 1000);
  if (!gap && lastRecorded !== null && T > lastRecorded + TFR_GAP_SEC) gap = { from: lastRecorded, to: null };
  // a day file appears at the day's first read: just after midnight UTC the
  // last read is yesterday's, and the state at T is still that read's
  const sinceLastRead = lastRead === null ? Infinity : T - lastRead;

  if (gap) {
    return empty("gap", `the record has a gap from ${new Date(gap.from * 1000).toISOString().slice(0, 16).replace("T", " ")} UTC` +
      (gap.to ? ` to ${new Date(gap.to * 1000).toISOString().slice(0, 16).replace("T", " ")} UTC` : "") +
      " (the server or tfr.faa.gov was not read); what the list held inside it is unknown", { gap, last_read: lastRead, age_sec: lastRead === null ? null : T - lastRead, from_day: isoDay(firstDaySec), complete });
  }
  if ((!tDayParsed || !tDayParsed.recorded) && sinceLastRead > TFR_GAP_SEC) {
    return empty("not_recorded", `no record of the FAA's list for ${tDay}`, { from_day: isoDay(firstDaySec), complete });
  }

  const list: TfrRestriction[] = [];
  for (const [notice, o] of open) {
    list.push({
      notice, citation: `FDC ${notice}`, list: o.listed.list, listed_seen: o.listed.seen, listed_after: o.listed.prev,
      already_listed_at_record_start: o.listed.backfill,
      published_start: o.row?.start ?? null, published_end: o.row?.end ?? null, rule: o.row?.rule ?? null,
      rings: o.row?.rings ? o.row.rings.map((r) => r.map(([la, lo]) => [lo, la] as [number, number])) : null,
    });
  }
  if (!complete) {
    for (const o of await openNowBefore(dir, firstDaySec)) {
      if (open.has(o.notice)) continue;
      list.push({
        notice: o.notice, citation: `FDC ${o.notice}`, list: o.list, listed_seen: null, listed_after: null,
        already_listed_at_record_start: false, published_start: o.start, published_end: o.end, rule: null, rings: null,
      });
    }
  }
  const withOutline = list.filter((r) => r.rings).length;
  const inView = list.filter((r) => !r.rings || boxMeetsBbox(ringBox(r.rings), q.bbox));
  inView.sort((a, b) => (b.listed_seen ?? 0) - (a.listed_seen ?? 0) || a.notice.localeCompare(b.notice));
  const capped = inView.length > TFR_MAX_RESTRICTIONS;
  const notes: string[] = [];
  if (!complete) notes.push(`the record is older than this read's ${TFR_LOOKBACK_DAYS}-day lookback: notices listed before ${isoDay(firstDaySec)} are included only if still listed now, without outline`);
  if (list.length - withOutline > 0) notes.push(`${list.length - withOutline} listed notices have no published outline and are named, not drawn`);
  if (capped) notes.push(`showing ${TFR_MAX_RESTRICTIONS} of ${inView.length}`);
  return {
    ...base, status: "ok", from_day: isoDay(firstDaySec), complete,
    restrictions: capped ? inView.slice(0, TFR_MAX_RESTRICTIONS) : inView,
    listed_total: list.length, with_outline: withOutline, without_outline: list.length - withOutline,
    outside_view: list.length - inView.length, capped,
    last_read: lastRead, age_sec: lastRead === null ? null : T - lastRead, age_max_sec: TFR_READ_INTERVAL_SEC,
    gap: null, note: notes.join("; "),
  };
}

export async function tfrAtAnswer(
  rawQuery: Record<string, unknown>, deps: TfrDeps = {},
): Promise<{ status: 200; body: TfrAtAnswer } | { status: 400; body: { error: string } }> {
  const parsed = parseTfrAtQuery(rawQuery, deps.nowMs ?? Date.now());
  if (!parsed.ok) return { status: 400, body: { error: parsed.error } };
  return { status: 200, body: await buildTfrAt(parsed.query, deps) };
}

/** Boot wiring (server/routes.ts calls this once). */
export function registerReplayTfrRoute(app: Express, deps: TfrDeps = {}): void {
  app.get("/api/data/replay/tfr", async (req, res) => {
    try {
      const out = await tfrAtAnswer(req.query as Record<string, unknown>, deps);
      res.set("Cache-Control", "no-store");
      res.status(out.status).json(out.body);
    } catch (e: unknown) {
      res.status(500).json({ error: e instanceof Error ? e.message : "flight restriction replay read failed" });
    }
  });
}
