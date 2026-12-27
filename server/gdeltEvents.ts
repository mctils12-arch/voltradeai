/**
 * gdeltEvents.ts — GDELT 2.0 event-stream pipeline, filtered to unrest/
 * strike events near OUR tracked facilities. Stream #7 of the DATA STREAM
 * EXPANSION build order (hypothesis + ladder filed BEFORE the build;
 * format live-verified 2026-07-05 against a real export file).
 *
 * HYPOTHESIS (gate 2, not attempted): geo-tagged unrest/strike bursts
 * near tracked facilities as an ALERT TRIGGER joined to our own sensors
 * (imagery/AIS/FIRMS) — a verification prompt, never a direct trade.
 * HONESTY: CAMEO is an actor-actor political taxonomy — it captures
 * strikes/protests/unrest well but NOT clean industrial accidents (FIRMS
 * is our fire sensor); GDELT geocoding is city/ADM-approximate, never
 * facility-exact.
 *
 * GOTCHA (verified): data.gdeltproject.org serves an INVALID HTTPS cert —
 * the 15-min files are fetched over plain http:// by necessity. Content
 * is public event data; integrity risk is acknowledged in the manifest.
 *
 * Filter at ingest keeps the archive KB-scale: CAMEO root codes
 * 14 (protest), 17 (coerce), 18 (assault), 19 (fight), 20 (mass
 * violence) + code 143x (strikes/boycotts), inside ~0.5° boxes around
 * the strategic sites. License: GDELT is free for unlimited use incl.
 * commercial, redistribution permitted; attribution "The GDELT Project".
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { gzipDayFile } from "./gzipDayFile";
import { unzipSync } from "fflate";
import { archiveBaseDir } from "./datacoreArchive";
import { resolveCacheItems } from "./cacheBackfill";
import strategicSites from "../datacore/sites/strategic_sites.json";
import { trackSet } from "./heapDiag";

export const GDELT_BBOX_DEG = 0.5;
/** CAMEO EventRootCodes kept (plus any EventCode starting "143"). */
export const GDELT_ROOT_CODES = new Set(["14", "17", "18", "19", "20"]);

// v2 Events column indices — confirmed against a real export 2026-07-05
const COL = { id: 0, day: 1, code: 26, root: 28, gold: 30, mentions: 31, tone: 34, lat: 56, lon: 57, url: 60 };

export interface GdeltEvent {
  id: string;        // GlobalEventID (dedup key)
  day: string;       // YYYYMMDD event day
  code: string;      // CAMEO EventCode
  root: string;      // CAMEO EventRootCode
  gold: number | null;   // GoldsteinScale
  tone: number | null;   // AvgTone
  mentions: number | null;
  lat: number;
  lon: number;
  site: string;      // matched facility id (join key to the graph)
  url: string | null;
  rt: string;        // as-seen UTC timestamp of the 15-min file
}

export interface FacilityBox { id: string; lat: number; lon: number }

export function facilityBoxes(): FacilityBox[] {
  const sites: any[] = (strategicSites as any).sites || [];
  return sites
    .filter((s) => Number.isFinite(s?.lat) && Number.isFinite(s?.lon))
    .map((s) => ({ id: s.id, lat: s.lat, lon: s.lon }));
}

export function nearestFacility(lat: number, lon: number, boxes: FacilityBox[]): string | null {
  for (const b of boxes) {
    if (Math.abs(lat - b.lat) <= GDELT_BBOX_DEG && Math.abs(lon - b.lon) <= GDELT_BBOX_DEG) return b.id;
  }
  return null;
}

/** Parses one 15-min export CSV (tab-separated, 61 cols), applying the
 *  CAMEO + facility-bbox filter. */
export function parseGdeltExport(csv: string, boxes: FacilityBox[], rt: string): GdeltEvent[] {
  const out: GdeltEvent[] = [];
  for (const line of csv.split("\n")) {
    if (!line) continue;
    const c = line.split("\t");
    if (c.length < 61) continue;
    const root = c[COL.root] || "";
    const code = c[COL.code] || "";
    if (!GDELT_ROOT_CODES.has(root) && !code.startsWith("143")) continue;
    const lat = parseFloat(c[COL.lat]);
    const lon = parseFloat(c[COL.lon]);
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) continue;
    const site = nearestFacility(lat, lon, boxes);
    if (!site) continue;
    const num = (s: string) => { const n = parseFloat(s); return Number.isFinite(n) ? n : null; };
    out.push({
      id: c[COL.id], day: c[COL.day], code, root,
      gold: num(c[COL.gold]), tone: num(c[COL.tone]), mentions: num(c[COL.mentions]),
      lat, lon, site, url: c[COL.url] || null, rt,
    });
  }
  return out;
}

/** Parses lastupdate.txt — three lines "size md5 url"; returns the export
 *  CSV zip URL (normalized to http://, see the cert gotcha above). */
export function parseLastUpdate(text: string): string | null {
  for (const line of String(text || "").split("\n")) {
    const url = line.trim().split(/\s+/)[2];
    if (url && url.includes(".export.CSV.zip")) return url.replace(/^https:/, "http:");
  }
  return null;
}

// ── Fetch ───────────────────────────────────────────────────────────────────
// [REPAIR] 2026-12-10 (gdelt cursor). Until this date the poll read ONLY the
// newest 15-min export named in lastupdate.txt, over plain http (the July
// certificate gotcha above), and a failure lost that window for good: the
// next poll moved on to the next newest. Production logs from 2026-12-07
// 18:53Z (as far back as Railway keeps them) to 2026-12-10 show most polls
// failing with "export -> 404". The plain-http address now answers 301 to
// https. GDELT keeps every export at a deterministic URL, so a missed window
// can be read later. Now:
//  - TRANSPORT: https first; if the TLS handshake itself fails, the same path
//    over http, and the log line says which was used. Every failure names the
//    URL asked, the final URL after redirects, the status and the slot.
//  - CURSOR: the slot of the last export resolved (ingested, or recorded
//    absent upstream) is kept durably in <archive>/gdelt/_cursor.json, beside
//    the day files on the volume, so it survives a deploy. Each poll fetches
//    the NEWEST slot first (the live window never waits behind a backlog),
//    then walks forward from the cursor, oldest first, at most
//    GDELT_MAX_FILES_PER_POLL files, with a pause and an event-loop turn
//    between files.
//  - A slot answering 404 stays pending and is asked again by later polls.
//    It is recorded "absent upstream" (time, reason, never silently) only
//    once it is older than GDELT_ABSENT_AFTER_MS AND a later slot was read in
//    the same poll, so a transport problem can never be mistaken for a gap.
//  - rt on every archived row is the 15-min file's own time (its slot), for
//    live and backfilled rows alike.

type FetchResp = {
  ok: boolean; status: number; url?: string;
  text(): Promise<string>; arrayBuffer(): Promise<ArrayBuffer>;
};
type FetchFn = (url: string, init?: any) => Promise<FetchResp>;
const LASTUPDATE_PATH = "/gdeltv2/lastupdate.txt";
const GDELT_HOST = "data.gdeltproject.org";
export const GDELT_SLOT_MS = 15 * 60_000;
/** One export is ~86 KB zipped, ~570 KB of CSV; unzip + parse + facility
 *  filter measured at ~5 ms (max 15 ms) on 2026-12-10, download ~60 ms. 24
 *  files a poll is about 2 MB and a few seconds of mostly waiting. */
export const GDELT_MAX_FILES_PER_POLL = 24;
export const GDELT_FILE_PAUSE_MS = 400;
/** A slot that still answers 404 this long after its time is recorded absent
 *  upstream (once a later slot is readable). GDELT publishes within minutes;
 *  six hours of 404 while later files read is a gap, not a delay. */
export const GDELT_ABSENT_AFTER_MS = 6 * 3600_000;
/** First run (no cursor on disk): start this far behind the newest slot. GDELT
 *  keeps every export; the 404s go back at least to 2026-12-07 18:53Z, the
 *  oldest log Railway keeps, so the start of the hole is not known. */
export const GDELT_MAX_BACKFILL_DAYS = 30;
const UA = { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" };

/** "YYYYMMDDHHMMSS" of a slot (UTC). */
export function slotIdent(ms: number): string {
  return new Date(ms).toISOString().replace(/[-:T]/g, "").slice(0, 14);
}
/** Slot ms from "YYYYMMDDHHMMSS", or null. */
export function slotFromIdent(ident: string): number | null {
  const m = /^(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})$/.exec(ident);
  if (!m) return null;
  const ms = Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]);
  return Number.isFinite(ms) ? ms : null;
}
export function exportPath(slotMs: number): string {
  return `/gdeltv2/${slotIdent(slotMs)}.export.CSV.zip`;
}
/** The newest export slot named in lastupdate.txt, or null. */
export function newestSlotFromLastUpdate(text: string): number | null {
  const url = parseLastUpdate(text);
  const m = url ? /\/(\d{14})\.export\.CSV\.zip$/.exec(url) : null;
  return m ? slotFromIdent(m[1]) : null;
}

const TLS_RE = /certificate|cert_|ssl|tls|self.signed|unable to verify|ERR_TLS|EPROTO/i;
function isTlsFailure(e: unknown): boolean {
  const err = e as { message?: string; code?: string; cause?: { code?: string; message?: string } };
  return TLS_RE.test([err?.message, err?.code, err?.cause?.code, err?.cause?.message].filter(Boolean).join(" "));
}

export interface GotFile { ok: boolean; status: number | null; scheme: "https" | "http"; asked: string; final: string; error: string | null; resp: FetchResp | null }

/** GET one GDELT path: https first, http only when the TLS handshake fails. */
export async function getGdelt(fetchImpl: FetchFn, p: string, timeoutMs: number): Promise<GotFile> {
  const one = async (scheme: "https" | "http"): Promise<GotFile> => {
    const asked = `${scheme}://${GDELT_HOST}${p}`;
    const r = await fetchImpl(asked, { headers: UA, signal: AbortSignal.timeout(timeoutMs) as any });
    return { ok: r.ok, status: r.status, scheme, asked, final: r.url || asked, error: null, resp: r };
  };
  try {
    return await one("https");
  } catch (e: unknown) {
    const msg = e instanceof Error ? e.message : String(e);
    if (!isTlsFailure(e)) return { ok: false, status: null, scheme: "https", asked: `https://${GDELT_HOST}${p}`, final: `https://${GDELT_HOST}${p}`, error: msg, resp: null };
    console.error(`[datacore] gdelt: https TLS handshake failed for ${p} (${msg}); asking over http`);
    try {
      return await one("http");
    } catch (e2: unknown) {
      const m2 = e2 instanceof Error ? e2.message : String(e2);
      return { ok: false, status: null, scheme: "http", asked: `http://${GDELT_HOST}${p}`, final: `http://${GDELT_HOST}${p}`, error: m2, resp: null };
    }
  }
}

function failLine(what: string, g: GotFile, slot: number | null): string {
  return `[datacore] gdelt ${what}${slot != null ? ` slot ${slotIdent(slot)}` : ""}: asked ${g.asked}, final ${g.final}, `
    + `${g.status != null ? `status ${g.status}` : `no answer (${g.error})`} over ${g.scheme}`;
}

// ── Cursor (durable) ────────────────────────────────────────────────────────

export interface AbsentSlot { slot: string; recorded_at: string; reason: string }
export interface GdeltCursor {
  /** every slot at or before this one is resolved (ingested or absent) */
  cursor: number;
  /** resolved slots after `cursor` (read out of order: the newest first) */
  done: number[];
  /** slots recorded absent upstream, newest last (last 500 kept) */
  absent: AbsentSlot[];
  updated_at: string;
}
const CURSOR_FILE = "_cursor.json";

export function loadGdeltCursor(baseDir?: string): GdeltCursor | null {
  try {
    const j = JSON.parse(fs.readFileSync(path.join(gdeltDir(baseDir), CURSOR_FILE), "utf8"));
    if (!Number.isFinite(j?.cursor)) return null;
    return { cursor: j.cursor, done: Array.isArray(j.done) ? j.done.filter(Number.isFinite) : [], absent: Array.isArray(j.absent) ? j.absent : [], updated_at: String(j.updated_at || "") };
  } catch {
    return null; // no cursor yet (first run) or unreadable: the caller starts a bounded backfill
  }
}

export function saveGdeltCursor(c: GdeltCursor, baseDir?: string): void {
  const dir = gdeltDir(baseDir);
  try {
    fs.mkdirSync(dir, { recursive: true });
    const fp = path.join(dir, CURSOR_FILE);
    const tmp = `${fp}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(c));
    fs.renameSync(tmp, fp);
  } catch (e: unknown) {
    console.error("[datacore] gdelt cursor not saved:", e instanceof Error ? e.message : e);
  }
}

/** Move the cursor over every contiguous resolved slot; drop what it passed. */
export function advanceCursor(c: GdeltCursor): GdeltCursor {
  const done = new Set(c.done);
  let cur = c.cursor;
  while (done.has(cur + GDELT_SLOT_MS)) { cur += GDELT_SLOT_MS; done.delete(cur); }
  return { ...c, cursor: cur, done: [...done].filter((s) => s > cur).sort((a, b) => a - b) };
}

/** The slots one poll asks for: the newest first, then the oldest unresolved
 *  after the cursor, up to `max` in all. */
export function slotsToAsk(c: GdeltCursor, newest: number, max: number): number[] {
  const done = new Set(c.done);
  const out: number[] = [];
  if (newest > c.cursor && !done.has(newest)) out.push(newest);
  for (let s = c.cursor + GDELT_SLOT_MS; s < newest && out.length < max; s += GDELT_SLOT_MS) {
    if (!done.has(s)) out.push(s);
  }
  return out;
}

// ── Poller heartbeat (for the freshness table) ──────────────────────────────
let lastOkPollAt: number | null = null;
let lastBehind: number | null = null;
let lastNewest: number | null = null;
const moduleLoadedAt = Date.now();
export const GDELT_POLL_INTERVAL_MS = 15 * 60_000;

/** Pure read: when the last poll that read GDELT successfully finished, and
 *  how far behind the cursor is. */
export function gdeltPollHeartbeat(): { lastOkMs: number | null; bootMs: number; pollEveryMs: number; standing: string | null } {
  let standing: string | null = null;
  if (lastBehind != null && lastBehind > 0) standing = `catching up: ${lastBehind} slots behind`;
  else if (lastNewest != null) standing = `up to date with GDELT's ${new Date(lastNewest).toISOString().slice(11, 16)} UTC file`;
  return { lastOkMs: lastOkPollAt, bootMs: moduleLoadedAt, pollEveryMs: GDELT_POLL_INTERVAL_MS, standing };
}

export interface GdeltPollResult {
  newest: number | null; asked: number; read: number; notFound: number; failed: number;
  absentRecorded: number; behind: number | null; events: GdeltEvent[]; ok: boolean;
}

const nextTurn = () => new Promise<void>((r) => setImmediate(r));

/** One poll: lastupdate, then the slots (newest first, then the backlog). */
export async function pollGdelt(fetchImpl: FetchFn, baseDir: string | undefined, nowMs: number,
  opts: { maxFiles?: number; pauseMs?: number; sleep?: (ms: number) => Promise<void> } = {}): Promise<GdeltPollResult> {
  const res: GdeltPollResult = { newest: null, asked: 0, read: 0, notFound: 0, failed: 0, absentRecorded: 0, behind: null, events: [], ok: false };
  const lu = await getGdelt(fetchImpl, LASTUPDATE_PATH, 15_000);
  if (!lu.ok || !lu.resp) {
    console.error(failLine("lastupdate", lu, null));
    throw new Error(`lastupdate -> ${lu.status ?? lu.error}`);
  }
  const newest = newestSlotFromLastUpdate(await lu.resp.text());
  if (newest == null) throw new Error("no export url in lastupdate.txt");
  res.newest = newest;
  let c = loadGdeltCursor(baseDir) ?? {
    cursor: newest - GDELT_MAX_BACKFILL_DAYS * 86_400_000 - GDELT_SLOT_MS, done: [], absent: [], updated_at: "",
  };
  const ask = slotsToAsk(c, newest, opts.maxFiles ?? GDELT_MAX_FILES_PER_POLL);
  const sleep = opts.sleep ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)));
  const pending404: number[] = [];
  let newestRead: number | null = null;
  for (let i = 0; i < ask.length; i++) {
    const slot = ask[i];
    if (i > 0) { await nextTurn(); if ((opts.pauseMs ?? GDELT_FILE_PAUSE_MS) > 0) await sleep(opts.pauseMs ?? GDELT_FILE_PAUSE_MS); }
    res.asked++;
    const g = await getGdelt(fetchImpl, exportPath(slot), 30_000);
    if (!g.ok || !g.resp) {
      console.error(failLine("export", g, slot));
      if (g.status === 404) { res.notFound++; pending404.push(slot); continue; }
      res.failed++;
      if (g.status == null) break; // no answer at all: the network is down, stop this poll
      continue;
    }
    try {
      const files = unzipSync(new Uint8Array(await g.resp.arrayBuffer()));
      const name = Object.keys(files)[0];
      if (!name) throw new Error("empty export zip");
      const csv = Buffer.from(files[name]).toString("utf8");
      const evs = parseGdeltExport(csv, facilityBoxes(), new Date(slot).toISOString());
      res.events.push(...evs);
      archiveGdeltEvents(evs, baseDir, nowMs);
      c.done.push(slot);
      res.read++;
      if (newestRead == null || slot > newestRead) newestRead = slot;
    } catch (e: unknown) {
      res.failed++;
      console.error(`[datacore] gdelt export slot ${slotIdent(slot)}: unreadable (${e instanceof Error ? e.message : String(e)}) from ${g.final}`);
    }
  }
  // a 404 that is old AND sits before a slot this poll could read is a gap upstream
  for (const slot of pending404) {
    if (nowMs - slot >= GDELT_ABSENT_AFTER_MS && newestRead != null && newestRead > slot) {
      const reason = `404 for ${Math.round((nowMs - slot) / 3_600_000)} h while later files read`;
      c.absent.push({ slot: slotIdent(slot), recorded_at: new Date(nowMs).toISOString(), reason });
      c.done.push(slot);
      res.absentRecorded++;
      console.error(`[datacore] gdelt slot ${slotIdent(slot)} recorded absent upstream: ${reason}`);
    }
  }
  if (c.absent.length > 500) c.absent = c.absent.slice(-500);
  c = advanceCursor({ ...c, updated_at: new Date(nowMs).toISOString() });
  saveGdeltCursor(c, baseDir);
  res.behind = Math.max(0, Math.round((newest - c.cursor) / GDELT_SLOT_MS) - c.done.length);
  // the poll read GDELT: it read a file, or there was nothing new to read
  res.ok = res.read > 0 || ask.length === 0;
  return res;
}

// ── Archive (dedup by GlobalEventID) ────────────────────────────────────────

const archivedIds = new Set<string>();
trackSet("gdeltEvents.archivedIds", archivedIds, 100_000); // memory audit 2026-11-03 A0
let seeded = false;

function gdeltDir(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "gdelt");
}

function seedSeen(dir: string, nowMs: number): void {
  // the whole backfill window: a slot read again (backfill over a window an
  // earlier poll already read) must not write its events twice
  for (let i = 0; i < GDELT_MAX_BACKFILL_DAYS + 2; i++) {
    const day = new Date(nowMs - i * 86400_000).toISOString().slice(0, 10);
    for (const fp of [path.join(dir, `${day}.jsonl`), path.join(dir, `${day}.jsonl.gz`)]) {
      let text: string | null = null;
      try {
        text = fp.endsWith(".gz")
          ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
          : fs.readFileSync(fp, "utf8");
      } catch { continue; }
      for (const line of text.split("\n")) {
        if (!line) continue;
        try { archivedIds.add(JSON.parse(line).id); } catch {}
      }
    }
  }
}

export function archiveGdeltEvents(events: GdeltEvent[], baseDir?: string, nowMs?: number): number {
  const dir = gdeltDir(baseDir);
  const now = nowMs ?? Date.now();
  if (!seeded) { seedSeen(dir, now); seeded = true; }
  const fresh = events.filter((e) => e.id && !archivedIds.has(e.id));
  if (!fresh.length) return 0;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const fp = path.join(dir, `${new Date(now).toISOString().slice(0, 10)}.jsonl`);
    fs.appendFileSync(fp, fresh.map((e) => JSON.stringify(e)).join("\n") + "\n");
    fresh.forEach((e) => archivedIds.add(e.id));
    if (archivedIds.size > 100_000) archivedIds.clear();
    return fresh.length;
  } catch (e: any) {
    console.error("[datacore] gdelt archive:", e?.message || e);
    return 0;
  }
}

export function gzipOldGdeltDays(baseDir?: string, nowMs?: number): number {
  const dir = gdeltDir(baseDir);
  const now = nowMs ?? Date.now();
  let n = 0;
  try {
    for (const f of fs.readdirSync(dir)) {
      if (!f.endsWith(".jsonl")) continue;
      if (now - Date.parse(f.slice(0, 10)) < 2 * 86400_000) continue;
      const fp = path.join(dir, f);
      gzipDayFile(fp);
      n++;
    }
  } catch {}
  return n;
}

// ── Cache + poll ────────────────────────────────────────────────────────────

let cache: { at: number; events: GdeltEvent[] } | null = null;
let polling = false;

export function latestGdeltEvents(): { at: number; events: GdeltEvent[] } | null {
  return cache;
}

/** Test-only reset — `cache`/`polling`/`archivedIds`/`seeded`/
 *  the poll heartbeat are all module-singleton state (same problem every
 *  sibling module in the cold-cache-no-disk-backfill thread solves for
 *  itself), so a test exercising the cold-cache backfill path must be able
 *  to force them back to their cold-boot values rather than rely on file
 *  execution order or bleed state into a later test's own temp directory. */
export function _resetGdeltCacheForTests(): void {
  cache = null;
  polling = false;
  archivedIds.clear();
  seeded = false;
  lastOkPollAt = null;
  lastBehind = null;
  lastNewest = null;
  pollRunning = false;
}

/** Rebuilds a cache-shaped 48h rolling window of matched events from the
 *  on-disk gdelt/ archive — used when a cold boot's (or a live GDELT
 *  network outage's) poll has nothing live to build the rolling window
 *  from, closing the same cold-cache-no-disk-backfill gap already fixed
 *  across this datacore thread (research/open_questions.md's module audit
 *  table). gdeltEvents.ts's cache is a DERIVED rolling-merge aggregate
 *  (prior in-window events + fresh ones), not a flat "latest snapshot"
 *  list, so per `cacheBackfill.ts`'s own SCOPE note the archive read
 *  itself is hand-written (same as euGenerationMix.ts/nrcReactorStatus.ts)
 *  — but the resulting list is handed to the same shared
 *  `resolveCacheItems` decision `refreshGdeltCache` below uses, since once
 *  reconstructed it's exactly the flat item list that helper expects.
 *  Scans up to `windowHours`+1 days of `archiveGdeltEvents`'s own per-day
 *  `.jsonl(.gz)` files, dedups by GlobalEventID, and keeps only events
 *  whose own `rt` (as-seen fetch timestamp, not `day`) still falls inside
 *  the window — an event archived days ago because GDELT republished it
 *  late must not resurrect a stale window. */
export function readRecentArchivedGdelt(baseDir?: string, nowMs?: number, windowHours = 48): GdeltEvent[] {
  const now = nowMs ?? Date.now();
  const dir = gdeltDir(baseDir);
  const seen = new Set<string>();
  const out: GdeltEvent[] = [];
  const days = Math.ceil(windowHours / 24) + 1;
  for (let d = 0; d < days; d++) {
    const day = new Date(now - d * 86400_000).toISOString().slice(0, 10);
    for (const fp of [path.join(dir, `${day}.jsonl`), path.join(dir, `${day}.jsonl.gz`)]) {
      let text: string | null = null;
      try {
        text = fp.endsWith(".gz")
          ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
          : fs.readFileSync(fp, "utf8");
      } catch { continue; }
      for (const line of text.split("\n")) {
        if (!line) continue;
        try {
          const e: GdeltEvent = JSON.parse(line);
          if (!e.id || seen.has(e.id)) continue;
          if (now - Date.parse(e.rt) >= windowHours * 3600_000) continue;
          seen.add(e.id);
          out.push(e);
        } catch { continue; }
      }
    }
  }
  out.sort((a, b) => Date.parse(b.rt) - Date.parse(a.rt));
  return out;
}

let pollRunning = false;

export async function refreshGdeltCache(fetchImpl: FetchFn = fetch as any, nowMs?: number, baseDir?: string,
  opts: { maxFiles?: number; pauseMs?: number; sleep?: (ms: number) => Promise<void> } = {}): Promise<void> {
  if (pollRunning) return; // single flight: a slow catch-up poll never overlaps the next
  pollRunning = true;
  const now = nowMs ?? Date.now();
  const hadCache = cache !== null;
  try {
    const r = await pollGdelt(fetchImpl, baseDir, now, opts);
    lastNewest = r.newest;
    lastBehind = r.behind;
    if (r.ok) lastOkPollAt = now;
    if (r.notFound || r.failed || r.absentRecorded) {
      console.error(`[datacore] gdelt poll: asked ${r.asked}, read ${r.read}, 404 ${r.notFound}, failed ${r.failed}, absent recorded ${r.absentRecorded}, ${r.behind ?? "?"} slots behind`);
    }
    // rolling 48h window by the event's own file time; backfilled rows older
    // than that stay in the archive and out of the live window; newest first
    const inWindow = (e: GdeltEvent) => now - Date.parse(e.rt) < 48 * 3600_000;
    const prior = (cache?.events || []).filter(inWindow);
    const ids = new Set(prior.map((e) => e.id));
    const merged = [...prior, ...r.events.filter((e) => inWindow(e) && !ids.has(e.id))]
      .sort((x, y) => Date.parse(y.rt) - Date.parse(x.rt));
    const next = resolveCacheItems(hadCache, merged, () => readRecentArchivedGdelt(baseDir, nowMs));
    if (next) cache = { at: now, events: next };
    gzipOldGdeltDays(baseDir, nowMs);
  } catch (e: unknown) {
    console.error("[datacore] gdelt refresh:", e instanceof Error ? e.message : e);
    const next = resolveCacheItems(hadCache, [], () => readRecentArchivedGdelt(baseDir, nowMs));
    if (next) cache = { at: now, events: next };
  } finally {
    pollRunning = false;
  }
}

/** 15-min poll matching GDELT's publication cadence; the cursor makes each
 *  poll read every slot it has not resolved yet (see the Fetch section). */
export function bootGdeltPoll(intervalMs = 15 * 60_000): void {
  if (polling) return;
  polling = true;
  refreshGdeltCache();
  setInterval(() => { refreshGdeltCache(); }, intervalMs).unref?.();
}
