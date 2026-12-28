/**
 * fdaEvents.ts — FDA binary-event pipeline (approvals + advisory-committee
 * meeting dates). Stream #5 of the DATA STREAM EXPANSION build order
 * (hypothesis + ladder filed in research/open_questions.md BEFORE the
 * build; endpoints live-verified 2026-07-05 — see the research annex).
 *
 * HYPOTHESIS (gate 2, not attempted): binary-event timing for biotech
 * options — IV ramps into scheduled FDA catalysts; a theta-side input,
 * not directional. HONESTY: PDUFA target dates are NOT freely available
 * (FDA is barred from confirming pending applications, 21 CFR 314.430;
 * aggregator calendars are ToS-protected scrapes we do not touch). The
 * free sources that preserve the hypothesis:
 *  - openFDA drugsfda: approvals as they publish (backward-looking
 *    confirmation; keyless, 240/min + 1,000/day per IP).
 *  - Federal Register API: FDA advisory-committee meeting NOTICES —
 *    forward-looking binary catalysts (committee + sponsor + BLA + drug
 *    in the title), legally required publications, US-gov public domain.
 * Follow-on (filed, separate): mine company-disclosed PDUFA dates from
 * our own 8-K archive as labeled estimates.
 *
 * Boundary: no imports from trading logic. Keyless; optional FDA_API_KEY
 * raises the openFDA daily cap if ever needed (not required).
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { gzipDayFile } from "./gzipDayFile";
import { archiveBaseDir } from "./datacoreArchive";
import { trackSet } from "./heapDiag";

export interface FdaEvent {
  t: "approval" | "adcom";
  /** dedup key: approvals appl|sub|date; adcom = FR document_number */
  key: string;
  appl: string | null;      // application number (approvals)
  date: string | null;      // event date YYYY-MM-DD (approval status date; adcom meeting date when parsed)
  sponsor: string | null;
  brand: string | null;     // brand name(s) (approvals)
  committee: string | null; // committee name (adcom)
  title: string | null;     // FR notice title (adcom — carries sponsor/BLA/drug)
  url: string | null;       // FR html_url (adcom evidence link)
  pub: string | null;       // FR publication date (adcom — when the public could know)
  dateConf: "parsed" | "unparsed" | null; // adcom meeting-date parse confidence
  rt: string;               // as-seen UTC date
  /** The date the notice says the meeting will be held; null when it says none.
   *  Only on events of this read: the archive keeps the fields above. */
  held?: string | null;
}

// ── openFDA approvals ───────────────────────────────────────────────────────

function yyyymmddToIso(s: string | null | undefined): string | null {
  const m = String(s || "").match(/^(\d{4})(\d{2})(\d{2})$/);
  return m ? `${m[1]}-${m[2]}-${m[3]}` : null;
}

/** Parses openFDA drugsfda results into approval events — one per approved
 *  (AP) submission INSIDE the window. The search matches whole
 *  APPLICATIONS having any in-window AP submission, but each application
 *  carries its full submission history — without the window filter a
 *  30-day poll emitted 1,619 "approvals" including supplements from years
 *  back (caught in the live E2E 2026-07-05). */
export function parseApprovals(json: any, rt: string, sinceIso?: string): FdaEvent[] {
  const out: FdaEvent[] = [];
  for (const app of json?.results || []) {
    const appl = app?.application_number || null;
    const sponsor = app?.sponsor_name || null;
    const brand = (app?.products || []).map((p: any) => p?.brand_name).filter(Boolean).join("; ") || null;
    for (const sub of app?.submissions || []) {
      if (sub?.submission_status !== "AP") continue;
      const date = yyyymmddToIso(sub?.submission_status_date);
      if (!date || !appl) continue;
      if (sinceIso && date < sinceIso) continue;
      out.push({
        t: "approval",
        key: `${appl}|${sub?.submission_number ?? ""}|${date}`,
        appl, date, sponsor, brand,
        committee: null, title: null, url: null, pub: null, dateConf: null,
        rt,
      });
    }
  }
  return out;
}

// ── Federal Register advisory-committee notices ─────────────────────────────

const MONTHS: Record<string, string> = {
  january: "01", february: "02", march: "03", april: "04", may: "05", june: "06",
  july: "07", august: "08", september: "09", october: "10", november: "11", december: "12",
};

/** Extracts the FIRST "Month D, YYYY" date from notice text — AdCom notices
 *  state the meeting date up front ("The meeting will be held on ..."). A
 *  miss archives dateConf:"unparsed" with date:null — labeled, never
 *  guessed. */
export function parseMeetingDate(text: string | null | undefined): string | null {
  const m = String(text || "").match(/\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),\s+(\d{4})/i);
  if (!m) return null;
  const dd = m[2].padStart(2, "0");
  return `${m[3]}-${MONTHS[m[1].toLowerCase()]}-${dd}`;
}

/** The date that follows "will be held" in the same sentence. A notice opens
 *  with other dates too (an earlier notice, a comment deadline). */
export function parseHeldDate(text: string | null | undefined): string | null {
  const after = String(text || "").match(/\b(?:will|to) be held\b([\s\S]*)/i);
  return after ? parseMeetingDate(after[1].split(/[.;]\s+(?=[A-Z])/)[0]) : null;
}

/** False for the notices the same search returns that call no meeting: a
 *  committee renewed, its charter filed, members sought. */
export function announcesMeeting(title: string | null | undefined): boolean {
  const t = String(title || "");
  return /notices? of (?:[a-z-]+ ){0,3}meetings?\b/i.test(t) || !/\b(renewals?|charters?|nominations?|nominees)\b/i.test(t);
}

/** The events as the pages and the API get them: meetings only, on the date
 *  they will be held. */
export function servedFdaEvents(events: FdaEvent[]): FdaEvent[] {
  return events.filter((e) => e.t !== "adcom" || announcesMeeting(e.title)).map((e) => {
    if (e.t !== "adcom" || e.held === undefined) return e;
    const { held, ...rest } = e;
    return { ...rest, date: held, dateConf: held ? "parsed" as const : "unparsed" as const };
  });
}

export function parseAdcomNotices(json: any, rt: string): FdaEvent[] {
  const out: FdaEvent[] = [];
  for (const doc of json?.results || []) {
    if (!doc?.document_number) continue;
    const title = doc?.title || "";
    // committee name: the "... Advisory Committee" phrase in the title
    const cm = title.match(/([A-Z][A-Za-z,&\- ]*Advisory Committee)/);
    const date = parseMeetingDate(doc?.abstract) || parseMeetingDate(title);
    out.push({
      t: "adcom",
      key: String(doc.document_number),
      appl: (title.match(/\b(BLA|NDA|ANDA)\s*(\d{5,6})/) || []).slice(1).join("") || null,
      date,
      sponsor: (title.match(/From\s+([^;,]+?)(?:,? Inc\.?| LLC| Corp\.?| Ltd\.?|;|$)/i) || [])[1]?.trim() || null,
      brand: null,
      committee: cm ? cm[1] : null,
      title: title.slice(0, 300) || null,
      url: doc?.html_url || null,
      pub: doc?.publication_date || null,
      dateConf: date ? "parsed" : "unparsed",
      rt,
      held: parseHeldDate(doc?.abstract) || parseHeldDate(title),
    });
  }
  return out;
}

// ── Fetch (injectable) ──────────────────────────────────────────────────────

type FetchFn = (url: string, init?: any) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;
const UA = { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" };

async function getJson(fetchImpl: FetchFn, url: string): Promise<any> {
  const r = await fetchImpl(url, { headers: UA, signal: AbortSignal.timeout(20000) as any });
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return JSON.parse(await r.text());
}

/** True when the search found more applications than the one page we read. */
export function moreApprovals(json: { meta?: { results?: { total?: number } }; results?: unknown[] } | null): boolean {
  const total = json?.meta?.results?.total;
  return typeof total === "number" && total > (json?.results ?? []).length;
}

export async function fetchFdaEvents(
  fetchImpl: FetchFn = fetch as any, nowMs?: number, about: { moreApprovals?: boolean } = {},
): Promise<FdaEvent[]> {
  const now = nowMs ?? Date.now();
  const rt = new Date(now).toISOString().slice(0, 10);
  const out: FdaEvent[] = [];
  const d30 = (ms: number) => new Date(ms).toISOString().slice(0, 10).replace(/-/g, "");
  // approvals in the last 30 days (window overlaps across polls; dedup absorbs)
  try {
    const url = "https://api.fda.gov/drug/drugsfda.json?search=" + encodeURIComponent(
      `submissions.submission_status_date:[${d30(now - 30 * 86400_000)}+TO+${d30(now)}]+AND+submissions.submission_status:AP`,
    ).replace(/%2B/g, "+") + "&limit=99";
    const sinceIso = new Date(now - 30 * 86400_000).toISOString().slice(0, 10);
    const json = await getJson(fetchImpl, url);
    about.moreApprovals = moreApprovals(json);
    out.push(...parseApprovals(json, rt, sinceIso));
  } catch (e: any) {
    console.error("[datacore] fda approvals:", e?.message || e);
  }
  // AdCom meeting notices, newest first
  try {
    const url = "https://www.federalregister.gov/api/v1/documents.json" +
      "?conditions[agencies][]=food-and-drug-administration" +
      "&conditions[term]=" + encodeURIComponent('"advisory committee" meeting') +
      "&conditions[type][]=NOTICE&order=newest&per_page=40" +
      "&fields[]=title&fields[]=publication_date&fields[]=html_url&fields[]=abstract&fields[]=document_number";
    out.push(...parseAdcomNotices(await getJson(fetchImpl, url), rt));
  } catch (e: any) {
    console.error("[datacore] fda adcom:", e?.message || e);
  }
  return out;
}

// ── Archive ────────────────────────────────────────────────────────────────

const archivedKeys = new Set<string>();
trackSet("fdaEvents.archivedKeys", archivedKeys, 100_000); // memory audit 2026-11-03 A0
let seeded = false;

function fdaDir(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "fda");
}

function seedSeen(dir: string, nowMs: number): void {
  for (let i = 0; i < 35; i++) { // approvals window is 30d — seed the whole overlap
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
        try { archivedKeys.add(JSON.parse(line).key); } catch {}
      }
    }
  }
}

export function archiveFdaEvents(events: FdaEvent[], baseDir?: string, nowMs?: number): number {
  const dir = fdaDir(baseDir);
  const now = nowMs ?? Date.now();
  if (!seeded) { seedSeen(dir, now); seeded = true; }
  const fresh = events.filter((e) => e.key && !archivedKeys.has(e.key));
  if (!fresh.length) return 0;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const fp = path.join(dir, `${new Date(now).toISOString().slice(0, 10)}.jsonl`);
    fs.appendFileSync(fp, fresh.map(({ held: _held, ...e }) => JSON.stringify(e)).join("\n") + "\n");
    fresh.forEach((e) => archivedKeys.add(e.key));
    if (archivedKeys.size > 100_000) archivedKeys.clear();
    return fresh.length;
  } catch (e: any) {
    console.error("[datacore] fda archive:", e?.message || e);
    return 0;
  }
}

export function gzipOldFdaDays(baseDir?: string, nowMs?: number): number {
  const dir = fdaDir(baseDir);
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

/** Archived event-dates, newest first (jsonl or jsonl.gz only) — same bounded
 *  read pattern as appStoreRankings.ts's listArchivedAppStoreDates, needed
 *  for refreshFdaCache's cold-cache-no-disk-backfill restore below. */
export function listArchivedFdaDates(baseDir?: string, limit = 90): string[] {
  let files: string[];
  try { files = fs.readdirSync(fdaDir(baseDir)); } catch { return []; }
  return files
    .map((f) => f.match(/^(\d{4}-\d{2}-\d{2})\.jsonl(\.gz)?$/))
    .filter((m): m is RegExpMatchArray => !!m)
    .map((m) => m[1])
    .sort()
    .reverse()
    .slice(0, limit);
}

/** Read one archived day back (plain or gz). */
export function readArchivedFdaDay(iso: string, baseDir?: string): FdaEvent[] {
  const dir = fdaDir(baseDir);
  for (const fp of [path.join(dir, `${iso}.jsonl`), path.join(dir, `${iso}.jsonl.gz`)]) {
    let text: string | null = null;
    try {
      text = fp.endsWith(".gz")
        ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
        : fs.readFileSync(fp, "utf8");
    } catch { continue; }
    const out: FdaEvent[] = [];
    for (const line of text.split("\n")) {
      if (!line) continue;
      try { out.push(JSON.parse(line)); } catch { continue; }
    }
    return out;
  }
  return [];
}

// ── Cache + poll ────────────────────────────────────────────────────────────

let cache: { at: number; events: FdaEvent[]; moreApprovals?: boolean } | null = null;
let polling = false;

export function latestFdaEvents(): { at: number; events: FdaEvent[]; moreApprovals?: boolean } | null {
  return cache;
}

/** Test-only: clears the module-level cache/dedup state so a test can
 *  exercise a genuine cold-boot scenario (same shape as appStoreRankings.ts's
 *  own `_resetAppStoreForTests`) instead of inheriting state from an earlier
 *  test in this same process. */
export function _resetFdaForTests(): void {
  cache = null;
  archivedKeys.clear();
  seeded = false;
}

export async function refreshFdaCache(fetchImpl: FetchFn = fetch as any, nowMs?: number, baseDir?: string): Promise<void> {
  try {
    const about: { moreApprovals?: boolean } = {};
    const events = await fetchFdaEvents(fetchImpl, nowMs, about);
    if (events.length) cache = { at: Date.now(), events, moreApprovals: about.moreApprovals };
    try { archiveFdaEvents(events, baseDir, nowMs); } catch {}
    try { gzipOldFdaDays(baseDir, nowMs); } catch {}
    // COLD-CACHE-NO-DISK-BACKFILL FIX (2026-09-15, same shape as
    // occVolume.ts/cftcCot.ts/appStoreRankings.ts's own "!cache && archived"
    // branch): the pre-fix `if (events.length || !cache) cache = ...` set
    // cache to an EMPTY, non-warming_up result the moment the live fetch
    // returned zero rows on a cold boot (both openFDA and Federal Register
    // failing/rate-limited at once) — silently masking a real transport
    // failure as "checked, nothing pending" instead of restoring the real
    // multi-week archive already on disk. Only ever fires when the live
    // fetch produced nothing AND cache is still unset; a live fetch that
    // succeeds always wins, and a transient empty fetch during steady state
    // (cache already populated) leaves the existing cache alone, both
    // unchanged from before.
    if (!cache) {
      const dates = listArchivedFdaDates(baseDir, 1);
      if (dates.length) {
        const restored = readArchivedFdaDay(dates[0], baseDir);
        if (restored.length) cache = { at: Date.now(), events: restored };
      }
    }
  } catch (e: any) {
    console.error("[datacore] fda refresh:", e?.message || e);
  }
}

/** 6h poll — both sources publish on daily-or-slower cycles; two requests
 *  per cycle sits far under the keyless 240/min + 1,000/day openFDA caps. */
export function bootFdaPoll(intervalMs = 6 * 60 * 60_000): void {
  if (polling) return;
  polling = true;
  refreshFdaCache();
  setInterval(() => { refreshFdaCache(); }, intervalMs).unref?.();
}
