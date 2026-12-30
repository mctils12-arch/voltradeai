/**
 * edgar13f.ts — SEC EDGAR 13F-HR (institutional holdings) pipeline.
 * Stream #2 of the DATA STREAM EXPANSION build order (directive 2026-07-05;
 * hypothesis + ladder path filed in research/open_questions.md BEFORE this
 * first pull, per Reasoning Standard #10).
 *
 * HYPOTHESIS (gate 2, not attempted here): new-position clustering by
 * capacity-constrained managers in small caps precedes 60-90d
 * outperformance. The 45-day filing lag is modeled honestly — holdings are
 * STALE when public; the signal, if any, is crowd formation, not news.
 *
 * ROOT VALIDATION LADDER gate 1 (DATA) status: parser built against two
 * real, live-fetched 13F-HR filings (2026-07-04) and every extracted field
 * hand-checked against the filed XML — see edgar13f.test.ts. This module
 * surfaces the feed as RAW as-filed records only, no predictive claim.
 *
 * FOCUSED-MANAGER CAP (explicit, never silent): filings with more than
 * FOCUSED_MAX_HOLDINGS positions are archived as summary-only records
 * (holdings table omitted, holdingsOmitted=true). This is the hypothesis,
 * not a shortcut — mega-manager tables are index-hugging noise for a
 * cluster signal that targets capacity-constrained names (EDGE DOCTRINE
 * #2: fish where whales can't), and they would dominate the archive's
 * bytes. The cap is stated in the manifest and in every summary record.
 *
 * Boundary: no imports from trading logic — pure fetch + parse + archive,
 * same shape as edgarForm4.ts. No API key; SEC fair-access UA + spacing.
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { gzipDayFile } from "./gzipDayFile";
import { archiveBaseDir } from "./datacoreArchive";
import { buildFilingHistoryPage, type FilingHistoryArchive, type FilingHistoryResponse } from "./filingHistoryPage";
import { parseFilingFeed, edgarCurrentFeedUrl } from "./edgarForm4";
import { resolveCacheItems } from "./cacheBackfill";
import { notePollOk, notePollFailed, notePollDocuments, noteSubmissionCheck, pollDocuments, pollUnreadError, describeStageError, type EdgarPollDocuments } from "./edgarPollHealth";
import { fetchEdgarFeed } from "./edgarFeedFetch";
import { trackSet } from "./heapDiag";
import { createFilingSeen } from "./filingSeen";

export const FOCUSED_MAX_HOLDINGS = 250;

export interface Holding13F {
  issuer: string | null;
  titleOfClass: string | null;
  cusip: string | null;
  /** As-filed value in USD (full dollars since the 2023-01 rule change —
   *  older filings used thousands; this pipeline only sees current ones). */
  value: number | null;
  shares: number | null;
  sharesType: string | null;       // SH | PRN
  putCall: string | null;          // "Put" | "Call" | null (equity)
  discretion: string | null;       // SOLE | SHARED | OTHER
}

export interface Parsed13FPrimary {
  managerCik: string | null;
  managerName: string | null;
  periodOfReport: string | null;   // normalized to YYYY-MM-DD
  submissionType: string | null;   // 13F-HR | 13F-HR/A
  entryTotal: number | null;       // summaryPage tableEntryTotal
  valueTotal: number | null;       // summaryPage tableValueTotal (USD)
  otherManagersCount: number | null;
  /** amendments only: "NEW HOLDINGS" (adds to an earlier filing) or "RESTATEMENT" (replaces it) */
  amendmentType?: string | null;
}

export interface Filing13F extends Parsed13FPrimary {
  accession: string;
  filedAt: string | null;
  cik: string;
  indexUrl: string;
  /** Full as-filed table for focused managers; null when entryTotal exceeds
   *  FOCUSED_MAX_HOLDINGS (summary-only record, holdingsOmitted=true). */
  holdings: Holding13F[] | null;
  holdingsOmitted: boolean;
  /** Only on rows the nightly completeness pass recovered: EDGAR's daily
   *  form index type, exact ("13F-HR" | "13F-HR/A"). */
  form?: string;
  /** Only on recovered rows: ISO time the pass fetched it. The row sits in
   *  that night's day file; filedAt is the index's filing date. */
  backfilledAt?: string;
  /** set only where `holdings` was cut to the largest: how many there were */
  holdingsTotal?: number;
}

// ── Namespace-tolerant XML helpers ──────────────────────────────────────────
// 13F documents prefix every tag (`<ns1:infoTable>`), unlike Form 4's bare
// ownership schema — the regexes accept an optional `prefix:` so the same
// parser handles both prefixed and unprefixed documents.

function nsTag(block: string, tag: string): string | null {
  const m = block.match(
    new RegExp(`<(?:[A-Za-z0-9_]+:)?${tag}[^>]*>([\\s\\S]*?)<\\/(?:[A-Za-z0-9_]+:)?${tag}>`, "i"),
  );
  if (!m) return null;
  const v = m[1].trim();
  return v.length ? v : null;
}

function nsBlocks(xml: string, tag: string): string[] {
  const out: string[] = [];
  const re = new RegExp(`<(?:[A-Za-z0-9_]+:)?${tag}[^>]*>([\\s\\S]*?)<\\/(?:[A-Za-z0-9_]+:)?${tag}>`, "gi");
  let m: RegExpExecArray | null;
  while ((m = re.exec(xml))) out.push(m[1]);
  return out;
}

function toNum(s: string | null): number | null {
  if (s == null) return null;
  const n = parseFloat(s.replace(/,/g, ""));
  return Number.isFinite(n) ? n : null;
}

function unescapeXml(s: string | null): string | null {
  if (s == null) return null;
  return s
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'");
}

/** EDGAR 13F dates are MM-DD-YYYY; normalize to ISO so records sort. */
export function normalize13FDate(s: string | null): string | null {
  if (!s) return null;
  const m = s.trim().match(/^(\d{2})-(\d{2})-(\d{4})$/);
  if (m) return `${m[3]}-${m[1]}-${m[2]}`;
  return /^\d{4}-\d{2}-\d{2}$/.test(s.trim()) ? s.trim() : s.trim();
}

/** Parses primary_doc.xml (<edgarSubmission>, thirteenffiler schema). */
export function parse13FPrimaryDoc(xml: string): Parsed13FPrimary {
  const filerBlock = nsTag(xml, "filer") || "";
  const managerBlock = nsTag(xml, "filingManager") || "";
  const summaryBlock = nsTag(xml, "summaryPage") || "";
  return {
    managerCik: nsTag(filerBlock, "cik"),
    managerName: unescapeXml(nsTag(managerBlock, "name")),
    periodOfReport: normalize13FDate(nsTag(xml, "periodOfReport")),
    submissionType: nsTag(xml, "submissionType"),
    entryTotal: toNum(nsTag(summaryBlock, "tableEntryTotal")),
    valueTotal: toNum(nsTag(summaryBlock, "tableValueTotal")),
    otherManagersCount: toNum(nsTag(summaryBlock, "otherIncludedManagersCount")),
    amendmentType: nsTag(xml, "amendmentType"),
  };
}

/** Parses the information-table XML (<informationTable> of <infoTable>s). */
export function parse13FInfoTable(xml: string, maxEntries = FOCUSED_MAX_HOLDINGS): Holding13F[] {
  const out: Holding13F[] = [];
  for (const block of nsBlocks(xml, "infoTable")) {
    if (out.length >= maxEntries) break;
    const shrsBlock = nsTag(block, "shrsOrPrnAmt") || "";
    out.push({
      issuer: unescapeXml(nsTag(block, "nameOfIssuer")),
      titleOfClass: unescapeXml(nsTag(block, "titleOfClass")),
      cusip: nsTag(block, "cusip"),
      value: toNum(nsTag(block, "value")),
      shares: toNum(nsTag(shrsBlock, "sshPrnamt")),
      sharesType: nsTag(shrsBlock, "sshPrnamtType"),
      putCall: nsTag(block, "putCall"),
      discretion: nsTag(block, "investmentDiscretion"),
    });
  }
  return out;
}

/** Picks {primary, info} XML names from a filing's index.json directory.
 *  primary_doc.xml is the EDGAR-standard name; the information table is
 *  whatever other .xml the filer uploaded (custom names are the norm —
 *  "2026qtr2submissionapr2026.xml", "13F_ATMOS_6_30_26.xml"). */
export function pick13FDocNames(indexJson: any): { primary: string | null; info: string | null } {
  const items: any[] = indexJson?.directory?.item || [];
  const xmls = items.map((it) => String(it.name || "")).filter((n) => /\.xml$/i.test(n));
  const primary = xmls.find((n) => /primary_doc\.xml$/i.test(n)) || null;
  const others = xmls.filter((n) => n !== primary);
  const info = others.find((n) => /info/i.test(n)) || others[0] || null;
  return { primary, info };
}

// ── Live fetch (injectable for tests; SEC fair-access spacing) ─────────────

const SEC_UA = { "User-Agent": "voltradeai-datacore/1.0 (research@voltradeai.com)" };
type FetchBody = { getReader(): { read(): Promise<{ done: boolean; value?: Uint8Array }>; cancel(): Promise<unknown> } };
type FetchFn = (url: string, init?: any) => Promise<{ ok: boolean; status: number; text(): Promise<string>; body?: FetchBody | null }>;

/** A response's text, read no further than `maxBytes`: the download is
 *  cancelled there. A response with no readable body (a test's stub) is read
 *  whole and cut. */
export async function readTextCapped(
  r: { text(): Promise<string>; body?: FetchBody | null },
  maxBytes: number,
): Promise<string> {
  const reader = r.body?.getReader?.();
  if (!reader) return (await r.text()).slice(0, maxBytes);
  const dec = new TextDecoder("utf-8");
  let out = "";
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      const room = maxBytes - got;
      out += dec.decode(value.byteLength > room ? value.subarray(0, room) : value, { stream: true });
      got += value.byteLength;
      if (got >= maxBytes) {
        await reader.cancel().catch(() => {});
        break;
      }
    }
  }
  return out + dec.decode();
}

/** What a 13F reader passes with a request: `maxBytes` asks for no more than
 *  that much of the answer. */
export interface GetTextOptions { maxBytes?: number }
export type GetText13F = (url: string, opts?: GetTextOptions) => Promise<string>;

async function fetchText(fetchImpl: FetchFn, url: string, opts?: GetTextOptions): Promise<string> {
  const r = await fetchImpl(url, { headers: SEC_UA, signal: AbortSignal.timeout(15000) as any });
  if (!r.ok) throw Object.assign(new Error(`${url} -> ${r.status}`), { status: r.status });
  return opts?.maxBytes ? readTextCapped(r, opts.maxBytes) : r.text();
}

export type Filing13FDocs = Parsed13FPrimary & Pick<Filing13F, "holdings" | "holdingsOmitted">;

/** Which of EDGAR's two copies of a filing a row was read from. */
export type Filing13FVia = "listing" | "submission";

/** How much of a filing's submission text the fallback reads. The text holds
 *  every document of the filing in one file, and a large manager's information
 *  table runs to tens of megabytes; the primary document comes first and a
 *  table within the focused cap (FOCUSED_MAX_HOLDINGS rows, about 0.2 MB) ends
 *  well inside this. */
export const SUBMISSION_MAX_BYTES = 2 * 1024 * 1024;

/** The accession ("0001762716-26-000003") of a filing directory URL ending in
 *  ".../000176271626000003/"; null when the URL is not one. */
export function accessionOfFilingDir(base: string): string | null {
  const m = base.match(/\/(\d{10})(\d{2})(\d{6})\/$/);
  return m ? `${m[1]}-${m[2]}-${m[3]}` : null;
}

/** The two 13F documents held inside a filing's complete submission text
 *  (`<accession>.txt`), found by what each `<XML>` block IS (an
 *  `edgarSubmission`, an `informationTable`), never by a file name or a
 *  `<TYPE>` line. `whole` is false when the text was cut before its end. */
export function docs13FFromSubmission(text: string): { primary: string | null; info: string | null; whole: boolean } {
  let primary: string | null = null;
  let info: string | null = null;
  for (const doc of text.split(/<DOCUMENT>/i).slice(1)) {
    const m = doc.match(/<XML>\s*([\s\S]*?)\s*<\/XML>/i);
    if (!m) continue;
    if (primary === null && /<(?:[A-Za-z0-9_]+:)?edgarSubmission[\s>]/.test(m[1])) primary = m[1];
    else if (info === null && /<(?:[A-Za-z0-9_]+:)?informationTable[\s>]/.test(m[1])) info = m[1];
  }
  return { primary, info, whole: /<\/SEC-DOCUMENT>\s*$/i.test(text) };
}

/** The record of a filing from its primary document and its information
 *  table's XML (`infoXml()` is asked only when the table is to be kept). */
async function docsFromParts(primaryXml: string, infoXml: () => Promise<string | null>): Promise<Filing13FDocs> {
  const head = parse13FPrimaryDoc(primaryXml);
  let omit = (head.entryTotal ?? 0) > FOCUSED_MAX_HOLDINGS;
  let holdings: Holding13F[] | null = null;
  if (!omit) {
    const xml = await infoXml();
    if (xml != null) {
      holdings = parse13FInfoTable(xml);
      // [REPAIR 2026-07-05, audit defect #10a] null entryTotal + a parse
      // that HITS the cap means the table may have been truncated — the
      // never-silent cap doctrine requires marking it, not shipping 250
      // rows that look complete. Treated as over-cap: summary-only.
      if (head.entryTotal == null && holdings.length >= FOCUSED_MAX_HOLDINGS) {
        omit = true;
        holdings = null;
      }
    }
  }
  return { ...head, holdings, holdingsOmitted: omit };
}

/** One filing's record read from its submission text (the first
 *  SUBMISSION_MAX_BYTES of it). null when the whole text holds no primary
 *  document. Throws when the cut fell before a document the record needs:
 *  a table that is to be kept is never returned in part. */
export async function docs13FFromSubmissionText(text: string): Promise<Filing13FDocs | null> {
  const { primary, info, whole } = docs13FFromSubmission(text);
  if (!primary) {
    if (!whole) throw new Error("no primary document in the part read");
    return null;
  }
  const docs = await docsFromParts(primary, async () => {
    if (info != null || whole) return info;
    // the table did not end inside the part read
    if (parse13FPrimaryDoc(primary).entryTotal != null) throw new Error("the information table did not end in the part read");
    return null;
  });
  // a table cut off under a primary document that states no row count: its
  // size is unknown, so the record is summary-only (the cap doctrine above)
  if (!whole && info == null && docs.holdings == null && !docs.holdingsOmitted) return { ...docs, holdingsOmitted: true };
  return docs;
}

const is404 = (e: unknown): boolean => {
  const status = (e as { status?: unknown } | null)?.status;
  if (typeof status === "number") return status === 404;
  return / -> 404$/.test(String((e as { message?: unknown } | null)?.message ?? ""));
};

/** One filing's parsed documents and which copy they were read from. `base`
 *  is the filing's EDGAR directory, ending in "/".
 *
 *  The directory listing (`index.json`) first: the primary doc, and the
 *  information table unless the focused-manager cap omits it. Rows read that
 *  way are unchanged.
 *
 *  [PIPELINE 2026-11-24, open_questions.md (ai2)] EDGAR publishes the listing
 *  later than the filing. Measured on production 2026-11-24 13:37Z (08:37 ET):
 *  3 of the 23 13F filings on the feed page answered 404 for `index.json` and
 *  the live poll skipped them (the same hole KNOWN BROKEN #61 closed for
 *  Form 4 the evening before). When the listing answers 404, the filing is
 *  read from its submission text, which is named by the accession alone and
 *  holds both documents. Any other failure of the listing (a timeout, a 403
 *  or 429 refusal) is thrown as before and not asked a second way. */
export async function read13FFiling(
  base: string,
  getText: GetText13F,
): Promise<{ doc: Filing13FDocs | null; via: Filing13FVia }> {
  let names: { primary: string | null; info: string | null };
  try {
    names = pick13FDocNames(JSON.parse(await getText(`${base}index.json`)));
  } catch (e) {
    const accession = accessionOfFilingDir(base);
    if (!is404(e) || !accession) throw e;
    const text = await getText(`${base}${accession}.txt`, { maxBytes: SUBMISSION_MAX_BYTES });
    return { doc: await docs13FFromSubmissionText(text), via: "submission" };
  }
  const { primary, info } = names;
  if (!primary) return { doc: null, via: "listing" };
  const doc = await docsFromParts(await getText(`${base}${primary}`), async () => (info ? getText(`${base}${info}`) : null));
  return { doc, via: "listing" };
}

/** One filing's parsed documents; null when the filing has no primary doc.
 *  Shared by the 15-minute poll and the nightly completeness pass
 *  (edgar13fCompleteness.ts), so a recovered row is parsed exactly as a live one. */
export async function fetch13FFilingDocs(base: string, getText: GetText13F): Promise<Filing13FDocs | null> {
  return (await read13FFiling(base, getText)).doc;
}

/** At most one filing a poll reads from its listing is read a second time
 *  from its submission text, and the two records compared: the fallback
 *  reader checked against EDGAR's own other copy, on live filings
 *  (edgarPollHealth.ts `submission_check`). A filing is compared once. */
const comparedFilings = new Set<string>();
const COMPARED_MAX = 2000;
trackSet("edgar13f.comparedFilings", comparedFilings);

async function compareWithSubmission(entry: { accession: string; indexUrl: string }, listed: Filing13FDocs, getText: GetText13F): Promise<void> {
  if (comparedFilings.size >= COMPARED_MAX) comparedFilings.clear();
  comparedFilings.add(entry.accession);
  try {
    const base = entry.indexUrl.replace(/[^/]+$/, "");
    const text = await getText(`${base}${entry.accession}.txt`, { maxBytes: SUBMISSION_MAX_BYTES });
    const other = await docs13FFromSubmissionText(text);
    const same = JSON.stringify(other) === JSON.stringify(listed);
    noteSubmissionCheck("filings13f", same ? "agree" : "disagree");
    if (!same) console.error("[datacore] edgar13f: the submission text and the listing read differently for", entry.accession);
  } catch (e) {
    noteSubmissionCheck("filings13f", "unread");
  }
}

/** Fetches the N most recent 13F-HR filings, parsed. Three requests per
 *  filing (index.json, primary doc, info table), or two when the listing is
 *  not published (index.json, the submission text), with spacing — well under
 *  the 10 req/s fair-access ceiling. One filing a poll, at most, is read a
 *  second time from its submission text as a check (compareWithSubmission). */
export async function fetchLatest13FFilings(
  limit: number,
  fetchImpl: FetchFn = fetch as any,
  delayMs = 200,
): Promise<Filing13F[]> {
  const feedUrl = edgarCurrentFeedUrl("13F-HR", limit * 2);
  const feedXml = await fetchEdgarFeed(fetchImpl, feedUrl, SEC_UA, "filings13f");
  const entries = parseFilingFeed(feedXml).slice(0, limit);
  const docs: EdgarPollDocuments = {
    at: new Date().toISOString(), candidates: entries.length, returned: 0, skipped: 0, failed: 0, first_error: null,
    via_submission: 0,
  };
  const out: Filing13F[] = [];
  let comparedThisPoll = false;
  for (const entry of entries) {
    // what the filing's reader asked for last, in the poller's own words: the
    // information table's file name is the filer's and is never reported
    let stage = "index.json";
    const getText: GetText13F = (url, opts) => {
      stage = stageOf13FUrl(url);
      return fetchText(fetchImpl, url, opts);
    };
    try {
      const { doc, via } = await read13FFiling(entry.indexUrl.replace(/[^/]+$/, ""), getText);
      if (!doc) {
        docs.skipped++;
      } else {
        out.push({
          ...doc,
          accession: entry.accession,
          filedAt: entry.filedAt,
          cik: entry.cik || doc.managerCik || "",
          indexUrl: entry.indexUrl,
        });
        docs.returned++;
        if (via === "submission") docs.via_submission = (docs.via_submission ?? 0) + 1;
        else if (!comparedThisPoll && !comparedFilings.has(entry.accession)) {
          comparedThisPoll = true;
          await compareWithSubmission(entry, doc, (url, opts) => fetchText(fetchImpl, url, opts));
        }
      }
    } catch (e) {
      // one malformed filing never kills the batch; it is counted, and the
      // first one's error is kept ([PIPELINE 2026-11-24], edgarPollHealth.ts)
      docs.failed++;
      if (docs.first_error === null) docs.first_error = describeStageError(stage, e);
    }
    if (delayMs > 0) await new Promise((res) => setTimeout(res, delayMs));
  }
  notePollDocuments("filings13f", docs);
  return out;
}

/** Which of a 13F filing's requests a URL is. */
export function stageOf13FUrl(url: string): string {
  if (/\/index\.json$/i.test(url)) return "index.json";
  if (/\/\d{10}-\d{2}-\d{6}\.txt$/i.test(url)) return "submission text";
  if (/\/primary_doc\.xml$/i.test(url)) return "primary_doc.xml";
  return "information table";
}

// ── Archive (COLLECT-EVERYTHING: append-only JSONL day-files, dedup by
// accession, old days gzipped — identical lifecycle to <archive>/filings/) ──

// [REPAIR 2026-11-16] "already archived?" is answered from the day files
// themselves (filingSeen.ts), from the filing's own filed date forward —
// not from a set rebuilt out of today's and yesterday's files, which
// re-appended older rows still on EDGAR's feed page after every restart.
const archiveSeen = createFilingSeen();
trackSet("edgar13f.archivedAccessions", archiveSeen); // memory audit 2026-11-03 A0
export const _filings13fSeenForTests = archiveSeen;

function filings13fDir(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "filings13f");
}

export function archive13FFilings(filings: Filing13F[], baseDir?: string, nowMs?: number): number {
  const dir = filings13fDir(baseDir);
  const now = nowMs ?? Date.now();
  const fresh = archiveSeen.selectFresh(dir, filings, now);
  if (!fresh.length) return 0;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const fp = path.join(dir, `${new Date(now).toISOString().slice(0, 10)}.jsonl`);
    fs.appendFileSync(fp, fresh.map((f) => JSON.stringify(f)).join("\n") + "\n");
    archiveSeen.noteAppended(dir, fresh.map((f) => f.accession), now);
    return fresh.length;
  } catch (e: any) {
    console.error("[datacore] filings13f archive:", e?.message || e);
    return 0;
  }
}

export function gzipOld13FDays(baseDir?: string, nowMs?: number): number {
  const dir = filings13fDir(baseDir);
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

/** Reads archived 13F filings for the last N days (newest first), with
 *  holdings tables stripped to `topHoldings` rows by value — the full
 *  table stays on disk; API payloads stay bounded. */
export function read13FHistory(
  days = 30, baseDir?: string, nowMs?: number, maxFilings = 500, topHoldings = 25,
): Filing13F[] {
  const dir = filings13fDir(baseDir);
  const now = nowMs ?? Date.now();
  const out: Filing13F[] = [];
  const seen = new Set<string>();
  for (let d = 0; d < days && out.length < maxFilings; d++) {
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
          const f: Filing13F = JSON.parse(line);
          if (!f.accession || seen.has(f.accession)) continue;
          seen.add(f.accession);
          out.push(trimHoldings(f, topHoldings));
        } catch {}
      }
    }
  }
  out.sort((a, b) => String(b.filedAt || "").localeCompare(String(a.filedAt || "")));
  return out.slice(0, maxFilings);
}

export function trimHoldings(f: Filing13F, top = 25): Filing13F {
  if (!f.holdings || f.holdings.length <= top) return f;
  const sorted = [...f.holdings].sort((a, b) => (b.value ?? 0) - (a.value ?? 0));
  return { ...f, holdings: sorted.slice(0, top), holdingsTotal: f.holdingsTotal ?? f.holdings.length };
}

// ── Windowed + paged history (2026-11-12) — the honest reader behind
// /api/data/filings13f/history and the keyed /api/v1/data/13f-holdings-history.
// read13FHistory above (newest-N within `days`) stays for the cold-cache
// backfill, but it is no longer what a route labels with `days`: live on
// production in the Q3 season (Nov 14 deadline), `?days=120` returned 500
// filings spanning TWO archive days (2026-11-09..11-10) with no marker. The
// contract (whole archive days atomic, `covered`/`truncated`/`next`) lives in
// server/filingHistoryPage.ts, shared with the Form 4 archive. ──────────────

/** Oldest 13F archive day. The 15-minute poll keeps the 40 newest filings a
 *  poll, which falls short on deadline days (measured 2026-11-19: 27% of
 *  2026-11-16); edgar13fCompleteness.ts recovers the rest from EDGAR's index. */
export const FILINGS13F_ARCHIVE_START = "2026-07-05";
/** Default and maximum filings per page (read13FHistory's pre-existing cap,
 *  now reported instead of hidden — a 250-holding filing is ~40 KB). */
export const FILINGS13F_HISTORY_MAX_FILINGS = 500;
/** Legacy `?days=` lookback cap (unchanged from the routes' original 120-day
 *  bound — 13F's quarterly cadence means 90 days can miss a manager's only filing). */
export const FILINGS13F_HISTORY_MAX_DAYS = 120;
/** Widest [from, to] span scanned in one request. */
export const FILINGS13F_HISTORY_MAX_SPAN_DAYS = 400;

/** `topHoldings` is the per-filing holdings trim applied to every row served
 *  (archived AND live): 25 for the RAW /data page's display, FOCUSED_MAX_HOLDINGS
 *  for the keyed mirror so it never disagrees with /api/v1/data/13f-holdings. */
export function filings13fHistoryArchive(topHoldings: number, baseDir?: string): FilingHistoryArchive<Filing13F> {
  return {
    dir: filings13fDir(baseDir),
    archiveStart: FILINGS13F_ARCHIVE_START,
    maxFilings: FILINGS13F_HISTORY_MAX_FILINGS,
    maxDays: FILINGS13F_HISTORY_MAX_DAYS,
    defaultDays: 30,
    maxSpanDays: FILINGS13F_HISTORY_MAX_SPAN_DAYS,
    project: (f) => trimHoldings(f, topHoldings),
  };
}

/** One page of the 13F archive for the RAW preview route (topHoldings 25) and
 *  the keyed v1 mirror (FOCUSED_MAX_HOLDINGS); the live poll cache is merged on
 *  top only when the page ends today. `live` defaults to the module's own cache. */
export function filings13fHistoryPage(
  query: Record<string, unknown>,
  topHoldings: number,
  baseDir?: string,
  nowMs?: number,
  live: readonly Filing13F[] | null = latest13FFilings()?.filings ?? null,
): FilingHistoryResponse<Filing13F> {
  return buildFilingHistoryPage(query, filings13fHistoryArchive(topHoldings, baseDir), live, nowMs);
}

// ── In-memory cache + poll loop (eager boot, KNOWN BROKEN #9 lesson) ───────

let cache: { at: number; filings: Filing13F[] } | null = null;
let polling = false;

export function latest13FFilings(): { at: number; filings: Filing13F[] } | null {
  return cache;
}

/** Reconstructs a cache-shaped filings list from the on-disk filings13f
 *  archive — used to backfill a cold cache when a boot's live poll throws
 *  (SEC EDGAR transient outage / feed-fetch failure) or comes back with
 *  zero filings before any cache exists. Same cold-cache-no-disk-backfill
 *  fix already shipped for edgarForm4.ts/sec8kEarnings.ts's identically-
 *  shaped backfill helpers — closes the same gap for the 13F root, found
 *  by the 2026-09-15 audit of the datacore modules that audit hadn't yet
 *  checked (research/open_questions.md, cold-cache-no-disk-backfill table). */
export function backfill13FFromArchive(baseDir?: string, nowMs?: number, days = 5, limit = 40): Filing13F[] {
  return read13FHistory(days, baseDir, nowMs, limit);
}

export async function refresh13FCache(limit = 40, fetchImpl: FetchFn = fetch as any, delayMs = 200): Promise<void> {
  try {
    const filings = await fetchLatest13FFilings(limit, fetchImpl, delayMs);
    const next = resolveCacheItems(cache !== null, filings, () => backfill13FFromArchive());
    if (next) cache = { at: Date.now(), filings: next };
    let archived = 0;
    try { archived = archive13FFilings(filings); } catch {}
    // [PIPELINE 2026-11-24] a poll that asked for 13F documents and read none
    // is a failed poll (the Form 4 rule of the same day, edgarPollHealth.ts)
    const unread = pollUnreadError("13F filings", pollDocuments("filings13f"));
    if (unread) notePollFailed("filings13f", unread);
    else notePollOk("filings13f", archived);
    try { gzipOld13FDays(); } catch {}
  } catch (e: any) {
    console.error("[datacore] edgar13f refresh:", e?.message || e);
    notePollFailed("filings13f", e);
    const next = resolveCacheItems(cache !== null, [], () => backfill13FFromArchive());
    if (next) cache = { at: Date.now(), filings: next };
  }
}

export function _reset13FCacheForTests(): void {
  cache = null;
  comparedFilings.clear();
}

/** 15-min poll: outside 13F season the feed is a trickle; at the quarterly
 *  deadline burst (Feb/May/Aug/Nov 14) 40 filings x 96 polls/day keeps up
 *  with the small-manager tail this pipeline targets. */
export function boot13FPoll(intervalMs = 15 * 60_000): void {
  if (polling) return;
  polling = true;
  refresh13FCache();
  setInterval(() => { refresh13FCache(); }, intervalMs).unref?.();
}
