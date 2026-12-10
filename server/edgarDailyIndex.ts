// EDGAR DAILY INDEX READER — one reader for "the day's filings by form type",
// shared by the Form 4 and 13F completeness passes.
//
// WHY ([REPAIR] 2026-12-10). For 2026-12-07, 12-08 and 12-09 EDGAR published
// `company.<yyyymmdd>.idx` (and `index.<yyyymmdd>.json`) in
// Archives/edgar/daily-index/2026/QTR4/ but not `form.<yyyymmdd>.idx`,
// `master.` or `crawler.` (listing read 2026-12-10 12:13Z; the form index for
// 12-01..12-04 was posted at about 22:02 ET each evening, the company index
// for 12-07..12-09 at about 22:07 ET). Both completeness passes read only the
// form index, so the 13F pass stopped with "EDGAR refused requests" (three
// weekdays in a row without it) and the Form 4 pass recorded the three days
// as "no index" while reporting ok.
//
// WHAT. `readDailyIndex` reads the form index and, only when EDGAR's own
// storage answers that the file does not exist, the company index for the
// same day. Both are parsed to the SAME row shape. Measured 2026-12-10 on
// 2026-12-01, the day both exist: 4,784 rows each, the same set of
// (form, CIK, accession) and of (form, company); the first-listed CIK per
// accession of forms 4/4/A (490) and 13F-HR/13F-HR/A (11) is identical
// (server/edgarDailyIndex.test.ts proves it on fixtures cut from the files).
//
// WHY THE COMPANY INDEX AND NOT index.<day>.json. The JSON is structured
// (cik, companyName, formType, dateFiled, fileName per row) and would need no
// column parsing, but it does not exist for any day the form index exists
// (12-01..12-04 have none), so it cannot be proven equal to the form index;
// the company index can be, on 12-01. One fallback, the provable one.
//
// HOW AN ANSWER IS READ. EDGAR's archive answers a file that does not exist
// with 404, or with 403 and its storage's XML body
// `<Error><Code>AccessDenied</Code>...` (seen 2026-12-10 for
// form.20261209.idx). Its fair-access block is a 403 HTML page ("Request Rate
// Threshold Exceeded" / "Undeclared Automated Tool") and its rate limit is
// 429. A 403 that is neither is "unclear" and the callers keep their old
// rule for it (several in a row = refused).

import type { CompletenessFetch } from "./edgarForm4Completeness";

export type IndexSource = "form" | "company";

/** One line of a daily index: one filer of one filing. */
export interface DailyIndexRow {
  /** EDGAR's exact form type */
  form: string;
  company: string;
  /** the filer's CIK as the index prints it (no zero padding) */
  cik: string;
  /** YYYY-MM-DD */
  filedAt: string;
  accession: string;
  /** edgar/data/<cik>/<accession>.txt */
  fileName: string;
}

function indexDir(day: string): { dir: string; stamp: string } {
  const [y, m, d] = day.split("-");
  const quarter = Math.floor((Number(m) - 1) / 3) + 1;
  return { dir: `https://www.sec.gov/Archives/edgar/daily-index/${y}/QTR${quarter}/`, stamp: `${y}${m}${d}` };
}

/** URL of EDGAR's daily index by form type for a YYYY-MM-DD day. */
export function formIndexUrl(day: string): string {
  const { dir, stamp } = indexDir(day);
  return `${dir}form.${stamp}.idx`;
}

/** URL of EDGAR's daily index by company name for a YYYY-MM-DD day. */
export function companyIndexUrl(day: string): string {
  const { dir, stamp } = indexDir(day);
  return `${dir}company.${stamp}.idx`;
}

// The three right-hand columns are the same in both layouts: CIK, Date Filed,
// File Name (the header's own order). Everything left of the CIK is the form
// type and the company name, in the order the header names them.
const TAIL = /^(.*?)\s+(\d{1,10})\s+(\d{8})\s+(edgar\/data\/\d+\/(\d{10}-\d{2}-\d{6})\.txt)\s*$/;

/** The column header a daily index declares, e.g. "Form Type   Company Name ...". */
function columnHeader(lines: string[]): { line: string; at: number } | null {
  for (let i = 0; i < lines.length && i < 40; i++) {
    if (/^(Form Type|Company Name)\s/.test(lines[i])) return { line: lines[i], at: i };
  }
  return null;
}

function row(form: string, company: string, m: RegExpExecArray): DailyIndexRow {
  const d = m[3];
  return {
    form, company, cik: m[2],
    filedAt: `${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6, 8)}`,
    accession: m[5], fileName: m[4],
  };
}

/** Rows of `form.<day>.idx` ("Daily Index of EDGAR Dissemination Feed by Form
 *  Type"; columns Form Type, Company Name, CIK, Date Filed, File Name). The
 *  data lines do not sit under the header's column starts (the form type is
 *  padded wider), so the form type is what precedes the first run of two or
 *  more spaces; form types themselves hold single spaces ("SC 13E3/A"). */
export function parseFormIndex(text: string): DailyIndexRow[] {
  const lines = text.split("\n");
  const head = columnHeader(lines);
  // a body cut without its header is read the way the passes always read it;
  // a header naming another column order is not this layout
  if (head && !head.line.startsWith("Form Type")) return [];
  const out: DailyIndexRow[] = [];
  for (let i = head ? head.at + 1 : 0; i < lines.length; i++) {
    const m = TAIL.exec(lines[i]);
    if (!m) continue;
    const left = m[1];
    const cut = left.search(/\s{2,}/);
    if (cut <= 0) continue;
    out.push(row(left.slice(0, cut).trim(), left.slice(cut).trim(), m));
  }
  return out;
}

/** Rows of `company.<day>.idx` ("Daily Index of EDGAR Dissemination Feed by
 *  Company Name"; columns Company Name, Form Type, CIK, Date Filed, File
 *  Name). Company names hold runs of spaces, so the split is the header's
 *  own column start of "Form Type" (62 in every file read), which the data
 *  lines sit under. */
export function parseCompanyIndex(text: string): DailyIndexRow[] {
  const lines = text.split("\n");
  const head = columnHeader(lines);
  if (!head || !head.line.startsWith("Company Name")) return [];
  const formAt = head.line.indexOf("Form Type");
  if (formAt <= 0) return [];
  const out: DailyIndexRow[] = [];
  for (let i = head.at + 1; i < lines.length; i++) {
    const m = TAIL.exec(lines[i]);
    if (!m) continue;
    const left = m[1];
    if (left.length <= formAt || left[formAt - 1] !== " ") continue; // not under the header: not a row we can split honestly
    const form = left.slice(formAt).trim();
    if (!form) continue;
    out.push(row(form, left.slice(0, formAt).trim(), m));
  }
  return out;
}

/** One filing per accession among `forms` (exact form types), keeping the
 *  first filer the index lists for it (its directory). */
export function filingsOfForms<F extends string>(rows: DailyIndexRow[], forms: readonly F[]): Array<{ accession: string; form: F; cik: string; filedAt: string }> {
  const want = new Set<string>(forms);
  const seen = new Set<string>();
  const out: Array<{ accession: string; form: F; cik: string; filedAt: string }> = [];
  for (const r of rows) {
    if (!want.has(r.form) || seen.has(r.accession)) continue;
    seen.add(r.accession);
    out.push({ accession: r.accession, form: r.form as F, cik: r.cik, filedAt: r.filedAt });
  }
  return out;
}

/** The detail-line part naming where the days were read from:
 *  "; index: form 2" / "; index: company 3" / "; index: form 1, company 3". */
export function indexSourcesDetail(sources: Record<IndexSource, number>): string {
  const parts = (["form", "company"] as const).filter((s) => sources[s] > 0).map((s) => `${s} ${sources[s]}`);
  return parts.length ? `; index: ${parts.join(", ")}` : "";
}

// ── reading one day ─────────────────────────────────────────────────────────

/** How EDGAR answered one index file. */
export type IndexAnswer = "missing" | "refused" | "unclear";

const MISSING_BODY = /<Code>\s*(AccessDenied|NoSuchKey)\s*<\/Code>/;
const BLOCK_BODY = /Request Rate Threshold Exceeded|Undeclared Automated Tool|exceeded the SEC's? (?:maximum )?(?:allowable )?request rate/i;

/** A non-2xx answer to an index read. 404, or 403 with the archive storage's
 *  own "no such object" XML, is a file that does not exist; 429 or EDGAR's
 *  fair-access page is a refusal; any other 403 is unclear. Anything else is
 *  not an answer about the file (the caller treats it as a failed read). */
export function classifyIndexAnswer(status: number, body: string): IndexAnswer | null {
  if (status === 404) return "missing";
  if (status === 429) return "refused";
  if (status !== 403) return null;
  if (BLOCK_BODY.test(body)) return "refused";
  if (MISSING_BODY.test(body)) return "missing";
  return "unclear";
}

export type DailyIndexRead =
  | { kind: "ok"; source: IndexSource; rows: DailyIndexRow[] }
  /** neither index exists: a day EDGAR was closed, or not published yet */
  | { kind: "missing"; detail: string }
  /** EDGAR's rate limit or fair-access block */
  | { kind: "refused"; detail: string }
  /** 403 that is neither a missing file nor the block page */
  | { kind: "unclear"; detail: string }
  /** network failure, timeout, or another status */
  | { kind: "error"; detail: string };

const SEC_UA = { "User-Agent": "voltradeai-datacore/1.0 (research@voltradeai.com)" };
const sleep = (ms: number) => new Promise<void>((res) => { setTimeout(res, ms); });

type FileRead = { ok: true; text: string } | { ok: false; answer: IndexAnswer | null; detail: string };

async function readFile(fetchImpl: CompletenessFetch, url: string, timeoutMs: number): Promise<FileRead> {
  try {
    const r = await fetchImpl(url, { headers: SEC_UA, signal: AbortSignal.timeout(timeoutMs) });
    if (r.ok) return { ok: true, text: await r.text() };
    let body = "";
    try { body = (await r.text()).slice(0, 2000); } catch (e) {
      body = ""; // an unreadable error body classifies by status alone
      console.error("[datacore] daily index error body unreadable:", e instanceof Error ? e.message : e);
    }
    return { ok: false, answer: classifyIndexAnswer(r.status, body), detail: `${url} -> ${r.status}` };
  } catch (e) {
    return { ok: false, answer: null, detail: `${url} -> ${(e instanceof Error ? e.message : String(e)).slice(0, 120)}` };
  }
}

/** The day's filings, from the form index or, when EDGAR says that file does
 *  not exist, from the company index. At most two requests; `pauseMs` is
 *  waited between them. */
export async function readDailyIndex(
  fetchImpl: CompletenessFetch,
  day: string,
  opts: { timeoutMs?: number; pauseMs?: number } = {},
): Promise<DailyIndexRead> {
  const timeoutMs = opts.timeoutMs ?? 60_000;
  const form = await readFile(fetchImpl, formIndexUrl(day), timeoutMs);
  if (form.ok) return { kind: "ok", source: "form", rows: parseFormIndex(form.text) };
  if (form.answer === "refused") return { kind: "refused", detail: form.detail };
  if (form.answer === "unclear") return { kind: "unclear", detail: form.detail };
  if (form.answer === null) return { kind: "error", detail: form.detail };
  if ((opts.pauseMs ?? 0) > 0) await sleep(opts.pauseMs as number);
  const company = await readFile(fetchImpl, companyIndexUrl(day), timeoutMs);
  if (company.ok) return { kind: "ok", source: "company", rows: parseCompanyIndex(company.text) };
  if (company.answer === "refused") return { kind: "refused", detail: company.detail };
  if (company.answer === "missing") return { kind: "missing", detail: `${form.detail}; ${company.detail}` };
  if (company.answer === "unclear") return { kind: "unclear", detail: company.detail };
  return { kind: "error", detail: company.detail };
}
