// [REPAIR] 2026-12-10 — EDGAR published no form.<day>.idx for 2026-12-07,
// 12-08 and 12-09 (only company.<day>.idx and index.<day>.json), and the 13F
// completeness pass stopped every morning with "EDGAR refused requests".
//
// Fixtures in __fixtures__/edgar_daily_index/ are cut from EDGAR's real files
// (public SEC data), header lines kept, rows kept whole and in file order:
//   form.20261201.idx    https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/form.20261201.idx
//   company.20261201.idx https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/company.20261201.idx
//   company.20261209.idx https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/company.20261209.idx
// The 12-01 pair holds the same 21 accessions (every 13F-HR/13F-HR/A of the
// day, Form 4s with several filers, 4/As, "SC 13E3/A" with a space in the
// form type). On the WHOLE files (4,784 rows each, read 2026-12-10) the two
// layouts gave the same set of (form, CIK, accession) and (form, company),
// and the same first-listed filer for all 490 Form 4/4A and 11 13F filings.
// The 403 body below is EDGAR's answer for form.20261209.idx on 2026-12-10.

import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import { fileURLToPath } from "url";
import {
  classifyIndexAnswer,
  companyIndexUrl,
  filingsOfForms,
  formIndexUrl,
  indexSourcesDetail,
  parseCompanyIndex,
  parseFormIndex,
  readDailyIndex,
} from "./edgarDailyIndex";
import { run13FCompleteness, ledger13FSummary, FILINGS13F_COMPLETENESS_NO_INDEX_STOP, type Ledger13F } from "./edgar13fCompleteness";
import { runForm4Completeness, runForm4Refill, FORM4_REFILL_MAX_ATTEMPTS, type CompletenessFetch, type DayLedger } from "./edgarForm4Completeness";

const here = path.dirname(fileURLToPath(import.meta.url));
const fixture = (name: string) => fs.readFileSync(path.join(here, "__fixtures__", "edgar_daily_index", name), "latin1");
const FORM_1201 = fixture("form.20261201.idx");
const COMPANY_1201 = fixture("company.20261201.idx");
const COMPANY_1209 = fixture("company.20261209.idx");

/** EDGAR's answer for a daily index file it has not published (2026-12-10). */
const S3_MISSING = `<?xml version="1.0" encoding="UTF-8"?>
<Error><Code>AccessDenied</Code><Message>Access Denied</Message><RequestId>2K2XK1ME3P0SV32A</RequestId><HostId>x</HostId></Error>`;
/** EDGAR's fair-access block page (its title and lead sentence). */
const BLOCK_PAGE = `<html><head><title>SEC.gov | Request Rate Threshold Exceeded</title></head><body><h1>Your Request Originates from an Undeclared Automated Tool</h1></body></html>`;

const resp = (status: number, body = "") => ({ ok: status >= 200 && status < 300, status, text: async () => body });

// ── the two layouts ─────────────────────────────────────────────────────────

test("the two fixtures carry EDGAR's own layout descriptions", () => {
  assert.match(FORM_1201, /Daily Index of EDGAR Dissemination Feed by Form Type/);
  assert.match(FORM_1201, /^Form Type\s+Company Name\s+CIK$/m);
  assert.match(COMPANY_1201, /Daily Index of EDGAR Dissemination Feed by Company Name/);
  assert.match(COMPANY_1201, /^Company Name\s+Form Type\s+CIK$/m);
  assert.match(COMPANY_1209, /^Company Name\s+Form Type\s+CIK$/m);
});

test("PARITY 2026-12-01: the form index and the company index give the same rows", () => {
  const form = parseFormIndex(FORM_1201);
  const company = parseCompanyIndex(COMPANY_1201);
  assert.equal(form.length, 35);
  assert.equal(company.length, form.length);
  const key = (r: { form: string; cik: string; accession: string }) => `${r.form}|${r.cik}|${r.accession}`;
  assert.deepEqual(new Set(company.map(key)), new Set(form.map(key)));
  const named = (r: { form: string; company: string }) => `${r.form}|${r.company}`;
  assert.deepEqual(new Set(company.map(named)), new Set(form.map(named)));
  // the space inside a form type survives both layouts
  assert.ok(form.some((r) => r.form === "SC 13E3/A") && company.some((r) => r.form === "SC 13E3/A"));
  for (const r of [...form, ...company]) {
    assert.equal(r.filedAt, "2026-12-01");
    assert.match(r.fileName, new RegExp(`^edgar/data/${r.cik}/${r.accession}\\.txt$`));
  }
  // what the passes compare: one filing per accession with its first-listed filer
  for (const forms of [["4", "4/A"], ["13F-HR", "13F-HR/A"]] as const) {
    const a = filingsOfForms(form, forms).sort((x, y) => x.accession.localeCompare(y.accession));
    const b = filingsOfForms(company, forms).sort((x, y) => x.accession.localeCompare(y.accession));
    assert.deepEqual(b, a);
  }
  assert.equal(filingsOfForms(form, ["13F-HR", "13F-HR/A"]).length, 11);
  assert.equal(filingsOfForms(form, ["4", "4/A"]).length, 7);
});

test("the real company.20261209.idx (form index never published) parses: 12 13F filings, Form 4s with every filer", () => {
  const rows = parseCompanyIndex(COMPANY_1209);
  const f13 = filingsOfForms(rows, ["13F-HR", "13F-HR/A"]);
  assert.equal(f13.length, 12);
  assert.deepEqual([f13.filter((f) => f.form === "13F-HR").length, f13.filter((f) => f.form === "13F-HR/A").length], [5, 7]);
  assert.ok(f13.every((f) => f.filedAt === "2026-12-09" && /^\d{10}-\d{2}-\d{6}$/.test(f.accession) && /^\d+$/.test(f.cik)));
  assert.equal(filingsOfForms(rows, ["4", "4/A"]).length, 4);
  // the split at the header's "Form Type" column leaves whole names and exact types
  assert.ok(rows.every((r) => r.company.length > 0 && r.company === r.company.trim()));
  assert.ok(rows.every((r) => ["4", "13F-HR", "13F-HR/A"].includes(r.form)));
  assert.ok(rows.some((r) => r.company === "ADMA BIOLOGICS, INC." && r.form === "4" && r.cik === "1368514"));
});

test("a layout is read only by its own parser; a header-less body is read as the form layout", () => {
  assert.deepEqual(parseFormIndex(COMPANY_1201), []);
  assert.deepEqual(parseCompanyIndex(FORM_1201), []);
  assert.deepEqual(parseCompanyIndex(""), []);
  const body = FORM_1201.split("\n").filter((l) => /edgar\/data\//.test(l)).join("\n");
  assert.equal(parseFormIndex(body).length, 35);
});

test("index URLs are EDGAR's own paths", () => {
  assert.equal(formIndexUrl("2026-12-09"), "https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/form.20261209.idx");
  assert.equal(companyIndexUrl("2026-12-09"), "https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/company.20261209.idx");
  assert.equal(companyIndexUrl("2026-01-02"), "https://www.sec.gov/Archives/edgar/daily-index/2026/QTR1/company.20260102.idx");
  assert.equal(indexSourcesDetail({ form: 0, company: 0 }), "");
  assert.equal(indexSourcesDetail({ form: 1, company: 3 }), "; index: form 1, company 3");
  assert.equal(indexSourcesDetail({ form: 0, company: 3 }), "; index: company 3");
});

// ── telling the answers apart ────────────────────────────────────────────────

test("answers: a missing file, a rate-limit block, and an unclear 403 are told apart by status and body", () => {
  assert.equal(classifyIndexAnswer(404, ""), "missing");
  assert.equal(classifyIndexAnswer(403, S3_MISSING), "missing");
  assert.equal(classifyIndexAnswer(403, "<Error><Code>NoSuchKey</Code></Error>"), "missing");
  assert.equal(classifyIndexAnswer(403, BLOCK_PAGE), "refused");
  assert.equal(classifyIndexAnswer(429, ""), "refused");
  assert.equal(classifyIndexAnswer(403, ""), "unclear");
  assert.equal(classifyIndexAnswer(403, "no such file"), "unclear");
  assert.equal(classifyIndexAnswer(500, ""), null);
  assert.equal(classifyIndexAnswer(503, BLOCK_PAGE), null);
});

function edgar(files: Record<string, { status: number; body: string } | Error>) {
  const asked: string[] = [];
  const impl: CompletenessFetch = async (url) => {
    asked.push(url);
    const name = url.slice(url.lastIndexOf("/") + 1);
    const f = files[name];
    if (f instanceof Error) throw f;
    if (f) return resp(f.status, f.body);
    return resp(403, S3_MISSING);
  };
  return { impl, asked };
}

test("readDailyIndex: the form index when it exists (one request)", async () => {
  const e = edgar({ "form.20261201.idx": { status: 200, body: FORM_1201 } });
  const r = await readDailyIndex(e.impl, "2026-12-01");
  assert.equal(r.kind, "ok");
  assert.equal(r.kind === "ok" && r.source, "form");
  assert.equal(e.asked.length, 1);
});

test("readDailyIndex: EDGAR's missing-file answer for the form index falls back to the company index", async () => {
  const e = edgar({ "company.20261209.idx": { status: 200, body: COMPANY_1209 } });
  const r = await readDailyIndex(e.impl, "2026-12-09");
  assert.ok(r.kind === "ok" && r.source === "company" && r.rows.length === 20);
  assert.deepEqual(e.asked.map((u) => u.slice(u.lastIndexOf("/") + 1)), ["form.20261209.idx", "company.20261209.idx"]);
});

test("readDailyIndex: neither file is 'missing'; a block is 'refused' at once; a network failure is 'error'", async () => {
  const none = edgar({});
  assert.equal((await readDailyIndex(none.impl, "2026-12-09")).kind, "missing");
  assert.equal(none.asked.length, 2);

  const blocked = edgar({ "form.20261209.idx": { status: 403, body: BLOCK_PAGE } });
  assert.equal((await readDailyIndex(blocked.impl, "2026-12-09")).kind, "refused");
  assert.equal(blocked.asked.length, 1, "no fallback request after a refusal");
  const limited = edgar({ "form.20261209.idx": { status: 429, body: "" } });
  assert.equal((await readDailyIndex(limited.impl, "2026-12-09")).kind, "refused");
  const companyBlocked = edgar({ "company.20261209.idx": { status: 429, body: "" } });
  assert.equal((await readDailyIndex(companyBlocked.impl, "2026-12-09")).kind, "refused");

  const down = edgar({ "form.20261209.idx": new Error("getaddrinfo ENOTFOUND www.sec.gov") });
  const r = await readDailyIndex(down.impl, "2026-12-09");
  assert.equal(r.kind, "error");
  assert.match(r.kind === "error" ? r.detail : "", /ENOTFOUND/);
  assert.equal(down.asked.length, 1, "a failed read is not a missing file: no fallback");
  const unclear = edgar({ "form.20261209.idx": { status: 403, body: "" } });
  assert.equal((await readDailyIndex(unclear.impl, "2026-12-09")).kind, "unclear");
  assert.equal(unclear.asked.length, 1);
});

// ── the passes on EDGAR as it answered 2026-12-10 ───────────────────────────

/** Thursday 2026-12-10 06:03 ET, the 13F window's first tick. */
const DEC10 = Date.parse("2026-12-10T11:03:16Z");
const companyHeaderOnly = COMPANY_1209.split("\n").filter((l) => !/edgar\/data\//.test(l)).join("\n");
const FORM_1204_HEADER_ONLY = FORM_1201.split("\n").filter((l) => !/edgar\/data\//.test(l)).join("\n");

/** EDGAR on 2026-12-10: form index up to 12-04; company index only for 12-07..12-09. */
function edgarDec10(extra: Record<string, { status: number; body: string } | Error> = {}) {
  return edgar({
    "form.20261204.idx": { status: 200, body: FORM_1204_HEADER_ONLY },
    "company.20261207.idx": { status: 200, body: companyHeaderOnly },
    "company.20261208.idx": { status: 200, body: companyHeaderOnly },
    "company.20261209.idx": { status: 200, body: COMPANY_1209 },
    ...extra,
  });
}

function archive13FHolding(accessions: string[]): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "daily-index-13f-"));
  fs.mkdirSync(path.join(dir, "filings13f"), { recursive: true });
  fs.writeFileSync(path.join(dir, "filings13f", "2026-12-09.jsonl"), accessions.map((a) => JSON.stringify({ accession: a })).join("\n") + "\n");
  return dir;
}

const ALL_13F_1209 = filingsOfForms(parseCompanyIndex(COMPANY_1209), ["13F-HR", "13F-HR/A"]).map((f) => f.accession);

test("REGRESSION 2026-12-10 13F pass: the three days without a form index are read from the company index; the job is ok", async () => {
  const e = edgarDec10();
  const ledger: Ledger13F = { days: {} };
  const run = await run13FCompleteness({ fetch: e.impl, ledger, now: () => DEC10, delayMs: 0, archiveStart: "2026-12-04", baseDir: archive13FHolding(ALL_13F_1209), append: () => 0 });
  assert.equal(run.status, "ok");
  assert.equal(run.refused, false);
  assert.equal(run.days_read, 4);
  assert.deepEqual(run.index_sources, { form: 1, company: 3 });
  assert.match(run.detail, /^4 day\(s\) read; index 12, held 12, backfilled 0, unparsed 0, failed 0, deferred 0; index: form 1, company 3$/);
  assert.deepEqual(["2026-12-09", "2026-12-08", "2026-12-07", "2026-12-04"].map((d) => [ledger.days[d].index_source, ledger.days[d].complete, ledger.days[d].settled]),
    [["company", true, true], ["company", true, true], ["company", true, true], ["form", true, true]]);
  assert.equal(e.asked.length, 7, "two requests for each company-index day, one for 12-04");
});

test("CONTROL: the same three days answering an unclear 403 with no company index still stop as a refusal (the rule before the fallback)", async () => {
  const unclear = { status: 403, body: "" };
  const e = edgar({ "form.20261209.idx": unclear, "form.20261208.idx": unclear, "form.20261207.idx": unclear, "form.20261204.idx": { status: 200, body: FORM_1204_HEADER_ONLY } });
  const ledger: Ledger13F = { days: {} };
  const run = await run13FCompleteness({ fetch: e.impl, ledger, now: () => DEC10, delayMs: 0, archiveStart: "2026-12-04", baseDir: archive13FHolding([]), append: () => 0 });
  assert.equal(run.status, "error");
  assert.equal(run.refused, true);
  assert.match(run.detail, /^0 day\(s\) read; .*; stopped: EDGAR refused requests$/);
  assert.equal(e.asked.length, FILINGS13F_COMPLETENESS_NO_INDEX_STOP);
  assert.deepEqual(ledger.days, {});
});

test("13F pass: days EDGAR published neither index for are 'not published yet' (ok, never settled as closed); a block is an error; a network failure is partial", async () => {
  // neither index for 12-07..12-09, 12-04 read: ok, three days not published
  const e = edgar({ "form.20261204.idx": { status: 200, body: FORM_1204_HEADER_ONLY } });
  const ledger: Ledger13F = { days: {} };
  const later = Date.parse("2026-12-14T11:03:00Z"); // Monday: 12-07 is a week old
  const run = await run13FCompleteness({ fetch: e.impl, ledger, now: () => later, delayMs: 0, archiveStart: "2026-12-04", baseDir: archive13FHolding([]), append: () => 0 });
  assert.equal(run.status, "ok");
  assert.equal(run.not_published_days, 5); // 12-07..12-11
  assert.match(run.detail, /; index: form 1; 5 day\(s\) not published yet$/);
  for (const d of ["2026-12-11", "2026-12-10", "2026-12-09", "2026-12-08", "2026-12-07"]) assert.deepEqual([ledger.days[d].status, ledger.days[d].settled], ["no_index", false], d);
  assert.equal((ledger13FSummary(ledger, later, "2026-12-04") as any).closed_days, 0);

  // a lone missing weekday between read days is still a holiday, settled once old
  const holiday = edgar({ "form.20261204.idx": { status: 200, body: FORM_1204_HEADER_ONLY }, "form.20261208.idx": { status: 200, body: FORM_1204_HEADER_ONLY }, "form.20261209.idx": { status: 200, body: FORM_1204_HEADER_ONLY }, "form.20261210.idx": { status: 200, body: FORM_1204_HEADER_ONLY }, "form.20261211.idx": { status: 200, body: FORM_1204_HEADER_ONLY } });
  const hl: Ledger13F = { days: {} };
  await run13FCompleteness({ fetch: holiday.impl, ledger: hl, now: () => later, delayMs: 0, archiveStart: "2026-12-04", baseDir: archive13FHolding([]), append: () => 0 });
  assert.deepEqual([hl.days["2026-12-07"].status, hl.days["2026-12-07"].settled], ["no_index", true]);

  // EDGAR's block page on the first index read: error, nothing more asked
  const blocked = edgarDec10({ "form.20261209.idx": { status: 403, body: BLOCK_PAGE } });
  const bl: Ledger13F = { days: {} };
  const br = await run13FCompleteness({ fetch: blocked.impl, ledger: bl, now: () => DEC10, delayMs: 0, archiveStart: "2026-12-04", baseDir: archive13FHolding([]), append: () => 0 });
  assert.deepEqual([br.status, br.refused, blocked.asked.length], ["error", true, 1]);
  assert.match(br.detail, /stopped: EDGAR refused requests/);

  // a network failure on one day: that day is an index error, the rest are read
  const down = edgarDec10({ "form.20261208.idx": new Error("socket hang up") });
  const dl: Ledger13F = { days: {} };
  const dr = await run13FCompleteness({ fetch: down.impl, ledger: dl, now: () => DEC10, delayMs: 0, archiveStart: "2026-12-04", baseDir: archive13FHolding(ALL_13F_1209), append: () => 0 });
  assert.equal(dr.status, "partial");
  assert.match(dr.detail, /; index: form 1, company 2; 1 index read\(s\) failed$/);
  assert.equal(dl.days["2026-12-08"], undefined);
});

function archiveForm4Holding(rows: Array<{ accession: string }>): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "daily-index-f4-"));
  fs.mkdirSync(path.join(dir, "filings"), { recursive: true });
  fs.writeFileSync(path.join(dir, "filings", "2026-12-09.jsonl"), rows.map((r) => JSON.stringify({ ...r, issuerCik: "1" })).join("\n") + "\n");
  return dir;
}

test("REGRESSION 2026-12-10 Form 4 pass: 12-07..12-09 are checked from the company index, labelled, not 'no_index'", async () => {
  const e = edgarDec10({ "form.20261203.idx": { status: 200, body: FORM_1204_HEADER_ONLY } });
  const form4s = filingsOfForms(parseCompanyIndex(COMPANY_1209), ["4", "4/A"]);
  const run = await runForm4Completeness({ fetch: e.impl, now: () => Date.parse("2026-12-10T10:31:40Z"), delayMs: 0, baseDir: archiveForm4Holding(form4s), append: () => 0 });
  assert.equal(run.status, "ok");
  assert.deepEqual(run.days.map((d) => [d.day, d.status, d.index_source]), [
    ["2026-12-03", "checked", "form"], ["2026-12-04", "checked", "form"],
    ["2026-12-07", "checked", "company"], ["2026-12-08", "checked", "company"], ["2026-12-09", "checked", "company"],
  ]);
  assert.equal(run.days[4].index_form4, 4);
  assert.match(run.detail, /^5 day\(s\) checked; index 4, held 4, .*; index: form 2, company 3$/);
  // without either index the same days are "not published", and the pass is still ok
  const none = edgar({ "form.20261203.idx": { status: 200, body: FORM_1204_HEADER_ONLY }, "form.20261204.idx": { status: 200, body: FORM_1204_HEADER_ONLY } });
  const nr = await runForm4Completeness({ fetch: none.impl, now: () => Date.parse("2026-12-10T10:31:40Z"), delayMs: 0, baseDir: archiveForm4Holding([]), append: () => 0 });
  assert.equal(nr.status, "ok");
  assert.deepEqual(nr.days.filter((d) => d.not_published).map((d) => d.day), ["2026-12-07", "2026-12-08", "2026-12-09"]);
  assert.match(nr.detail, /; index: form 2; 3 day\(s\) not published yet$/);
});

test("Form 4 refill: a run of older weekdays without either index walks on (not a refusal) and is never settled as closed", async () => {
  // Monday 2026-12-21: the older range starts at 12-13; 12-07..12-09 have no index of either kind
  const night = Date.parse("2026-12-21T08:00:00Z");
  const e = edgar({ "form.20261204.idx": { status: 200, body: FORM_1204_HEADER_ONLY }, "form.20261210.idx": { status: 200, body: FORM_1204_HEADER_ONLY }, "form.20261211.idx": { status: 200, body: FORM_1204_HEADER_ONLY } });
  const ledger: DayLedger = { archive_start: "2026-12-04", updated_at: "", days: {} };
  let run = await runForm4Refill({ fetch: e.impl, now: () => night, delayMs: 0, baseDir: archiveForm4Holding([]), append: () => 0, ledger });
  assert.equal(run.refused, false);
  assert.deepEqual(run.days.map((d) => [d.day, d.status]), [["2026-12-11", "checked"], ["2026-12-10", "checked"], ["2026-12-09", "no_index"], ["2026-12-08", "no_index"], ["2026-12-07", "no_index"], ["2026-12-04", "checked"]]);
  assert.match(run.detail, /; index: form 3; 3 day\(s\) not published yet$/);
  for (let i = 1; i < FORM4_REFILL_MAX_ATTEMPTS + 1; i++) run = await runForm4Refill({ fetch: e.impl, now: () => night, delayMs: 0, baseDir: archiveForm4Holding([]), append: () => 0, ledger });
  for (const d of ["2026-12-07", "2026-12-08", "2026-12-09"]) {
    assert.equal(ledger.days[d].settled, false, d);
    assert.ok(ledger.days[d].attempts >= FORM4_REFILL_MAX_ATTEMPTS);
  }
});
