import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import { fileURLToPath } from "url";
import {
  parseApprovals,
  parseAdcomNotices,
  parseMeetingDate,
  parseHeldDate,
  announcesMeeting,
  servedFdaEvents,
  moreApprovals,
  fetchFdaEvents,
  archiveFdaEvents,
  refreshFdaCache,
  latestFdaEvents,
  _resetFdaForTests,
} from "./fdaEvents";

const here = path.dirname(fileURLToPath(import.meta.url));

// Documented openFDA drugsfda shape (fields verified live 2026-07-05:
// application_number, sponsor_name, submissions[].submission_status/AP +
// submission_status_date YYYYMMDD, products[].brand_name).
const APPROVALS_JSON = {
  results: [
    {
      application_number: "NDA219853", sponsor_name: "EXAMPLE THERAPEUTICS",
      products: [{ brand_name: "EXAMPLDRUG" }],
      submissions: [
        { submission_status: "AP", submission_status_date: "20260630", submission_number: "1" },
        { submission_status: "TA", submission_status_date: "20260401", submission_number: "2" },
      ],
    },
    { application_number: "ANDA211111", sponsor_name: "GENERICS CO", products: [], submissions: [
      { submission_status: "AP", submission_status_date: "20260615", submission_number: "3" },
    ] },
  ],
};

// Real-shape Federal Register notice (title pattern verified live: committee
// + sponsor + BLA + drug in the title; meeting date in the abstract).
const ADCOM_JSON = {
  results: [
    {
      document_number: "2026-12345",
      title: "Cellular, Tissue, and Gene Therapies Advisory Committee; Notice of Meeting; Establishment of a Public Docket; Request for Comments — BLA 125842 From Capricor, Inc. for Deramiocel",
      publication_date: "2026-06-20",
      html_url: "https://www.federalregister.gov/documents/2026/06/20/2026-12345/x",
      abstract: "The meeting will be held on August 21, 2026, from 8:30 a.m. to 5 p.m. ...",
    },
    {
      document_number: "2026-99999",
      title: "Oncologic Drugs Advisory Committee; Notice of Meeting",
      publication_date: "2026-06-25",
      html_url: "https://www.federalregister.gov/documents/x",
      abstract: "Details to follow.",
    },
  ],
};

test("parseApprovals: AP submissions only, dates normalized, brand joined", () => {
  const ev = parseApprovals(APPROVALS_JSON, "2026-07-05");
  assert.equal(ev.length, 2, "non-AP submissions skipped");
  // window filter: openFDA returns whole applications with full history —
  // out-of-window AP submissions must be excluded (live E2E catch)
  assert.equal(parseApprovals(APPROVALS_JSON, "2026-07-05", "2026-06-20").length, 1,
    "AP submission before the window must be dropped");
  assert.equal(ev[0].t, "approval");
  assert.equal(ev[0].appl, "NDA219853");
  assert.equal(ev[0].date, "2026-06-30");
  assert.equal(ev[0].brand, "EXAMPLDRUG");
  assert.equal(ev[0].key, "NDA219853|1|2026-06-30");
});

test("parseMeetingDate extracts Month D, YYYY; misses stay null", () => {
  assert.equal(parseMeetingDate("held on August 21, 2026, from 8:30"), "2026-08-21");
  assert.equal(parseMeetingDate("held on March 3, 2027."), "2027-03-03");
  assert.equal(parseMeetingDate("Details to follow."), null);
});

test("parseAdcomNotices: committee/sponsor/BLA extracted; unparsed dates labeled, never guessed", () => {
  const ev = parseAdcomNotices(ADCOM_JSON, "2026-07-05");
  assert.equal(ev.length, 2);
  assert.equal(ev[0].t, "adcom");
  assert.equal(ev[0].key, "2026-12345");
  assert.equal(ev[0].date, "2026-08-21");
  assert.equal(ev[0].dateConf, "parsed");
  assert.ok(ev[0].committee!.includes("Gene Therapies Advisory Committee"));
  assert.equal(ev[0].appl, "BLA125842");
  assert.equal(ev[0].sponsor, "Capricor");
  assert.equal(ev[0].pub, "2026-06-20", "publication date = when the public could know");
  assert.equal(ev[1].date, null);
  assert.equal(ev[1].dateConf, "unparsed", "missed parse must be labeled, not guessed");
});

test("a meeting's date is the one after \"will be held\", not the first date in the notice", () => {
  const abstract = "In the Federal Register of June 3, 2026, we announced a meeting. The meeting will be held virtually on August 21, 2026, from 8:30 a.m. Comments are due July 30, 2026.";
  assert.equal(parseHeldDate(abstract), "2026-08-21");
  assert.equal(parseHeldDate("The meeting will be held in public. Comments are due July 30, 2026."), null);
  assert.equal(parseHeldDate("Comments are due July 30, 2026."), null);
});

test("renewal, charter and nomination notices are not served as meetings", () => {
  assert.equal(announcesMeeting("Pediatric Advisory Committee; Renewal"), false);
  assert.equal(announcesMeeting("Advisory Committees; Charter Renewals"), false);
  assert.equal(announcesMeeting("Request for Nominations for Voting Members on Public Advisory Committees"), false);
  assert.equal(announcesMeeting("Oncologic Drugs Advisory Committee; Notice of Meeting; Request for Nominations"), true);
  assert.equal(announcesMeeting("Meeting of the Oncologic Drugs Advisory Committee"), true);
  const served = servedFdaEvents(parseAdcomNotices({ results: [
    { document_number: "1", title: "Pediatric Advisory Committee; Renewal", abstract: "The charter is renewed until June 18, 2028." },
    { document_number: "2", title: "Oncologic Drugs Advisory Committee; Notice of Meeting", abstract: "See our notice of June 3, 2026. The meeting will be held on August 21, 2026." },
    { document_number: "3", title: "Oncologic Drugs Advisory Committee; Notice of Meeting", abstract: "Comments are due July 30, 2026." },
  ] }, "2026-07-05"));
  assert.deepEqual(served.map((e) => [e.key, e.date, e.dateConf]), [["2", "2026-08-21", "parsed"], ["3", null, "unparsed"]]);
  assert.ok(served.every((e) => !("held" in e)));
});

test("the archive keeps the rows it always kept", () => {
  _resetFdaForTests();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vtfda-"));
  const now = Date.parse("2026-09-01T12:00:00Z");
  assert.equal(archiveFdaEvents(parseAdcomNotices({ results: [
    { document_number: "A1", title: "Pediatric Advisory Committee; Renewal", abstract: "Renewed until June 18, 2028." }] }, "2026-09-01"), dir, now), 1);
  assert.deepEqual(Object.keys(JSON.parse(fs.readFileSync(path.join(dir, "fda", "2026-09-01.jsonl"), "utf8"))),
    ["t", "key", "appl", "date", "sponsor", "brand", "committee", "title", "url", "pub", "dateConf", "rt"]);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("the FDA's own total says when one page did not hold every approval", () => {
  assert.equal(moreApprovals({ meta: { results: { total: 240 } }, results: new Array(99).fill({}) }), true);
  assert.equal(moreApprovals({ meta: { results: { total: 2 } }, results: [{}, {}] }), false);
  assert.equal(moreApprovals({ results: [{}] }), false);
});

test("fetchFdaEvents: one-source failure never kills the batch", async () => {
  const impl = async (url: string) => {
    if (url.includes("api.fda.gov")) return { ok: false, status: 500, text: async () => "" };
    return { ok: true, status: 200, text: async () => JSON.stringify(ADCOM_JSON) };
  };
  const ev = await fetchFdaEvents(impl as any, Date.parse("2026-07-05T12:00:00Z"));
  assert.equal(ev.length, 2, "adcom events survive an openFDA outage");
  assert.ok(ev.every((e) => e.t === "adcom"));
});

test("archive round-trip with dedup by key", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vtfda-"));
  const t0 = Date.parse("2026-07-05T12:00:00Z");
  const ev = parseApprovals(APPROVALS_JSON, "2026-07-05");
  assert.equal(archiveFdaEvents(ev, dir, t0), 2);
  assert.equal(archiveFdaEvents(ev, dir, t0), 0, "same keys never archive twice");
  fs.rmSync(dir, { recursive: true, force: true });
});

test("COLD-CACHE-NO-DISK-BACKFILL FIX: a live fetch that returns zero events on a cold boot must restore from the on-disk archive instead of caching an empty, non-warming_up result forever", async () => {
  _resetFdaForTests();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vtfda-"));
  // Simulate a PRIOR process run that already archived a day, then this
  // process restarts with a cold in-memory cache (real container-restart
  // shape: the disk archive survives, the in-memory cache does not).
  const priorDay = parseApprovals(APPROVALS_JSON, "2026-08-01");
  archiveFdaEvents(priorDay, dir, Date.parse("2026-08-01T12:00:00Z"));
  _resetFdaForTests();
  assert.equal(latestFdaEvents(), null, "cache starts cold after the simulated restart");

  // Both sources fail at boot (network blip) -> fetchFdaEvents's own
  // per-source try/catch swallows both calls and returns [], the exact
  // "events.length === 0 on the first-ever cycle" case the pre-fix
  // `if (events.length || !cache) cache = {...}` mishandled.
  const allDown = async () => { throw new Error("network down"); };
  await refreshFdaCache(allDown as any, Date.parse("2026-08-02T12:00:00Z"), dir);

  const hit = latestFdaEvents();
  assert.ok(hit, "must restore from the on-disk archive instead of staying (or worse, caching empty) forever");
  assert.equal(hit!.events.length, priorDay.length);
  assert.equal(hit!.events[0].appl, "NDA219853");
  fs.rmSync(dir, { recursive: true, force: true });
});

test("refreshFdaCache: cold boot + empty live fetch + no on-disk archive at all stays honestly null, never a fabricated empty cache", async () => {
  _resetFdaForTests();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vtfda-"));
  const allDown = async () => { throw new Error("network down"); };
  await refreshFdaCache(allDown as any, Date.parse("2026-08-03T12:00:00Z"), dir);
  assert.equal(latestFdaEvents(), null, "nothing to restore -> stays null, so /api/data/fda-events still honestly reports warming_up rather than a silent empty count:0");
  fs.rmSync(dir, { recursive: true, force: true });
});

test("refreshFdaCache: a transient empty fetch during steady state (cache already populated) never clobbers the existing cache", async () => {
  _resetFdaForTests();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vtfda-"));
  const ok = async (url: string) => {
    if (url.includes("api.fda.gov")) return { ok: true, status: 200, text: async () => JSON.stringify(APPROVALS_JSON) };
    return { ok: true, status: 200, text: async () => JSON.stringify(ADCOM_JSON) };
  };
  await refreshFdaCache(ok as any, Date.parse("2026-08-04T12:00:00Z"), dir);
  const populated = latestFdaEvents();
  assert.ok(populated && populated.events.length, "cache populated by a successful fetch");

  const allDown = async () => { throw new Error("network down"); };
  await refreshFdaCache(allDown as any, Date.parse("2026-08-04T13:00:00Z"), dir);
  assert.strictEqual(latestFdaEvents(), populated, "a later transient failure must not overwrite good cache with anything, restored or empty");
  fs.rmSync(dir, { recursive: true, force: true });
});

test("routes.ts boots the FDA poll and registers /api/data/fda-events; manifest states the PDUFA honesty", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes("bootFdaPoll()"), "FDA poll must boot eagerly");
  assert.ok(routes.includes('"/api/data/fda-events"'), "route registered");
  const manifest = JSON.parse(fs.readFileSync(path.join(here, "..", "datacore", "manifests", "fda.json"), "utf8"));
  assert.equal(manifest.stream, "fda");
  assert.ok(String(manifest.license).includes("PDUFA"), "PDUFA unavailability must be stated");
  assert.ok(String(manifest.field_map.dateConf).includes("never guessed"), "parse-confidence honesty stated");
});
