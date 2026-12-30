// FDIC bank-failures battery (BUILD ORDER 6 #3 v1): nested envelope
// parse, M/D/YYYY date normalization, event-identity dedup across
// fetches AND restarts, host + fields pin.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  parseFailures, normalizeFailDate, fetchRecentFailures,
  archiveNewFailures, gzipOldFailureDays, refreshFailures,
  latestFailures, FAILURES_FETCH_LIMIT, fetchHistoricalFailures,
  backfillFailuresFromArchive, _resetFailuresCacheForTests,
} from "./fdicBanks";

// Mirrors the live FDIC envelope verified 2026-07-06: rows nested under
// data[].data, FAILDATE as M/D/YYYY, amounts in $ thousands, COST null
// until the DIF loss is estimated.
const WRAP = (name: string, cert: number, faildate: string, cost: number | null) => ({
  data: {
    NAME: name, CERT: cert, FAILDATE: faildate,
    CITYST: "LAGRANGE, GA", PSTALP: "GA", CHCLASS: "NM",
    RESTYPE: "FAILURE", QBFASSET: 305716, QBFDEP: 296420,
    COST: cost, SAVR: "DIF", ID: "4115",
  },
  score: 1,
});

const ENVELOPE = (rows: any[]) => ({ meta: { total: rows.length }, data: rows });

test("normalizeFailDate: M/D/YYYY -> ISO; garbage -> null", () => {
  assert.equal(normalizeFailDate("5/1/2026"), "2026-05-01");
  assert.equal(normalizeFailDate("12/31/2025"), "2025-12-31");
  assert.equal(normalizeFailDate("2026-05-01"), null, "already-ISO is not this API's shape");
  assert.equal(normalizeFailDate(""), null);
  assert.equal(normalizeFailDate(null), null);
});

test("parseFailures: nested envelope lands; COST null preserved (not zero)", () => {
  const rows = parseFailures(ENVELOPE([
    WRAP("COMMUNITY BANK AND TRUST - WEST GEORGIA", 25796, "5/1/2026", null),
    WRAP("PULASKI SAVINGS BANK", 57488, "1/30/2026", 19647),
  ]), "2026-07-06");
  assert.equal(rows.length, 2);
  assert.equal(rows[0].fail_date, "2026-05-01");
  assert.equal(rows[0].cert, 25796);
  assert.equal(rows[0].assets_k, 305716);
  assert.equal(rows[0].cost_k, null, "unestimated DIF loss stays null, never zero");
  assert.equal(rows[1].cost_k, 19647);
  assert.deepEqual(parseFailures(ENVELOPE([]), "x"), []);
  assert.deepEqual(parseFailures(null, "x"), []);
  assert.deepEqual(parseFailures(ENVELOPE([{ data: { NAME: "NO DATE" } }]), "x"), []);
});

test("fetchRecentFailures: non-200 -> []; url pins api.fdic.gov host + fields + DESC", async () => {
  const urls: string[] = [];
  const bad = async (url: string) => { urls.push(url); return { ok: false, status: 500, text: async () => "" }; };
  assert.deepEqual(await fetchRecentFailures(bad as any), []);
  assert.ok(urls[0].startsWith("https://api.fdic.gov/banks/failures"),
    "host is api.fdic.gov — banks.data.fdic.gov 301s (probe finding 2026-07-06)");
  assert.ok(urls[0].includes(`limit=${FAILURES_FETCH_LIMIT}`) && urls[0].includes("sort_order=DESC"));
  assert.ok(urls[0].includes("FAILDATE"), "explicit fields list travels on the request");
});

test("fetchHistoricalFailures: non-200 -> []; url pins host/DESC/fields, and filters client-side to sinceDate", async () => {
  const urls: string[] = [];
  const bad = async (url: string) => { urls.push(url); return { ok: false, status: 500, text: async () => "" }; };
  assert.deepEqual(await fetchHistoricalFailures("2023-01-01", bad as any), []);
  assert.ok(urls[0].startsWith("https://api.fdic.gov/banks/failures"));
  assert.ok(urls[0].includes("sort_order=DESC") && urls[0].includes("FAILDATE"));

  const rows = ENVELOPE([
    WRAP("RECENT BANK", 1, "5/1/2026", null),
    WRAP("2023 CRISIS BANK", 2, "3/10/2023", 20000),
    WRAP("OLD BANK", 3, "6/1/2010", 500),
  ]);
  const ok = async (url: string) => { urls.push(url); return { ok: true, status: 200, text: async () => JSON.stringify(rows) }; };
  const since2023 = await fetchHistoricalFailures("2023-01-01", ok as any);
  assert.deepEqual(since2023.map((f) => f.name), ["RECENT BANK", "2023 CRISIS BANK"],
    "the pre-2023 row must be filtered out client-side, the two 2023+ rows kept");
});

test("fetchHistoricalFailures: default limit is wider than the recent-fetch limit (needs multi-year depth, not just the latest handful)", async () => {
  const urls: string[] = [];
  const bad = async (url: string) => { urls.push(url); return { ok: false, status: 500, text: async () => "" }; };
  await fetchHistoricalFailures("2020-01-01", bad as any);
  assert.ok(!urls[0].includes(`limit=${FAILURES_FETCH_LIMIT}&`), "must not silently reuse the 50-row recent-fetch limit");
  assert.ok(urls[0].includes("limit=500"));
});

test("archive: event-identity dedup within and across fetches; restart re-seeds from disk", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "fdic-"));
  const now = Date.parse("2026-07-06T12:00:00Z");
  const batch = parseFailures(ENVELOPE([
    WRAP("BANK A", 111, "5/1/2026", null),
    WRAP("BANK B", 222, "1/30/2026", 19647),
  ]), "2026-07-06");
  assert.equal(archiveNewFailures(batch, base, now), 2);
  assert.equal(archiveNewFailures(batch, base, now), 0, "same events never re-archive");
  const withNew = [...batch, ...parseFailures(ENVELOPE([WRAP("BANK C", 333, "7/3/2026", null)]), "2026-07-06")];
  assert.equal(archiveNewFailures(withNew, base, now), 1, "only the genuinely new event lands");
  const dayFile = path.join(base, "fdicfailures", "2026-07-06.jsonl");
  assert.equal(fs.readFileSync(dayFile, "utf8").trim().split("\n").length, 3);
});

test("gz after 2d + refresh caches recent failures", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "fdic-"));
  const t0 = Date.parse("2026-07-01T12:00:00Z");
  archiveNewFailures(parseFailures(ENVELOPE([WRAP("OLD BANK", 999, "6/30/2026", null)]), "2026-07-01"), base, t0);
  assert.equal(gzipOldFailureDays(base, Date.parse("2026-07-05T00:00:00Z")), 1);
  const ok = async () => ({
    ok: true, status: 200,
    text: async () => JSON.stringify(ENVELOPE([WRAP("FRESH BANK", 444, "7/2/2026", null)])),
  });
  await refreshFailures(ok as any, Date.parse("2026-07-06T12:00:00Z"), base);
  const hit = latestFailures();
  assert.ok(hit);
  assert.equal(hit!.failures[0].name, "FRESH BANK");
});

test("backfillFailuresFromArchive: scans every day-file (fetch-date, not fail-date, keyed), dedups by event identity, newest FAILDATE first, capped at limit", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "fdic-backfill-"));
  // Two separate "first observed" days, each contributing failures with
  // unrelated FAILDATEs, plus a duplicate event re-observed on the second
  // day (must not double-count).
  archiveNewFailures(parseFailures(ENVELOPE([
    WRAP("OLDEST BANK", 1, "1/15/2020", 500),
    WRAP("MIDDLE BANK", 2, "6/1/2023", 1000),
  ]), "2026-01-01"), base, Date.parse("2026-01-01T00:00:00Z"));
  archiveNewFailures(parseFailures(ENVELOPE([
    WRAP("MIDDLE BANK", 2, "6/1/2023", 1000), // same event, re-fetched later — not a dupe row
    WRAP("NEWEST BANK", 3, "5/1/2026", null),
  ]), "2026-05-02"), base, Date.parse("2026-05-02T00:00:00Z"));

  const all = backfillFailuresFromArchive(base, Date.parse("2026-05-02T00:00:00Z"));
  assert.equal(all.length, 3, "3 distinct events, the re-observed duplicate must not double-count");
  assert.deepEqual(all.map((f) => f.name), ["NEWEST BANK", "MIDDLE BANK", "OLDEST BANK"],
    "newest FAILDATE first, regardless of which day-file each was first seen in");

  const capped = backfillFailuresFromArchive(base, Date.parse("2026-05-02T00:00:00Z"), 2);
  assert.equal(capped.length, 2);
  assert.deepEqual(capped.map((f) => f.name), ["NEWEST BANK", "MIDDLE BANK"]);

  assert.deepEqual(backfillFailuresFromArchive(path.join(base, "does-not-exist")), [],
    "a missing/unreadable archive dir returns [] rather than throwing");
});

test("refreshFailures: cold cache backfills from the on-disk archive when the live poll comes back empty (transient FDIC API outage on a fresh boot)", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "fdic-coldcache-"));
  const t0 = Date.parse("2026-08-01T00:00:00Z");
  archiveNewFailures(parseFailures(ENVELOPE([
    WRAP("ARCHIVED BANK", 55, "7/1/2026", 2500),
  ]), "2026-08-01"), base, t0);

  _resetFailuresCacheForTests();
  assert.equal(latestFailures(), null, "cache must still be cold going into this cycle");
  const empty = async () => ({ ok: true, status: 200, text: async () => JSON.stringify(ENVELOPE([])) });
  await refreshFailures(empty as any, t0 + 60_000, base);
  const hit = latestFailures();
  assert.ok(hit, "cache must be populated from the archive, not left null, despite the live poll returning zero rows");
  assert.equal(hit!.failures.length, 1);
  assert.equal(hit!.failures[0].name, "ARCHIVED BANK", "backfilled from the archive, not fabricated");
  assert.equal(hit!.fromSaved, true, "the page must not call this moment a reading");
  await refreshFailures((async () => ({ ok: true, status: 200, text: async () => JSON.stringify(ENVELOPE([WRAP("READ BANK", 56, "7/2/2026", 1)])) })) as any, t0 + 120_000, base);
  assert.equal(latestFailures()!.fromSaved, false, "a real read clears it");
  _resetFailuresCacheForTests();
});

test("refreshFailures: an empty live poll must NOT overwrite an already-warm cache with a stale archive read", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "fdic-warmcache-"));
  const t0 = Date.parse("2026-08-01T00:00:00Z");
  archiveNewFailures(parseFailures(ENVELOPE([
    WRAP("STALE ARCHIVED BANK", 66, "1/1/2020", 100),
  ]), "2026-08-01"), base, t0);

  _resetFailuresCacheForTests();
  const ok = async () => ({
    ok: true, status: 200,
    text: async () => JSON.stringify(ENVELOPE([WRAP("LIVE BANK", 77, "7/31/2026", null)])),
  });
  await refreshFailures(ok as any, t0, base);
  assert.equal(latestFailures()!.failures[0].name, "LIVE BANK", "warm the cache with the live result first");

  const empty = async () => ({ ok: true, status: 200, text: async () => JSON.stringify(ENVELOPE([])) });
  await refreshFailures(empty as any, t0 + 60_000, base);
  assert.equal(latestFailures()!.failures[0].name, "LIVE BANK",
    "a transient empty poll must leave the already-good cache untouched, not regress it to the archive");
  _resetFailuresCacheForTests();
});
