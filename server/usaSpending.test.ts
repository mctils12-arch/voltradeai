import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import zlib from "zlib";
import { fileURLToPath } from "url";
import {
  normalizeCompanyName,
  buildTickerMap,
  parseTxnRow,
  fetchRecentContracts,
  resolveTickers,
  applyParentMatch,
  archiveContractTxns,
  loadUeiCache,
  saveUeiCache,
  CONTRACT_FLOOR_USD,
  backfillContractsFromArchive,
  refreshContractsCache,
  latestContracts,
  _resetContractsCacheForTests,
  withFirstSeen,
} from "./usaSpending";

const here = path.dirname(fileURLToPath(import.meta.url));

// REAL sample row captured live from POST /api/v2/search/spending_by_transaction
// on 2026-07-05 — the hypothesis exemplar ($900M DOE task order to a Centrus
// Energy (LEU) subsidiary). Field names are the API's display names.
const REAL_ROW = {
  "Award ID": "89243226FNE400212", "Mod": "0",
  "Recipient Name": "AMERICAN CENTRIFUGE OPERATING, LLC",
  "Recipient UEI": "L8VHV5CNBV97", "Action Date": "2026-07-01",
  "Transaction Amount": 900000000.0,
  "Transaction Description": "THE PURPOSE OF THIS TASK ORDER (TO) IS TO ESTABLISH NEW ANNUAL DOMESTIC COMMERCIAL HIGH-ASSAY LOW-ENRICHED URANIUM (HALEU) CAPACITY...",
  "Award Type": "DELIVERY ORDER", "Awarding Agency": "Department of Energy",
  "Awarding Sub Agency": "Department of Energy",
  "NAICS": { code: "325180", description: "OTHER BASIC INORGANIC CHEMICAL MANUFACTURING" },
  "PSC": { code: "6850", description: "MISCELLANEOUS CHEMICAL SPECIALTIES" },
  "recipient_id": "d527144c-7fea-82ff-aff0-e95e5fd6e488-C",
  "generated_internal_id": "CONT_AWD_89243226FNE400212_8900_89243225DNE000022_8900",
};

test("normalizeCompanyName: suffix stripping makes filer and SEC names meet; too-short residue yields no key", () => {
  assert.equal(normalizeCompanyName("LEIDOS, INC."), normalizeCompanyName("Leidos Holdings, Inc."));
  assert.equal(normalizeCompanyName("The Boeing Company"), "BOEING");
  assert.equal(normalizeCompanyName("AMERICAN CENTRIFUGE OPERATING, LLC"), "AMERICAN CENTRIFUGE OPERATING");
  assert.equal(normalizeCompanyName("Co, Inc."), "", "all-suffix names must not produce a match key");
  assert.equal(normalizeCompanyName(null), "");
});

// GATE-1 FINDING 2026-07-24 (research/experiments.md, research/open_questions.md
// KNOWN BROKEN): a live hand-check against the real SEC company_tickers.json
// found the prior <5-char guard rejected every real one-word ticker-like
// corporate name, including RTX Corp — the award-detail FPDS parent
// USAspending itself reports for "RAYTHEON COMPANY" awards, which is why
// billions of dollars in live Raytheon/RTX contracts were unmatched.
test("normalizeCompanyName: real one-word short company names (RTX, 3M) now yield a key, not \"\"", () => {
  assert.equal(normalizeCompanyName("RTX Corp"), "RTX", "RTX Corp is Raytheon's real SEC-listed parent — must not be rejected as too short");
  assert.equal(normalizeCompanyName("3M Co"), "3M");
  assert.equal(normalizeCompanyName("CSX Corp"), "CSX");
});

test("buildTickerMap: exact keys only; ambiguous normalized names dropped (never guess)", () => {
  const map = buildTickerMap({
    "0": { cik_str: 1, ticker: "BA", title: "Boeing Company" },
    "1": { cik_str: 2, ticker: "LDOS", title: "Leidos Holdings, Inc." },
    "2": { cik_str: 3, ticker: "AAA", title: "Acme Widgets Inc" },
    "3": { cik_str: 4, ticker: "BBB", title: "ACME WIDGETS CORP" }, // same normalized name, different ticker
  });
  assert.equal(map.get("BOEING"), "BA");
  assert.equal(map.get("LEIDOS"), "LDOS");
  assert.equal(map.get("ACME WIDGETS"), undefined, "collision must drop both");
});

// GATE-1 FINDING 2026-07-24: a live pull of the real SEC company_tickers.json
// found 1,422 normalized-name collisions; 1,414 (99.4%) share the EXACT SAME
// title and differ only by a preferred-share/ETN/foreign-OTC ticker suffix
// (this is what silently deleted "Boeing Co" -> BA and "RTX Corp" (via
// Oracle/BA-style dupes) from the live map for the ~19 days this pipeline
// has been running) — only 8/1,422 keys were genuinely different companies.
test("buildTickerMap: same-title collisions resolve to the shortest clean ticker (real preferred-share/ETN pattern)", () => {
  const map = buildTickerMap({
    // Real shape found live: "Boeing Co" -> common (BA) + preferred (BA-PA).
    "0": { cik_str: 12927, ticker: "BA", title: "BOEING CO" },
    "1": { cik_str: 12927, ticker: "BA-PA", title: "BOEING CO" },
    // Real shape found live: "Oracle Corp" -> common (ORCL) + preferred (ORCL-PD).
    "2": { cik_str: 1341439, ticker: "ORCL", title: "ORACLE CORP" },
    "3": { cik_str: 1341439, ticker: "ORCL-PD", title: "ORACLE CORP" },
    // Genuine different-company ambiguity must still drop (unchanged safety)
    // — real shape found live: "TARGET CORP" (Target, TGT) vs the raw-title-
    // distinct "Target Group Inc." (an unrelated micro-cap) both normalize
    // to "TARGET"; DIFFERENT titles is exactly the signal that keeps this
    // one dropped rather than resolved.
    "4": { cik_str: 10, ticker: "TGT", title: "TARGET CORP" },
    "5": { cik_str: 11, ticker: "CBDY", title: "Target Group Inc." },
    // A same-title tie between two equally-short clean tickers stays ambiguous.
    "6": { cik_str: 20, ticker: "AAAA", title: "TIE CORP" },
    "7": { cik_str: 20, ticker: "BBBB", title: "TIE CORP" },
  });
  assert.equal(map.get("BOEING"), "BA", "preferred-share ticker (hyphen) must never win over the common ticker");
  assert.equal(map.get("ORACLE"), "ORCL");
  assert.equal(map.get("TARGET"), undefined, "same-title-but-different-CIK collision with no clean-ticker tiebreak still drops (never guess)");
  assert.equal(map.get("TIE"), undefined, "a tie between two equally-short clean tickers stays ambiguous");
});

test("parseTxnRow maps the real API row, hand-checked", () => {
  const t = parseTxnRow(REAL_ROW, "2026-07-05");
  assert.equal(t.aid, "CONT_AWD_89243226FNE400212_8900_89243225DNE000022_8900");
  assert.equal(t.mod, "0");
  assert.equal(t.amt, 900000000);
  assert.equal(t.uei, "L8VHV5CNBV97");
  assert.equal(t.naics, "325180");
  assert.equal(t.ag, "Department of Energy");
  assert.ok(t.desc!.length <= 300);
  assert.equal(t.rt, "2026-07-05");
  assert.equal(t.tkr, null, "no mapping at parse time");
});

test("fetchRecentContracts: two sorted passes stop at the floor; deobligations kept; floor rows excluded", async () => {
  const calls: any[] = [];
  const mkRow = (aid: string, amt: number) => ({ ...REAL_ROW, "generated_internal_id": aid, "Transaction Amount": amt });
  const impl = async (_url: string, init: any) => {
    const body = JSON.parse(init.body);
    calls.push(body);
    const rows = body.order === "desc"
      ? [mkRow("A1", 900000000), mkRow("A2", 50000), mkRow("A3", 24999), mkRow("A4", 10)]
      : [mkRow("D1", -5400000), mkRow("D2", -25000), mkRow("D3", -24999), mkRow("D4", 0)];
    return { ok: true, status: 200, text: async () => JSON.stringify({ results: rows, page_metadata: { hasNext: true } }) };
  };
  const txns = await fetchRecentContracts(impl as any, Date.parse("2026-07-05T12:00:00Z"), 0);
  const ids = txns.map((t) => t.aid).sort();
  assert.deepEqual(ids, ["A1", "A2", "D1", "D2"], "kept |amt| >= floor only, both signs");
  assert.equal(calls.length, 2, "early stop: one page per pass despite hasNext");
  assert.ok(calls.every((c) => c.filters.time_period[0].date_type === "last_modified_date"),
    "must poll by last_modified_date (publication axis), never action_date");
  assert.ok(txns.every((t) => Math.abs(t.amt) >= CONTRACT_FLOOR_USD));
});

test("resolveTickers: cache wins, then exact name; unmatched large rows queue for parent; small unmatched stay null", () => {
  const map = buildTickerMap({ "0": { cik_str: 1, ticker: "BA", title: "Boeing Company" } });
  const cache: any = { UEI_CACHED: { tkr: "LDOS", mm: "name", at: "2026-07-01" } };
  const mk = (r: string, uei: string, amt: number) =>
    parseTxnRow({ ...REAL_ROW, "Recipient Name": r, "Recipient UEI": uei, "Transaction Amount": amt, "generated_internal_id": r }, "2026-07-05");
  const txns = [mk("THE BOEING COMPANY", "UEI_B", 30000), mk("Whoever LLC", "UEI_CACHED", 30000),
                mk("Unknown Sub LLC", "UEI_U", 2000000), mk("Tiny Vendor LLC", "UEI_T", 30000)];
  const { needParent } = resolveTickers(txns, map, cache);
  assert.equal(txns[0].tkr, "BA");
  assert.equal(txns[0].mm, "name");
  assert.equal(cache["UEI_B"].tkr, "BA", "resolution compounds into the UEI cache");
  assert.equal(txns[1].tkr, "LDOS");
  assert.equal(txns[1].mm, "cache");
  assert.deepEqual(needParent.map((t) => t.r), ["Unknown Sub LLC"], "only large unmatched rows fetch parents");
  assert.equal(txns[3].tkr, null, "small unmatched rows stay null — never fuzzy");
});

test("applyParentMatch resolves via award-detail parent and records the audit trail", () => {
  const map = buildTickerMap({ "0": { cik_str: 1, ticker: "LEU", title: "Centrus Energy Corp" } });
  const cache: any = {};
  const t = parseTxnRow(REAL_ROW, "2026-07-05");
  applyParentMatch(t, "CENTRUS ENERGY CORP", "PARENT_UEI", map, cache);
  assert.equal(t.tkr, "LEU");
  assert.equal(t.mm, "parent");
  assert.equal(t.mname, "CENTRUS ENERGY");
  assert.equal(t.pn, "CENTRUS ENERGY CORP");
  assert.equal(cache["L8VHV5CNBV97"].tkr, "LEU", "child UEI now cached forever");
});

test("archive round-trip: (aid,mod,amt) dedup; a corrected amount appends as a new vintage row", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "vtusa-"));
  const t0 = Date.parse("2026-07-05T12:00:00Z");
  const t = parseTxnRow(REAL_ROW, "2026-07-05");
  assert.equal(archiveContractTxns([t], dir, t0), 1);
  assert.equal(archiveContractTxns([t], dir, t0), 0, "same (aid,mod,amt) never twice");
  const corrected = { ...t, amt: 899000000, rt: "2026-07-06" };
  assert.equal(archiveContractTxns([corrected], dir, t0 + 86400_000), 1, "correction appends");
  // UEI cache persistence
  saveUeiCache({ X: { tkr: "BA", mm: "name", at: "2026-07-05" } } as any, dir);
  assert.equal(loadUeiCache(dir).X.tkr, "BA");
  fs.rmSync(dir, { recursive: true, force: true });
});

test("backfillContractsFromArchive: reads recent archived days (plain + gzipped), dedups by (aid,mod,amt), skips rows with no aid", () => {
  // backfillContractsFromArchive resolves its dir via usaDir(baseDir), which
  // appends "usaspending" to whatever baseDir is passed — same convention
  // archiveContractTxns/loadUeiCache already use in the "archive round-trip"
  // test above, so fixtures must land one level deeper than the tmpdir itself.
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "vtusa-backfill-"));
  const dir = path.join(root, "usaspending");
  fs.mkdirSync(dir, { recursive: true });
  const now = Date.parse("2026-09-10T12:00:00Z");
  const day0 = new Date(now).toISOString().slice(0, 10);
  const day1 = new Date(now - 86400_000).toISOString().slice(0, 10);
  const t1 = parseTxnRow({ ...REAL_ROW, "generated_internal_id": "BF-1" }, day0);
  const t2 = { ...parseTxnRow({ ...REAL_ROW, "generated_internal_id": "BF-1" }, day0) }; // exact dup key
  const t3 = parseTxnRow({ ...REAL_ROW, "generated_internal_id": "BF-2" }, day1);
  const noAid = { ...parseTxnRow(REAL_ROW, day1), aid: "" };
  fs.writeFileSync(path.join(dir, `${day0}.jsonl`), [t1, t2, noAid].map((t) => JSON.stringify(t)).join("\n") + "\n");
  fs.writeFileSync(path.join(dir, `${day1}.jsonl.gz`), zlib.gzipSync(JSON.stringify(t3) + "\n"));
  const out = backfillContractsFromArchive(root, now, 3);
  const ids = out.map((t) => t.aid).sort();
  assert.deepEqual(ids, ["BF-1", "BF-2"], "dedup by (aid,mod,amt) across a plain and a gzipped day; rows with no aid dropped");
});

test("first seen is the earliest day a row was read, in the page's copy only", () => {
  const today = parseTxnRow({ ...REAL_ROW, "generated_internal_id": "FS-1" }, "2026-09-10");
  const newToday = parseTxnRow({ ...REAL_ROW, "generated_internal_id": "FS-2" }, "2026-09-10");
  const before = [parseTxnRow({ ...REAL_ROW, "generated_internal_id": "FS-1" }, "2026-09-09"), parseTxnRow({ ...REAL_ROW, "generated_internal_id": "FS-1" }, "2026-09-08")];
  assert.deepEqual(withFirstSeen([today, newToday], before).map((t) => t.rt), ["2026-09-08", "2026-09-10"]);
  assert.equal(today.rt, "2026-09-10", "the row that goes to the archive keeps its stamp");
  // and a list read back from the archive does the same
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "vtusa-first-"));
  fs.mkdirSync(path.join(root, "usaspending"), { recursive: true });
  for (const t of [today, before[1]]) fs.writeFileSync(path.join(root, "usaspending", `${t.rt}.jsonl`), JSON.stringify(t) + "\n");
  assert.deepEqual(backfillContractsFromArchive(root, Date.parse("2026-09-10T12:00:00Z"), 3).map((t) => t.rt), ["2026-09-08"]);
});

test("backfillContractsFromArchive: respects the days window (older files outside it are not read)", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "vtusa-backfill-window-"));
  const dir = path.join(root, "usaspending");
  fs.mkdirSync(dir, { recursive: true });
  const now = Date.parse("2026-09-10T12:00:00Z");
  const tooOld = new Date(now - 10 * 86400_000).toISOString().slice(0, 10);
  fs.writeFileSync(
    path.join(dir, `${tooOld}.jsonl`),
    JSON.stringify(parseTxnRow({ ...REAL_ROW, "generated_internal_id": "OLD-1" }, tooOld)) + "\n",
  );
  const out = backfillContractsFromArchive(root, now, 3);
  assert.deepEqual(out, [], "a day 10 days back is outside the default 3-day backfill window");
});

test("refreshContractsCache: cold cache backfills from the on-disk usaspending archive when the live poll throws (USAspending outage must not report empty over real archived contracts)", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-usa-coldcache-"));
  const prevDataDir = process.env.DATA_DIR;
  process.env.DATA_DIR = base;
  _resetContractsCacheForTests();
  try {
    const dir = path.join(base, "datacore_archive", "usaspending");
    fs.mkdirSync(dir, { recursive: true });
    const today = new Date().toISOString().slice(0, 10);
    fs.writeFileSync(
      path.join(dir, `${today}.jsonl`),
      JSON.stringify(parseTxnRow({ ...REAL_ROW, "generated_internal_id": "COLD-1" }, today)) + "\n",
    );
    assert.equal(latestContracts(), null, "cache must still be cold going into this cycle");
    const throwingFetch = (async () => { throw new Error("USAspending unreachable"); }) as any;
    await refreshContractsCache(throwingFetch);
    const cached = latestContracts();
    assert.ok(cached, "cache must be populated, not left null, despite the live poll throwing");
    assert.equal(cached!.txns.length, 1);
    assert.equal(cached!.txns[0].aid, "COLD-1", "backfilled from the archived txn, not fabricated");
  } finally {
    _resetContractsCacheForTests();
    if (prevDataDir === undefined) delete process.env.DATA_DIR; else process.env.DATA_DIR = prevDataDir;
  }
});

test("refreshContractsCache: an empty-but-non-throwing live poll also backfills from disk when the cache is cold (not just the throw path)", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-usa-coldcache-empty-"));
  const prevDataDir = process.env.DATA_DIR;
  process.env.DATA_DIR = base;
  _resetContractsCacheForTests();
  try {
    const dir = path.join(base, "datacore_archive", "usaspending");
    fs.mkdirSync(dir, { recursive: true });
    const today = new Date().toISOString().slice(0, 10);
    fs.writeFileSync(
      path.join(dir, `${today}.jsonl`),
      JSON.stringify(parseTxnRow({ ...REAL_ROW, "generated_internal_id": "COLD-2" }, today)) + "\n",
    );
    const emptyFetch = (async (url: string) => {
      if (String(url).includes("company_tickers")) {
        return { ok: true, status: 200, text: async () => JSON.stringify({}) };
      }
      return { ok: true, status: 200, text: async () => JSON.stringify({ results: [], page_metadata: { hasNext: false } }) };
    }) as any;
    await refreshContractsCache(emptyFetch);
    const cached = latestContracts();
    assert.ok(cached, "cache must be populated from disk, not left null, on an empty-but-successful poll");
    assert.equal(cached!.txns.length, 1);
    assert.equal(cached!.txns[0].aid, "COLD-2");
  } finally {
    _resetContractsCacheForTests();
    if (prevDataDir === undefined) delete process.env.DATA_DIR; else process.env.DATA_DIR = prevDataDir;
  }
});

test("refreshContractsCache: a transient empty poll never overwrites an already-good cache with a stale archive read", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-usa-warmcache-"));
  const prevDataDir = process.env.DATA_DIR;
  process.env.DATA_DIR = base;
  _resetContractsCacheForTests();
  try {
    const goodFetch = (async (url: string, init?: { body?: string }) => {
      if (String(url).includes("company_tickers")) {
        return { ok: true, status: 200, text: async () => JSON.stringify({}) };
      }
      const body = JSON.parse(init?.body || "{}");
      const rows = body.order === "desc" ? [{ ...REAL_ROW, "generated_internal_id": "WARM-1" }] : [];
      return { ok: true, status: 200, text: async () => JSON.stringify({ results: rows, page_metadata: { hasNext: false } }) };
    }) as any;
    await refreshContractsCache(goodFetch);
    assert.equal(latestContracts()!.txns.length, 1, "warm the cache first");

    const emptyFetch = (async (url: string) => {
      if (String(url).includes("company_tickers")) {
        return { ok: true, status: 200, text: async () => JSON.stringify({}) };
      }
      return { ok: true, status: 200, text: async () => JSON.stringify({ results: [], page_metadata: { hasNext: false } }) };
    }) as any;
    await refreshContractsCache(emptyFetch);
    assert.equal(latestContracts()!.txns.length, 1, "an empty poll must not blank out an already-warm cache");
    assert.equal(latestContracts()!.txns[0].aid, "WARM-1");
  } finally {
    _resetContractsCacheForTests();
    if (prevDataDir === undefined) delete process.env.DATA_DIR; else process.env.DATA_DIR = prevDataDir;
  }
});

test("routes.ts boots the contracts poll and registers /api/data/contracts; manifest exists with the DUNS + DoD honesty lines", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes("bootContractsPoll()"), "contracts poll must boot eagerly");
  assert.ok(routes.includes('"/api/data/contracts"'), "contracts route registered");
  const manifest = JSON.parse(fs.readFileSync(path.join(here, "..", "datacore", "manifests", "usaspending.json"), "utf8"));
  assert.equal(manifest.stream, "usaspending");
  assert.ok(String(manifest.license).includes("DUNS"), "D&B DUNS restriction must be stated");
  assert.ok(String(manifest.confidence_model).includes("90 DAYS"), "DoD publication-delay honesty must be stated");
  assert.ok(JSON.stringify(manifest).includes("25,000") || JSON.stringify(manifest).includes("$25"), "explicit cap stated");
});
