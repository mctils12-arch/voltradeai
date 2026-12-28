/**
 * usaSpending.ts — USAspending.gov federal contract-award pipeline.
 * Stream #4 of the DATA STREAM EXPANSION build order (hypothesis + ladder
 * filed in research/open_questions.md BEFORE the build; endpoint behavior
 * live-verified 2026-07-05 — see the research annex there).
 *
 * HYPOTHESIS (gate 2, not attempted here): large award/market-cap ratios
 * move SMALL caps with a lag; the filing feed beats news wires — for
 * CIVILIAN agencies only. DoD/USACE publish ~90 DAYS late (verified), so
 * gate-2 work must exclude or separately cohort DoD rows. rt (as-seen
 * date) is the ONLY honest event date for returns math — action_date is
 * the signature date, not publication.
 *
 * EXPLICIT CAP (stated, never silent): contracts A-D with
 * |Transaction Amount| >= $25,000 — measured to keep 99.74% of positive
 * obligated dollars in ~20% of rows (2026-06-30, n=6,691). Deobligations
 * (negative) kept symmetrically. Because the API's award_amounts filter
 * applies to the award's LIFETIME total (verified trap), the floor is
 * applied client-side via two sorted passes with early stop.
 *
 * TICKER MAPPING (gate 1's hard part; precision-first, NEVER fuzzy):
 * exact normalized-name match against SEC company_tickers.json, then —
 * for large unmatched rows — the award-detail endpoint's FPDS-reported
 * parent (NEVER the recipient-profile endpoint: its parent data is
 * vintage-less and demonstrably wrong). Unmatched rows archive with
 * tkr:null and are SKIPPED by consumers. Every resolved UEI lands in a
 * persistent cache — resolved forever (BUILD-FIRST #2).
 *
 * LICENSE: US-government work, free incl. commercial; attribution
 * "USAspending.gov, U.S. Department of the Treasury". RESTRICTION:
 * legacy DUNS numbers are D&B-proprietary — this stream stores UEI ONLY.
 */

import fs from "fs";
import path from "path";
import zlib from "zlib";
import { gzipDayFile } from "./gzipDayFile";
import { archiveBaseDir } from "./datacoreArchive";
import { resolveCacheItems } from "./cacheBackfill";
import { trackSet } from "./heapDiag";

export const CONTRACT_FLOOR_USD = 25_000;
export const PARENT_LOOKUP_MIN_USD = 1_000_000;
export const PARENT_LOOKUPS_PER_CYCLE = 150;
const PAGE_LIMIT = 100;
const MAX_PAGES_PER_PASS = 120; // ~12k rows/pass; early stop hits far sooner

export interface ContractTxn {
  aid: string;          // generated_internal_id (award key)
  piid: string | null;
  mod: string | null;   // "0" = new award
  ad: string | null;    // action_date (signature date — never the event date)
  amt: number;          // federal_action_obligation for this action
  r: string | null;     // recipient name as reported (raw, always kept)
  uei: string | null;   // SAM UEI (never DUNS)
  rid: string | null;
  pn: string | null;    // parent recipient name (award-detail, when fetched)
  puei: string | null;
  tkr: string | null;   // matched ticker or null (null = unmatched, skipped)
  mm: "cache" | "name" | "parent" | null; // match method (gate-1 audit key)
  mname: string | null; // the exact name string that matched
  ag: string | null;    // awarding toptier agency
  sub: string | null;
  naics: string | null;
  psc: string | null;
  atype: string | null;
  desc: string | null;  // truncated 300 chars
  rt: string;           // as-seen UTC date — the honest event date
}

// ── Name normalization (precision-first) ────────────────────────────────────

const SUFFIX_TOKENS = new Set([
  "THE", "INC", "INCORPORATED", "CORP", "CORPORATION", "LLC", "L.L.C", "CO",
  "COMPANY", "LTD", "LIMITED", "LP", "L.P", "PLC", "HOLDINGS", "HOLDING",
  "GROUP", "INTERNATIONAL", "INTL",
]);

/** Uppercase, strip punctuation and corporate suffix tokens. Returns "" only
 *  for a truly degenerate residue (empty or a single character) — a
 *  too-aggressive strip must yield NO match, never a wrong one.
 *  GATE-1 FINDING 2026-07-24 (research/experiments.md): the prior guard
 *  (`tokens.length < 2 && out.length < 5`) rejected every real one-word
 *  corporate name under 5 chars, silently dropping RTX Corp (Raytheon's
 *  publicly-traded parent — RTX has 3 chars, 1 token) and ~340 other real
 *  S&P/Nasdaq-listed single-token names (3M, BP, CSX, DOW, PPL, EQT, ...)
 *  from ever entering the ticker map. A single 2-char-minimum floor still
 *  blocks genuinely empty/degenerate residues (e.g. "Co, Inc." -> "").  */
export function normalizeCompanyName(s: string | null | undefined): string {
  if (!s) return "";
  const tokens = String(s).toUpperCase().replace(/[^A-Z0-9 ]+/g, " ").split(/\s+/)
    .filter((t) => t && !SUFFIX_TOKENS.has(t));
  const out = tokens.join(" ").trim();
  if (out.length < 2) return "";
  return out;
}

/** Builds normalized-name -> ticker from SEC company_tickers.json
 *  ({"0":{cik_str,ticker,title},...}).
 *  GATE-1 FINDING 2026-07-24 (research/experiments.md, live pull of the
 *  real file): of 1,422 normalized-name collisions, 1,414 (99.4%) share the
 *  EXACT SAME raw title and differ only by ticker — a company's own
 *  preferred-share/ETN/foreign-OTC family (e.g. "Boeing Co" -> BA + the
 *  preferred BA-PA; "UBS AG" -> 20 ETN tickers), never a genuine identity
 *  ambiguity. The unconditional "any ticker mismatch -> drop both" rule
 *  was silently deleting Boeing, Oracle, and hundreds of others from the
 *  map. FIX: same-title collisions resolve to the single shortest ticker
 *  that carries no "-"/"." (those mark preferred/class-suffixed lines —
 *  BAC-PB, GOOGL-style class tickers stay excluded from this pool); if
 *  that shortest candidate isn't unique, or the titles genuinely differ
 *  (only 8/1,422 keys, e.g. "Target Corp" vs "Target Group Inc." — real
 *  different companies), the key is dropped exactly as before — ambiguity
 *  must never guess. */
export function buildTickerMap(json: any): Map<string, string> {
  const groups = new Map<string, { ticker: string; title: string }[]>();
  for (const row of Object.values(json || {}) as any[]) {
    const key = normalizeCompanyName(row?.title);
    if (!key || !row?.ticker) continue;
    const arr = groups.get(key);
    if (arr) arr.push({ ticker: row.ticker, title: String(row.title) });
    else groups.set(key, [{ ticker: row.ticker, title: String(row.title) }]);
  }
  const m = new Map<string, string>();
  groups.forEach((rows, key) => {
    const tickers = Array.from(new Set(rows.map((r) => r.ticker)));
    if (tickers.length === 1) { m.set(key, tickers[0]); return; }
    const sameTitle = new Set(rows.map((r) => r.title)).size === 1;
    if (sameTitle) {
      const clean = tickers.filter((t) => !t.includes("-") && !t.includes("."));
      if (clean.length) {
        const minLen = Math.min(...clean.map((t) => t.length));
        const shortest = clean.filter((t) => t.length === minLen);
        if (shortest.length === 1) { m.set(key, shortest[0]); return; }
      }
    }
    // genuine ambiguity (different companies, or an unresolvable tie) — never guess.
  });
  return m;
}

// ── Transaction parsing (field names are the API's display names) ──────────

export function parseTxnRow(row: any, rt: string): ContractTxn {
  return {
    aid: String(row["generated_internal_id"] || ""),
    piid: row["Award ID"] ?? null,
    mod: row["Mod"] != null ? String(row["Mod"]) : null,
    ad: row["Action Date"] ?? null,
    amt: Number(row["Transaction Amount"] ?? 0),
    r: row["Recipient Name"] ?? null,
    uei: row["Recipient UEI"] ?? null,
    rid: row["recipient_id"] ?? null,
    pn: null, puei: null, tkr: null, mm: null, mname: null,
    ag: row["Awarding Agency"] ?? null,
    sub: row["Awarding Sub Agency"] ?? null,
    naics: row["NAICS"]?.code ?? null,
    psc: row["PSC"]?.code ?? null,
    atype: row["Award Type"] ?? null,
    desc: row["Transaction Description"] ? String(row["Transaction Description"]).slice(0, 300) : null,
    rt,
  };
}

// ── Fetch (injectable; two sorted passes with early stop at the floor) ─────

type FetchFn = (url: string, init?: any) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;
const UA = { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)", "Content-Type": "application/json" };
const TXN_URL = "https://api.usaspending.gov/api/v2/search/spending_by_transaction/";
const AWARD_URL = "https://api.usaspending.gov/api/v2/awards/";

const TXN_FIELDS = [
  "Award ID", "Mod", "Recipient Name", "Recipient UEI", "recipient_id",
  "Action Date", "Transaction Amount", "Transaction Description",
  "Award Type", "Awarding Agency", "Awarding Sub Agency", "NAICS", "PSC",
  "generated_internal_id",
];

async function postJson(fetchImpl: FetchFn, url: string, body: any): Promise<any> {
  const r = await fetchImpl(url, {
    method: "POST", headers: UA, body: JSON.stringify(body),
    signal: AbortSignal.timeout(20000) as any,
  });
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return JSON.parse(await r.text());
}

/** One sorted pagination pass; stops when the floor is crossed (results are
 *  monotone in Transaction Amount under the sort). */
async function passAboveFloor(
  fetchImpl: FetchFn, start: string, end: string, order: "desc" | "asc",
  rt: string, delayMs: number,
): Promise<ContractTxn[]> {
  const out: ContractTxn[] = [];
  for (let page = 1; page <= MAX_PAGES_PER_PASS; page++) {
    const d = await postJson(fetchImpl, TXN_URL, {
      filters: {
        time_period: [{ start_date: start, end_date: end, date_type: "last_modified_date" }],
        award_type_codes: ["A", "B", "C", "D"],
      },
      fields: TXN_FIELDS,
      limit: PAGE_LIMIT, page, sort: "Transaction Amount", order,
    });
    const rows: any[] = d?.results || [];
    let crossed = false;
    for (const row of rows) {
      const amt = Number(row["Transaction Amount"] ?? 0);
      const past = order === "desc" ? amt < CONTRACT_FLOOR_USD : amt > -CONTRACT_FLOOR_USD;
      if (past) { crossed = true; break; }
      out.push(parseTxnRow(row, rt));
    }
    if (crossed || !d?.page_metadata?.hasNext) break;
    if (delayMs > 0) await new Promise((res) => setTimeout(res, delayMs));
  }
  return out;
}

export async function fetchRecentContracts(
  fetchImpl: FetchFn = fetch as any, nowMs?: number, delayMs = 150,
): Promise<ContractTxn[]> {
  const now = nowMs ?? Date.now();
  const rt = new Date(now).toISOString().slice(0, 10);
  const start = new Date(now - 2 * 86400_000).toISOString().slice(0, 10);
  const end = rt;
  // positives descending (stop at +floor), then negatives ascending
  // (stop at -floor) — deobligations kept symmetrically without paging
  // through the ~80% of rows below the floor.
  const pos = await passAboveFloor(fetchImpl, start, end, "desc", rt, delayMs);
  const neg = await passAboveFloor(fetchImpl, start, end, "asc", rt, delayMs);
  const seen = new Set<string>();
  return [...pos, ...neg].filter((t) => {
    const k = `${t.aid}|${t.mod}|${t.amt}`;
    if (!t.aid || seen.has(k)) return false;
    seen.add(k);
    return true;
  });
}

/** Award-detail parent (the ONLY trustworthy parent source — the FPDS
 *  record on the award itself; the recipient-profile endpoint aggregates
 *  vintage-less SAM history and returns provably wrong parents). */
export async function fetchAwardParent(
  aid: string, fetchImpl: FetchFn = fetch as any,
): Promise<{ pn: string | null; puei: string | null }> {
  const r = await fetchImpl(`${AWARD_URL}${encodeURIComponent(aid)}/`, {
    headers: UA, signal: AbortSignal.timeout(15000) as any,
  });
  if (!r.ok) throw new Error(`award ${aid} -> ${r.status}`);
  const d = JSON.parse(await r.text());
  return {
    pn: d?.recipient?.parent_recipient_name ?? null,
    puei: d?.recipient?.parent_recipient_uei ?? null,
  };
}

// ── Ticker resolution (cache -> name -> parent; never fuzzy) ───────────────

export interface UeiCache { [uei: string]: { tkr: string; mm: string; at: string } }

export function resolveTickers(
  txns: ContractTxn[], tickerMap: Map<string, string>, ueiCache: UeiCache,
): { resolved: ContractTxn[]; needParent: ContractTxn[] } {
  const needParent: ContractTxn[] = [];
  for (const t of txns) {
    if (t.uei && ueiCache[t.uei]) {
      t.tkr = ueiCache[t.uei].tkr; t.mm = "cache"; t.mname = null;
      continue;
    }
    const key = normalizeCompanyName(t.r);
    const hit = key ? tickerMap.get(key) : undefined;
    if (hit) {
      t.tkr = hit; t.mm = "name"; t.mname = key;
      if (t.uei) ueiCache[t.uei] = { tkr: hit, mm: "name", at: t.rt };
    } else if (Math.abs(t.amt) >= PARENT_LOOKUP_MIN_USD) {
      needParent.push(t);
    }
  }
  return { resolved: txns, needParent };
}

export function applyParentMatch(
  t: ContractTxn, pn: string | null, puei: string | null,
  tickerMap: Map<string, string>, ueiCache: UeiCache,
): void {
  t.pn = pn; t.puei = puei;
  if (puei && ueiCache[puei]) {
    t.tkr = ueiCache[puei].tkr; t.mm = "parent"; t.mname = null;
  } else {
    const key = normalizeCompanyName(pn);
    const hit = key ? tickerMap.get(key) : undefined;
    if (hit) {
      t.tkr = hit; t.mm = "parent"; t.mname = key;
      if (t.uei) ueiCache[t.uei] = { tkr: hit, mm: "parent", at: t.rt };
    }
  }
}

// ── Archive + persistent UEI cache ──────────────────────────────────────────

const archivedKeys = new Set<string>();
trackSet("usaSpending.archivedKeys", archivedKeys, 300_000); // memory audit 2026-11-03 A0
let seeded = false;

function usaDir(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "usaspending");
}

export function loadUeiCache(baseDir?: string): UeiCache {
  try { return JSON.parse(fs.readFileSync(path.join(usaDir(baseDir), "ueimap.json"), "utf8")); }
  catch { return {}; }
}

export function saveUeiCache(cache: UeiCache, baseDir?: string): void {
  try {
    fs.mkdirSync(usaDir(baseDir), { recursive: true });
    fs.writeFileSync(path.join(usaDir(baseDir), "ueimap.json"), JSON.stringify(cache));
  } catch {}
}

function seedSeen(dir: string, nowMs: number): void {
  for (let i = 0; i < 3; i++) {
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
        try { const o = JSON.parse(line); archivedKeys.add(`${o.aid}|${o.mod}|${o.amt}`); } catch {}
      }
    }
  }
}

/** Dedup by (aid,mod,amt): an FPDS correction restating the same action
 *  with a NEW amount appends as a new row with its own rt — the vintage
 *  record, same discipline as fredMacro. */
export function archiveContractTxns(txns: ContractTxn[], baseDir?: string, nowMs?: number): number {
  const dir = usaDir(baseDir);
  const now = nowMs ?? Date.now();
  if (!seeded) { seedSeen(dir, now); seeded = true; }
  const fresh = txns.filter((t) => t.aid && !archivedKeys.has(`${t.aid}|${t.mod}|${t.amt}`));
  if (!fresh.length) return 0;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const fp = path.join(dir, `${new Date(now).toISOString().slice(0, 10)}.jsonl`);
    fs.appendFileSync(fp, fresh.map((t) => JSON.stringify(t)).join("\n") + "\n");
    fresh.forEach((t) => archivedKeys.add(`${t.aid}|${t.mod}|${t.amt}`));
    if (archivedKeys.size > 300_000) archivedKeys.clear(); // bound memory
    return fresh.length;
  } catch (e: any) {
    console.error("[datacore] usaspending archive:", e?.message || e);
    return 0;
  }
}

export function gzipOldUsaDays(baseDir?: string, nowMs?: number): number {
  const dir = usaDir(baseDir);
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

/** Reconstructs a cache-shaped txn list from the on-disk usaspending
 *  archive — used to backfill a cold cache when a boot's live poll throws
 *  (USAspending transient outage / fetch failure) or comes back with zero
 *  txns before any cache exists. Same cold-cache-no-disk-backfill fix
 *  already shipped for edgarForm4.ts/sec8kEarnings.ts/edgar13f.ts's
 *  identically-shaped backfill helpers (research/open_questions.md's
 *  cold-cache-no-disk-backfill table named usaSpending.ts as one of the
 *  16 remaining vulnerable modules, "new reader needed"). Dedups by
 *  (aid,mod,amt) exactly like `archiveContractTxns`'s own vintage-row
 *  discipline, newest day first, since a cache is meant to reflect the
 *  most recently seen txns, not the oldest; `rt` is the earliest day of
 *  those read, the day we first saw the action. */
export function backfillContractsFromArchive(baseDir?: string, nowMs?: number, days = 3): ContractTxn[] {
  const dir = usaDir(baseDir);
  const now = nowMs ?? Date.now();
  const out: ContractTxn[] = [];
  const seen = new Map<string, ContractTxn>();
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
          const t: ContractTxn = JSON.parse(line);
          const k = `${t.aid}|${t.mod}|${t.amt}`;
          if (!t.aid) continue;
          const held = seen.get(k);
          if (held) { if (t.rt < held.rt) held.rt = t.rt; continue; }
          seen.set(k, t);
          out.push(t);
        } catch { continue; }
      }
    }
  }
  return out;
}

// ── Cache + poll loop ───────────────────────────────────────────────────────

let cache: { at: number; txns: ContractTxn[] } | null = null;
let polling = false;

export function latestContracts(): { at: number; txns: ContractTxn[] } | null {
  return cache;
}

const FIRST_SEEN_DAYS = 5; // a changed award stays in the two-day search window; this covers it and a gap

/** The rows with the day each was FIRST seen: a poll stamps every row it reads
 *  with today, also those it has read before. Copies, so what is archived keeps
 *  its own stamp. */
export function withFirstSeen(txns: readonly ContractTxn[], earlier: readonly ContractTxn[]): ContractTxn[] {
  const first = new Map<string, string>();
  for (const t of earlier) {
    const k = `${t.aid}|${t.mod}|${t.amt}`, had = first.get(k);
    if (had === undefined || t.rt < had) first.set(k, t.rt);
  }
  return txns.map((t) => {
    const at = first.get(`${t.aid}|${t.mod}|${t.amt}`);
    return at !== undefined && at < t.rt ? { ...t, rt: at } : t;
  });
}

/** What the page gets: the `n` largest actions, and the `n` largest of those
 *  matched to a listed company, so that its "Listed companies only" list is not
 *  just what is left of the first `n`. Largest first, each row once. */
export function contractsForPage<T extends { amt: number; tkr: string | null }>(txns: readonly T[], n: number): { contracts: T[]; listedTotal: number; listedSent: number } {
  const listed = txns.filter((t) => !!t.tkr);
  const contracts = largestContracts([...new Set([...largestContracts(txns, n), ...largestContracts(listed, n)])], 2 * n);
  return { contracts, listedTotal: listed.length, listedSent: contracts.filter((t) => !!t.tkr).length };
}

/** The `n` largest contract actions by size, a large cut (negative amount)
 *  counted by its size too. The route sends these and the page calls them the
 *  largest: before 2026-12-27 it sent the first 500 held, which after a restart
 *  is the archive's order, not size. The held list is not reordered. */
export function largestContracts<T extends { amt: number }>(txns: readonly T[], n: number): T[] {
  return txns.slice().sort((a, b) => Math.abs(b.amt) - Math.abs(a.amt)).slice(0, n);
}

const SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json";
let tickerMapCache: { at: number; map: Map<string, string> } | null = null;

async function getTickerMap(fetchImpl: FetchFn): Promise<Map<string, string>> {
  if (tickerMapCache && Date.now() - tickerMapCache.at < 24 * 3600_000) return tickerMapCache.map;
  const r = await fetchImpl(SEC_TICKERS_URL, {
    headers: { "User-Agent": "voltradeai-datacore/1.0 (research@voltradeai.com)" },
    signal: AbortSignal.timeout(20000) as any,
  });
  if (!r.ok) throw new Error(`company_tickers ${r.status}`);
  const map = buildTickerMap(JSON.parse(await r.text()));
  tickerMapCache = { at: Date.now(), map };
  return map;
}

export async function refreshContractsCache(fetchImpl: FetchFn = fetch as any, nowMs?: number): Promise<void> {
  try {
    const txns = await fetchRecentContracts(fetchImpl, nowMs);
    const tickerMap = await getTickerMap(fetchImpl);
    const ueiCache = loadUeiCache();
    const { needParent } = resolveTickers(txns, tickerMap, ueiCache);
    // Parent lookups: only large unmatched rows, hard per-cycle budget —
    // fair-access politeness; unresolved rows simply stay tkr:null.
    for (const t of needParent.slice(0, PARENT_LOOKUPS_PER_CYCLE)) {
      try {
        const { pn, puei } = await fetchAwardParent(t.aid, fetchImpl);
        applyParentMatch(t, pn, puei, tickerMap, ueiCache);
      } catch {}
      await new Promise((res) => setTimeout(res, 150));
    }
    saveUeiCache(ueiCache);
    const next = resolveCacheItems(cache !== null, txns, () => backfillContractsFromArchive(undefined, nowMs));
    if (next) cache = { at: Date.now(), txns: withFirstSeen(next, cache?.txns ?? backfillContractsFromArchive(undefined, nowMs, FIRST_SEEN_DAYS)) };
    try { archiveContractTxns(txns, undefined, nowMs); } catch {}
    try { gzipOldUsaDays(undefined, nowMs); } catch {}
  } catch (e: any) {
    console.error("[datacore] usaspending refresh:", e?.message || e);
    const next = resolveCacheItems(cache !== null, [], () => backfillContractsFromArchive(undefined, nowMs));
    if (next) cache = { at: Date.now(), txns: next };
  }
}

export function _resetContractsCacheForTests(): void {
  cache = null;
}

/** 6h poll — USAspending loads FPDS nightly; extra cycles catch late DoD
 *  publication and corrections (each lands as a new vintage row). */
export function bootContractsPoll(intervalMs = 6 * 60 * 60_000): void {
  if (polling) return;
  polling = true;
  refreshContractsCache();
  setInterval(() => { refreshContractsCache(); }, intervalMs).unref?.();
}
