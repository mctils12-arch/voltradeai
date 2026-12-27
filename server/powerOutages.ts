/**
 * powerOutages.ts — customers without power now, by US county (RAW overlay, display-only; 2026-12-27).
 *
 * Source: MassOutage public API (massoutage.com), which reads the utilities' own outage maps every 5 to 20 minutes.
 * Keyless. Licence (massoutage.com/data/licence, read 2026-12-27): "All MassOutage data is free to use and show with
 * credit"; live counts may NOT be redistributed, resold or used to train AI. So: shown on the map with the credit,
 * never archived, never in /api/v1, never fed to a model.
 *
 * OLD COUNTS THAT LOOK LIVE. MassOutage fills in utilities it cannot read itself from ODIN, the county file of the US
 * Department of Energy's lab ORNL. On 2026-12-27 that file held nothing newer than 2026-12-08, and 13,298 of the 42,709
 * customers MassOutage showed out were those same numbers (24 utilities, every county of each equal to the file). So the
 * server reads ODIN too: while its newest report is over a day old, a utility whose counts are the file's counts is
 * `old`. So is a row whose own restoration estimate passed more than a day ago. Old rows are listed, never counted.
 *
 * One read per SERVER, at most every OUTAGE_TTL_MS and only while someone has the layer on (4 of the 10 points a minute
 * the API allows without a key). Boundary: no imports from trading logic.
 */

import { LAZY_TABLES } from "./lazyAssets";

export const OUTAGE_SOURCE_URL = "https://massoutage.com/";
const API = "https://massoutage.com/api/v1/live/";
export const OUTAGE_TTL_MS = 5 * 60_000;
/** Older than this, the reading is not shown as current. */
export const OUTAGE_STALE_MS = 30 * 60_000;
export const OLD_ETR_MS = 24 * 3_600_000;
const RETRY_MS = 60_000;
const ODIN_URL = "https://ornl.opendatasoft.com/api/explore/v2.1/catalog/datasets/odin-real-time-outages-county/records?"
  + new URLSearchParams({ select: "communitydescriptor,utility_id,sum(metersaffected) as n,max(reportedstarttime) as t", group_by: "communitydescriptor,utility_id", limit: "20000" });
const ODIN_TTL_MS = 3_600_000, ODIN_FROZEN_MS = 24 * 3_600_000;
/** This much of a utility's count found in the frozen file = the utility is that file. In the 2026-12-27 reading every utility was at 0 or 1. */
const OLD_SHARE = 0.8;
/** Utility numbers differ between the two sources now and then; from this count on, the same number in the same county is enough. */
const SAME_COUNT_MIN = 10;

export interface OutageUtility { name: string | null; out: number; etr: string | null; old: boolean }
export interface OutageCounty {
  fips: string; out: number;
  /** percent of the county's customers; null = no customer count to trust */
  pct: number | null;
  customers: number | null; utilities: OutageUtility[];
}
export interface OutageSet { at: number; read_at: string | null; counties: OutageCounty[]; old_out: number; old_counties: number }

const num = (x: unknown): number | null => (typeof x === "number" && Number.isFinite(x) ? x : null);
const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e));

/** ODIN's counts by county, but only while the file is frozen: a file that moves is a live source like any other. */
export interface FrozenFile { byUtility: Set<string>; byCount: Set<string> }
export function frozenFile(answer: unknown, nowMs: number): FrozenFile | null {
  const rows = (answer as { results?: unknown } | null)?.results;
  if (!Array.isArray(rows) || !rows.length) throw new Error("no ODIN rows in the answer");
  let newest = 0;
  const f: FrozenFile = { byUtility: new Set(), byCount: new Set() };
  for (const r of rows as Record<string, unknown>[]) {
    const n = num(r.n), t = Date.parse(String(r.t));
    if (Number.isFinite(t) && t <= nowMs) newest = Math.max(newest, t);
    if (!n) continue;
    f.byUtility.add(`${r.communitydescriptor}|${r.utility_id}|${n}`);
    if (n >= SAME_COUNT_MIN) f.byCount.add(`${r.communitydescriptor}|${n}`);
  }
  if (!newest) throw new Error("no ODIN report time in the answer");
  return nowMs - newest > ODIN_FROZEN_MS ? f : null;
}

/** The two answers as one set. Throws when an answer is not what the API documents, so a change is seen, not drawn as "no outages". */
export function joinOutages(map: unknown, byUtility: unknown, nowMs: number, frozen: FrozenFile | null = null): OutageSet {
  const counties = (map as { data?: { counties?: Record<string, unknown> } } | null)?.data?.counties;
  const u = (byUtility as { data?: { rows?: unknown; updated_at?: unknown } } | null)?.data;
  if (!counties || typeof counties !== "object" || Array.isArray(counties)) throw new Error("no county table in the answer");
  if (!u || !Array.isArray(u.rows)) throw new Error("no utility rows in the answer");
  const total = new Map<string, number>(), inFile = new Map<string, number>(), by = new Map<string, OutageUtility[]>();
  for (const r of u.rows as Record<string, unknown>[]) {
    const out = num(r?.customers_out) ?? 0, id = String(r?.utility_id);
    total.set(id, (total.get(id) ?? 0) + out);
    if (frozen?.byUtility.has(`${r?.fips}|${id}|${out}`) || frozen?.byCount.has(`${r?.fips}|${out}`)) inFile.set(id, (inFile.get(id) ?? 0) + out);
  }
  for (const r of u.rows as Record<string, unknown>[]) {
    const out = num(r?.customers_out), fips = String(r?.fips ?? "");
    if (!out || out < 0 || !/^\d{5}$/.test(fips)) continue;
    const etr = typeof r.etr === "string" && Number.isFinite(Date.parse(r.etr)) ? r.etr : null;
    const id = String(r.utility_id), old = (etr !== null && nowMs - Date.parse(etr) > OLD_ETR_MS) || (inFile.get(id) ?? 0) >= OLD_SHARE * (total.get(id) || 1);
    by.set(fips, [...(by.get(fips) ?? []), { name: typeof r.utility_name === "string" ? r.utility_name : null, out, etr, old }]);
  }
  const set: OutageSet = { at: nowMs, read_at: typeof u.updated_at === "string" ? u.updated_at : null, counties: [], old_out: 0, old_counties: 0 };
  for (const [fips, v] of Object.entries(counties)) {
    if (!/^\d{5}$/.test(fips) || !Array.isArray(v)) continue;
    const reported = num(v[0]) ?? 0, band = num(v[3]) ?? -1, customers = num(v[6]) || null;
    const utilities = (by.get(fips) ?? []).sort((a, b) => b.out - a.out);
    const old = Math.min(reported, utilities.filter((x) => x.old).reduce((n, x) => n + x.out, 0)), out = reported - old;
    if (old > 0) { set.old_out += old; set.old_counties++; }
    if (out <= 0) continue;
    set.counties.push({ fips, out, customers, pct: band >= 0 && customers ? Math.min(100, (out / customers) * 100) : null, utilities });
  }
  set.counties.sort((a, b) => b.out - a.out || (a.fips < b.fips ? -1 : 1));
  return set;
}

type FetchFn = (url: string, init?: RequestInit) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;
let cache: OutageSet | null = null;
let inflight: Promise<void> | null = null;
let odin: { at: number; frozen: FrozenFile | null } | null = null;
let failed: { at: number; message: string } | null = null;

async function refresh(fetchImpl: FetchFn, nowMs: number): Promise<void> {
  try {
    const get = async (url: string): Promise<unknown> => {
      const r = await fetchImpl(url, { headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" }, signal: AbortSignal.timeout(20_000) });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    };
    const odinRead = odin && nowMs - odin.at < ODIN_TTL_MS ? null : get(ODIN_URL)
      .then((a) => { odin = { at: nowMs, frozen: frozenFile(a, nowMs) }; })
      .catch((e) => console.error(`[datacore] power outages: ODIN not read (${errMsg(e)}); ${odin ? "the last copy is used" : "only restoration times mark old rows"}`));
    const [map, rows] = await Promise.all([get(API + "map"), get(API + "county-utilities"), odinRead]);
    cache = joinOutages(map, rows, nowMs, odin?.frozen ?? null);
    failed = null;
  } catch (e) {
    failed = { at: nowMs, message: errMsg(e) };
    console.error(`[datacore] power outages: ${failed.message}; serving ${cache ? "the last reading" : "nothing yet"}`);
  }
}

/** The shared reading, read again when it is due. Callers at the same time share one read; a held reading is served at once. */
export async function ensureOutages(fetchImpl: FetchFn = fetch, nowMs: number = Date.now()): Promise<OutageSet | null> {
  const due = !cache || nowMs - cache.at > OUTAGE_TTL_MS;
  if (due && !inflight && !(failed && nowMs - failed.at < RETRY_MS)) inflight = refresh(fetchImpl, nowMs).finally(() => { inflight = null; });
  // a reading too old to show is worth waiting for; one a few minutes past due is not
  if (inflight && (!cache || nowMs - cache.at > OUTAGE_STALE_MS)) await inflight;
  return cache;
}
export function _resetOutagesForTests(): void { cache = null; inflight = null; failed = null; odin = null; }

export function outagesAnswer(set: OutageSet | null, nowMs: number = Date.now()): Record<string, unknown> {
  const base = { kind: "raw", source: "MassOutage (massoutage.com), from the utilities' own outage maps", source_url: OUTAGE_SOURCE_URL };
  if (!set) return { ...base, error: failed?.message ?? "no reading yet", count: 0, counties: [] };
  const read = set.read_at ? Date.parse(set.read_at) : set.at, age = nowMs - (Number.isFinite(read) ? read : set.at);
  if (age > OUTAGE_STALE_MS) return { ...base, error: `the last reading is ${Math.round(age / 60_000)} minutes old`, read_at: set.read_at, count: 0, counties: [] };
  return {
    ...base, read_at: set.read_at ?? new Date(set.at).toISOString(), error: failed?.message ?? null, count: set.counties.length,
    out: set.counties.reduce((n, c) => n + c.out, 0), old_out: set.old_out, old_counties: set.old_counties, counties: set.counties,
  };
}

/** County shapes and names: the Census county file the cancer-rates layer already ships (loaded on first use). */
const COUNTIES_MAX_AGE_S = 7 * 86_400;

interface RouteRes { set(k: string, v: string): unknown; json(body: unknown): unknown; status(code: number): RouteRes }
export function registerPowerOutageRoutes(app: { get: (p: string, h: (req: unknown, res: RouteRes) => void) => void }): void {
  app.get("/api/data/us-counties", (_req, res) => {
    try {
      res.set("Cache-Control", `public, max-age=${COUNTIES_MAX_AGE_S}`);
      res.json(LAZY_TABLES.cdcCountiesTopo.get());
    } catch (e) {
      console.error("[datacore] county shapes route:", errMsg(e));
      res.set("Cache-Control", "no-store");
      res.status(500).json({ error: "county shapes unavailable" });
    }
  });
  app.get("/api/data/power-outages", async (_req, res) => {
    try {
      const body = outagesAnswer(await ensureOutages());
      res.set("Cache-Control", "public, max-age=60");
      res.json(body);
    } catch (e) {
      console.error("[datacore] power outages route:", errMsg(e));
      res.status(500).json({ kind: "raw", error: "power outages unavailable", count: 0, counties: [] });
    }
  });
}
