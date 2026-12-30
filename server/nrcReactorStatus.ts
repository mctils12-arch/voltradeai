/**
 * nrcReactorStatus.ts — NRC daily Power Reactor Status Reports (EDGE
 * DOCTRINE axis (a); the last unbuilt CLAUDE.md-named-style item from the
 * NEW DATA ROOTS charter's own build order — signal_ladder.json's
 * `nrc_outage_reports` entry, filed 2026-07-03, never built until now).
 *
 * SOURCE: nrc.gov's own "Power Status" raw data text file — one
 * pipe-delimited file per calendar year, updated daily (NRC states
 * reactor status is collected 4am-8am ET), keyless, no signup, public
 * domain (US government work). Verified live this session via direct
 * curl (not assumed from training-data memory — NRC has restructured
 * this page before): `ReportDt|Unit|Power` header, one row per operating
 * unit per day, `Power` is percent of rated thermal power (0-100,
 * sometimes >100 briefly due to instrument rounding — NOT clamped here,
 * passed through verbatim per the "parse defensively, never silently
 * reshape a government number" precedent).
 *
 * HYPOTHESIS (gate 2, not attempted here — this module is DATA-layer
 * only): unplanned power drops at large single-operator units move
 * regional power prices and the operator's stock same-week; the join
 * partner is `datacore/powerplants/us_power_plants.json`'s 58 nuclear
 * rows (unit MW + operator), open_questions.md POWER-PLANT SIGNAL
 * HYPOTHESES entry. LADDER: gate 1 (this file's `matchToRegistry`) =
 * NRC report parse reconciles against the registry's unit set; gate 2 =
 * outage-day operator returns vs a same-universe random-entry baseline,
 * needs a quarter of archived history per the filed plan.
 *
 * NAME RECONCILIATION: NRC reports at UNIT granularity ("Beaver Valley
 * 1", "Beaver Valley 2"); the WRI GPPD registry (us_power_plants.json)
 * rows are at PLANT granularity, one row per site even when it hosts
 * multiple units ("Beaver Valley" covers both). `matchToRegistry` strips
 * a trailing unit number and applies a small hand-verified alias table
 * for the plant-name spelling differences between NRC's report and WRI's
 * registry (e.g. "Arkansas Nuclear 1" -> "Arkansas Nuclear One", "D.C.
 * Cook 1" -> "Donald C Cook") — every alias below was checked against
 * both source strings directly, not inferred. Two registry plants are
 * EXPECTED to have zero NRC match: Indian Point 2 and Indian Point 3
 * (both permanently shut down 2020/2021, so they legitimately never
 * appear in a live 2026 NRC status file) — this is the honest,
 * documented exception, not a matching-logic defect.
 *
 * Boundary: no imports from trading logic (SPINOUT-READY DATA LAYER).
 */
import fs from "fs";
import path from "path";
import zlib from "zlib";
import { gzipDayFile } from "./gzipDayFile";
import { archiveBaseDir } from "./datacoreArchive";
import { LAZY_TABLES } from "./lazyAssets"; // us_power_plants.json: 1.2MB, read on first use (A7)
import { trackSet } from "./heapDiag";

const BASE_URL = "https://www.nrc.gov/reading-rm/doc-collections/event-status/reactor-status";

export interface ReactorStatusRow {
  date: string;   // YYYY-MM-DD
  unit: string;   // NRC unit name, verbatim
  power: number | null; // percent of rated thermal power
}

type FetchFn = (url: string, init?: any) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;

export function reactorStatusUrl(year: number): string {
  return `${BASE_URL}/${year}/${year}PowerStatus.txt`;
}

/** `ReportDt|Unit|Power` pipe-delimited, e.g. "8/3/2026 12:00:00 AM|Arkansas Nuclear 1|100".
 *  Defensive: skips malformed lines rather than throwing, matching the
 *  cropConditions/censusImports precedent of never letting one bad row
 *  kill the whole day's fetch. */
export function parseReactorStatus(text: string): ReactorStatusRow[] {
  const lines = text.split("\n");
  const out: ReactorStatusRow[] = [];
  for (const line of lines) {
    const parts = line.split("|");
    if (parts.length < 3) continue;
    const [dtRaw, unitRaw, powerRaw] = parts;
    if (dtRaw.trim() === "ReportDt") continue; // header
    const m = dtRaw.trim().match(/^(\d{1,2})\/(\d{1,2})\/(\d{4})/);
    if (!m) continue;
    const [, mo, da, yr] = m;
    const date = `${yr}-${mo.padStart(2, "0")}-${da.padStart(2, "0")}`;
    const unit = unitRaw.trim();
    if (!unit) continue;
    const power = powerRaw.trim() === "" ? null : Number(powerRaw.trim());
    out.push({ date, unit, power: Number.isFinite(power as number) ? (power as number) : null });
  }
  return out;
}

export function latestDay(rows: ReactorStatusRow[]): string {
  return rows.reduce((mx, r) => (r.date > mx ? r.date : mx), "");
}

// ── Gate 1: unit -> registry plant-name reconciliation ──────────────────────

// Hand-verified 2026-08-04 directly against both the live NRC file and
// datacore/powerplants/us_power_plants.json's 58 nuclear rows (exact raw
// registry strings, copy-checked — not re-typed from memory). Only the
// genuine leftover mismatches after normalizePlantName + stripUnitSuffix
// need an entry; most of the 95 NRC units resolve without one. Keyed by
// the NRC name's normalized+unit-stripped form; value is the EXACT raw
// registry plant name (normalized the same way as the registry index at
// match time, so a fix to normalizePlantName can't silently desync this
// table from the index it's compared against).
const ALIASES: Record<string, string> = {
  "arkansas nuclear": "Arkansas Nuclear One",
  "dc cook": "Donald C Cook",
  hatch: "Edwin I Hatch",
  fitzpatrick: "James A Fitzpatrick",
  farley: "Joseph M Farley",
  robinson: "H B Robinson",
  "hope creek": "PSEG Hope Creek Generating Station",
  salem: "PSEG Salem Generating Station",
  ginna: "R E Ginna Nuclear Power Plant",
  "south texas": "South Texas Project",
  "saint lucie": "St Lucie",
  susquehanna: "TalenEnergy Susquehanna",
  summer: "V C Summer",
};

// Plants that legitimately never appear in a live NRC status file, so a
// non-match here is the EXPECTED, documented outcome, not a parser
// defect. Compared against the normalized registry name (see
// normalizePlantName). Verified live this session (2026-08-04), not
// assumed: Indian Point 2/3 permanently shut down 2020/2021 (Entergy);
// Duane Arnold ceased power 2020-08-10 (derecho damage) and has been in
// SAFSTOR decommissioning since — zero rows anywhere in the full 2026
// feed confirms this independently of the news search — NRC accepted a
// license-transfer application in 2026-01 for a targeted ~2028-2029
// restart, but it is not an operating reactor as of this session.
export const EXPECTED_REGISTRY_ONLY = new Set(["indian point 2", "indian point 3", "duane arnold"]);

const SUFFIX_WORDS = [
  "generating station", "nuclear station", "nuclear power plant",
  "nuclear plant", "nuclear facility", "power plant", "power station",
  "energy center", "generation station", "station", "plant", "facility",
  "nuclear",
];

export function normalizePlantName(raw: string): string {
  let s = raw.toLowerCase().trim().replace(/[.,]/g, "").replace(/-/g, " ").replace(/\s+/g, " ");
  for (const suf of SUFFIX_WORDS) {
    if (s.endsWith(" " + suf)) { s = s.slice(0, -(suf.length + 1)).trim(); break; }
  }
  return s;
}

/** Strips a trailing unit number ("beaver valley 1" -> "beaver valley")
 *  UNLESS the digit is part of the plant's own formal name (Waterford 3
 *  has no unit 1/2; matches the registry as-is either way since its
 *  normalized form already ends "waterford 3"). */
function stripUnitSuffix(s: string): string {
  return s.replace(/\s+\d+$/, "").trim();
}

/** Alias values are raw registry strings, normalized through the SAME
 *  normalizePlantName every registry index uses, so this table can never
 *  drift out of sync with whatever it's compared against. Shared by
 *  matchToRegistry (gate 1) and joinToPlants (the map layer's per-unit ->
 *  per-plant grouping) so both use IDENTICAL name-resolution logic — a
 *  unit either resolves the same way in both, or the map layer would
 *  silently disagree with the gate-1 script about which plants match. */
function buildAliasNorm(): Map<string, string> {
  const aliasNorm = new Map<string, string>();
  for (const [k, v] of Object.entries(ALIASES)) aliasNorm.set(k, normalizePlantName(v));
  return aliasNorm;
}

/** Every normalized-name candidate a raw NRC unit string could resolve to
 *  (verbatim, unit-suffix-stripped, alias-mapped) — extracted from
 *  matchToRegistry so joinToPlants uses the exact same resolution order. */
function candidatesFor(unit: string, aliasNorm: Map<string, string>): string[] {
  const n = normalizePlantName(unit);
  const stripped = stripUnitSuffix(n);
  // Re-run suffix-word stripping after the unit number comes off — a name
  // like "River Bend Station 1" only exposes its "station" suffix once the
  // trailing "1" is gone (normalizePlantName's suffix check only fires
  // when the suffix word is what the string CURRENTLY ends with).
  const doubleStripped = normalizePlantName(stripped);
  return [
    n, stripped, doubleStripped,
    aliasNorm.get(n) || "", aliasNorm.get(stripped) || "", aliasNorm.get(doubleStripped) || "",
  ].filter(Boolean);
}

export interface MatchResult {
  matched: number;
  unmatched: string[];
  expectedGaps: string[]; // registry plants correctly absent from the NRC file
  unexpectedRegistryGaps: string[]; // registry plants absent from the NRC file with NO documented reason — a real finding, never silently dropped
  matchRate: number;
}

/** Gate 1: does every NRC unit name resolve to a registry plant? Pure
 *  function — no network, no fs — takes the already-parsed unit names and
 *  the already-loaded registry plant names so it is trivially unit-testable
 *  and reusable by scripts/nrc_gate1_registry_match.ts against live data. */
export function matchToRegistry(nrcUnitNames: string[], registryPlantNames: string[]): MatchResult {
  const registryNorm = new Map<string, string>(); // normalized -> original
  for (const name of registryPlantNames) registryNorm.set(normalizePlantName(name), name);
  const aliasNorm = buildAliasNorm();

  const uniqueUnits = [...new Set(nrcUnitNames)];
  const unmatched: string[] = [];
  const matchedRegistryNorms = new Set<string>();
  let matched = 0;
  for (const unit of uniqueUnits) {
    const hitNorm = candidatesFor(unit, aliasNorm).find((c) => registryNorm.has(c));
    if (hitNorm) { matched++; matchedRegistryNorms.add(hitNorm); }
    else unmatched.push(unit);
  }

  const allRegistryGaps = [...registryNorm.keys()].filter((rn) => !matchedRegistryNorms.has(rn));
  const expectedGaps = allRegistryGaps.filter((rn) => EXPECTED_REGISTRY_ONLY.has(rn));
  const unexpectedRegistryGaps = allRegistryGaps
    .filter((rn) => !EXPECTED_REGISTRY_ONLY.has(rn))
    .map((rn) => registryNorm.get(rn)!);

  return {
    matched,
    unmatched,
    expectedGaps,
    unexpectedRegistryGaps,
    matchRate: uniqueUnits.length ? matched / uniqueUnits.length : 0,
  };
}

// ── Map layer: per-plant live status (joins today's units onto registry lat/lon) ──

/** Raw registry row shape: datacore/powerplants/us_power_plants.json's
 *  compact tuple array, [name, mw, fuel, owner, lat, lon, verified]. `idx`
 *  is the row's position in the UNFILTERED file — entityGraph.ts's
 *  plantFacilityId(idx) is built from that same unfiltered array, so
 *  carrying it through here is what lets a map click join into the same
 *  Everything Graph facility node the static powerplants layer uses. */
type RawPlantRow = [string, number, string, string, number, number, number];

export interface RegistryNuclearPlant {
  idx: number;
  name: string;
  mw: number;
  owner: string;
  lat: number;
  lon: number;
}

export function loadRegistryNuclearPlants(rows: RawPlantRow[]): RegistryNuclearPlant[] {
  const out: RegistryNuclearPlant[] = [];
  rows.forEach((row, idx) => {
    if (row[2] !== "nuclear") return;
    out.push({ idx, name: row[0], mw: row[1], owner: row[3], lat: row[4], lon: row[5] });
  });
  return out;
}

export type PlantPowerStatus = "full" | "reduced" | "outage" | "unknown";

// Thresholds on percent-of-rated-thermal-power (NRC's own unit). Not tuned
// against any outcome — this is a RAW display bucketing, no trading claim,
// so no RULE REVIEW evidence gate applies (CLAUDE.md's threshold-evidence
// requirement governs trade-affecting rules, not a map-color cutoff).
export const FULL_POWER_THRESHOLD = 95;
export const OUTAGE_THRESHOLD = 5;

export interface PlantReactorStatus {
  idx: number;
  name: string;
  lat: number;
  lon: number;
  mw: number;
  owner: string;
  units: { unit: string; power: number | null }[];
  avgPower: number | null; // mean of today's non-null unit readings; null if every unit is unreported
  status: PlantPowerStatus;
}

/** Groups today's NRC unit rows onto their registry plant (same name
 *  resolution as matchToRegistry — an unmatched unit is skipped here
 *  exactly as it's reported unmatched there, never guessed at a nearby
 *  plant) and buckets each plant's mean reported power into a status.
 *  Multi-unit plants average across units — a single-unit outage at an
 *  otherwise-full plant reads as "reduced," not "outage"; the unit-level
 *  breakdown stays in `units` for the click-through detail to show which
 *  unit is actually down, never collapsed away. */
export function joinToPlants(rows: ReactorStatusRow[], registry: RegistryNuclearPlant[]): PlantReactorStatus[] {
  const registryNorm = new Map<string, RegistryNuclearPlant>();
  for (const p of registry) registryNorm.set(normalizePlantName(p.name), p);
  const aliasNorm = buildAliasNorm();

  const byPlant = new Map<string, { plant: RegistryNuclearPlant; units: { unit: string; power: number | null }[] }>();
  for (const row of rows) {
    const hitNorm = candidatesFor(row.unit, aliasNorm).find((c) => registryNorm.has(c));
    if (!hitNorm) continue; // unresolved unit — surfaced honestly by matchToRegistry/the gate-1 script; this view drops it rather than guessing a plant
    if (!byPlant.has(hitNorm)) byPlant.set(hitNorm, { plant: registryNorm.get(hitNorm)!, units: [] });
    byPlant.get(hitNorm)!.units.push({ unit: row.unit, power: row.power });
  }

  return Array.from(byPlant.values()).map(({ plant, units }) => {
    const powers = units.map((u: { unit: string; power: number | null }) => u.power).filter((p: number | null): p is number => p !== null);
    const avgPower = powers.length ? powers.reduce((a: number, b: number) => a + b, 0) / powers.length : null;
    const status: PlantPowerStatus =
      avgPower === null ? "unknown" :
      avgPower >= FULL_POWER_THRESHOLD ? "full" :
      avgPower <= OUTAGE_THRESHOLD ? "outage" : "reduced";
    return { idx: plant.idx, name: plant.name, lat: plant.lat, lon: plant.lon, mw: plant.mw, owner: plant.owner, units, avgPower, status };
  });
}

// ── Fetch ─────────────────────────────────────────────────────────────────

export async function fetchReactorStatus(fetchImpl: FetchFn = fetch as any,
                                         nowMs?: number): Promise<ReactorStatusRow[]> {
  const year = new Date(nowMs ?? Date.now()).getUTCFullYear();
  const rows = await fetchReactorYear(year, fetchImpl);
  // NRC posts the new year's file with only its header before the first report
  // (read 2026-12-27 for 2027), so an empty current year means the newest day
  // is still in last year's file.
  if (rows === null) return []; // the fetch itself failed: last year's file is not today's answer
  return rows.length ? rows : (await fetchReactorYear(year - 1, fetchImpl)) ?? [];
}

/** Newest day's rows of one calendar-year file; [] when it holds none, null when it could not be read. */
async function fetchReactorYear(year: number, fetchImpl: FetchFn): Promise<ReactorStatusRow[] | null> {
  try {
    const r = await fetchImpl(reactorStatusUrl(year), {
      headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" },
      signal: AbortSignal.timeout(30000) as any,
    });
    if (!r.ok) {
      console.error(`[datacore] nrcreactorstatus -> ${r.status}`);
      return null;
    }
    const rows = parseReactorStatus(await r.text());
    const latest = latestDay(rows);
    return latest ? rows.filter((row) => row.date === latest) : [];
  } catch (e: any) {
    console.error("[datacore] nrcreactorstatus fetch:", e?.message || e);
    return null;
  }
}

// ── Archive (event-identity dedup date|unit, day-file per fetch) ────────────

const seenRows = new Set<string>();
trackSet("nrcReactorStatus.seenRows", seenRows); // memory audit 2026-11-03 A0
let seeded = false;

const rowKey = (r: ReactorStatusRow) => `${r.date}|${r.unit}`;

function statusDir(baseDir?: string): string {
  return path.join(baseDir || archiveBaseDir(), "nrcreactorstatus");
}

function seedSeen(dir: string): void {
  try {
    for (const f of fs.readdirSync(dir)) {
      if (!/^\d{4}-\d{2}-\d{2}\.jsonl(\.gz)?$/.test(f)) continue;
      const fp = path.join(dir, f);
      let text: string;
      try {
        text = f.endsWith(".gz")
          ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
          : fs.readFileSync(fp, "utf8");
      } catch { continue; }
      for (const line of text.split("\n")) {
        if (!line) continue;
        try { seenRows.add(rowKey(JSON.parse(line))); } catch {}
      }
    }
  } catch {}
}

export function archiveReactorStatus(rows: ReactorStatusRow[], baseDir?: string, nowMs?: number): number {
  if (!rows.length) return 0;
  const dir = statusDir(baseDir);
  if (!seeded) { seedSeen(dir); seeded = true; }
  const fresh = rows.filter((r) => !seenRows.has(rowKey(r)));
  if (!fresh.length) return 0;
  try {
    fs.mkdirSync(dir, { recursive: true });
    const day = new Date(nowMs ?? Date.now()).toISOString().slice(0, 10);
    fs.appendFileSync(path.join(dir, `${day}.jsonl`),
                      fresh.map((r) => JSON.stringify(r)).join("\n") + "\n");
    fresh.forEach((r) => seenRows.add(rowKey(r)));
    return fresh.length;
  } catch (e: any) {
    console.error("[datacore] nrcreactorstatus archive:", e?.message || e);
    return 0;
  }
}

export function gzipOldStatusDays(baseDir?: string, nowMs?: number): number {
  const dir = statusDir(baseDir);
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

// ── Cache + poll ─────────────────────────────────────────────────────────

// Computed once, on the poller's first refresh — the nuclear rows/indices
// inside us_power_plants.json don't change between deploys, so re-filtering
// per request would be pure waste (same "poller boots eagerly, request path
// stays a free cache read" discipline as every other datacore stream). The
// 1.2MB registry itself is a lazy table (A7): it is read from disk by the
// first consumer that asks, not inlined into the bundle and parsed at boot.
let registryNuclearMemo: RegistryNuclearPlant[] | null = null;
function registryNuclearPlants(): RegistryNuclearPlant[] {
  if (!registryNuclearMemo) registryNuclearMemo = loadRegistryNuclearPlants((LAZY_TABLES.usPowerPlants.get() as any).plants);
  return registryNuclearMemo;
}

// ── Shutdowns over the years (the stock page's chart, 2026-12-29) ───────────
// NRC keeps one file a year. Each is read once, one at a time, and only its runs of days at 0 percent are kept, so ten
// years stay small in memory. A year that doesn't load is asked for again later, and what is served starts at the
// first day that was read without a gap behind it: a missing year never reads as "no shutdowns".

export interface ShutdownRun { unit: string; from: string; to: string }
export interface ShutdownYear { first: string; last: string; runs: ShutdownRun[] }
export const SHUTDOWNS_FROM_YEAR = 2016; // the chart's own first year

/** Days at 0 percent, joined into runs over consecutive REPORT days (a day with no report for anyone breaks nothing). */
export function shutdownYear(rows: readonly ReactorStatusRow[]): ShutdownYear | null {
  const days = [...new Set(rows.map((r) => r.date))].sort();
  if (!days.length) return null;
  const at = new Map(days.map((d, i) => [d, i]));
  const byUnit = new Map<string, number[]>();
  for (const r of rows) if (r.power !== null && r.power <= 0) (byUnit.get(r.unit) ?? byUnit.set(r.unit, []).get(r.unit)!).push(at.get(r.date)!);
  const runs: ShutdownRun[] = [];
  for (const [unit, list] of byUnit) {
    list.sort((a, b) => a - b);
    let from = list[0], prev = list[0];
    for (const d of [...list.slice(1), Infinity]) {
      if (d === prev || d === prev + 1) { prev = d; continue; }
      runs.push({ unit, from: days[from], to: days[prev] });
      from = prev = d;
    }
  }
  return { first: days[0], last: days[days.length - 1], runs };
}

/** The unbroken years up to the newest, with a run that crosses New Year joined into one. */
export function joinShutdownYears(years: ReadonlyMap<number, ShutdownYear>, units: ReadonlySet<string>): { from: string; through: string; runs: ShutdownRun[] } | null {
  const have = [...years.keys()].sort((a, b) => b - a);
  if (!have.length) return null;
  const span: ShutdownYear[] = [];
  for (let y = have[0]; years.has(y); y--) span.unshift(years.get(y)!);
  const runs: ShutdownRun[] = [];
  span.forEach((y, i) => {
    for (const r of y.runs) {
      if (!units.has(r.unit)) continue;
      const before = i > 0 && r.from === y.first ? runs.find((x) => x.unit === r.unit && x.to === span[i - 1].last) : undefined;
      if (before) before.to = r.to; else runs.push({ ...r });
    }
  });
  runs.sort((a, b) => (a.from < b.from ? -1 : a.from > b.from ? 1 : 0));
  return { from: span[0].first, through: span[span.length - 1].last, runs };
}

const shutdownYears = new Map<number, ShutdownYear>();
let shutdownsAt = 0, shutdownsBusy: Promise<void> | null = null;
export function _resetShutdownsForTests(): void { shutdownYears.clear(); shutdownsAt = 0; shutdownsBusy = null; }

/** Reads what is missing, newest year first; the current year again after six hours. One reader at a time. */
export function refreshShutdowns(fetchImpl: FetchFn = fetch as unknown as FetchFn, nowMs: number = Date.now()): Promise<void> {
  if (shutdownsBusy) return shutdownsBusy;
  const thisYear = new Date(nowMs).getUTCFullYear(), stale = nowMs - shutdownsAt > 6 * 3600_000;
  const need: number[] = [];
  for (let y = thisYear; y >= SHUTDOWNS_FROM_YEAR; y--) if (!shutdownYears.has(y) || (y === thisYear && stale)) need.push(y);
  if (!need.length || !stale) return Promise.resolve(); // a year that failed waits for the next round
  shutdownsAt = nowMs;
  shutdownsBusy = (async () => {
    for (const y of need) {
      try {
        const r = await fetchImpl(reactorStatusUrl(y), { headers: { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" }, signal: AbortSignal.timeout(30000) });
        if (!r.ok) { console.error(`[datacore] nrc shutdowns ${y} -> ${r.status}`); continue; }
        const year = shutdownYear(parseReactorStatus(await r.text()));
        if (year) shutdownYears.set(y, year);
      } catch (e: unknown) { console.error(`[datacore] nrc shutdowns ${y}:`, e instanceof Error ? e.message : e); }
    }
  })().finally(() => { shutdownsBusy = null; });
  return shutdownsBusy;
}
/** What has been read so far for these units; `reading` while older years are still coming in. */
export function shutdownsFor(units: ReadonlySet<string>) {
  return { ...(joinShutdownYears(shutdownYears, units) ?? { from: null, through: null, runs: [] as ShutdownRun[] }), reading: shutdownsBusy !== null };
}

let cache: { at: number; date: string; rows: ReactorStatusRow[]; plants: PlantReactorStatus[] } | null = null;
let polling = false;

export function latestReactorStatus() {
  return cache;
}

/** Test-only: `cache`/`seenRows`/`seeded`/`polling` are module-level
 *  singletons (same class of problem as nhtsaComplaints.ts's own
 *  `_resetComplaintsForTests`), so a test exercising the cold-cache
 *  backfill path must be able to reset them rather than rely on file
 *  execution order to find `cache` still null. */
export function _resetReactorStatusForTests(): void {
  seenRows.clear();
  seeded = false;
  cache = null;
  polling = false;
}

/** Most recent archived day's rows (plain or gz), walked backward up to
 *  `lookbackDays` — used to backfill the live cache when a cold boot's or
 *  a live NRC outage's poll returns zero rows, so a transport failure
 *  doesn't report `warming_up` over a real archived day already on disk
 *  (Freshness Law; same pattern as nhtsaComplaints.ts's
 *  `readArchivedComplaints`/euLoad.ts's `readRecentArchivedLoad`, the
 *  shipped precedents this generalizes). Returns ONE day's rows, not a
 *  merged window — mirrors the live cache's own "rows are always a single
 *  `date`" invariant (`fetchReactorStatus` filters to `latestDay` the same
 *  way), so `latestDay(archived)` and `joinToPlants` behave identically
 *  whichever source produced the rows. 7-day default: this source updates
 *  once/day and is polled every 6h, so a week comfortably covers any
 *  cold-boot-during-a-multi-day-NRC-outage gap without scanning the whole
 *  archive. */
export function readArchivedReactorStatus(baseDir?: string, nowMs?: number, lookbackDays = 7): ReactorStatusRow[] {
  const now = nowMs ?? Date.now();
  const dir = statusDir(baseDir);
  for (let i = 0; i < lookbackDays; i++) {
    const iso = new Date(now - i * 86400_000).toISOString().slice(0, 10);
    const rows: ReactorStatusRow[] = [];
    for (const fp of [path.join(dir, `${iso}.jsonl`), path.join(dir, `${iso}.jsonl.gz`)]) {
      let text: string | null = null;
      try {
        text = fp.endsWith(".gz")
          ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8")
          : fs.readFileSync(fp, "utf8");
      } catch { continue; }
      for (const line of text.split("\n")) {
        if (!line) continue;
        try { rows.push(JSON.parse(line)); } catch { continue; }
      }
    }
    if (rows.length > 0) return rows;
  }
  return [];
}

export async function refreshReactorStatus(fetchImpl: FetchFn = fetch as any,
                                           nowMs?: number, baseDir?: string): Promise<void> {
  try {
    const rows = await fetchReactorStatus(fetchImpl, nowMs);
    if (rows.length) {
      archiveReactorStatus(rows, baseDir, nowMs);
      cache = { at: Date.now(), date: latestDay(rows), rows, plants: joinToPlants(rows, registryNuclearPlants()) };
    } else if (!cache) {
      const archived = readArchivedReactorStatus(baseDir, nowMs);
      if (archived.length > 0) {
        cache = { at: Date.now(), date: latestDay(archived), rows: archived, plants: joinToPlants(archived, registryNuclearPlants()) };
      }
    }
    gzipOldStatusDays(baseDir, nowMs);
  } catch (e: any) {
    console.error("[datacore] nrcreactorstatus refresh:", e?.message || e);
  }
}

/** Source updates once/day (NRC collects 4am-8am ET); 6h poll makes
 *  off-hours a dedup no-op. Eager boot per KNOWN BROKEN #9's precedent
 *  (no visitor should mean no archive gap for a daily government feed
 *  either). */
export function bootReactorStatusPoll(intervalMs = 6 * 60 * 60_000): void {
  if (polling) return;
  polling = true;
  refreshReactorStatus();
  setInterval(() => { refreshReactorStatus(); }, intervalMs).unref?.();
}
