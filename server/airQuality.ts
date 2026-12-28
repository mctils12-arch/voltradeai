/**
 * airQuality.ts — Google Air Quality API, current conditions at our
 * strategic sites (EDGE-DOCTRINE data root; T-DATACORE).
 *
 * Source: Google Maps Platform Air Quality API
 * (airquality.googleapis.com/v1). Current conditions + 30-day hourly
 * history + heatmap tiles; 70+ pollutants incl. PM2.5/NO2 at 500m,
 * 100+ countries. Contract mirrored from the DOCUMENTED reference
 * (developers.google.com/maps/documentation/air-quality) — NO live call
 * is made in this build or its tests. Request body:
 * {universalAqi, location:{latitude,longitude}, extraComputations[],
 * languageCode}; response: dateTime (RFC3339 UTC, rounded to the hour),
 * indexes[]{code,aqi,aqiDisplay,category,dominantPollutant,color},
 * pollutants[]{code,displayName,fullName,concentration{value,units}}.
 * Universal AQI index code "uaqi"; US EPA index (via LOCAL_AQI) code
 * "usa_epa"; pollutant codes "pm25"/"no2".
 *
 * TWO honest gate states (never a crash, never fabricated data):
 *  - awaiting_key  : GOOGLE_MAPS_API_KEY absent (nothing is ever fetched).
 *  - awaiting_enable: key present but the Air Quality API is NOT enabled on
 *    the GCP project — a live call returns HTTP 403 with
 *    status PERMISSION_DENIED / reason SERVICE_DISABLED. Surfaced as a
 *    first-class state on the route; activates by itself once the
 *    human flips the console toggle: a refused answer is held for
 *    DISABLED_HOLD_MS, then the next look asks again.
 *
 * NOTHING IS SAVED (2026-12-27). Google's service-specific terms let a caller
 * hold current conditions for one hour and then require them deleted. This
 * module used to append every reading to a permanent archive, and its page
 * and manifest said so; it no longer writes a reading to disk at all, and
 * drops them from memory an hour after they were fetched. The readings are
 * shown for the risk picture they were built for (strategic sites), with
 * Google's required attribution. The July-October 2026 files written before
 * this change are left where they are for the owner to decide on.
 *
 * FETCHED WHEN SOMEBODY LOOKS. With no archive to fill there is nothing to
 * poll for: a page or analyst request refreshes when the readings held are
 * older than REFRESH_AFTER_MS, one refresh at a time, shared by everyone
 * waiting. 16 sites = 16 calls a refresh, at most one refresh every 55 min.
 *
 * FREE-TIER GUARD: Google gives 10,000 calls a month, then bills. A UTC day
 * may spend DAILY_CALL_BUDGET = 300, so the longest month cannot pass 9,300.
 * The day's count is kept on the volume so a deploy cannot reset it. Out of
 * budget, the route says so and serves what is still inside its hour. If the
 * site list outgrows one refresh, sites rotate and the envelope says so.
 *
 * Boundary: pure fetch/parse — no imports from trading logic
 * (datacore spinout rule). Key never logged, never written into any
 * record or issue string (it travels in the URL query per Google's contract,
 * so every recorded URL/error is scrubbed).
 */

import fs from "fs";
import path from "path";
import strategicSites from "../datacore/sites/strategic_sites.json";
import { trackMap } from "./heapDiag";
import { tiles3dStateDir } from "./tiles3dBudget";

// ── key gate ─────────────────────────────────────────────────────────────────
export function airQualityKey(env: NodeJS.ProcessEnv = process.env): string {
  return env.GOOGLE_MAPS_API_KEY || "";
}
export function airQualityEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  return Boolean(airQualityKey(env));
}

// ── strategic sites (the same list siteTimeline/analyst import) ──────────────
export interface AqSite { id: string; lat: number; lon: number; name?: string }
export const AQ_ATTRIBUTION = "Source: Includes air quality data from Google";
export const SITES: AqSite[] = ((strategicSites as any).sites || [])
  .filter((s: any) => typeof s?.lat === "number" && typeof s?.lon === "number" && s?.id)
  .map((s: any) => ({ id: String(s.id), lat: s.lat, lon: s.lon, name: s.name }));

// ── budget guard (see header) ────────────────────────────────────────────────
export const HOLD_MS = 60 * 60_000;             // Google's limit on keeping a reading
export const REFRESH_AFTER_MS = 55 * 60_000;    // ask again just before it lapses
export const DISABLED_HOLD_MS = 10 * 60_000;    // after a refusal or a failed sweep
export const DAILY_CALL_BUDGET = 300;           // x 31 days = 9,300
export const MONTHLY_FREE_TIER = 10_000;
export const MAX_SITES_PER_REFRESH = 18;
const CALL_CONCURRENCY = 4;

// An ops counter, not a data stream, so not in the archive: it sits beside the
// 3D-tiles ledger, on the volume (DATA_DIR, or /data/voltrade).
export const callLedgerFile = () => path.join(tiles3dStateDir(), "airquality_calls.json");
interface CallDay { day: string; calls: number }
let ledger: CallDay | null = null;

/** Calls already spent on this UTC day (the volume's count, or ours if higher). */
export function callsToday(nowMs: number, file = callLedgerFile()): number {
  const day = new Date(nowMs).toISOString().slice(0, 10);
  let onDisk = 0;
  try {
    const j = JSON.parse(fs.readFileSync(file, "utf8"));
    if (j?.day === day && Number.isFinite(j.calls)) onDisk = j.calls;
  } catch (e) {
    if ((e as NodeJS.ErrnoException)?.code !== "ENOENT") console.error("[datacore] airquality call ledger:", e instanceof Error ? e.message : e);
  }
  return Math.max(onDisk, ledger?.day === day ? ledger.calls : 0);
}
/** Counted BEFORE the calls go out, so a crash mid-refresh cannot under-count. */
function spendCalls(n: number, nowMs: number, file: string): void {
  const day = new Date(nowMs).toISOString().slice(0, 10);
  ledger = { day, calls: callsToday(nowMs, file) + n };
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, JSON.stringify(ledger));
  } catch (e) {
    console.error("[datacore] airquality call ledger:", e instanceof Error ? e.message : e);
  }
}

/** Pick this cycle's sites. ≤maxPerCycle → poll all (limited=false); more →
 *  a rotating window so every site is still visited within a few cycles and
 *  the daily-call ceiling is never breached. Never fabricates. */
export function selectCycleSites<T>(sites: T[], cycleIndex: number, maxPerCycle: number): { batch: T[]; limited: boolean } {
  if (sites.length === 0) return { batch: [], limited: false };
  if (sites.length <= maxPerCycle) return { batch: sites.slice(), limited: false };
  const start = ((cycleIndex % Math.ceil(sites.length / maxPerCycle)) * maxPerCycle) % sites.length;
  const batch: T[] = [];
  for (let i = 0; i < maxPerCycle; i++) batch.push(sites[(start + i) % sites.length]);
  return { batch, limited: true };
}

export function callBudgetState(numSites: number, sitesThisRefresh: number, limited: boolean, spentToday: number) {
  return {
    monthly_free_tier: MONTHLY_FREE_TIER,
    daily_call_budget: DAILY_CALL_BUDGET,
    calls_today: spentToday,
    refresh_minutes: REFRESH_AFTER_MS / 60_000,
    site_count: numSites,
    max_sites_per_refresh: MAX_SITES_PER_REFRESH,
    sites_this_cycle: sitesThisRefresh,
    rotating_subset: limited,
    exhausted: spentToday + Math.min(numSites, MAX_SITES_PER_REFRESH) > DAILY_CALL_BUDGET,
  };
}

// ── request contract (documented; no live call in this build) ────────────────
export function currentConditionsUrl(key: string): string {
  return `https://airquality.googleapis.com/v1/currentConditions:lookup?key=${encodeURIComponent(key)}`;
}

/** LOCAL_AQI adds the country-native index (US → code "usa_epa");
 *  POLLUTANT_CONCENTRATION adds pm25/no2 concentration values. */
export function currentConditionsBody(lat: number, lon: number): any {
  return {
    universalAqi: true,
    location: { latitude: lat, longitude: lon },
    extraComputations: ["LOCAL_AQI", "POLLUTANT_CONCENTRATION", "DOMINANT_POLLUTANT_CONCENTRATION"],
    languageCode: "en",
  };
}

/** Heatmap tile URL template (map overlay — a client layer is a LATER PR):
 *  GET https://airquality.googleapis.com/v1/mapTypes/{mapType}/heatmapTiles/{z}/{x}/{y}?key=KEY
 *  mapType ∈ {UAQI_INDIGO_PERSIAN, UAQI_RED_GREEN, PM25_INDIGO_PERSIAN,
 *  GBR_DEFRA, US_AQI, NO2_INDIGO_PERSIAN, ...}. */
export function heatmapTileUrl(mapType: string, z: number, x: number, y: number, key: string): string {
  return `https://airquality.googleapis.com/v1/mapTypes/${encodeURIComponent(mapType)}` +
    `/heatmapTiles/${z}/${x}/${y}?key=${encodeURIComponent(key)}`;
}

/** 403 PERMISSION_DENIED / SERVICE_DISABLED = the API is not enabled on the
 *  project (distinct from a bad key or a transient error). */
export function isServiceDisabled(status: number, body: string): boolean {
  if (status !== 403) return false;
  return /SERVICE_DISABLED/.test(body) || /PERMISSION_DENIED/.test(body) ||
         /has not been used in project/i.test(body);
}

// ── parse ────────────────────────────────────────────────────────────────────
export interface AqReading {
  siteId: string;
  dateTime: string;                 // RFC3339 UTC, hour-rounded (from API)
  uaqi: number | null;              // Universal AQI
  uaqi_category: string | null;
  uaqi_dominant: string | null;
  epa_aqi: number | null;           // US EPA AQI (LOCAL_AQI "usa_epa")
  epa_category: string | null;
  epa_dominant: string | null;
  pm25: number | null;              // concentration value
  pm25_units: string | null;
  no2: number | null;
  no2_units: string | null;
  indexes: any[];                   // full index list, kept verbatim
  pollutants: any[];                // full pollutant list, kept verbatim
  rt: string;                       // as-seen UTC date
}

const numOrNull = (v: any): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** currentConditions response → AqReading, or null if the doc has no
 *  dateTime (never guessed/interpolated). Extracts uaqi + usa_epa indexes and
 *  pm25 + no2 concentrations; keeps the full index/pollutant lists too. */
export function parseCurrentConditions(json: any, siteId: string, rt: string): AqReading | null {
  if (!json || typeof json.dateTime !== "string" || !json.dateTime) return null;
  const indexes: any[] = Array.isArray(json.indexes) ? json.indexes : [];
  const pollutants: any[] = Array.isArray(json.pollutants) ? json.pollutants : [];
  const idx = (code: string) => indexes.find((x: any) => x?.code === code) || null;
  const poll = (code: string) => pollutants.find((x: any) => x?.code === code) || null;
  const uaqi = idx("uaqi");
  const epa = idx("usa_epa");
  const pm25 = poll("pm25");
  const no2 = poll("no2");
  return {
    siteId,
    dateTime: json.dateTime,
    uaqi: uaqi ? numOrNull(uaqi.aqi) : null,
    uaqi_category: uaqi?.category ?? null,
    uaqi_dominant: uaqi?.dominantPollutant ?? null,
    epa_aqi: epa ? numOrNull(epa.aqi) : null,
    epa_category: epa?.category ?? null,
    epa_dominant: epa?.dominantPollutant ?? null,
    pm25: pm25?.concentration ? numOrNull(pm25.concentration.value) : null,
    pm25_units: pm25?.concentration?.units ?? null,
    no2: no2?.concentration ? numOrNull(no2.concentration.value) : null,
    no2_units: no2?.concentration?.units ?? null,
    indexes,
    pollutants,
    rt,
  };
}

// ── key scrub (the key rides the URL query — never let it land in a reading,
//    issue string, or log line) ────────────────────────────────────────────────
export function scrubKey(s: string, key: string): string {
  let out = s;
  if (key) out = out.split(key).join("REDACTED");
  return out.replace(/([?&]key=)[^&\s"']+/gi, "$1REDACTED");
}

// ── fetch on demand ──────────────────────────────────────────────────────────
type FetchFn = (url: string, init?: any) => Promise<{ ok: boolean; status: number; text(): Promise<string> }>;
const UA = { "User-Agent": "voltradeai-datacore/1.0 (+https://voltradeai.com)" };

export interface AqCache {
  at: number;                             // when we last asked Google
  readings: AqReading[];                  // readings still inside their hour, sorted by siteId
  issues: Record<string, string>;
  awaiting_enable: boolean;
  budget: ReturnType<typeof callBudgetState>;
}

const latestBySite = new Map<string, { reading: AqReading; fetchedAt: number }>();
trackMap("airQuality.latestBySite", latestBySite); // memory audit 2026-11-03 A0
let cycleIndex = 0;
let last: { at: number; issues: Record<string, string>; disabled: boolean; fresh: number; batch: number; limited: boolean; sites: number } | null = null;
let inFlight: Promise<void> | null = null;

/** Deletes every reading Google's hour has run out on. */
export function dropExpired(nowMs = Date.now()): void {
  latestBySite.forEach((v, id) => { if (nowMs - v.fetchedAt >= HOLD_MS) latestBySite.delete(id); });
}

/** What is held right now: never a reading older than an hour, never a fetch. */
export function latestAirQuality(nowMs = Date.now()): AqCache | null {
  dropExpired(nowMs);
  if (!last) return null;
  return {
    at: last.at,
    readings: Array.from(latestBySite.values(), (v) => v.reading).sort((a, b) => a.siteId.localeCompare(b.siteId)),
    issues: { ...last.issues },
    awaiting_enable: last.disabled,
    budget: callBudgetState(last.sites, last.batch, last.limited, callsToday(nowMs)),
  };
}

/** One sweep of the sites, inside the day's budget. */
export async function refreshAirQuality(
  fetchImpl: FetchFn = fetch as any,
  env: NodeJS.ProcessEnv = process.env,
  nowMs = Date.now(),
  sites: AqSite[] = SITES,
  ledgerFile = callLedgerFile(),
): Promise<void> {
  if (!airQualityEnabled(env)) return;
  const key = airQualityKey(env);
  const rt = new Date(nowMs).toISOString().slice(0, 10);
  const { batch, limited } = selectCycleSites(sites, cycleIndex, MAX_SITES_PER_REFRESH);
  const issues: Record<string, string> = {};
  const done = (fresh: number, disabled: boolean) => { last = { at: nowMs, issues, disabled, fresh, batch: batch.length, limited, sites: sites.length }; };
  const spent = callsToday(nowMs, ledgerFile);
  if (spent + batch.length > DAILY_CALL_BUDGET) {
    issues.budget = `today's free calls are used (${spent} of ${DAILY_CALL_BUDGET}); readings return after 00:00 UTC`;
    done(0, false);
    return;
  }
  cycleIndex++;
  let fresh = 0;
  let disabled = false;

  const ask = async (site: AqSite): Promise<void> => {
    try {
      const r = await fetchImpl(currentConditionsUrl(key), {
        method: "POST",
        headers: { "Content-Type": "application/json", ...UA },
        body: JSON.stringify(currentConditionsBody(site.lat, site.lon)),
        signal: AbortSignal.timeout(15000) as any,
      });
      const text = await r.text();
      if (isServiceDisabled(r.status, text)) {
        disabled = true;
        issues[site.id] = "api_not_enabled: Google refused this site as if the Air Quality API were off (PERMISSION_DENIED/SERVICE_DISABLED)";
        return;
      }
      if (!r.ok) { issues[site.id] = `http ${r.status}`; return; }
      let json: unknown;
      try { json = JSON.parse(text); } catch { issues[site.id] = "unparseable response"; return; }
      const reading = parseCurrentConditions(json, site.id, rt);
      if (!reading) { issues[site.id] = "response carried no dateTime"; return; }
      latestBySite.set(site.id, { reading, fetchedAt: nowMs });
      fresh++;
    } catch (e: any) {
      issues[site.id] = scrubKey(String(e?.message || e), key).slice(0, 200);
    }
  };

  // The first site alone: a disabled API answers every site the same way, so
  // one call finds that out and the other fifteen are never made.
  if (batch.length) { spendCalls(1, nowMs, ledgerFile); await ask(batch[0]); }
  if (!disabled && batch.length > 1) {
    spendCalls(batch.length - 1, nowMs, ledgerFile);
    for (let i = 1; i < batch.length; i += CALL_CONCURRENCY) await Promise.all(batch.slice(i, i + CALL_CONCURRENCY).map(ask));
  }
  dropExpired(nowMs);
  // Google switches a project on server by server: one refused site among
  // answers is that site's issue, not "the API is off" (2026-12-28).
  done(fresh, disabled && fresh === 0);
}

/** What the page and the analyst call: the readings held, refreshed first when
 *  they are about to lapse. A refused or empty sweep is held DISABLED_HOLD_MS
 *  so a broken key is not asked on every page view. */
export async function currentAirQuality(
  fetchImpl: FetchFn = fetch as any, env: NodeJS.ProcessEnv = process.env,
  nowMs = Date.now(), sites: AqSite[] = SITES, ledgerFile = callLedgerFile(),
): Promise<AqCache | null> {
  if (!airQualityEnabled(env)) return null;
  const wait = last && last.fresh > 0 ? REFRESH_AFTER_MS : DISABLED_HOLD_MS;
  if (!last || nowMs - last.at >= wait) {
    inFlight ??= refreshAirQuality(fetchImpl, env, nowMs, sites, ledgerFile)
      .catch((e: any) => { console.error("[datacore] airquality refresh:", scrubKey(String(e?.message || e), airQualityKey(env))); })
      .finally(() => { inFlight = null; });
    await inFlight;
  }
  return latestAirQuality(nowMs);
}

/** Readings are deleted on time even when nobody looks again. */
export function bootAirQualityExpiry(): void {
  setInterval(() => dropExpired(), 60_000).unref?.();
}

/** Test seam: forget everything held in memory. */
export function resetAirQualityForTests(): void {
  latestBySite.clear(); last = null; inFlight = null; ledger = null; cycleIndex = 0;
}
