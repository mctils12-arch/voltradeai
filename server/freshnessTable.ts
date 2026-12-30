// freshnessTable.ts — ONE freshness table for every data source the server
// keeps (GridVision overhaul G.3, 2026-12-06). Served on /api/health as the
// informational `freshness` block and at GET /api/data/freshness for the /data
// Data quality panel; the same builder feeds both.
//
// Each row: source | newest record (UTC) | expected cadence (hours, a NUMBER
// from the registry below — the manifests' cadence prose stays documentation)
// | age now | status.
//
// STATUS RULES
//   cadence-judged (archive streams written by a server poller):
//     fresh  age <= 2 x cadence
//     late   age <= 5 x cadence
//     stale  age >  5 x cadence
//     dead   no record at all
//   event-driven streams ("event"): written only when something happens; a
//     quiet stretch is not a fault, so the age is shown and not judged.
//   session-run streams ("session"): no server writer (a session rebuilds
//     them); shown, not judged.
//   off-season: a seasonal source outside its season.
//   FAA cycle data (CIFP, d-TPP, NASR, aero charts): fresh when the served
//     cycle is the one in effect; late inside the first 24 h after a rollover
//     (the lazy reload has not run yet); stale after that; idle = not loaded
//     yet (it loads on the first request).
//   jobs (heartbeat registry, server/jobHeartbeat.ts): its own verdict mapped
//     ok/not_due → fresh, late → late, missing/errored → stale, switched off →
//     off.
//   built datasets (server/datasetFreshness.ts; datacore/datasets.json): a baked
//     map dataset is fresh until its data (the manifest's source_date) is older
//     than the dataset's declared max_age_h, stale after; dead = no manifest.
//   satellite pictures (server/cushingTanks.ts): judged on whether the daily look
//     runs and whether passes still arrive. A wait for a clear sky is no fault:
//     the row says "waiting on clouds" and is not judged.
// Any late, stale or dead row makes the block "degraded". It NEVER gates the
// top-level status or the HTTP code (healthGate.ts decides those).
//
// NOT YET IN THE TABLE (stated, not hidden): satellite GP epoch age per
// operator, read from agent 4's feed once it exposes it; the base imagery's
// date (a client-side layer today).
import { cycleAt } from "./cifp";
import { sharedCifpStore } from "./cifpShared";
import { navFixesCycle } from "./navFixes";
import { nasrChoice } from "./nasrTables";
import { aeroChartHealth } from "./aeroCharts";
import { getStreamsInventoryCached } from "./streamsInventory";
import { liveDatasetRows } from "./datasetFreshness";
import { servingRows, servingStats } from "./servingStats";
import type { FreshStatus, FreshRow } from "../shared/freshnessTypes";

const H = 1;
const DAY = 24 * H;
const WEEK = 7 * DAY;
/** the longest normal gap of a business-day source: Friday to Monday */
const BUSINESS_DAY = 3 * DAY;
const MONTH = 31 * DAY;
const QUARTER = 92 * DAY;

export type StreamMode = "polled" | "event" | "session";
export interface CadenceSpec {
  mode: StreamMode;
  /** longest normal gap between new records, hours (polled streams only) */
  cadenceH?: number;
  /** months (1-12, UTC) the source is out of season and silent by design */
  quietMonths?: number[];
  note?: string;
  /** [RULE-REVIEW] 2026-12-09: the archive writes only on change, so its age
   *  says nothing about whether the poller runs. The row keeps the newest
   *  archived change as `newest`, but its status is judged on the poller's own
   *  heartbeat (STREAM_HEARTBEATS below), at the poll interval as cadence. */
  heartbeat?: boolean;
}

/** secftd's spec, shared: settlementstress writes a date only once the SEC
 *  fails-to-deliver half-month file covering it has landed, so it runs on
 *  secftd's clock (derived, never restated, so the two cannot drift). */
const SECFTD_SPEC: CadenceSpec = { mode: "polled", cadenceH: 16 * DAY, note: "half-month files" };

/** Every archived stream (datacore/manifests/<stream>.json), its cadence as a
 *  number. A ratchet test requires one entry per manifest and no entry
 *  without one, so a new stream must state its cadence here. */
export const STREAM_CADENCE: Record<string, CadenceSpec> = {
  aircraft: { mode: "polled", cadenceH: 1 * H },
  aircraft_tracked: { mode: "event", note: "fixes only while a tracked tail is broadcasting" },
  aircraftspine: { mode: "session", note: "session-run refresh, about monthly" },
  airport_wx: { mode: "polled", cadenceH: 1 * H, note: "latest snapshot, rewritten every 5 min; no history kept" },
  airquality: { mode: "session", note: "closed 2026-10-09: Google lets a reading be kept one hour, so the page asks live and nothing is saved" },
  apiusage: { mode: "event", note: "one line per API request" },
  appstore: { mode: "polled", cadenceH: 1 * DAY, note: "polled every 6 h; a new line only when a chart changes" },
  buoys: { mode: "polled", cadenceH: 1 * H },
  cboevix: { mode: "polled", cadenceH: BUSINESS_DAY, note: "daily close, business days" },
  cbpborderwait: { mode: "polled", cadenceH: 1 * H },
  censusimports: { mode: "polled", cadenceH: MONTH },
  cftccot: { mode: "polled", cadenceH: WEEK },
  cftctff: { mode: "polled", cadenceH: WEEK },
  chokepoints: { mode: "polled", cadenceH: 2 * H, note: "one line per gate per closed hour, within ~25 min of its end; after a first boot the 30-day backfill runs oldest first, so the newest line lags until it catches up" },
  clinical_trials: { mode: "polled", cadenceH: 1 * DAY },
  cot: { mode: "polled", cadenceH: WEEK },
  cpcdegreedays: { mode: "polled", cadenceH: 1 * DAY },
  cropconditions: { mode: "polled", cadenceH: WEEK, quietMonths: [12, 1, 2, 3], note: "USDA crop progress runs April-November" },
  drought: { mode: "polled", cadenceH: WEEK },
  dtccswaps: { mode: "polled", cadenceH: 1 * DAY, note: "one file per calendar day" },
  earnings8k: { mode: "polled", cadenceH: BUSINESS_DAY },
  earthquakes: { mode: "polled", cadenceH: 1 * H },
  eiaweekly: { mode: "polled", cadenceH: WEEK },
  epacamd: { mode: "polled", cadenceH: QUARTER },
  eudayaheadprices: { mode: "polled", cadenceH: 1 * DAY },
  eugenmix: { mode: "polled", cadenceH: 2 * H },
  euload: { mode: "polled", cadenceH: 2 * H },
  eumacro: { mode: "polled", cadenceH: BUSINESS_DAY },
  faastatus: { mode: "polled", cadenceH: 1 * H, heartbeat: true, note: "writes only when a program starts or changes" },
  fda: { mode: "polled", cadenceH: BUSINESS_DAY },
  fdicfailures: { mode: "event", note: "bank failures as they occur" },
  filings: { mode: "polled", cadenceH: BUSINESS_DAY, note: "EDGAR business days" },
  filings13f: { mode: "polled", cadenceH: BUSINESS_DAY, note: "EDGAR business days" },
  filings_10kq: { mode: "session", note: "sample CLI on demand; the nightly lazy-prices backfill writes outside the archive directory, and its job row carries its freshness" },
  finrablocks: { mode: "polled", cadenceH: MONTH },
  finramonthly: { mode: "polled", cadenceH: MONTH },
  finrashortinterest: { mode: "polled", cadenceH: 16 * DAY, note: "semi-monthly" },
  finrashortvol: { mode: "polled", cadenceH: BUSINESS_DAY },
  finrashortvolotc: { mode: "polled", cadenceH: BUSINESS_DAY },
  finrathreshold: { mode: "polled", cadenceH: BUSINESS_DAY },
  finraweekly: { mode: "polled", cadenceH: WEEK },
  fireperimeters: { mode: "event", note: "latest snapshot, rewritten when a visitor asks for fire outlines" },
  fires: { mode: "polled", cadenceH: 1 * H },
  flight_events: { mode: "event", note: "written on plan requests" },
  flight_plan_versions: { mode: "polled", cadenceH: 1 * H, note: "about 109,000 plan changes a day" },
  flightrestrictions: { mode: "polled", cadenceH: 1 * DAY, note: "a run line every day" },
  fmcsaoos: { mode: "polled", cadenceH: 1 * DAY },
  fredmacro: { mode: "polled", cadenceH: BUSINESS_DAY },
  gdelt: { mode: "polled", cadenceH: 1 * H, heartbeat: true, note: "writes only when an unrest event falls near a tracked site; judged on its poller's last success" },
  gem: { mode: "session", note: "GEM releases about twice a year; session-run re-ingest" },
  github_activity: { mode: "polled", cadenceH: WEEK, note: "weekly-granularity metric" },
  gnss_cells_hourly: { mode: "polled", cadenceH: 2 * H, note: "one line per closed hour, within ~25 min of its end (newest first; 1 hour a pass during the US session)" },
  griddemand: { mode: "polled", cadenceH: 6 * H, note: "EIA-930 posts in batches: gaps of 7-9 h seen 2026-12-06" },
  gridgeneration: { mode: "polled", cadenceH: 6 * H, note: "EIA-930 posts in batches: gaps of 7-9 h seen 2026-12-06" },
  gridvision: { mode: "session", note: "session-run rebuild" },
  gtrends: { mode: "polled", cadenceH: 1 * DAY, note: "one Google Trends round a night, 21:00-23:00 ET; a night below 16/20 terms still writes its file" },
  jodi: { mode: "polled", cadenceH: MONTH },
  nhtsacomplaints: { mode: "polled", cadenceH: BUSINESS_DAY },
  nrcreactorstatus: { mode: "polled", cadenceH: 1 * DAY },
  nwsalerts: { mode: "polled", cadenceH: 1 * H },
  occvolume: { mode: "polled", cadenceH: BUSINESS_DAY },
  optionchains: { mode: "polled", cadenceH: BUSINESS_DAY, note: "once per NYSE trading day" },
  pipeline_health: { mode: "polled", cadenceH: 1 * H, note: "a sample every hour from the server's own timer, more while /api/health is asked" },
  railep724: { mode: "polled", cadenceH: WEEK },
  satellites: { mode: "polled", cadenceH: 6 * H },
  secftd: SECFTD_SPEC,
  secmidas: { mode: "polled", cadenceH: QUARTER },
  sentinel1chips: { mode: "session", note: "session-run per scene" },
  sentinel1readings: { mode: "session", note: "frozen at the gate-1 corpus" },
  sentinel2: { mode: "session", note: "revisit- and cloud-dependent" },
  sentinel2chips: { mode: "session", note: "per usable scene" },
  sentinel2sitechips: { mode: "session", note: "session-run, ad hoc" },
  sentinel2v2: { mode: "session", note: "per usable scene, session-run" },
  settlementstress: { mode: "polled", cadenceH: SECFTD_SPEC.cadenceH, note: "waits for the SEC fails-to-deliver half-month file (secftd's cadence)" },
  sky: { mode: "session", note: "one file a UTC day in the archive bucket, made only while SKY_NIGHT=1; the nightly job's own row (sky_day_nightly) says whether it ran" },
  spaceweather: { mode: "polled", cadenceH: 1 * H },
  squeeze_gex: { mode: "polled", cadenceH: BUSINESS_DAY },
  tide_gauges: { mode: "polled", cadenceH: 2 * H, note: "latest reading per gauge, rewritten as the rotation goes round; no history kept" },
  trains: { mode: "polled", cadenceH: 1 * H },
  treasuryauctions: { mode: "polled", cadenceH: BUSINESS_DAY },
  treasurydts: { mode: "polled", cadenceH: BUSINESS_DAY },
  uncomtrade: { mode: "session", note: "session-run incremental backfill" },
  usaspending: { mode: "polled", cadenceH: BUSINESS_DAY },
  usgswater: { mode: "polled", cadenceH: 1 * H },
  usgswater_national: { mode: "polled", cadenceH: 2 * H, note: "latest national snapshot, rewritten each poll; no history kept" },
  vessels: { mode: "polled", cadenceH: 1 * H },
  volcanoes: { mode: "event", note: "written when a volcano's status changes" },
  waitlist: { mode: "event", note: "one line per signup" },
  wikiattention: { mode: "polled", cadenceH: 1 * DAY },
  xbrlframes: { mode: "polled", cadenceH: 1 * DAY, note: "a run line every night" },
};

// the row shape is shared with the client (shared/freshnessTypes.ts)
export type { FreshStatus, FreshRow };
export const ALARM_STATUSES: readonly FreshStatus[] = ["late", "stale", "dead"];

const round1 = (x: number) => Math.round(x * 10) / 10;

/** fresh <= 2x, late <= 5x, stale beyond, dead without a record */
export function cadenceStatus(ageH: number | null, cadenceH: number): FreshStatus {
  if (ageH == null) return "dead";
  if (ageH <= 2 * cadenceH) return "fresh";
  if (ageH <= 5 * cadenceH) return "late";
  return "stale";
}

export interface StreamFact { stream: string; age_hours: number | null; newest_file: string | null }

/** A change-written stream's poller heartbeat: when its last poll SUCCEEDED
 *  (null = none since this process started), when the process started, how
 *  often it polls, and what the last poll saw (a short phrase). */
export interface Heartbeat { lastOkMs: number | null; bootMs: number; pollEveryMs: number; standing: string | null }

const hhmm = (ms: number) => new Date(ms).toISOString().slice(11, 16);

/** The row of a heartbeat-judged stream (see CadenceSpec.heartbeat). */
export function heartbeatRow(base: Omit<FreshRow, "status" | "note" | "cadence_h">, hb: Heartbeat | undefined, nowMs: number, what: string): FreshRow {
  const cadence = hb ? hb.pollEveryMs / 3_600_000 : 0.25;
  if (!hb) return { ...base, cadence_h: cadence, status: "idle", note: `${what}; the poller's heartbeat is not wired, not judged` };
  if (hb.lastOkMs == null) {
    if (nowMs - hb.bootMs <= hb.pollEveryMs) {
      return { ...base, cadence_h: cadence, status: "idle", note: `${what}; no poll has finished since the server started at ${hhmm(hb.bootMs)} UTC, not judged until ${hhmm(hb.bootMs + hb.pollEveryMs)} UTC` };
    }
    const st = cadenceStatus(round1((nowMs - hb.bootMs) / 3_600_000), hb.pollEveryMs / 3_600_000);
    return { ...base, cadence_h: cadence, status: st === "fresh" ? "late" : st, note: `${what}; no poll has succeeded since the server started at ${hhmm(hb.bootMs)} UTC` };
  }
  const st = cadenceStatus(round1((nowMs - hb.lastOkMs) / 3_600_000), hb.pollEveryMs / 3_600_000);
  return { ...base, cadence_h: cadence, status: st, note: `${what}; last polled ${hhmm(hb.lastOkMs)} UTC${hb.standing ? `; ${hb.standing}` : ""}` };
}

export function archiveRows(streams: readonly StreamFact[], nowMs: number, heartbeats: Readonly<Record<string, Heartbeat>> = {}): FreshRow[] {
  const month = new Date(nowMs).getUTCMonth() + 1;
  return streams.map((s): FreshRow => {
    const spec = STREAM_CADENCE[s.stream];
    const age = s.age_hours == null ? null : round1(s.age_hours);
    const newest = s.age_hours == null ? null : new Date(nowMs - s.age_hours * 3_600_000).toISOString();
    const base = { id: `archive:${s.stream}`, group: "archive" as const, label: s.stream, newest, age_h: age };
    if (!spec) return { ...base, cadence_h: null, status: age == null ? "dead" : "stale", note: "no cadence registered (server/freshnessTable.ts)" };
    if (spec.mode !== "polled") return { ...base, cadence_h: null, status: spec.mode, note: spec.note ?? null };
    if (spec.heartbeat) return heartbeatRow(base, heartbeats[s.stream], nowMs, spec.note ?? "writes only on change");
    const st = cadenceStatus(age, spec.cadenceH!);
    if (st !== "fresh" && spec.quietMonths?.includes(month)) return { ...base, cadence_h: spec.cadenceH!, status: "off", note: spec.note ?? "out of season" };
    return { ...base, cadence_h: spec.cadenceH!, status: st, note: spec.note ?? null };
  });
}

const CYCLE_H = 28 * DAY;
const CHART_CYCLE_H = 56 * DAY;
export const ROLLOVER_GRACE_H = 24;

/** A cycle-pinned source: fresh on the cycle in effect; late in the first
 *  24 h after a rollover; stale beyond. `servedEffectiveMs` null = not loaded. */
export function cycleRow(id: string, label: string, loaded: boolean, servedIdent: string | null, servedEffectiveMs: number | null,
  inEffectIdent: string, inEffectMs: number, nowMs: number, cadenceH = CYCLE_H): FreshRow {
  const base = { id, group: "faa" as const, label, cadence_h: cadenceH };
  if (!loaded || servedIdent == null || servedEffectiveMs == null) {
    return { ...base, newest: null, age_h: null, status: "idle", note: "not loaded yet: it loads on the first request" };
  }
  const newest = new Date(servedEffectiveMs).toISOString();
  const age = round1((nowMs - servedEffectiveMs) / 3_600_000);
  if (servedIdent === inEffectIdent) return { ...base, newest, age_h: age, status: "fresh", note: `serving ${servedIdent}, the cycle in effect` };
  const since = (nowMs - inEffectMs) / 3_600_000;
  return {
    ...base, newest, age_h: age, status: since <= ROLLOVER_GRACE_H ? "late" : "stale",
    note: `serving ${servedIdent}; ${inEffectIdent} has been in effect for ${round1(since)} h`,
  };
}

export interface FaaInputs {
  cifp: { loaded: boolean; cycle: { ident: string; effectiveMs: number } | null } | null;
  dtpp: { loaded: boolean; cycle: string | null } | null;
  /** effective date (YYYY-MM-DD) of the bundled NASR fix table */
  nasr: string | null;
  /** which copy the NASR readers serve (nasrTables.ts nasrChoice): the bundled files or a cycle the nightly job built on this server */
  nasrOrigin?: "bundled" | "refreshed" | null;
  aero: { current_faa_cycle: string | null; editions: Record<string, string | null | undefined>; stale: string[]; unverified: string[] } | null;
}

export function faaRows(f: FaaInputs, nowMs: number): FreshRow[] {
  const cur = cycleAt(nowMs);
  const rows: FreshRow[] = [];
  if (f.cifp) rows.push(cycleRow("faa:cifp", "FAA CIFP procedures", f.cifp.loaded, f.cifp.cycle?.ident ?? null, f.cifp.cycle?.effectiveMs ?? null, cur.ident, cur.effectiveMs, nowMs));
  if (f.dtpp) {
    const served = f.dtpp.cycle;
    // the d-TPP cycle ident shares the AIRAC calendar: walk back to its effective date
    let eff: number | null = null;
    for (let k = 0; served && k < 30; k++) { const c = cycleAt(nowMs, -k); if (c.ident === served) { eff = c.effectiveMs; break; } }
    rows.push(cycleRow("faa:dtpp", "FAA d-TPP plates", f.dtpp.loaded, served, eff, cur.ident, cur.effectiveMs, nowMs));
  }
  {
    const nasrMs = f.nasr ? Date.parse(`${f.nasr}T09:01:00Z`) : NaN;
    const inEffect = cur.effective.slice(0, 10);
    const nasrLabel = f.nasrOrigin === "refreshed" ? "FAA NASR fixes, airways, frequencies (built on this server)" : "FAA NASR fixes, airways, frequencies (bundled)";
    rows.push(cycleRow("faa:nasr", nasrLabel, !!f.nasr, f.nasr, Number.isFinite(nasrMs) ? nasrMs : null, inEffect, cur.effectiveMs, nowMs));
  }
  if (f.aero) {
    const current = f.aero.current_faa_cycle;
    for (const [chart, edition] of Object.entries(f.aero.editions)) {
      const id = `faa:chart:${chart}`;
      const label = `FAA ${chart} chart`;
      if (f.aero.unverified.includes(chart) || !edition) { rows.push({ id, group: "faa", label, newest: null, cadence_h: CHART_CYCLE_H, age_h: null, status: "dead", note: "edition unknown: the chart service's metadata did not answer" }); continue; }
      const edMs = Date.parse(`${edition}T09:01:00Z`);
      const curMs = current ? Date.parse(`${current}T09:01:00Z`) : edMs;
      rows.push(cycleRow(id, label, true, edition, edMs, current ?? edition, curMs, nowMs, CHART_CYCLE_H));
    }
  }
  return rows;
}

export interface JobFact { id: string; label: string; status: "ok" | "late" | "missing" | "errored" | "not_due"; disabled: boolean; last_finish_at: string | null; schedule: string }

export function jobRows(jobs: readonly JobFact[], nowMs: number): FreshRow[] {
  return jobs.map((j): FreshRow => {
    const fin = j.last_finish_at ? Date.parse(j.last_finish_at) : NaN;
    const age = Number.isFinite(fin) ? round1((nowMs - fin) / 3_600_000) : null;
    const status: FreshStatus = j.disabled ? "off" : j.status === "ok" || j.status === "not_due" ? "fresh" : j.status === "late" ? "late" : "stale";
    return {
      id: `job:${j.id}`, group: "job", label: j.label, newest: Number.isFinite(fin) ? new Date(fin).toISOString() : null,
      cadence_h: null, age_h: age, status, note: `${j.schedule}${j.status === "errored" ? " — last run errored" : j.status === "missing" ? " — no run recorded" : ""}`,
    };
  });
}

export interface FreshnessTable {
  evaluated_at: string;
  status: "ok" | "degraded" | "unknown";
  counts: Record<FreshStatus, number>;
  /** ids of every late, stale or dead row */
  not_fresh: string[];
  rows: FreshRow[];
  missing_inputs: string[];
  rules: string;
  gates_top_level_status: false;
}

const ORDER: Record<FreshStatus, number> = { dead: 0, stale: 1, late: 2, idle: 3, fresh: 4, off: 5, event: 6, session: 7 };

export function buildFreshnessTable(inp: { streams: readonly StreamFact[] | null; faa: FaaInputs; jobs: readonly JobFact[] | null; datasets?: readonly FreshRow[]; serving?: readonly FreshRow[]; own?: readonly FreshRow[]; heartbeats?: Readonly<Record<string, Heartbeat>> }, nowMs: number): FreshnessTable {
  const missing: string[] = [];
  if (!inp.streams) missing.push("archive streams (the inventory's first scan has not landed)");
  if (!inp.jobs) missing.push("job heartbeats");
  const rows = [...(inp.streams ? archiveRows(inp.streams, nowMs, inp.heartbeats ?? {}) : []), ...faaRows(inp.faa, nowMs), ...(inp.jobs ? jobRows(inp.jobs, nowMs) : []), ...(inp.datasets ?? []), ...(inp.serving ?? []), ...(inp.own ?? [])]
    .sort((a, b) => ORDER[a.status] - ORDER[b.status] || a.group.localeCompare(b.group) || a.label.localeCompare(b.label));
  const counts = { fresh: 0, late: 0, stale: 0, dead: 0, idle: 0, event: 0, session: 0, off: 0 } as Record<FreshStatus, number>;
  for (const r of rows) counts[r.status]++;
  const notFresh = rows.filter((r) => ALARM_STATUSES.includes(r.status)).map((r) => r.id);
  return {
    evaluated_at: new Date(nowMs).toISOString(),
    status: notFresh.length ? "degraded" : missing.length ? "unknown" : "ok",
    counts, not_fresh: notFresh, rows, missing_inputs: missing,
    rules: "fresh <= 2x cadence < late <= 5x < stale; dead = no record; FAA cycles: fresh on the cycle in effect, late within 24 h of a rollover, stale after; event- and session-written streams are shown, not judged; built datasets: fresh until their data is older than the dataset's declared max age, stale after, dead without a manifest; serving: a data route's 5xx share over the last hour, fresh <= 5% < late <= 25% < stale, fewer than 20 requests not judged",
    gates_top_level_status: false,
  };
}

/** The /api/health block: the whole table (names, dates, ages and statuses
 *  only), never the top-level status. /api/data/freshness serves the same. */
export function freshnessHealthBlock(t: FreshnessTable): FreshnessTable & { rows_at: string } {
  return { ...t, rows_at: "/api/data/freshness" };
}

// ── live inputs (wired once at boot by the modules that own them) ──────────
const heartbeatSources = new Map<string, () => Heartbeat>();
/** A change-written stream's module registers its poller's heartbeat here. */
export function setHeartbeatSource(stream: string, fn: (() => Heartbeat) | null): void {
  if (fn) heartbeatSources.set(stream, fn); else heartbeatSources.delete(stream);
}
export function heartbeatsNow(): Record<string, Heartbeat> {
  const out: Record<string, Heartbeat> = {};
  heartbeatSources.forEach((fn, k) => { try { out[k] = fn(); } catch (e) { console.error("[freshness] heartbeat", k, e instanceof Error ? e.message : e); } });
  return out;
}
const ownRowSources = new Map<string, () => FreshRow | null>();
/** A module that judges its own source registers the row here (server/cushingTanks.ts). */
export function setOwnRowSource(id: string, fn: (() => FreshRow | null) | null): void {
  if (fn) ownRowSources.set(id, fn); else ownRowSources.delete(id);
}
export function ownRowsNow(): FreshRow[] {
  const out: FreshRow[] = [];
  ownRowSources.forEach((fn, k) => { try { const r = fn(); if (r) out.push(r); } catch (e) { console.error("[freshness] row", k, e instanceof Error ? e.message : e); } });
  return out;
}
type DtppStatus = { loaded: boolean; cycle: string | null };
let dtppStatusSource: (() => DtppStatus) | null = null;
/** server/procedures.ts registers its d-TPP store's status here. */
export function setDtppStatusSource(fn: (() => DtppStatus) | null): void { dtppStatusSource = fn; }
export function dtppStatusNow(): DtppStatus | null { try { return dtppStatusSource ? dtppStatusSource() : null; } catch { return null; } }

/** The table from the live sources (the inventory cache, the CIFP and d-TPP
 *  stores, the bundled NASR cycle, the aero chart service) plus the caller's
 *  job view. Reads caches only: nothing here fetches or scans. */
export function liveFreshnessTable(jobs: readonly JobFact[] | null, nowMs = Date.now()): FreshnessTable {
  const inv = getStreamsInventoryCached();
  const cifp = (() => { try { const s = sharedCifpStore().status(); return { loaded: s.loaded, cycle: s.cycle }; } catch { return null; } })();
  const aero = (() => {
    try { const a = aeroChartHealth(); return Object.keys(a.editions).length ? (a as unknown as FaaInputs["aero"]) : null; } catch { return null; }
  })();
  const datasets = (() => { try { return liveDatasetRows(nowMs); } catch (e) { console.error("[freshness] datasets:", e instanceof Error ? e.message : e); return []; } })();
  // the serving rows (servingStats.ts): each data route's 5xx share over the last hour
  const serving = (() => { try { return servingRows(servingStats(), nowMs); } catch (e) { console.error("[freshness] serving:", e instanceof Error ? e.message : e); return []; } })();
  // which NASR copy is served (the nightly rollover, nasrTables.ts): it names the FAA NASR row
  const nasrOrigin = (() => { try { return nasrChoice(nowMs).origin; } catch { return null; } })();
  return buildFreshnessTable({ streams: inv ? inv.streams : null, faa: { cifp, dtpp: dtppStatusNow(), nasr: navFixesCycle(), nasrOrigin, aero }, jobs, datasets, serving, own: ownRowsNow(), heartbeats: heartbeatsNow() }, nowMs);
}
