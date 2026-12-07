/**
 * disruptionEvents.ts — RAW disruption detections over our own archives
 * (World Replay Part B step 3, "B3"; PR 1 of 2: the rules, the hourly GPS
 * cell summaries they need, and the read).
 *
 * EVERY EVENT IS A RAW DETECTION, NOT A SIGNAL: a rule fired on recorded
 * data, with the observed values, the baseline, the thresholds and the
 * exclusions it passed, so a reader can see exactly why. Nothing here is
 * ladder-validated and nothing is read by any trading path.
 *
 * THE RULES (thresholds filed in research/experiments.md before the first
 * run; base rates measured on the last 30 days of archive, 2026-12-06):
 *
 * 1. gnss_onset — a 2-degree cell-hour where >= 10 airborne aircraft
 *    broadcast a GPS integrity reading, >= 3 of them at NIC 0 and the NIC-0
 *    share is >= 10%, while the same cell's median share over the prior 7
 *    days at the same UTC hour was < 2% (>= 5 of those hours with >= 10
 *    aircraft). The same cell does not fire again within 24 h. Measured: ~3
 *    episodes a day. A cell that is high every day is NOT an event (the GPS
 *    layer already shows that state).
 * 2. strait_drop — a UTC day at a strait gate whose crossings are <= 50% of
 *    the median of its prior 28 complete days (median >= 20), with >= 22 of
 *    24 hours counted and the cross-hour join held, the gate "covered" over
 *    the 7 days to that day, and the receiver control: vessels seen near the
 *    line (daily mean of hourly box vessels) >= 80% of their own 28-day
 *    median. A drop in what the receivers see is coverage, not traffic. It
 *    cannot fire before 28 complete days exist; until then the answer says
 *    "N of 28 baseline days recorded", never "no events".
 * 3. faa_program — a ground stop or ground delay program the FAA itself
 *    declared (the faastatus archive of nasstatus.faa.gov, public domain):
 *    one event per new (type, airport, reason), 6 h same-key refractory.
 *    Start = our first capture (a lower bound: the poll is every 15 min);
 *    end only as the FAA published it, never computed. Closures are left out.
 *
 * STALE HOURS (rule 1): an hour whose aircraft file is missing or expired
 * is not evaluated, and neither is an hour whose global aircraft total is
 * outside 0.5-2.0x the median of the same UTC hour over the prior 7 days
 * (>= 5 of them): the feed surged or dropped, so cell counts there describe
 * our receivers, not the sky. Only closed hours (+15 min settle) are summarized.
 *
 * STORAGE: rule 1 needs per-hour cell counts for its baseline, so a job
 * writes one small line per closed aircraft hour to
 * <archive>/gnss_cells_hourly/YYYY-MM-DD.jsonl (cells with >= 10 aircraft
 * only, plus the hour's global total). Rules are evaluated on read from
 * that and from the existing chokepoints and faastatus archives, so a rule
 * change never rewrites stored data. Rule 3 ("flight drop by cell") and
 * rule 4 ("grid demand p99") were tested and rejected (experiments.md).
 *
 * No trading imports (SPINOUT-READY DATA LAYER).
 */
import fs from "fs";
import path from "path";
import zlib from "zlib";
import type { Express } from "express";
import { archiveBaseDir } from "./datacoreArchive";
import { getColdHourSource, type ColdHourSource } from "./aircraftWindow";
import { loadGnssHour } from "./replayGnss";
import { GATES, coverageClass, coverageValue, readChokepointRecords, COVERAGE_WINDOW_HOURS, CHOKEPOINT_READ_MAX_DAYS, type GateHourRecord, type Gate, inUsSession } from "./chokepointTransits";
import { gzipDayFile } from "./gzipDayFile";
import { beat } from "./jobHeartbeat";

const H = 3600;
const DAY = 86400;
export const DISRUPTION_RULES_VERSION = 1;

// ── thresholds (filed before the first run) ─────────────────────────────────
export const GNSS_ONSET = {
  cellDeg: 2, minAircraft: 10, minNic0: 3, minShare: 0.1,
  baselineDays: 7, baselineMinHours: 5, baselineMaxMedianShare: 0.02, refractorySec: DAY,
} as const;
export const FEED_HEALTH = { low: 0.5, high: 2.0, baselineDays: 7, baselineMinHours: 5 } as const;
export const STRAIT_DROP = {
  maxRatio: 0.5, baselineDays: 28, baselineSearchDays: 42, minMedian: 20,
  minHoursCounted: 22, receiverMinRatio: 0.8,
} as const;
export const FAA_PROGRAM = { types: ["ground_stop", "ground_delay"] as const, refractorySec: 6 * H } as const;
export const DISRUPTIONS_MAX_SPAN_SEC = 31 * DAY;

export const GNSS_SUMMARY_STREAM = "gnss_cells_hourly";
export const GNSS_SUMMARY_SETTLE_SEC = 15 * 60;
/** hours summarized behind now: an onset's 7 baseline days, each needing its
 *  own 7-day feed-health baseline, plus the 24 h refractory (7 + 7 + 1 + 1) */
export const GNSS_SUMMARY_LOOKBACK_DAYS = 16;
export const GNSS_SUMMARY_HOURS_PER_PASS = 6;
export const GNSS_SUMMARY_HOURS_PER_PASS_IN_SESSION = 1;
/** a hour with no file this long after it closed is written "missing" */
export const GNSS_SUMMARY_MISSING_AFTER_SEC = 3 * H;
export const GNSS_SUMMARY_GZIP_AFTER_DAYS = 3;
export const GNSS_SUMMARY_TICK_MS = 10 * 60_000;
export const GNSS_SUMMARY_FIRST_TICK_MS = 4 * 60_000;

export const DISRUPTIONS_BASIS =
  "RAW detections over our own archives: a rule fired on recorded data, shown with the observed values, the baseline, " +
  "the thresholds and the exclusions it passed. Not a signal, not a verdict on cause, and not validated as predictive. " +
  "GPS cells and strait counts describe what our receivers recorded; FAA programs are as the FAA declared them.";

// ── hourly GPS cell summaries ───────────────────────────────────────────────
/** [south, west, aircraft, aircraft_nic0] for a cell with >= minAircraft */
export type SummaryCell = [number, number, number, number];
export interface GnssHourSummary {
  t: number;
  state: "ok" | "missing" | "expired";
  src?: "local" | "r2";
  /** distinct airborne aircraft broadcasting an integrity reading, world */
  total?: number;
  cells?: SummaryCell[];
}

export function summaryDir(baseDir?: string): string {
  return path.join(baseDir ?? archiveBaseDir(), "gnss_cells_hourly");
}

/** Cells of one parsed hour: distinct aircraft (and NIC-0 aircraft) per 2-degree cell. */
export function summarizeHour(hourSec: number, hour: { n: number; t: Int32Array; la: Float32Array; lo: Float32Array; zero: Uint8Array; ac: Uint32Array }): { total: number; cells: SummaryCell[] } {
  const cd = GNSS_ONSET.cellDeg;
  const cells = new Map<string, { s: number; w: number; ac: Set<number>; z: Set<number> }>();
  const all = new Set<number>();
  for (let k = 0; k < hour.n; k++) {
    const t = hour.t[k];
    if (t < hourSec || t >= hourSec + H) continue;
    const s = Math.floor(hour.la[k] / cd) * cd;
    const w = Math.floor(hour.lo[k] / cd) * cd;
    const key = `${s}|${w}`;
    let c = cells.get(key);
    if (!c) { c = { s, w, ac: new Set(), z: new Set() }; cells.set(key, c); }
    c.ac.add(hour.ac[k]);
    all.add(hour.ac[k]);
    if (hour.zero[k]) c.z.add(hour.ac[k]);
  }
  const out: SummaryCell[] = [];
  for (const c of cells.values()) if (c.ac.size >= GNSS_ONSET.minAircraft) out.push([c.s, c.w, c.ac.size, c.z.size]);
  out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return { total: all.size, cells: out };
}

/** lines that did not parse (a torn last line after a crash): skipped and counted */
let unreadableLines = 0;
export function disruptionUnreadableLines(): number { return unreadableLines; }
function readJsonlFile(fp: string): unknown[] {
  let text: string;
  try {
    text = fp.endsWith(".gz") ? zlib.gunzipSync(fs.readFileSync(fp)).toString("utf8") : fs.readFileSync(fp, "utf8");
  } catch (e: unknown) {
    if ((e as NodeJS.ErrnoException)?.code !== "ENOENT") console.error(`[disruptions] read ${fp}:`, e instanceof Error ? e.message : e);
    return [];
  }
  const out: unknown[] = [];
  for (const line of text.split("\n")) {
    if (!line) continue;
    // a torn last line from a crash: skipped and counted; its hour is summarized again
    try { out.push(JSON.parse(line)); } catch (e: unknown) { unreadableLines++; if (unreadableLines === 1) console.warn(`[disruptions] unreadable line in ${fp}:`, e instanceof Error ? e.message : e); }
  }
  return out;
}

const dayOf = (sec: number) => new Date(sec * 1000).toISOString().slice(0, 10);

/** Hour summaries in [fromSec, toSec], last line per hour wins (.gz read before plain). */
export function readGnssSummaries(fromSec: number, toSec: number, baseDir?: string): Map<number, GnssHourSummary> {
  const dir = summaryDir(baseDir);
  const out = new Map<number, GnssHourSummary>();
  for (let d = Math.floor(fromSec / DAY) * DAY; d <= toSec; d += DAY) {
    const day = dayOf(d);
    for (const fp of [path.join(dir, `${day}.jsonl.gz`), path.join(dir, `${day}.jsonl`)]) {
      for (const r of readJsonlFile(fp)) {
        const s = r as GnssHourSummary;
        if (typeof s?.t === "number" && s.t >= fromSec && s.t <= toSec) out.set(s.t, s);
      }
    }
  }
  return out;
}

export interface SummaryPassDeps { baseDir?: string; nowMs?: number; cold?: ColdHourSource | null; maxHours?: number }
export interface SummaryPassResult { summarized: number; missing: number; expired: number; pending: number; hoursThisPass: number }

let running = false;
let timers: NodeJS.Timeout[] = [];
export function _resetDisruptionsForTests(): void { for (const t of timers) { clearTimeout(t); clearInterval(t); } timers = []; running = false; answerCache.clear(); }

/** Summarize closed aircraft hours not yet summarized, newest first, a few per pass. */
export async function runGnssSummaryPass(deps: SummaryPassDeps = {}): Promise<SummaryPassResult> {
  const nowMs = deps.nowMs ?? Date.now();
  const nowSec = Math.floor(nowMs / 1000);
  const base = deps.baseDir ?? archiveBaseDir();
  const cold = deps.cold === undefined ? getColdHourSource() : deps.cold;
  const lastClosed = Math.floor((nowSec - GNSS_SUMMARY_SETTLE_SEC) / H) * H - H;
  const first = Math.floor((nowSec - GNSS_SUMMARY_LOOKBACK_DAYS * DAY) / H) * H;
  const done = readGnssSummaries(first, lastClosed, base);
  const todo: number[] = [];
  for (let h = lastClosed; h >= first; h -= H) if (!done.has(h)) todo.push(h);
  const perPass = deps.maxHours ?? (inUsSession(nowMs) ? GNSS_SUMMARY_HOURS_PER_PASS_IN_SESSION : GNSS_SUMMARY_HOURS_PER_PASS);
  const res: SummaryPassResult = { summarized: 0, missing: 0, expired: 0, pending: 0, hoursThisPass: perPass };
  const dir = summaryDir(base);
  let n = 0;
  for (const h of todo) {
    if (n >= perPass) { res.pending++; continue; }
    const got = await loadGnssHour(h, { baseDir: base, nowSec, cold });
    let line: GnssHourSummary | null = null;
    if (got.hour) {
      const s = summarizeHour(h, got.hour);
      line = { t: h, state: "ok", src: got.state === "r2" ? "r2" : "local", total: s.total, cells: s.cells };
      res.summarized++;
    } else if (got.state === "expired") {
      line = { t: h, state: "expired" }; res.expired++;
    } else if (nowSec - (h + H) >= GNSS_SUMMARY_MISSING_AFTER_SEC) {
      line = { t: h, state: "missing" }; res.missing++;
    } else {
      res.pending++; // not there yet: asked again next pass
    }
    n++;
    if (line) {
      fs.mkdirSync(dir, { recursive: true });
      fs.appendFileSync(path.join(dir, `${dayOf(h)}.jsonl`), JSON.stringify(line) + "\n");
    }
    await new Promise<void>((r) => setImmediate(r)); // yield between hours
  }
  // closed day files older than 3 days are gzipped
  try {
    for (const f of fs.readdirSync(dir)) {
      if (f.endsWith(".jsonl") && nowMs - Date.parse(f.slice(0, 10)) >= GNSS_SUMMARY_GZIP_AFTER_DAYS * DAY * 1000) gzipDayFile(path.join(dir, f));
    }
  } catch (e: unknown) {
    if ((e as NodeJS.ErrnoException)?.code !== "ENOENT") console.error("[disruptions] gzip:", e instanceof Error ? e.message : e);
  }
  return res;
}

export function disruptionsEnabled(env: Record<string, string | undefined> = process.env): boolean {
  const v = String(env.VOLTRADE_DISRUPTIONS ?? "").trim().toLowerCase();
  return !(v === "off" || v === "0" || v === "false" || v === "no");
}

export function bootDisruptionEvents(env: NodeJS.ProcessEnv = process.env): boolean {
  if (timers.length || !disruptionsEnabled(env)) return false;
  const tick = async () => {
    if (running) return;
    running = true;
    beat("gnss_cells_hourly", "start");
    try {
      const r = await runGnssSummaryPass();
      beat("gnss_cells_hourly", "finish", "ok",
        `${r.summarized} hours summarized, ${r.missing} missing, ${r.expired} expired, ${r.pending} still to do (${r.hoursThisPass} a pass now)`);
    } catch (e: unknown) {
      beat("gnss_cells_hourly", "finish", "error", e instanceof Error ? e.message : String(e));
    } finally {
      running = false;
    }
  };
  const first = setTimeout(() => { void tick(); }, GNSS_SUMMARY_FIRST_TICK_MS);
  first.unref?.();
  const every = setInterval(() => { void tick(); }, GNSS_SUMMARY_TICK_MS);
  every.unref?.();
  timers = [first, every];
  return true;
}

// ── the events ──────────────────────────────────────────────────────────────
export type DisruptionRule = "gnss_onset" | "strait_drop" | "faa_program";
export interface DisruptionEvent {
  id: string;
  rule: DisruptionRule;
  rule_version: number;
  kind: "raw_detection";
  /** unix seconds; for faa_program a lower bound (our first capture) */
  start: number;
  start_basis: string;
  end: number | null;
  end_basis: string;
  label: string;
  /** [west, south, east, north] to frame on a map */
  bbox: [number, number, number, number];
  observed: Record<string, unknown>;
  baseline: Record<string, unknown> | null;
  exclusions_passed: string[];
  source: string;
}

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

export interface GnssRuleStatus {
  hours_in_range: number; hours_evaluated: number; hours_stale: number; hours_no_baseline: number;
  hours_missing: number; hours_not_summarized: number;
}

/** Rule 1 over the summaries. Hours from `from - 24 h` feed the refractory, `from - 7 d` the baselines. */
export function gnssOnsetEvents(fromSec: number, toSec: number, sums: Map<number, GnssHourSummary>): { events: DisruptionEvent[]; status: GnssRuleStatus } {
  const R = GNSS_ONSET;
  const status: GnssRuleStatus = { hours_in_range: 0, hours_evaluated: 0, hours_stale: 0, hours_no_baseline: 0, hours_missing: 0, hours_not_summarized: 0 };
  const cellMaps = new Map<number, Map<string, SummaryCell>>();
  const cellsOf = (h: number) => {
    let m = cellMaps.get(h);
    if (!m) {
      m = new Map();
      const s = sums.get(h);
      if (s?.state === "ok") for (const c of s.cells ?? []) m.set(`${c[0]}|${c[1]}`, c);
      cellMaps.set(h, m);
    }
    return m;
  };
  const health = new Map<number, "ok" | "stale" | "no_baseline">();
  const healthOf = (h: number): "ok" | "stale" | "no_baseline" | "absent" => {
    const s = sums.get(h);
    if (!s || s.state !== "ok") return "absent";
    const hit = health.get(h);
    if (hit) return hit;
    const prior: number[] = [];
    for (let d = 1; d <= FEED_HEALTH.baselineDays; d++) {
      const p = sums.get(h - d * DAY);
      if (p?.state === "ok" && typeof p.total === "number") prior.push(p.total);
    }
    let v: "ok" | "stale" | "no_baseline";
    if (prior.length < FEED_HEALTH.baselineMinHours) v = "no_baseline";
    else {
      const ratio = (s.total ?? 0) / Math.max(1, median(prior));
      v = ratio >= FEED_HEALTH.low && ratio <= FEED_HEALTH.high ? "ok" : "stale";
    }
    health.set(h, v);
    return v;
  };
  const lastFired = new Map<string, number>();
  const events: DisruptionEvent[] = [];
  const startHour = Math.floor((fromSec - R.refractorySec) / H) * H;
  for (let h = startHour; h <= toSec; h += H) {
    const inRange = h >= Math.floor(fromSec / H) * H;
    const s = sums.get(h);
    if (inRange) {
      status.hours_in_range++;
      if (!s) { status.hours_not_summarized++; continue; }
      if (s.state !== "ok") { status.hours_missing++; continue; }
    } else if (!s || s.state !== "ok") continue;
    const hv = healthOf(h);
    if (hv !== "ok") { if (inRange) { if (hv === "stale") status.hours_stale++; else status.hours_no_baseline++; } continue; }
    if (inRange) status.hours_evaluated++;
    for (const [key, c] of cellsOf(h)) {
      const [south, west, a, n0] = c;
      if (a < R.minAircraft || n0 < R.minNic0 || n0 / a < R.minShare) continue;
      const shares: number[] = [];
      for (let d = 1; d <= R.baselineDays; d++) {
        const p = h - d * DAY;
        if (healthOf(p) !== "ok") continue;
        const pc = cellsOf(p).get(key);
        if (pc && pc[2] >= R.minAircraft) shares.push(pc[3] / pc[2]);
      }
      if (shares.length < R.baselineMinHours) continue;
      const med = median(shares);
      if (med >= R.baselineMaxMedianShare) continue;
      const prev = lastFired.get(key);
      if (prev !== undefined && h - prev < R.refractorySec) { lastFired.set(key, h); continue; }
      lastFired.set(key, h);
      if (!inRange) continue;
      events.push({
        id: `gnss_onset:${south},${west}:${h}`, rule: "gnss_onset", rule_version: DISRUPTION_RULES_VERSION, kind: "raw_detection",
        start: h, start_basis: "the start of the hour the cell crossed the thresholds", end: null,
        end_basis: "not computed: an onset marks a change, not a span",
        label: `GPS integrity: ${n0} of ${a} aircraft at NIC 0 in the ${R.cellDeg}° cell at ${south}°, ${west}° (usually ${(med * 100).toFixed(1)}% at this hour)`,
        bbox: [west, south, west + R.cellDeg, south + R.cellDeg],
        observed: { aircraft: a, aircraft_nic0: n0, share: +(n0 / a).toFixed(4) },
        baseline: { median_share: +med.toFixed(4), hours: shares.length, of: R.baselineDays, same_utc_hour: true },
        exclusions_passed: ["hour closed and summarized", "global feed within 0.5-2.0x its same-hour 7-day median", `>= ${R.baselineMinHours} baseline hours`, "24 h refractory"],
        source: "our aircraft archive (ADS-B: adsb.lol primary), broadcast positions with an integrity reading",
      });
    }
  }
  return { events, status };
}

export interface StraitGateStatus {
  id: string; name: string;
  /** a gate whose counts are under review is never evaluated */
  under_review: string | null;
  /** complete days available as baseline before the newest day evaluated */
  baseline_days_recorded: number;
  of: number;
  can_fire: boolean;
  days_evaluated: number;
  days_excluded: Record<string, number>;
}

/** hoursCounted = hours with a crossings line AND the cross-hour join held */
interface DayAgg { day: number; crossings: number; boxMean: number; hoursCounted: number; covered: boolean }

/** Rule 2 over the crossings record. */
export function straitDropEvents(fromSec: number, toSec: number, read: (fromSec: number, toSec: number) => GateHourRecord[], gateTable: readonly Gate[] = GATES): { events: DisruptionEvent[]; gates: StraitGateStatus[] } {
  const R = STRAIT_DROP;
  const firstDay = Math.floor(fromSec / DAY) * DAY;
  const lastDay = Math.floor(toSec / DAY) * DAY - DAY; // only closed UTC days
  const readFrom = firstDay - R.baselineSearchDays * DAY - COVERAGE_WINDOW_HOURS * H;
  // the one reader caps a read at 31 days: read in slices
  const recs: GateHourRecord[] = [];
  for (let a = readFrom; a <= lastDay + DAY; a += (CHOKEPOINT_READ_MAX_DAYS - 1) * DAY) {
    recs.push(...read(a, Math.min(a + (CHOKEPOINT_READ_MAX_DAYS - 1) * DAY - 1, lastDay + DAY - 1)));
  }
  const byGate = new Map<string, Map<number, GateHourRecord>>();
  for (const r of recs) {
    let m = byGate.get(r.gate);
    if (!m) { m = new Map(); byGate.set(r.gate, m); }
    m.set(r.t, r);
  }
  const events: DisruptionEvent[] = [];
  const gates: StraitGateStatus[] = [];
  for (const g of gateTable) {
    const m = byGate.get(g.id) ?? new Map<number, GateHourRecord>();
    const agg = (day: number): DayAgg => {
      let crossings = 0, box = 0, counted = 0, okHours = 0;
      for (let h = day; h < day + DAY; h += H) {
        const r = m.get(h);
        if (!r || r.state !== "ok") continue;
        okHours++; crossings += r.crossings; box += r.box_vessels;
        if (r.carry) counted++;
      }
      const cov: Array<number | null> = [];
      for (let h = day + DAY - COVERAGE_WINDOW_HOURS * H; h < day + DAY; h += H) {
        const r = m.get(h);
        cov.push(coverageValue(r)); // two-sided: the smaller side's vessels
      }
      return { day, crossings, boxMean: okHours ? box / okHours : 0, hoursCounted: counted, covered: coverageClass(cov).cls === "covered" };
    };
    const st: StraitGateStatus = { id: g.id, name: g.name, under_review: g.under_review?.why ?? null, baseline_days_recorded: 0, of: R.baselineDays, can_fire: false, days_evaluated: 0, days_excluded: {} };
    const excl = (k: string) => { st.days_excluded[k] = (st.days_excluded[k] ?? 0) + 1; };
    const cache = new Map<number, DayAgg>();
    const dayAgg = (d: number) => { let x = cache.get(d); if (!x) { x = agg(d); cache.set(d, x); } return x; };
    const usable = (x: DayAgg) => x.hoursCounted >= R.minHoursCounted;
    for (let d = firstDay; d <= lastDay; d += DAY) {
      const base: DayAgg[] = [];
      for (let k = 1; k <= R.baselineSearchDays && base.length < R.baselineDays; k++) {
        const x = dayAgg(d - k * DAY);
        if (usable(x)) base.push(x);
      }
      st.baseline_days_recorded = base.length;
      if (base.length < R.baselineDays) { excl("baseline_building"); continue; }
      if (g.under_review) { excl("under_review"); continue; }
      st.can_fire = true;
      const x = dayAgg(d);
      if (!usable(x)) { excl("day_incomplete"); continue; }
      if (!x.covered) { excl("not_covered"); continue; }
      st.days_evaluated++;
      const med = median(base.map((b) => b.crossings));
      const boxMed = median(base.map((b) => b.boxMean));
      if (med < R.minMedian) { excl("baseline_below_minimum"); continue; }
      if (x.crossings > R.maxRatio * med) continue;
      if (x.boxMean < R.receiverMinRatio * boxMed) { excl("receiver_control"); continue; }
      const lons = [g.a[1], g.b[1]], lats = [g.a[0], g.b[0]];
      events.push({
        id: `strait_drop:${g.id}:${d}`, rule: "strait_drop", rule_version: DISRUPTION_RULES_VERSION, kind: "raw_detection",
        start: d, start_basis: "the UTC day", end: d + DAY, end_basis: "the UTC day",
        label: `${g.name}: ${x.crossings} vessels crossed on ${dayOf(d)} (median ${med} over the prior ${R.baselineDays} complete days)`,
        bbox: [Math.min(...lons) - 0.5, Math.min(...lats) - 0.5, Math.max(...lons) + 0.5, Math.max(...lats) + 0.5],
        observed: { crossings: x.crossings, hours_counted: x.hoursCounted, vessels_seen_mean: +x.boxMean.toFixed(2) },
        baseline: { median_crossings: med, median_vessels_seen: +boxMed.toFixed(2), days: base.length },
        exclusions_passed: [`>= ${R.minHoursCounted} of 24 hours counted`, "gate covered over the 7 days to the day", `vessels seen >= ${R.receiverMinRatio * 100}% of their median (receivers still see the strait)`],
        source: "our strait crossings record (terrestrial AIS via aisstream.io; gate lines IHO S-23 (1953), digitized by Sieger 2012, doi:10.1594/PANGAEA.777975, CC BY 3.0)",
      });
    }
    gates.push(st);
  }
  return { events, gates };
}

interface FaaRow { type?: string; airport?: string; reason?: string; end_time?: string | null; avg?: string | null; max?: string | null; rt?: string }
export const FAA_SOURCE = "FAA National Airspace System Status (nasstatus.faa.gov), US government work, public domain";

/** Rule 3' over the faastatus archive rows (already sorted or not). */
export function faaProgramEvents(fromSec: number, toSec: number, rows: FaaRow[]): DisruptionEvent[] {
  const R = FAA_PROGRAM;
  const xs = rows
    .filter((r) => typeof r.rt === "string" && (R.types as readonly string[]).includes(String(r.type)) && typeof r.airport === "string")
    .map((r) => ({ r, t: Math.floor(Date.parse(r.rt as string) / 1000) }))
    .filter((x) => Number.isFinite(x.t))
    .sort((a, b) => a.t - b.t);
  const last = new Map<string, number>();
  const out: DisruptionEvent[] = [];
  for (const { r, t } of xs) {
    const key = `${r.type}|${r.airport}|${r.reason ?? ""}`;
    const prev = last.get(key);
    last.set(key, t);
    if (prev !== undefined && t - prev <= R.refractorySec) continue;
    if (t < fromSec || t > toSec) continue;
    const what = r.type === "ground_stop" ? "Ground stop" : "Ground delay program";
    out.push({
      id: `faa_program:${r.type}:${r.airport}:${t}`, rule: "faa_program", rule_version: DISRUPTION_RULES_VERSION, kind: "raw_detection",
      start: t, start_basis: "our first capture of it (a lower bound: the FAA status page is read every 15 minutes)",
      end: null,
      end_basis: r.end_time ? `as the FAA published it: "${r.end_time}"` : "not published by the FAA",
      label: `${what} at ${r.airport}${r.reason ? `: ${r.reason}` : ""}`,
      bbox: [0, 0, 0, 0], // airport position joins on the client (the FAA feed carries no coordinates)
      observed: { type: r.type, airport: r.airport, reason: r.reason ?? null, end_time: r.end_time ?? null, avg: r.avg ?? null, max: r.max ?? null },
      baseline: null,
      exclusions_passed: ["closures left out", "6 h same-program refractory"],
      source: FAA_SOURCE,
    });
  }
  return out;
}

function readFaaRows(fromSec: number, toSec: number, baseDir?: string): FaaRow[] {
  const dir = path.join(baseDir ?? archiveBaseDir(), "faastatus");
  const rows: FaaRow[] = [];
  for (let d = Math.floor((fromSec - FAA_PROGRAM.refractorySec) / DAY) * DAY; d <= toSec; d += DAY) {
    const day = dayOf(d);
    for (const fp of [path.join(dir, `${day}.jsonl.gz`), path.join(dir, `${day}.jsonl`)]) rows.push(...(readJsonlFile(fp) as FaaRow[]));
  }
  return rows;
}

// ── the read ────────────────────────────────────────────────────────────────
export interface DisruptionsAnswer {
  kind: "raw";
  from: number;
  to: number;
  events: DisruptionEvent[];
  rules: {
    gnss_onset: GnssRuleStatus & { thresholds: typeof GNSS_ONSET; feed_health: typeof FEED_HEALTH };
    strait_drop: { thresholds: typeof STRAIT_DROP; status: "baseline_building" | "evaluating"; summary: string; gates: StraitGateStatus[] };
    faa_program: { thresholds: typeof FAA_PROGRAM; source: string; capture_gaps: string };
  };
  rejected_rules: Array<{ rule: string; why: string }>;
  basis: string;
  generated_at: string;
}

export type DisruptionsParse = { ok: true; fromSec: number; toSec: number } | { ok: false; error: string };
const parseTime = (v: unknown): number | null => {
  if (typeof v !== "string" || !v.trim()) return null;
  const s = v.trim();
  if (/^\d{9,11}$/.test(s)) return Number(s);
  if (!/^\d{4}-\d{2}-\d{2}/.test(s)) return null;
  const ms = Date.parse(s);
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
};
export function parseDisruptionsQuery(q: Record<string, unknown>, nowMs: number): DisruptionsParse {
  const nowSec = Math.floor(nowMs / 1000);
  const hasFrom = q.from !== undefined && q.from !== "", hasTo = q.to !== undefined && q.to !== "";
  if (!hasFrom && !hasTo) return { ok: true, fromSec: nowSec - 7 * DAY, toSec: nowSec };
  const f = parseTime(q.from), t = parseTime(q.to);
  if (f === null || t === null) return { ok: false, error: "from and to required together (unix seconds or ISO)" };
  if (f >= t) return { ok: false, error: "from must be before to" };
  if (t - f > DISRUPTIONS_MAX_SPAN_SEC) return { ok: false, error: "at most 31 days per read" };
  if (f < Date.UTC(2026, 0, 1) / 1000) return { ok: false, error: "from is before the archives began" };
  return { ok: true, fromSec: f, toSec: Math.min(t, nowSec) };
}

export interface DisruptionsDeps { baseDir?: string; nowMs?: number }
const answerCache = new Map<string, { at: number; body: DisruptionsAnswer }>();
export const DISRUPTIONS_CACHE_MS = 5 * 60_000;

export function buildDisruptions(fromSec: number, toSec: number, deps: DisruptionsDeps = {}): DisruptionsAnswer {
  const nowMs = deps.nowMs ?? Date.now();
  const key = `${deps.baseDir ?? ""}|${fromSec}|${toSec}`;
  const hit = answerCache.get(key);
  if (hit && nowMs - hit.at < DISRUPTIONS_CACHE_MS) return hit.body;
  const sums = readGnssSummaries(fromSec - GNSS_ONSET.refractorySec - (GNSS_ONSET.baselineDays + FEED_HEALTH.baselineDays + 1) * DAY, toSec, deps.baseDir);
  const g = gnssOnsetEvents(fromSec, toSec, sums);
  const s = straitDropEvents(fromSec, toSec, (a, b) => readChokepointRecords(a, b, { baseDir: deps.baseDir }).records);
  const f = faaProgramEvents(fromSec, toSec, readFaaRows(fromSec, toSec, deps.baseDir));
  const ready = s.gates.filter((x) => x.can_fire).length;
  const most = Math.max(0, ...s.gates.map((x) => x.baseline_days_recorded));
  const body: DisruptionsAnswer = {
    kind: "raw", from: fromSec, to: toSec,
    events: [...g.events, ...s.events, ...f].sort((a, b) => a.start - b.start || a.id.localeCompare(b.id)),
    rules: {
      gnss_onset: { ...g.status, thresholds: GNSS_ONSET, feed_health: FEED_HEALTH },
      strait_drop: {
        thresholds: STRAIT_DROP,
        status: ready ? "evaluating" : "baseline_building",
        summary: ready ? `strait rule: ${ready} of ${s.gates.length} gates have ${STRAIT_DROP.baselineDays} baseline days`
          : `strait rule: ${most} of ${STRAIT_DROP.baselineDays} baseline days recorded; it cannot fire yet`,
        gates: s.gates,
      },
      faa_program: {
        thresholds: FAA_PROGRAM, source: FAA_SOURCE,
        capture_gaps: "not marked: the faastatus archive writes changes, not polls, so a gap in polling is not visible in it",
      },
    },
    rejected_rules: [
      { rule: "flight drop by 2-degree cell", why: "tested 2026-12-06: at this archive's density its fires match what chance predicts (gate 1, data density)" },
      { rule: "grid demand daily peak at the same-month p99", why: "tested 2026-12-06: fired 15 times in 30 days, mostly CISO and SWPP against a non-stationary 2019-2025 history (gate 1)" },
    ],
    basis: DISRUPTIONS_BASIS, generated_at: new Date(nowMs).toISOString(),
  };
  answerCache.set(key, { at: nowMs, body });
  while (answerCache.size > 64) answerCache.delete(answerCache.keys().next().value as string);
  return body;
}

export function disruptionsAnswer(raw: Record<string, unknown>, deps: DisruptionsDeps = {}):
  { status: 200; body: DisruptionsAnswer } | { status: 400; body: { error: string } } {
  const p = parseDisruptionsQuery(raw, deps.nowMs ?? Date.now());
  if (!p.ok) return { status: 400, body: { error: p.error } };
  return { status: 200, body: buildDisruptions(p.fromSec, p.toSec, deps) };
}

/** Boot wiring (server/routes.ts calls this once). */
export function registerDisruptionsRoute(app: Express, deps: DisruptionsDeps = {}): void {
  app.get("/api/data/disruptions", (req, res) => {
    try {
      const out = disruptionsAnswer(req.query as Record<string, unknown>, deps);
      res.set("Cache-Control", "no-store");
      res.status(out.status).json(out.body);
    } catch (e: unknown) {
      res.status(500).json({ error: e instanceof Error ? e.message : "disruption events read failed" });
    }
  });
}

