/**
 * replayChokepoints.ts — strait crossings "as of time T" for the Time Machine
 * (World Replay program; chokepoints PR 2 of 2).
 *
 * READS ONLY THE RECORD (server/chokepointTransits.ts), through its one
 * reader, readChokepointRecords (last line wins per gate-hour), for the 7
 * days up to and including the hour T falls in. A later hour is never read.
 * Per gate:
 *   - the hour T falls in: crossings by sea and class, vessels seen in the
 *     gate box, and whether the cross-hour join held (carry false = a floor);
 *   - the 24 hours up to and including that hour: crossings summed over the
 *     hours counted, with how many hours had no vessel data or no line;
 *   - receiver coverage over the 7 days up to that hour (coverageClass): a
 *     THIN gate's count is not traffic. The answer says so on the gate
 *     (`traffic_reading: false`), and the panel shows "no receiver coverage"
 *     with the count only as vessels seen;
 *   - a gate the gate table marks `under_review` (Singapore since 2026-12-07:
 *     our receivers see it almost only on one side of the line) is never a
 *     traffic reading either, whatever its coverage class, and says why
 *     with the count only as vessels seen.
 * The hour's crossings are counted after the hour ends (~25 min); what is
 * shown at T is what crossed during the hour T falls in, from the record.
 *
 * GATE LINES: IHO S-23 (1953); digitized by Sieger 2012,
 * doi:10.1594/PANGAEA.777975, CC BY 3.0 — on every answer, as `source`.
 *
 * RAW derived counts, not a signal. No trading imports.
 */
import type { Express } from "express";
import {
  GATES, GATES_LEFT_OUT, GATE_SOURCE, coverageClass, coverageValue, readChokepointRecords, COVERAGE_WINDOW_HOURS, type Gate,
  type CoverageClass, type GateHourRecord, type GateHourOk, type ShipClass,
} from "./chokepointTransits";

const H = 3600;
const MIN_AT_SEC = Date.UTC(2026, 0, 1) / 1000;
const MAX_FUTURE_SEC = 60;
export const STRAITS_CACHE_RECENT_MS = 60_000;
export const STRAITS_CACHE_OLD_MS = 10 * 60_000;

export type StraitsParse = { ok: true; atSec: number } | { ok: false; error: string };
export function parseStraitsAtQuery(q: Record<string, unknown>, nowMs: number): StraitsParse {
  const v = q.at;
  let at: number | null = null;
  if (typeof v === "string" && /^\d{9,11}$/.test(v.trim())) at = Number(v.trim());
  else if (typeof v === "string" && /^\d{4}-\d{2}-\d{2}T/.test(v.trim())) {
    const ms = Date.parse(v.trim());
    at = Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
  }
  if (at === null) return { ok: false, error: "at required (unix seconds or an ISO time)" };
  if (at < MIN_AT_SEC) return { ok: false, error: "at is before the archive began" };
  if (at > Math.floor(nowMs / 1000) + MAX_FUTURE_SEC) return { ok: false, error: "at is in the future" };
  return { ok: true, atSec: at };
}

export interface StraitHour {
  crossings: number;
  dir: Record<string, number>;
  class: Record<ShipClass, number>;
  vessels_seen: number;
  /** false = the join across the hour boundary could not be made: crossings is a floor */
  carry: boolean;
}
export interface StraitReading {
  id: string;
  name: string;
  s23: string;
  /** the gate line, GeoJSON order [lon, lat] */
  line: [[number, number], [number, number]];
  seas: [string, string];
  /** the hour T falls in */
  status: "ok" | "no_vessel_data" | "not_recorded";
  hour: StraitHour | null;
  why_no_data: string | null;
  /** the 24 hours up to and including T's hour */
  last24h: { crossings: number; hours_counted: number; hours_no_data: number; hours_not_recorded: number; floor: boolean };
  coverage: { cls: CoverageClass; share: number | null; hours: number };
  /** false for a thin (or unknown) gate: its count is not a traffic reading */
  traffic_reading: boolean;
  /** why this gate's count is under review (the gate table), or null */
  under_review: string | null;
  /** T minus the start of the hour shown */
  age_sec: number | null;
}
export interface StraitsAtAnswer {
  kind: "raw";
  layer: "chokepoints";
  derived: true;
  at: number;
  hour: string;
  gates: StraitReading[];
  left_out: Array<{ name: string; why: string }>;
  source: string;
  counts_source: string;
  basis: string;
  generated_at: string;
}

export const STRAITS_BASIS =
  "Distinct vessels whose archived AIS fixes cross each strait's IHO S-23 limit line, counted per hour from our own " +
  "terrestrial AIS archive, with the vessels seen on each side of the line as the receiver-coverage reading (both sides must be seen). Where coverage is thin, " +
  "a zero means no receiver, not a closed strait. RAW derived counts, not an official transit count and not a signal.";

export interface StraitsDeps { baseDir?: string; nowMs?: number; /** tests: another gate table */ gates?: readonly Gate[] }
const cache = new Map<string, { at: number; ttl: number; body: StraitsAtAnswer }>();
export function _clearStraitsCache(): void { cache.clear(); }

export function buildStraitsAt(atSec: number, deps: StraitsDeps = {}): StraitsAtAnswer {
  const nowMs = deps.nowMs ?? Date.now();
  const hourSec = Math.floor(atSec / H) * H;
  const key = `${deps.baseDir ?? ""}|${hourSec}`;
  const hit = cache.get(key);
  // ages are against the playhead itself, so a cached answer is re-stamped
  if (hit && nowMs - hit.at < hit.ttl) {
    return { ...hit.body, at: atSec, gates: hit.body.gates.map((g) => ({ ...g, age_sec: g.age_sec === null ? null : atSec - hourSec })) };
  }
  const read = readChokepointRecords(hourSec - (COVERAGE_WINDOW_HOURS - 1) * H, hourSec + H, { baseDir: deps.baseDir });
  const byGate = new Map<string, Map<number, GateHourRecord>>();
  for (const r of read.records) {
    let m = byGate.get(r.gate);
    if (!m) { m = new Map(); byGate.set(r.gate, m); }
    m.set(r.t, r);
  }
  const gates = (deps.gates ?? GATES).map((g): StraitReading => {
    const m = byGate.get(g.id) ?? new Map<number, GateHourRecord>();
    const cur = m.get(hourSec);
    const okRec = cur && cur.state === "ok" ? (cur as GateHourOk) : null;
    let crossings = 0, counted = 0, noData = 0, missing = 0, floor = false;
    for (let h = hourSec - 23 * H; h <= hourSec; h += H) {
      const r = m.get(h);
      if (!r) { missing++; continue; }
      if (r.state !== "ok") { noData++; continue; }
      counted++;
      crossings += r.crossings;
      if (!r.carry) floor = true;
    }
    const box: Array<number | null> = [];
    for (let h = hourSec - (COVERAGE_WINDOW_HOURS - 1) * H; h <= hourSec; h += H) {
      const r = m.get(h);
      box.push(coverageValue(r)); // two-sided: the smaller side's vessels, null on a line without sides
    }
    const coverage = coverageClass(box);
    return {
      id: g.id, name: g.name, s23: g.s23,
      line: [[g.a[1], g.a[0]], [g.b[1], g.b[0]]],
      seas: [g.seas[0].name, g.seas[1].name],
      status: okRec ? "ok" : cur ? "no_vessel_data" : "not_recorded",
      hour: okRec ? { crossings: okRec.crossings, dir: okRec.dir, class: okRec.class, vessels_seen: okRec.box_vessels, carry: okRec.carry } : null,
      why_no_data: cur && cur.state === "no_vessel_data" ? cur.why : null,
      last24h: { crossings, hours_counted: counted, hours_no_data: noData, hours_not_recorded: missing, floor: floor || noData > 0 || missing > 0 },
      coverage,
      traffic_reading: !g.under_review && (coverage.cls === "covered" || coverage.cls === "partial"),
      under_review: g.under_review?.why ?? null,
      age_sec: okRec ? atSec - hourSec : null,
    };
  });
  const body: StraitsAtAnswer = {
    kind: "raw", layer: "chokepoints", derived: true, at: atSec,
    hour: new Date(hourSec * 1000).toISOString().slice(0, 13),
    gates, left_out: GATES_LEFT_OUT.map((x) => ({ ...x })),
    source: GATE_SOURCE, counts_source: "our own vessel archive (aisstream.io terrestrial AIS)",
    basis: STRAITS_BASIS, generated_at: new Date(nowMs).toISOString(),
  };
  const recent = nowMs / 1000 - hourSec < 3 * H;
  cache.set(key, { at: nowMs, ttl: recent ? STRAITS_CACHE_RECENT_MS : STRAITS_CACHE_OLD_MS, body });
  while (cache.size > 128) cache.delete(cache.keys().next().value as string);
  return body;
}

export function straitsAtAnswer(raw: Record<string, unknown>, deps: StraitsDeps = {}):
  { status: 200; body: StraitsAtAnswer } | { status: 400; body: { error: string } } {
  const p = parseStraitsAtQuery(raw, deps.nowMs ?? Date.now());
  if (!p.ok) return { status: 400, body: { error: p.error } };
  return { status: 200, body: buildStraitsAt(p.atSec, deps) };
}

/** Boot wiring (server/routes.ts calls this once). */
export function registerReplayChokepointsRoute(app: Express, deps: StraitsDeps = {}): void {
  app.get("/api/data/replay/chokepoints", (req, res) => {
    try {
      const out = straitsAtAnswer(req.query as Record<string, unknown>, deps);
      res.set("Cache-Control", "no-store");
      res.status(out.status).json(out.body);
    } catch (e: unknown) {
      res.status(500).json({ error: e instanceof Error ? e.message : "strait crossings replay read failed" });
    }
  });
}
