// B3 disruption events battery: each rule fires on a fixture built to fire,
// and each exclusion (stale hour, no baseline, refractory, thin or
// uncovered strait, receiver control, incomplete day, closures, the
// 6 h same-program refractory) holds on a fixture built to trip it.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import {
  summarizeHour, runGnssSummaryPass, readGnssSummaries, gnssOnsetEvents, straitDropEvents, faaProgramEvents,
  parseDisruptionsQuery, disruptionsAnswer, buildDisruptions, registerDisruptionsRoute, _resetDisruptionsForTests,
  GNSS_ONSET, STRAIT_DROP, disruptionUnreadableLines, type GnssHourSummary, type SummaryCell,
} from "./disruptionEvents";
import { chokepointDir, GATES, type GateHourRecord } from "./chokepointTransits";
import { _clearGnssCaches } from "./replayGnss";
import { hourName } from "./aircraftWindow";

const H = 3600, DAY = 86400;
const T0 = Date.UTC(2026, 11, 1, 12) / 1000; // an hour start
const NOW_MS = Date.UTC(2026, 11, 6, 12) * 1;
const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "disrupt-"));

// ── rule 1 ───────────────────────────────────────────────────────────────────
test("summarizeHour: distinct aircraft per 2-degree cell inside the hour; cells under 10 aircraft are not kept", () => {
  const rows: Array<[number, number, number, number, number]> = []; // t, la, lo, ac, zero
  for (let a = 0; a < 12; a++) rows.push([T0 + 10, 55.5, 20.5, a, a < 4 ? 1 : 0], [T0 + 20, 55.6, 20.6, a, 0]);
  for (let a = 100; a < 105; a++) rows.push([T0 + 30, 10, 10, a, 0]);
  rows.push([T0 + H, 55.5, 20.5, 999, 1]); // the next hour: not counted
  const h = { n: rows.length, t: Int32Array.from(rows.map((r) => r[0])), la: Float32Array.from(rows.map((r) => r[1])), lo: Float32Array.from(rows.map((r) => r[2])), ac: Uint32Array.from(rows.map((r) => r[3])), zero: Uint8Array.from(rows.map((r) => r[4])) };
  const s = summarizeHour(T0, h);
  assert.deepEqual(s.cells, [[54, 20, 12, 4]]);
  assert.equal(s.total, 17);
});

test("summary pass: writes each closed hour once, missing only after 3 h, reads back last-line-wins", async () => {
  _clearGnssCaches();
  const base = tmp();
  const dir = path.join(base, "aircraft");
  fs.mkdirSync(dir, { recursive: true });
  const now = T0 + 5 * H + 30 * 60; // last closed (+15 min settle) = T0 + 4 h
  const rows: string[] = [];
  for (let a = 0; a < 10; a++) rows.push(JSON.stringify({ i: `ab${a}`, t: T0 + 4 * H + 60, la: 55.5, lo: 20.5, ni: a < 3 ? 0 : 8, pt: "adsb_icao" }));
  rows.push(JSON.stringify({ i: "mlat1", t: T0 + 4 * H + 60, la: 55.5, lo: 20.5, ni: 0, pt: "mlat" })); // not broadcast: never counted
  fs.writeFileSync(path.join(dir, `${hourName(T0 + 4 * H)}.jsonl`), rows.join("\n") + "\n");
  const r = await runGnssSummaryPass({ baseDir: base, nowMs: now * 1000, cold: null, maxHours: 48 });
  assert.equal(r.summarized, 1);
  assert.ok(r.missing >= 1, "hours closed 3+ h ago with no file are written missing");
  assert.ok(r.pending >= 1, "hours closed under 3 h ago with no file wait");
  const sums = readGnssSummaries(T0, T0 + 5 * H, base);
  assert.deepEqual(sums.get(T0 + 4 * H)?.cells, [[54, 20, 10, 3]]);
  assert.equal(sums.get(T0 + 4 * H)?.total, 10);
  assert.equal(sums.get(T0 + 3 * H), undefined, "1.5 h after it closed: not yet written missing");
  assert.equal(sums.get(T0)?.state, "missing");
  const again = await runGnssSummaryPass({ baseDir: base, nowMs: now * 1000, cold: null, maxHours: 48 });
  assert.equal(again.summarized, 0, "an hour is summarized once");
  // a torn last line (a crash mid-append) is skipped and counted, and its hour is done again
  const before = disruptionUnreadableLines();
  fs.appendFileSync(path.join(base, "gnss_cells_hourly", `${new Date((T0 + 4 * H) * 1000).toISOString().slice(0, 10)}.jsonl`), '{"t":12');
  assert.equal(readGnssSummaries(T0, T0 + 5 * H, base).get(T0 + 4 * H)?.total, 10);
  assert.equal(disruptionUnreadableLines(), before + 1);
});

/** quiet baseline hours (same UTC hour, prior days) + the hour under test */
function sumsFixture(o: { quietShareN0?: number; testN0?: number; testA?: number; totalTest?: number; days?: number; extraHit?: number } = {}): Map<number, GnssHourSummary> {
  const m = new Map<number, GnssHourSummary>();
  const cell = (n0: number, a = 40): SummaryCell[] => [[54, 20, a, n0], [40, -74, 200, 0]];
  for (let d = 1; d <= (o.days ?? 15); d++) m.set(T0 - d * DAY, { t: T0 - d * DAY, state: "ok", total: 1000, cells: cell(o.quietShareN0 ?? 0) });
  m.set(T0, { t: T0, state: "ok", total: o.totalTest ?? 1000, cells: cell(o.testN0 ?? 8, o.testA ?? 40) });
  if (o.extraHit !== undefined) m.set(T0 + o.extraHit, { t: T0 + o.extraHit, state: "ok", total: 1000, cells: cell(8) });
  return m;
}

test("rule 1 fires on an onset: 8 of 40 at NIC 0 where the same hour was clean all week", () => {
  const { events, status } = gnssOnsetEvents(T0, T0 + H - 1, sumsFixture());
  assert.equal(events.length, 1);
  const e = events[0];
  assert.deepEqual([e.rule, e.kind, e.start, e.bbox], ["gnss_onset", "raw_detection", T0, [20, 54, 22, 56]]);
  assert.deepEqual(e.observed, { aircraft: 40, aircraft_nic0: 8, share: 0.2 });
  assert.deepEqual(e.baseline, { median_share: 0, hours: 7, of: 7, same_utc_hour: true });
  assert.equal(status.hours_evaluated, 1);
});

test("rule 1 exclusions: a cell high every day, under 3 NIC-0 aircraft, a stale hour, no baseline, the 24 h refractory", () => {
  assert.equal(gnssOnsetEvents(T0, T0 + H - 1, sumsFixture({ quietShareN0: 6 })).events.length, 0, "high all week: state, not an event");
  assert.equal(gnssOnsetEvents(T0, T0 + H - 1, sumsFixture({ testN0: 2, testA: 12 })).events.length, 0, "2 of 12 is 17% but under 3 aircraft");
  const stale = gnssOnsetEvents(T0, T0 + H - 1, sumsFixture({ totalTest: 2500 }));
  assert.deepEqual([stale.events.length, stale.status.hours_stale], [0, 1], "global feed at 2.5x its same-hour median: not evaluated");
  const nb = gnssOnsetEvents(T0, T0 + H - 1, sumsFixture({ days: 3 }));
  assert.deepEqual([nb.events.length, nb.status.hours_no_baseline], [0, 1]);
  // the same cell 5 h later re-crosses: same episode (refractory); its baseline hours do not exist, so give it one
  const m = sumsFixture();
  for (let d = 1; d <= 15; d++) m.set(T0 + 5 * H - d * DAY, { t: T0 + 5 * H - d * DAY, state: "ok", total: 1000, cells: [[54, 20, 40, 0]] });
  m.set(T0 + 5 * H, { t: T0 + 5 * H, state: "ok", total: 1000, cells: [[54, 20, 40, 9]] });
  assert.equal(gnssOnsetEvents(T0, T0 + 6 * H, m).events.length, 1, "one episode, not two");
  const missing = new Map(sumsFixture());
  missing.set(T0, { t: T0, state: "missing" });
  assert.deepEqual([gnssOnsetEvents(T0, T0 + H - 1, missing).events.length, gnssOnsetEvents(T0, T0 + H - 1, missing).status.hours_missing], [0, 1]);
  assert.equal(gnssOnsetEvents(T0, T0 + H - 1, new Map()).status.hours_not_summarized, 1);
});

// ── rule 2 ───────────────────────────────────────────────────────────────────
const D0 = Date.UTC(2026, 10, 1) / 1000; // first recorded day
function okLine(gate: string, t: number, crossings: number, box: number, carry = true): GateHourRecord {
  return { gate, hour: "x", t, state: "ok", src: "local", carry, crossings, dir: {}, class: { cargo: crossings, tanker: 0, passenger: 0, other: 0 }, box_vessels: box, box_fixes: box * 5, box_sides: { a: box, b: box } } as unknown as GateHourRecord;
}
/** `days` days of dover at 5 crossings/hour (120/day), box 20; then `last` overrides the final day */
function doverDays(days: number, last?: { perHour: number; box: number; hours?: number; carry?: boolean }): GateHourRecord[] {
  const out: GateHourRecord[] = [];
  for (let d = 0; d < days; d++) {
    const isLast = d === days - 1 && last;
    const hours = isLast ? last!.hours ?? 24 : 24;
    for (let h = 0; h < hours; h++) out.push(okLine("dover", D0 + d * DAY + h * H, isLast ? last!.perHour : 5, isLast ? last!.box : 20, isLast ? last!.carry ?? true : true));
  }
  return out;
}
const reader = (recs: GateHourRecord[]) => (a: number, b: number) => recs.filter((r) => r.t >= a && r.t <= b);
const lastDayRange = (days: number): [number, number] => [D0 + (days - 1) * DAY, D0 + days * DAY + 60];

test("rule 2 cannot fire before 28 complete days and says how many it has", () => {
  const recs = doverDays(10, { perHour: 1, box: 20 });
  const { events, gates } = straitDropEvents(...lastDayRange(10), reader(recs));
  assert.equal(events.length, 0);
  const d = gates.find((g) => g.id === "dover")!;
  assert.deepEqual([d.baseline_days_recorded, d.of, d.can_fire, d.days_excluded.baseline_building], [9, 28, false, 1]);
});

test("rule 2 fires when crossings halve while the receivers still see the strait", () => {
  const recs = doverDays(30, { perHour: 2, box: 19 });
  const { events, gates } = straitDropEvents(...lastDayRange(30), reader(recs));
  assert.equal(events.length, 1);
  assert.deepEqual(events[0].observed, { crossings: 48, hours_counted: 24, vessels_seen_mean: 19 });
  assert.deepEqual(events[0].baseline, { median_crossings: 120, median_vessels_seen: 20, days: 28 });
  assert.equal(gates.find((g) => g.id === "dover")!.can_fire, true);
  assert.match(events[0].source, /CC BY 3\.0/);
});

test("rule 2 exclusions: receiver control, incomplete day, uncovered gate, thin baseline, carry lost", () => {
  const ex = (recs: GateHourRecord[]) => straitDropEvents(...lastDayRange(30), reader(recs));
  const rc = ex(doverDays(30, { perHour: 2, box: 8 }));
  assert.deepEqual([rc.events.length, rc.gates.find((g) => g.id === "dover")!.days_excluded.receiver_control], [0, 1], "fewer ships seen at all: coverage, not traffic");
  const inc = ex(doverDays(30, { perHour: 2, box: 20, hours: 21 }));
  assert.deepEqual([inc.events.length, inc.gates.find((g) => g.id === "dover")!.days_excluded.day_incomplete], [0, 1]);
  const carry = ex(doverDays(30, { perHour: 2, box: 20, carry: false }));
  assert.equal(carry.events.length, 0, "a day whose cross-hour join failed is not complete");
  const thin: GateHourRecord[] = doverDays(30).map((r) => ({ ...r, box_vessels: 1, box_sides: { a: 1, b: 1 } }) as GateHourRecord);
  const t = ex(thin);
  assert.equal(t.gates.find((g) => g.id === "dover")!.days_excluded.not_covered, 1, "a thin strait is never evaluated");
  const quiet: GateHourRecord[] = doverDays(30, { perHour: 0, box: 20 }).map((r) => (r.state === "ok" && r.crossings === 5 ? { ...r, crossings: 0 } : r) as GateHourRecord);
  assert.equal(ex(quiet).gates.find((g) => g.id === "dover")!.days_excluded.baseline_below_minimum, 1);
});

test("rule 2 never reads a gate under review: it says so instead (the mechanism stays, no gate carries it today)", () => {
  const table = GATES.map((g) => (g.id === "dover" ? { ...g, under_review: { since: "2026-12-07", why: "a test gate under review" } } : g));
  const { events, gates } = straitDropEvents(...lastDayRange(30), reader(doverDays(30, { perHour: 2, box: 19 })), table);
  assert.equal(events.length, 0);
  const d = gates.find((g) => g.id === "dover")!;
  assert.equal(d.under_review, "a test gate under review");
  assert.equal(d.days_excluded.under_review, 1);
  assert.ok(GATES.every((g) => !g.under_review), "two-sided coverage measured Singapore thin, so its flag is gone");
});

test("two-sided coverage: a busy box seen on ONE side only is not covered, so the rule does not evaluate it", () => {
  const oneSided = doverDays(30, { perHour: 2, box: 19 }).map((r) => ({ ...r, box_sides: { a: 40, b: 0 } }) as GateHourRecord);
  const { events, gates } = straitDropEvents(...lastDayRange(30), reader(oneSided));
  assert.equal(events.length, 0);
  assert.equal(gates.find((g) => g.id === "dover")!.days_excluded.not_covered, 1);
  const legacy = doverDays(30, { perHour: 2, box: 19 }).map((r) => { const { box_sides: _s, ...rest } = r as GateHourRecord & { box_sides?: unknown }; return rest as GateHourRecord; });
  assert.equal(straitDropEvents(...lastDayRange(30), reader(legacy)).gates.find((g) => g.id === "dover")!.days_excluded.not_covered, 1, "a line without sides is not counted as covered");
});

// ── rule 3' ──────────────────────────────────────────────────────────────────
test("rule 3': one event per new FAA program; vintages within 6 h are the same program; closures are left out", () => {
  const iso = (s: number) => new Date(s * 1000).toISOString();
  const rows = [
    { type: "ground_stop", airport: "LGA", reason: "thunderstorms", end_time: "18:30 EST", rt: iso(T0) },
    { type: "ground_stop", airport: "LGA", reason: "thunderstorms", end_time: "19:00 EST", rt: iso(T0 + 1800) },
    { type: "ground_stop", airport: "LGA", reason: "thunderstorms", end_time: "20:00 EST", rt: iso(T0 + 8 * H) },
    { type: "ground_delay", airport: "SFO", reason: "low ceilings", avg: "1 hour", rt: iso(T0 + 60) },
    { type: "closure", airport: "PNS", reason: "NOTAM", rt: iso(T0 + 120) },
  ];
  const ev = faaProgramEvents(T0 - 60, T0 + DAY, rows);
  assert.deepEqual(ev.map((e) => [e.observed.type, e.observed.airport, e.start]), [["ground_stop", "LGA", T0], ["ground_delay", "SFO", T0 + 60], ["ground_stop", "LGA", T0 + 8 * H]]);
  assert.match(ev[0].end_basis, /as the FAA published it: "18:30 EST"/);
  assert.equal(ev[0].end, null, "the end is never computed");
  assert.equal(ev[1].end_basis, "not published by the FAA");
  assert.match(ev[0].start_basis, /lower bound/);
  assert.match(ev[0].source, /public domain/);
  assert.equal(faaProgramEvents(T0 + 600, T0 + DAY, rows.slice(0, 2)).length, 0, "a program already running before the range is not a new event in it");
});

// ── the read ─────────────────────────────────────────────────────────────────
test("parse: default last 7 days; from/to together; at most 31 days", () => {
  const p = parseDisruptionsQuery({}, NOW_MS);
  assert.ok(p.ok && p.toSec - p.fromSec === 7 * DAY);
  assert.equal(parseDisruptionsQuery({ from: String(T0) }, NOW_MS).ok, false);
  assert.equal(parseDisruptionsQuery({ from: String(T0), to: String(T0 + 32 * DAY) }, NOW_MS).ok, false);
  assert.equal(parseDisruptionsQuery({ from: String(T0 + 10), to: String(T0) }, NOW_MS).ok, false);
  assert.ok(parseDisruptionsQuery({ from: "2026-12-01", to: "2026-12-02T00:00:00Z" }, NOW_MS).ok);
});

test("read: all three rules from the archives, the strait rule says it is building, rejected rules named; route + v1 + wiring", async () => {
  _resetDisruptionsForTests();
  const base = tmp();
  const sd = path.join(base, "gnss_cells_hourly");
  fs.mkdirSync(sd, { recursive: true });
  for (const s of sumsFixture().values()) fs.appendFileSync(path.join(sd, `${new Date(s.t * 1000).toISOString().slice(0, 10)}.jsonl`), JSON.stringify(s) + "\n");
  fs.mkdirSync(path.join(base, "faastatus"), { recursive: true });
  fs.writeFileSync(path.join(base, "faastatus", "2026-12-01.jsonl"), JSON.stringify({ type: "ground_stop", airport: "EWR", reason: "wind", end_time: "15:00 EST", rt: new Date((T0 + 300) * 1000).toISOString() }) + "\n");
  fs.mkdirSync(chokepointDir(base), { recursive: true });
  const a = buildDisruptions(T0, T0 + H - 1, { baseDir: base, nowMs: NOW_MS });
  assert.deepEqual(a.events.map((e) => e.rule), ["gnss_onset", "faa_program"]);
  assert.equal(a.rules.strait_drop.status, "baseline_building");
  assert.equal(a.rules.strait_drop.summary, `strait rule: 0 of ${STRAIT_DROP.baselineDays} baseline days recorded; it cannot fire yet`);
  assert.deepEqual(a.rules.gnss_onset.thresholds, GNSS_ONSET);
  assert.equal(a.rejected_rules.length, 2);
  assert.match(a.basis, /Not a signal/);
  assert.equal(disruptionsAnswer({ from: "x", to: "y" }).status, 400);
  const app = express();
  registerDisruptionsRoute(app, { baseDir: base, nowMs: NOW_MS });
  const srv = app.listen(0);
  try {
    const port = (srv.address() as { port: number }).port;
    const r = await fetch(`http://127.0.0.1:${port}/api/data/disruptions?from=${T0}&to=${T0 + H - 1}`);
    assert.equal(r.status, 200);
    assert.equal(((await r.json()) as { events: unknown[] }).events.length, 2);
  } finally { srv.close(); }
  const routes = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  for (const s of ["registerDisruptionsRoute(app)", "bootDisruptionEvents()", 'app.get("/api/v1/disruptions"']) {
    assert.equal(routes.split(s).length - 1, 1, `${s} wired once`);
  }
  assert.ok(routes.includes('v1Envelope("disruptions"'), "the v1 mirror is enveloped with its license mark");
  const hb = fs.readFileSync(new URL("./jobHeartbeat.ts", import.meta.url), "utf8");
  assert.ok(hb.includes('id: "gnss_cells_hourly"'), "the summary job has a heartbeat row");
});

test("datacore boundary: no trading imports", () => {
  const src = fs.readFileSync(new URL("./disruptionEvents.ts", import.meta.url), "utf8");
  const imports = Array.from(src.matchAll(/from "\.\/([^"]+)"/g)).map((m) => m[1]);
  assert.deepEqual(imports.sort(), ["aircraftWindow", "chokepointTransits", "datacoreArchive", "gzipDayFile", "jobHeartbeat", "replayGnss"]);
});
