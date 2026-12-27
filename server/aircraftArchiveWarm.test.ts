// Cold-scan [REPAIR] (2026-12-09): the /hexes list and the fleet series are
// built in the background from ONE pass over the aircraft archive, and the
// three routes never start a scan. Synthetic archive + spine throughout.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import express from "express";
import type { AddressInfo } from "node:net";
import {
  runAircraftArchivePass, refreshAircraftArchive, sendWarming, bootAircraftArchiveWarm, aircraftWarmState,
  _resetAircraftWarmForTests, WARM_FIRST_DELAY_MS, WARMING_RETRY_AFTER_S, WARMING_BODY,
} from "./aircraftArchiveWarm";
import { distinctArchivedAircraft, peekAircraftHexes, _resetAircraftEntityCache } from "./aircraftEntities";
import { buildFleetSeries, peekFleetSeries, _resetFleetCache } from "./fleetUtilization";
import { passAircraftArchive } from "./aircraftArchivePass";
import { EVENT_STUDY_FIRST_TICK_MS } from "./eventStudy";
import { CHOKEPOINT_FIRST_TICK_MS } from "./chokepointTransits";
import { GNSS_SUMMARY_FIRST_TICK_MS } from "./disruptionEvents";
import { OFFLOAD_FIRST_TICK_DELAY_MS } from "./archiveOffload";
import { PEAK_CATCHUP_DELAY_MS } from "./peakCatchUp";
import { AERO_PREFETCH_FIRST_DELAY_MS } from "./aeroCharts";
import { DECISION_BACKFILL_DELAY_MS } from "./decisionBackfill";
import { LAZY_PRICES_BACKFILL_FIRST_TICK_MS } from "./lazyPricesBackfill";

beforeEach(() => { _resetAircraftEntityCache(); _resetFleetCache(); _resetAircraftWarmForTests(); });

const MON = Date.parse("2026-06-29T00:00:00Z") / 1000;

/** A synthetic archive: `files` hour files (every third gzipped), `hexes`
 *  aircraft each seen every 10 min, some on the ground, a third of them
 *  corporate in the spine, callsigns with a known airline prefix on others. */
export function syntheticArchive(files: number, hexes: number, perHexPerFile = 6): { base: string; spineFp: string } {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "acwarm-"));
  fs.mkdirSync(path.join(base, "aircraft"), { recursive: true });
  const entities: Record<string, unknown> = {};
  for (let h = 0; h < hexes; h++) {
    if (h % 3 === 0) entities[hexOf(h)] = { n_number: `N${h}`, owner: `OWNER ${h % 50} LLC`, registrant_type: "llc" };
  }
  const spineFp = path.join(base, "spine.json");
  fs.writeFileSync(spineFp, JSON.stringify({ entities }));
  for (let f = 0; f < files; f++) {
    const t0 = MON + f * 3600;
    const day = new Date(t0 * 1000).toISOString().slice(0, 10);
    const hour = String(new Date(t0 * 1000).getUTCHours()).padStart(2, "0");
    const rows: string[] = [];
    for (let h = 0; h < hexes; h++) {
      for (let k = 0; k < perHexPerFile; k++) {
        const r: Record<string, unknown> = { t: t0 + k * 600, i: hexOf(h).toUpperCase(), la: 40 + h / 1e4, lo: -75 };
        if (h % 4 === 1) r.c = `AAL${h % 900}`;
        if (h % 5 === 2 && k % 2 === 0) r.c = `N${h}`;
        if (h % 7 === 3) r.ty = k % 2 ? "B738" : "C172";
        if (h % 6 === 5 && k === 0) r.g = true;
        rows.push(JSON.stringify(r));
      }
    }
    rows.push("not json", "");
    const name = `${day}-${hour}.jsonl`;
    const body = rows.join("\n") + "\n";
    if (f % 3 === 0) fs.writeFileSync(path.join(base, "aircraft", name + ".gz"), zlib.gzipSync(body));
    else fs.writeFileSync(path.join(base, "aircraft", name), body);
  }
  return { base, spineFp };
}
function hexOf(h: number): string { return (0xa00000 + h).toString(16); }

test("one shared pass installs exactly what the two separate scans build", async () => {
  const { base, spineFp } = syntheticArchive(12, 300);
  const hexesSeparate = await distinctArchivedAircraft(base);
  const seriesSeparate = await buildFleetSeries(base, spineFp);
  assert.ok(hexesSeparate.length === 300 && seriesSeparate.length > 10, "the fixture exercises both builders");
  _resetAircraftEntityCache(); _resetFleetCache();
  assert.equal(peekAircraftHexes(), null);
  assert.equal(peekFleetSeries(), null);
  const r = await runAircraftArchivePass(base, spineFp, () => Date.parse("2026-12-09T12:00:00Z"));
  assert.equal(r.files, 12);
  assert.deepEqual(peekAircraftHexes()!.hexes, hexesSeparate);
  assert.deepEqual(peekFleetSeries()!.series, seriesSeparate);
  assert.equal(peekAircraftHexes()!.as_of, "2026-12-09T12:00:00.000Z");
  assert.equal(peekFleetSeries()!.as_of, "2026-12-09T12:00:00.000Z");
});

test("the shared pass reads each file once and parses each line once", async () => {
  const { base } = syntheticArchive(5, 20, 3);
  let seenA = 0, seenB = 0;
  const counts = await passAircraftArchive(base, [() => { seenA++; }, () => { seenB++; }]);
  assert.equal(counts.files, 5);
  assert.equal(counts.lines, 5 * 20 * 3, "the junk line is skipped, every row counted once");
  assert.equal(seenA, counts.lines);
  assert.equal(seenB, counts.lines);
});

test("a missing archive is an empty pass, never a throw", async () => {
  const r = await runAircraftArchivePass("/nonexistent/base", "/nonexistent/spine.json");
  assert.equal(r.files, 0);
  assert.deepEqual(peekAircraftHexes()!.hexes, []);
});

test("the warming answer: 503, Retry-After, the archive routes' body, warming_up true", async () => {
  const app = express();
  app.get("/w", (_req, res) => { sendWarming(res); });
  const server = app.listen(0);
  await new Promise((r) => server.once("listening", r));
  try {
    const r = await fetch(`http://127.0.0.1:${(server.address() as AddressInfo).port}/w`);
    assert.equal(r.status, 503);
    assert.equal(r.headers.get("retry-after"), String(WARMING_RETRY_AFTER_S));
    const b = await r.json();
    assert.equal(b.error, WARMING_BODY.error);
    assert.equal(b.error, "warming up — first archive scan in progress", "the same text /api/v1/stats/portdwell sends");
    assert.equal(b.warming_up, true);
    assert.equal(b.pass_running, false);
  } finally { server.close(); }
});

test("the routes never start a scan: they read the held copy or answer warming (routes.ts source)", () => {
  const src = fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "routes.ts"), "utf8");
  for (const route of ['"/api/data/aircraft/hexes"', '"/api/data/fleet-utilization"', '"/api/v1/data/fleet-utilization"']) {
    const at = src.indexOf(`app.get(${route}`);
    assert.ok(at > 0, route);
    const body = src.slice(at, src.indexOf("\n  });", at));
    assert.match(body, /peek(AircraftHexes|FleetSeries)\(\)/, `${route} reads the held copy`);
    assert.match(body, /sendWarming\(res\)/, `${route} answers warming`);
    assert.doesNotMatch(body, /archivedAircraftCached|fleetSeriesCached|distinctArchivedAircraft|buildFleetSeries|await /, `${route} never scans or waits`);
  }
  assert.match(src, /bootAircraftArchiveWarm\(\)/);
});

test("the first pass is not inside the first 2 minutes and does not share a slot with the other boot jobs", () => {
  assert.ok(WARM_FIRST_DELAY_MS >= 2 * 60_000);
  const taken = [
    EVENT_STUDY_FIRST_TICK_MS, CHOKEPOINT_FIRST_TICK_MS, GNSS_SUMMARY_FIRST_TICK_MS, OFFLOAD_FIRST_TICK_DELAY_MS,
    PEAK_CATCHUP_DELAY_MS, AERO_PREFETCH_FIRST_DELAY_MS, DECISION_BACKFILL_DELAY_MS, LAZY_PRICES_BACKFILL_FIRST_TICK_MS,
    5 * 60_000, // globalAircraft's intent fold (a literal in globalAircraft.ts)
  ];
  for (const t of taken) assert.ok(Math.abs(t - WARM_FIRST_DELAY_MS) >= 60_000, `${t} ms is within a minute of the pass`);
});

test("boot schedules the pass, it runs once when due, and a second boot is a no-op", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
  const { base } = syntheticArchive(2, 5, 2);
  const prev = process.env.DATA_DIR;
  process.env.DATA_DIR = base; // archiveBaseDir() resolves under DATA_DIR
  try {
    bootAircraftArchiveWarm({ firstDelayMs: 1000, intervalMs: 10_000 });
    bootAircraftArchiveWarm({ firstDelayMs: 1 });
    const s0 = aircraftWarmState();
    assert.equal(s0.passes, 0);
    assert.equal(s0.firstDueAt! - s0.bootAt, 1000);
    t.mock.timers.tick(999);
    assert.equal(aircraftWarmState().lastStartedAt, null, "nothing before it is due");
    t.mock.timers.tick(1);
    assert.notEqual(aircraftWarmState().lastStartedAt, null, "started when due");
  } finally {
    t.mock.timers.reset();
    if (prev === undefined) delete process.env.DATA_DIR; else process.env.DATA_DIR = prev;
    // let the started pass settle against the real loop
    for (let i = 0; i < 50 && aircraftWarmState().running; i++) await new Promise((r) => setTimeout(r, 20));
  }
});

// MOVED 2026-12-09 from aircraftEntities.test.ts "archivedAircraftCached: scans
// once per TTL window" (the function is removed): data that arrives after a
// pass is NOT seen and the held as_of does not move until the next pass; the
// next pass picks it up. The TTL itself is replaced by WARM_INTERVAL_MS.
test("the held copy: new archive data is not seen until the next pass, then it is", async () => {
  const { base, spineFp } = syntheticArchive(1, 1, 1);
  await runAircraftArchivePass(base, spineFp, () => 1_000_000);
  const first = peekAircraftHexes()!;
  assert.equal(first.hexes.length, 1);
  fs.writeFileSync(path.join(base, "aircraft", "2026-07-01-01.jsonl"), JSON.stringify({ t: 2, i: "bbb222" }) + "\n");
  const second = peekAircraftHexes()!;
  assert.equal(second.hexes.length, 1, "between passes the held list is served");
  assert.equal(second.as_of, first.as_of);
  assert.equal(peekFleetSeries()!.as_of, first.as_of);
  await runAircraftArchivePass(base, spineFp, () => 2_000_000);
  assert.equal(peekAircraftHexes()!.hexes.length, 2, "the next pass sees the new file");
  assert.notEqual(peekAircraftHexes()!.as_of, first.as_of);
});

test("refresh is single-flight and records what it did", async () => {
  const { base, spineFp } = syntheticArchive(3, 30, 2);
  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), "acwarm-state-"));
  await Promise.all([
    refreshAircraftArchive({ base, spineFp, stateDir }),
    refreshAircraftArchive({ base, spineFp, stateDir }),
  ]);
  const s = aircraftWarmState();
  assert.equal(s.passes, 1, "the second call returned at once");
  assert.equal(s.lastFiles, 3);
  assert.equal(s.running, false);
  assert.equal(peekAircraftHexes()!.hexes.length, 30);
});
