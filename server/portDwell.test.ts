// Port dwell analytics — synthetic-archive tests (hermetic tmpdir; same JSONL
// format datacoreArchive writes, same harness pattern as shadowFleet.test.ts).
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  portsFromSites, assignPort, detectVisits, computePortDwell, computePortDwellAsync, PortDef,
  portPresenceFromRollup, summarizeRollupPresence, RollupTrackRow, medianOf,
} from "./portDwell";
import { extractWeeklySnapshot, weekBounds } from "./portDwellWeekly";

const here = path.dirname(fileURLToPath(import.meta.url));
const NOW = Date.UTC(2026, 6, 4, 12, 0, 0);
const NOW_SEC = Math.floor(NOW / 1000);

const LA: PortDef = { id: "port_la", name: "Port of Los Angeles", lat: 33.74, lon: -118.272, radius_km: 5 };
const LB: PortDef = { id: "port_lb", name: "Port of Long Beach", lat: 33.7515, lon: -118.213, radius_km: 5 };

function writeArchive(base: string, points: Array<Record<string, any>>) {
  const dir = path.join(base, "vessels");
  fs.mkdirSync(dir, { recursive: true });
  const byHour = new Map<string, string[]>();
  for (const p of points) {
    const d = new Date(p.t * 1000).toISOString();
    const f = `${d.slice(0, 10)}-${d.slice(11, 13)}.jsonl`;
    if (!byHour.has(f)) byHour.set(f, []);
    byHour.get(f)!.push(JSON.stringify(p));
  }
  for (const [f, lines] of byHour) fs.writeFileSync(path.join(dir, f), lines.join("\n") + "\n");
}

const t = (hoursAgo: number) => Math.floor((NOW - hoursAgo * 3600_000) / 1000);

// Moored-ship track inside a fence: n points, `stepH` apart, ~0 speed.
const moored = (mmsi: string, name: string, port: PortDef, fromH: number, toH: number, stepH = 1, v = 0.2) => {
  const pts: Array<Record<string, any>> = [];
  for (let h = fromH; h >= toH; h -= stepH) {
    pts.push({ t: t(h), i: mmsi, c: name, la: port.lat + 0.005, lo: port.lon + 0.005, v });
  }
  return pts;
};

test("visit detection: moored ship in fence = one completed visit with correct dwell", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-"));
  writeArchive(base, moored("101", "BOXSHIP", LA, 40, 20)); // 20h call, left 20h ago
  const s = computePortDwell([LA, LB], 168, base, NOW);
  const la = s.ports.find((p) => p.id === "port_la")!;
  assert.equal(la.visits_completed, 1);
  assert.equal(la.in_port_now, 0);
  assert.ok(Math.abs((la.dwell_median_h ?? 0) - 20) < 0.2, `median ${la.dwell_median_h} ≠ ~20h`);
});

test("right-censoring: ship still in port counts as in_port_now, not in the dwell distribution", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-rc-"));
  writeArchive(base, moored("102", "STAYER", LA, 30, 1)); // last point 1h ago -> ongoing
  const s = computePortDwell([LA, LB], 168, base, NOW);
  const la = s.ports.find((p) => p.id === "port_la")!;
  assert.equal(la.in_port_now, 1);
  assert.equal(la.visits_completed, 0);
  assert.equal(la.dwell_median_h, null);
});

test("overlapping fences: nearest-port assignment separates LA from Long Beach", () => {
  // Point at LB's exact terminal is inside both 5km fences at the midline edge —
  // nearest wins.
  assert.equal(assignPort(LB.lat, LB.lon, [LA, LB]), "port_lb");
  assert.equal(assignPort(LA.lat, LA.lon, [LA, LB]), "port_la");
  assert.equal(assignPort(0, 0, [LA, LB]), null);
});

test("speed filter: harbor craft with high median SOG is not a port call; brief transits filtered by span/points", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-tug-"));
  writeArchive(base, [
    ...moored("103", "TUG", LA, 30, 20, 1, 7),          // 10h in fence but median 7kts
    { t: t(10), i: "104", c: "PASSER", la: LA.lat, lo: LA.lon, v: 12 },
    { t: t(9.8), i: "104", c: "PASSER", la: LA.lat + 0.01, lo: LA.lon + 0.01, v: 12 },
  ]);
  const s = computePortDwell([LA, LB], 168, base, NOW);
  const la = s.ports.find((p) => p.id === "port_la")!;
  assert.equal(la.visits_completed + la.in_port_now, 0);
});

test("the median of an even number of stays is the mean of the middle two, for the long-stay limit too", () => {
  assert.equal(medianOf([]), null);
  assert.equal(medianOf([4]), 4);
  assert.equal(medianOf([10, 11, 30]), 11);
  assert.equal(medianOf([5, 10, 20, 90]), 15);
  // ten calls: five of 10 h, four of 20 h, one of 50 h. Median 15, so the limit is 45 h (60 h with the upper middle value)
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-even-"));
  const stays = [10, 10, 10, 10, 10, 20, 20, 20, 20, 50];
  writeArchive(base, stays.flatMap((h, i) => moored(`40${i}`, `E${i}`, LA, 160 - i, 160 - i - h, 2)));
  const la = computePortDwell([LA], 168, base, NOW).ports[0];
  assert.equal(la.visits_completed, 10);
  assert.equal(la.dwell_median_h, 15);
  assert.deepEqual(la.anomaly_examples.map((a) => [a.dwell_h, a.median_h]), [[50, 15]]);
  assert.equal(la.dwell_upper_median_h, 20);
  const week = extractWeeklySnapshot({ ...computePortDwell([LA], 168, base, NOW) }, weekBounds(0), Date.now());
  assert.equal(week.ports[0].dwell_median_h, 20, "the weekly archive goes on as it began");
});

test("anomaly honesty: 3x-median flags only appear at >=10 completed visits", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-anom-"));
  // 9 normal completed calls (~10h) + 1 monster (40h): 10 total -> anomaly may fire
  const pts: Array<Record<string, any>> = [];
  for (let i = 0; i < 9; i++) {
    const start = 160 - i * 14;
    pts.push(...moored(`20${i}`, `SHIP${i}`, LA, start, start - 10, 2));
  }
  pts.push(...moored("299", "MONSTER", LA, 130, 90, 2)); // 40h dwell, done 90h ago
  writeArchive(base, pts);
  const s = computePortDwell([LA], 168, base, NOW);
  const la = s.ports[0];
  assert.equal(la.visits_completed, 10);
  assert.equal(la.anomaly_count, 1);
  assert.equal(la.anomaly_examples[0].mmsi, "299");
  assert.ok(la.anomaly_examples[0].dwell_h >= 3 * (la.dwell_median_h ?? Infinity));

  // Same monster with only 3 normal calls -> suppressed (thin median)
  const base2 = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-anom2-"));
  const pts2: Array<Record<string, any>> = [];
  for (let i = 0; i < 3; i++) {
    const start = 90 - i * 14;
    pts2.push(...moored(`30${i}`, `S${i}`, LA, start, start - 10, 2));
  }
  pts2.push(...moored("399", "MONSTER2", LA, 160, 120, 2));
  writeArchive(base2, pts2);
  const s2 = computePortDwell([LA], 168, base2, NOW);
  assert.equal(s2.ports[0].anomaly_count, 0);
});

test("coverage gap inside a call splits the visit (dwell is a lower bound, never inflated)", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-gap-"));
  writeArchive(base, [
    ...moored("105", "GAPPY", LA, 60, 50), // 10h
    // 8h archive hole (> maxGapHours 6) while presumably still moored
    ...moored("105", "GAPPY", LA, 42, 32), // 10h
  ]);
  const s = computePortDwell([LA], 168, base, NOW);
  assert.equal(s.ports[0].visits_completed, 2);
  assert.ok((s.ports[0].dwell_max_h ?? 0) < 12, "gap must split, not bridge, the visit");
});

test("wiring pinned: ports come from the verified sites registry; route + layer registered; caveat honest", () => {
  const sites = JSON.parse(fs.readFileSync(path.join(here, "..", "datacore", "sites", "strategic_sites.json"), "utf8"));
  const ports = portsFromSites(sites.sites);
  assert.equal(ports.length, 9, "expected the 9 imagery-verified ports");
  assert.ok(ports.every((p) => p.radius_km > 0 && Number.isFinite(p.lat) && Number.isFinite(p.lon)));

  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(routes.includes("/api/data/portdwell"), "route missing");
  const layers = JSON.parse(fs.readFileSync(path.join(here, "..", "datacore", "layers.json"), "utf8"));
  const l = layers.layers.find((x: any) => x.id === "portdwell");
  assert.ok(l && l.kind === "raw", "layers.json entry missing/not raw");
  assert.ok(/lower bound|gate/i.test(l.description), "user-facing description must carry the honesty caveats");

  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-cav-"));
  const s = computePortDwell(ports, 168, base, NOW);
  assert.ok(s.caveat.includes("lower bounds"), "caveat must state the lower-bound property");
  assert.ok(s.caveat.includes("gate 2"), "caveat must state the signal gate");
});

test("RATCHET [REPAIR 2026-07-05]: async dwell stats identical to sync (event-loop defect, 4th site)", async () => {
  const { computePortDwellAsync } = await import("./portDwell");
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-"));
  writeArchive(base, moored("555", "BOXSHIP", LA, 40, 20));
  const a = await computePortDwellAsync([LA, LB], 168, base, NOW);
  const s = computePortDwell([LA, LB], 168, base, NOW);
  assert.deepEqual(a, s, "async streaming dwell stats must equal the sync scan");
});

// 2026-09-06: root-causing a live finding (the portdwell_window diag probe
// now regularly exceeds the platform's proxy timeout at hours>=48) started
// with adding pointsScanned/elapsedMs so a future session can see where
// time goes without guessing. These two tests are the "measure before
// fixing" instrumentation's own ratchet.
test("foldPortVisitsAsync: pointsScanned counts every onPoint invocation, additive to existing fields", async () => {
  const { foldPortVisitsAsync } = await import("./portDwell");
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-pts-"));
  const pts = moored("555", "BOXSHIP", LA, 20, 10); // 11 hourly points, step=1h
  writeArchive(base, pts);
  const r = await foldPortVisitsAsync([LA, LB], 168, base, NOW);
  assert.equal(r.pointsScanned, pts.length, "pointsScanned must count every archived point in the window");
  assert.equal(r.vesselsSeen, 1);
  assert.ok(r.visitsByPort.get("port_la")!.length >= 1, "existing visitsByPort behavior must be unchanged");
});

test("computePortDwellAsyncTimed: stats identical to computePortDwellAsync, plus a real elapsedMs and matching pointsScanned", async () => {
  const { computePortDwellAsyncTimed } = await import("./portDwell");
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-timed-"));
  const pts = moored("555", "BOXSHIP", LA, 40, 20); // 21 hourly points
  writeArchive(base, pts);
  const untimed = await computePortDwellAsync([LA, LB], 168, base, NOW);
  const timed = await computePortDwellAsyncTimed([LA, LB], 168, base, NOW);
  const { pointsScanned, elapsedMs, ...timedStats } = timed;
  assert.deepEqual(timedStats, untimed, "computePortDwellAsyncTimed must not change the underlying stats at all");
  assert.equal(pointsScanned, pts.length);
  assert.ok(elapsedMs >= 0 && Number.isFinite(elapsedMs), `elapsedMs must be a real non-negative measurement, got ${elapsedMs}`);
});

// 2026-08-18: computePortDwellAsync's (windowHours, baseDir, nowMs) signature
// already supports an ARBITRARY historical window (nowMs need not be "now")
// — this is the exact capability the new /api/diag/portdwell_window probe
// (server/bot.ts, diag.ts) relies on to unblock the port_dwell_maritime_
// transit GATE 1 check filed-not-run since 2026-08-04 (a rolling 7-day
// production cache couldn't answer "what happened three weeks ago"). Proves
// the capability directly against this module, not just the route wiring.
test("computePortDwellAsync: an `end` in the past sees a visit invisible to the current 168h window", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-hist-"));
  // A completed call ~500h ago (well outside a "now"-anchored 168h window).
  writeArchive(base, moored("777", "OLDCALL", LA, 505, 495));
  const current = await computePortDwellAsync([LA, LB], 168, base, NOW);
  assert.equal(current.ports.find((p) => p.id === "port_la")!.visits_completed, 0,
    "the current rolling 168h window must NOT see a visit from 500h ago");
  const historical = await computePortDwellAsync([LA, LB], 48, base, NOW - 480 * 3600_000);
  const la = historical.ports.find((p) => p.id === "port_la")!;
  assert.equal(la.visits_completed, 1, "a window ending near the old visit must see it");
  assert.ok(Math.abs((la.dwell_median_h ?? 0) - 10) < 0.2, `median ${la.dwell_median_h} ≠ ~10h`);
});

// ── portPresenceFromRollup / summarizeRollupPresence (2026-09-02) ──────────
// GATE 1's rollup-summary reader — see portDwell.ts's own header comment on
// these two functions for why (reaches months the raw archive above cannot).

const row = (mmsi: string, day: string, pl: Array<[number, number]>): RollupTrackRow =>
  ({ i: mmsi, d: day, n: pl.length || 1, t0: 0, t1: 86399, bbox: [0, 0, 0, 0], pl });

const IN_LA: [number, number] = [LA.lat + 0.001, LA.lon + 0.001];
const IN_LB: [number, number] = [LB.lat + 0.001, LB.lon + 0.001];
const AT_SEA: [number, number] = [10, -140];

test("portPresenceFromRollup: single presence day is one completed run, ongoing only if it's the window's last day", () => {
  const rows = [row("111", "2026-07-15", [AT_SEA, IN_LA])];
  const closed = portPresenceFromRollup(rows, [LA, LB], "2026-07-20");
  assert.deepEqual(closed, [{ mmsi: "111", portId: "port_la", firstDay: "2026-07-15", lastDay: "2026-07-15", daysPresent: 1, ongoing: false }]);
  const open = portPresenceFromRollup(rows, [LA, LB], "2026-07-15");
  assert.equal(open[0].ongoing, true, "lastDay === lastWindowDay must right-censor as ongoing");
});

test("portPresenceFromRollup: consecutive presence days merge into one run", () => {
  const rows = [
    row("222", "2026-07-15", [IN_LA]),
    row("222", "2026-07-16", [IN_LA]),
    row("222", "2026-07-17", [IN_LA]),
  ];
  const runs = portPresenceFromRollup(rows, [LA, LB], "2026-07-20");
  assert.equal(runs.length, 1);
  assert.equal(runs[0].daysPresent, 3);
  assert.equal(runs[0].firstDay, "2026-07-15");
  assert.equal(runs[0].lastDay, "2026-07-17");
});

test("portPresenceFromRollup: a day with no in-fence point ends the run (no gap-bridging) even if presence resumes later", () => {
  const rows = [
    row("333", "2026-07-15", [IN_LA]),
    row("333", "2026-07-16", [AT_SEA]),   // no in-fence point this day — breaks the run
    row("333", "2026-07-17", [IN_LA]),
  ];
  const runs = portPresenceFromRollup(rows, [LA, LB], "2026-07-20");
  assert.equal(runs.length, 2, "one real dwell split into two runs by the missed day — a stated, not corrected, undercount bias");
  assert.equal(runs[0].daysPresent, 1);
  assert.equal(runs[1].daysPresent, 1);
});

test("portPresenceFromRollup: a missing archive day (calendar gap between rows) also ends the run", () => {
  const rows = [
    row("444", "2026-07-15", [IN_LA]),
    row("444", "2026-07-17", [IN_LA]), // 07-16 has no row at all (e.g. archive gap)
  ];
  const runs = portPresenceFromRollup(rows, [LA, LB], "2026-07-20");
  assert.equal(runs.length, 2);
});

test("portPresenceFromRollup: switching ports on consecutive days closes the first run and opens a second", () => {
  const rows = [
    row("555", "2026-07-15", [IN_LA]),
    row("555", "2026-07-16", [IN_LB]),
  ];
  const runs = portPresenceFromRollup(rows, [LA, LB], "2026-07-20");
  assert.equal(runs.length, 2);
  assert.equal(runs[0].portId, "port_la");
  assert.equal(runs[1].portId, "port_lb");
});

test("summarizeRollupPresence: aggregates completed/ongoing/unique-vessel counts per port across vessels", () => {
  const byVessel = new Map<string, RollupTrackRow[]>([
    ["111", [row("111", "2026-07-15", [IN_LA]), row("111", "2026-07-16", [IN_LA])]], // completed call, port_la
    ["222", [row("222", "2026-07-18", [IN_LA])]],                                     // ongoing (last window day), port_la
    ["333", [row("333", "2026-07-15", [IN_LB])]],                                     // completed call, port_lb
  ]);
  const summary = summarizeRollupPresence(byVessel, [LA, LB], "2026-07-18");
  assert.equal(summary.port_la.visits_completed, 1);
  assert.equal(summary.port_la.unique_vessels, 2);
  assert.equal(summary.port_la.in_port_now, 1);
  assert.equal(summary.port_lb.visits_completed, 1);
  assert.equal(summary.port_lb.unique_vessels, 1);
  assert.equal(summary.port_lb.in_port_now, 0);
});

test("in port now: silence from a port is not an empty port (async fold agrees with the sync one)", async () => {
  // 2026-12-27: every port showed 0 ships in port beside 140 visits in the
  // window, because the ship feed had gone quiet.
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-silent-"));
  writeArchive(base, [
    ...moored("201", "HEARD LAST NIGHT", LA, 40, 20),
    ...moored("202", "PASSING", LB, 2, 1, 1, 9), // two fast points: no visit, but the port is heard
    ...moored("203", "FAR AWAY", { ...LA, lat: 60, lon: 5 }, 4, 0), // a fresh ship elsewhere says nothing about these ports
  ]);
  const s = computePortDwell([LA, LB], 168, base, NOW);
  const [la, lb] = ["port_la", "port_lb"].map((id) => s.ports.find((p) => p.id === id)!);
  assert.deepEqual([la.visits_completed, la.in_port_now, la.in_port_known], [1, 0, false]);
  assert.equal(la.last_position_at, new Date(NOW - 20 * 3600_000).toISOString());
  assert.deepEqual([lb.in_port_now, lb.in_port_known], [0, true], "heard an hour ago and nobody is moored: a real 0");
  const cold = await computePortDwellAsync([LA, LB], 168, base, NOW);
  const warm = await computePortDwellAsync([LA, LB], 168, base, NOW); // closed hours now come from cached partials
  assert.deepEqual(cold, s);
  assert.deepEqual(warm, s);
});

test("in port now: a port with no position in the window is unknown and names no time", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "vt-dwell-never-"));
  writeArchive(base, moored("204", "STAYER", LA, 30, 1));
  const s = computePortDwell([LA, LB], 168, base, NOW);
  const [la, lb] = ["port_la", "port_lb"].map((id) => s.ports.find((p) => p.id === id)!);
  assert.deepEqual([la.in_port_now, la.in_port_known], [1, true]);
  assert.deepEqual([lb.in_port_now, lb.in_port_known, lb.last_position_at], [0, false, null]);
});
