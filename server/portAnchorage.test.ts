// Port anchorage waits (portdwell PORT CONGESTION upgrade, 2026-12-16):
// the waiting-at-anchor classifier, the per-vessel wait detector, the
// averaging, the daily series, and full-vs-incremental fold exactness.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  ANCHOR_RULE, ANCHOR_RULE_TEXT, DESTINATION_NOT_REPORTED, ANCHORAGE_FOLD_ENV,
  motionClass, buildAnchorageIndex, locateAnchorage, classifyAnchorPoint, AnchorWaitDetector,
  aggregateWaits, updateSeries, seriesForPort, foldAnchorWaitsAsync, computeAnchoragePayload,
  _resetAnchorageFoldForTests, loadAnchorageAreas, anchorageAreasGeojson,
  type AnchorageAreaDef, type AnchorWait, type AnchorPt,
} from "./portAnchorage";
import type { PortDef } from "./portDwell";

const LB: PortDef = { id: "port_lb", name: "Port of Long Beach", lat: 33.7515, lon: -118.213, radius_km: 5 };
const SAV: PortDef = { id: "port_savannah", name: "Port of Savannah", lat: 32.129, lon: -81.144, radius_km: 5 };
// a 0.04 x 0.04 deg square anchorage ~8 km south of Long Beach
const SQ: AnchorageAreaDef = {
  id: "port_lb:anch000", port_id: "port_lb", name: "Test Anchorage F",
  geometry: { type: "Polygon", coordinates: [[[-118.24, 33.66], [-118.20, 33.66], [-118.20, 33.70], [-118.24, 33.70], [-118.24, 33.66]]] },
};
const IDX = buildAnchorageIndex([LB, SAV], [SQ]);
const IN = { la: 33.68, lo: -118.22 };          // inside SQ
const OUT = { la: 33.60, lo: -118.40 };         // open water, no anchorage

const NOW = Date.UTC(2026, 11, 16, 12, 30, 0);
const ts = (hoursAgo: number) => Math.floor((NOW - hoursAgo * 3600_000) / 1000);

test("motion rule: SOG < 0.5 opens; status 1 with SOG < 1.0 or no SOG opens; 0.5-1.0 only continues; moored never", () => {
  assert.equal(motionClass(0.0, undefined), "W");
  assert.equal(motionClass(0.4, undefined), "W");
  assert.equal(motionClass(0.5, undefined), "C");
  assert.equal(motionClass(0.9, undefined), "C");
  assert.equal(motionClass(1.0, undefined), "X");
  assert.equal(motionClass(0.7, 1), "W");
  assert.equal(motionClass(undefined, 1), "W");
  assert.equal(motionClass(3.0, 1), "X", "stale 'at anchor' status while underway is not trusted");
  assert.equal(motionClass(0.0, 5), "X", "moored is at a berth, never waiting");
  assert.equal(motionClass(undefined, undefined), "X", "no SOG and no status: never guessed");
  assert.equal(motionClass(undefined, 0), "X");
});

test("location: documented polygon wins; ports without one use the stated radius ring, outside every berth fence", () => {
  assert.deepEqual(locateAnchorage(IN.la, IN.lo, IDX), { portId: "port_lb", areaId: "port_lb:anch000" });
  assert.equal(locateAnchorage(OUT.la, OUT.lo, IDX), null);
  assert.equal(locateAnchorage(LB.lat + 0.01, LB.lon, IDX), null, "berth area of a documented port is not anchorage");
  assert.ok(IDX.ringPorts.has("port_savannah") && !IDX.ringPorts.has("port_lb"));
  // Savannah: 2 km (berth) no, 12 km yes, 40 km no
  assert.equal(locateAnchorage(SAV.lat + 0.018, SAV.lon, IDX), null);
  assert.deepEqual(locateAnchorage(SAV.lat + 0.108, SAV.lon, IDX), { portId: "port_savannah", areaId: null });
  assert.equal(locateAnchorage(SAV.lat + 0.36, SAV.lon, IDX), null);
  assert.equal(classifyAnchorPoint({ t: 0, ...IN, v: 4 }, IDX).cls, "X", "moving through the anchorage is transit");
  assert.match(ANCHOR_RULE_TEXT, /SOG < 0\.5 kn/);
  assert.match(ANCHOR_RULE_TEXT, /moored/);
});

const fix = (hoursAgo: number, v?: number, extra: Partial<AnchorPt> = {}): AnchorPt =>
  ({ t: ts(hoursAgo), ...IN, v, ...extra });

function run(pts: AnchorPt[], mmsi = "1"): AnchorWait[] {
  const d = new AnchorWaitDetector(mmsi);
  for (const p of pts) d.push(p, IDX);
  return d.finish();
}

test("detector: an anchor wait opens on the first stationary fix and stays open through swing (0.5-1 kn)", () => {
  const pts = [fix(30, 0.2, { c: "EVER X", de: "USLGB" }), fix(29, 0.8)];
  for (let h = 28; h >= 0.5; h -= 0.5) pts.push(fix(h, 0.3));
  const w = run(pts);
  assert.equal(w.length, 1);
  assert.equal(w[0].open, true);
  assert.equal(w[0].firstT, ts(30));
  assert.equal(w[0].lastT, ts(0.5));
  assert.equal(w[0].name, "EVER X");
  assert.equal(w[0].destination, "USLGB");
});

test("detector: swing speed cannot OPEN a wait; leaving the area, speeding up, mooring, or a >6h gap ends it", () => {
  assert.equal(run([fix(5, 0.8), fix(4, 0.8), fix(3, 0.9)]).length, 0);
  const left = run([fix(10, 0.1), fix(9, 0.1), { t: ts(8), ...OUT, v: 0.1 }, fix(7, 0.1), fix(6, 0.1)]);
  assert.equal(left.length, 2, "re-entering after leaving is a new wait");
  assert.equal(left[0].open, false);
  const gap = run([fix(20, 0.1), fix(19, 0.1), fix(12, 0.1), fix(11, 0.1)]);
  assert.equal(gap.length, 2, "a 7 h coverage gap splits the wait (lower bound)");
  const moored = run([fix(10, 0.1), fix(9, 0.1), fix(8, 0, { ns: 5 })]);
  assert.equal(moored.length, 1);
  assert.equal(moored[0].lastT, ts(9));
});

test("detector: < 30 min or a single fix is not a wait", () => {
  assert.equal(run([fix(2, 0.1), fix(1.6, 0.1)]).length, 0, "24 min");
  assert.equal(run([fix(2, 0.1)]).length, 0);
  assert.equal(run([fix(2, 0.1), fix(1.5, 0.1)]).length, 1, "30 min");
});

test("averaging: avg = mean of (now - first fix at anchor) over ships waiting now; stale open waits are history", () => {
  const W = (mmsi: string, startH: number, lastH: number, open: boolean, de?: string): AnchorWait =>
    ({ mmsi, portId: "port_lb", areaId: SQ.id, name: `V${mmsi}`, destination: de, firstT: ts(startH), lastT: ts(lastH), fixes: 5, open });
  const stats = aggregateWaits([
    W("1", 10, 0.2, true, "LONG BEACH"),
    W("2", 30, 0.5, true),
    W("3", 50, 0.1, true, "  "),
    W("4", 40, 3, true),          // open but last fix 3 h old -> not live
    W("5", 20, 15, false),        // completed, 5 h
  ], IDX, NOW);
  const lb = stats.find((s) => s.id === "port_lb")!;
  assert.equal(lb.waiting_now, 3);
  assert.equal(lb.avg_wait_h, 30);           // (10 + 30 + 50) / 3
  assert.equal(lb.longest_wait_h, 50);
  assert.equal(lb.longest!.mmsi, "3");
  assert.equal(lb.longest!.destination, DESTINATION_NOT_REPORTED);
  assert.equal(lb.vessels.find((v) => v.mmsi === "1")!.destination, "LONG BEACH");
  assert.equal(lb.vessels[0].area, "Test Anchorage F");
  assert.equal(lb.completed_waits, 2);       // #4 (37 h) and #5 (5 h)
  assert.equal(lb.method, "documented");
  const sav = stats.find((s) => s.id === "port_savannah")!;
  assert.equal(sav.method, "radius");
  assert.equal(sav.waiting_now, 0);
  assert.equal(sav.avg_wait_h, null, "no ships -> no average, not zero");
});

test("window edge: a wait that began before the window is flagged", () => {
  const stats = aggregateWaits([{ mmsi: "9", portId: "port_lb", areaId: null, firstT: ts(168) + 60, lastT: ts(0.1), fixes: 99, open: true }], IDX, NOW);
  assert.equal(stats[0].window_edge_count, 1);
});

test("daily series: live samples average per day; completed waits recomputed per whole day, idempotent; nulls not zeros", () => {
  const waits: AnchorWait[] = [
    { mmsi: "1", portId: "port_lb", areaId: null, firstT: ts(10), lastT: ts(0.2), fixes: 9, open: true },
    { mmsi: "2", portId: "port_lb", areaId: null, firstT: ts(60), lastT: ts(50), fixes: 9, open: false },
  ];
  const stats = aggregateWaits(waits, IDX, NOW);
  let s = updateSeries({}, stats, waits, NOW);
  s = updateSeries(s, stats, waits, NOW);                    // second refresh, same data
  const today = "2026-12-16";
  assert.equal(s.port_lb[today].samples, 2);
  assert.equal(s.port_lb[today].waiting_sum, 2);
  const endDay = new Date(ts(50) * 1000).toISOString().slice(0, 10);
  assert.equal(s.port_lb[endDay].completed, 1, "recompute does not double count");
  assert.equal(s.port_lb[endDay].completed_median_h, 10);
  const pts = seriesForPort(s, "port_lb", NOW, 30);
  assert.equal(pts.length, 30);
  assert.equal(pts[29].day, today);
  assert.equal(pts[29].waiting_avg, 1);
  assert.equal(pts[0].waiting_avg, null);
});

// ── fold over a real archive layout: full == incremental (cold and warm) ──

type Line = Record<string, unknown> & { t: number };
const hourFile = (tSec: number) => { const d = new Date(tSec * 1000).toISOString(); return `${d.slice(0, 10)}-${d.slice(11, 13)}.jsonl`; };
function writeArchive(base: string, pts: Line[]): void {
  const dir = path.join(base, "vessels");
  fs.mkdirSync(dir, { recursive: true });
  const by = new Map<string, string[]>();
  for (const p of pts) { const f = hourFile(p.t); if (!by.has(f)) by.set(f, []); by.get(f)!.push(JSON.stringify(p)); }
  for (const [f, lines] of by) fs.writeFileSync(path.join(dir, f), lines.join("\n") + "\n");
}
function fixture(): Line[] {
  const L: Line[] = [];
  // A: waits 40 h -> now, 20-min fixes, swing in the middle, destination late
  for (let h = 40; h >= 0.2; h -= 1 / 3) L.push({ t: ts(h), i: "A", c: "ALPHA", la: IN.la, lo: IN.lo, v: h > 20 && h < 21 ? 0.8 : 0.1, de: h < 5 ? "USLAX" : undefined });
  // B: waits 30 h -> 12 h ago then leaves at speed (completed)
  for (let h = 30; h >= 12; h -= 0.5) L.push({ t: ts(h), i: "B", la: IN.la + 0.005, lo: IN.lo, v: 0.2 });
  for (let h = 11.5; h >= 9; h -= 0.5) L.push({ t: ts(h), i: "B", la: OUT.la, lo: OUT.lo, v: 12 });
  // C: status-1 fixes without SOG, 6 h -> now
  for (let h = 6; h >= 0.1; h -= 0.25) L.push({ t: ts(h), i: "C", la: IN.la - 0.005, lo: IN.lo, ns: 1 });
  // D: transit through the anchorage, never waiting
  for (let h = 8; h >= 7; h -= 0.1) L.push({ t: ts(h), i: "D", la: IN.la, lo: IN.lo, v: 9 });
  // E: a coverage gap of 8 h splits its wait
  for (let h = 50; h >= 45; h -= 0.5) L.push({ t: ts(h), i: "E", la: IN.la, lo: IN.lo + 0.005, v: 0 });
  for (let h = 37; h >= 0.3; h -= 0.5) L.push({ t: ts(h), i: "E", la: IN.la, lo: IN.lo + 0.005, v: 0 });
  // F: Savannah radius-rule waiter
  for (let h = 4; h >= 0.2; h -= 0.2) L.push({ t: ts(h), i: "F", la: SAV.lat + 0.108, lo: SAV.lon, v: 0.1 });
  return L;
}

async function withMode<T>(mode: string, fn: () => Promise<T>): Promise<T> {
  const prev = process.env[ANCHORAGE_FOLD_ENV];
  process.env[ANCHORAGE_FOLD_ENV] = mode;
  try { return await fn(); } finally {
    if (prev === undefined) delete process.env[ANCHORAGE_FOLD_ENV]; else process.env[ANCHORAGE_FOLD_ENV] = prev;
  }
}
const canon = (w: AnchorWait[]) => [...w].sort((a, b) => a.mmsi.localeCompare(b.mmsi) || a.firstT - b.firstT);

test("fold: full and incremental (cold + warm cache) give identical waits; expected per-vessel outcome", async () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "anch-"));
  writeArchive(base, fixture());
  _resetAnchorageFoldForTests();
  const full = canon(await withMode("full", () => foldAnchorWaitsAsync(IDX, 168, base, NOW)));
  const cold = canon(await withMode("incremental", () => foldAnchorWaitsAsync(IDX, 168, base, NOW)));
  const warm = canon(await withMode("incremental", () => foldAnchorWaitsAsync(IDX, 168, base, NOW)));
  assert.deepEqual(cold, full);
  assert.deepEqual(warm, full);
  const by = (m: string) => full.filter((w) => w.mmsi === m);
  assert.equal(by("A").length, 1);
  assert.equal(by("A")[0].open, true);
  assert.equal(by("A")[0].destination, "USLAX");
  assert.equal(by("B").length, 1);
  assert.equal(by("B")[0].open, false);
  assert.equal(by("C").length, 1, "nav status 1 without SOG counts");
  assert.equal(by("D").length, 0);
  assert.equal(by("E").length, 2);
  assert.equal(by("F")[0].portId, "port_savannah");

  const stateDir = fs.mkdtempSync(path.join(os.tmpdir(), "anch-state-"));
  const payload = await withMode("incremental", () => computeAnchoragePayload(IDX, { baseDir: base, nowMs: NOW, stateDir }));
  const lb = payload.ports.find((p) => p.id === "port_lb")!;
  assert.equal(lb.waiting_now, 3);                       // A, C, E
  assert.equal(lb.longest!.mmsi, "A");
  assert.equal(lb.series.length, 30);
  assert.equal(payload.kind, "raw");
  assert.ok(fs.existsSync(path.join(stateDir, "voltrade_port_anchorage_daily.json")));
  fs.rmSync(base, { recursive: true, force: true });
  fs.rmSync(stateDir, { recursive: true, force: true });
});

test("committed NOAA anchorage file: every area belongs to a port-dwell port and is a closed polygon", () => {
  const areas = loadAnchorageAreas();
  assert.ok(areas.length > 20);
  const ports = new Set(["port_la", "port_lb", "port_nynj", "port_savannah", "port_houston", "port_oakland", "port_seattle", "port_charleston", "port_norfolk"]);
  for (const a of areas) {
    assert.ok(ports.has(a.port_id), a.id);
    const polys = a.geometry.type === "Polygon" ? [a.geometry.coordinates] : a.geometry.coordinates;
    for (const p of polys) { const r = p[0]; assert.deepEqual(r[0], r[r.length - 1], `${a.id} ring closed`); }
  }
  assert.equal(anchorageAreasGeojson(areas).features.length, areas.length);
  assert.equal(ANCHOR_RULE.windowHours, 168);
});

test("archive + feeds carry AIS navigational status: only codes 0-14 are archived as `ns`", async () => {
  const { archiveVessels, navStatusOrUndefined } = await import("./datacoreArchive");
  const { mapDigitrafficAis } = await import("./aisFeed");
  assert.equal(navStatusOrUndefined(1), 1);
  assert.equal(navStatusOrUndefined(0), 0);
  assert.equal(navStatusOrUndefined(15), undefined, "15 = not defined");
  assert.equal(navStatusOrUndefined(null), undefined);
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "anch-arch-"));
  const n = archiveVessels([
    { mmsi: "111", lat: 1, lon: 1, sog: 0.1, cog: null, nav_status: 1 },
    { mmsi: "222", lat: 2, lon: 2, sog: 0.1, cog: null, nav_status: 15 },
  ], [], base, NOW);
  assert.equal(n, 2);
  const dir = path.join(base, "vessels");
  const lines = fs.readdirSync(dir).flatMap((f) => fs.readFileSync(path.join(dir, f), "utf8").trim().split("\n")).map((l) => JSON.parse(l));
  assert.equal(lines.find((l) => l.i === "111").ns, 1);
  assert.equal("ns" in lines.find((l) => l.i === "222"), false);
  const fixes = mapDigitrafficAis({ features: [
    { mmsi: 1, geometry: { coordinates: [20, 60] }, properties: { sog: 0, navStat: 1, timestampExternal: NOW } },
    { mmsi: 2, geometry: { coordinates: [20, 60] }, properties: { sog: 0, navStat: 15, timestampExternal: NOW } },
  ] }, [], NOW / 1000);
  assert.equal(fixes[0].navStatus, 1);
  assert.equal(fixes[1].navStatus, null);
  fs.rmSync(base, { recursive: true, force: true });
});
