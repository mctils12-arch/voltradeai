import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "fs";
import os from "os";
import path from "path";
import {
  parseStations, parseWaterLevel, parsePredictions, predictedAt, coopsTime, datumOf, waterLevelUrl, predictionsUrl,
  sweepOne, tidesSnapshot, tideDetail, ensurePredictions, loadState, saveState, ymd,
  _resetTidesForTests, _setStationsForTests, STATIONS_URL, COOPS_APP, DETAIL_PER_MIN, type TideStation,
} from "./coopsTides";

// Shapes copied from live CO-OPS answers of 2026-12-16 (The Battery 8518750, Buffalo 9063020).
const STATIONS_JSON = { count: 3, stations: [
  { tidal: true, greatlakes: false, id: "8518750", name: "The Battery", lat: 40.7006, lng: -74.0142, state: "NY" },
  { tidal: false, greatlakes: true, id: "9063020", name: "Buffalo", lat: 42.8774, lng: -78.8905, state: "NY" },
  { tidal: true, greatlakes: false, id: "bad", name: "No position", lat: "", lng: "", state: "" },
] };
const WL = (vals: Array<[string, string]>) => ({ metadata: { id: "8518750", name: "The Battery", lat: "40.7006", lon: "-74.0142" },
  data: vals.map(([t, v]) => ({ t, v, s: "0.02", f: "0,0,0,0", q: "p" })) });
function predJson(begin: string, n: number, f: (i: number) => number) {
  const t0 = coopsTime(begin);
  return { predictions: Array.from({ length: n }, (_, i) => ({ t: new Date(t0 + i * 360_000).toISOString().slice(0, 16).replace("T", " "), v: f(i).toFixed(3) })) };
}

test("station list: keeps id, name, position, tidal / Great Lakes; drops a row without a position", () => {
  const s = parseStations(STATIONS_JSON);
  assert.equal(s.length, 2);
  assert.deepEqual(s[0], { id: "8518750", name: "The Battery", lat: 40.7006, lon: -74.0142, state: "NY", tidal: true, greatlakes: false });
  assert.equal(datumOf(s[0]), "MLLW"); assert.equal(datumOf(s[1]), "IGLD");
  assert.deepEqual(parseStations({ error: "x" }), []);
});

test("URLs name the application, GMT, metric, the datum; predictions always MLLW", () => {
  const u = waterLevelUrl("9063020", "IGLD", 48);
  for (const k of [`application=${COOPS_APP}`, "time_zone=gmt", "units=metric", "datum=IGLD", "range=48", "product=water_level"]) assert.ok(u.includes(k), k);
  assert.ok(predictionsUrl("8518750", "20261215", 96).includes("datum=MLLW&"));
  assert.equal(ymd(Date.parse("2026-12-16T09:00:00Z")), "20261216");
});

test("water level: GMT times, preliminary flag kept, blank values dropped (never 0)", () => {
  const p = parseWaterLevel(WL([["2026-12-16 08:24", "1.149"], ["2026-12-16 08:30", ""], ["2026-12-16 08:36", "1.074"]]));
  assert.equal(p.length, 2);
  assert.deepEqual(p[0], { t: Date.parse("2026-12-16T08:24:00Z"), v: 1.149, q: "p" });
  assert.deepEqual(parseWaterLevel({ error: { message: "No data was found" } }), []);
});

test("predictions: regular 6-minute series, interpolated; refused when irregular; null outside", () => {
  const p = parsePredictions(predJson("2026-12-16 00:00", 11, (i) => i / 10), 1)!;
  assert.equal(p.v.length, 11);
  assert.equal(predictedAt(p, Date.parse("2026-12-16T00:09:00Z")), 0.15);
  assert.equal(predictedAt(p, Date.parse("2026-12-15T23:00:00Z")), null);
  assert.equal(predictedAt(p, Date.parse("2026-12-16T02:00:00Z")), null);
  const bad = { predictions: [{ t: "2026-12-16 00:00", v: "0.1" }, { t: "2026-12-16 00:07", v: "0.2" }] };
  assert.equal(parsePredictions(bad, 1), null);
  assert.equal(parsePredictions({ error: { message: " Great Lakes stations don't have Predictions data." } }, 1), null);
});

function fakeFetch(routes: Array<[RegExp, unknown]>, calls: string[]) {
  return async (url: string) => {
    calls.push(url);
    const hit = routes.find(([re]) => re.test(url));
    return { ok: !!hit, status: hit ? 200 : 503, json: async () => (hit ? hit[1] : {}) };
  };
}

test("sweep: one station per step; residual = observed minus predicted; Great Lakes has no prediction call and no residual", async () => {
  _resetTidesForTests();
  const now = Date.parse("2026-12-16T09:00:00Z");
  const calls: string[] = [];
  const f = fakeFetch([
    [/stations\.json/, STATIONS_JSON],
    [/product=water_level.*station=8518750/, WL([["2026-12-16 08:48", "1.004"], ["2026-12-16 08:54", "0.979"]])],
    [/product=predictions.*station=8518750/, predJson("2026-12-15 00:00", 961, () => 0.5)],
    [/product=water_level.*station=9063020/, WL([["2026-12-16 08:54", "174.205"]])],
  ], calls);
  assert.equal(await sweepOne(f, now), "8518750");
  assert.ok(calls[0] === STATIONS_URL);
  assert.ok(calls.some((u) => /product=predictions.*begin_date=20261215&range=96/.test(u)), "one prediction fetch from yesterday 00Z");
  assert.equal(await sweepOne(f, now), "9063020");
  assert.ok(!calls.some((u) => /product=predictions.*9063020/.test(u)), "no prediction call for a Great Lakes station");
  const snap = tidesSnapshot();
  assert.equal(snap.read, 2);
  const by = Object.fromEntries(snap.rows.map((r) => [r[0], r]));
  assert.equal(by["8518750"][7], 0.979); assert.equal(by["8518750"][8], 0.5); assert.equal(by["8518750"][9], 0.479); assert.equal(by["8518750"][5], "MLLW");
  assert.equal(by["9063020"][9], null); assert.equal(by["9063020"][5], "IGLD"); assert.equal(by["9063020"][11], 1);
  // a failed read keeps the last good value and records the failure
  const fail = fakeFetch([], []);
  await sweepOne(fail, now + 60_000);
  assert.equal(tidesSnapshot().rows.find((r) => r[0] === "8518750")![7], 0.979);
});

test("predictions are fetched once a day, and a failed fetch is not retried every step", async () => {
  _resetTidesForTests();
  const s: TideStation = { id: "8518750", name: "The Battery", lat: 40.7, lon: -74, state: "NY", tidal: true, greatlakes: false };
  const now = Date.parse("2026-12-16T09:00:00Z");
  const calls: string[] = [];
  const f = fakeFetch([[/product=predictions/, predJson("2026-12-15 00:00", 961, () => 0.5)]], calls);
  await ensurePredictions(s, f, now); await ensurePredictions(s, f, now + 3600_000);
  assert.equal(calls.length, 1);
  const s2 = { ...s, id: "1234567" };
  const c2: string[] = [];
  const bad = fakeFetch([], c2);
  await ensurePredictions(s2, bad, now); await ensurePredictions(s2, bad, now + 600_000);
  assert.equal(c2.length, 1);
});

test("card detail: 48 h observed, predicted to +12 h, residual series; cached; capped per minute", async () => {
  _resetTidesForTests();
  const now = Date.parse("2026-12-16T09:00:00Z");
  _setStationsForTests(parseStations(STATIONS_JSON), now);
  const calls: string[] = [];
  const f = fakeFetch([
    [/product=water_level.*range=48/, WL([["2026-12-14 09:00", "0.700"], ["2026-12-16 08:54", "0.900"]])],
    [/product=predictions/, predJson("2026-12-15 00:00", 961, () => 0.6)],
  ], calls);
  const d = (await tideDetail("8518750", f, now))!;
  assert.equal(d.datum, "MLLW"); assert.equal(d.predictions, "available"); assert.equal(d.preliminary, true);
  assert.equal(d.obs.length, 2);
  assert.deepEqual(d.resid.map((r) => r[1]), [0.3], "a point before the prediction window gets no residual, not a guess");
  assert.ok(d.pred[d.pred.length - 1][0] >= now + 11 * 3600_000);
  await tideDetail("8518750", f, now + 60_000);
  assert.equal(calls.filter((u) => /range=48/.test(u)).length, 1, "cached for 10 min");
  const gl = (await tideDetail("9063020", f, now))!;
  assert.equal(gl.predictions, "none-great-lakes"); assert.equal(gl.resid.length, 0);
  assert.equal(await tideDetail("nope", f, now), null);
  _resetTidesForTests();
  const many = Array.from({ length: DETAIL_PER_MIN + 5 }, (_, i) => ({ id: `90000${String(i).padStart(2, "0")}`, name: "x", lat: 1, lon: 1, state: null, tidal: false, greatlakes: false }));
  _setStationsForTests(many, now);
  const c3: string[] = [];
  const f3 = fakeFetch([[/water_level/, WL([])]], c3);
  for (const s of many) await tideDetail(s.id, f3, now);
  assert.ok(c3.length <= DETAIL_PER_MIN, `capped (${c3.length})`);
});

test("state survives a restart (Law V)", async () => {
  _resetTidesForTests();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "tide-"));
  const now = Date.parse("2026-12-16T09:00:00Z");
  const f = fakeFetch([[/stations\.json/, STATIONS_JSON], [/product=water_level/, WL([["2026-12-16 08:54", "0.979"]])], [/product=predictions/, predJson("2026-12-15 00:00", 961, () => 0.5)]], []);
  await sweepOne(f, now);
  saveState(dir);
  _resetTidesForTests();
  assert.equal(loadState(dir), true);
  assert.equal(tidesSnapshot().read, 1);
  assert.equal(loadState(path.join(dir, "missing")), false);
});

test("a failing station list is retried after 30 min, not on every 6-s step", async () => {
  _resetTidesForTests();
  const now = Date.parse("2026-12-16T09:00:00Z");
  const calls: string[] = [];
  const bad = fakeFetch([], calls);
  for (let i = 0; i < 5; i++) await sweepOne(bad, now + i * 6_000);
  assert.equal(calls.length, 1);
  await sweepOne(bad, now + 31 * 60_000);
  assert.equal(calls.length, 2);
});
