import test from "node:test";
import assert from "node:assert/strict";
import {
  localToIso, parseStations, parseData, newestWithin, dataUrl, refreshSnotel, stationRows, stationTrend,
  snotelStatus, _resetSnotelForTests,
} from "./snotelStations";

// Shapes copied from the live AWDB responses of 2026-12-16 (Alta Lakes, CO; Cayuse Pass, WA).
const STATIONS = [
  { stationTriplet: "1344:CO:SNTL", stationId: "1344", stateCode: "CO", networkCode: "SNTL", name: "Alta Lakes", countyName: "San Miguel", elevation: 11290.0, latitude: 37.88929, longitude: -107.84484, dataTimeZone: -8.0, operator: "NRCS", beginDate: "2025-09-25 10:00" },
  { stationTriplet: "1085:WA:SNTL", stationId: "1085", stateCode: "WA", networkCode: "SNTL", name: "Cayuse Pass", countyName: "Pierce", elevation: 5260.0, latitude: 46.86956, longitude: -121.53434, dataTimeZone: -8.0, operator: "NRCS", beginDate: "2006-10-01 00:00" },
  { stationTriplet: "bad", latitude: 1, longitude: 1 },
];
const el = (code: string, unit: string, values: Array<{ date: string; value: number | null }>) => ({ stationElement: { elementCode: code, storedUnitCode: unit, durationName: "HOURLY" }, values });
const HOURLY_CO = [{ stationTriplet: "1344:CO:SNTL", data: [
  el("SNWD", "in", [{ date: "2026-12-15 22:00", value: 31 }, { date: "2026-12-16 00:00", value: 32 }]),
  el("TOBS", "degF", [{ date: "2026-12-16 00:00", value: 10.9 }]),
  el("WTEQ", "in", [{ date: "2026-12-16 00:00", value: 7.6 }]),
] }];
const HOURLY_WA = [{ stationTriplet: "1085:WA:SNTL", data: [
  el("SNWD", "in", [{ date: "2026-12-16 00:00", value: null }]),          // sensor silent: no reading, not zero
  el("WTEQ", "in", [{ date: "2026-12-16 00:00", value: 6.2 }]),
] }];
const DAILY_CO = [{ stationTriplet: "1344:CO:SNTL", data: [
  el("SNWD", "in", [{ date: "2026-12-14", value: 32 }, { date: "2026-12-15", value: 0 }]),
  el("WTEQ", "in", [{ date: "2026-12-14", value: 7.5 }, { date: "2026-12-15", value: 7.6 }]),
  el("TOBS", "degF", [{ date: "2026-12-14", value: 3.7 }]),
] }];
const NOW = Date.UTC(2026, 11, 16, 9, 10);

test("station-local standard time → UTC (SNOTEL publishes PST, dataTimeZone -8)", () => {
  assert.equal(localToIso("2026-12-16 00:00", -8), "2026-12-16T08:00:00.000Z");
  assert.equal(localToIso("2026-12-15", -7), "2026-12-15T07:00:00.000Z");
  assert.equal(localToIso("garbage", -8), null);
});

test("stations: bad triplets dropped; elevation kept in feet as published", () => {
  const s = parseStations(STATIONS);
  assert.equal(s.length, 2);
  assert.deepEqual({ id: s[0].id, state: s[0].state, elev: s[0].elev_ft, tz: s[0].tz, county: s[0].county }, { id: "1344", state: "CO", elev: 11290, tz: -8, county: "San Miguel" });
});

test("data: null values are dropped, never zero-filled; a published 0 stays", () => {
  const h = parseData(HOURLY_WA).get("1085:WA:SNTL")!;
  assert.deepEqual(h.SNWD, []);
  const d = parseData(DAILY_CO).get("1344:CO:SNTL")!;
  assert.equal(d.SNWD![1].value, 0);
});

test("newest within the window, nothing older or from the future", () => {
  const vals = [{ date: "2026-12-15 00:00", value: 1 }, { date: "2026-12-16 00:00", value: 2 }, { date: "2026-12-17 06:00", value: 3 }];
  assert.deepEqual(newestWithin(vals, -8, NOW), { t: "2026-12-16T08:00:00.000Z", v: 2 });
  assert.equal(newestWithin([{ date: "2026-12-14 00:00", value: 9 }], -8, NOW), null);
});

test("URLs: one state per request (AWDB's 1,000 station-element cap)", () => {
  assert.equal(dataUrl("UT", "DAILY", NOW), "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/data?stationTriplets=*:UT:SNTL&elements=SNWD,WTEQ,TOBS&duration=DAILY&beginDate=2026-11-16&endDate=2026-12-16");
  assert.match(dataUrl("UT", "HOURLY", NOW), /duration=HOURLY&beginDate=2026-12-14%2000:00&endDate=2026-12-17%2000:00$/);
});

function fakeFetch(calls: string[], failState?: string) {
  return async (url: string) => {
    calls.push(url);
    const body = url.includes("/stations?") ? STATIONS
      : failState && url.includes(`*:${failState}:SNTL`) ? null
      : url.includes("*:CO:SNTL") ? (url.includes("HOURLY") ? HOURLY_CO : DAILY_CO)
      : url.includes("*:WA:SNTL") ? (url.includes("HOURLY") ? HOURLY_WA : []) : [];
    return body == null ? { ok: false, status: 503, json: async () => ({}) } : { ok: true, status: 200, json: async () => body };
  };
}

test("poll: current readings, a silent sensor stays null, daily trend oldest first", async () => {
  _resetSnotelForTests();
  const calls: string[] = [];
  await refreshSnotel(fakeFetch(calls) as any, NOW, 0);
  assert.equal(calls.length, 1 + 2 * 2, "metadata + hourly and daily for each of 2 states");
  const rows = stationRows(NOW);
  const alta = rows.find((r) => r.id === "1344")!;
  assert.deepEqual(alta.snwd, { t: "2026-12-16T08:00:00.000Z", v: 32 });
  assert.deepEqual(alta.tobs, { t: "2026-12-16T08:00:00.000Z", v: 10.9 });
  const cayuse = rows.find((r) => r.id === "1085")!;
  assert.equal(cayuse.snwd, null, "no current snow depth reading is null, never 0");
  assert.equal(cayuse.wteq!.v, 6.2);
  assert.deepEqual(stationTrend("1344:CO:SNTL"), [
    { d: "2026-12-14", snwd: 32, wteq: 7.5, tobs: 3.7 },
    { d: "2026-12-15", snwd: 0, wteq: 7.6, tobs: null },
  ]);
  // the next poll inside 6 h reads hourly only
  calls.length = 0;
  await refreshSnotel(fakeFetch(calls) as any, NOW + 3_600_000, 0);
  assert.equal(calls.length, 2);
});

test("a failing state keeps its last values and is named; all failing counts as a failed poll", async () => {
  await refreshSnotel(fakeFetch([], "WA") as any, NOW + 2 * 3_600_000, 0);
  const st = snotelStatus();
  assert.equal(st.consecutive_failures, 0);
  assert.match(st.partial_failures.join(" "), /^WA hourly: HTTP 503/);
  assert.equal(stationRows(NOW).find((r) => r.id === "1085")!.wteq!.v, 6.2);
  await refreshSnotel((async () => ({ ok: false, status: 500, json: async () => ({}) })) as any, NOW + 3 * 3_600_000, 0);
  assert.equal(snotelStatus().consecutive_failures, 1);
  assert.match(snotelStatus().last_error || "", /every request failed/);
});
