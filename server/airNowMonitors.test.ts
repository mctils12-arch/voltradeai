import test from "node:test";
import assert from "node:assert/strict";
import {
  splitCsvLine, parseHourlyAqObs, overallAqi, validIso, hourKey, hourUrl,
  refreshAirNow, monitorRows, monitorTrend, airNowStatus, openAqState, _resetAirNowForTests, TREND_HOURS,
} from "./airNowMonitors";

// Header and rows copied from the live file HourlyAQObs_2026121606.dat (2026-12-16).
const HEAD = `"AQSID","SiteName","Status","EPARegion","Latitude","Longitude","Elevation","GMTOffset","CountryCode","StateName","ValidDate","ValidTime","DataSource","ReportingArea_PipeDelimited","OZONE_AQI","PM10_AQI","PM25_AQI","NO2_AQI","OZONE_Measured","PM10_Measured","PM25_Measured","NO2_Measured","PM25","PM25_Unit","OZONE","OZONE_Unit","NO2","NO2_Unit","CO","CO_Unit","SO2","SO2_Unit","PM10","PM10_Unit"`;
const GOOSE = `"000010601","Goose Bay","Active","CA","53.3047","-60.3644","38.7","-4","CA","CC","12/16/2026","06:00","Canadian Air and Precipitation Monitoring Network","","23","","","","1","0","0","0","","","25.0","PPB","","","","","","","",""`;
const CHARLOTTETOWN = `"000020104","CHARLOTTETOWN","Active","CA","46.2406","-63.1306","19.8","-4","CA","CC","12/16/2026","06:00","Canada-Prince Edward Island1","","28","","2","0","1","0","1","1","0.1","UG/M3","29.0","PPB","0.4","PPB","","","0.0","PPB","",""`;
// a measuring station with no value this hour, a name with a comma, and an inactive one
const SILENT = `"000020401","SOUTHAMPTON, PEI","Active","CA","46.3864","-62.5828","15.3","-4","CA","CC","12/16/2026","06:00","Canada-Prince Edward Island1","","","","","","1","0","1","1","","","","","","","","","","","",""`;
const INACTIVE = `"586000000000","Islamabad-Old","Inactive","DSPK","33.7235","73.11822","","5","PK","","12/16/2026","06:00","U.S. Department of State Pakistan - Islamabad","","","","40","","0","0","1","0","","","","","","","","","","","",""`;
const NOWHERE = `"070000000000","N/A","Active","DSBK","0","0","","0","BK","","12/16/2026","06:00","x","","","","40","","0","0","1","0","","","","","","","","","","","",""`;
const FILE = [HEAD, GOOSE, CHARLOTTETOWN, SILENT, INACTIVE, NOWHERE].join("\r\n");

test("CSV split keeps quoted commas", () => {
  assert.deepEqual(splitCsvLine(`"a","b, c","",d`), ["a", "b, c", "", "d"]);
  assert.deepEqual(splitCsvLine(`"say ""hi"""`), [`say "hi"`]);
});

test("parse: active stations with a position, values exactly as received, empty = null (never 0)", () => {
  const p = parseHourlyAqObs(FILE);
  assert.equal(p.t, "2026-12-16T06:00:00Z");
  assert.deepEqual([...p.meta.keys()].sort(), ["000010601", "000020104", "000020401"]);
  const g = p.readings.get("000010601")!;
  assert.equal(g.o3_aqi, 23);
  assert.equal(g.o3, 25);
  assert.equal(g.o3_unit, "PPB");
  assert.equal(g.pm25_aqi, null);
  const c = p.readings.get("000020104")!;
  assert.equal(c.pm25, 0.1);
  assert.equal(c.so2, 0);           // a published 0.0 stays 0
  assert.equal(c.no2_aqi, 0);
  assert.equal(p.meta.get("000020401")!.name, "SOUTHAMPTON, PEI");
  assert.equal(p.readings.has("000020401"), false, "a silent station has no reading, not a zero one");
  assert.equal(p.meta.get("000010601")!.agency, "Canadian Air and Precipitation Monitoring Network");
  assert.equal(p.meta.get("000010601")!.elev_m, 38.7);
});

test("overall AQI is the highest pollutant AQI, with the pollutant named", () => {
  assert.deepEqual(overallAqi({ o3_aqi: 28, pm25_aqi: 2, pm10_aqi: null, no2_aqi: 0 }), { aqi: 28, dominant: "OZONE" });
  assert.deepEqual(overallAqi({ o3_aqi: 21, pm25_aqi: 57, pm10_aqi: 5, no2_aqi: null }), { aqi: 57, dominant: "PM2.5" });
  assert.deepEqual(overallAqi({ o3_aqi: null, pm25_aqi: null, pm10_aqi: null, no2_aqi: null }), { aqi: null, dominant: null });
});

test("time and URL helpers", () => {
  assert.equal(validIso("12/6/2026", "6:00"), "2026-12-06T06:00:00Z");
  assert.equal(validIso("", "06:00"), null);
  assert.equal(hourKey(Date.UTC(2026, 11, 16, 7, 41)), "2026121607");
  assert.equal(hourUrl("2026121607"), "https://files.airnowtech.org/airnow/2026/20261216/HourlyAQObs_2026121607.dat");
});

function fakeFetch(files: Record<string, string>, calls: string[]) {
  return async (url: string) => {
    calls.push(url);
    const hit = Object.entries(files).find(([k]) => url.endsWith(`HourlyAQObs_${k}.dat`));
    return hit
      ? { ok: true, status: 200, text: async () => hit[1] }
      : { ok: false, status: 404, text: async () => "<Error><Code>NoSuchKey</Code></Error>" };
  };
}
const at = (hh: string, body: string) => body.replace(/"06:00"/g, `"${hh}:00"`);

test("poll: newest published hour wins, missing hours are skipped, trend oldest first", async () => {
  _resetAirNowForTests();
  const calls: string[] = [];
  const now = Date.UTC(2026, 11, 16, 8, 50);
  // 07 not published yet; 06 and 05 are
  const files = { "2026121606": FILE, "2026121605": at("05", [HEAD, GOOSE.replace(`"23"`, `"19"`)].join("\n")) };
  await refreshAirNow(fakeFetch(files, calls) as any, now, 2);
  assert.ok(calls[0].endsWith("HourlyAQObs_2026121607.dat"));
  const st = airNowStatus();
  assert.equal(st.newest, "2026-12-16T06:00:00.000Z");
  assert.equal(st.consecutive_failures, 0);
  const rows = monitorRows();
  const goose = rows.find((r) => r.id === "000010601")!;
  assert.equal(goose.aqi, 23);
  assert.equal(goose.t, "2026-12-16T06:00:00.000Z");
  const silent = rows.find((r) => r.id === "000020401")!;
  assert.equal(silent.t, null, "no current reading is stated as such");
  assert.equal(silent.aqi, null);
  assert.deepEqual(monitorTrend("000010601").map((p) => p.aqi), [19, 23]);
});

test("poll failure is counted and reported, cache kept", async () => {
  const before = monitorRows().length;
  await refreshAirNow((async () => ({ ok: false, status: 500, text: async () => "" })) as any, Date.UTC(2026, 11, 16, 9, 50), 0);
  const st = airNowStatus();
  assert.equal(st.consecutive_failures, 1);
  assert.match(st.last_error || "", /HTTP 500/);
  assert.equal(monitorRows().length, before);
});

test("trend window is bounded to TREND_HOURS", async () => {
  _resetAirNowForTests();
  const files: Record<string, string> = {};
  for (let h = 0; h < 30; h++) {
    const ms = Date.UTC(2026, 11, 15, 0) + h * 3_600_000;
    files[hourKey(ms)] = [HEAD, GOOSE].join("\n");
  }
  await refreshAirNow(fakeFetch(files, []) as any, Date.UTC(2026, 11, 16, 6, 30), 0);
  for (let i = 0; i < 30; i++) await refreshAirNow(fakeFetch(files, []) as any, Date.UTC(2026, 11, 16, 6, 30), 1);
  assert.ok(airNowStatus().hours_held <= TREND_HOURS);
});

test("OpenAQ: honest key state, never a fake fetch", () => {
  assert.equal(openAqState({} as any).status, "awaiting_key");
  assert.equal(openAqState({ OPENAQ_API_KEY: "x" } as any).status, "not_wired");
});
