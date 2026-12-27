import test from "node:test";
import assert from "node:assert/strict";
import {
  monitorFeatures, monitorColorExpression, monitorLayerDef, addMonitorLayer, removeMonitorLayer, monitorDetail,
  monitorStatusNote, sparkline, trendLine, readingAgeWords, hourWindow, AIR_MONITORS_MAX_FEATURES,
  AIR_MONITOR_ICON, AIR_MONITOR_ICON_NONE, NO_READING_COLOR, type MonitorRow, type MonitorDoc,
} from "./airMonitors.ts";
import { epaAqiCategory, EPA_AQI_CATEGORIES, airNowUnitSymbol } from "./aqIndex.ts";

// Lindon, Utah: a row as /api/data/air-monitors served it from the live 2026-12-16 07 UTC file
const LINDON: MonitorRow = {
  id: "490494001", name: "Lindon", lat: 40.3414, lon: -111.7136, elev_m: 1342.6, country: "US",
  agency: "Utah Department of Environmental Quality", measures: { o3: true, pm25: true, pm10: true, no2: true },
  o3_aqi: 31, pm25_aqi: 4, pm10_aqi: 5, no2_aqi: 5, pm25: 0.9, pm25_unit: "UG/M3", o3: 33, o3_unit: "PPB",
  no2: 5.7, no2_unit: "PPB", co: 0.1, co_unit: "PPM", so2: null, so2_unit: null, pm10: 5, pm10_unit: "UG/M3",
  t: "2026-12-16T07:00:00.000Z", aqi: 31, dominant: "OZONE",
};
const SILENT: MonitorRow = { ...LINDON, id: "000020401", name: "SOUTHAMPTON", t: null, aqi: null, dominant: null, o3_aqi: null, pm25_aqi: null, pm10_aqi: null, no2_aqi: null, pm25: null, o3: null, no2: null, co: null, pm10: null };
const NOW = Date.UTC(2026, 11, 16, 8, 40);

test("EPA AQI categories: TAD breakpoints and colours; missing is no category, not Good", () => {
  assert.equal(EPA_AQI_CATEGORIES.length, 6);
  assert.equal(epaAqiCategory(0)!.name, "Good");
  assert.equal(epaAqiCategory(50)!.name, "Good");
  assert.equal(epaAqiCategory(51)!.name, "Moderate");
  assert.equal(epaAqiCategory(101)!.color, "#ff7e00");
  assert.equal(epaAqiCategory(200)!.name, "Unhealthy");
  assert.equal(epaAqiCategory(301)!.name, "Hazardous");
  assert.equal(epaAqiCategory(612)!.name, "Hazardous");
  assert.equal(epaAqiCategory(null), null);
  assert.equal(epaAqiCategory(-1), null);
  assert.equal(airNowUnitSymbol("UG/M3"), "µg/m³");
  assert.equal(airNowUnitSymbol("PPB"), "ppb");
  assert.equal(airNowUnitSymbol("XYZ"), "XYZ");
});

test("features: no current reading is a = -1 (grey, hollow), bad positions dropped, capped", () => {
  const fc = monitorFeatures({ monitors: [LINDON, SILENT, { ...LINDON, lat: 95 }] });
  assert.equal(fc.features.length, 2);
  const props = fc.features.map((f) => (f as { properties: unknown }).properties);
  assert.deepEqual(props, [{ i: 0, a: 31 }, { i: 1, a: -1 }]);
  const many = Array.from({ length: AIR_MONITORS_MAX_FEATURES + 50 }, () => LINDON);
  assert.equal(monitorFeatures({ monitors: many }).features.length, AIR_MONITORS_MAX_FEATURES);
});

test("colour expression: grey below 0, then each EPA colour at its category floor", () => {
  const e = monitorColorExpression() as any[];
  assert.equal(e[0], "step");
  assert.equal(e[2], NO_READING_COLOR);
  assert.equal(e[3], 0);
  assert.equal(e[4], "#00e400");
  assert.deepEqual(e.slice(5), [50.5, "#ffff00", 100.5, "#ff7e00", 150.5, "#ff0000", 200.5, "#8f3f97", 300.5, "#7e0023"]);
  const def = monitorLayerDef() as any;
  assert.deepEqual(def.layout["icon-image"], ["case", ["<", ["get", "a"], 0], AIR_MONITOR_ICON_NONE, AIR_MONITOR_ICON]);
});

test("add then remove leaves no layer or source (Law IV teardown)", () => {
  const sources = new Map<string, any>(); const layers = new Map<string, any>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: object) => { sources.set(id, { ...s, data: (s as { data?: unknown }).data, setData(d: unknown) { this.data = d; } }); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addMonitorLayer(map, { monitors: [LINDON] });
  addMonitorLayer(map, { monitors: [LINDON, SILENT] }); // refresh updates data, no duplicate layer
  assert.equal(layers.size, 1);
  assert.equal(sources.get("air-monitors").data.features.length, 2);
  assert.equal(removeMonitorLayer(map), true);
  assert.equal(layers.size + sources.size, 0);
});

test("card: readings as received with units, measured hour + age, operator, elevation via units.ts, preliminary", () => {
  const c = monitorDetail(LINDON, undefined, NOW, "imperial", { mode: "zulu" })!;
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(c.title, "Lindon");
  assert.match(f["Air Quality Index"], /^31, Good; highest pollutant Ozone$/);
  assert.equal(f["PM2.5"], "AQI 4 (Good) · 0.9 µg/m³");
  assert.equal(f["Ozone"], "AQI 31 (Good) · 33 ppb");
  assert.equal(f["Carbon monoxide"], "0.1 ppm");
  assert.equal(f["Sulfur dioxide"], undefined, "a pollutant the station did not report is left out, not shown as 0");
  assert.equal(f["Measured"], "2026-12-16 07:00Z to 08:00Z (40 min old)");
  assert.equal(f["Trend"], "loading…");
  assert.equal(f["Monitor operator (reporting agency)"], "Utah Department of Environmental Quality");
  assert.match(f["Elevation"], /ft/);
  assert.match(monitorDetail(LINDON, [], NOW, "metric")!.facts.find((x) => x.label === "Elevation")!.value, /1,?343 m/);
  assert.match(c.body, /Preliminary data/);
  assert.equal(c.sourceTag, "EPA AIRNOW · PRELIMINARY");
});

test("card: a station with no current reading says so, never zero or Good", () => {
  const c = monitorDetail(SILENT, [], NOW)!;
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.match(f["Current reading"], /^none/);
  assert.equal(f["Air Quality Index"], undefined);
  assert.match(c.subtitle, /no current reading/);
  assert.ok(!/Good/.test(c.subtitle));
  assert.deepEqual(c.stats, [{ label: "Data", value: "none" }]);
});

test("trend: sparkline gaps for missing hours, first -> last with min/max", () => {
  assert.equal(sparkline([1, null, 8]), "▁·█");
  assert.equal(sparkline([5, 5]), "▄▄");
  const pts = [
    { t: "2026-12-16T04:00:00Z", aqi: 21, pm25_aqi: 18, o3_aqi: 21, pm10_aqi: null, pm25: 3, o3: 23 },
    { t: "2026-12-16T05:00:00Z", aqi: null, pm25_aqi: null, o3_aqi: null, pm10_aqi: null, pm25: null, o3: null },
    { t: "2026-12-16T06:00:00Z", aqi: 57, pm25_aqi: 57, o3_aqi: 19, pm10_aqi: null, pm25: 14, o3: 20 },
  ];
  assert.equal(trendLine(pts, "aqi"), "▁·█  21 → 57 (min 21, max 57) over 3 h");
  assert.equal(trendLine(pts.slice(0, 1)), null);
  const c = monitorDetail(LINDON, pts, NOW)!;
  assert.match(c.facts.find((x) => x.label.startsWith("AQI trend"))!.value, /^▁·█  21 → 57/);
  assert.equal(c.facts.find((x) => x.label === "PM2.5 trend")!.value, "▁·█  3 → 14 µg/m³ (min 3, max 14) over 3 h");
  assert.deepEqual(c.stats, [{ label: "AQI", value: "31 Good" }, { label: "Main", value: "Ozone" }, { label: "Data", value: "40m old" }]);
});

test("age is measured from the END of the hour; window label", () => {
  assert.equal(readingAgeWords("2026-12-16T07:00:00Z", Date.UTC(2026, 11, 16, 8, 0, 20)), "just now");
  assert.equal(readingAgeWords("2026-12-16T03:00:00Z", NOW), "5 h old");
  assert.equal(readingAgeWords(null, NOW), null);
  assert.equal(hourWindow("2026-12-16T23:00:00Z", { mode: "zulu" }), "2026-12-16 23:00Z to 00:00Z");
});

test("status note: counts, hour, age, failure and OpenAQ state", () => {
  const doc: MonitorDoc = { time: "2026-12-16T07:00:00.000Z", monitors: [LINDON, SILENT], status: { newest: null, fetched_at: null, consecutive_failures: 2, last_error: "x" }, openaq: { status: "awaiting_key", env: "OPENAQ_API_KEY", note: "" } };
  const s = monitorStatusNote(doc, NOW, { mode: "zulu" });
  assert.match(s, /^1 with a current AQI, 1 with no current reading\. AirNow hour 2026-12-16 07:00Z to 08:00Z \(40 min old\)\. Preliminary data\./);
  assert.match(s, /Last 2 poll\(s\) failed/);
  assert.match(s, /OPENAQ_API_KEY/);
});
