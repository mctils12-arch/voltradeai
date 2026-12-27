import test from "node:test";
import assert from "node:assert/strict";
import {
  snowFeatures, snowColorExpression, snowLayerDef, addSnowLayer, removeSnowLayer, snowDetail, snowStatusNote,
  depthClass, depthClassLabel, DEPTH_CLASSES, sparkline, trendLine, SNOW_MAX_FEATURES, SNOW_ICON, SNOW_ICON_NONE,
  NO_READING_COLOR, type SnowRow, type DailyPoint,
} from "./snotel.ts";
import { fmtCentimeters } from "./units.ts";

// Alta Lakes, CO as /api/data/snow-depth served it on 2026-12-16 (NRCS AWDB, native in / degF / ft)
const ALTA: SnowRow = {
  triplet: "1344:CO:SNTL", id: "1344", name: "Alta Lakes", state: "CO", county: "San Miguel", lat: 37.88929, lon: -107.84484,
  elev_ft: 11290, tz: -8, operator: "NRCS", since: "2025-09-25",
  snwd: { t: "2026-12-16T08:00:00.000Z", v: 32 }, wteq: { t: "2026-12-16T08:00:00.000Z", v: 7.6 }, tobs: { t: "2026-12-16T08:00:00.000Z", v: 10.9 },
};
const SILENT: SnowRow = { ...ALTA, triplet: "1085:WA:SNTL", id: "1085", name: "Cayuse Pass", snwd: null };
const BARE: SnowRow = { ...ALTA, triplet: "9:AZ:SNTL", id: "9", name: "Bare", snwd: { t: "2026-12-16T08:00:00.000Z", v: 0 } };
const NOW = Date.UTC(2026, 11, 16, 9, 10);

test("fmtCentimeters: cm in metric, inches in imperial", () => {
  assert.equal(fmtCentimeters(81.28, 0, "metric"), "81 cm");
  assert.equal(fmtCentimeters(81.28, 0, "imperial"), "32 in");
  assert.equal(fmtCentimeters(null, 0, "metric"), "no data");
});

test("depth classes: 0 is bare ground (a reading), missing is no class", () => {
  assert.equal(depthClass(0)!.key, "bare");
  assert.equal(depthClass(5)!.key, "d1");
  assert.equal(depthClass(6)!.key, "d2");
  assert.equal(depthClass(32)!.key, "d4");
  assert.equal(depthClass(120)!.key, "d6");
  assert.equal(depthClass(null), null);
  assert.equal(depthClassLabel(DEPTH_CLASSES[2], "imperial"), "Snow 6–12 in");
  assert.equal(depthClassLabel(DEPTH_CLASSES[2], "metric"), "Snow 15–30 cm");
  assert.equal(depthClassLabel(DEPTH_CLASSES[1], "imperial"), "Snow under 6 in");
  assert.equal(depthClassLabel(DEPTH_CLASSES[6], "metric"), "Snow 183 cm or more");
});

test("features: no reading s = -1 (hollow, grey), 0 stays 0; capped", () => {
  const fc = snowFeatures({ stations: [ALTA, SILENT, BARE, { ...ALTA, lat: NaN }] });
  assert.deepEqual(fc.features.map((f) => (f as { properties: unknown }).properties), [{ i: 0, s: 32 }, { i: 1, s: -1 }, { i: 2, s: 0 }]);
  assert.equal(snowFeatures({ stations: Array.from({ length: SNOW_MAX_FEATURES + 9 }, () => ALTA) }).features.length, SNOW_MAX_FEATURES);
  const e = snowColorExpression() as any[];
  assert.deepEqual(e.slice(0, 5), ["step", ["get", "s"], NO_READING_COLOR, 0, DEPTH_CLASSES[0].color]);
  assert.equal(e.length, 5 + 2 * (DEPTH_CLASSES.length - 1));
  assert.deepEqual((snowLayerDef() as any).layout["icon-image"], ["case", ["<", ["get", "s"], 0], SNOW_ICON_NONE, SNOW_ICON]);
});

test("add, refresh, remove (Law IV teardown)", () => {
  const sources = new Map<string, any>(); const layers = new Map<string, any>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: object) => { sources.set(id, { ...s, data: (s as { data?: unknown }).data, setData(d: unknown) { this.data = d; } }); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addSnowLayer(map, { stations: [ALTA] });
  addSnowLayer(map, { stations: [ALTA, SILENT] });
  assert.equal(layers.size, 1);
  assert.equal(sources.get("snow-depth").data.features.length, 2);
  assert.equal(removeSnowLayer(map), true);
  assert.equal(layers.size + sources.size, 0);
});

test("card: depth/SWE/temp with time + age, elevation and temperature through units.ts", () => {
  const imp = snowDetail(ALTA, undefined, NOW, "imperial", { mode: "zulu" })!;
  const f = Object.fromEntries(imp.facts.map((x) => [x.label, x.value]));
  assert.equal(f["Snow depth"], "32 in, 2026-12-16 08:00Z (70 min old)");
  assert.equal(f["Snow water equivalent"], "7.6 in, 2026-12-16 08:00Z (70 min old)");
  assert.equal(f["Air temperature (observed)"], "10.9 °F, 2026-12-16 08:00Z (70 min old)");
  assert.equal(f["Elevation"], "11290 ft");
  assert.equal(f["Trend"], "loading…");
  assert.equal(f["Location"], "San Miguel County, CO");
  assert.equal(imp.subtitle, "SNOTEL snow station · 32 in of snow");
  const met = Object.fromEntries(snowDetail(ALTA, [], NOW, "metric")!.facts.map((x) => [x.label, x.value]));
  assert.match(met["Snow depth"], /^81 cm,/);
  assert.match(met["Air temperature (observed)"], /^-11\.7 °C,/);
  assert.equal(met["Elevation"], "3441 m");
  assert.match(imp.body, /provisional/);
  assert.deepEqual(imp.stats.map((x) => x.value), ["32 in", "7.6 in", "10.9 °F", "1h old"]);
});

test("card: no current reading is said, never 0; bare ground is said as such", () => {
  const c = snowDetail(SILENT, [], NOW, "imperial")!;
  assert.match(c.facts.find((x) => x.label === "Snow depth")!.value, /^no current reading/);
  assert.match(c.subtitle, /no current depth reading/);
  assert.equal(c.stats[0].value, "none");
  assert.match(snowDetail(BARE, [], NOW, "imperial")!.facts[0].value, /^0 in \(bare ground at the sensor\)/);
  assert.match(snowDetail(BARE, [], NOW, "imperial")!.subtitle, /bare ground/);
});

test("trend: daily sparkline with gaps, values in the viewer's units", () => {
  const days: DailyPoint[] = [
    { d: "2026-12-13", snwd: 24, wteq: 6.0, tobs: 20 },
    { d: "2026-12-14", snwd: null, wteq: 7.5, tobs: 3.7 },
    { d: "2026-12-15", snwd: 32, wteq: 7.6, tobs: 10.9 },
  ];
  assert.equal(sparkline([24, null, 32]), "▁·█");
  assert.equal(trendLine(days, "snwd", (v) => fmtCentimeters(v * 2.54, 0, "imperial")), "▁·█  24 in → 32 in (min 24 in, max 32 in) over 3 d");
  const c = snowDetail(ALTA, days, NOW, "metric")!;
  assert.equal(c.facts.find((x) => x.label === "Snow depth, daily (oldest first)")!.value, "▁·█  61 cm → 81 cm (min 61 cm, max 81 cm) over 3 d");
  assert.ok(c.facts.find((x) => x.label === "Air temperature at midnight, daily"));
  assert.equal(trendLine([days[0]], "snwd", String), null);
});

test("status note: counts, newest reading, partial failures", () => {
  const s = snowStatusNote({ stations: [ALTA, SILENT, BARE], status: { hourly_at: null, daily_at: null, consecutive_failures: 0, last_error: null, partial_failures: ["WA hourly: HTTP 503"] } }, NOW, { mode: "zulu" });
  assert.equal(s, "2 stations with a current snow depth (1 bare ground), 1 with no current reading. Newest reading 2026-12-16 08:00Z (70 min old). NRCS provisional data. 1 state request(s) failed this hour; their previous values stand.");
});
