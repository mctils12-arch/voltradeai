import { test } from "node:test";
import assert from "node:assert/strict";
import {
  decodeNational, layerFilter, lodFilter, lodLimitAt, flowColorExpr, flowLegend, trendOf, gaugeStats, floodLines,
  fmtFlowCfs, fmtStageFt, siteTypeLabel, maxFeatures, vramBudget, dispose, bindDisposeMap,
  FLOW_CLASSES, STAGE_ONLY_COLOR, type NationalRow,
} from "./riverGauges.ts";
import { verifyLayerContract } from "../render/layerContract.ts";
import { fmtCubicMetersPerSec } from "./units.ts";

// Live rows (2026-12-16): St. Louis (corridor, both params) + a stage-only creek.
const STL: NationalRow = ["07010000", "Mississippi River at St. Louis, MO", -90.17978, 38.629, 171000, 1797409800, 7.17, 1797409800, 1, 1, "ST"];
const CREEK: NationalRow = ["04163400", "PLUM BROOK AT UTICA, MI", -83.0713, 42.6014, null, null, 2.34, 1797410700, 1, 0, "ST"];

test("module satisfies the Law IV layer contract", () => {
  assert.deepEqual(verifyLayerContract("riverGauges", { maxFeatures, vramBudget, dispose }), []);
});

test("dispose removes the layer then the source and is idempotent", () => {
  const removed: string[] = [];
  const have = new Set(["rivergauges-sym", "rivergauges"]);
  bindDisposeMap({
    getLayer: (id) => have.has(id) || undefined, removeLayer: (id) => { removed.push(id); have.delete(id); },
    getSource: (id) => have.has(id) || undefined, removeSource: (id) => { removed.push(id); have.delete(id); },
  });
  dispose(); dispose();
  assert.deepEqual(removed, ["rivergauges-sym", "rivergauges"]);
  bindDisposeMap(null);
});

test("decodeNational keeps absent readings absent and sorts the corridor first", () => {
  const { fc, total, dropped } = decodeNational([CREEK, STL]);
  assert.equal(total, 2); assert.equal(dropped, 0);
  const creek = fc.features.find((f) => f.properties.site === "04163400")!;
  assert.equal("flow" in creek.properties, false, "no invented discharge");
  assert.equal(creek.properties.stage, 2.34);
  const stl = fc.features.find((f) => f.properties.site === "07010000")!;
  assert.ok(stl.properties.sk < creek.properties.sk, "lower sort-key places first");
  assert.deepEqual(stl.geometry.coordinates, [-90.17978, 38.629]);
});

test("layer filter: zoom LOD always, plus the 14-gauge barge corridor when asked", () => {
  assert.deepEqual(layerFilter(false), lodFilter());
  assert.deepEqual(layerFilter(true), ["all", lodFilter(), ["==", ["get", "corridor"], 1]]);
  assert.deepEqual(lodFilter(), ["<", ["coalesce", ["get", "rk"], 0], ["step", ["zoom"], 700, 4, 1500, 5, 3000, 6, 6000, 7, 1e9]]);
  assert.equal(lodLimitAt(3.2), 700);
  assert.equal(lodLimitAt(5.5), 3000);
  assert.equal(lodLimitAt(9), Infinity);
});

test("rank puts the corridor first, then larger discharge — so the LOD never hides a corridor gauge", () => {
  const big: NationalRow = ["01", "big", -90, 30, 500000, 1, null, null, 1, 0, "ST"];
  const { fc } = decodeNational([CREEK, big, STL]);
  const rk = Object.fromEntries(fc.features.map((f) => [f.properties.site, f.properties.rk]));
  assert.deepEqual([rk["07010000"], rk["01"], rk["04163400"]], [0, 1, 2]);
});

test("colour ramp: step over discharge with a distinct stage-only colour, legend in both unit systems", () => {
  const e = flowColorExpr();
  assert.equal(e[0], "step");
  assert.equal(e[2], STAGE_ONLY_COLOR);
  assert.equal(e.length, 3 + FLOW_CLASSES.length * 2);
  const imp = flowLegend("imperial"), met = flowLegend("metric");
  assert.equal(imp.length, FLOW_CLASSES.length + 1);
  assert.match(imp[0].label, /ft³\/s/);
  assert.match(met[0].label, /m³\/s/);
  assert.ok(!/ft/.test(met.map((r) => r.label).join(" ")));
});

test("units: discharge and gage height render through units.ts", () => {
  assert.equal(fmtFlowCfs(171000, "imperial"), "171,000 ft³/s");
  assert.equal(fmtFlowCfs(171000, "metric"), "4,842 m³/s");
  assert.equal(fmtStageFt(7.17, "imperial"), "7.17 ft");
  assert.equal(fmtStageFt(7.17, "metric"), "2.19 m");
  assert.equal(fmtFlowCfs(null, "metric"), "not published");
  assert.equal(fmtCubicMetersPerSec(null), "no data");
});

test("trendOf: 24 h change, direction, range and a 24-bar sparkline", () => {
  const t0 = 1797150600;
  const s: Array<[number, number]> = [];
  for (let h = 0; h <= 72; h++) s.push([t0 + h * 3600, 100 + h]); // steadily rising
  const tr = trendOf(s)!;
  assert.equal(tr.d24, 24);
  assert.equal(tr.d72, 72);
  assert.equal(tr.dir, "rising");
  assert.equal(tr.spark.length, 24);
  assert.equal(tr.hours, 72);
  const flat = trendOf([[t0, 5], [t0 + 3600, 5]])!;
  assert.equal(flat.dir, "steady");
  assert.equal(trendOf([[t0, 5]]), null);
});

test("card stats state age from the reading's own time", () => {
  const stats = gaugeStats(decodeNational([STL]).fc.features[0].properties, (1797409800 + 1800) * 1000, "imperial");
  assert.deepEqual(stats.map((k) => k.value), ["171,000", "7.17", "30 min ago"]);
  assert.deepEqual(stats.map((k) => k.label), ["Flow ft³/s", "Gage ht ft", "Age"]);
  const none = gaugeStats({ site: "x", name: null, prov: 1, corridor: 0, st: null, sk: 0 }, 0, "metric");
  assert.deepEqual(none.map((k) => k.value), ["not published", "not published", "unknown"]);
});

test("flood lines: NWS categories when linked, an honest none otherwise", () => {
  assert.match(floodLines(null), /NWS publishes none/);
  const f = floodLines({
    lid: "EADM7", name: "Mississippi River at St. Louis", stage_units: "ft",
    categories: { action: 28, minor: 30, moderate: 35, major: 40 },
    observed: { stage: 7.17, unit: "ft", category: "no_flooding", t: "2026-12-16T08:30:00Z" },
  }, "imperial");
  assert.match(f, /EADM7/);
  assert.match(f, /minor 30\.0 ft/);
  assert.match(f, /below flood stage/);
  assert.equal(siteTypeLabel("LK"), "Lake / reservoir");
  assert.equal(siteTypeLabel(null), "site type not published");
});
