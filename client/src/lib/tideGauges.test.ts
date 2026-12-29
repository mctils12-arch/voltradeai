import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  residClass, residColor, residLegendRows, tideFeatures, tideLayerDef, upsertTideLayer, removeTideLayer, tideStatusNote, tideCard,
  tracePath, yRange, RESID_BINS, RESID_NONE_COLOR, TIDE_ICON, TIDE_LAYER_ID, TIDE_SOURCE_ID, TIDE_MAX_FEATURES, type TideDetail,
  tideOpeningCard,
} from "./tideGauges.ts";
import { iconNames, twoToneIcon } from "./mapIcons.ts";

const here = path.dirname(fileURLToPath(import.meta.url));

test("residual classes: below / near / above predicted; none when there is no residual", () => {
  assert.equal(residClass(-0.5), "low2"); assert.equal(residClass(-0.2), "low1"); assert.equal(residClass(0), "near");
  assert.equal(residClass(0.1), "high1"); assert.equal(residClass(0.45), "high2"); assert.equal(residClass(1.2), "high3");
  assert.equal(residClass(null), "none"); assert.equal(residColor(null), RESID_NONE_COLOR);
  assert.equal(residColor(0.7), "#ef4444");
  assert.equal(new Set(RESID_BINS.map((b) => b.color)).size, RESID_BINS.length, "every class its own colour");
});

test("legend rows are worded in the viewer's units", () => {
  const imp = residLegendRows("imperial"), met = residLegendRows("metric");
  assert.equal(imp.length, 7);
  assert.match(imp[5].label, /More than 2\.0 ft above predicted \(surge\)/);
  assert.match(met[2].label, /Within 0\.1 m of predicted/);
});

test("the tide-gauge symbol is drawn in the shared icon registry", () => {
  assert.ok(iconNames().includes(TIDE_ICON));
});

const PAYLOAD = {
  count: 4, read: 3, sweep_started: Date.parse("2026-12-16T08:40:00Z"), sweep_period_s: 1812, error: null,
  fields: ["id", "name", "lat", "lon", "state", "datum", "t", "v", "pred", "resid", "q", "gl"],
  rows: [
    ["8518750", "The Battery", 40.7006, -74.0142, "NY", "MLLW", 1, 0.979, 0.5, 0.479, "p", 0],
    ["9063020", "Buffalo", 42.8774, -78.8905, "NY", "IGLD", 1, 174.2, null, null, "p", 1],
    ["8443970", "Boston", 42.3539, -71.0503, "MA", "MLLW", 1, 2.05, 2.2, -0.15, "p", 0],
    ["x", "No reading", 30, -80, "FL", "MLLW", null, null, null, null, null, 0],
    ["bad", "Bad", 95, 0, null, "MLLW", null, null, null, null, null, 0],
  ],
};

test("features: class from the residual, bigger residuals sort on top, bad positions dropped, capped", () => {
  const fc = tideFeatures(PAYLOAD);
  assert.equal(fc.features.length, 4);
  const by = Object.fromEntries(fc.features.map((f) => [f.properties.id, f.properties]));
  assert.equal(by["8518750"].c, "high2"); assert.equal(by["9063020"].c, "none"); assert.equal(by["8443970"].c, "low1"); assert.equal(by.x.c, "none");
  assert.ok((by["8518750"].k as number) > (by["8443970"].k as number));
  const many = { ...PAYLOAD, rows: Array.from({ length: TIDE_MAX_FEATURES + 10 }, () => PAYLOAD.rows[0]) };
  assert.equal(tideFeatures(many).features.length, TIDE_MAX_FEATURES);
});

test("layer def + upsert + teardown", () => {
  const def = tideLayerDef() as { layout: Record<string, unknown>; paint: Record<string, unknown> };
  // the gauge in its residual colour over blue water: "<icon>~<colour>", asked for by name
  assert.deepEqual(def.layout["icon-image"], twoToneIcon(TIDE_ICON, def.paint["icon-color"]));
  assert.ok(JSON.stringify(def.paint["icon-color"]).includes("#ef4444"));
  const srcs = new Map<string, unknown>(), lays = new Set<string>(); const log: string[] = [];
  const map = {
    getSource: (id: string) => srcs.get(id), addSource: (id: string) => { srcs.set(id, { setData: () => log.push("setData") }); log.push(`+${id}`); },
    removeSource: (id: string) => { srcs.delete(id); log.push(`-${id}`); },
    getLayer: (id: string) => (lays.has(id) ? {} : undefined), addLayer: (d: unknown) => { lays.add((d as { id: string }).id); log.push(`+${(d as { id: string }).id}`); },
    removeLayer: (id: string) => { lays.delete(id); log.push(`-${id}`); },
  };
  upsertTideLayer(map, PAYLOAD); upsertTideLayer(map, PAYLOAD);
  assert.equal(removeTideLayer(map), true);
  assert.deepEqual(log, [`+${TIDE_SOURCE_ID}`, `+${TIDE_LAYER_ID}`, "setData", `-${TIDE_LAYER_ID}`, `-${TIDE_SOURCE_ID}`]);
  assert.equal(removeTideLayer(null), false);
});

test("status note: counts, the surge count, the sweep cadence", () => {
  const n = tideStatusNote(PAYLOAD, Date.parse("2026-12-16T09:00:00Z"));
  assert.match(n, /4 CO-OPS water-level stations, 3 with a reading/);
  assert.match(n, /1 running .* or more above predicted/);
  assert.match(n, /about every 30 min/);
});

const DETAIL: TideDetail = {
  station: { id: "8518750", name: "The Battery", lat: 40.7006, lon: -74.0142, state: "NY", tidal: true, greatlakes: false }, datum: "MLLW",
  latest: { t: Date.parse("2026-12-16T08:54:00Z"), v: 0.979, q: "p", pred: 0.5, resid: 0.479, readAt: 0, err: null },
  obs: [[Date.parse("2026-12-16T08:48:00Z"), 1.004], [Date.parse("2026-12-16T08:54:00Z"), 0.979]],
  pred: [[Date.parse("2026-12-16T08:48:00Z"), 0.52], [Date.parse("2026-12-16T08:54:00Z"), 0.5]],
  resid: [[Date.parse("2026-12-16T08:48:00Z"), 0.484], [Date.parse("2026-12-16T08:54:00Z"), 0.479]],
  preliminary: true, traceAt: 1, traceError: null, predictions: "available",
};

test("card: buoy-card structure; observed, predicted, observed-minus-predicted, datum stated, units through units.ts", () => {
  const now = Date.parse("2026-12-16T09:00:00Z");
  const c = tideCard(DETAIL, now, "metric");
  assert.equal(c.title, "The Battery");
  assert.match(c.subtitle, /read 6 min ago/);
  assert.deepEqual(c.stats.map((s) => [s.label, s.value]), [["Obs m", "0.98"], ["Pred m", "0.50"], ["Diff m", "+0.48"], ["Age", "6 min"]]);
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.match(f.Datum, /MLLW \(mean lower low water/);
  assert.match(f["Observed minus predicted"], /above the predicted tide/);
  assert.match(f["Data status"], /Preliminary/);
  assert.deepEqual(tideCard(DETAIL, now, "imperial").stats[0], { label: "Obs ft", value: "3.21" });
  const gl = tideCard({ ...DETAIL, datum: "IGLD", resid: [], pred: [], predictions: "none-great-lakes", latest: { ...DETAIL.latest!, resid: null, pred: null } }, now, "metric");
  assert.equal(gl.stats[2].value, "—");
  assert.match(gl.facts.find((x) => x.label === "Observed minus predicted")!.value, /no tide prediction for the Great Lakes/);
  assert.ok(!/undefined|NaN|null/.test(JSON.stringify(gl)));
});

test("trace helpers: shared y range, scaled into the box", () => {
  assert.deepEqual(yRange([]), null);
  const r = yRange([[0, 0], [1, 1]])!;
  assert.ok(r[0] < 0 && r[1] > 1);
  assert.equal(tracePath([[0, 0], [10, 1]], 100, 10, 0, 10, 0, 1), "0.0,9.0 100.0,1.0");
});

test("a tap opens at once from the row the layer holds: name and reading, nothing called unpublished yet", () => {
  const now = Date.UTC(2026, 11, 28, 12, 0);
  const d = { fields: ["id", "name", "lat", "lon", "state", "datum", "t", "v", "pred", "resid", "q", "gl"],
    rows: [["8443970", "Boston", 42.35, -71.05, "MA", "MLLW", now - 360_000, 2.1, 2.0, 0.1, "p", 0], ["9014070", "Algonac", 42.62, -82.53, "MI", "IGLD", null, null, null, null, null, 1]] };
  const c = tideOpeningCard("8443970", d, now, "metric")!;
  assert.equal(c.title, "Boston");
  assert.deepEqual([c.lat, c.lon], [42.35, -71.05]);
  assert.equal(c.stats[0].value, "2.10");
  const gl = tideOpeningCard("9014070", d, now, "metric")!;
  assert.equal(gl.title, "Algonac");
  assert.match(gl.facts.find((f) => f.label === "Predicted tide")!.value, /Great Lakes/);
  for (const x of [c, gl]) assert.ok(!x.facts.some((f) => f.value === "not published"));
  assert.equal(tideOpeningCard("nope", d, now), null);
  assert.equal(tideOpeningCard("8443970", null, now), null);
});

test("the page opens the card before it asks the server, and says so when the server does not answer", () => {
  const src = fs.readFileSync(path.join(here, "../pages/datamap.tsx"), "utf8");
  const click = src.slice(src.indexOf("const first = tideOpeningCard("), src.indexOf('setStatus("tide_gauges", "active"'));
  assert.ok(click.indexOf("setDetail(") < click.indexOf("fetch(`/api/data/tide-gauges/"));
  assert.match(click, /\.catch\(\(\) => fill\(\{ body: `\$\{TIDE_UNAVAILABLE_NOTE\}/);
});
