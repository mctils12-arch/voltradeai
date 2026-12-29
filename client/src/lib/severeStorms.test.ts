// severeStorms.ts — layer defs, cards and status on a REAL archived SPC day
// (2024-05-06 reports + the 1630Z Day 1 outlook), through the server's own
// parser, plus the NWS alerts-layer extension.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { payloadFromFixture } from "../../../server/spcReports.ts";
import {
  tierOf, reportFeatures, outlookFeatures, stormLayerDefs, addStormLayers, removeStormLayers, reportCard, outlookCard,
  stormStatusNote, magnitudeText, pickStormReportHit, reportAge, alertLineColorExpression, alertLineWidthExpression, STORM_LAYER, STORM_LAYER_ORDER,
  STORM_REPORTS_MAX_FEATURES, STORM_REPORTS_VRAM_MB, REPORT_KIND_ORDER, REPORT_KIND_ICON, STORM_REPORTS_ATTRIBUTION,
} from "./severeStorms.ts";
import { verifyLayerContract } from "../render/layerContract.ts";
import { creditsIn } from "./credits.ts";
import { fmtInches } from "./units.ts";

const CSV = readFileSync(new URL("../../../server/__fixtures__/spc_240506_rpts_filtered.csv", import.meta.url), "utf8");
const OTLK = JSON.parse(readFileSync(new URL("../../../server/__fixtures__/spc_day1otlk_20240506_1630_cat.geojson", import.meta.url), "utf8"));
const P = payloadFromFixture(CSV, "2024-05-06", OTLK, "2024-05-07T03:00:00.000Z", "spc_20240506");
const NOW = Date.parse("2024-05-07T03:00:00.000Z");

test("Law IV caps, teardown, credits", () => {
  assert.deepEqual(verifyLayerContract("storm_reports", { maxFeatures: STORM_REPORTS_MAX_FEATURES, vramBudget: STORM_REPORTS_VRAM_MB, dispose: () => {} }), []);
  const big = { reports: Array.from({ length: STORM_REPORTS_MAX_FEATURES + 7 }, (_, i) => ({ ...P.reports[0], t: `2024-05-06T${String(12 + (i % 10)).padStart(2, "0")}:00:00.000Z` })) };
  const f = reportFeatures(big);
  assert.equal(f.features.length, STORM_REPORTS_MAX_FEATURES);
  assert.equal(f.dropped, 7, "a cap says what it dropped");
  assert.ok(creditsIn(STORM_REPORTS_ATTRIBUTION).length > 0, "registered in datacore/attributions.json");
});

test("symbol per kind, colour per magnitude tier", () => {
  assert.equal(tierOf("tornado", null), "unrated");
  assert.equal(tierOf("tornado", 3), "significant");
  assert.equal(tierOf("wind", 60), "severe");
  assert.equal(tierOf("hail", 2.75), "significant");
  const defs = stormLayerDefs();
  assert.deepEqual(defs.map((d) => d.id), STORM_LAYER_ORDER);
  const sym = defs.find((d) => d.id === STORM_LAYER.reports) as any;
  const icon = JSON.stringify(sym.layout["icon-image"]);
  for (const k of REPORT_KIND_ORDER) assert.ok(icon.includes(REPORT_KIND_ICON[k]), k);
  assert.equal(new Set(Object.values(REPORT_KIND_ICON)).size, 3, "three distinct glyphs");
  const pts = reportFeatures(P).features as any[];
  assert.equal(pts.length, 382);
  assert.equal(pts.filter((x) => x.properties.k === "hail" && x.properties.tier === "significant").length,
    P.reports.filter((r) => r.k === "hail" && r.mag != null && r.mag >= 2).length);
  assert.equal(outlookFeatures(P).features.length, 6);
});

test("add, refresh, remove", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, any>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, { ...(s as object), setData(d: unknown) { (this as any).data = d; } }); },
    removeSource: (id: string) => { sources.delete(id); },
    getLayer: (id: string) => layers.get(id), addLayer: (d: unknown) => { layers.set(String((d as { id: string }).id), d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  assert.equal(addStormLayers(map, P), 0);
  addStormLayers(map, P);
  assert.equal(layers.size, 3);
  assert.equal(sources.size, 2);
  assert.equal(removeStormLayers(map), true);
  assert.equal(layers.size + sources.size, 0);
});

test("report card: type, magnitude in the site's units, time, county/state, SPC comments, source", () => {
  const i = P.reports.findIndex((r) => r.k === "hail" && r.loc === "Gatlinburg");
  const c = reportCard(i, P, NOW, "imperial", { mode: "zulu" })!;
  assert.equal(c.title, "Hail report: Gatlinburg, TN");
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f["Hail size"], "1.50 in hail");
  assert.equal(f["Time"], "May 6 21:55Z (5 h 5 min ago)");
  const t = Date.parse("2024-05-06T21:55:00Z");
  assert.equal(reportAge(t, Date.parse("2026-12-16T09:00:00Z")), "953 d ago");
  assert.equal(reportAge(t, t + 47 * 3_600_000), "47 h ago");
  assert.equal(f["Where"], "Gatlinburg, Sevier County, TN");
  assert.match(f["SPC comments"], /Ping Pong Sized hail/);
  assert.equal(f["Reporting NWS office"], "MRX");
  assert.equal(c.sourceTag, "NOAA SPC");
  const metric = reportCard(i, P, NOW, "metric", { mode: "zulu" })!;
  assert.equal(Object.fromEntries(metric.facts.map((x) => [x.label, x.value]))["Hail size"], "38 mm hail (1.50 in as reported)");
  assert.equal(magnitudeText({ k: "wind", mag: 70, magRaw: "70" }, "imperial"), "61 kt (70 mph as reported; 70 mph)");
  assert.match(magnitudeText({ k: "tornado", mag: null, magRaw: "UNK" }), /Not yet rated/);
  assert.equal(fmtInches(1.75, 2, "metric"), "44 mm");
  assert.equal(fmtInches(null), "no data");
  for (let k = 0; k < P.reports.length; k++) {
    const any = reportCard(k, P, NOW, "imperial", { mode: "zulu" })!;
    assert.ok(!/undefined|NaN|\bnull\b/.test(JSON.stringify(any)), `report ${k}`);
  }
});

test("outlook card is labelled a FORECAST with SPC's times", () => {
  const c = outlookCard(5, P, NOW, { mode: "zulu" })!;
  assert.equal(c.title, "Severe weather outlook: High Risk");
  assert.match(c.subtitle, /FORECAST/);
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f["Valid"], "16:30Z to 12:00Z");
  assert.equal(outlookCard(99, P), null);
});

test("status line", () => {
  assert.equal(stormStatusNote(P, NOW, { mode: "zulu" }),
    "FIXTURE (archived day): 46 tornado, 257 wind, 79 hail reports (SPC today, checked 03:00Z) · Day 1 outlook (forecast): up to High Risk");
  assert.equal(stormStatusNote({ counts: { tornado: 0, wind: 0, hail: 0 }, days: [{ label: "today" } as any, { label: "yesterday" } as any], checked_at: "2026-12-16T09:00:00Z", outlook: { areas: [], issued: null, valid: null, expires: null, forecaster: null } }, NOW, { mode: "zulu" }),
    "No storm reports (SPC today + yesterday, checked 09:00Z) · Day 1 outlook: no thunderstorm areas");
});

test("alerts extension: tornado / severe-thunderstorm warnings get NWS's own outline colours; the rest stay by severity", () => {
  const sev = ["match", ["get", "severity"], "Extreme", "#ff3b3b", "#9aa4b2"];
  const col = alertLineColorExpression(sev);
  assert.deepEqual(col.slice(0, 4), ["match", ["get", "event"], "Tornado Warning", "#ff0000"]);
  assert.equal(col[col.length - 1], sev, "fallback is the existing severity colour");
  assert.ok(col.includes("Severe Thunderstorm Warning"));
  const w = alertLineWidthExpression(1.2);
  assert.equal(w[w.length - 1], 1.2);
  assert.ok((w[3] as number) > 1.2);
});

test("a tap on a report over the outlook names the report; else the highest-risk area", () => {
  const rep = { layer: { id: STORM_LAYER.reports }, properties: { i: 3 } };
  const mrgl = { layer: { id: STORM_LAYER.outlook }, properties: { dn: 3 } };
  const slgt = { layer: { id: STORM_LAYER.outlook }, properties: { dn: 4 } };
  assert.equal(pickStormReportHit([mrgl, slgt, rep]), rep);
  assert.equal(pickStormReportHit([mrgl, slgt]), slgt);
  assert.equal(pickStormReportHit([]), null);
  const edge = { layer: { id: STORM_LAYER.outlookLine }, properties: { dn: 2 } };
  assert.equal(pickStormReportHit([edge]), edge, "a tap on an area's edge opens the area");
});
