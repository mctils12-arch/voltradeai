// hurricanes.ts — layer defs, the storm card and the status line, driven by the
// REAL archived Milton advisory (server/__fixtures__/nhc_al142024_adv018.json)
// through the server's own parser, so client and server agree on the payload.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { payloadFromFixture } from "../../../server/nhcStorms.ts";
import {
  stormFeatures, hurricaneLayerDefs, addHurricaneLayers, removeHurricaneLayers, stormCard, hurricaneStatusNote,
  intensityOf, compass, ageWords, pickStormHit, stormHitForTap, HURRICANE_LAYER, HURRICANE_LAYER_ORDER, HURRICANES_SOURCE_ID, HURRICANES_MAX_FEATURES,
  HURRICANES_VRAM_MB, STORM_GLYPH_ICON, STORM_GLYPH_ORDER, INTENSITY_ORDER, INTENSITY_COLOR,
} from "./hurricanes.ts";
import { lineSpecFor } from "./lineHierarchy.ts";
import { verifyLayerContract } from "../render/layerContract.ts";

const FX = JSON.parse(readFileSync(new URL("../../../server/__fixtures__/nhc_al142024_adv018.json", import.meta.url), "utf8"));
const P = payloadFromFixture(FX, "2024-10-09T16:00:00.000Z") as any;
const NOW = Date.parse("2024-10-09T17:00:00.000Z");

test("Law IV: declared caps + teardown", () => {
  assert.deepEqual(verifyLayerContract("hurricanes", { maxFeatures: HURRICANES_MAX_FEATURES, vramBudget: HURRICANES_VRAM_MB, dispose: () => {} }), []);
  const many = { storms: [], features: { type: "FeatureCollection" as const, features: Array.from({ length: HURRICANES_MAX_FEATURES + 50 }, () => ({ type: "Feature" as const, geometry: null, properties: { part: "cone" } })) } };
  assert.equal(stormFeatures(many).features.length, HURRICANES_MAX_FEATURES);
});

test("points carry an intensity bucket; colour = intensity, glyph = class", () => {
  const pts = (stormFeatures(P).features as any[]).filter((f) => f.properties.part === "point");
  const cur = pts.find((f) => f.properties.when === "current");
  assert.equal(cur.properties.ik, "c4");
  assert.equal(cur.properties.glyph, "hurricane");
  assert.equal(pts.find((f) => f.properties.tau === 48).properties.ik, "ts");      // STS 55 kt
  assert.equal(pts.find((f) => f.properties.tau === 120).properties.ik, "td");     // STD 30 kt
  assert.equal(intensityOf("hurricane", null, 140), "c5");
  assert.equal(intensityOf("other", 3, 100), "other");
  assert.equal(INTENSITY_ORDER.length, Object.keys(INTENSITY_COLOR).length);
});

test("layer defs: cone fill + outline, quadrant wind radii, dashed forecast track, symbol per class", () => {
  const defs = hurricaneLayerDefs();
  assert.deepEqual(defs.map((d) => d.id), HURRICANE_LAYER_ORDER);
  const byId = Object.fromEntries(defs.map((d) => [d.id, d])) as Record<string, any>;
  assert.equal(byId[HURRICANE_LAYER.cone].type, "fill");
  assert.ok(byId[HURRICANE_LAYER.cone].paint["fill-opacity"] < 0.3, "translucent cone");
  assert.equal(byId[HURRICANE_LAYER.coneLine].type, "line");
  assert.ok(byId[HURRICANE_LAYER.track].paint["line-dasharray"], "forecast track dashed");
  assert.equal(byId[HURRICANE_LAYER.past].paint["line-dasharray"], undefined, "past track solid");
  const icon = JSON.stringify(byId[HURRICANE_LAYER.points].layout["icon-image"]);
  for (const g of STORM_GLYPH_ORDER) assert.ok(icon.includes(STORM_GLYPH_ICON[g]), g);
  // the tracks are registered with the shared line hierarchy (one style system for every line layer)
  assert.equal(lineSpecFor(HURRICANE_LAYER.track)?.family, "storm");
  assert.equal(lineSpecFor(HURRICANE_LAYER.past)?.family, "storm");
});

test("add then remove leaves nothing behind (toggle-off teardown)", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, any>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, { ...(s as object), setData(d: unknown) { (this as any).data = d; } }); },
    removeSource: (id: string) => { sources.delete(id); },
    getLayer: (id: string) => layers.get(id), addLayer: (d: unknown) => { layers.set(String((d as { id: string }).id), d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  const n = addHurricaneLayers(map, P);
  assert.ok(n > 30);
  assert.equal(layers.size, HURRICANE_LAYER_ORDER.length);
  addHurricaneLayers(map, P); // refresh: setData, no duplicate layers
  assert.equal(layers.size, HURRICANE_LAYER_ORDER.length);
  assert.ok(sources.get(HURRICANES_SOURCE_ID).data);
  assert.equal(removeHurricaneLayers(map), true);
  assert.equal(layers.size, 0);
  assert.equal(sources.size, 0);
});

test("the storm card: name, class, max wind (kt), pressure (hPa), movement, advisory time + age", () => {
  const c = stormCard("al142024", P, { part: "point", when: "forecast", tau: 12, kt: 110, valid: "2024-10-09 8:00 PM Wed EDT" }, NOW, "imperial", { mode: "zulu" })!;
  assert.equal(c.title, "Major hurricane Milton (Category 4)");
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f["Max sustained wind"], "125 kt (144 mph)");
  assert.equal(f["Central pressure"], "931 hPa (mb)");
  assert.equal(f["Movement"], "NE (35°) at 15 kt (17 mph)");
  assert.equal(f["Advisory"], "#18 · 1100 AM EDT Wed Oct 09 2024 · (15:00Z, 2 h ago)");
  assert.equal(f["34-kt winds extend"], "NE 140, SE 120, SW 130, NW 150 n mi (farthest 173 mi)");
  assert.equal(f["This forecast point"], "2024-10-09 8:00 PM Wed EDT: 110 kt");
  assert.match(f["Fixture"], /not a live storm/);
  assert.equal(c.sourceTag, "NOAA NHC");
  assert.ok(!/undefined|NaN|null/.test(JSON.stringify(c)));
  const metric = stormCard("al142024", P, null, NOW, "metric", { mode: "zulu" })!;
  assert.equal(Object.fromEntries(metric.facts.map((x) => [x.label, x.value]))["Max sustained wind"], "125 kt (232 km/h)");
  assert.equal(stormCard("nope", P), null);
});

test("status line: the storms now, or the honest empty state with the check time", () => {
  assert.equal(hurricaneStatusNote({ storms: [], checked_at: "2026-12-16T09:05:00.000Z", ok: true }, NOW, { mode: "zulu" }),
    "No active tropical cyclones (NHC, checked 09:05Z)");
  assert.match(hurricaneStatusNote({ storms: [], checked_at: "2026-12-16T09:05:00.000Z", ok: false }, Date.parse("2026-12-16T10:05:00Z"), { mode: "zulu" }),
    /last NHC poll failed, showing data 1 h ago/);
  assert.equal(hurricaneStatusNote(null, NOW, { mode: "zulu" }), "No active tropical cyclones (NHC, not checked yet)");
  assert.equal(hurricaneStatusNote(P, NOW, { mode: "zulu" }),
    "FIXTURE (archived advisory): Major hurricane Milton (Cat 4) · latest advisory 2 h ago (NHC, checked 16:00Z)");
  assert.deepEqual([0, 35, 90, 359, null].map((d) => compass(d as any)), ["N", "NE", "E", "N", null]);
});

test("the map attribution is registered with the Credits registry", async () => {
  const { creditsIn } = await import("./credits.ts");
  const { HURRICANES_ATTRIBUTION } = await import("./hurricanes.ts");
  assert.ok(creditsIn(HURRICANES_ATTRIBUTION).length > 0);
});

test("long ages read in days; a tap names the most specific feature", () => {
  const adv = Date.parse("2024-10-09T15:00:00Z");
  assert.equal(ageWords(adv, adv + 30 * 60_000), "30 min ago");
  assert.equal(ageWords(adv, adv + 47 * 3_600_000), "47 h ago");
  assert.equal(ageWords(adv, Date.parse("2026-12-16T09:00:00Z")), "798 d ago");
  const hit = (part: string) => ({ properties: { part } });
  assert.equal(pickStormHit([hit("cone"), hit("wind"), hit("point"), hit("track")])?.properties.part, "point");
  assert.equal(pickStormHit([hit("cone"), hit("past")])?.properties.part, "past");
  assert.equal(pickStormHit([]), null);
});

test("a past position's time carries its date", () => {
  const c = stormCard("al142024", P, { part: "point", when: "past", t: "2024-10-07T12:00:00.000Z", kt: 140, mb: 905 }, NOW, "imperial", { mode: "zulu" })!;
  assert.equal(Object.fromEntries(c.facts.map((x) => [x.label, x.value]))["This past position"], "Oct 7 12:00Z: 140 kt, 905 hPa");
});

test("a tap beside a thin track opens the track, not nothing and not the cone under it", () => {
  const hit = (part: string) => ({ properties: { part } });
  assert.equal(stormHitForTap([], [hit("track")])?.properties.part, "track", "the exact pixel holds nothing");
  assert.equal(stormHitForTap([hit("cone")], [hit("track")])?.properties.part, "track");
  assert.equal(stormHitForTap([hit("cone"), hit("point")], [hit("cone")])?.properties.part, "point");
  assert.equal(stormHitForTap(null, undefined), null);
});
