// Major roads layer helpers (client/src/lib/roads.ts). Run:
// npx tsx --test client/src/lib/roads.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  ROAD_CLASS_ORDER, ROAD_LINE_SPEC, ROAD_LAYER_IDS, ROAD_SOURCE_ID, ROAD_ONEWAY_LAYER_ID, NOT_REPORTED,
  laneFactor, roadLayerDefs, addRoadLayer, removeRoadLayer, dispose, roadDetail, roadStatusNote, roadLegendRows,
  roadSegmentFromFeature, mergeSegments, parseRoadId, nearestOnLine, snapToRoad, segmentsAlongRoad, lanesWords, maxFeatures, vramBudget,
  type RoadSegment,
} from "./roads.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const META = path.resolve(here, "../../public/tiles/roads_us.meta.json");
const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));

test("style layers validate against the MapLibre style spec", () => {
  const style = {
    version: 8, glyphs: "https://x/{fontstack}/{range}.pbf",
    sources: { [ROAD_SOURCE_ID]: { type: "vector", url: "pmtiles://http://x/tiles/roads_us.pmtiles" } },
    layers: roadLayerDefs(),
  };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
});

test("width grows with lanes; unreported lanes use the class base (no guess)", () => {
  assert.equal(laneFactor(null), 1);
  assert.equal(laneFactor(undefined), 1);
  assert.equal(laneFactor(0), 1);
  assert.ok(laneFactor(2) < laneFactor(4) && laneFactor(4) < laneFactor(6));
  assert.equal(laneFactor(20), laneFactor(ROAD_LINE_SPEC.lanes.cap));
  // class hierarchy: at every zoom stop a higher class is at least as wide as a lower one
  for (const z of [4, 8, 12, 16]) {
    const w = ROAD_CLASS_ORDER.map((c) => ROAD_LINE_SPEC.classes[c].widths[z]);
    for (let i = 1; i < w.length; i++) assert.ok(w[i - 1] >= w[i], `z${z}`);
  }
});

test("one-way layer draws no direction (HPMS does not publish it) and only on one-way sections", () => {
  const ow = roadLayerDefs().find((d) => d.id === ROAD_ONEWAY_LAYER_ID)!;
  assert.equal(ow.type, "line");
  assert.deepEqual(ow.filter, ["==", ["get", "oneway"], 1]);
  assert.ok(!JSON.stringify(ow).includes("icon-image"));
});

test("add then remove leaves nothing behind (teardown on toggle-off); Law IV declared", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addRoadLayer(map, "http://x/tiles/roads_us.pmtiles");
  addRoadLayer(map, "http://x/tiles/roads_us.pmtiles");
  assert.deepEqual([...layers.keys()], [...ROAD_LAYER_IDS]);
  dispose();
  assert.equal(layers.size, 0);
  assert.equal(sources.size, 0);
  assert.ok(maxFeatures > 0 && vramBudget > 0);
  assert.equal(removeRoadLayer(map), true);
});

test("card: lanes, speed through units.ts, and 'not reported' when blank", () => {
  const p = { id: "RI:R1:0-1:2", cls: "interstate", ref: "I-95", name: "I-95 N", lanes: 8, fac: "two-way", spd: 65, aadt_min: 90000, aadt_max: 120000, acc: "full", nhs: 1, st: "RI", rid: "R1", mp: "0-1", yr: 2024 };
  const imp = facts(roadDetail(p, "imperial"));
  assert.equal(imp.Lanes, "8 through lanes (both directions)");
  assert.equal(imp["Speed limit"], "65 mph");
  assert.match(imp["Traffic (AADT)"], /90,000–120,000 vehicles\/day/);
  assert.deepEqual(roadDetail(p, "imperial").stats, [{ label: "LANES", value: "8" }, { label: "LIMIT", value: "65 mph" }, { label: "CLASS", value: "Interstate" }]);
  assert.equal(roadDetail(p, "imperial").title, "I-95");
  assert.equal(roadDetail({ id: "x", cls: "principal", ref: "SR 7", name: "RI-7 N" }, "imperial").title, "SR 7 · RI-7 N");
  assert.equal(roadDetail({ id: "x", cls: "minor" }, "imperial").stats[0].value, "not reported");
  const met = facts(roadDetail(p, "metric"));
  assert.equal(met["Speed limit"], "105 km/h (posted 65 mph)");
  const blank = facts(roadDetail({ id: "x", cls: "minor", fac: "two-way" }, "imperial"));
  assert.equal(blank.Lanes, NOT_REPORTED);
  assert.equal(blank["Speed limit"], NOT_REPORTED);
  assert.equal(blank["Traffic (AADT)"], NOT_REPORTED);
  assert.equal(blank.Route, "not signed as a numbered route");
  const ow = facts(roadDetail({ id: "x", cls: "principal", fac: "one-way", lanes: 3 }, "imperial"));
  assert.match(ow.Direction, /not published/);
  assert.equal(ow.Lanes, "3 through lanes (one direction)");
  assert.match(lanesWords(null, "opposite carriageway"), /other carriageway/);
});

test("segment lookup: feature -> segment, tile pieces rejoined, snap and along-road", () => {
  const f = (id: string, ref: string | null, coords: [number, number][], extra: Record<string, unknown> = {}) =>
    ({ properties: { id, cls: "principal", ref, st: "RI", rid: id.split(":")[1], lanes: 4, oneway: 0, ...extra }, geometry: { type: "LineString", coordinates: coords } });
  const segs = mergeSegments([
    roadSegmentFromFeature(f("RI:A:0-1:2", "US 1", [[-71.4, 41.8], [-71.4, 41.81]])),
    roadSegmentFromFeature(f("RI:A:0-1:2", "US 1", [[-71.4, 41.81], [-71.4, 41.82]])), // same id, next tile
    roadSegmentFromFeature(f("RI:A:1-2:2", "US 1", [[-71.4, 41.82], [-71.4, 41.83]], { lanes: null })),
    roadSegmentFromFeature(f("RI:B:0-1:2", "SR 2", [[-71.3, 41.8], [-71.3, 41.81]])),
    roadSegmentFromFeature({ properties: { id: "bad", cls: "track" }, geometry: null }),
  ]);
  assert.equal(segs.length, 3);
  assert.equal(segs[0].geometry.length, 2);
  assert.equal(segs[1].lanes, null);
  const s = snapToRoad(segs, [-71.4003, 41.815], 60)!;
  assert.equal(s.segment.id, "RI:A:0-1:2");
  assert.ok(s.distM > 20 && s.distM < 30, String(s.distM));
  assert.equal(snapToRoad(segs, [-71.35, 41.815], 60), null);
  assert.deepEqual(segmentsAlongRoad(segs, segs[0]).map((x: RoadSegment) => x.id), ["RI:A:0-1:2", "RI:A:1-2:2"]);
  const n = nearestOnLine([-71.4, 41.805], [[-71.4, 41.8], [-71.4, 41.81]])!;
  assert.ok(n.distM < 0.01);
});

test("legend rows come from the same spec the map draws", () => {
  const rows = roadLegendRows();
  assert.deepEqual(rows.map((r) => r.cls), [...ROAD_CLASS_ORDER]);
  for (const r of rows) assert.equal(r.color, ROAD_LINE_SPEC.classes[r.cls].color);
});

test("status note states the data year and source", () => {
  const note = roadStatusNote({ states: ["RI", "DE"], km: 3000, data_year_by_state: { RI: 2024, DE: 2023 }, lanes_reported_share: 0.9 }, "metric");
  assert.match(note, /FHWA HPMS, data year 2023–2024/);
  assert.match(note, /90%/);
  if (existsSync(META)) {
    const meta = JSON.parse(readFileSync(META, "utf8"));
    assert.ok(meta.segments <= maxFeatures);
    assert.match(roadStatusNote(meta, "imperial"), /data year 20\d\d/);
  }
});

test("segment id carries state, HPMS route id and milepoints (tiles do not repeat them)", () => {
  assert.deepEqual(parseRoadId("RI:40068780A:36.66-36.94:2"), { state: "RI", routeId: "40068780A", mp: "36.66-36.94", facility: "2" });
  assert.deepEqual(parseRoadId("CA:SHS_005_P:R:1.2-3.4:6")?.routeId, "SHS_005_P:R");
  assert.equal(parseRoadId("nonsense"), null);
  const c = Object.fromEntries(roadDetail({ id: "RI:R9:0-1:2", cls: "minor" }, "imperial", { RI: 2024 }).facts.map((x) => [x.label, x.value]));
  assert.equal(c.State, "RI");
  assert.equal(c["HPMS route / milepoints"], "R9, mp 0-1");
  assert.equal(c["Data year"], "2024 (HPMS submission)");
});
