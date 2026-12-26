import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import { liveLayers, verifyLayerContract, fitsBudget } from "../../render/layerContract.ts";
import * as layerModule from "./classAirspaceLayer.ts";
import { ClassAirspaceLayer } from "./classAirspaceLayer.ts";
import { VOLUME_STRIDE } from "../volume/volumeRenderer.ts";
import {
  buildColumnGeometry, classAirspaceCard, classAirspaceStatusNote, columnsOf, limitM, limitWords, hoursWords, outlineFeatures,
  outlineLayerDefs, pickColumn, removeClassAirspaceOutlines, rimHeightM, thinRing, worstCaseBytes, vramBudget, maxFeatures,
  AIRSPACE_CLASS_COLOR, AIRSPACE_CLASS_DASHED, AIRSPACE_CLASS_ORDER, isOverlyingCeiling, CLASS_AIRSPACE_BAND_CEIL_M, CLASS_AIRSPACE_BAND_FLOOR_M, CLASS_AIRSPACE_HEIGHT_NOTE,
  CLASS_AIRSPACE_LAYER_ID, CLASS_AIRSPACE_LINE_DASHED, CLASS_AIRSPACE_LINE_SOLID, CLASS_AIRSPACE_REGISTRY_ID,
  CLASS_AIRSPACE_SOURCE_ID, CLASS_AIRSPACE_STRIDE, CLASS_AIRSPACE_URL, MAX_TOTAL_CORNERS, MAX_WALL_CORNERS, type CaDoc, type CaRow,
} from "./classAirspaceModel.ts";
import type { Map as MapLibreMap } from "maplibre-gl";

const FT = 0.3048;
const box = (lat: number, lon: number, d: number): number[][] => [[lon - d, lat - d], [lon + d, lat - d], [lon + d, lat + d], [lon - d, lat + d], [lon - d, lat - d]];
const row = (over: Partial<CaRow> = {}): CaRow => ({
  c: "B", id: "BOS", icao: "KBOS", n: "BOSTON CLASS B", s: "AREA A", city: "BOSTON", st: "MA",
  lo: { ref: "SFC" }, hi: { ref: "MSL", ft: 7000 }, h: "H24", oid: 38, r: [box(42.36, -71.0, 0.05)], ...over,
});
// Boston's core and one outer ring with a hole (the core sits in the hole), a part-time Class D
const CORE = row();
const RING = row({ s: "AREA B", lo: { ref: "MSL", ft: 2000 }, r: [box(42.36, -71.0, 0.15), box(42.36, -71.0, 0.05)] });
const DEE = row({ c: "D", id: "BED", icao: "KBED", n: "BEDFORD CLASS D", s: undefined, city: "BEDFORD", lo: { ref: "SFC" }, hi: { ref: "MSL", ft: 2600, tni: true }, h: "NOTAM", hr: "Legal description references NOTAM", r: [box(42.47, -71.29, 0.04)] });
const DOC: CaDoc = {
  source_date: "2026-12-23T12:04:33Z", built_at: "2026-12-24T19:31:00Z",
  summary: { count: 3, airports: 2, dropped: { exclusion_area: 5, lower_not_stated_exactly: 1 } },
  rows: [CORE, RING, DEE],
};
const U = { meters: (m: number) => `${Math.round(m / FT)} ft` };

test("contract: Law IV caps and teardown declared; the worst case fits the budget", () => {
  assert.deepEqual(verifyLayerContract("classAirspace", { maxFeatures: layerModule.maxFeatures, vramBudget: layerModule.vramBudget, dispose: () => {} }), []);
  assert.ok(fitsBudget(worstCaseBytes(), vramBudget), `worst case ${worstCaseBytes()} B must fit ${vramBudget} MB`);
  assert.equal(CLASS_AIRSPACE_STRIDE, VOLUME_STRIDE, "the shared volume renderer's vertex layout");
  assert.equal(CLASS_AIRSPACE_URL, "/airspace/class_airspace.json");
});

test("limits: the surface is 0 m, feet above sea level are exact metres; nothing else is a height", () => {
  assert.equal(limitM({ ref: "SFC" }), 0);
  assert.ok(Math.abs((limitM({ ref: "MSL", ft: 7000 }) ?? 0) - 2133.6) < 1e-9);
  assert.equal(limitM({ ref: "MSL" }), null);
  assert.equal(limitM({ ref: "MSL", ft: 0 }), null);
  assert.equal(limitM({ ref: "AGL" as "MSL", ft: 700 }), null);
  assert.equal(limitM(null), null);
});

test("columns: one per shelf at its published limits, a hole kept as a second ring, counted by class", () => {
  const r = columnsOf(DOC);
  assert.equal(r.columns.length, 3);
  assert.deepEqual(r.byClass, { B: 2, C: 0, D: 1, E: 0 });
  assert.equal(r.outlinedOnly, 0);
  assert.equal(r.skipped, 0);
  const [core, ring, dee] = r.columns;
  assert.deepEqual([core.floorM, Math.round(core.ceilM)], [0, 2134]);
  assert.deepEqual([Math.round(ring.floorM), Math.round(ring.ceilM)], [610, 2134]);
  assert.equal(ring.rings.length, 2, "the hole stays");
  assert.equal(dee.cls, "D");
  assert.equal(r.corners, 4 + 4 + 4 + 4);
  for (const c of r.columns) assert.ok(c.floorM >= CLASS_AIRSPACE_BAND_FLOOR_M && c.ceilM <= CLASS_AIRSPACE_BAND_CEIL_M);
  // a row the layer cannot draw is skipped and counted, never drawn wrong
  const bad = columnsOf({ rows: [row({ hi: { ref: "MSL" } }), row({ lo: { ref: "MSL", ft: 9000 } }), row({ r: [] }), CORE] });
  assert.equal(bad.columns.length, 1);
  assert.equal(bad.skipped, 3);
});

test("columns: above the corner budget every ring is thinned in proportion, and the result says so", () => {
  const big: number[][] = [];
  for (let k = 0; k < 200; k++) { const a = (k / 200) * 2 * Math.PI; big.push([-100 + Math.cos(a), 40 + Math.sin(a)]); }
  big.push(big[0]);
  const n = Math.ceil(MAX_TOTAL_CORNERS / MAX_WALL_CORNERS) + 20;
  const r = columnsOf({ rows: Array.from({ length: n }, () => row({ r: [big] })) });
  assert.equal(r.thinnedForBudget, true);
  assert.ok(r.corners <= MAX_TOTAL_CORNERS, `${r.corners} corners`);
  assert.match(classAirspaceStatusNote({ rows: [] }, r), /walls simplified to stay inside the memory budget/);
  assert.equal(columnsOf(DOC).thinnedForBudget, false);
});

test("columns: above maxFeatures the cut is counted", () => {
  const r = columnsOf({ rows: Array.from({ length: maxFeatures + 3 }, () => CORE) });
  assert.equal(r.columns.length, maxFeatures);
  assert.equal(r.capped, 3);
});

test("thinning: at most MAX_WALL_CORNERS corners, closed; a degenerate ring is dropped", () => {
  const ring = Array.from({ length: 300 }, (_, k) => [k * 0.001, Math.sin(k)]);
  const t = thinRing(ring);
  assert.equal(t.length, MAX_WALL_CORNERS + 1);
  assert.deepEqual(t[0], t[t.length - 1]);
  assert.deepEqual(thinRing([[0, 0], [1, 1], [0, 0]]), []);
});

test("geometry: walls floor to ceiling, a ceiling rim, a floor rim only when the floor is raised; class colours", () => {
  const cols = columnsOf({ rows: [CORE] }).columns;
  const g = buildColumnGeometry(cols);
  assert.equal(g.verts.length, 4 * 8 * CLASS_AIRSPACE_STRIDE, "4 edges x (wall + ceiling rim) x 4 verts");
  const zs = new Set<number>();
  for (let v = 0; v < g.verts.length / CLASS_AIRSPACE_STRIDE; v++) zs.add(Math.round(g.verts[v * CLASS_AIRSPACE_STRIDE + 2]));
  assert.ok(zs.has(0) && zs.has(2134));
  const raised = buildColumnGeometry(columnsOf({ rows: [RING] }).columns);
  assert.equal(raised.verts.length, 8 * 12 * CLASS_AIRSPACE_STRIDE, "8 edges (both rings) x 3 quads x 4 verts");
  const c = AIRSPACE_CLASS_COLOR.B;
  const rgb = [parseInt(c.slice(1, 3), 16) / 255, parseInt(c.slice(3, 5), 16) / 255, parseInt(c.slice(5, 7), 16) / 255];
  for (let k = 0; k < 3; k++) assert.ok(Math.abs(g.verts[3 + k] - rgb[k]) < 1e-6);
  assert.ok(rimHeightM({ floorM: 0, ceilM: 100 }) <= 100 / 3);
});

test("pick: a tap inside a projected ceiling picks the shelf; inside the hole -> the core; behind the camera -> none", () => {
  const cols = columnsOf(DOC).columns;
  const project = (lon: number, lat: number) => ({ x: (lon + 72) * 1000, y: (43 - lat) * 1000 });
  // at the centre: inside the core, inside the ring's hole -> the core
  assert.equal(pickColumn(cols, project, (-71.0 + 72) * 1000, (43 - 42.36) * 1000), 0);
  // in the outer ring's band -> the ring
  assert.equal(pickColumn(cols, project, (-71.0 + 0.1 + 72) * 1000, (43 - 42.36) * 1000), 1);
  assert.equal(pickColumn(cols, project, 0, 0), -1);
  assert.equal(pickColumn(cols, () => null, 1000, 640), -1);
});

test("outlines: one polygon per shelf (holes kept), solid for B and C, dashed for D and E", () => {
  const fc = outlineFeatures(DOC);
  assert.equal(fc.features.length, 3);
  const f1 = fc.features[1] as { properties: { i: number; c: string }; geometry: { type: string; coordinates: unknown[] } };
  assert.deepEqual(f1.properties, { i: 1, c: "B" });
  assert.equal(f1.geometry.type, "Polygon");
  assert.equal(f1.geometry.coordinates.length, 2);
  const [solid, dashed] = outlineLayerDefs() as Array<{ id: string; type: string; paint: Record<string, unknown>; filter: unknown }>;
  assert.equal(solid.id, CLASS_AIRSPACE_LINE_SOLID);
  assert.equal(dashed.id, CLASS_AIRSPACE_LINE_DASHED);
  assert.equal(solid.paint["line-dasharray"], undefined);
  assert.deepEqual(dashed.paint["line-dasharray"], [3, 2]);
  assert.deepEqual(dashed.filter, ["in", ["get", "c"], ["literal", ["D", "E"]]]);
  assert.deepEqual([...AIRSPACE_CLASS_DASHED], ["D", "E"]);
  const color = solid.paint["line-color"] as unknown[];
  assert.deepEqual(color.slice(0, 8), ["match", ["get", "c"], "B", AIRSPACE_CLASS_COLOR.B, "C", AIRSPACE_CLASS_COLOR.C, "E", AIRSPACE_CLASS_COLOR.E]);
});

test("outlines teardown: both line layers then the source go; idempotent; no map is a no-op", () => {
  const layers = new Set<string>([CLASS_AIRSPACE_LINE_SOLID, CLASS_AIRSPACE_LINE_DASHED, "other"]);
  const sources = new Set<string>([CLASS_AIRSPACE_SOURCE_ID]);
  const order: string[] = [];
  const m = {
    getLayer: (id: string) => (layers.has(id) ? { id } : undefined), removeLayer: (id: string) => { order.push(id); layers.delete(id); },
    getSource: (id: string) => (sources.has(id) ? {} : undefined), removeSource: (id: string) => { order.push(`src:${id}`); sources.delete(id); },
  };
  removeClassAirspaceOutlines(m);
  removeClassAirspaceOutlines(m);
  removeClassAirspaceOutlines(null);
  assert.deepEqual(order, [CLASS_AIRSPACE_LINE_SOLID, CLASS_AIRSPACE_LINE_DASHED, `src:${CLASS_AIRSPACE_SOURCE_ID}`]);
  assert.deepEqual([...layers], ["other"]);
});

test("words: the row says what stands, the FAA date and what was left out; the card says each limit as published", () => {
  const note = classAirspaceStatusNote(DOC, columnsOf(DOC));
  assert.equal(note, "3 shelves at their FAA limits around 2 airports · 2 B · 0 C · 1 D · FAA data of 2026-12-23 · 5 exclusion areas not drawn as airspace, 1 shelf with a limit above the ground left out");
  assert.equal(limitWords({ ref: "SFC" }, U, "floor"), "the surface");
  assert.equal(limitWords({ ref: "MSL", ft: 1500, ani: true }, U, "floor"), "1500 ft above sea level, not including that height (the airspace begins just above it)");
  assert.equal(limitWords({ ref: "MSL", ft: 2600, tni: true }, U, "ceiling"), "2600 ft above sea level, not including that height (the airspace above belongs to another)");
  assert.match(hoursWords(DEE), /^part-time: the hours are published by notice/);
  assert.equal(hoursWords(CORE), "continuous (24 hours)");
  const card = classAirspaceCard(1, DOC, U)!;
  assert.equal(card.title, "Boston Class B — Area B");
  assert.equal(card.subtitle, "Class B airspace · Boston, MA");
  const facts = Object.fromEntries(card.facts.map((f) => [f.label, f.value]));
  assert.equal(facts.Floor, "2000 ft above sea level");
  assert.equal(facts.Ceiling, "7000 ft above sea level");
  assert.equal(facts.Airport, "BOS / KBOS · Boston, MA");
  assert.equal(facts["Drawn in 3D"], "a column from 2000 ft to 7000 ft, with the hole the FAA's outline leaves");
  assert.match(facts.Source, /data of 2026-12-23; feature 38$/);
  assert.match(card.body, /NOT FOR NAVIGATION/);
  assert.deepEqual(card.stats.map((s) => s.value), ["2000 ft", "7000 ft", "B"]);
  const d = classAirspaceCard(2, DOC, U)!;
  assert.equal(d.title, "Bedford Class D");
  assert.match(Object.fromEntries(d.facts.map((f) => [f.label, f.value]))["Drawn in 3D"], /from the surface to 2600 ft \(the surface is drawn at sea level/);
  assert.equal(classAirspaceCard(9, DOC, U), null);
  assert.doesNotMatch(JSON.stringify([card, d]), /NaN|undefined|null/);
});

test("registry: the band is held equal and the note says what is drawn", () => {
  const reg = JSON.parse(readFileSync(new URL("../../../../datacore/layers.json", import.meta.url), "utf8"));
  const r = reg.layers.find((l: { id: string }) => l.id === CLASS_AIRSPACE_REGISTRY_ID);
  assert.ok(r, "the layer is in the registry");
  assert.equal(r.kind, "raw");
  assert.equal(r.renderKind, "volume");
  assert.equal(r.band.id, "low_airspace");
  assert.equal(r.band.floorM, CLASS_AIRSPACE_BAND_FLOOR_M);
  assert.equal(r.band.ceilM, CLASS_AIRSPACE_BAND_CEIL_M);
  assert.equal(r.band.note, CLASS_AIRSPACE_HEIGHT_NOTE);
});

test("the committed file: every row draws, every height inside the band, the highest ceiling is the band's top", () => {
  const doc = JSON.parse(readFileSync(new URL("../../../public/airspace/class_airspace.json", import.meta.url), "utf8")) as CaDoc;
  const r = columnsOf(doc);
  const ovl = doc.rows!.filter((x) => isOverlyingCeiling(x)).length;
  assert.ok(ovl > 0 && doc.rows!.every((x) => !isOverlyingCeiling(x) || x.c === "E"), "only Class E rises to the overlying airspace");
  assert.equal(r.outlinedOnly, ovl);
  assert.equal(r.columns.length + r.outlinedOnly, doc.rows!.length, "every row either stands as a column or is outlined");
  assert.equal(r.skipped, 0);
  assert.equal(outlineFeatures(doc).features.length, doc.rows!.length, "every row, E included, has its surface outline");
  assert.equal(r.thinnedForBudget, false, "the real file fits the corner budget without thinning");
  let top = 0;
  for (const c of r.columns) { top = Math.max(top, c.ceilM); assert.ok(c.floorM >= 0 && c.ceilM > c.floorM); }
  assert.equal(Math.round(top), CLASS_AIRSPACE_BAND_CEIL_M);
  for (let i = 0; i < doc.rows!.length; i += 97) assert.ok(classAirspaceCard(i, doc, U), `row ${i} opens a card`);
});

// ── Class E to the surface (open_questions ca2, first half) ────────────────
const E_OVL = row({ c: "E", et: "E2", id: "ACK", icao: "KACK", n: "NANTUCKET CLASS E2", s: undefined, city: "NANTUCKET", lo: { ref: "SFC" }, hi: { ref: "OVL" }, h: "NOTAM", r: [box(41.25, -70.06, 0.06)] });
const E_MSL = row({ c: "E", et: "E2", id: "MVY", icao: "KMVY", n: "MARTHAS VINEYARD CLASS E2", s: undefined, city: "VINEYARD HAVEN", lo: { ref: "SFC" }, hi: { ref: "MSL", ft: 2500 }, h: "NOTAM", r: [box(41.39, -70.61, 0.05)] });
const E_EXT = row({ c: "E", et: "E4", id: "ACK", icao: "KACK", n: "NANTUCKET CLASS E4", s: undefined, city: "NANTUCKET", lo: { ref: "SFC" }, hi: { ref: "OVL" }, h: "NOTAM", r: [box(41.2, -70.0, 0.02)] });

test("class E: the 'overlying airspace' ceiling is never a height — outlined, no column; a published ceiling stands", () => {
  assert.equal(limitM({ ref: "OVL" }), null);
  assert.equal(isOverlyingCeiling(E_OVL), true);
  assert.equal(isOverlyingCeiling(E_MSL), false);
  assert.deepEqual(AIRSPACE_CLASS_ORDER, ["B", "C", "D", "E"]);
  const doc: CaDoc = { source_date: "2026-12-23T12:04:33Z", summary: { airports: 3 }, rows: [CORE, E_OVL, E_MSL, E_EXT] };
  const r = columnsOf(doc);
  assert.equal(r.outlinedOnly, 2);
  assert.equal(r.skipped, 0, "an outlined E area is not a failure to draw");
  assert.deepEqual(r.columns.map((c) => c.i), [0, 2], "only the shelf and the E2 with a published ceiling stand");
  assert.deepEqual(r.byClass, { B: 1, C: 0, D: 0, E: 1 });
  assert.ok(Math.abs(r.columns[1].ceilM - 2500 * FT) < 1e-9);
  // the OVL ceiling is allowed for Class E only: a B shelf "to the overlying airspace" is not drawable
  const bad = columnsOf({ rows: [row({ hi: { ref: "OVL" } })] });
  assert.equal(bad.skipped, 1);
  assert.equal(bad.outlinedOnly, 0);
  // geometry is built only for columns
  const g = buildColumnGeometry(r.columns);
  assert.equal(g.verts.length, buildColumnGeometry(columnsOf({ rows: [CORE, E_MSL] }).columns).verts.length);
  // outlines carry every row, E dashed
  const fc = outlineFeatures(doc);
  assert.deepEqual(fc.features.map((f) => (f as { properties: { c: string } }).properties.c), ["B", "E", "E", "E"]);
  // the row says how many are outlined and why
  assert.equal(classAirspaceStatusNote(doc, r),
    "2 shelves at their FAA limits around 3 airports · 2 Class E surface areas outlined, no column (ceiling \"to the overlying airspace\" is not a height) · 1 B · 0 C · 0 D · 3 E · FAA data of 2026-12-23");
});

test("class E card: the type, the surface floor, the overlying ceiling in words, and why no column is drawn", () => {
  const doc: CaDoc = { source_date: "2026-12-23T12:04:33Z", rows: [E_OVL, E_MSL, E_EXT] };
  const c = classAirspaceCard(0, doc, U)!;
  assert.ok(c, "an outlined E area opens a card");
  assert.equal(c.title, "Nantucket Class E2");
  assert.equal(c.subtitle, "Class E airspace · Nantucket, MA");
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f.Class, "Class E to the surface (untowered airports) · surface area (E2)");
  assert.equal(f.Floor, "the surface");
  assert.match(f.Ceiling, /^up to the overlying airspace — the FAA states no height/);
  assert.match(f["Drawn in 3D"], /^its outline on the surface only: the FAA publishes no ceiling height/);
  assert.deepEqual(c.stats.map((s) => s.value), ["surface", "overlying airspace", "E"]);
  const ext = Object.fromEntries(classAirspaceCard(2, doc, U)!.facts.map((x) => [x.label, x.value]));
  assert.match(ext.Class, /extension to a Class D or E surface area \(E4\)$/);
  const m = Object.fromEntries(classAirspaceCard(1, doc, U)!.facts.map((x) => [x.label, x.value]));
  assert.equal(m.Ceiling, "2500 ft above sea level");
  assert.match(m["Drawn in 3D"], /^a column from the surface to 2500 ft/);
  assert.doesNotMatch(JSON.stringify([c, m, ext]), /NaN|undefined|null/);
  // the legend colour for E is distinct from every other class's
  assert.equal(new Set(Object.values(AIRSPACE_CLASS_COLOR)).size, 4);
});

// ── the layer, with a fake map and a manual frame loop ───────────────────────
function fakeMap(onRepaint: () => void = () => {}) {
  const layers = new Set<string>();
  const impl = {
    getCenter: () => ({ lng: -71, lat: 42 }),
    getZoom: () => 8, getPitch: () => 60, getBearing: () => 0,
    getContainer: () => ({ clientWidth: 1000, clientHeight: 800 }),
    getLayer: (id: string) => (layers.has(id) ? { id } : undefined),
    removeLayer: (id: string) => { layers.delete(id); },
    triggerRepaint: onRepaint,
  };
  return { layers, map: impl as unknown as MapLibreMap };
}
function manualLoop() {
  let clock = 1000;
  const host: FrameHost = { now: () => clock, scheduler: { request: () => 0, cancel: () => {} }, visibility: { isHidden: () => false, subscribe: () => () => {} } };
  const loop = new FrameLoop(() => host);
  return { loop, step: (ms: number, n = 1) => { for (let i = 0; i < n; i++) { clock += ms; loop.tick(clock); } } };
}

test("layer: the file is only stored; RENDER raises the columns once and fades in; torn down cleanly", () => {
  let repaints = 0, results = 0;
  const fm = fakeMap(() => { repaints++; });
  fm.layers.add(CLASS_AIRSPACE_LAYER_ID);
  const { loop, step } = manualLoop();
  const layer = new ClassAirspaceLayer({ map: fm.map, loop, onResult: () => { results++; } });
  layer.setDoc(DOC);
  assert.equal(layer.getColumns().length, 0, "stored, not drawn, until the frame loop runs (Law I)");
  step(16);
  assert.equal(layer.getColumns().length, 3);
  assert.equal(results, 1);
  step(16, 60);
  assert.equal(results, 1, "built once per landed file, never per frame");
  assert.ok(repaints > 0);
  assert.ok(layer.getAlpha() > 0.95, "faded in by a lerp, not an assignment");
  assert.equal(layer.pickAt(10, 10), null, "no pick before the first drawn frame");
  assert.equal(liveLayers().some((l) => l.id === CLASS_AIRSPACE_LAYER_ID), true);
  layer.setDoc(null);
  step(16);
  assert.equal(layer.getColumns().length, 0, "an empty file clears the columns");
  layer.dispose();
  layer.dispose();
  assert.equal(fm.layers.has(CLASS_AIRSPACE_LAYER_ID), false);
  assert.equal(liveLayers().some((l) => l.id === CLASS_AIRSPACE_LAYER_ID), false, "teardown leaves the live registry");
  layer.setDoc(DOC);
  step(16);
  assert.equal(layer.getColumns().length, 0, "a disposed layer ignores a late file");
});
