import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import { liveLayers, verifyLayerContract, fitsBudget } from "../../render/layerContract.ts";
import * as layerModule from "./classAirspaceLayer.ts";
import { ClassAirspaceLayer } from "./classAirspaceLayer.ts";
import { GAS_STRIDE, MARK_OPEN, MAX_KINDS, OPEN_TOP_M, gasGeometry } from "../airGas/gasModel.ts";
import { gasMegabytes } from "../airGas/gasRenderer.ts";
import {
  GAS_KINDS, gasShelvesOf, classAirspaceCard, classAirspaceStatusNote, columnsOf, limitM, limitWords, hoursWords, outlineFeatures,
  outlineLayerDefs, pickColumn, removeClassAirspaceOutlines, thinRing, worstCaseBytes, vramBudget, maxFeatures,
  AIRSPACE_CLASS_COLOR, AIRSPACE_CLASS_DASHED, AIRSPACE_CLASS_ORDER, isOverlyingCeiling, CLASS_AIRSPACE_BAND_CEIL_M, CLASS_AIRSPACE_BAND_FLOOR_M, CLASS_AIRSPACE_HEIGHT_NOTE,
  CLASS_AIRSPACE_LAYER_ID, CLASS_AIRSPACE_LINE_DASHED, CLASS_AIRSPACE_LINE_SOLID, CLASS_AIRSPACE_REGISTRY_ID,
  CLASS_AIRSPACE_SOURCE_ID, CLASS_AIRSPACE_URL, MAX_TOTAL_CORNERS, MAX_WALL_CORNERS, type CaDoc, type CaRow,
  CLASS_AIRSPACE_SHEET_LOD, CLASS_AIRSPACE_TRANSITION_MINZOOM, sheetKindOf, SHEET_BAND_M, SHEET_COLOR, SHEET_KIND_ORDER, MAX_SHEET_CORNERS, MAX_SHEET_RING_CORNERS, CLASS_AIRSPACE_LINE_TRANSITION, CLASS_AIRSPACE_LINE_LAYERS,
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
  assert.ok(GAS_KINDS.length <= MAX_KINDS, "every kind has its own colour on the chip");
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
  assert.equal(r.openSurface, 0);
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
  for (let k = 0; k < 5000; k++) { const a = (k / 5000) * 2 * Math.PI; big.push([-100 + Math.cos(a), 40 + Math.sin(a)]); }
  big.push(big[0]);
  const n = Math.ceil(MAX_TOTAL_CORNERS / MAX_WALL_CORNERS) + 20;
  const r = columnsOf({ rows: Array.from({ length: n }, () => row({ r: [big] })) });
  assert.equal(r.thinnedForBudget, true);
  assert.ok(r.corners <= MAX_TOTAL_CORNERS, `${r.corners} corners`);
  assert.match(classAirspaceStatusNote({ rows: [] }, r), /shelf outlines simplified to stay inside the memory budget/);
  assert.equal(columnsOf(DOC).thinnedForBudget, false);
});

test("columns: above maxFeatures the cut is counted", () => {
  const r = columnsOf({ rows: Array.from({ length: maxFeatures + 3 }, () => CORE) });
  assert.equal(r.columns.length, maxFeatures);
  assert.equal(r.capped, 3);
});

test("thinning: at most MAX_WALL_CORNERS corners, closed; a degenerate ring is dropped", () => {
  const ring = Array.from({ length: MAX_WALL_CORNERS + 200 }, (_, k) => [k * 0.001, Math.sin(k)]);
  const t = thinRing(ring);
  assert.equal(t.length, MAX_WALL_CORNERS + 1);
  assert.deepEqual(t[0], t[t.length - 1]);
  assert.deepEqual(thinRing([[0, 0], [1, 1], [0, 0]]), []);
});

test("gas: every shelf keeps every corner, its published floor and ceiling and its class colour; a raised floor is raised", () => {
  const cols = columnsOf({ rows: [CORE, RING] }).columns, shelves = gasShelvesOf(cols), g = gasGeometry(shelves);
  assert.deepEqual(shelves.map((x) => [Math.round(x.floorM), Math.round(x.ceilM!)]), [[0, 2134], [610, 2134]]);
  assert.equal(g.count, 5 * 3, "one vertex a corner, each ring's first kept twice");
  const seen = new Set<string>();
  for (let v = 0; v < g.count; v++) seen.add(`${Math.round(g.corners[v * GAS_STRIDE + 2])}-${Math.round(g.corners[v * GAS_STRIDE + 3])}`);
  assert.deepEqual([...seen].sort(), ["0-2134", "610-2134"], "no height but the published ones");
  assert.equal(GAS_KINDS[shelves[0].kind].color, AIRSPACE_CLASS_COLOR.B);
  assert.equal(new Set(["B", "C", "D"].map((c) => GAS_KINDS[AIRSPACE_CLASS_ORDER.indexOf(c as "B")].dense)).size, 1, "B, C and D count alike: darker is deeper, never another class");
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
  assert.equal(facts["Drawn in 3D"], "a see-through volume from 2000 ft to 7000 ft, with the hole the FAA's outline leaves");
  assert.match(facts.Source, /data of 2026-12-23; feature 38$/);
  assert.match(card.body, /NOT FOR NAVIGATION/);
  assert.deepEqual(card.stats.map((s) => s.value), ["2000 ft", "7000 ft", "B"]);
  const d = classAirspaceCard(2, DOC, U)!;
  assert.equal(d.title, "Bedford Class D");
  assert.match(Object.fromEntries(d.facts.map((f) => [f.label, f.value]))["Drawn in 3D"], /from the surface to 2600 ft \(from sea level up; what lies under the ground is hidden/);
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
  // an "overlying" ceiling is either a surface area (floor = the surface) or a transition-area sheet (floor above it)
  const sheetRows = doc.rows!.filter((x) => sheetKindOf(x) != null).length;
  assert.ok(sheetRows > 3000, `${sheetRows} transition areas`);
  assert.equal(r.sheets, sheetRows, "every transition area stands as a sheet");
  assert.equal(r.openSurface + r.sheets, ovl);
  assert.equal(r.columns.filter((c) => c.open).length, ovl, "and each of them is open upward, never given a top");
  assert.equal(r.sheetsThinned, false, "the real file fits the sheet budget without thinning");
  assert.equal(r.columns.length, doc.rows!.length, "every row is drawn in 3D");
  assert.equal(r.skipped, 0);
  assert.equal(outlineFeatures(doc).features.length, doc.rows!.length, "every row, E included, has its surface outline");
  assert.equal(r.thinnedForBudget, false, "the real file fits the corner budget without thinning");
  let top = 0;
  for (const c of r.columns) { top = Math.max(top, c.ceilM); assert.ok(c.floorM >= 0 && c.ceilM > c.floorM); }
  assert.equal(Math.round(top), CLASS_AIRSPACE_BAND_CEIL_M);
  // no corner of the file is thinned away: a limit is where the FAA drew it
  const corners = doc.rows!.reduce((n, x) => n + x.r.reduce((m, ring) => m + ring.length - 1, 0), 0);
  assert.equal(r.corners + r.sheetCorners, corners);
  const g = gasGeometry(gasShelvesOf(r.columns));
  assert.ok(g.tops.length > corners, "and every one of them has a top and a bottom");
  assert.ok(gasMegabytes(g.count, g.tops.length) <= vramBudget, `${gasMegabytes(g.count, g.tops.length)} MB, areas the size of a state cut smaller included`);
  for (let i = 0; i < doc.rows!.length; i += 97) assert.ok(classAirspaceCard(i, doc, U), `row ${i} opens a card`);
});

// ── Class E to the surface (open_questions ca2, first half) ────────────────
const E_OVL = row({ c: "E", et: "E2", id: "ACK", icao: "KACK", n: "NANTUCKET CLASS E2", s: undefined, city: "NANTUCKET", lo: { ref: "SFC" }, hi: { ref: "OVL" }, h: "NOTAM", r: [box(41.25, -70.06, 0.06)] });
const E_MSL = row({ c: "E", et: "E2", id: "MVY", icao: "KMVY", n: "MARTHAS VINEYARD CLASS E2", s: undefined, city: "VINEYARD HAVEN", lo: { ref: "SFC" }, hi: { ref: "MSL", ft: 2500 }, h: "NOTAM", r: [box(41.39, -70.61, 0.05)] });
const E_EXT = row({ c: "E", et: "E4", id: "ACK", icao: "KACK", n: "NANTUCKET CLASS E4", s: undefined, city: "NANTUCKET", lo: { ref: "SFC" }, hi: { ref: "OVL" }, h: "NOTAM", r: [box(41.2, -70.0, 0.02)] });

test("class E: the 'overlying airspace' ceiling is never a height — open upward, no top; a published ceiling stands", () => {
  assert.equal(limitM({ ref: "OVL" }), null);
  assert.equal(isOverlyingCeiling(E_OVL), true);
  assert.equal(isOverlyingCeiling(E_MSL), false);
  assert.deepEqual(AIRSPACE_CLASS_ORDER, ["B", "C", "D", "E"]);
  const doc: CaDoc = { source_date: "2026-12-23T12:04:33Z", summary: { airports: 3 }, rows: [CORE, E_OVL, E_MSL, E_EXT] };
  const r = columnsOf(doc);
  assert.equal(r.openSurface, 2);
  assert.equal(r.skipped, 0, "an open E area is not a failure to draw");
  assert.deepEqual(r.columns.filter((c) => !c.open).map((c) => c.i), [0, 2], "only the shelf and the E2 with a published ceiling have a top");
  assert.deepEqual(r.columns.filter((c) => c.open).map((c) => c.i), [1, 3]);
  assert.deepEqual(r.byClass, { B: 1, C: 0, D: 0, E: 3 });
  assert.ok(Math.abs(r.columns[1].ceilM - 2500 * FT) < 1e-9);
  // the OVL ceiling is allowed for Class E only: a B shelf "to the overlying airspace" is not drawable
  const bad = columnsOf({ rows: [row({ hi: { ref: "OVL" } })] });
  assert.equal(bad.skipped, 1);
  assert.equal(bad.openSurface, 0);
  // what is drawn: no ceiling for the open ones, and a mark that says so
  const shelves = gasShelvesOf(r.columns), g = gasGeometry(shelves);
  assert.deepEqual(shelves.map((x) => x.ceilM == null), [false, false, true, true]);
  for (let v = 0; v < g.count; v++) assert.equal((g.corners[v * GAS_STRIDE + 4] & MARK_OPEN) !== 0, v >= 10, "the two closed boxes first, then the two open ones");
  // outlines carry every row, E dashed
  const fc = outlineFeatures(doc);
  assert.deepEqual(fc.features.map((f) => (f as { properties: { c: string } }).properties.c), ["B", "E", "E", "E"]);
  // the row says how many are outlined and why
  assert.equal(classAirspaceStatusNote(doc, r),
    "4 shelves at their FAA limits around 3 airports · 2 Class E surface areas thinning out upward with no top (ceiling \"to the overlying airspace\" is not a height) · 1 B · 0 C · 0 D · 3 E · FAA data of 2026-12-23");
});

test("class E card: the type, the surface floor, the overlying ceiling in words, and why no top is drawn", () => {
  const doc: CaDoc = { source_date: "2026-12-23T12:04:33Z", rows: [E_OVL, E_MSL, E_EXT] };
  const c = classAirspaceCard(0, doc, U)!;
  assert.ok(c, "an outlined E area opens a card");
  assert.equal(c.title, "Nantucket Class E2");
  assert.equal(c.subtitle, "Class E airspace · Nantucket, MA");
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f.Class, "Class E to the surface (untowered airports) · surface area (E2)");
  assert.equal(f.Floor, "the surface");
  assert.match(f.Ceiling, /^up to the overlying airspace — the FAA states no height/);
  assert.match(f["Drawn in 3D"], /^its outline on the surface, see-through from there up and thinning out with no top edge: the FAA publishes no ceiling height/);
  assert.deepEqual(c.stats.map((s) => s.value), ["surface", "overlying airspace", "E"]);
  const ext = Object.fromEntries(classAirspaceCard(2, doc, U)!.facts.map((x) => [x.label, x.value]));
  assert.match(ext.Class, /extension to a Class D or E surface area \(E4\)$/);
  const m = Object.fromEntries(classAirspaceCard(1, doc, U)!.facts.map((x) => [x.label, x.value]));
  assert.equal(m.Ceiling, "2500 ft above sea level");
  assert.match(m["Drawn in 3D"], /^a see-through volume from the surface to 2500 ft/);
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

// ── Class E transition areas (open_questions ca2b): a sheet at the floor ──────
const T700 = row({ c: "E", et: "E5", id: undefined, icao: undefined, n: "ABERDEEN CLASS E5", s: undefined, city: "ABERDEEN", st: "MD",
  lo: { ref: "AGL", ft: 700, g: 7.5, gmin: 0, gmax: 105.2, gn: 60 }, hi: { ref: "OVL" }, r: [box(39.46, -76.17, 0.12)] });
const T1200 = row({ c: "E", et: "E5", id: undefined, icao: undefined, n: "SALMON CLASS E5", s: undefined, city: "SALMON", st: "ID",
  lo: { ref: "AGL", ft: 1200, g: 2102.6, gmin: 1249.1, gmax: 2589.5, gn: 44 }, hi: { ref: "OVL" }, r: [box(45.1, -113.9, 0.3)] });
const TMSL = row({ c: "E", et: "E5", id: undefined, icao: undefined, n: "RENO CLASS E5", s: undefined, city: "RENO", st: "NV",
  lo: { ref: "MSL", ft: 13100 }, hi: { ref: "OVL" }, r: [box(39.5, -119.8, 0.5)] });
const TCOL = row({ c: "E", et: "E5", id: undefined, icao: undefined, n: "PORT HEIDEN CLASS E5", s: undefined, city: "PORT HEIDEN", st: "AK",
  lo: { ref: "MSL", ft: 1200 }, hi: { ref: "MSL", ft: 14500, tni: true }, r: [box(56.96, -158.63, 0.3)] });

test("transition areas: an above-ground floor is a height only with the builder's ground read", () => {
  assert.ok(Math.abs((limitM(T700.lo) ?? 0) - (7.5 + 700 * FT)) < 1e-9);
  assert.equal(limitM({ ref: "AGL", ft: 700 }), null, "no ground read -> not a height (never drawn from sea level)");
  assert.equal(limitM({ ref: "AGL", ft: 700, g: Number.NaN }), null);
  assert.equal(sheetKindOf(T700), "700");
  assert.equal(sheetKindOf(T1200), "1200");
  assert.equal(sheetKindOf({ ...T700, lo: { ...T700.lo, ft: 2000 } }), "1200", "1,200 ft and above share a kind");
  assert.equal(sheetKindOf(TMSL), "msl");
  assert.equal(sheetKindOf(TCOL), null, "a published ceiling makes it a column, not a sheet");
  assert.equal(sheetKindOf(E_OVL), null, "a surface floor is outlined, not a sheet");
  assert.equal(sheetKindOf(CORE), null);
  assert.deepEqual([...SHEET_KIND_ORDER], ["700", "1200", "msl"]);
});

test("transition areas: open upward from the floor, no top, own corner budget; a published ceiling still stands", () => {
  const doc: CaDoc = { source_date: "2026-12-23T12:04:33Z", rows: [CORE, T700, T1200, TMSL, TCOL, E_OVL] };
  const r = columnsOf(doc);
  assert.equal(r.sheets, 3);
  assert.equal(r.openSurface, 1);
  assert.equal(r.skipped, 0);
  assert.equal(r.columns.length, 6, "CORE + 3 sheets + Port Heiden's column + the surface area");
  assert.deepEqual(r.byClass, { B: 1, C: 0, D: 0, E: 5 });
  const sheets = r.columns.filter((c) => c.sheet);
  assert.deepEqual(sheets.map((c) => c.sheet), ["700", "1200", "msl"]);
  for (const c of sheets) assert.ok(Math.abs(c.ceilM - c.floorM - SHEET_BAND_M) < 1e-9);
  assert.ok(Math.abs(sheets[1].floorM - (2102.6 + 1200 * FT)) < 1e-9);
  assert.ok(Math.abs(sheets[2].floorM - 13100 * FT) < 1e-9);
  const col = r.columns.find((c) => c.i === 4)!;
  assert.equal(col.sheet, undefined);
  assert.ok(Math.abs(col.ceilM - 14500 * FT) < 1e-9);
  assert.equal(r.corners, 4 + 4, "sheet corners never count against the wall budget");
  assert.equal(r.sheetCorners, 16, "the open areas' own budget: three sheets and the surface area");
  for (const c of r.columns) assert.ok(c.ceilM <= CLASS_AIRSPACE_BAND_CEIL_M);
  // what is drawn: from the published floor, in its floor kind's colour, with no ceiling, thinning from the floor up
  const [t700] = gasShelvesOf([sheets[0]]);
  assert.deepEqual([t700.floorM, t700.ceilM, t700.thinM, t700.faint], [sheets[0].floorM, null, sheets[0].floorM, true]);
  assert.equal(GAS_KINDS[t700.kind].color, SHEET_COLOR["700"]);
  const g = gasGeometry([t700]);
  assert.equal(g.corners[2], Math.fround(sheets[0].floorM));
  assert.equal(g.corners[3], Math.fround(sheets[0].floorM + OPEN_TOP_M), "it ends where nothing of it is left to see");
  // a surface area with no ceiling begins to thin at the ground read for the area round it, never at the sea under a mountain airport
  const high = { ...E_OVL, r: [box(45.1, -113.9, 0.05)] };
  assert.equal(columnsOf({ rows: [T1200, high] }).columns.find((c) => c.i === 1)!.thinM, 2102.6);
  assert.equal(columnsOf({ rows: [high] }).columns[0].thinM, 0);
  // a sheet is pickable inside its outline; a smaller shelf inside it wins
  const project = (lon: number, lat: number) => ({ x: (lon + 77) * 1000, y: (40 - lat) * 1000 });
  assert.equal(r.columns[pickColumn(r.columns, project, (-76.17 + 0.1 + 77) * 1000, (40 - 39.46) * 1000)].sheet, "700");
});

test("transition areas: over the sheet budget sheets thin, walls do not; the row says so", () => {
  const big: number[][] = [];
  for (let k = 0; k < 5000; k++) { const a = (k / 5000) * 2 * Math.PI; big.push([-100 + Math.cos(a), 40 + Math.sin(a)]); }
  big.push(big[0]);
  const n = Math.ceil(MAX_SHEET_CORNERS / MAX_SHEET_RING_CORNERS) + 20;
  const r = columnsOf({ rows: [CORE, ...Array.from({ length: n }, () => ({ ...T700, r: [big] }))] });
  assert.equal(r.sheetsThinned, true);
  assert.equal(r.thinnedForBudget, false, "the B/C/D walls keep their corners");
  assert.ok(r.sheetCorners <= MAX_SHEET_CORNERS, `${r.sheetCorners} sheet corners`);
  assert.equal(r.corners, 4);
  assert.match(classAirspaceStatusNote({ rows: [] }, r), /Class E areas without a ceiling simplified to stay inside the memory budget/);
});

test("transition areas: outlined thin on the surface as class T with the floor kind; never on the B/C or D/E layers", () => {
  const fc = outlineFeatures({ rows: [CORE, T700, T1200, TMSL, E_OVL] });
  assert.deepEqual(fc.features.map((f) => (f as { properties: unknown }).properties),
    [{ i: 0, c: "B" }, { i: 1, c: "T", k: "700" }, { i: 2, c: "T", k: "1200" }, { i: 3, c: "T", k: "msl" }, { i: 4, c: "E" }]);
  const defs = outlineLayerDefs() as Array<{ id: string; filter: unknown; paint: Record<string, unknown> }>;
  assert.deepEqual(defs.map((d) => d.id), [...CLASS_AIRSPACE_LINE_LAYERS]);
  const t = defs.find((d) => d.id === CLASS_AIRSPACE_LINE_TRANSITION)!;
  assert.deepEqual(t.filter, ["==", ["get", "c"], "T"]);
  assert.equal((t as { minzoom?: number }).minzoom, CLASS_AIRSPACE_TRANSITION_MINZOOM, "transition outlines start at a regional zoom (e5a)");
  for (const d of defs.filter((x) => x.id !== CLASS_AIRSPACE_LINE_TRANSITION)) assert.equal((d as { minzoom?: number }).minzoom, undefined, `${d.id} keeps every zoom`);
  assert.equal(t.paint["line-dasharray"], undefined);
  assert.deepEqual(t.paint["line-color"], ["match", ["get", "k"], "1200", SHEET_COLOR["1200"], "msl", SHEET_COLOR.msl, SHEET_COLOR["700"]]);
  // the teardown removes the transition layer too
  const layers = new Set<string>([...CLASS_AIRSPACE_LINE_LAYERS]);
  removeClassAirspaceOutlines({ getLayer: (id) => (layers.has(id) ? {} : undefined), removeLayer: (id) => { layers.delete(id); }, getSource: () => undefined, removeSource: () => {} });
  assert.equal(layers.size, 0);
  // the legend colours are apart from every class colour
  for (const c of Object.values(SHEET_COLOR)) assert.ok(!Object.values(AIRSPACE_CLASS_COLOR).includes(c));
});

test("transition areas: the row counts the sheets; the card says the floor is drawn level from the median ground, with its range", () => {
  const doc: CaDoc = { source_date: "2026-12-23T12:04:33Z", summary: { airports: 1, dropped: { ground_not_read: 2 } }, rows: [CORE, T700, T1200, TMSL, TCOL] };
  const r = columnsOf(doc);
  assert.equal(classAirspaceStatusNote(doc, r),
    "5 shelves at their FAA limits around 1 airport · 3 transition areas thinning out above their floor (from the median ground under each; outlines shown from a regional view in, the fill only from close enough for that height to be seen) · 1 B · 0 C · 0 D · 4 E · FAA data of 2026-12-23 · 2 transition areas left out: the ground under it could not be read");
  const c = classAirspaceCard(2, doc, U)!;
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(c.title, "Salmon Class E5");
  assert.equal(f.Class, "Class E · transition area (E5): its floor is above the ground");
  assert.equal(f.Floor, `1200 ft above the ground — drawn at ${Math.round((2102.6 + 1200 * FT) / FT)} ft above sea level: the terrain model's median ground under the area (${Math.round(2102.6 / FT)} ft) + 1200 ft; the ground under it runs from ${Math.round(1249.1 / FT)} ft to ${Math.round(2589.5 / FT)} ft above sea level, so the real floor rises and falls with it`);
  assert.match(f.Ceiling, /^up to the overlying airspace/);
  assert.match(f["Drawn in 3D"], /^see-through from its floor .* up, thinning out with no top edge: the ceiling is the overlying airspace, which the FAA states as no height\. The floor is drawn level, from the median ground under the area$/);
  assert.deepEqual(c.stats.map((s) => s.value), ["1200 ft above ground", "overlying airspace", "E"]);
  const msl = Object.fromEntries(classAirspaceCard(3, doc, U)!.facts.map((x) => [x.label, x.value]));
  assert.equal(msl.Floor, "13100 ft above sea level");
  assert.match(msl["Drawn in 3D"], /^see-through from its floor \(13100 ft above sea level\) up, thinning out with no top edge: .*no height$/);
  const col = Object.fromEntries(classAirspaceCard(4, doc, U)!.facts.map((x) => [x.label, x.value]));
  assert.equal(col.Class, "Class E · transition area (E5): its floor is above the ground", "never 'to the surface' for an E5");
  assert.match(col["Drawn in 3D"], /^a see-through volume from 1200 ft to 14500 ft/);
  // an above-ground floor without its ground read opens no card
  assert.equal(classAirspaceCard(0, { rows: [{ ...T700, lo: { ref: "AGL", ft: 700 } }] }, U), null);
  assert.doesNotMatch(JSON.stringify(c), /NaN|undefined|null/);
});

// ── the sheets' own camera-height envelope (open_questions e5a, 2026-12-29) ──
test("sheet envelope: sheets fade out far up and back in close; B/C/D walls never do", () => {
  let altM = 270_000; // the harness's NYC regional view, about 270 km up
  const fm = fakeMap();
  (fm.map as unknown as { transform: { getCameraAltitude: () => number } }).transform = { getCameraAltitude: () => altM };
  const { loop, step } = manualLoop();
  const layer = new ClassAirspaceLayer({ map: fm.map, loop });
  layer.setDoc({ ...DOC, rows: [CORE, RING, DEE, T700, T1200] });
  step(16, 80);
  assert.deepEqual(gasShelvesOf(layer.getColumns()).map((x) => x.faint), [false, false, false, true, true], "only the two transition areas fade with the envelope");
  assert.ok(layer.getSheetAlpha() > 0.95, "close in, every sheet shows");
  assert.ok(layer.getAlpha() > 0.95);
  altM = 7_200_000; // a whole-CONUS view
  step(16, 120);
  assert.equal(layer.getSheetAlpha(), 0, "far up, the sheets are not drawn at all");
  assert.ok(layer.getAlpha() > 0.95, "the walls keep the layer's opacity");
  assert.equal(layer.getColumns().length, 5, "nothing is dropped from the data: a render choice only");
  altM = (CLASS_AIRSPACE_SHEET_LOD.camMaxKm - CLASS_AIRSPACE_SHEET_LOD.fadeBandKm / 2) * 1000;
  step(16, 80);
  assert.ok(Math.abs(layer.getSheetAlpha() - 0.5) < 0.02, `inside the fade band the sheets are half drawn (${layer.getSheetAlpha()})`);
  altM = 100_000;
  step(16, 2);
  const mid = layer.getSheetAlpha();
  assert.ok(mid > 0.5 && mid < 0.99, "back in, the sheets come back by a lerp, not a pop");
  step(16, 80);
  assert.ok(layer.getSheetAlpha() > 0.95);
  layer.dispose();
  assert.equal(layer.getSheetAlpha(), 0);
});

test("sheet envelope: the bounds follow from a 700 ft (213 m) height under a pixel, and the NYC view keeps the sheets", () => {
  const { camMaxKm, fadeBandKm } = CLASS_AIRSPACE_SHEET_LOD;
  // top-down metres per pixel at a camera height H in a 900 px tall window: H / (0.5 x 900 / tan(fov / 2))
  const mPerPx = (km: number) => (km * 1000) / (0.5 * 900 / Math.tan((36.87 / 2) * Math.PI / 180));
  assert.ok(213 / mPerPx(camMaxKm - fadeBandKm) < 0.75, "the fade starts where 213 m is under 0.75 px");
  assert.ok(213 / mPerPx(camMaxKm) < 0.5, "fully hidden only where 213 m is under 0.5 px");
  assert.ok(camMaxKm - fadeBandKm > 300, "the NYC regional view (about 270 km up) keeps every sheet at full strength");
  // the outlines start at zoom 6, below the NYC view's 7.2 and above a whole-CONUS 3.3, and before the sheets do:
  // at zoom 6 and 40 deg N the camera is about 1,300 km up, over the sheets' 600 km bound
  assert.ok(CLASS_AIRSPACE_TRANSITION_MINZOOM > 3.3 && CLASS_AIRSPACE_TRANSITION_MINZOOM < 7.2);
  const camKmAtZoom = (z: number) => (78271.51696 * Math.cos(40 * Math.PI / 180) / 2 ** z) * (0.5 * 900 / Math.tan((36.87 / 2) * Math.PI / 180)) / 1000;
  assert.ok(camKmAtZoom(CLASS_AIRSPACE_TRANSITION_MINZOOM) > camMaxKm, "an outline is never hidden where its sheet shows");
});
