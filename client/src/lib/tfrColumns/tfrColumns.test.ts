import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import { liveLayers, verifyLayerContract, fitsBudget } from "../../render/layerContract.ts";
import * as layerModule from "./tfrColumnLayer.ts";
import { TfrColumnLayer, GROUND_CHECK_MS, GROUND_WAIT_MS } from "./tfrColumnLayer.ts";
import { VOLUME_STRIDE } from "../volume/volumeRenderer.ts";
import { parseFlightRestrictions, RESTRICTION_KIND_COLOR, type FlightRestriction } from "../air/flightRestrictions.ts";
import {
  areaCentre, buildColumnGeometry, columnFact, columnsOf, TFR_GROUND_SOURCE, columnStatusNote, limitHeight, pickColumn, rimHeightM, thinRing, worstCaseBytes,
  MAX_WALL_CORNERS, TFR_BAND_CEIL_M, TFR_BAND_FLOOR_M, TFR_COLUMN_LAYER_ID, TFR_COLUMN_STRIDE, TFR_HEIGHT_NOTE, TFR_REGISTRY_ID,
  maxFeatures, vramBudget,
} from "./tfrColumnModel.ts";
import type { Map as MapLibreMap } from "maplibre-gl";

const NOW = Date.UTC(2026, 11, 22, 20);
const H = 3600_000;
const box = (lat: number, lon: number, d = 0.3) => [[lat, lon], [lat, lon + d], [lat + d, lon + d], [lat + d, lon], [lat, lon]];
// rows in the shape /api/data/swim/notam/tfrs serves (server/faaTfrList.ts FaaTfrRow; values read 2026-12-22)
const listRow = (num: string, rings: number[][][], areas: unknown[], type = "SECURITY", text = "PURSUANT TO 14 CFR 99.7 SPECIAL SECURITY INSTRUCTIONS", start = NOW - H) => ({
  id: `FAA:${num}`, source: "faa_list", citation: `FDC ${num}`, classification: "FDC", series: null, number: num, year: null, type: null, qcode: null, scenario: null,
  location: "ZJX", issued: NOW - 2 * H, start, end: NOW + 48 * H, minFl: null, maxFl: null, center: null, radiusNm: null, text,
  geometry: { kind: "polygon", from: "faa_list", rings }, faa: { type, rule: "99.7", place: "MAYPORT, FLORIDA", areas_without_outline: 0, areas },
});
const ft = (value: number, ref: "ALT" | "HEI" | "STD" | null = "ALT") => ({ value, uom: "FT", ref });
const fl = (value: number) => ({ value, uom: "FL", ref: "ALT" });
const area = (name: string, lower: unknown, upper: unknown) => ({ name, lower, upper, scheduled: false });

const MAYPORT = listRow("6/4823", [box(30.2, -81.6), box(30.6, -81.6), box(30.9, -81.5)], [
  area("Area A", ft(0, "HEI"), ft(2500)), area("Area B", ft(1700), ft(14000)), area("Area C", ft(2500), fl(180)),
]);
const DISNEY = listRow("6/6924", [box(28.3, -81.6, 0.1)], [area("Disney", ft(0, "HEI"), ft(3000, "HEI"))]);
// a notice where one area had no outline: 2 areas, 1 ring -> cannot be paired
const UNPAIRED = listRow("6/2481", [box(64.2, -149.2)], [area("A", ft(1500, "HEI"), fl(430)), area("B", fl(320), fl(430))]);
const NOLIMIT = listRow("6/0001", [box(40, -100)], [area("X", null, ft(5000))]);
const UPSIDE = listRow("6/0002", [box(41, -100)], [area("Y", ft(5000), ft(5000))]);
const LATER = listRow("6/0003", [box(42, -100)], [area("Z", ft(0, "HEI"), ft(400, "HEI"))], "HAZARDS", "PURSUANT TO 14 CFR SECTION 91.137(A)(2)", NOW + 3 * H);
const FEED = {
  id: "LDZL:A4134/2026", series: "A", number: "4134", year: "2026", type: "N", classification: "INTL", location: "LDZL", qcode: "QRTCA", scenario: null,
  issued: NOW - H, start: NOW - H, end: NOW + 9 * H, minFl: 0, maxFl: 999, center: [45.8, 15.95], radiusNm: 20, text: "TEMPORARY RESERVED AREA",
  geometry: { kind: "circle", center: [45.8, 15.95], radiusNm: 20, approximate: true },
};
function rowsOf(tfrs: unknown[]): FlightRestriction[] {
  const v = parseFlightRestrictions({ at: NOW, tfrs, stats: {}, feed: { connected: true, last_message_at: NOW } });
  assert.ok(v, "the route's shape parses");
  return v!.rows;
}
const U = { meters: (m: number) => `${Math.round(m)} m`, km: (km: number) => `${km} km` };

test("contract: Law IV caps and teardown declared; the worst case fits the budget", () => {
  assert.deepEqual(verifyLayerContract("tfrColumns", { maxFeatures: layerModule.maxFeatures, vramBudget: layerModule.vramBudget, dispose: () => {} }), []);
  assert.ok(fitsBudget(worstCaseBytes(), vramBudget), `worst case ${worstCaseBytes()} B must fit ${vramBudget} MB`);
  assert.equal(TFR_COLUMN_STRIDE, VOLUME_STRIDE, "the shared volume renderer's vertex layout");
});

test("limits: each FAA reference becomes a height one way only; feet with no reference is not a height", () => {
  assert.deepEqual(limitHeight(ft(0, "HEI") as never), { m: 0, aboveGround: false, fl: false }, "0 is the surface whatever the reference");
  assert.deepEqual(limitHeight(ft(4000) as never), { m: 4000 * 0.3048, aboveGround: false, fl: false });
  assert.deepEqual(limitHeight(ft(3000, "HEI") as never), { m: 3000 * 0.3048, aboveGround: true, fl: false }, "above the ground: flagged, drawn above sea level");
  assert.deepEqual(limitHeight(fl(180) as never), { m: 180 * 30.48, aboveGround: false, fl: true });
  assert.equal(limitHeight(ft(4000, null) as never), null);
  assert.equal(limitHeight(null), null);
  assert.equal(limitHeight({ value: -1, uom: "FT", ref: "ALT" }), null);
});

test("columns: one per FAA-list area at its published limits; everything else flat and counted", () => {
  const r = columnsOf(rowsOf([MAYPORT, DISNEY, UNPAIRED, NOLIMIT, UPSIDE, FEED]));
  assert.equal(r.columns.length, 4, "Mayport's three areas and Disney");
  assert.equal(r.unpairedRows, 1, "two areas, one outline: never guessed which area the outline is");
  assert.equal(r.flatAreas, 2, "a missing limit and a ceiling not above its floor");
  assert.equal(r.feedRows, 1, "a feed row has index levels only");
  assert.equal(r.aboveGround, 1, "Disney's 3,000 ft above the ground (Mayport A's floor is the surface)");
  const [a, b, c] = r.columns;
  assert.deepEqual([a.area, a.floorM, a.ceilM], [0, 0, 2500 * 0.3048]);
  assert.deepEqual([b.area, b.floorM, b.ceilM], [1, 1700 * 0.3048, 14000 * 0.3048]);
  assert.deepEqual([c.floorM, c.ceilM, c.ceilFl], [2500 * 0.3048, 180 * 30.48, true]);
  // the area's own outline, not its neighbour's: Mayport's second ring starts at lat 30.6
  assert.equal(b.ring[0][1], 30.6);
  assert.equal(b.ring[0][0], -81.6, "GeoJSON order [lon, lat]");
  const d = r.columns[3];
  assert.equal(d.ceilAboveGround, true);
});

test("columns: every drawn height lies inside the registry band; a ceiling above it is drawn at the top and flagged", () => {
  const high = listRow("6/0004", [box(43, -100)], [area("H", fl(450), fl(650))]);
  const r = columnsOf(rowsOf([MAYPORT, DISNEY, high]));
  for (const c of r.columns) {
    assert.ok(c.floorM >= TFR_BAND_FLOOR_M && c.ceilM <= TFR_BAND_CEIL_M, `${c.notice} ${c.floorM}-${c.ceilM}`);
  }
  const h = r.columns.find((c) => c.notice === "FDC 6/0004")!;
  assert.equal(h.ceilClamped, true);
  assert.equal(h.ceilM, TFR_BAND_CEIL_M);
});

test("columns: above the cap the restrictions in force are kept first and the cut is counted", () => {
  const many = [];
  for (let i = 0; i < maxFeatures + 5; i++) {
    many.push(listRow(`6/${String(1000 + i)}`, [box(30 + (i % 50) * 0.5, -100 + Math.floor(i / 50))], [area("A", ft(0, "HEI"), ft(1000))],
      "SECURITY", "PURSUANT TO 14 CFR 99.7", i < 5 ? NOW + 3 * H : NOW - H));
  }
  const r = columnsOf(rowsOf(many));
  assert.equal(r.columns.length, maxFeatures);
  assert.equal(r.capped, 5);
  assert.ok(r.columns.every((c) => c.inForce));
});

test("thinning: a long outline keeps at most MAX_WALL_CORNERS corners and stays closed", () => {
  const long: Array<[number, number]> = [];
  for (let i = 0; i < 300; i++) long.push([Math.cos(i / 300 * 2 * Math.PI), Math.sin(i / 300 * 2 * Math.PI)]);
  long.push(long[0]);
  const t = thinRing(long);
  assert.equal(t.length, MAX_WALL_CORNERS + 1);
  assert.deepEqual(t[0], t[t.length - 1]);
  const short = thinRing([[0, 0], [1, 0], [1, 1], [0, 0]]);
  assert.equal(short.length, 4);
});

test("geometry: walls from floor to ceiling, a rim at the ceiling, a floor rim only when the floor is raised", () => {
  const r = columnsOf(rowsOf([MAYPORT]));
  const g = buildColumnGeometry(r.columns);
  assert.equal(g.verts.length % TFR_COLUMN_STRIDE, 0);
  const nv = g.verts.length / TFR_COLUMN_STRIDE;
  for (const i of g.indices) assert.ok(i < nv, "no index past the vertices");
  // area A (surface floor): 4 edges x (wall + ceiling rim) x 4 verts; B and C (raised): 4 edges x 3 quads x 4
  assert.equal(nv, 4 * 2 * 4 + 2 * 4 * 3 * 4);
  const heights = new Set<number>();
  for (let i = 0; i < g.verts.length; i += TFR_COLUMN_STRIDE) {
    heights.add(g.verts[i + 2]);
    assert.ok(g.verts[i] >= 0 && g.verts[i] <= 1 && g.verts[i + 1] >= 0 && g.verts[i + 1] <= 1, "mercator 0..1");
  }
  const A = r.columns[0];
  assert.ok(heights.has(Math.fround(A.floorM)) && heights.has(Math.fround(A.ceilM)) && heights.has(Math.fround(A.ceilM - rimHeightM(A))));
  const maxH = Math.max(...heights), minH = Math.min(...heights);
  assert.equal(minH, 0);
  assert.equal(maxH, Math.fround(180 * 30.48), "nothing drawn above the highest published limit");
  // colour = the kind's legend colour; the wall is fainter at the floor than at the ceiling
  const n = parseInt(RESTRICTION_KIND_COLOR.security.slice(1), 16);
  assert.ok(Math.abs(g.verts[3] - ((n >> 16) & 255) / 255) < 1e-6);
  assert.ok(g.verts[6] < g.verts[2 * TFR_COLUMN_STRIDE + 6], "floor corner fainter than ceiling corner");
});

test("geometry: a restriction not yet in force is drawn at half strength", () => {
  const now = columnsOf(rowsOf([DISNEY])).columns;
  const later = columnsOf(rowsOf([LATER])).columns;
  assert.equal(later[0].inForce, false);
  const a = buildColumnGeometry(now).verts, b = buildColumnGeometry(later).verts;
  assert.ok(Math.abs(b[2 * TFR_COLUMN_STRIDE + 6] * 2 - a[2 * TFR_COLUMN_STRIDE + 6]) < 1e-6);
});

test("pick: a tap inside a projected ceiling picks it; nested -> the smaller; behind the camera -> none", () => {
  const big = listRow("6/0010", [box(30, -100, 1)], [area("big", ft(0, "HEI"), ft(5000))]);
  const small = listRow("6/0011", [box(30.4, -99.6, 0.2)], [area("small", ft(0, "HEI"), ft(5000))]);
  const cols = columnsOf(rowsOf([big, small])).columns;
  const project = (lon: number, lat: number) => ({ x: (lon + 100) * 100, y: (31 - lat) * 100 });
  assert.equal(pickColumn(cols, project, 50, 50), 1, "inside both: the smaller, more specific area");
  assert.equal(pickColumn(cols, project, 10, 90), 0);
  assert.equal(pickColumn(cols, project, 500, 500), -1);
  assert.equal(pickColumn(cols, () => null, 50, 50), -1);
});

test("words: the row counts what stands and what stays flat; the card says how each limit is drawn", () => {
  const rows = rowsOf([MAYPORT, DISNEY, UNPAIRED, NOLIMIT, FEED]);
  const r = columnsOf(rows);
  assert.equal(columnStatusNote(r),
    "4 areas at their FAA limits · 1 with an above-ground limit drawn from sea level · 1 area flat (limits not drawable) · 1 notice flat (areas and outlines not paired) · 1 feed notice flat (index levels only)");
  assert.equal(columnStatusNote(columnsOf([])), "0 areas at their FAA limits");
  const disney = columnFact(rows.find((x) => x.id === "FAA:6/6924")!, r.columns, U);
  assert.equal(disney.label, "Drawn in 3D");
  assert.match(disney.value, /^a column from the surface to 914 m \(above the ground, drawn above sea level\)\. A limit above the ground is drawn above sea level/);
  const may = columnFact(rows.find((x) => x.id === "FAA:6/4823")!, r.columns, U);
  assert.match(may.value, /^3 columns: Area A the surface to 762 m; Area B 518 m to 4267 m; Area C 762 m to 5486 m \(flight level, at standard pressure\)$/);
  assert.match(columnFact(rows.find((x) => x.id === "FAA:6/2481")!, r.columns, U).value, /^flat on the surface/);
  assert.match(columnFact(rows.find((x) => x.id === "LDZL:A4134/2026")!, r.columns, U).value, /index levels/);
  for (const s of [disney.value, may.value]) assert.doesNotMatch(s, /NaN|undefined|null/);
});

test("registry: the band is held equal, its note says what is drawn and the old 'flat for now' wording is gone", () => {
  const reg = JSON.parse(readFileSync(new URL("../../../../datacore/layers.json", import.meta.url), "utf8"));
  const row = reg.layers.find((l: { id: string }) => l.id === TFR_REGISTRY_ID);
  assert.ok(row);
  assert.equal(row.band.id, "low_airspace");
  assert.equal(row.band.floorM, TFR_BAND_FLOOR_M);
  assert.equal(row.band.ceilM, TFR_BAND_CEIL_M);
  assert.equal(row.band.note, TFR_HEIGHT_NOTE);
  assert.doesNotMatch(row.band.note, /for now/);
  assert.equal(row.kind, "raw");
});

// ── the layer, with a fake map and a manual frame loop ───────────────────────
function fakeMap(onRepaint: () => void = () => {}) {
  const layers = new Set<string>();
  const impl = {
    getCenter: () => ({ lng: -81, lat: 30 }),
    getZoom: () => 7, getPitch: () => 60, getBearing: () => 0,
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

test("layer: rows are only stored; RENDER raises the columns and fades in; torn down cleanly", () => {
  let repaints = 0;
  const fm = fakeMap(() => { repaints++; });
  fm.layers.add(TFR_COLUMN_LAYER_ID);
  const { loop, step } = manualLoop();
  const layer = new TfrColumnLayer({ map: fm.map, loop });
  layer.setRows(rowsOf([MAYPORT, FEED]));
  assert.equal(layer.getColumns().length, 0, "stored, not drawn, until the frame loop runs (Law I)");
  step(16);
  assert.equal(layer.getColumns().length, 3);
  assert.equal(layer.getResult().feedRows, 1);
  assert.ok(repaints > 0);
  step(16, 60);
  assert.ok(layer.getAlpha() > 0.95, "faded in by a lerp, not an assignment");
  assert.equal(layer.pickAt(10, 10), null, "no pick before the first drawn frame");
  assert.equal(layer.screenPointAt(0, 100), null);
  assert.equal(liveLayers().some((l) => l.id === TFR_COLUMN_LAYER_ID), true);
  layer.setRows([]);
  step(16);
  assert.equal(layer.getColumns().length, 0, "an empty answer clears the columns, never leaves the old ones up");
  layer.dispose();
  layer.dispose();
  assert.equal(fm.layers.has(TFR_COLUMN_LAYER_ID), false);
  assert.equal(liveLayers().some((l) => l.id === TFR_COLUMN_LAYER_ID), false, "teardown leaves the live registry");
  layer.setRows(rowsOf([MAYPORT]));
  step(16);
  assert.equal(layer.getColumns().length, 0, "a disposed layer ignores late rows");
});

// ── ground under above-ground limits (open_questions tc1) ───────────────────
// Belgrade MT, read 2026-12-23: three areas, the surface to 4,999 ft above the ground
const BELGRADE = listRow("6/4981", [box(45.7, -111.2, 0.1)], [area("A5", ft(0, "HEI"), ft(4999, "HEI"))]);
// an above-ground CEILING over a sea-level floor: flat without the ground, a column with it
const HEI_OVER_ALT = listRow("6/0020", [box(39.5, -105.0, 0.1)], [area("D", ft(6000), ft(1000, "HEI"))]);
// above-ground floor and ceiling (Clear AK's Area E shape)
const BOTH_HEI = listRow("6/0021", [box(64.3, -149.1, 0.1)], [area("E", ft(1000, "HEI"), ft(2600, "HEI"))]);

test("ground: areaCentre is the outline's vertex mean, the closing point counted once", () => {
  assert.deepEqual(areaCentre([[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]), [1, 1]);
  assert.deepEqual(areaCentre([[0, 0], [2, 0], [2, 2], [0, 2]]), [1, 1], "an open ring too");
  assert.equal(areaCentre([]), null);
});

test("ground: an above-ground limit stands on the measured ground; every other limit is untouched", () => {
  const reads: Array<[number, number]> = [];
  const ground = (lon: number, lat: number) => { reads.push([lon, lat]); return 1350; };
  const rows = rowsOf([MAYPORT, BELGRADE, BOTH_HEI]);
  const plain = columnsOf(rows), r = columnsOf(rows, ground);
  // Mayport (a surface floor, ALT and FL limits) is drawn exactly as without the ground, and asks for none
  const may = (x: typeof r) => x.columns.filter((c) => c.notice === "FDC 6/4823");
  assert.equal(may(r).length, 3);
  may(r).forEach((c, k) => assert.deepEqual([c.floorM, c.ceilM, c.groundM], [may(plain)[k].floorM, may(plain)[k].ceilM, null]));
  const bel = r.columns.find((c) => c.notice === "FDC 6/4981")!;
  assert.equal(bel.floorM, 0, "the surface stays the drawn ground");
  assert.equal(bel.ceilM, 1350 + 4999 * 0.3048, "4,999 ft above a 1,350 m ground");
  assert.equal(bel.groundM, 1350);
  const e = r.columns.find((c) => c.notice === "FDC 6/0021")!;
  assert.deepEqual([e.floorM, e.ceilM], [1350 + 1000 * 0.3048, 1350 + 2600 * 0.3048], "both limits on the same ground");
  assert.equal(reads.length, 2, "one ground read per area with an above-ground limit, none for the others");
  assert.ok(reads.some(([lo, la]) => Math.abs(lo + 111.15) < 1e-9 && Math.abs(la - 45.75) < 1e-9), `read at the area's centre (${JSON.stringify(reads)})`);
  assert.deepEqual([r.onGround, r.aboveGround, r.groundNeeded.length, r.groundAsked], [2, 0, 0, true]);
  for (const c of r.columns) assert.ok(c.floorM >= TFR_BAND_FLOOR_M && c.ceilM <= TFR_BAND_CEIL_M);
});

test("ground: not read yet -> drawn from sea level, flagged and listed for the read; below sea level counts as 0", () => {
  const rows = rowsOf([BELGRADE, HEI_OVER_ALT]);
  const r = columnsOf(rows, () => null);
  assert.equal(r.columns.length, 1, "6,000 ft ALT to 1,000 ft above an unread ground is not a column");
  assert.equal(r.columns[0].ceilM, 4999 * 0.3048);
  assert.equal(r.columns[0].groundM, null);
  assert.equal(r.flatAreas, 1);
  assert.deepEqual([r.aboveGround, r.onGround], [1, 0]);
  assert.equal(r.groundNeeded.length, 2, "both areas are asked for, the flat one included");
  const withGround = columnsOf(rows, () => 1700);
  const d = withGround.columns.find((c) => c.notice === "FDC 6/0020")!;
  assert.ok(d, "on a 1,700 m ground the 1,000 ft-above ceiling clears the 6,000 ft floor");
  assert.deepEqual([d.floorM, d.ceilM], [6000 * 0.3048, 1700 + 1000 * 0.3048]);
  assert.equal(withGround.flatAreas, 0);
  const sea = columnsOf(rowsOf([BELGRADE]), () => -40).columns[0];
  assert.deepEqual([sea.groundM, sea.ceilM], [0, 4999 * 0.3048], "over water the ground is the sea");
  const bad = columnsOf(rowsOf([BELGRADE]), () => NaN);
  assert.deepEqual([bad.columns[0].groundM, bad.aboveGround, bad.groundNeeded.length], [null, 1, 1], "a non-number is not a ground");
});

test("ground words: the row and the card say which limits stand on the measured ground", () => {
  const rows = rowsOf([BELGRADE, DISNEY]);
  const ground = (lon: number) => (lon < -100 ? 1350 : null); // Belgrade read, Disney not yet
  const r = columnsOf(rows, ground);
  assert.equal(columnStatusNote(r),
    "2 areas at their FAA limits · 1 with an above-ground limit on the measured ground · 1 with an above-ground limit drawn from sea level (ground not read yet)");
  const bel = columnFact(rows.find((x) => x.id === "FAA:6/4981")!, r.columns, U);
  assert.equal(bel.value,
    `a column from the surface to 2874 m (1524 m above a measured ground of 1350 m). A limit above the ground stands on the ground measured by ${TFR_GROUND_SOURCE}; across a large area the real ground varies`);
  const dis = columnFact(rows.find((x) => x.id === "FAA:6/6924")!, r.columns, U);
  assert.match(dis.value, /drawn above sea level\)\. A limit above the ground is drawn above sea level/, "the unread one keeps its caveat");
  assert.doesNotMatch(dis.value, /measured ground/);
  for (const s of [bel.value, dis.value]) assert.doesNotMatch(s, /NaN|undefined|null/);
});

test("ground layer: asks once for the missing ground, rebuilds once when it lands, gives up after the wait", () => {
  const fm = fakeMap();
  const { loop, step } = manualLoop();
  let g: number | null = null;
  const asked: Array<Array<{ lon: number; lat: number }>> = [];
  const results: number[] = [];
  const layer = new TfrColumnLayer({ map: fm.map, loop, ground: () => g, prefetch: (p) => { asked.push([...p]); },
    onResult: (r) => { results.push(r.onGround); } });
  layer.setRows(rowsOf([BELGRADE, MAYPORT]));
  assert.equal(asked.length, 0, "stored only: no read before the frame loop runs");
  step(16);
  assert.equal(asked.length, 1, "one ask per landed answer");
  assert.equal(asked[0].length, 1, "only the area that needs ground");
  assert.ok(Math.abs(asked[0][0].lon + 111.15) < 1e-9 && Math.abs(asked[0][0].lat - 45.75) < 1e-9);
  assert.deepEqual(results, [0]);
  assert.equal(layer.getColumns().find((c) => c.notice === "FDC 6/4981")!.ceilM, 4999 * 0.3048, "from sea level until read");
  step(16, Math.ceil(GROUND_CHECK_MS / 16) + 1);
  assert.deepEqual(results, [0], "no rebuild while the ground is still missing");
  g = 1350;
  step(16, Math.ceil(GROUND_CHECK_MS / 16) + 1);
  assert.deepEqual(results, [0, 1], "rebuilt once the ground answered");
  assert.equal(layer.getColumns().find((c) => c.notice === "FDC 6/4981")!.ceilM, 1350 + 4999 * 0.3048);
  step(16, Math.ceil(GROUND_CHECK_MS / 16) * 3);
  assert.deepEqual(results, [0, 1], "nothing left to read: no further rebuilds");
  assert.equal(asked.length, 1);
  // a tile that never answers: re-read only for GROUND_WAIT_MS, then left flagged
  g = null;
  let reads = 0;
  const layer2 = new TfrColumnLayer({ map: fm.map, loop, ground: () => { reads++; return null; }, prefetch: () => {} });
  layer2.setRows(rowsOf([BELGRADE]));
  step(16);
  step(100, Math.ceil(GROUND_WAIT_MS / 100) + 50);
  const after = reads;
  step(100, 50);
  assert.equal(reads, after, "stops re-reading after the wait");
  assert.ok(after <= GROUND_WAIT_MS / GROUND_CHECK_MS + 3, `bounded reads (${after})`);
  assert.equal(layer2.getResult().aboveGround, 1);
  layer.dispose();
  layer2.dispose();
});
