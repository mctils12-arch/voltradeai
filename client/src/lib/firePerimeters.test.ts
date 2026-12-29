import { test } from "node:test";
import assert from "node:assert/strict";
import {
  perimeterSources, perimeterLayerDefs, addPerimeterLayers, removePerimeterLayers, perimeterDetail, perimeterStatusNote,
  perimType, dispose, maxFeatures, vramBudget, NOT_PUBLISHED, FIRE_PERIM_FILL_ID, FIRE_PERIM_LINE_ID, FIRE_PERIM_SYM_ID,
  FIRES_POINT_LAYER_ID, PERIM_TYPE_ORDER, PERIM_TYPE_COLOR, type PerimResponse, type PerimProps,
} from "./firePerimeters.ts";
import { verifyLayerContract } from "../render/layerContract.ts";

const props = (over: Partial<PerimProps> = {}): PerimProps => ({
  id: "a", name: "Aspen Acres", type: "WF", gis_acres: 102003.4, reported_acres: 102007, pct_contained: 96,
  discovered: "2026-06-29T18:00:00.000Z", perimeter_at: "2026-08-02T00:00:00.000Z", updated_at: "2026-08-10T00:00:00.000Z",
  agency: "C&L", unit: "COPBC", state: "US-CO", map_method: "Mixed Methods", irwin_id: "{X}", unique_id: "2026-COPBC-000123",
  contained_at: null, controlled_at: null, out_at: null, location: null, personnel: null, cause: null,
  label: [-104.995, 38.054], firms_inside: 3, ...over,
});
const poly = { type: "Polygon", coordinates: [[[-105, 38], [-104.9, 38], [-104.9, 38.1], [-105, 38]]] };
const resp = (ps: PerimProps[], over: Partial<PerimResponse> = {}): PerimResponse => ({
  kind: "raw", total: ps.length, by_type: { WF: 1, RX: 1 }, count: ps.length, fetched_at: "2026-12-16T09:00:00.000Z",
  features: ps.map((p) => ({ type: "Feature" as const, geometry: poly, properties: p })), ...over,
});
const NOW = Date.parse("2026-12-16T09:30:00Z");

test("Law IV contract: positive maxFeatures, vramBudget, and a dispose()", () => {
  assert.deepEqual(verifyLayerContract("firePerimeters", { maxFeatures, vramBudget, dispose }), []);
});

test("incident type decodes WF/RX only; anything else is 'other' with its code shown", () => {
  assert.equal(perimType("WF"), "WF");
  assert.equal(perimType("RX"), "RX");
  assert.equal(perimType("CX"), "other");
  assert.equal(perimType(null), "other");
  const c = perimeterDetail(0, resp([props({ type: "CX" })]), NOW, "imperial")!;
  assert.ok(c.facts.some((f) => f.label === "Incident type" && /CX/.test(f.value)));
});

test("sources: one polygon and one label point per perimeter, indexed to the response", () => {
  const { polys, points } = perimeterSources(resp([props(), props({ id: "b", type: "RX" })]));
  assert.equal(polys.features.length, 2);
  assert.equal(points.features.length, 2);
  assert.deepEqual((points.features[1] as { properties: unknown }).properties, { i: 1, t: "RX" });
});

test("layer defs: fill + outline + symbol, RX outline dashed, colour by type with a legend entry per type", () => {
  const defs = perimeterLayerDefs();
  assert.deepEqual(defs.map((d) => d.id), [FIRE_PERIM_FILL_ID, FIRE_PERIM_LINE_ID, FIRE_PERIM_SYM_ID]);
  const line = defs[1] as { paint: Record<string, unknown> };
  assert.equal(JSON.stringify(line.paint["line-dasharray"]).includes('"RX"'), true);
  assert.equal(PERIM_TYPE_ORDER.every((k) => /^#[0-9a-f]{6}$/i.test(PERIM_TYPE_COLOR[k])), true);
  assert.equal((defs[0] as { paint: Record<string, unknown[]> }).paint["fill-opacity"][0], "interpolate", "translucent fill");
});

function fakeMap(withFires: boolean) {
  const layers: Array<{ id: string; before?: string }> = withFires ? [{ id: FIRES_POINT_LAYER_ID }] : [];
  type Src = Record<string, unknown> & { data?: { features: unknown[] }; setData: (x: unknown) => void };
  const sources = new Map<string, Src>();
  return {
    layers, sources,
    getSource: (id: string) => sources.get(id),
    addSource: (id: string, s: unknown) => { sources.set(id, { ...(s as Record<string, unknown>), setData: (x: unknown) => { sources.get(id)!.data = x as { features: unknown[] }; } }); },
    removeSource: (id: string) => { sources.delete(id); },
    getLayer: (id: string) => layers.find((l) => l.id === id),
    addLayer: (def: unknown, before?: string) => { layers.push({ id: String((def as { id: string }).id), before }); },
    removeLayer: (id: string) => { const i = layers.findIndex((l) => l.id === id); if (i >= 0) layers.splice(i, 1); },
  };
}

test("perimeters draw below the FIRMS hotspot symbols; refresh uses setData; teardown removes everything", () => {
  const m = fakeMap(true);
  addPerimeterLayers(m, resp([props()]));
  assert.equal(m.layers.filter((l) => l.before === FIRES_POINT_LAYER_ID).length, 3);
  addPerimeterLayers(m, resp([props(), props({ id: "b" })]));
  assert.equal(m.layers.length, 4, "no duplicate layers on refresh");
  assert.equal(m.sources.get("fire-perimeters")!.data!.features.length, 2);
  dispose();
  assert.equal(m.layers.length, 1);
  assert.equal(m.sources.size, 0);
  const m2 = fakeMap(false);
  addPerimeterLayers(m2, resp([props()]));
  assert.equal(m2.layers.every((l) => l.before === undefined), true);
  assert.equal(removePerimeterLayers(m2), true);
});

test("card: acres per the units setting, containment, discovery, perimeter age, agency, links", () => {
  const imp = perimeterDetail(0, resp([props()]), NOW, "imperial", { mode: "zulu" })!;
  assert.equal(imp.title, "Aspen Acres");
  assert.deepEqual(imp.stats.map((s) => s.label), ["Area acres", "Contained", "Mapped", "Hotspots in"]);
  assert.equal(imp.stats[0].value, "102,003");
  assert.equal(imp.stats[1].value, "96%");
  assert.equal(imp.stats[2].value, "136 d ago");
  const met = perimeterDetail(0, resp([props()]), NOW, "metric", { mode: "zulu" })!;
  assert.deepEqual(met.stats[0], { label: "Area ha", value: "41,279" });
  const f = Object.fromEntries(imp.facts.map((x) => [x.label, x.value]));
  assert.equal(f["Discovered"], "2026-06-29 18:00Z");
  assert.equal(f["Protecting agency"], "C&L · COPBC");
  assert.match(f["FIRMS hotspots inside"], /^3 from the latest NASA FIRMS poll/);
  assert.ok(imp.links.some((l) => /nifc/.test(l.href)));
  assert.ok(imp.links.some((l) => l.href.includes("@-104.995,38.054,10z")));
  assert.match(imp.body, /not for safety-of-life/i);
});

test("card: unpublished values say so — never a zero, never invented", () => {
  const c = perimeterDetail(0, resp([props({ pct_contained: null, perimeter_at: null, gis_acres: null, reported_acres: null, firms_inside: null, agency: null, unit: null })]), NOW, "imperial")!;
  assert.equal(c.stats[0].value, NOT_PUBLISHED);
  assert.equal(c.stats[1].value, NOT_PUBLISHED);
  assert.equal(c.stats.length, 2);
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f["Perimeter mapped"], NOT_PUBLISHED);
  assert.equal(f["Protecting agency"], NOT_PUBLISHED);
  assert.match(f["FIRMS hotspots inside"], /unknown/);
  assert.equal(perimeterDetail(5, resp([props()]), NOW), null);
});

test("status line: honest count by type, data age, cap and staleness stated", () => {
  const s = perimeterStatusNote(resp([props()], { total: 37, by_type: { WF: 30, RX: 6, CX: 1 } }), NOW);
  assert.match(s, /^37 current US perimeters \(30 wildfire, 6 prescribed, 1 other\)/);
  assert.match(s, /fetched 30 min ago/);
  const capped = perimeterStatusNote(resp([props()], { capped: true, count: 1, count_before_cap: 9, stale: true, error: "WFIGS HTTP 503" }), NOW);
  assert.match(capped, /showing the 1 largest of 9 in view/);
  assert.match(capped, /upstream unreachable \(WFIGS HTTP 503\): last good set/);
});

test("a hotspot (or any other point symbol) over a perimeter owns the click; the perimeter's own symbol does not", async () => {
  const { pointFeatureOwnsClick } = await import("./firePerimeters.ts");
  assert.equal(pointFeatureOwnsClick([{ layer: { id: "fires-sym", type: "symbol" } }, { layer: { id: FIRE_PERIM_FILL_ID, type: "fill" } }]), true);
  assert.equal(pointFeatureOwnsClick([{ layer: { id: FIRE_PERIM_SYM_ID, type: "symbol" } }, { layer: { id: FIRE_PERIM_FILL_ID, type: "fill" } }]), false);
  assert.equal(pointFeatureOwnsClick([{ layer: { id: "states-line", type: "line" } }]), false);
  assert.equal(pointFeatureOwnsClick(null), false);
});

test("a perimeter the tap picker chose opens, whatever symbol is under the finger", async () => {
  const { perimeterAnswers } = await import("./firePerimeters.ts");
  const hotspot = () => [{ layer: { id: "fires-sym", type: "symbol" } }];
  assert.equal(perimeterAnswers({ vtChosen: true }, () => { throw new Error("not asked again"); }), true);
  assert.equal(perimeterAnswers({}, hotspot), false, "without a decision the hotspot keeps its tap");
  assert.equal(perimeterAnswers({}, () => []), true);
});
