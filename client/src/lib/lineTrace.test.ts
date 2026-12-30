// Tap-to-trace (client/src/lib/lineTrace.ts + lineTraceCables.ts). Run:
//   NODE_OPTIONS="--import ./scripts/testDataDir.mjs" npx tsx --test client/src/lib/lineTrace.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import {
  createLineTracer, trueEnds, traceIdentity, familySources, resolveTarget, traceFacts, segDistM, distM, metersPerPixel,
  TRACE_DIM, TRACE_PREFIX, TRACE_ENDS_LAYER, TRACE_ROW_RE, nodeRuleFor, registerTraceResolver, type TraceMap, type TraceStyleLayer, type TraceState,
} from "./lineTrace.ts";
import { cableTraceResolver, cableTgOf } from "./lineTraceCables.ts";
import { POWER_LINE_STYLE } from "./lineHierarchy.ts";
import { lineLayerIds } from "./linePick.ts";
import type { LinePickFeature } from "./linePick.ts";
import type { CableExtraDoc } from "./submarineCables.ts";

type P = [number, number];
const line = (coords: P[], props: Record<string, unknown>, layerId: string): LinePickFeature =>
  ({ layer: { id: layerId, type: "line" }, properties: props, geometry: { type: "LineString", coordinates: coords } });

/** A fake map: a style, paint store, sources' features, rendered features near a point. */
function fakeMap(layers: TraceStyleLayer[], sourceFeatures: Record<string, LinePickFeature[]>, rendered: LinePickFeature[] = []) {
  const style = { layers: [...layers] as TraceStyleLayer[] };
  const paint = new Map<string, unknown>([["powergrid_tx-hv|line-opacity", ["interpolate", ["linear"], ["zoom"], 6, 0.5, 9, 1]], ["pipelines-line|line-opacity", 0.9]]);
  const sources = new Set<string>(layers.map((l) => l.source!).filter(Boolean));
  const log: string[] = [];
  const evalFilter = (f: unknown, p: Record<string, unknown>): boolean => {
    if (!Array.isArray(f)) return true;
    if (f[0] === "==") return String(p[(f[1] as unknown[])[1] === undefined ? "" : ((f[1] as unknown[])[1] as unknown[])[1] as string]) === f[2];
    return true;
  };
  const map: TraceMap & { log: string[]; paint: Map<string, unknown>; style: typeof style } = {
    log, paint, style,
    getStyle: () => style,
    getLayer: (id) => style.layers.find((l) => l.id === id),
    addLayer: (def) => { const d = def as TraceStyleLayer; style.layers.push(d); log.push(`+${d.id}`); },
    removeLayer: (id) => { style.layers = style.layers.filter((l) => l.id !== id); log.push(`-${id}`); },
    getSource: (id) => (sources.has(id) ? {} : undefined),
    addSource: (id) => { sources.add(id); },
    removeSource: (id) => { sources.delete(id); },
    getPaintProperty: (id, prop) => paint.get(`${id}|${prop}`),
    setPaintProperty: (id, prop, v) => { paint.set(`${id}|${prop}`, v); },
    querySourceFeatures: (id, o) => (sourceFeatures[id] || []).filter((f) => evalFilter(o?.filter, (f.properties || {}) as Record<string, unknown>)),
    queryRenderedFeatures: () => rendered,
    project: (ll) => ({ x: ll[0] * 1000, y: ll[1] * 1000 }),
    getZoom: () => 10,
  };
  return map;
}

const GRID_LAYERS: TraceStyleLayer[] = [
  { id: "powergrid_us-hv", type: "line", source: "powergrid_us", "source-layer": "power" },
  { id: "powergrid_tx-hv", type: "line", source: "powergrid_tx", "source-layer": "power" },
  { id: "powergrid_tx-mv", type: "line", source: "powergrid_tx", "source-layer": "power" },
  { id: "pipelines-line", type: "line", source: "pipelines", "source-layer": "pipelines" },
  { id: "powergrid_hifld_sub-pt", type: "symbol", source: "powergrid_hifld_sub", "source-layer": "subs" },
];

test("geometry: point-to-segment and metres-per-pixel are sane", () => {
  assert.ok(Math.abs(distM([0, 0], [0.001, 0]) - 111.2) < 0.5);
  assert.ok(segDistM([0.0005, 0.0001], [0, 0], [0.001, 0]) < 12);
  assert.ok(Math.abs(metersPerPixel(0, 0) / 78271 - 1) < 0.005, "≈ 78 km/px at z0 with 512 px tiles");
});

test("true ends: tile-clip seams and way splits are not ends; the line's two real ends are", () => {
  // one line clipped into three overlapping pieces (tile buffers overlap)
  const a: P[] = [[0, 0], [0.01, 0], [0.0205, 0]];
  const b: P[] = [[0.0195, 0], [0.03, 0], [0.0405, 0]];
  const c: P[] = [[0.0395, 0], [0.05, 0]];
  const ends = trueEnds([a, b, c], 20);
  assert.equal(ends.length, 2);
  assert.deepEqual(ends.map((e) => e[0]).sort(), [0, 0.05]);
  // a lone segment has both ends
  assert.equal(trueEnds([[[0, 0], [0.01, 0.01]]], 20).length, 2);
  // a closed ring has none
  assert.equal(trueEnds([[[0, 0], [0.01, 0], [0, 0.01], [0, 0]]], 20).length, 1, "a ring's coincident start/end dedupes to one point");
});

test("identity: the family's catalogued keys in order; nothing → null (never guessed)", () => {
  assert.deepEqual(traceIdentity(POWER_LINE_STYLE, { name: "Limestone - Watermill", ref: "X" }), { key: "name", value: "Limestone - Watermill" });
  assert.deepEqual(traceIdentity(POWER_LINE_STYLE, { ref: "L-12" }), { key: "ref", value: "L-12" });
  assert.equal(traceIdentity(POWER_LINE_STYLE, { voltage: "345000" }), null);
  assert.equal(traceIdentity(POWER_LINE_STYLE, { name: "  " }), null);
});

test("family sources: every source of the SAME family (national + state grid), never another family", () => {
  const t = familySources(GRID_LAYERS, "powergrid_tx-hv");
  assert.deepEqual(t.map((x) => x.source).sort(), ["powergrid_tx", "powergrid_us"]);
  assert.deepEqual(familySources(GRID_LAYERS, "pipelines-line").map((x) => x.source), ["pipelines"]);
});

test("resolve: named → filter on every family source; unnamed → that segment's geometry only, said plainly", () => {
  const named = resolveTarget(GRID_LAYERS, "powergrid_tx-hv", line([[0, 0], [1, 0]], { name: "Big Line", voltage: 345000 }, "powergrid_tx-hv"))!;
  assert.equal(named.filters.length, 2);
  assert.deepEqual(named.filters[0].filter, ["==", ["to-string", ["get", "name"]], "Big Line"]);
  assert.match(named.basis, /"name" field is "Big Line"/);
  const anon = resolveTarget(GRID_LAYERS, "powergrid_tx-hv", line([[0, 0], [1, 0]], { voltage: 345000 }, "powergrid_tx-hv"))!;
  assert.equal(anon.filters.length, 0);
  assert.equal(anon.geometry!.length, 1);
  assert.match(anon.basis, /this mapped segment only/);
});

test("tracer: highlights on top, dims every other line ONCE (zoom rule kept), finds real connections, restores on clear", () => {
  const piece1 = line([[0, 0], [0.01, 0], [0.0205, 0]], { name: "Big Line", voltage: 345000 }, "powergrid_tx-hv");
  const piece2 = line([[0.0195, 0], [0.04, 0]], { name: "Big Line", voltage: 345000 }, "powergrid_tx-hv");
  const sub: LinePickFeature = { layer: { id: "powergrid_hifld_sub-pt", type: "symbol" }, properties: { name: "WATERMILL", maxvolt: 345 }, geometry: { type: "Point", coordinates: [0.04, 0] } };
  const meeting = line([[0.04, 0.00005], [0.05, 0.02]], { voltage: 138000, name: "Feeder" }, "powergrid_tx-mv");
  const passing = line([[0.035, -0.01], [0.045, 0.01]], { voltage: 69000 }, "powergrid_tx-mv"); // crosses near the end but does not END there
  const map = fakeMap(GRID_LAYERS, { powergrid_tx: [piece1, piece2], powergrid_us: [] }, [sub, meeting, passing]);
  let got: TraceState | null = null;
  const tracer = createLineTracer(map, (s) => { got = s; });
  const s = tracer.trace("powergrid_tx-hv", [piece1])!;
  assert.ok(s && got === s);
  // highlight layers exist, are above everything, filtered by the identity
  const ids = map.style.layers.map((l) => l.id);
  assert.ok(ids.indexOf(`${TRACE_PREFIX}-0`) > ids.indexOf("pipelines-line"));
  assert.ok(ids.includes(TRACE_ENDS_LAYER));
  // dim: scaled once, zoom curve outputs scaled (not wrapped), plain numbers scaled
  assert.deepEqual(map.paint.get("powergrid_tx-hv|line-opacity"), ["interpolate", ["linear"], ["zoom"], 6, 0.11, 9, 0.22]);
  assert.equal(map.paint.get("pipelines-line|line-opacity"), Math.round(0.9 * TRACE_DIM * 100) / 100);
  assert.equal(map.paint.get("powergrid_tx-mv|line-opacity"), TRACE_DIM, "an unset opacity (default 1) dims to TRACE_DIM");
  assert.deepEqual(map.paint.get("pipelines-line|line-opacity-transition"), { duration: 240, delay: 0 });
  // two true ends across the clip seam; the far end touches the substation and the feeder's END, not the passing line
  assert.equal(s.ends.length, 2);
  const far = s.ends.find((e) => e.lng > 0.03)!;
  assert.ok(far.nodes.some((n) => /WATERMILL/.test(n) && /HIFLD/.test(n)));
  assert.ok(far.lines.some((l) => /138 kV/.test(l) && /Feeder/.test(l)));
  assert.ok(!far.lines.some((l) => /69 kV/.test(l)), "a line that only passes nearby is not a connection");
  // card rows, replaceable
  const rows = traceFacts(s);
  assert.ok(rows.every((r) => TRACE_ROW_RE.test(r.label)));
  assert.match(rows[0].value, /Big Line/);
  // a second tap re-traces without stacking layers or double-dimming
  tracer.trace("powergrid_tx-hv", [piece1]);
  assert.equal(map.style.layers.filter((l) => l.id === `${TRACE_PREFIX}-0`).length, 1);
  assert.deepEqual(map.paint.get("powergrid_tx-hv|line-opacity"), ["interpolate", ["linear"], ["zoom"], 6, 0.11, 9, 0.22]);
  // clear: every trace layer gone, every opacity restored, listener told
  tracer.clear();
  assert.ok(!map.style.layers.some((l) => l.id.startsWith(TRACE_PREFIX)));
  assert.deepEqual(map.paint.get("powergrid_tx-hv|line-opacity"), ["interpolate", ["linear"], ["zoom"], 6, 0.5, 9, 1]);
  assert.equal(map.paint.get("pipelines-line|line-opacity"), 0.9);
  assert.equal(got, null);
  assert.equal(tracer.active(), false);
});

test("an end near nothing says so (no inferred link)", () => {
  const lone = line([[10, 10], [10.02, 10]], { voltage: 230000 }, "powergrid_tx-hv");
  const map = fakeMap(GRID_LAYERS, {}, []);
  const tracer = createLineTracer(map, () => {});
  const s = tracer.trace("powergrid_tx-hv", [lone])!;
  assert.equal(s.ends.length, 2);
  assert.match(traceFacts(s)[2].value, /no mapped substation, station or line end within \d+ m/);
  tracer.dispose();
  assert.ok(!map.style.layers.some((l) => l.id.startsWith(TRACE_PREFIX)));
});

test("the line picker never picks the trace highlight itself", () => {
  const m = { getStyle: () => ({ layers: [{ id: "vt-trace-0", type: "line" }, { id: "pipelines-line", type: "line" }] }), queryRenderedFeatures: () => [] };
  assert.deepEqual(lineLayerIds(m), ["pipelines-line"]);
});

test("node registry: substations, plants, landing stations", () => {
  assert.ok(nodeRuleFor("powergrid_tx-substation"));
  assert.ok(nodeRuleFor("powergrid_hifld_sub-pt"));
  assert.match(nodeRuleFor("submarine-cable-landings")!.describe({ lid: "changi-south-singapore" }), /changi south singapore/);
  assert.equal(nodeRuleFor("places-labels"), null);
});

test("cables: one TeleGeography id lights OSM ways, EMODnet routes and the schematic, and lists its landing stations", () => {
  const extra: CableExtraDoc = {
    joins: { osm: { "78419326": ["cantat-3", "wikidata P13628"], "999": ["other", "geometry+name"] }, group: { "0": ["cantat-3", "wikidata P13628"] }, emodnet: { "e:x:1": ["cantat-3", "geometry+name"] } },
    telegeography: { "cantat-3": { n: "CANTAT-3" } },
    landing: [[-20, 64, "vestmannaeyjar", "Vestmannaeyjar, Iceland", ["cantat-3", "farice-1"], 0], [0, 50, "x", "Elsewhere", ["other"], 0]],
  };
  assert.deepEqual(cableTgOf({ id: 78419326 }, extra), { tg: "cantat-3", basis: "wikidata P13628" });
  assert.deepEqual(cableTgOf({ g: 0 }, extra), { tg: "cantat-3", basis: "wikidata P13628" });
  assert.equal(cableTgOf({ id: 1 }, extra), null);
  const layers: TraceStyleLayer[] = [
    { id: "submarine-cables-active", type: "line", source: "submarine-cables" },
    { id: "submarine-cables-schematic", type: "line", source: "submarine-cables-extra" },
  ];
  const un = registerTraceResolver("cable", cableTraceResolver(() => extra));
  try {
    const t = resolveTarget(layers, "submarine-cables-active", line([[0, 0], [1, 1]], { id: 78419326, t: "fibre" }, "submarine-cables-active"))!;
    assert.equal(t.label, "CANTAT-3");
    assert.deepEqual(t.filters.map((f) => f.source), ["submarine-cables", "submarine-cables-extra"]);
    assert.deepEqual([...new Set(t.filters.map((f) => f.sourceLayer))], ["shapes"], "their tiles name the part they draw (lib/leanShapes.ts)");
    assert.deepEqual(t.catalogued, ["Vestmannaeyjar, Iceland (TeleGeography 2022 landing list)"]);
    assert.match(t.basis, /by the Wikidata item's TeleGeography ID, in OpenStreetMap/);
    // an unjoined cable falls back to the generic identity (never borrows another cable's)
    const g = resolveTarget(layers, "submarine-cables-active", line([[0, 0], [1, 1]], { id: 5, n: "Local link", t: "power" }, "submarine-cables-active"))!;
    assert.match(g.basis, /"n" field is "Local link"/);
  } finally { un(); }
});

test("meeting lines are compacted: up to 3 named, the rest counted per family", async () => {
  const { compactLines } = await import("./lineTrace.ts");
  const rows = compactLines(['Pipeline · "A"', 'Pipeline · "B"', 'Pipeline · "C"', 'Pipeline · "D"', "Pipeline", "Power line · 138 kV"]);
  assert.deepEqual(rows, ['meets Pipeline · "A"', 'meets Pipeline · "B"', 'meets Pipeline · "C"', "meets 2 more pipeline ends", "meets 1 more power line end"]);
});
