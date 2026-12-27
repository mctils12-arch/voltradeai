// Line hierarchy (client/src/lib/lineHierarchy.ts). Run:
//   NODE_OPTIONS="--import ./scripts/testDataDir.mjs" npx tsx --test client/src/lib/lineHierarchy.test.ts
import test from "node:test";
import assert from "node:assert/strict";
import { validateStyleMin, createExpression } from "@maplibre/maplibre-gl-style-spec";
import {
  importanceOf, importanceExpression, lineWidthExpression, lineOpacityExpression, scaleOpacity, haloLayerDef, lineLabelLayerDef,
  registerLineStyle, lineSpecFor, registeredLineStyles, POWER_LINE_STYLE, HIFLD_LINE_STYLE, PIPELINE_LINE_STYLE, CABLE_LINE_STYLE,
  LINE_FAMILY_CONVENTIONS, highestOfTag, highestOfTagExpression, type LineStyleSpec,
} from "./lineHierarchy.ts";
import { pipelineLayerDef, pipelineHaloLayerDef, pipelineLabelLayerDef, PIPE_SUBSTANCE_COLOR } from "./pipelines.ts";
import { cableLayerDefs, CABLE_TYPE_COLOR } from "./submarineCables.ts";

/** validate layer defs against the real style spec (a zoom nested wrongly fails here, as MapLibre would drop it) */
function validate(layers: Record<string, unknown>[]): string[] {
  const sources: Record<string, unknown> = {};
  for (const l of layers) {
    const src = l.source as string;
    sources[src] = l["source-layer"] ? { type: "vector", url: "pmtiles://x" } : { type: "geojson", data: { type: "FeatureCollection", features: [] } };
  }
  const style = { version: 8, glyphs: "https://x/{fontstack}/{range}.pbf", sources, layers };
  return validateStyleMin(style as never).map((e: { message: string }) => e.message);
}

test("importance comes from the catalogued field only; untagged is the lowest tier, never guessed", () => {
  const r = POWER_LINE_STYLE.importance;
  assert.equal(importanceOf(r, {}), 0);
  assert.equal(importanceOf(r, { voltage: "" }), 0);
  // 2026-12-27: a tag listing two circuits is ranked by its highest listed one (still a tagged value, never an
  // average or a guess). Reading it as untagged cut holes in solid 345 kV corridors.
  assert.equal(importanceOf(r, { voltage: "138000;69000" }), importanceOf(r, { voltage: 138000 }));
  assert.equal(importanceOf(r, { voltage: "yes" }), 0, "a tag with no number in it stays untagged");
  assert.ok(importanceOf(r, { voltage: 765000 }) > importanceOf(r, { voltage: 345000 }));
  assert.ok(importanceOf(r, { voltage: 345000 }) > importanceOf(r, { voltage: 138000 }));
  assert.ok(importanceOf(r, { voltage: 138000 }) > importanceOf(r, { voltage: 69000 }));
  assert.equal(importanceOf(r, { voltage: 765000 }), 1);
  // pipelines: diameter wins where published, else the build's trunk class, else 0
  const p = PIPELINE_LINE_STYLE.importance;
  assert.ok(importanceOf(p, { d: 1066 }) > importanceOf(p, { d: 300 }));
  assert.equal(importanceOf(p, { tr: 2 }), 0.85);
  assert.equal(importanceOf(p, { tr: 0 }), 0);
  assert.equal(importanceOf(p, {}), 0);
  // cables: power by voltage, telecom one tier, untagged lowest
  const c = CABLE_LINE_STYLE.importance;
  assert.equal(importanceOf(c, { t: "untagged" }), 0);
  assert.ok(importanceOf(c, { t: "fibre" }) > importanceOf(c, { t: "other" }));
  assert.ok(importanceOf(c, { t: "power", v: "400000" }) > importanceOf(c, { t: "power", v: "33000" }));
});

test("the expression and the JS evaluator agree on the rule's shape", () => {
  const e = importanceExpression(POWER_LINE_STYLE.importance) as unknown[];
  assert.equal(e[0], "case");
  assert.ok(!JSON.stringify(e).includes('"zoom"'), "importance never reads zoom (it nests inside zoom stops)");
  const f = importanceExpression(PIPELINE_LINE_STYLE.importance) as unknown[];
  assert.deepEqual([f[0], f[1]], ["case", ["has", "d"]]);
});

test("width: trunks heavier than minor lines at every zoom stop; zoom only at top level", () => {
  for (const spec of [POWER_LINE_STYLE, PIPELINE_LINE_STYLE, CABLE_LINE_STYLE]) {
    const w = lineWidthExpression(spec);
    assert.deepEqual(w.slice(0, 3), ["interpolate", ["linear"], ["zoom"]]);
    assert.equal(JSON.stringify(w).split('"zoom"').length - 1, 1, `${spec.family}: one zoom reference`);
    spec.width.zooms.forEach((_, i) => assert.ok(spec.width.major[i] > spec.width.minor[i], `${spec.family} stop ${i}`));
  }
  assert.throws(() => lineWidthExpression({ ...POWER_LINE_STYLE, width: { zooms: [1, 2], minor: [1], major: [2, 3] } }));
});

test("LOD: minor lines fade at low zoom, all lines at base opacity from lod.full", () => {
  const o = lineOpacityExpression(POWER_LINE_STYLE, 0.8) as unknown[];
  assert.deepEqual(o.slice(0, 3), ["interpolate", ["linear"], ["zoom"]]);
  assert.equal(o[3], POWER_LINE_STYLE.lod!.from);
  assert.equal(o[5], POWER_LINE_STYLE.lod!.full);
  assert.equal(o[6], 0.8);
  // no lod → base unchanged
  assert.equal(lineOpacityExpression({ ...CABLE_LINE_STYLE, lod: undefined }, 0.7), 0.7);
});

test("scaleOpacity keeps the zoom rule (scales outputs of a top-level zoom curve, wraps anything else)", () => {
  assert.equal(scaleOpacity(0.8, 0.5), 0.4);
  assert.equal(scaleOpacity(undefined, 0.2), 0.2);
  const z = ["interpolate", ["linear"], ["zoom"], 4, 0.5, 8, ["get", "o"]];
  assert.deepEqual(scaleOpacity(z, 0.2), ["interpolate", ["linear"], ["zoom"], 4, 0.1, 8, ["*", 0.2, ["get", "o"]]]);
  const st = ["step", ["zoom"], 0.3, 6, 1];
  assert.deepEqual(scaleOpacity(st, 0.5), ["step", ["zoom"], 0.15, 6, 0.5]);
  assert.deepEqual(scaleOpacity(["get", "x"], 0.5), ["*", 0.5, ["get", "x"]]);
  // a scaled hierarchy opacity still validates
  const def = { ...pipelineLayerDef(), paint: { ...(pipelineLayerDef().paint as object), "line-opacity": scaleOpacity((pipelineLayerDef().paint as Record<string, unknown>)["line-opacity"], 0.2) } };
  assert.deepEqual(validate([def]), []);
});

test("every built layer def validates against the MapLibre style spec", () => {
  const label = pipelineLabelLayerDef()!;
  const grid = { id: "powergrid_tx-hv", type: "line", source: "powergrid_tx", "source-layer": "power",
    paint: { "line-color": "#facc15", "line-width": lineWidthExpression(POWER_LINE_STYLE), "line-opacity": lineOpacityExpression(POWER_LINE_STYLE, 1) } };
  const gridLabel = lineLabelLayerDef("powergrid_tx-label", "powergrid_tx", POWER_LINE_STYLE, { sourceLayer: "power", minzoom: 9 })!;
  const cables = Object.values(cableLayerDefs());
  assert.deepEqual(validate([pipelineHaloLayerDef(), pipelineLayerDef(), pipelineLayerDef(true) && { ...pipelineLayerDef(true), id: "p2" }, label, grid, gridLabel, ...cables]), []);
});

test("halo: only under the dark classes, wider than the core, drawn first", () => {
  const h = pipelineHaloLayerDef();
  assert.equal(h.id, "pipelines-line-halo");
  assert.deepEqual(h.filter, ["all", ["match", ["get", "c"], ["crude", "oil"], true, false], [">=", ["to-number", ["get", "tr"], 0], 1]]);
  assert.equal(h.minzoom, 7);
  const w = JSON.stringify((h.paint as Record<string, unknown>)["line-width"]);
  assert.ok(w.includes("2.7"), "major width at z2 grows 1.3 → 2.7 (+1.4 px casing)");
});

test("labels: collision-culled, trunk's name wins (sort key falls with importance), named lines only", () => {
  const l = pipelineLabelLayerDef()!;
  const lay = l.layout as Record<string, unknown>;
  assert.equal(lay["text-allow-overlap"], false);
  assert.equal(lay["symbol-placement"], "line");
  assert.equal((lay["symbol-sort-key"] as unknown[])[0], "-");
  assert.deepEqual((l.filter as unknown[]).slice(0, 2), ["all", ["has", "n"]]);
  assert.equal(lineLabelLayerDef("x", "s", { ...CABLE_LINE_STYLE, labelField: undefined }), null);
});

test("Part 15.1 colour conventions: crude/oil dark, gas amber/orange, gas no longer the grid's sky blue", () => {
  const lum = (hex: string) => { const n = parseInt(hex.slice(1), 16); return (0.2126 * (n >> 16) + 0.7152 * ((n >> 8) & 255) + 0.0722 * (n & 255)) / 255; };
  assert.ok(lum(PIPE_SUBSTANCE_COLOR.crude) < 0.15 && lum(PIPE_SUBSTANCE_COLOR.oil) < 0.35);
  const g = parseInt(PIPE_SUBSTANCE_COLOR.gas.slice(1), 16);
  assert.ok((g >> 16) > 200 && (g & 255) < 80, "gas reads amber/orange (high red, low blue)");
  assert.notEqual(PIPE_SUBSTANCE_COLOR.gas.toLowerCase(), "#38bdf8");
  assert.ok(!Object.values(CABLE_TYPE_COLOR).includes(PIPE_SUBSTANCE_COLOR.crude), "cables never share the crude colour");
  for (const k of ["power", "pipeline", "cable", "boundary"]) assert.ok(LINE_FAMILY_CONVENTIONS[k]);
  // pipelines' crude/oil are drawn heavier than the other classes at the same importance
  assert.ok(JSON.stringify(lineWidthExpression(PIPELINE_LINE_STYLE)).includes('"crude",1.25'));
});

test("registry: layer ids resolve to their family; HIFLD wins over the OSM grid pattern; new layers register", () => {
  assert.equal(lineSpecFor("powergrid_tx-hv"), POWER_LINE_STYLE);
  assert.equal(lineSpecFor("powergrid_us-unknown"), POWER_LINE_STYLE);
  assert.equal(lineSpecFor("powergrid_hifld-mv"), HIFLD_LINE_STYLE);
  assert.equal(lineSpecFor("pipelines-line"), PIPELINE_LINE_STYLE);
  assert.equal(lineSpecFor("submarine-cables-active"), CABLE_LINE_STYLE);
  assert.equal(lineSpecFor("powergrid_tx-substation"), null);
  assert.equal(lineSpecFor("tz-borders"), null);
  const rail: LineStyleSpec = { family: "rail", label: "Railway", importance: { kind: "match", field: "usage", values: { main: 1, branch: 0.5 }, fallback: 0 },
    width: { zooms: [4, 10], minor: [0.4, 1], major: [1, 2.4] }, trace: { keys: ["name"] } };
  registerLineStyle(/^test-rail-/, rail);
  assert.equal(lineSpecFor("test-rail-line"), rail);
  registerLineStyle(/^test-rail-/, { ...rail, label: "Rail 2" });
  assert.equal(registeredLineStyles().filter((e) => e.pattern === String(/^test-rail-/)).length, 1, "re-register replaces");
  assert.equal(importanceOf(rail.importance, { usage: "main" }), 1);
  assert.equal(importanceOf(rail.importance, { usage: "industrial" }), 0);
});

test("tier widths (class-split layers): zoom-only, ordered hv > mv > low > untagged at every stop", async () => {
  const { tierWidthExpression, POWER_CLASS_IMPORTANCE } = await import("./lineHierarchy.ts");
  const w = (c: keyof typeof POWER_CLASS_IMPORTANCE) => tierWidthExpression(POWER_LINE_STYLE, POWER_CLASS_IMPORTANCE[c]);
  for (const c of ["hv", "mv", "low", "unknown"] as const) {
    const e = w(c);
    assert.deepEqual(e.slice(0, 3), ["interpolate", ["linear"], ["zoom"]]);
    assert.ok(e.slice(3).every((x) => typeof x === "number"), `${c}: numbers only, no per-feature data`);
  }
  for (let i = 4; i < w("hv").length; i += 2) {
    assert.ok((w("hv")[i] as number) > (w("mv")[i] as number) && (w("mv")[i] as number) > (w("low")[i] as number) && (w("low")[i] as number) > (w("unknown")[i] as number) - 1e-9);
  }
  assert.deepEqual(w("unknown"), ["interpolate", ["linear"], ["zoom"], 3, 0.5, 7, 0.7, 12, 1]);
});

test("the grid reads a two-voltage tag at its highest circuit, in the map expression and in JS alike", () => {
  const made = createExpression(highestOfTagExpression("voltage") as never) as { result: string; value: { evaluate(g: object, f: object): unknown } };
  assert.equal(made.result, "success", JSON.stringify(made.value));
  const cases: Array<[unknown, number]> = [
    ["345000;138000", 345000], ["138000;345000", 345000], ["138000; 69000", 138000], ["500000;230000;115000", 500000],
    ["138000;0", 138000], ["138000;", 138000], ["69000;yes;230000", 230000], [230000, 230000], ["765000", 765000],
    ["12470;7200;4160;2400", 12470], ["yes", -1], [undefined, -1],
  ];
  for (const [tag, want] of cases) {
    const properties = tag === undefined ? {} : { voltage: tag };
    assert.equal(highestOfTag(tag), want, `js ${tag}`);
    assert.equal(made.value.evaluate({ zoom: 5 }, { type: 2, properties }), want, `map ${tag}`);
  }
});
