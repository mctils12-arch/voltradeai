// Ratchet for the shared choropleth rule (client/src/lib/choroplethStyle.ts).
// Fails if any registered choropleth can draw above CHOROPLETH_MAX_OPACITY,
// at the default or the slider maximum, at any zoom, for any feature — and
// scans datamap.tsx so a new per-region statistic fill cannot ship
// unregistered (and therefore uncapped).
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { expression as styleExpression } from "@maplibre/maplibre-gl-style-spec";
import {
  CHOROPLETHS, CHOROPLETH_MAX_OPACITY, CHOROPLETH_MAX_PCT, NON_CHOROPLETH_FILLS,
  choroplethBeforeId, choroplethFillOpacity, choroplethLegendNote, choroplethOpacityAt,
  choroplethOutlinePaint, choroplethPeakOpacity, clampChoroplethPct,
} from "./choroplethStyle";

const ROOT = join(fileURLToPath(new URL(".", import.meta.url)), "..", "..", "..");
const DATAMAP = readFileSync(join(ROOT, "client/src/pages/datamap.tsx"), "utf8");

// Feature property bags covering every branch of every weight expression.
const SAMPLE_PROPS: Array<Record<string, unknown>> = [
  { has_data: true, iron_ore_mined_ttpa: 250000 },
  { has_data: true, iron_ore_mined_ttpa: 0 },
  { has_data: true, iron_ore_mined_ttpa: null },
  { has_data: false, iron_ore_mined_ttpa: null },
  { incidence_rate: 612 },
  { incidence_rate: null },
  {},
];

function evalOpacity(expr: unknown, zoom: number, props: Record<string, unknown>): number {
  const spec = { type: "number", "property-type": "data-driven", expression: { interpolated: true, parameters: ["zoom", "feature"] } } as any;
  const parsed = styleExpression.createPropertyExpression(expr as any, spec);
  assert.equal(parsed.result, "success", `expression must compile: ${JSON.stringify((parsed as any).value)}`);
  const v = (parsed as any).value.evaluate({ zoom }, { type: "Polygon", properties: props, geometry: [] } as any);
  return Number(v);
}

const ZOOMS = [0, 1, 2, 2.5, 3, 4, 5, 5.5, 6, 7, 8, 10, 14, 18];

test("the cap is a translucent setting and the slider scale tops out at it", () => {
  assert.ok(CHOROPLETH_MAX_OPACITY > 0 && CHOROPLETH_MAX_OPACITY <= 0.4, "cap must stay translucent (≤ 0.4)");
  assert.equal(CHOROPLETH_MAX_PCT, Math.round(CHOROPLETH_MAX_OPACITY * 100));
  assert.equal(clampChoroplethPct(undefined), CHOROPLETH_MAX_PCT, "default sits at the cap");
  assert.equal(clampChoroplethPct(60), CHOROPLETH_MAX_PCT, "a stale stored 60% is clamped");
  assert.equal(clampChoroplethPct(100), CHOROPLETH_MAX_PCT);
  assert.equal(clampChoroplethPct(-5), 0);
  assert.equal(clampChoroplethPct(20), 20, "slider below the cap is honoured");
  assert.ok(choroplethPeakOpacity(100) <= CHOROPLETH_MAX_OPACITY);
});

test("no registered choropleth exceeds the cap at any zoom, feature, or slider value", () => {
  for (const spec of Object.values(CHOROPLETHS)) {
    for (const pct of [undefined, 0, 20, CHOROPLETH_MAX_PCT, 60, 100]) {
      const expr = choroplethFillOpacity(spec, pct);
      for (const z of ZOOMS) {
        for (const props of SAMPLE_PROPS) {
          const v = evalOpacity(expr, z, props);
          assert.ok(v >= 0 && v <= CHOROPLETH_MAX_OPACITY + 1e-9,
            `${spec.layerId} opacity ${v} at z${z} pct=${pct} props=${JSON.stringify(props)} exceeds cap ${CHOROPLETH_MAX_OPACITY}`);
        }
        assert.ok(choroplethOpacityAt(spec, z, pct) <= CHOROPLETH_MAX_OPACITY + 1e-9);
      }
    }
  }
});

test("every choropleth fades to outline-only (fill 0) at closer zooms", () => {
  for (const spec of Object.values(CHOROPLETHS)) {
    assert.ok(spec.fade.end > spec.fade.start, `${spec.layerId} fade band`);
    assert.ok(spec.fade.end <= 9, `${spec.layerId} must be outline-only by zoom 9`);
    const expr = choroplethFillOpacity(spec);
    for (const props of SAMPLE_PROPS) {
      assert.equal(evalOpacity(expr, spec.fade.end, props), 0);
      assert.equal(evalOpacity(expr, 16, props), 0);
    }
    // zoomed-out: the positive reading is visible, at the cap
    const full = evalOpacity(expr, 0, SAMPLE_PROPS[0]);
    assert.ok(full > 0, `${spec.layerId} visible at globe zoom`);
    // the outline firms up as the fill fades
    const outline = choroplethOutlinePaint(spec, "#fff");
    assert.ok(Array.isArray(outline["line-opacity"]));
  }
});

test("no full-globe fills: 'no record' / 'reports zero' regions are faint or outline-only", () => {
  const steel = CHOROPLETHS.steel_raw_materials;
  const e = choroplethFillOpacity(steel);
  assert.equal(evalOpacity(e, 0, { has_data: false, iron_ore_mined_ttpa: null }), 0, "no GEM record = outline only");
  const zero = evalOpacity(e, 0, { has_data: true, iron_ore_mined_ttpa: 0 });
  assert.ok(zero > 0 && zero <= CHOROPLETH_MAX_OPACITY * 0.35, `reports-zero must be faint (got ${zero})`);
  const cancer = choroplethFillOpacity(CHOROPLETHS.cancerrates);
  assert.ok(evalOpacity(cancer, 0, { incidence_rate: null }) < evalOpacity(cancer, 0, { incidence_rate: 500 }));
});

test("legend note names the statistic's level", () => {
  assert.match(choroplethLegendNote(CHOROPLETHS.steel_raw_materials), /^COUNTRY-LEVEL STATISTIC/);
  assert.match(choroplethLegendNote(CHOROPLETHS.cancerrates), /^COUNTY-LEVEL STATISTIC/);
  for (const spec of Object.values(CHOROPLETHS)) {
    assert.ok(DATAMAP.includes(`choroplethLegendNote(CHOROPLETHS.${spec.layerId})`),
      `${spec.layerId} legend must render choroplethLegendNote`);
  }
});

test("mount order: under the first point/line/label layer, never under its own outline", () => {
  const layers = [
    { id: "imagery", type: "raster" },
    { id: "steelraw-outline", type: "line" },
    { id: "borders-state", type: "line" },
    { id: "ships", type: "symbol" },
  ];
  assert.equal(choroplethBeforeId(layers), "borders-state");
  assert.equal(choroplethBeforeId([{ id: "imagery", type: "raster" }]), undefined);
});

// ── datamap.tsx scan: every fill layer is classified; every choropleth uses
// the shared rule (no literal / raw-slider fill-opacity) ──
test("datamap.tsx: every fill layer is a registered choropleth or an explained non-choropleth", () => {
  const fillIds = new Set<string>();
  for (const m of DATAMAP.matchAll(/id:\s*([^,\n]+?),\s*type:\s*"fill"/g)) fillIds.add(m[1].trim());
  assert.ok(fillIds.size >= 5, `scan found ${fillIds.size} fill layers — the regex has drifted`);
  const specFills = new Map(Object.values(CHOROPLETHS).map((s) => [s.fillId, s]));
  for (const raw of fillIds) {
    // template ids (`${src}-substation`) are OSM power-tile footprints, not statistics
    if (raw.startsWith("`")) continue;
    const viaSpec = raw.match(/^(\w+)Spec\.fillId$/);
    if (viaSpec) {
      assert.ok(DATAMAP.includes(`const ${viaSpec[1]}Spec = CHOROPLETHS.`), `${raw} must come from CHOROPLETHS`);
      continue;
    }
    const id = raw.replace(/^"|"$/g, "");
    assert.ok(!specFills.has(id), `${id} is a choropleth — mount it via CHOROPLETHS (spec.fillId), not a literal id`);
    assert.ok(id in NON_CHOROPLETH_FILLS,
      `fill layer "${id}" is unclassified: if it colours regions by a statistic add it to CHOROPLETHS ` +
      `(choroplethStyle.ts) so the opacity cap applies; otherwise add it to NON_CHOROPLETH_FILLS with the reason`);
  }
  // every registered choropleth is actually mounted through the shared helpers
  for (const spec of Object.values(CHOROPLETHS)) {
    assert.ok(DATAMAP.includes(`CHOROPLETHS.${spec.layerId}`), `${spec.layerId} must use the shared spec`);
  }
  const uses = DATAMAP.match(/choroplethFillOpacity\(/g)?.length ?? 0;
  assert.ok(uses >= Object.keys(CHOROPLETHS).length + 1, "each choropleth fill + the slider path use choroplethFillOpacity");
  // a per-region statistic fill keyed on a match/step over feature data with
  // a raw slider value would bypass the cap
  assert.ok(!/"fill-opacity":\s*opacityOf\(/.test(DATAMAP), "no fill may take the raw slider value as its opacity");
});

test("every choropleth is a registry field layer (gets the capped opacity slider)", () => {
  const reg = JSON.parse(readFileSync(join(ROOT, "datacore/layers.json"), "utf8"));
  const layers: Array<Record<string, unknown>> = Array.isArray(reg) ? reg : reg.layers;
  for (const spec of Object.values(CHOROPLETHS)) {
    const row = layers.find((l) => l && l.id === spec.layerId);
    assert.ok(row, `${spec.layerId} missing from datacore/layers.json`);
    assert.equal(row!.field, true, `${spec.layerId} must be field:true so the capped slider shows`);
  }
});
