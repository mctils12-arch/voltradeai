// US refineries layer helpers (client/src/lib/refineries.ts). Run:
// npx tsx --test client/src/lib/refineries.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import { iconNames } from "./mapIcons.ts";
import {
  REFINERY_KIND_ORDER, REFINERY_CAP_ORDER, REFINERY_KIND_ICON, REFINERY_KIND_LABEL, REFINERY_CAP_COLOR, REFINERY_CAP_LABEL,
  REFINERY_MAX_FEATURES, REFINERY_SOURCE_ID, NOT_PUBLISHED_BY_EIA, refineryLayerDef, refineryIconExpression,
  refineryColorExpression, addRefineryLayer, removeRefineryLayer, refineryDetail, refineryStatusNote, processLabel, productionUnit,
} from "./refineries.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const FILE = path.resolve(here, "../../public/refineries/refineries.json");
const doc = JSON.parse(readFileSync(FILE, "utf8"));
const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
const byKey = (site: string, co: RegExp) =>
  doc.features.find((f: { properties: Record<string, unknown> }) => f.properties.site === site && co.test(String(f.properties.co)));

test("every kind is a distinct registry symbol with a label; every capacity class a distinct colour and label", () => {
  const names = iconNames();
  for (const k of REFINERY_KIND_ORDER) {
    assert.ok(names.includes(REFINERY_KIND_ICON[k]), `${REFINERY_KIND_ICON[k]} not in the icon registry`);
    assert.ok(REFINERY_KIND_LABEL[k].length > 5);
  }
  assert.equal(new Set(REFINERY_KIND_ORDER.map((k) => REFINERY_KIND_ICON[k])).size, REFINERY_KIND_ORDER.length);
  assert.equal(new Set(REFINERY_CAP_ORDER.map((c) => REFINERY_CAP_COLOR[c])).size, REFINERY_CAP_ORDER.length);
  for (const c of REFINERY_CAP_ORDER) assert.ok(REFINERY_CAP_LABEL[c]);
});

test("the map expressions are built from the same tables the legend renders", () => {
  const icon = refineryIconExpression();
  for (const k of REFINERY_KIND_ORDER) assert.equal(icon[icon.indexOf(k) + 1], REFINERY_KIND_ICON[k]);
  const color = refineryColorExpression();
  for (const c of REFINERY_CAP_ORDER) assert.equal(color[color.indexOf(c) + 1], REFINERY_CAP_COLOR[c]);
});

test("the layer is a symbol layer that passes the MapLibre style spec", () => {
  const def = refineryLayerDef() as { type: string };
  assert.equal(def.type, "symbol");
  const style = { version: 8 as const, sources: { [REFINERY_SOURCE_ID]: { type: "geojson" as const, data: { type: "FeatureCollection", features: [] } } }, layers: [def] };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
});

test("add then remove leaves nothing behind (teardown on toggle-off); remove survives a dead style", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addRefineryLayer(map, doc); addRefineryLayer(map, doc);
  assert.equal(layers.size, 1); assert.equal(sources.size, 1);
  assert.equal(removeRefineryLayer(map), true);
  assert.equal(layers.size + sources.size, 0);
  const dead = { ...map, getLayer: () => { throw new Error("style gone"); } };
  assert.equal(removeRefineryLayer(dead), false);
});

test("the committed file: under the declared cap, every feature a US point with a known kind and class", () => {
  assert.ok(doc.features.length > 100 && doc.features.length <= REFINERY_MAX_FEATURES);
  for (const f of doc.features) {
    const [lon, lat] = f.geometry.coordinates;
    assert.ok(lat > 17 && lat < 72 && lon > -170 && lon < -60, `${f.properties.site} at ${lat},${lon} is not in the US`);
    assert.ok((REFINERY_KIND_ORDER as readonly string[]).includes(f.properties.k));
    assert.ok((REFINERY_CAP_ORDER as readonly string[]).includes(f.properties.cc));
    if (f.properties.k === "downstream") assert.equal(f.properties.cc, "none");
  }
  assert.match(doc.meta.as_of, /^January 1, 20\d\d$/);
});

test("Baytown card: EIA's published capacities verbatim, units through the formatter, no throughput claim", () => {
  const f = byKey("BAYTOWN", /EXXONMOBIL/);
  assert.ok(f, "ExxonMobil Baytown in the file");
  const c = refineryDetail(f.properties, doc.meta.as_of, "metric");
  const x = facts(c);
  assert.match(x["Crude distillation, operable"], /564,500 barrels\/calendar day · 588,000 barrels\/stream day \(as of January 1, 2026\)/);
  assert.equal(x.Operator, "ExxonMobil Refining & Supply Co");
  assert.equal(x["Parent company"], "Exxon Mobil Corp");
  assert.equal(x.Region, "Gulf Coast · Texas Gulf Coast", "PADD 3 by its name");
  assert.equal(x["Throughput / utilisation"], `${NOT_PUBLISHED_BY_EIA} per refinery`);
  assert.match(c.body, /Cat cracking: fresh feed: 204,500 barrels\/calendar day · 220,000 barrels\/stream day/);
  assert.match(c.body, /Sulfur: 1,828 short tons\/day/);
  assert.match(c.body, /No emissions figure is inferred/);
  assert.match(c.body, /km\b/);
  const imperial = refineryDetail(f.properties, doc.meta.as_of, "imperial");
  assert.match(imperial.body, /\bmi\b/);
  assert.doesNotMatch(imperial.body, /\d km\b/);
  assert.equal(c.sourceTag, "EIA-820");
  // the location was moved off the residential atlas point onto the plant (imagery review)
  assert.equal(f.properties.ls, "epa_ghgrp");
});

test("MapLibre-stringified nested properties still render the unit and pipeline lists", () => {
  const f = byKey("GARYVILLE", /MARATHON/);
  const flat = { ...f.properties, u: JSON.stringify(f.properties.u), p: JSON.stringify(f.properties.p), pipes: JSON.stringify(f.properties.pipes) };
  const a = refineryDetail(f.properties, doc.meta.as_of, "metric");
  const b = refineryDetail(flat, doc.meta.as_of, "metric");
  assert.equal(a.body, b.body);
  assert.match(b.body, /Petroleum products line \(Bengal Pipeline, Shell Midstream Partners\)/);
});

test("a plant with no crude unit says so instead of a zero", () => {
  const f = doc.features.find((x: { properties: { k: string } }) => x.properties.k === "downstream");
  const x = facts(refineryDetail(f.properties, doc.meta.as_of, "metric"));
  assert.match(x["Crude distillation"], /^none published/);
});

test("EIA's process labels and units are kept, not reinterpreted", () => {
  assert.equal(processLabel("CAT CRACKING: FRESH FEED"), "Cat cracking: fresh feed");
  assert.equal(processLabel("HYDROGEN (MMCFD)"), "Hydrogen (MMcfd)");
  assert.equal(productionUnit("SULFUR (SHORT TONS/DAY)"), "short tons/day");
  assert.equal(productionUnit("HYDROGEN (MMCFD)"), "million cubic feet/day");
  assert.equal(productionUnit("ALKYLATES"), "barrels/stream day");
});

test("status line states count, the report date and what could not be placed", () => {
  const s = refineryStatusNote(doc);
  assert.match(s, /of 130 in EIA's Refinery Capacity Report \(capacity as of January 1, 2026\)/);
  assert.match(s, /could not be placed/);
});
