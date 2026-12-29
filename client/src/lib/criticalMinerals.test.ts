// US critical-mineral deposits layer helpers (client/src/lib/criticalMinerals.ts). Run:
// npx tsx --test client/src/lib/criticalMinerals.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import { iconNames } from "./mapIcons.ts";
import {
  MINERAL_CLASS_ORDER, MINERAL_CATEGORY_ORDER, MINERAL_CLASS_ICON, MINERAL_CLASS_LABEL, MINERAL_CATEGORY_COLOR, MINERAL_CATEGORY_LABEL,
  MINERAL_MAX_FEATURES, MINERAL_SOURCE_ID, NOT_IN_RELEASE, mineralLayerDef, mineralIconExpression, mineralColorExpression,
  addMineralLayer, removeMineralLayer, mineralDetail, mineralStatusNote,
} from "./criticalMinerals.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const doc = JSON.parse(readFileSync(path.resolve(here, "../../public/minerals/critical_minerals.json"), "utf8"));
const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
const byName = (n: string) => doc.features.find((f: { properties: { n: string } }) => f.properties.n === n);

test("every commodity class is a distinct registry symbol with a label; every category a distinct colour", () => {
  const names = iconNames();
  for (const c of MINERAL_CLASS_ORDER) {
    assert.ok(names.includes(MINERAL_CLASS_ICON[c]), `${MINERAL_CLASS_ICON[c]} not in the icon registry`);
    assert.ok(MINERAL_CLASS_LABEL[c].length > 5);
  }
  assert.equal(new Set(MINERAL_CLASS_ORDER.map((c) => MINERAL_CLASS_ICON[c])).size, MINERAL_CLASS_ORDER.length);
  assert.equal(new Set(MINERAL_CATEGORY_ORDER.map((c) => MINERAL_CATEGORY_COLOR[c])).size, MINERAL_CATEGORY_ORDER.length);
  for (const c of MINERAL_CATEGORY_ORDER) assert.ok(MINERAL_CATEGORY_LABEL[c]);
});

test("the map expressions are built from the same tables the legend renders", () => {
  const icon = mineralIconExpression();
  for (const c of MINERAL_CLASS_ORDER) assert.equal(icon[icon.indexOf(c) + 1], MINERAL_CLASS_ICON[c]);
  const color = mineralColorExpression();
  for (const c of MINERAL_CATEGORY_ORDER) assert.equal(color[color.indexOf(c) + 1], MINERAL_CATEGORY_COLOR[c]);
});

test("the layer is a symbol layer that passes the MapLibre style spec and declutters below z6", () => {
  const def = mineralLayerDef() as { type: string; layout: Record<string, unknown> };
  assert.equal(def.type, "symbol");
  assert.deepEqual(def.layout["icon-allow-overlap"], ["step", ["zoom"], false, 6, true]);
  const style = { version: 8 as const, sources: { [MINERAL_SOURCE_ID]: { type: "geojson" as const, data: { type: "FeatureCollection", features: [] } } }, layers: [def] };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
});

test("add then remove leaves nothing behind (teardown on toggle-off)", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addMineralLayer(map, doc); addMineralLayer(map, doc);
  assert.equal(layers.size + sources.size, 2);
  assert.equal(removeMineralLayer(map), true);
  assert.equal(layers.size + sources.size, 0);
  assert.equal(removeMineralLayer({ ...map, getLayer: () => { throw new Error("style gone"); } }), false);
});

test("the committed file: under the cap, US points, known class and category", () => {
  assert.ok(doc.features.length > 1000 && doc.features.length <= MINERAL_MAX_FEATURES);
  for (const f of doc.features) {
    const [lon, lat] = f.geometry.coordinates;
    assert.ok(lat > 17 && lat < 72 && lon > -180 && lon < -60, `${f.properties.n} at ${lat},${lon}`);
    assert.ok((MINERAL_CLASS_ORDER as readonly string[]).includes(f.properties.cls));
    assert.ok((MINERAL_CATEGORY_ORDER as readonly string[]).includes(f.properties.cat));
    if (f.properties.yr != null) assert.ok(f.properties.yr <= new Date().getUTCFullYear(), "a projected year is never the data year");
  }
});

test("Mountain Pass card: the release's own fields verbatim; no operator invented; recent explained", () => {
  const f = byName("Mountain Pass deposit");
  const c = mineralDetail(f.properties, doc.meta);
  const x = facts(c);
  assert.equal(x["Critical minerals"], "REE");
  assert.equal(x["Operator"], NOT_IN_RELEASE);
  assert.equal(x.Status, "Production reported since 2015, with resources", "the release's own code (CM-recent producer+resources) in words");
  assert.match(x["What \"recent\" means"], /since 2015; not a statement that the mine runs today/);
  assert.equal(x["Latest year cited in the record"], "2022");
  assert.match(x["Source"], /ver\. 3\.0, September 2026/);
  assert.match(c.body, /Reopened in 2022/);
  assert.equal(c.subtitle.split(" · ")[0], "Rare earths");
  assert.equal(c.stats[0].value, "REE");
});

test("stringified array properties (MapLibre) still list every mineral", () => {
  const f = byName("Bingham Canyon mine");
  const a = mineralDetail(f.properties, doc.meta);
  const b = mineralDetail({ ...f.properties, cm: JSON.stringify(f.properties.cm) }, doc.meta);
  assert.deepEqual(facts(a)["Critical minerals"], facts(b)["Critical minerals"]);
  assert.match(facts(b)["Critical minerals"], /copper/);
});

test("status line states the release version and revision date", () => {
  assert.match(mineralStatusNote(doc), /USGS release ver\. 3\.0, revised 2026-09-09/);
});
