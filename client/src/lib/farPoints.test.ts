// npx tsx --test client/src/lib/farPoints.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { expression, validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import { AT_SEA, ON_LAND, ZOOMED_IN_LAYERS, zoomedInOnly } from "./farPoints.ts";
import { addSensorLayer, sensorLayerDef } from "./oceanSensors.ts";
import { addDamLayer, damLayerDef } from "./dams.ts";
import { addTowerLayer } from "./commTowers.ts";
import { addPlatformLayer } from "./offshorePlatforms.ts";
import { addReaderLayer } from "./plateReaders.ts";
import { addTurbineLayer } from "./windTurbines.ts";

const opacityAt = (def: { paint: Record<string, unknown> }, zoom: number, properties = {}): number => {
  const e = expression.createPropertyExpression(def.paint["icon-opacity"] as never, { type: "number", "property-type": "data-driven", expression: { interpolated: true, parameters: ["zoom", "feature"] } } as never);
  assert.equal(e.result, "success");
  return (e as unknown as { value: { evaluate(g: object, f: object): number } }).value.evaluate({ zoom }, { type: 1, properties });
};

test("a station layer is gone from far out, comes in softly and ends at its own opacity", () => {
  for (const far of [AT_SEA, ON_LAND]) {
  const d = zoomedInOnly(sensorLayerDef(), far) as unknown as { minzoom: number; paint: Record<string, unknown> };
  assert.ok(d.minzoom > far.hideBelow && opacityAt(d, d.minzoom) > 0.1, "what can be tapped can be seen");
  assert.deepEqual([opacityAt(d, far.hideBelow), opacityAt(d, far.hideBelow + 0.4) > 0.2 && opacityAt(d, far.hideBelow + 0.4) < 0.8, opacityAt(d, far.fullFrom), opacityAt(d, 9)], [0, true, 1, 1]);
  assert.deepEqual(validateStyleMin({ version: 8, sources: { "ocean-sensors": { type: "geojson", data: { type: "FeatureCollection", features: [] } } }, layers: [d] } as never), []);
  }
  assert.equal(opacityAt(zoomedInOnly(sensorLayerDef(), AT_SEA) as never, 3.3), 0, "the round Earth on a computer screen shows no sensor");
});

test("a per-feature opacity (approximate dams) survives the fade, and a higher minimum zoom stands", () => {
  const plain = damLayerDef() as { paint: Record<string, unknown> }, d = zoomedInOnly(damLayerDef()) as unknown as { paint: Record<string, unknown> };
  assert.equal(opacityAt(d, 8, { pq: 1 }), opacityAt(plain, 8, { pq: 1 }));
  assert.ok(opacityAt(d, 8, { pq: 1 }) < 1);
  assert.equal(zoomedInOnly({ id: "x", minzoom: 5 }).minzoom, 5);
});

test("every layer on the list is added that way", () => {
  const added: Array<{ id: string; minzoom?: number }> = [];
  const map = { getSource: () => undefined, addSource: () => {}, removeSource: () => {}, getLayer: () => undefined, removeLayer: () => {}, addLayer: (d: unknown) => { added.push(d as { id: string }); } };
  addSensorLayer(map, { rows: [] }); addDamLayer(map, "t"); addTowerLayer(map, "t"); addReaderLayer(map, "t"); addTurbineLayer(map, "t"); addPlatformLayer(map, { type: "FeatureCollection", features: [] } as never);
  assert.equal(added.length, 6);
  for (const l of added) assert.equal(l.minzoom, (l.id === "ocean-sensors" ? AT_SEA : ON_LAND).hideBelow + 0.1, l.id);
  const src = (f: string) => readFileSync(new URL(f, import.meta.url), "utf8");
  for (const f of ["airMonitors", "airportWx", "commTowers", "dams", "dataCenters", "oceanSensors", "offshorePlatforms", "plateReaders", "snotel", "tideGauges", "windTurbines"]) assert.match(src(`./${f}.ts`), /map\.addLayer\(zoomedInOnly\(/, f);
  assert.match(src("../pages/datamap.tsx"), /addLayer\(zoomedInOnly\(\{\s*id: "buoys-sym"/);
  assert.equal(ZOOMED_IN_LAYERS.size, 12);
  const ids = new Set((JSON.parse(src("../../../datacore/layers.json")).layers as Array<{ id: string }>).map((l) => l.id));
  for (const [id] of ZOOMED_IN_LAYERS) assert.ok(ids.has(id), id);
  assert.deepEqual([...ZOOMED_IN_LAYERS].filter(([, r]) => r === AT_SEA).map(([id]) => id), ["ocean_sensors", "buoys", "tide_gauges"]);
  for (const [f, d] of [["oceanSensors", "sensorLayerDef"], ["tideGauges", "tideLayerDef"]]) assert.match(src(`./${f}.ts`), new RegExp(`zoomedInOnly\\(${d}\\(\\), AT_SEA\\)`));
  assert.match(src("../pages/datamap.tsx"), /id: "buoys-sym"[\s\S]{0,900}?\}, AT_SEA\) as any\)/);
});
