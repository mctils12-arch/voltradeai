import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { countText, layerUnit, oneOf } from "./layerUnit.ts";

test("no layer in the registry counts in its own code", () => {
  const doc = JSON.parse(readFileSync(new URL("../../../datacore/layers.json", import.meta.url), "utf8"));
  const rows: Array<{ id: string }> = Array.isArray(doc) ? doc : doc.layers;
  assert.ok(rows.length > 100);
  for (const { id } of rows) assert.ok(!layerUnit(id).includes("_"), id);
});
test("counts read as words", () => {
  assert.equal(countText(5381, layerUnit("offshore_platforms")), "5,381 platforms");
  assert.equal(countText(1, layerUnit("gnss_cloud")), "1 layer");
  assert.equal(countText(1, layerUnit("steel_raw_materials")), "1 country");
  assert.equal(countText(0, "ships"), "none right now");
  assert.equal(countText(1, "aircraft"), "1 aircraft");
  assert.equal(countText(12, layerUnit("cameras_ohgo")), "12 cameras");
});
test("one of a layer's things", () => {
  assert.equal(oneOf("Wind turbines"), "Wind turbine");
  assert.equal(oneOf("US petroleum refineries"), "US petroleum refinery");
  assert.equal(oneOf("Places & labels"), "Places & labels");
  assert.equal(oneOf("Controlled airspace"), "Controlled airspace");
});
