// The Layers list keeps the rows that did not change. Run: npx tsx --test client/src/lib/rowKeep.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { RowKeep } from "./rowKeep.ts";

const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");

test("the same facts give back the same row; any changed fact makes a new one", () => {
  const keep = new RowKeep<object>(), layer = { id: "dams" }; let made = 0;
  const row = (id: string, ...facts: unknown[]) => keep.row(id, facts, () => { made++; return {}; });
  const a = row("dams", layer, undefined, false);
  assert.equal(row("dams", layer, undefined, false), a);
  assert.equal(made, 1);
  const b = row("dams", layer, { status: "off" }, false);
  assert.notEqual(b, a, "its status answered");
  assert.notEqual(row("dams", { id: "dams" }, undefined, false), a, "the registry was read again");
  assert.notEqual(row("sst", layer, undefined, false), a, "each layer has its own");
  assert.equal(row("dams", { id: "dams" }, undefined, true) === b, false);
  assert.equal(row("nan", NaN), row("nan", NaN));
});

test("only a row that is off is kept, on every value an off row shows", () => {
  const kept = page.slice(page.indexOf("const renderOffRow = "), page.indexOf("const renderPanelGroup = "));
  assert.match(kept, /if \(on \|\| l\.id === "daynight"\) return renderLayerRow\(l\);/, "an on row has controls that read much more; day/night has a switch while it is off");
  assert.match(kept, /\[l, runtime\[l\.id\], statusAtRef\.current\[l\.id\], !!descOpen\[l\.id\]\]/);
  assert.match(page.slice(page.indexOf("const renderPanelGroup = ")), /rows\.map\(\(l\) => \(isLayerOn\(l\) \? justTheRow\(renderLayerRow\(l\)\) : renderOffRow\(l\)\)\)/);
  // what an off row reads: anything new here must join the facts above
  const row = page.slice(page.indexOf("const renderLayerRow = "), page.indexOf('{l.id === "aircraft" && on && ('));
  assert.doesNotMatch(row, /freshTick|unitSystem|getZoom|Date\.now/, "a value an off row shows is missing from its facts");
});
