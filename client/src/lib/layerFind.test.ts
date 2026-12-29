// Run: npx tsx --test client/src/lib/layerFind.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { findLayers, type FindEntry } from "./layerFind.ts";

const read = (rel: string) => fs.readFileSync(new URL(rel, import.meta.url), "utf8");
const registry = JSON.parse(read("../../../datacore/layers.json")) as { layers: { id: string; name: string; group?: string }[] };
const entries: FindEntry[] = registry.layers.map((l) => ({ id: l.id, name: l.name, group: l.group ?? "" }));
const ids = (q: string) => findLayers(entries, q).map((e) => e.id);

test("the words a visitor types find the layer the source calls something else", () => {
  for (const [q, id] of [["earthquake", "earthquakes"], ["quake", "earthquakes"], ["plane", "aircraft"], ["planes", "aircraft"], ["flights", "aircraft"],
    ["ship", "vessels"], ["Boats", "vessels"], ["train", "trains"], ["borders", "boundaries"], ["wildfire", "fires"], ["radar", "weather"], ["webcam", "cameras_caltrans"],
    ["city", "places"], ["reactor", "nukefacilities"], ["pollution", "no2"], ["satellites", "orbital_sats"], ["highway", "roads"]] as const) {
    assert.ok(ids(q).includes(id), `"${q}" finds ${id}: ${ids(q).slice(0, 8).join(", ")}`);
  }
});

test("a name that has the word comes before one that only means it, and a half-typed word is enough", () => {
  assert.ok(ids("earthq").includes("earthquakes"));
  assert.equal(ids("ship")[0], "cable_ships", "named so");
  assert.ok(ids("ship").indexOf("vessels") < 6);
  assert.deepEqual(ids("volcano alert"), ["volcanoes"], "every word has to fit");
  assert.ok(ids("texas").includes("powergrid_tx"));
});

test("the group's own name finds its layers, after the ones named so; nothing typed or nothing meant finds nothing", () => {
  const some: FindEntry[] = [{ id: "a", name: "Seafloor", group: "Base" }, { id: "b", name: "Base stations", group: "Live tracking" }];
  assert.deepEqual(findLayers(some, "base").map((e) => e.id), ["b", "a"]);
  assert.deepEqual(ids(""), []);
  assert.deepEqual(ids("   "), []);
  assert.deepEqual(ids("zzxq"), []);
});

test("a region family is found by its regions", () => {
  const fam: FindEntry = { id: "family_powergrid", name: "Power grid", group: "Power grid", also: ["Texas", "Côte d'Ivoire"] };
  for (const q of ["texas", "cote", "power"]) assert.equal(findLayers([fam], q).length, 1, q);
});

test("wiring: the box is the panel's first row, its results are the panel's own rows, and Escape only empties it", () => {
  const page = read("../pages/datamap.tsx"), box = read("../components/LayerFinder.tsx"), css = read("../mapTidy.css");
  assert.ok(page.indexOf("<LayerFinder ") > page.indexOf('<div className="vt-layer-panel-head">'));
  assert.ok(page.indexOf("<LayerFinder ") < page.indexOf("{layers.length > 0 && renderOnNow()}"));
  assert.match(page, /render: \(\) => renderLayerRow\(l\)/, "with their switches");
  assert.match(box, /placeholder="Find a layer"/);
  assert.match(box, /if \(e\.key !== "Escape" \|\| !q\) return;[\s\S]{0,200}e\.stopPropagation\(\);[\s\S]{0,80}setQ\(""\)/);
  assert.match(css, /\.vt-layer-panel:has\(> \.vt-layer-found\) > :is\(\.vt-layer-group, \.vt-layer-onnow, \.vt-layer-countline\) \{ display: none; \}/);
});
