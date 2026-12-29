import { test } from "node:test";
import assert from "node:assert/strict";
import { pickLabel } from "./pickLabels.ts";
import { candidatesAt, type PickMap } from "./tapPick.ts";
import { registerClickTarget } from "./mapInteractions.ts";

test("the list names dams, tests, facilities, refineries, minerals and platforms as their cards do", () => {
  for (const [layer, p, want] of [
    ["dams-symbol", { id: "WA00262", n: "Grand Coulee Dam" }, "Grand Coulee Dam"],
    ["dams-symbol", { id: "WA00262" }, "Dam WA00262"],
    ["nuke-pts", { n: "TRINITY", d: "1945-07-16" }, "Trinity"],
    ["nuke-year", { n: "NA", d: "1962-01-01" }, "Unnamed test, 1962"],
    ["nukefac-pt", { n: "La Hague site" }, "La Hague site"],
    ["nukeacc-pt", { n: "Green Run" }, "Green Run"],
    ["refineries", { site: "BAYTOWN", co: "EXXONMOBIL REFINING & SUPPLY CO" }, "Baytown refinery"],
    ["critical-minerals", { n: "Mountain Pass deposit" }, "Mountain Pass deposit"],
    ["offshore-platforms", { n: "GC 640 A" }, "GC 640 A"],
    ["pfas-pts", { name: "CITY OF PLANO" }, "City of Plano"],
    ["sites-icons", { name: "Port of Oakland" }, ""],
  ] as Array<[string, Record<string, unknown>, string]>) assert.equal(pickLabel(layer, p), want, layer);
});

test("and the tap picker uses them", () => {
  const f = { layer: { id: "dams-symbol", type: "symbol" }, geometry: { type: "Point", coordinates: [0, 0] }, properties: { id: "WA00262", n: "Grand Coulee Dam" } };
  const map = { project: () => ({ x: 0, y: 0 }), unproject: () => ({ lng: 0, lat: 0 }), getPaintProperty: () => undefined, getLayoutProperty: () => undefined, queryRenderedFeatures: () => [f] } as PickMap;
  registerClickTarget(map, "dams-symbol", () => {});
  assert.deepEqual(candidatesAt(map, { x: 1, y: 1 }, true, () => "Dams").map((c) => c.label), ["Grand Coulee Dam"]);
});
