import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { gridAreaCard, gridAreaLabel, registerGridAreas, type GridAreaCard } from "./gridAreas.ts";
import { candidatesAt, decide, type PickMap } from "./tapPick.ts";
import { clickTargetFor } from "./mapInteractions.ts";

test("substation card: name, voltage, operator, source; what is not mapped is one row", () => {
  const c = gridAreaCard({ power: "substation", name: "Marshall Switchyard", voltage: "230000;100000", operator: "Duke Energy", substation: "transmission", "voltage:primary": "230000" });
  assert.equal(c.kind, "substation");
  assert.equal(c.title, "Marshall Switchyard");
  assert.equal(c.subtitle, "Substation · 230 / 100 kV · Duke Energy");
  assert.deepEqual(c.facts.map((f) => f.label), ["Operator", "Voltage", "Substation type"]);
  assert.match(c.body, /OpenStreetMap contributors, ODbL/);
  const bare = gridAreaCard({ power: "substation" });
  assert.equal(bare.title, "Substation");
  assert.deepEqual(bare.facts, [{ label: "Not mapped", value: "operator, voltage" }]);
  assert.equal(gridAreaLabel({ power: "substation", voltage: "138000" }), "138 kV substation");
});

test("power plant card: its energy source and rated output, an English name first", () => {
  const c = gridAreaCard({ power: "plant", name: "三峡", "name:en": "Three Gorges Dam", "plant:source": "hydro", "plant:method": "water-storage", "plant:output:electricity": "22500 MW" });
  assert.equal(c.kind, "powerplant");
  assert.equal(c.title, "Three Gorges Dam");
  assert.deepEqual(Object.fromEntries(c.facts.map((f) => [f.label, f.value])), { "Local name": "三峡", "Energy source": "hydro", Method: "water-storage", "Rated output": "22500 MW", "Not mapped": "operator" });
});

test("a tap inside a substation reaches its card through the tap picker, with no listener on the map", () => {
  const f = { layer: { id: "powergrid_ca_on-substation", type: "fill" }, geometry: { type: "Polygon", coordinates: [] }, properties: { power: "substation", voltage: "500000" } };
  const map = { project: () => ({ x: 0, y: 0 }), unproject: () => ({ lng: 0, lat: 0 }), getPaintProperty: () => undefined, getLayoutProperty: () => undefined, queryRenderedFeatures: () => [f] } as PickMap;
  const pick = () => decide(candidatesAt(map, { x: 5, y: 5 }, true, () => "Ontario"), true);
  assert.equal(pick(), null, "before: nothing answers");
  const opened: GridAreaCard[] = [];
  const undo = registerGridAreas(map, ["powergrid_ca_on"], (c) => opened.push(c));
  const p = pick();
  assert.ok(p && p.kind === "area" && p.label === "500 kV substation");
  const oe: { __vtFeatClaim?: boolean } = {};
  p.handler!({ features: p.features, originalEvent: oe });
  assert.equal(opened[0].title, "500 kV substation");
  assert.equal(oe.__vtFeatClaim, true, "the tap is answered: the card is not folded as a tap on empty ground");
  undo();
  assert.equal(clickTargetFor(map, "powergrid_ca_on-substation"), undefined);
});

test("every grid source the page draws registers its areas", () => {
  const src = readFileSync("client/src/pages/datamap.tsx", "utf8");
  const add = src.slice(src.indexOf("const addGrid = ("), src.indexOf("const removeGrid = ("));
  assert.match(add, /gridDetach\.push\(registerGridAreas\(map, \[src\]/);
});
