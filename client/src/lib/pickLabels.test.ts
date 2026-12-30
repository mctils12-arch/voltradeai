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
    ["pipelines-line", { n: "Shin Oak Pipeline", op: "ENTERPRISE PRODUCTS" }, "Shin Oak Pipeline"],
    ["pipelines-line", { op: "Raven Butene-1, LLC" }, "Raven Butene-1, LLC pipeline"],
    ["rail-network-line", { ln: "BNSF · HOUSTON (BNSF)" }, "BNSF · HOUSTON (BNSF)"],
    ["comm-towers", { r: "1280231", o: "Houston Cellular" }, "Tower, Houston Cellular"],
    ["plate-readers", { id: 14020468102, op: "Lowe's" }, "License plate reader, Lowe's"],
    ["asset-events-incidents", { op: "SHELL PIPELINE CO., L.P.", year: 2020, city: "HARRIS, TX" }, "Shell Pipeline Co., L.P., 2020"],
    ["earthquakes-sym", { mag: 4.5, place: "17 km NNE of Parral, Mexico" }, "M4.5, 11 mi NNE of Parral, Mexico"],
    ["qh-pts", { m: 9.2, pl: "Alaska" }, "M9.2, Alaska"],
    ["meteors-sym", { date: "2024-12-03 16:15:00" }, "Meteor blast, Dec 3, 2024"],
    ["trains-icons", { label: "F4", id: "F4" }, "Train F4"],
    ["buoys-sym", { station: "ILOH1" }, "Buoy ILOH1"],
    ["coalmine-pt", { mineId: "M0140.B1", mineName: "Black Thunder Mine" }, "Black Thunder Mine"],
    ["lngshipyard-pt", { id: "hanwha-philly-sy", shipbuilder: "Hanwha Philly Shipyard" }, "Hanwha Philly Shipyard"],
    ["powergrid_hifld_sub-pt", { name: "TAP142760" }, "Substation"],
    ["powergrid_hifld_sub-pt", { name: "CEDAR BAYOU" }, "Cedar Bayou"],
    ["roads-line", { ref: "I-69", id: "TX:IH0069-KG:43.295" }, "I-69"],
    ["sites-icons", { name: "Port of Oakland" }, ""],
  ] as Array<[string, Record<string, unknown>, string]>) assert.equal(pickLabel(layer, p), want, layer);
});

test("and the tap picker uses them", () => {
  const f = { layer: { id: "dams-symbol", type: "symbol" }, geometry: { type: "Point", coordinates: [0, 0] }, properties: { id: "WA00262", n: "Grand Coulee Dam" } };
  const map = { project: () => ({ x: 0, y: 0 }), unproject: () => ({ lng: 0, lat: 0 }), getPaintProperty: () => undefined, getLayoutProperty: () => undefined, queryRenderedFeatures: () => [f] } as PickMap;
  registerClickTarget(map, "dams-symbol", () => {});
  assert.deepEqual(candidatesAt(map, { x: 1, y: 1 }, true, () => "Dams").map((c) => c.label), ["Grand Coulee Dam"]);
});
