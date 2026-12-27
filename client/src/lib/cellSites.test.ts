import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  addCellSitesLayer, cellCarrier, cellFeatures, cellLayerDef, cellSiteDetail, cellSitesStatusNote, firstZooms, removeCellSitesLayer,
  CELL_CARRIER_COLOR, CELL_CARRIER_ORDER, CELL_SITES_ID, CELL_SITES_LIMIT_NOTE, CELL_SITES_MAX_FEATURES, type CellDoc, type CellRow,
} from "./cellSites.ts";
import { TOWER_CLASS_ICON } from "./commTowers.ts";

const DOC: CellDoc = {
  as_of: "2025-08-25", filings: 3, count: 2, on_buildings: 1, unregistered: 1, holders: ["Cellco Partnership", "NEW CINGULAR WIRELESS PCS, LLC", "Texas RSA 6 Limited Partnership"],
  rows: [
    [35.2, -80.8, "building", 41.4, 0, "Charlotte, NC", [[0, "KNKA1", 7], [1, "KNKB2", 8]]],
    [31, -100, "other", 0, 1002593, "", [[2, "KNKC3", 9]]],
    [999, 0, "tower", 1, 0, "x", [[0, "", 1]]],
  ],
};

test("a carrier is named only where the licence holder's name says so", () => {
  assert.equal(cellCarrier("AT&T Mobility Spectrum, LLC"), "att");
  assert.equal(cellCarrier("Rural Cellular Corporation"), "verizon");
  assert.equal(cellCarrier("NH #1 Rural Cellular, Inc."), "other", "a different company with a similar name");
  assert.equal(cellCarrier("USCOC of Greater Iowa, LLC"), "usc");
  assert.equal(cellCarrier("Los Angeles SMSA Limited Partnership"), "other");
});

test("features carry the row index, the structure and one carrier; bad positions are dropped; the cap matches the build", () => {
  const f = cellFeatures(DOC).features as { properties: unknown }[];
  assert.deepEqual(f.map((x) => x.properties), [{ i: 0, k: "building", c: "att", z: 0 }, { i: 1, k: "other", c: "other", z: 1 }]);
  assert.match(readFileSync(new URL("../../../scripts/cell_sites_build.py", import.meta.url), "utf8"), new RegExp(`MAX_FEATURES = ${CELL_SITES_MAX_FEATURES}\\b`));
});

test("zoomed out, only sites that could be drawn are handed to the map; from zoom 9 every one is", () => {
  const near = [[-80.84, 35.22, false], [-80.8401, 35.22, true], [-100, 31, false]] as const, z = firstZooms(near);
  assert.ok(z[1] < z[0], "of two in one square the one on a building goes first");
  assert.equal(z[0], 9); assert.ok(z[2] <= 1);
  assert.equal(firstZooms([]).length, 0);
  const d = JSON.parse(readFileSync(new URL("../../public/cellsites/cell_sites.json", import.meta.url), "utf8")) as CellDoc;
  const all = cellFeatures(d).features as { properties: { z: number; k: string } }[], at = (n: number) => all.filter((f) => f.properties.z <= n).length;
  assert.ok(at(3) < 3000 && at(4) < 8000, `${at(3)} ${at(4)}`); assert.equal(at(9), all.length);
  assert.deepEqual((cellLayerDef() as { filter: unknown }).filter, ["<=", ["get", "z"], ["floor", ["zoom"]]]);
});

test("the glyph is the structure's (no dots) and the colour is the carrier's", () => {
  const def = cellLayerDef() as { type: string; layout: Record<string, unknown[]>; paint: Record<string, unknown[]> };
  assert.equal(def.type, "symbol");
  assert.ok(def.layout["icon-image"].includes(TOWER_CLASS_ICON.building));
  for (const c of CELL_CARRIER_ORDER) assert.ok(def.paint["icon-color"].includes(CELL_CARRIER_COLOR[c]), c);
});

test("added once, and layer and source both go when it is switched off", () => {
  const s = new Map<string, unknown>(), l = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => s.get(id), addSource: (id: string, x: unknown) => { s.set(id, x); }, removeSource: (id: string) => { s.delete(id); },
    getLayer: (id: string) => l.get(id), addLayer: (d: unknown) => { l.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { l.delete(id); },
  };
  addCellSitesLayer(map, DOC); addCellSitesLayer(map, DOC);
  assert.deepEqual([s.size, l.size, l.has(CELL_SITES_ID)], [1, 1, true]);
  assert.equal(removeCellSitesLayer(map), true); assert.deepEqual([s.size, l.size], [0, 0]);
});

test("the card names every licence holder, says what is not stated, and says rooftops are missing", () => {
  const c = cellSiteDetail(0, DOC, "metric")!, f = c.facts.map((x) => `${x.label}: ${x.value}`);
  assert.equal(c.title, "Cell site, Charlotte, NC"); assert.equal(c.subtitle, "AT&T licence · Verizon licence");
  assert.ok(f.includes("Licence holder: Cellco Partnership (call sign KNKA1)") && f.includes("Licence holder: NEW CINGULAR WIRELESS PCS, LLC (call sign KNKB2)"));
  assert.ok(f.includes("Height of the structure: 41 m")); assert.ok(c.body.includes(CELL_SITES_LIMIT_NOTE));
  const u = cellSiteDetail(1, DOC, "metric")!;
  assert.equal(u.title, "Cell site"); assert.equal(u.stats.length, 0);
  assert.ok(u.facts.some((x) => x.label === "Structure" && x.value === "not stated") && u.facts.some((x) => x.label === "FCC tower registration" && x.value === "1002593"));
  assert.equal(cellSiteDetail(99, DOC), null);
  assert.match(cellSitesStatusNote(DOC), /2 cell sites from 3 licence entries: 1 on a building.*2025-08-25/);
});

test("the committed file: every row draws, and each opens a card", () => {
  const d = JSON.parse(readFileSync(new URL("../../public/cellsites/cell_sites.json", import.meta.url), "utf8")) as CellDoc & { rows: CellRow[] };
  assert.equal(cellFeatures(d).features.length, d.count); assert.ok(d.rows.length > 20_000);
  for (let i = 0; i < d.rows.length; i += 997) { const c = cellSiteDetail(i, d); assert.ok(c && c.facts[0].value !== "not stated" && !/undefined|NaN/.test(JSON.stringify(c)), String(i)); }
});
