// Country borders, coast and state lines: tiled, detailed, never smoothed.
//   npx tsx --test client/src/lib/borders.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  addBorders, borderCard, borderLayerDefs, borderStatusNote, dispose, disposeBorders, isBorderLayer, maxFeatures, vramBudget,
  BORDER_ATTRIBUTION, BORDER_DISPUTED_ID, BORDER_LINE_ID, BORDER_STATE_ID, BORDERS_ADMIN1_TILES, BORDERS_COUNTRY_TILES, BORDERS_META,
} from "./borders.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const tiles = path.join(here, "..", "..", "public", "tiles");
const page = fs.readFileSync(path.join(here, "..", "pages", "datamap.tsx"), "utf8");

function fakeMap(first: Array<{ id: string; type: string }> = []) {
  const layers = [...first];
  const sources = new Map<string, any>();
  return {
    layers, sources,
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s); }, removeSource: (id: string) => { sources.delete(id); },
    getLayer: (id: string) => layers.find((l) => l.id === id),
    addLayer: (d: any, before?: string) => { const i = before ? layers.findIndex((l) => l.id === before) : -1; layers.splice(i < 0 ? layers.length : i, 0, d); },
    removeLayer: (id: string) => { layers.splice(layers.findIndex((l) => l.id === id), 1); },
    getStyle: () => ({ layers }),
  };
}

test("country borders never load the state lines' file, and the reverse", () => {
  const map = fakeMap();
  addBorders(map, "country", "https://x/tiles/" + BORDERS_COUNTRY_TILES);
  assert.deepEqual([...map.sources.values()].map((s) => s.url), ["pmtiles://https://x/tiles/borders_country.pmtiles"]);
  assert.equal([...map.sources.values()][0].attribution, BORDER_ATTRIBUTION, "ODbL credit rides on the source");
  disposeBorders("country");
  addBorders(map, "admin1", "https://x/tiles/" + BORDERS_ADMIN1_TILES);
  assert.deepEqual([...map.sources.values()].map((s) => s.url), ["pmtiles://https://x/tiles/borders_admin1.pmtiles"]);
  dispose();
  assert.equal(map.layers.length + map.sources.size, 0, "teardown leaves nothing behind");
});

test("state lines sit under country lines, and both under planes and labels, in either order", () => {
  for (const order of [["country", "admin1"], ["admin1", "country"]] as const) {
    const map = fakeMap([{ id: "imagery", type: "raster" }, { id: "ships", type: "symbol" }]);
    for (const s of order) addBorders(map, s, "u");
    assert.deepEqual(map.layers.map((l) => l.id), ["imagery", BORDER_STATE_ID, BORDER_LINE_ID, BORDER_DISPUTED_ID, "ships"], order.join(" then "));
    dispose();
  }
});

test("only disputed borders are dashed", () => {
  const dashed = [...borderLayerDefs("country"), ...borderLayerDefs("admin1")].filter((d) => (d.paint as any)["line-dasharray"]).map((d) => d.id);
  assert.deepEqual(dashed, [BORDER_DISPUTED_ID]);
});

test("speed: one layer for borders and coast, plain joins and caps", () => {
  const solid = borderLayerDefs("country").filter((d) => d.id !== BORDER_DISPUTED_ID);
  assert.equal(solid.length, 1);
  for (const d of [...borderLayerDefs("country"), ...borderLayerDefs("admin1")]) assert.equal(d.layout, undefined, `${d.id} rounds nothing`);
});

test("cards name what the source names, and take no side on a disputed line", () => {
  const c = borderCard(BORDER_LINE_ID, [{ properties: { k: "b", a: "Norway", ca: "NO", b: "Sweden", cb: "SE" } }]);
  assert.equal(c.title, "International border");
  assert.equal(c.subtitle, "Norway — Sweden");
  const coast = borderCard(BORDER_LINE_ID, [{ properties: { k: "c", a: "Sweden", ca: "SE" } }]);
  assert.equal(coast.title, "Coastline");
  assert.equal(coast.subtitle, "Sweden");
  assert.equal(borderCard(BORDER_LINE_ID, [{ properties: { k: "c" } }]).subtitle, "Country not named in the source");
  assert.equal(borderCard(BORDER_LINE_ID, [{ properties: { k: "c", a: "Sweden", ca: "SE" } }, { properties: { k: "b", a: "Norway", ca: "NO", b: "Sweden", cb: "SE" } }]).subtitle, "Norway — Sweden", "where a border reaches the sea, the border is the answer");
  const d = borderCard(BORDER_DISPUTED_ID, [{ properties: { k: "b", dis: 1 } }]);
  assert.equal(d.title, "Disputed border");
  assert.match(d.body, /both are drawn; the map takes no side/);
  assert.match(borderCard(BORDER_STATE_ID, [{ properties: { adm0: "Brazil", iso: "BR" } }]).subtitle, /Inside Brazil/);
  for (const id of [BORDER_LINE_ID, BORDER_DISPUTED_ID, BORDER_STATE_ID]) assert.ok(isBorderLayer(id));
  assert.ok(!isBorderLayer("tz-borders"));
});

test("status notes state source, licence and limits", () => {
  assert.match(borderStatusNote("country", null), /OpenStreetMap.*ODbL.*Dashed = disputed.*not survey-grade/);
  assert.match(borderStatusNote("admin1", { state_countries: 200 }), /200 countries and territories/);
});

test("the committed files exist, stay inside the size budget, and the build is inside the declared cap", () => {
  const meta = JSON.parse(fs.readFileSync(path.join(tiles, BORDERS_META), "utf8"));
  assert.ok(meta.border_lines + meta.state_lines < maxFeatures);
  assert.ok(vramBudget > 0);
  assert.equal(meta.licence, "ODbL 1.0");
  assert.ok(meta.source_points > 50_000_000, "built from the full-detail coastline, not a generalised one");
  for (const f of [BORDERS_COUNTRY_TILES, BORDERS_ADMIN1_TILES]) {
    const mb = fs.statSync(path.join(tiles, f)).size / 1e6;
    assert.ok(mb > 1 && mb < 70, `${f} is ${mb.toFixed(1)} MB`);
  }
});

test("the page draws both layers from the tiles, and nothing on a map event", () => {
  assert.ok(page.includes('addBorders(map, "country"') && page.includes('addBorders(map, "admin1"'));
  assert.ok(!page.includes('fetch("/api/data/boundaries'), "the coarse whole-world files are not fetched by the map");
});
