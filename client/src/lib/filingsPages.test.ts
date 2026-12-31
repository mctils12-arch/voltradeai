// The Layers list holds what draws on the map; what doesn't is a page in the Data menu (Mike, 2026-12-29).
// Pinned here: no row that draws nothing comes back, no page is lost with its row, a browser that still has one
// of the old rows switched on starts nothing, and port dwell stands with the map layers.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { FILINGS_PAGES, mapRows, OFF_MAP, offMapNote } from "./filingsPages.ts";
import { bootMapView, layersToSave, reconcileLayers } from "./mapViewMemory.ts";

const here = path.dirname(new URL(import.meta.url).pathname);
const read = (rel: string) => readFileSync(path.resolve(here, rel), "utf8");
const datamap = read("../pages/datamap.tsx");
const home = read("../pages/home.tsx");
type Row = { id: string; group: string; status: string; band: { id: string } };
const registry = (JSON.parse(read("../../../datacore/layers.json")) as { layers: Row[] }).layers;

test("the 19 filings rows and Everything Graph are out, and each is one the registry itself places nowhere", () => {
  assert.equal(OFF_MAP.size, 20);
  for (const id of OFF_MAP) {
    const row = registry.find((l) => l.id === id);
    assert.ok(row, `${id} is still a source in the registry`);
    assert.equal(row!.band.id, "unplaced", `${id} draws nothing on the map`);
    assert.ok(row!.group === "filings" || row!.group === "graph", `${id} was in the two groups that left the list`);
  }
});

test("nothing that draws leaves the list, and no row is left in the groups that are gone", () => {
  const rows = mapRows(registry);
  assert.equal(rows.length, registry.length - 20);
  assert.deepEqual(registry.filter((l) => l.band.id !== "unplaced" && !rows.some((r) => r.id === l.id)).map((l) => l.id), []);
  assert.deepEqual(rows.filter((l) => l.group === "filings" || l.group === "graph").map((l) => l.id), []);
  assert.equal(rows.find((l) => l.id === "portdwell")?.group, "live", "port dwell stands with the ships");
  assert.deepEqual(rows.filter((l) => l.group === "live").map((l) => l.id).slice(0, 4), ["aircraft", "vessels", "cable_ships", "portdwell"]);
  assert.equal(registry.find((l) => l.id === "portdwell")?.group, "filings", "the served registry is not written to");
  assert.deepEqual(mapRows([{ id: "imagery", group: "base" }, { id: "portdwell", group: "filings" }]), [{ id: "imagery", group: "base" }, { id: "portdwell", group: "live" }]);
  assert.deepEqual(mapRows([]), []);
  // the page's list, its search and its counts all read `layers`, which is set from here
  assert.match(datamap, /setLayers\(planes \? planesOnly\(reg\.layers\) : mapRows\(reg\.layers\)\);/);
  assert.equal((datamap.match(/setLayers\(/g) ?? []).length - (datamap.match(/\?\.setLayers\(/g) ?? []).length, 1, "one way in");
});

test("a new source that draws nothing is decided on, not slipped into the list", () => {
  // the two that are still rows; a page of its own opens from each
  const known = ["grid_demand", "grid_generation"];
  const undrawn = mapRows(registry).filter((l) => l.band.id === "unplaced" && l.status === "live").map((l) => l.id).sort();
  assert.deepEqual(undrawn, known, "a row that draws nothing: add it to lib/filingsPages.ts, or to this list with a reason");
});

test("every filings page opens from the Data menu, on a computer and in the phone's More sheet", () => {
  const filings = registry.filter((l) => l.group === "filings").map((l) => l.id).sort();
  assert.deepEqual(FILINGS_PAGES.map((p) => p.id).sort(), filings, "one entry for each row the group had");
  assert.equal(new Set(FILINGS_PAGES.map((p) => p.hash)).size, FILINGS_PAGES.length);
  assert.equal(new Set(FILINGS_PAGES.map((p) => p.label)).size, FILINGS_PAGES.length);
  assert.match(home, /items: FILINGS_PAGES\.map\(p => \(\{/);
  assert.match(home, /action: \{ kind: "hash" as const, hash: p\.hash \}/);
  assert.match(home, /\.\.\.NAV_MENUS\.flatMap\(m => m\.groups\.filter\(g => g\.wide\)\)/, "the phone's sheet reads the same list");
  const icons = /const FILINGS_ICONS[^{]*\{([\s\S]*?)\n\};/.exec(home);
  for (const p of FILINGS_PAGES) {
    assert.ok(new RegExp(`\\b${p.id}: <`).test(icons![1]), `${p.id} has an icon`);
    assert.ok(p.label.length <= 18 && p.description.length <= 40, `${p.label}: short enough for the menu`);
    // the address opens a page: on a fresh load, and when the menu sets it on an open map
    const set = new RegExp(`const \\[(\\w+), (set\\w+)\\] = useState\\(\\(\\) => window\\.location\\.hash === "${p.hash}"\\);`).exec(datamap);
    assert.ok(set, `${p.hash} opens a page on load`);
    assert.ok(datamap.includes(`${set![2]}(window.location.hash === "${p.hash}");`), `${p.hash} opens from the menu`);
    const view = new RegExp(`\\{${set![1]} && \\(\\s*<(\\w+) `).exec(datamap);
    assert.ok(view, `${p.hash} draws its page`);
    const file = new RegExp(`import ${view![1]} from "\\./(\\w+)";`).exec(datamap);
    assert.ok(file && existsSync(path.resolve(here, `../pages/${file[1]}.tsx`)), `${view![1]} exists`);
  }
});

test("Everything Graph is linked from nowhere, and its page is still there to put back", () => {
  assert.doesNotMatch(home, /data-graph|#\/data\/graph/);
  assert.doesNotMatch(datamap, /hash = "#\/data\/graph"/);
  assert.match(datamap, /\{graphOpen && \(\s*<GraphView /, "its address still answers");
});

test("a browser that has an old row switched on starts nothing for it and forgets it", () => {
  const boot = bootMapView({ v: 1, layers: ["aircraft", "graph", "insider", "portdwell", "shadowstats"], camera: null }, { allOff: false, safe: false });
  const r = reconcileLayers(boot.layers, mapRows(registry));
  assert.deepEqual(Object.keys(r.enabled).filter((k) => r.enabled[k]).sort(), ["aircraft", "portdwell"]);
  assert.deepEqual(r.held, []);
  assert.deepEqual(layersToSave(r.enabled, r.held, new Set(mapRows(registry).map((l) => l.id))), ["aircraft", "portdwell"]);
  // before the list has arrived the saved ids are still set: nothing on the page listens to them any more
  for (const id of OFF_MAP) assert.ok(!new RegExp(`enabled\\.${id}\\b|enabled\\["${id}"\\]`).test(datamap), `${id} has no effect left`);
});

test("asked to switch one on, the assistant's command says where the page is", () => {
  assert.equal(offMapNote("insider"), "Insider trades is a page, not a map layer. It opens from Data in the menu");
  assert.equal(offMapNote("graph"), "that is not a map layer");
  assert.equal(offMapNote("aircraft"), null);
  assert.match(datamap, /if \(!meta\) return offMapNote\(id\) \?\?/);
});
