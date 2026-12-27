// Oil and gas wells layer helpers (client/src/lib/wells.ts). Run:
// npx tsx --test client/src/lib/wells.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import { iconNames } from "./mapIcons.ts";
import { WELL_STATUS_ORDER, WELL_STATUS_COLOR, ASSET_STATUS_ORDER } from "./assetStatus.ts";
import {
  WELL_KIND_ORDER, WELL_KIND_ICON, WELL_KIND_LABEL, WELL_LAYER_ID, WELL_SOURCE_ID, WELL_SOURCE_LAYER,
  wellLayerDef, wellIconExpression, wellColorExpression, addWellLayer, removeWellLayer, wellDetail, wellLegendRows, wellStatusNote,
  wellAggLayerDefs, wellAggDetail, WELL_AGG_LEVELS, WELL_AGG_ICON,
} from "./wells.ts";

const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));

test("every purpose is a registry symbol; every status (the six + wells-only `completed`) a distinct colour", () => {
  const names = iconNames();
  for (const k of WELL_KIND_ORDER) {
    assert.ok(names.includes(WELL_KIND_ICON[k]), `${WELL_KIND_ICON[k]} not in the icon registry`);
    assert.ok(WELL_KIND_LABEL[k].length > 5);
  }
  assert.equal(new Set(WELL_KIND_ORDER.map((k) => WELL_KIND_ICON[k])).size, WELL_KIND_ORDER.length);
  assert.deepEqual(WELL_STATUS_ORDER.filter((s) => s !== "completed"), [...ASSET_STATUS_ORDER]);
  assert.equal(new Set(WELL_STATUS_ORDER.map((s) => WELL_STATUS_COLOR[s])).size, WELL_STATUS_ORDER.length);
});

test("map expressions and Legend rows come from the same tables", () => {
  const icon = wellIconExpression() as unknown[];
  for (const k of WELL_KIND_ORDER) assert.equal(icon[icon.indexOf(k) + 1], WELL_KIND_ICON[k]);
  const color = wellColorExpression() as unknown[];
  for (const s of WELL_STATUS_ORDER.filter((x) => x !== "unknown")) assert.equal(color[color.indexOf(s) + 1], WELL_STATUS_COLOR[s]);
  assert.equal(color[color.length - 1], WELL_STATUS_COLOR.unknown);
  const rows = wellLegendRows();
  assert.deepEqual(rows.kinds.map((r) => r.icon), WELL_KIND_ORDER.map((k) => WELL_KIND_ICON[k]));
  assert.deepEqual(rows.statuses.map((r) => r.status), [...WELL_STATUS_ORDER]);
  for (const r of rows.statuses) assert.equal(r.color, WELL_STATUS_COLOR[r.status]);
});

test("one symbol layer on the tileset's vector source, valid under the style spec, decluttered below z9", () => {
  const def = wellLayerDef() as { type: string; "source-layer": string; layout: Record<string, unknown> };
  assert.equal(def.type, "symbol");
  assert.equal(def["source-layer"], WELL_SOURCE_LAYER);
  assert.deepEqual(def.layout["icon-allow-overlap"], ["step", ["zoom"], false, 9, true]);
  const style = { version: 8 as const, sources: { [WELL_SOURCE_ID]: { type: "vector" as const, url: "pmtiles:///tiles-r2/wells_x.pmtiles" } }, layers: [def] };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
});

test("add then remove leaves nothing behind (teardown on toggle-off); the source is the tileset's, never a file name here", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, Record<string, unknown>>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s as Record<string, unknown>); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addWellLayer(map, { type: "vector", url: "pmtiles:///tiles-r2/wells_v.pmtiles" });
  addWellLayer(map, { type: "vector", url: "pmtiles:///tiles-r2/wells_v.pmtiles" });
  assert.deepEqual([...layers.keys()], ["wells-agg-0", "wells-agg-2", "wells-agg-4", "wells-agg-5", WELL_LAYER_ID]);
  assert.equal(sources.get(WELL_SOURCE_ID)?.url, "pmtiles:///tiles-r2/wells_v.pmtiles");
  assert.match(String(sources.get(WELL_SOURCE_ID)?.attribution), /OGA/);
  assert.equal(removeWellLayer(map), true);
  assert.equal(layers.size + sources.size, 0);
});

test("card: a BOEM completed well never reads producing; depths through units; register words kept", () => {
  const c = wellDetail({ source: "boem", status: "completed", code: "Borehole completed (BOEM COM)", kind: "development",
    purpose: "Development", n: "001 ST00BP00", op: "Shell Offshore Inc.", spud: "2002-03-01", since: "2003-01-15",
    td_m: 6096, wd_m: 1311.2, sid: "608124000100" }, "metric");
  const f = facts(c);
  assert.equal(f.Status, "Borehole completed (BOEM COM); the register does not say whether it is producing");
  assert.equal(f["Status since"], "2003-01-15 (as the register states)");
  assert.equal(f["Measured depth"], "6096 m (BOEM, published in feet)");
  assert.equal(f["Production volume"], "not in our sources");
  assert.match(c.body, /NAD27/);
  assert.match(c.body, /Register id: 608124000100/);
  assert.equal(facts(wellDetail({ source: "boem", status: "completed", wd_m: 1311.2 }, "imperial"))["Water depth"], "4302 ft (BOEM, published in feet)");
  assert.ok(!/\bunknown\b|NaN|undefined|\bnull\b/i.test(JSON.stringify(c)));
});

test("card: Sodir producing well and the drilling rig the register names; NSTA attribution", () => {
  const s = wellDetail({ source: "sodir", status: "operating", code: "Producing (Sodir)", kind: "development", n: "25/11-G-1",
    rig: "GRANE", rigtype: "CONDEEP 4 SHAFTS, fixed", content: "OIL", u: "https://factpages.sodir.no/wellbore/x" }, "metric");
  const fs = facts(s);
  assert.equal(fs.Status, "Producing or injecting (as the register states): Producing (Sodir)");
  assert.equal(fs["Drilled by"], "GRANE (CONDEEP 4 SHAFTS, fixed), as the register names it");
  assert.equal(fs.Found, "OIL (Sodir)");
  assert.equal(s.sourceUrl, "https://factpages.sodir.no/wellbore/x");
  const n = wellDetail({ source: "nsta", status: "construction", code: "Constructing (NSTA well operational status)", kind: "exploration" }, "metric");
  assert.match(n.body, /Contains information provided by the OGA/);
  assert.equal(facts(n).Operator, "not in our sources");
  assert.equal(wellDetail({ status: "bogus" }, "metric").subtitle, "Well, purpose not stated · Status not stated by the source");
});

test("status line names every register, its count and its age (Law V)", () => {
  const n = wellStatusNote({ sources: [{ id: "boem", as_of: "2026-12-08", feature_count: 56502 }, { id: "sodir", as_of: "2026-12-08", feature_count: 9671 }] });
  assert.match(n, /BOEM 56,502 \(as of 2026-12-08\)/);
  assert.match(n, /Sodir 9,671/);
  assert.match(wellStatusNote(null), /no tileset served/);
});

test("the map draws purpose + status mark: every (purpose, status) icon the expression can name is in the registry", () => {
  const names = new Set(iconNames());
  for (const k of WELL_KIND_ORDER) for (const s of WELL_STATUS_ORDER) assert.ok(names.has(`${WELL_KIND_ICON[k]}--${s}`), `${k}--${s}`);
  const e = JSON.stringify((wellLayerDef() as { layout: Record<string, unknown> }).layout["icon-image"]);
  assert.ok(e.startsWith('["concat"') && e.includes('"--"'));
  for (const r of wellLegendRows().statuses) assert.ok(names.has(r.icon), r.icon);
});

test("the z0-z5 aggregate: one layer per level, zoom ranges that tile 0..6 without overlap, valid, labelled as an aggregate", () => {
  const defs = wellAggLayerDefs() as { id: string; minzoom: number; maxzoom: number; filter: unknown[]; layout: Record<string, unknown> }[];
  assert.deepEqual(defs.map((d) => [d.minzoom, d.maxzoom]), [[0, 2], [2, 4], [4, 5], [5, 6]]);
  for (const [i, d] of defs.entries()) assert.deepEqual(d.filter, ["==", ["get", "zl"], WELL_AGG_LEVELS[i][0]]);
  assert.ok(iconNames().includes(WELL_AGG_ICON));
  const style = { version: 8 as const, glyphs: "https://x/{fontstack}/{range}.pbf",
    sources: { wells: { type: "vector" as const, url: "pmtiles:///tiles-r2/wells_x.pmtiles" } }, layers: defs };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
  const c = wellAggDetail({ point_count: 1204, zl: 4, cell_deg: 2, c_abandoned: 800, c_completed: 404 });
  assert.equal(c.title, "1,204 wells in this area; zoom in for each well");
  assert.match(JSON.stringify(c.facts), /cell's centre, not a well/);
  assert.equal(c.sourceTag, "AGGREGATE");
  assert.deepEqual(c.facts.slice(0, 2).map((f) => [f.label, f.value]), [["Completed", "404"], ["Abandoned or decommissioned", "800"]]);
});

test("Law IV: declared cap and VRAM budget, module dispose() tears down what was added; status line from the tileset entry and the clock", async () => {
  const mod = await import("./wells.ts");
  const { verifyLayerContract } = await import("../render/layerContract.ts");
  assert.deepEqual(verifyLayerContract("wells", mod as never), []);
  const layers = new Map<string, unknown>(); const sources = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  mod.addWellLayer(map, { type: "vector", url: "pmtiles:///tiles-r2/wells_x.pmtiles" });
  assert.ok(layers.size > 0);
  mod.dispose();
  mod.dispose();
  assert.equal(layers.size + sources.size, 0);
  const now = Date.parse("2026-12-10T12:00:00Z");
  const entry = { held: null, manifest: { built_at: "2026-12-08T21:37:20Z", source_date: "2026-12-08",
    tileset: { sublayers: [{ id: "wells_agg", feature_count: 601 }, { id: "wells", feature_count: 79568 }] } } };
  const line = mod.wellStatusLine(entry, now);
  assert.match(line, /79,568 \(BOEM, Sodir, NSTA\)/);
  assert.match(line, /registers as of 2026-12-08 \(2 days ago\)/);
  assert.match(line, /built 1 day ago/);
  assert.match(mod.wellStatusLine({ ...entry, held: { since: 1, reason: "x" } }, now), /last one it read/);
  assert.match(mod.wellStatusLine(null, now), /no tileset is served yet/);
});

test("served with the site: a pmtiles source at the page's own address, and a WGS84 BOEM position is not called NAD27", async () => {
  const { wellSource, WELL_TILES } = await import("./wells.ts");
  const { tilePath } = await import("./tilePath.ts");
  assert.deepEqual(wellSource(`https://x.test${tilePath(WELL_TILES)}`), { type: "vector", url: "pmtiles://https://x.test/tiles/wells.pmtiles", minzoom: 0, maxzoom: 10 });
  const c = wellDetail({ source: "boem", status: "abandoned", datum: "wgs84", kind: "development" }, "metric");
  assert.match(c.body, /converts it to WGS84/);
  assert.doesNotMatch(c.body, /NAD27/);
});
