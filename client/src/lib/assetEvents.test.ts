// Events on oil and gas assets (client/src/lib/assetEvents.ts). Run:
// npx tsx --test client/src/lib/assetEvents.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import { iconNames } from "./mapIcons.ts";
import { WELL_STATUS_COLOR } from "./assetStatus.ts";
import {
  INCIDENT_ICON, CHANGE_ICON, INCIDENT_COLOR, ASSET_EVENT_SOURCE_ID, INCIDENT_LAYER_ID, CHANGE_LAYER_ID, RAW_NOTE,
  incidentLayerDef, changeLayerDef, addAssetEventLayers, removeAssetEventLayers, assetEventLegendRows, incidentDetail, changeDetail,
} from "./assetEvents.ts";

const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));

test("registry symbols, valid symbol layers, Legend rows from the same tables", () => {
  const names = iconNames();
  for (const i of [INCIDENT_ICON.hl, INCIDENT_ICON.gt, CHANGE_ICON]) assert.ok(names.includes(i), i);
  const style = { version: 8 as const, sources: { [ASSET_EVENT_SOURCE_ID]: { type: "vector" as const, url: "pmtiles:///tiles-r2/x.pmtiles" } },
    layers: [incidentLayerDef(), changeLayerDef()] };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
  const inc = JSON.stringify(incidentLayerDef());
  assert.ok(inc.includes(INCIDENT_COLOR.serious) && inc.includes(INCIDENT_COLOR.other));
  const ch = JSON.stringify(changeLayerDef());
  for (const c of Object.values(WELL_STATUS_COLOR)) assert.ok(ch.includes(c));
  const rows = assetEventLegendRows(true);
  assert.deepEqual(rows.map((r) => r.key), ["hl", "gt", "serious", "change"]);
  assert.deepEqual(assetEventLegendRows().map((r) => r.key), ["hl", "gt", "serious"], "no change row while the file holds no changes");
  assert.equal(rows[2].color, INCIDENT_COLOR.serious);
});

test("add then remove leaves nothing behind; the change layer only when the tileset has it", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addAssetEventLayers(map, { type: "vector", url: "pmtiles:///tiles-r2/x.pmtiles" });
  assert.deepEqual([...layers.keys()], [INCIDENT_LAYER_ID]);
  addAssetEventLayers(map, { type: "vector", url: "pmtiles:///tiles-r2/x.pmtiles" }, true);
  assert.deepEqual([...layers.keys()], [INCIDENT_LAYER_ID, CHANGE_LAYER_ID]);
  assert.equal(removeAssetEventLayers(map), true);
  assert.equal(layers.size + sources.size, 0);
});

test("incident card: the operator's report as-is, units stated, raw note, no inference", () => {
  const c = incidentDetail({ source: "phmsa", system: "gt", when: "2026-01-29 01:26", op: "SOUTHERN NATURAL GAS CO", release: 20324,
    unit: "mcf", fatal: 0, injure: 0, cause: "EQUIPMENT FAILURE", cause_detail: "MALFUNCTION OF CONTROL/RELIEF EQUIPMENT",
    place: "ST. MARY, LA", shore: "ONSHORE", prop_usd: 60159, sid: "20260019", nrc: "1453733", serious: false });
  const f = facts(c);
  assert.equal(c.title, "Pipeline incident, 2026-01-29");
  assert.equal(f["Released (unintentional)"], "20,324 thousand cubic feet (mcf)");
  assert.equal(f["Cause (as reported)"], "EQUIPMENT FAILURE: MALFUNCTION OF CONTROL/RELIEF EQUIPMENT");
  assert.equal(f["Deaths / injuries"], "0 / 0");
  assert.equal(f["Property damage (reported estimate)"], "US$60,159 (nominal)");
  assert.equal(f.Where, "ST. MARY, LA · onshore");
  assert.ok(c.body.startsWith(RAW_NOTE));
  assert.ok(!/likely|outage|NaN|undefined|\bnull\b/i.test(JSON.stringify(c.facts)));
  assert.equal(facts(incidentDetail({ system: "hl", release: 3, unit: "bbl" }))["Released (unintentional)"], "3 barrels");
});

test("change card: dated by the two builds, never a claim about the asset when a record leaves", () => {
  const c = changeDetail({ layer: "wells", change: "status_changed", from_status: "shut_in", to_status: "abandoned", n: "1/9-U-2",
    prev_build: "2026-11-08", this_build: "2026-12-08", asset_source: "123" });
  const f = facts(c);
  assert.equal(f.Before, "Shut in, disused or mothballed");
  assert.equal(f.After, "Abandoned or decommissioned");
  assert.equal(f["Between our copies of"], "2026-11-08 and 2026-12-08");
  const r = changeDetail({ layer: "wells", change: "removed", from_status: "completed", prev_build: "a", this_build: "b" });
  assert.match(r.body, /not a claim about the asset/);
  assert.equal(facts(r).After, undefined);
  assert.equal(c.sourceUrl, undefined, "no link to our own code");
});

test("Law IV exports, module dispose(), status line from the served meta file", async () => {
  const mod = await import("./assetEvents.ts");
  const { verifyLayerContract } = await import("../render/layerContract.ts");
  assert.deepEqual(verifyLayerContract("asset_events", mod as never), []);
  const layers = new Map<string, unknown>(); const sources = new Map<string, unknown>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  mod.addAssetEventLayers(map, { type: "vector", url: "pmtiles:///tiles-r2/x.pmtiles" }, true);
  mod.dispose();
  mod.dispose();
  assert.equal(layers.size + sources.size, 0);
  const m = { built_at: "2026-12-08T21:25:57Z", source_date: "2026-12-08", summary: { count: 7846, newest: "2026-11-30" },
    tileset: { sublayers: [{ id: "pipeline_incidents", feature_count: 7846 }] } };
  const line = mod.assetEventStatusLine(m);
  assert.match(line, /7,846 PHMSA reports since 2010/);
  assert.match(line, /newest report 2026-11-30/);
  assert.doesNotMatch(line, /status changes/);
  assert.match(mod.assetEventStatusLine({ ...m, tileset: { sublayers: [...m.tileset.sublayers, { id: "status_changes", feature_count: 3 }] } }), /3 status changes/);
  assert.match(mod.assetEventStatusLine(null), /could not be read/);
});

test("served with the site: a pmtiles source at the page's own address, and a restored longitude sign is said on the card", async () => {
  const { assetEventSource, ASSET_EVENT_TILES } = await import("./assetEvents.ts");
  const { tilePath } = await import("./tilePath.ts");
  assert.deepEqual(assetEventSource(`https://x.test${tilePath(ASSET_EVENT_TILES)}`),
    { type: "vector", url: "pmtiles://https://x.test/tiles/asset_events.pmtiles", minzoom: 0, maxzoom: 10 });
  assert.match(incidentDetail({ system: "hl", lonfix: true }).body, /minus sign/);
  assert.doesNotMatch(incidentDetail({ system: "hl" }).body, /minus sign/);
});
