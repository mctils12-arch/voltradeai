// layerContract tests — every map layer declares where its freshness comes from.
import { test } from "node:test";
import assert from "node:assert/strict";
import datacoreLayers from "../datacore/layers.json";
import { LAYER_SOURCE_CONTRACTS, attachLayerContracts, layerContract, layerHealthList } from "./layerContract";
import { STREAM_CADENCE, type FreshRow } from "./freshnessTable";
import { DATASET_DECLS } from "./datasetFreshness";
import { LAYER_TO_STREAM } from "./layerFreshness";

const LAYERS = (datacoreLayers as unknown as { layers: { id: string; name: string }[] }).layers;
const CLASSES = new Set(["row", "client", "server-live", "static", "base", "planned"]);

function row(id: string, status: FreshRow["status"], age_h: number | null, note: string | null = null): FreshRow {
  return { id, group: id.startsWith("dataset:") ? "dataset" : "archive", label: id, newest: null, cadence_h: 1, age_h, status, note };
}

test("ratchet: one contract entry per registered layer, and none for a layer that does not exist", () => {
  const ids = new Set(LAYERS.map((l) => l.id));
  const missing = [...ids].filter((id) => !LAYER_SOURCE_CONTRACTS[id]);
  const extra = Object.keys(LAYER_SOURCE_CONTRACTS).filter((id) => !ids.has(id));
  assert.deepEqual(missing, [], `add these layers to datacore/layer_sources.json: ${missing.join(", ")}`);
  assert.deepEqual(extra, [], `these contract entries name no layer: ${extra.join(", ")}`);
});

test("ratchet: every `row` is a row the freshness table can produce", () => {
  const datasets = new Set(DATASET_DECLS.map((d) => d.id));
  for (const [id, d] of Object.entries(LAYER_SOURCE_CONTRACTS)) {
    assert.ok(CLASSES.has(d.source), `${id}: unknown source class ${d.source}`);
    if (d.source !== "row") { assert.equal(d.row, undefined, `${id}: only a "row" layer names a row`); continue; }
    assert.ok(d.row, `${id}: a "row" layer names its row`);
    const [group, key] = [d.row!.slice(0, d.row!.indexOf(":")), d.row!.slice(d.row!.indexOf(":") + 1)];
    if (group === "archive") assert.ok(STREAM_CADENCE[key], `${id}: ${d.row} is not an archived stream`);
    else if (group === "dataset") assert.ok(datasets.has(key), `${id}: ${d.row} is not a declared dataset`);
    else if (group !== "faa") assert.fail(`${id}: ${d.row} is not an archive, dataset or faa row`);
  }
});

test("ratchet: the 16 hand-traced layers keep their traced stream", () => {
  for (const [layer, stream] of Object.entries(LAYER_TO_STREAM)) {
    assert.equal(LAYER_SOURCE_CONTRACTS[layer]?.row, `archive:${stream}`, layer);
  }
});

test("a browser-fetched layer names its provider; a server-live one names its route", () => {
  for (const [id, d] of Object.entries(LAYER_SOURCE_CONTRACTS)) {
    if (d.source === "client") assert.ok(d.provider, `${id}: client layer without provider`);
    if (d.source === "server-live") assert.ok(d.route, `${id}: server-live layer without route`);
  }
});

test("a stale row raises the layer's alarm and carries the row's age and reason", () => {
  const c = layerContract("powerplants", new Map([["dataset:powerplants", row("dataset:powerplants", "stale", 2231.3, "93 d old; past its 90 d limit")]]));
  assert.equal(c?.status, "stale");
  assert.equal(c?.alarm, true);
  assert.equal(c?.age_h, 2231.3);
  assert.match(c!.note, /90 d limit/);
});

test("dead and late alarm; fresh, event, session and off do not", () => {
  for (const [s, alarm] of [["dead", true], ["late", true], ["fresh", false], ["event", false], ["session", false], ["off", false], ["idle", false]] as const) {
    const c = layerContract("aircraft", new Map([["archive:aircraft", row("archive:aircraft", s, 0.1)]]));
    assert.equal(c?.alarm, alarm, s);
  }
});

test("a row missing from the answer is unjudged and says so — never fresh", () => {
  const c = layerContract("aircraft", new Map());
  assert.equal(c?.status, "unjudged");
  assert.equal(c?.alarm, false);
  assert.match(c!.note, /not in the freshness table/);
});

test("a browser-fetched layer is unjudged with the provider named", () => {
  const c = layerContract("nightlights", new Map());
  assert.equal(c?.status, "unjudged");
  assert.match(c!.note, /gibs\.earthdata\.nasa\.gov/);
});

test("attach never mutates and covers every registered layer", () => {
  const before = JSON.stringify(LAYERS);
  const out = attachLayerContracts(LAYERS, []);
  assert.equal(JSON.stringify(LAYERS), before);
  assert.equal(out.filter((l) => l.contract).length, LAYERS.length);
});

test("the health list puts alarms first, oldest first", () => {
  const rows = [row("dataset:powerplants", "stale", 2000), row("archive:aircraft", "fresh", 0.1), row("archive:vessels", "dead", null)];
  const list = layerHealthList([{ id: "aircraft", name: "A" }, { id: "powerplants", name: "P" }, { id: "vessels", name: "V" }, { id: "nightlights", name: "N" }], rows);
  assert.deepEqual(list.map((e) => e.id), ["vessels", "powerplants", "aircraft", "nightlights"]);
});
