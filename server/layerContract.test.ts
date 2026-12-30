// layerContract tests — every map layer declares where its freshness comes from.
import { CUSHING_TANKS_ROW } from "./cushingTanks";
import { test } from "node:test";
import assert from "node:assert/strict";
import datacoreLayers from "../datacore/layers.json";
import { LAYER_SOURCE_CONTRACTS, attachLayerContracts, layerContract, layerHealthList } from "./layerContract";
import { STREAM_CADENCE, type FreshRow } from "./freshnessTable";
import { DATASET_DECLS } from "./datasetFreshness";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const here = path.dirname(fileURLToPath(import.meta.url));

// FIXTURE (folded in 2026-12-16 from the deleted server/layerFreshness.ts, the
// first per-layer freshness join): 16 layers each TRACED by hand
// layer id -> client fetch -> server route -> the exact archive*() call ->
// the manifest whose `written_by` names that call (per-row trace in
// research/experiments.md). The contract must keep naming these streams.
// Deliberately partial when it was written: static curated registries
// (superfund, pfas, nuclear incidents), the GEM coal/methane pair (one "gem"
// manifest, ambiguous between the two layers) and derived joins over another
// stream (portdwell/shadowstats over vessels) had no single-stream reading.
const LAYER_TO_STREAM: Readonly<Record<string, string>> = Object.freeze({
  aircraft: "aircraft",
  vessels: "vessels",
  trains: "trains",
  insider: "filings",
  earnings: "earnings8k",
  shortvol: "finrashortvol",
  attention: "wikiattention",
  // deliberately NOT the "cot" manifest (that one is cftc_cot.py, the
  // Python bot-side pipeline, unreachable from this Express route) — the
  // /api/data/cot route reads server/cftcCot.ts, which writes "cftccot".
  cot: "cftccot",
  fires: "fires",
  earthquakes: "earthquakes",
  buoys: "buoys",
  rivergauges: "usgswater",
  alerts: "nwsalerts",
  plant_operations: "epacamd",
  faa_airports: "faastatus",
  border_waits: "cbpborderwait",
});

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
    else if (group === "imagery") assert.equal(d.row, CUSHING_TANKS_ROW, `${id}: ${d.row} is not a row a module judges itself`);
    else if (group !== "faa") assert.fail(`${id}: ${d.row} is not an archive, dataset or faa row`);
  }
});

test("ratchet: the 16 hand-traced layers keep their traced stream", () => {
  for (const [layer, stream] of Object.entries(LAYER_TO_STREAM)) {
    assert.equal(LAYER_SOURCE_CONTRACTS[layer]?.row, `archive:${stream}`, layer);
  }
});

test("the traced fixture is 16 real layers, each naming a real datacore/manifests/*.json stream (no typos, no stale keys)", () => {
  assert.equal(Object.keys(LAYER_TO_STREAM).length, 16);
  const manifestDir = path.join(here, "..", "datacore", "manifests");
  const real = new Set(fs.readdirSync(manifestDir).filter((f) => f.endsWith(".json")).map((f) => f.replace(/\.json$/, "")));
  const ids = new Set(LAYERS.map((l) => l.id));
  for (const [layerId, streamName] of Object.entries(LAYER_TO_STREAM)) {
    assert.ok(real.has(streamName), `${layerId} -> "${streamName}" has no matching manifest file`);
    assert.ok(ids.has(layerId), `traced key "${layerId}" is not a real layer id`);
  }
});

test("cot is judged by the server-side cftccot stream, not the Python-side cot manifest", () => {
  assert.equal(LAYER_SOURCE_CONTRACTS.cot?.row, "archive:cftccot");
  const c = layerContract("cot", new Map([["archive:cftccot", row("archive:cftccot", "fresh", 122.9)], ["archive:cot", row("archive:cot", "stale", 9000)]]));
  assert.equal(c?.status, "fresh");
  assert.equal(c?.age_h, 122.9);
});

test("a traced layer carries its stream's verdict and age; a layer outside the contract gets no fabricated field", () => {
  const out = attachLayerContracts([{ id: "insider", name: "Insider" }, { id: "no_such_layer", name: "X" }], [row("archive:filings", "fresh", 0.4)]);
  assert.equal(out[0].contract?.row, "archive:filings");
  assert.equal(out[0].contract?.status, "fresh");
  assert.equal(out[0].contract?.age_h, 0.4);
  assert.equal("contract" in out[1], false, "a layer the contract does not name gets no contract");
});

test("attach returns a new object for a joined layer and leaves the input object untouched", () => {
  const layers = [{ id: "cot", name: "COT" }];
  const out = attachLayerContracts(layers, [row("archive:cftccot", "fresh", 122.9)]);
  assert.equal("contract" in layers[0], false, "original object untouched");
  assert.notEqual(out[0], layers[0]);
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
