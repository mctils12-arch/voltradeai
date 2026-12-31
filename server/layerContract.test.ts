// layerContract tests — every map layer declares where its freshness comes from.
import { test } from "node:test";
import assert from "node:assert/strict";
import datacoreLayers from "../datacore/layers.json";
import { LAYER_SOURCE_CONTRACTS, attachLayerContracts, layerContract, layerHealthList } from "./layerContract";
import { STREAM_CADENCE, type FreshRow } from "./freshnessTable";
import { DATASET_DECLS } from "./datasetFreshness";
import { FEEDS } from "./liveFeeds";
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

const LAYERS = (datacoreLayers as unknown as { layers: { id: string; name: string; status?: string }[] }).layers;
const CLASSES = new Set(["row", "base", "planned"]);
// no feed at all: the base map, or worked out in the page. A layer that reads anything live does not belong here.
const BASE = ["celestial_paths", "daynight", "imagery", "seafloor", "terrain"];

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
    else if (group === "feed") assert.ok(FEEDS[key] && key === id, `${id}: ${d.row} is not this layer's feed in server/liveFeeds.ts`);
    else if (group !== "faa") assert.fail(`${id}: ${d.row} is not an archive, dataset, feed or faa row`);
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

test("ratchet: a live layer can't be added without a data age check (owner, 2026-12-29: \"every data piece that we add\")", () => {
  // the three classes that let a live layer go unjudged are gone: every layer has a row, or is one of these
  const without = Object.entries(LAYER_SOURCE_CONTRACTS).filter(([, d]) => d.source !== "row");
  assert.deepEqual(without.filter(([, d]) => d.source === "base").map(([id]) => id).sort(), BASE,
    "a new layer that reads data needs a row: archive:, dataset: or faa: if we keep it, else feed: with its pace in server/liveFeeds.ts and a check in server/feedChecks.ts");
  const planned = LAYERS.filter((l) => l.status === "planned").map((l) => l.id).sort();
  assert.deepEqual(without.filter(([, d]) => d.source === "planned").map(([id]) => id).sort(), planned, "planned means planned in the registry too: once a layer is live it needs a row");
  // and every feed has its layer pointing at it
  for (const id of Object.keys(FEEDS)) assert.equal(LAYER_SOURCE_CONTRACTS[id]?.row, `feed:${id}`, id);
});

test("a layer read by the browser names its provider; one read through our server names its route", () => {
  for (const [id, f] of Object.entries(FEEDS)) {
    const d = LAYER_SOURCE_CONTRACTS[id];
    if (f.how === "checked" || f.how === "page") assert.ok(d.provider, `${id}: read by the browser, without provider`);
    else assert.ok(d.route, `${id}: read by our server, without route`);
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

test("a browser-fetched layer is judged by its feed row like any other (until 2026-12-30 it was listed and never judged)", () => {
  assert.equal(LAYER_SOURCE_CONTRACTS.nightlights?.provider, "gibs.earthdata.nasa.gov");
  assert.equal(layerContract("nightlights", new Map())?.status, "unjudged", "no table, no verdict");
  const c = layerContract("nightlights", new Map([["feed:nightlights", row("feed:nightlights", "stale", 336, "the source has sent nothing new since 2026-12-16 00:00 UTC")]]));
  assert.deepEqual([c?.status, c?.alarm, c?.age_h], ["stale", true, 336]);
  assert.match(c!.note, /nothing new since 2026-12-16/);
});

test("the base map and a planned layer say plainly what they are, and never alarm", () => {
  const base = layerContract("imagery", new Map()), planned = layerContract("tank_fill", new Map());
  assert.deepEqual([base?.status, base?.alarm, planned?.status, planned?.alarm], ["base", false, "planned", false]);
  assert.match(base!.note, /base map/);
  assert.match(planned!.note, /not on the map yet/);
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
