// Oil and gas pipelines layer helpers (client/src/lib/pipelines.ts). Run:
// npx tsx --test client/src/lib/pipelines.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  PIPE_SUBSTANCE_ORDER, PIPE_SUBSTANCE_COLOR, PIPE_SUBSTANCE_LABEL, PIPE_STATUS_ORDER, PIPE_STATUS_DASH, PIPELINE_MAX_FEATURES,
  PIPELINE_LAYER_ID, PIPELINE_SOURCE_ID, PIPELINE_SOURCE_LAYER, PIPELINE_ZOOMS, NOT_IN_SOURCES, PIPELINE_FLOW_NOTE,
  pipelineLayerDef, pipeColorExpression, addPipelineLayer, removePipelineLayer, pipelineDetail, pipelineStatusNote,
} from "./pipelines.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const META = path.resolve(here, "../../public/tiles/pipelines.meta.json");
const TILES = path.resolve(here, "../../public/tiles/pipelines.pmtiles");
const meta = JSON.parse(readFileSync(META, "utf8"));
const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));

test("every substance has a distinct colour and a label; the map expression is built from the same table", () => {
  assert.equal(new Set(PIPE_SUBSTANCE_ORDER.map((s) => PIPE_SUBSTANCE_COLOR[s])).size, PIPE_SUBSTANCE_ORDER.length);
  const e = pipeColorExpression() as unknown[];
  for (const s of PIPE_SUBSTANCE_ORDER) {
    assert.ok(PIPE_SUBSTANCE_LABEL[s].length > 2);
    assert.equal(e[e.indexOf(s) + 1], PIPE_SUBSTANCE_COLOR[s]);
  }
  assert.deepEqual(meta.substance_order, [...PIPE_SUBSTANCE_ORDER]);
  assert.deepEqual(meta.status_order, [...PIPE_STATUS_ORDER]);
});

test("one LINE layer on the vector source, valid under the MapLibre style spec, dash = status", () => {
  const def = pipelineLayerDef() as { type: string; "source-layer": string; paint: Record<string, unknown> };
  assert.equal(def.type, "line");
  assert.equal(def["source-layer"], PIPELINE_SOURCE_LAYER);
  const dash = JSON.stringify(def.paint["line-dasharray"]);
  for (const st of PIPE_STATUS_ORDER) assert.ok(dash.includes(JSON.stringify(PIPE_STATUS_DASH[st])), st);
  const style = { version: 8 as const, sources: { [PIPELINE_SOURCE_ID]: { type: "vector" as const, url: "pmtiles://x" } }, layers: [def] };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
});

test("add then remove leaves nothing behind (teardown on toggle-off)", () => {
  const layers = new Map<string, unknown>(); const sources = new Map<string, Record<string, unknown>>();
  const map = {
    getSource: (id: string) => sources.get(id), addSource: (id: string, s: unknown) => { sources.set(id, s as Record<string, unknown>); },
    removeSource: (id: string) => { sources.delete(id); }, getLayer: (id: string) => layers.get(id),
    addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addPipelineLayer(map, "http://x/tiles/pipelines.pmtiles");
  addPipelineLayer(map, "http://x/tiles/pipelines.pmtiles");
  assert.deepEqual([...layers.keys()], [PIPELINE_LAYER_ID]);
  assert.equal(sources.get(PIPELINE_SOURCE_ID)?.url, "pmtiles://http://x/tiles/pipelines.pmtiles");
  assert.equal(removePipelineLayer(map), true);
  assert.equal(layers.size + sources.size, 0);
});

test("the committed tiles: under the cap, zoom-gated, and the size stated in the meta", () => {
  assert.ok(meta.summary.count <= PIPELINE_MAX_FEATURES);
  assert.deepEqual(meta.zoom, { ...PIPELINE_ZOOMS });
  assert.equal(statSync(TILES).size, meta.tiles_bytes);
  assert.ok(meta.tiles_bytes < 40 * 1024 * 1024, `tiles are ${meta.tiles_bytes} bytes`);
});

test("card: an EIA line says what it carries and from which EIA layer; the asked-for fields read 'not in our sources'", () => {
  const c = pipelineDetail({ s: "eia", c: "crude", st: "operating", el: 2, op: "Plains", n: "Basin", km: 412.3 }, "metric");
  const f = facts(c);
  assert.equal(c.title, "Basin");
  assert.equal(f["What it carries"], "Crude oil (EIA layer: Crude Oil Trunk Pipelines)");
  assert.equal(f.Operator, "Plains (EIA)");
  assert.equal(f.Owners, NOT_IN_SOURCES);
  assert.equal(f["Runs from / to"], NOT_IN_SOURCES);
  assert.equal(f.Diameter, NOT_IN_SOURCES);
  assert.equal(f["Design capacity"], NOT_IN_SOURCES);
  assert.equal(f.Flow, PIPELINE_FLOW_NOTE);
  assert.equal(f["Mapped length of this line"], "412 km");
  assert.ok(!/\bunknown\b|NaN|undefined|\bnull\b/i.test(JSON.stringify(c)));
});

test("card: Sodir and OSM lines name ends, diameters through units, design capacity labelled, no flow figure", () => {
  const s = pipelineDetail({ s: "sodir", c: "gas", st: "inactive", fr: "Statfjord", to: "Kårstø", d: 914, ph: "Decommissioned", sm: "Gas",
    u: "https://factpages.sodir.no/pipeline/x" }, "imperial");
  const fs = facts(s);
  assert.equal(fs["Runs from / to"], "Statfjord to Kårstø");
  assert.equal(fs.Diameter, "36 in (Sodir, published in inches)");
  assert.equal(fs.Status, "Decommissioned (Sodir)");
  assert.equal(s.sourceUrl, "https://factpages.sodir.no/pipeline/x");
  assert.match(s.body, /NLOD/);
  const o = pipelineDetail({ s: "osm", c: "gas", st: "operating", sub: "gas", id: 42, cap: "55 bcm/a", d: 1420, us: "transmission" }, "metric");
  const fo = facts(o);
  assert.equal(fo["What it carries"], "Natural gas (OSM substance=gas)");
  assert.equal(fo["Design capacity"], "55 bcm/a (as tagged in OSM; design, not flow)");
  assert.equal(fo.Diameter, "1420 mm");
  assert.equal(o.sourceUrl, "https://www.openstreetmap.org/way/42");
  assert.ok(!/\d/.test(fo.Flow), "the flow row carries no number");
});

test("status line: counts by source, km through units, and data age (Law V)", () => {
  const n = pipelineStatusNote(meta, "metric");
  assert.match(n, /EIA \d/);
  assert.match(n, /OSM as of \d{4}-\d{2}-\d{2}/);
  assert.match(n, /km mapped/);
  assert.match(n, /No live flow shown/);
});
