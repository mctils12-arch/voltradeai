// Oil and gas pipelines layer helpers (client/src/lib/pipelines.ts). Run:
// npx tsx --test client/src/lib/pipelines.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  PIPE_SUBSTANCE_ORDER, PIPE_SUBSTANCE_COLOR, PIPE_SUBSTANCE_LABEL, PIPE_STATUS_ORDER, PIPE_STATUS_DASH, PIPELINE_MAX_FEATURES, PIPELINE_HALO_LAYER_ID, PIPELINE_LABEL_LAYER_ID,
  PIPELINE_LAYER_ID, PIPELINE_SOURCE_ID, PIPELINE_SOURCE_LAYER, PIPELINE_ZOOMS, NOT_IN_SOURCES, PIPELINE_FLOW_NOTE,
  pipelineLayerDef, pipeColorExpression, addPipelineLayer, removePipelineLayer, pipelineDetail, pipelineStatusNote,
  pipeStatusClass, pipeStatusClassExpression, pipeStatusLegendRows, PIPE_STATUS_CLASS_DASH, PIPE_STATUS_CLASS_ORDER,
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
  // line hierarchy (2026-12-16): the dark-class halo under the line, the collision-culled name labels above it
  assert.deepEqual([...layers.keys()], [PIPELINE_HALO_LAYER_ID, PIPELINE_LAYER_ID, PIPELINE_LABEL_LAYER_ID]);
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

test("status decode: Sodir from its phase, contract tiles from `status`, the current build's merged codes kept as their own classes", () => {
  // EIA and untagged OSM lines are "status not stated", never "operating" (that was an inference)
  assert.equal(pipeStatusClass({ s: "eia", st: "operating" }), "unknown");
  assert.equal(pipeStatusClass({ s: "osm", st: "operating" }), "unknown");
  // the current tiles merge disused/abandoned and construction/proposed: no split by guess
  assert.equal(pipeStatusClass({ s: "osm", st: "inactive" }), "inactive_unsplit");
  assert.equal(pipeStatusClass({ s: "osm", st: "planned" }), "planned_unsplit");
  // Sodir decodes exactly from its own phase
  assert.equal(pipeStatusClass({ s: "sodir", st: "operating", ph: "In Service" }), "operating");
  assert.equal(pipeStatusClass({ s: "sodir", st: "inactive", ph: "Decommissioned" }), "abandoned");
  assert.equal(pipeStatusClass({ s: "sodir", st: "planned", ph: "Installation" }), "construction");
  // a contract-built tile carries the class itself
  assert.equal(pipeStatusClass({ s: "osm", status: "shut_in" }), "shut_in");
  assert.equal(pipeStatusClass({ s: "osm", status: "bogus" }), "unknown");
  assert.ok(JSON.stringify(pipeStatusClassExpression()).startsWith('["case",["has","status"]'), "contract `status` wins");
  // every drawn class has its own dash and a Legend row; the merged classes leave the Legend once tiles carry `status`
  assert.equal(new Set(PIPE_STATUS_CLASS_ORDER.filter((s) => s !== "unknown").map((s) => JSON.stringify(PIPE_STATUS_CLASS_DASH[s]))).size,
    PIPE_STATUS_CLASS_ORDER.length - 1);
  assert.equal(pipeStatusLegendRows(true).length, 8);
  assert.deepEqual(pipeStatusLegendRows(false).map((r) => r.status), ["operating", "construction", "proposed", "shut_in", "abandoned", "unknown"]);
  assert.match(facts(pipelineDetail({ s: "osm", c: "gas", st: "inactive", sub: "gas", id: 1 }, "metric")).Status, /shut in or abandoned; this build does not say which/);
  assert.match(facts(pipelineDetail({ s: "eia", c: "gas", st: "operating", el: 3 }, "metric")).Status, /publish no per-line status/);
  // opacity and dash are status-driven expressions on the one line layer
  const paint = (pipelineLayerDef() as { paint: Record<string, unknown> }).paint;
  assert.ok(JSON.stringify(paint["line-opacity"]).includes("inactive_unsplit"));
  assert.ok(JSON.stringify(paint["line-dasharray"]).includes('"approximate"'));
});

test("card for a tile built to the tileset contract: `source`, `sid`, `status`, `since` and `start` are read", () => {
  const o = pipelineDetail({ source: "osm", confidence: "source", c: "gas", status: "shut_in", sid: "4242#2", start: "1979", sub: "gas" }, "metric");
  const fo = facts(o);
  assert.equal(o.sourceUrl, "https://www.openstreetmap.org/way/4242");
  assert.equal(fo.Status, "Shut in, disused or mothballed (OSM lifecycle tag)");
  assert.equal(fo["Start date"], "1979 (OSM start_date tag)");
  const s = pipelineDetail({ source: "sodir", confidence: "source", c: "gas", status: "abandoned", ph: "Decommissioned", since: "1998-08-01" }, "metric");
  assert.equal(facts(s)["Status since"], "1998-08-01 (as the source states)");
  assert.equal(s.sourceTag, "SODIR");
  const a = pipelineDetail({ source: "osm", confidence: "approximate", c: "oil", status: "proposed" }, "metric");
  assert.match(facts(a).Route, /Approximate/);
  assert.ok(!/\bunknown\b|NaN|undefined|\bnull\b/i.test(JSON.stringify([o, s, a])));
});

test("cards for the national registers added to the contract build: NSTA (UK) and Geoscience Australia", () => {
  const n = pipelineDetail({ source: "nsta", c: "gas", status: "shut_in", ph: "Not In Use", sm: "Gas", op: "OPCO", d: 914,
    start: "1998-10-24", sid: "PL1240.1", u: "https://www.nstauthority.co.uk/data-centre/nsta-open-data/" }, "metric");
  const fn = facts(n);
  assert.equal(fn.Status, "Not In Use (NSTA)");
  assert.equal(fn.Operator, "OPCO (NSTA)");
  assert.equal(fn["What it carries"], "Natural gas (NSTA fluid: Gas)");
  assert.equal(fn["Start date"], "1998-10-24 (NSTA)");
  assert.equal(n.sourceTag, "NSTA");
  assert.match(n.body, /Contains information provided by the OGA/);
  const g = pipelineDetail({ source: "ga", c: "gas", status: "proposed", ph: "Proposed infrastructure", op: "Santos", ty: "onshore",
    u: "https://pid.geoscience.gov.au/dataset/ga/147583" }, "metric");
  const fg = facts(g);
  assert.equal(fg.Status, "Proposed infrastructure (Geoscience Australia)");
  assert.equal(fg["Onshore / offshore"], "onshore");
  assert.equal(g.sourceUrl, "https://pid.geoscience.gov.au/dataset/ga/147583");
  assert.match(g.body, /CC BY 4\.0/);
  assert.ok(!/\bunknown\b|NaN|undefined|\bnull\b/i.test(JSON.stringify([n, g])));
});

test("BC Energy Regulator segments: commodity 'not stated' is its own class and colour, never inferred; 'New' keeps the register's word", async () => {
  const { pipeSubstanceLegendRows, PIPE_SUBSTANCE_UNSTATED_COLOR } = await import("./pipelines.ts");
  // the class exists only in the contract tiles: the map's expression and the Legend carry it only when those are served
  const e = pipeColorExpression(true) as unknown[];
  assert.equal(e[e.indexOf("unstated") + 1], PIPE_SUBSTANCE_UNSTATED_COLOR);
  assert.ok(!(pipeColorExpression() as unknown[]).includes("unstated"), "the legacy file's map expression has no 'unstated' class");
  for (const contract of [false, true]) {
    const ex = pipeColorExpression(contract) as unknown[];
    const pairs: string[] = []; for (let i = 2; i + 1 < ex.length; i += 2) pairs.push(String(ex[i]));
    assert.deepEqual(pairs, pipeSubstanceLegendRows(contract).map((r) => r.c), `map and Legend order agree (contract=${contract})`);
    const def = pipelineLayerDef(contract) as { paint: Record<string, unknown> };
    assert.deepEqual(def.paint["line-color"], ex);
  }
  assert.equal(PIPE_SUBSTANCE_UNSTATED_COLOR, "#6680a0");          // DESIGN.md --text-tertiary
  assert.ok(!(PIPE_SUBSTANCE_ORDER as readonly string[]).includes("unstated"), "the current tiles' order is unchanged");
  assert.deepEqual(pipeSubstanceLegendRows(false).map((r) => r.c), [...PIPE_SUBSTANCE_ORDER]);
  assert.equal(pipeSubstanceLegendRows(true).at(-1)?.label, "Commodity not stated by the source");
  const b = pipelineDetail({ source: "bc", c: "unstated", status: "unknown", ph: "New", holder: "Coastal GasLink Pipeline Ltd.",
    ty: "Transmission", approved: "2016-11-21", pr: "000123/2", sid: "4242", u: "https://catalogue.data.gov.bc.ca/x" }, "metric");
  const f = facts(b);
  assert.equal(f["What it carries"], "Commodity not stated by the source (the BC Energy Regulator publishes no commodity for its pipeline segments)");
  assert.equal(f.Status, "BC Energy Regulator status: New (the register does not define it)");
  assert.equal(f["Permit holder"], "Coastal GasLink Pipeline Ltd. (BC Energy Regulator)");
  assert.equal(f["Line type (BC Energy Regulator)"], "Transmission");
  assert.equal(b.title, "Pipeline segment");
  assert.match(b.body, /Open Government Licence - British Columbia/);
  assert.equal(facts(pipelineDetail({ source: "bc", c: "unstated", status: "operating", ph: "Active" }, "metric")).Status, "BC Energy Regulator status: Active");
  assert.ok(!/NaN|undefined|\bnull\b/i.test(JSON.stringify(b)));
});

test("every two line statuses differ in dash (on lines colour is commodity, so the dash is the shape), unknown included", () => {
  const dashes = PIPE_STATUS_CLASS_ORDER.map((s) => JSON.stringify(PIPE_STATUS_CLASS_DASH[s]));
  assert.equal(new Set(dashes).size, PIPE_STATUS_CLASS_ORDER.length, dashes.join(" "));
  assert.notEqual(JSON.stringify(PIPE_STATUS_CLASS_DASH.unknown), JSON.stringify(PIPE_STATUS_CLASS_DASH.operating));
  assert.notEqual(JSON.stringify(PIPE_STATUS_CLASS_DASH.unknown), JSON.stringify([1, 1]), "not the approximate-route dash");
  for (const r of pipeStatusLegendRows(true)) assert.match(r.swatch, /^data:image\/svg\+xml/);
});

test("oil and crude lines are drawn in dark oil colours (human-directed 2026-12-14)", () => {
  const lum = (hex: string) => { const n = parseInt(hex.slice(1), 16); return (0.2126 * (n >> 16) + 0.7152 * ((n >> 8) & 255) + 0.0722 * (n & 255)) / 255; };
  assert.ok(lum(PIPE_SUBSTANCE_COLOR.crude) < 0.15, "crude is near-black");
  assert.ok(lum(PIPE_SUBSTANCE_COLOR.oil) < 0.3, "oil is a dark brown");
  assert.ok(lum(PIPE_SUBSTANCE_COLOR.gas) > 0.4, "gas stays a light colour so it reads apart from oil");
});
