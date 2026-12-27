// client/src/lib/serviceState.ts and the two layers that use it. Run: npx tsx --test client/src/lib/serviceState.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import { SERVICE_ORDER, SERVICE_COLOR, SERVICE_LABEL, serviceLegendRows, readLineColorModes, saveLineColorModes, LINE_COLOR_DEFAULT, LINE_COLOR_KEY } from "./serviceState.ts";
import {
  cableService, stampCableService, cableServiceColorExpression, applyCableColorMode, cableDetail, cableLayerDefs, CABLE_LAYER_IDS, cableColorExpression,
  CABLE_EXTRA_LAYER_IDS, CABLE_APPROX_LAYER_ID, NOT_IN_SOURCES, type CableDoc, type CableExtraDoc, type CableProps, type CableStatusUpdate,
} from "./submarineCables.ts";
import {
  pipeStatusClass, pipeStatusClassExpression, PIPE_SERVICE_OF, PIPE_STATUS_CLASS_ORDER, pipeServiceColorExpression, applyPipelineColorMode, pipelineLayerDef,
  pipelineDetail, pipeColorExpression, PIPELINE_LAYER_ID, PIPELINE_HALO_LAYER_ID, PIPELINE_SOURCE_ID, type PipeGemDoc,
} from "./pipelines.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const read = (f: string) => JSON.parse(readFileSync(path.resolve(here, "../../public", f), "utf8"));
const facts = (c: { facts: { label: string; value: string }[] }) => Object.fromEntries(c.facts.map((x) => [x.label, x.value]));

test("four states, four colours, and the Legend is the same table the map reads", () => {
  assert.equal(new Set(SERVICE_ORDER.map((s) => SERVICE_COLOR[s])).size, 4);
  assert.deepEqual(serviceLegendRows().map((r) => [r.state, r.color, r.label]), SERVICE_ORDER.map((s) => [s, SERVICE_COLOR[s], SERVICE_LABEL[s]]));
  for (const e of [cableServiceColorExpression(), pipeServiceColorExpression()]) for (const s of SERVICE_ORDER) assert.ok(JSON.stringify(e).includes(SERVICE_COLOR[s]), s);
});

test("the saved choice: per layer, and a damaged value reads as the default", () => {
  assert.deepEqual(readLineColorModes(null), LINE_COLOR_DEFAULT);
  assert.deepEqual(readLineColorModes("{oops"), LINE_COLOR_DEFAULT);
  assert.deepEqual(readLineColorModes('{"pipelines":"service","submarine_cables":"nonsense"}'), { ...LINE_COLOR_DEFAULT, pipelines: "service" });
  const kept: Record<string, string> = {};
  assert.equal(saveLineColorModes({ submarine_cables: "type", pipelines: "service" }, () => ({ setItem: (k, v) => { kept[k] = v; } })), true);
  assert.deepEqual(readLineColorModes(kept[LINE_COLOR_KEY]), { submarine_cables: "type", pipelines: "service" });
  assert.equal(saveLineColorModes(LINE_COLOR_DEFAULT, () => { throw new Error("storage is off"); }), false);
});

const extra = {
  telegeography: { laid: { n: "Laid", y: 2010 }, late: { n: "Late", y: 2024, pl: 1 }, far: { n: "Far", y: 2030, pl: 1 }, live: { n: "Live", y: 2023, pl: 1 }, part: { n: "Part", pl: 1 }, gone: { n: "Gone", pl: 1 } },
} as unknown as CableExtraDoc;
const updates: Record<string, CableStatusUpdate> = {
  live: { id: "live", state: "in", since: "2025-07", source: "Maker: In operation", url: "https://example.com/a", source_date: "2025-07-18" },
  part: { id: "part", state: "partial", since: "2024", note: "Only the east leg is live", source: "Press", url: "https://example.com/b" },
  gone: { id: "gone", state: "cancelled", source: "Press", url: "https://example.com/c" },
};
const doc: CableDoc = { extra, updates, wikidata: {
  Q1: { qid: "Q1", service_year: 1990, retired_year: 2015 }, Q2: { qid: "Q2", service_year: 1995 }, Q3: { qid: "Q3", service_year: 2024 },
  Q4: { qid: "Q4", fcc: { name: "X", report: "r", join: "name", available_gbps: 5 } }, Q5: { qid: "Q5", fcc: { name: "X", report: "r", join: "name", available_gbps: null, withheld: true } },
} };
const tg = (id: string): CableProps => ({ t: "telecom", source: "telegeography", tg: id, st: extra.telegeography![id].pl ? "planned" : undefined });
const state = (p: CableProps) => cableService(p, doc, 2026).state;

test("a cable is in or out of service only where a source says so", () => {
  assert.equal(state({ t: "fibre", st: "disused" }), "out");
  assert.equal(state({ t: "fibre", wd: "Q1" }), "out");
  assert.equal(state({ t: "fibre", wd: "Q4" }), "in");
  assert.equal(state(tg("laid")), "in");
  assert.equal(state({ t: "fibre", wd: "Q3" }), "in");
  assert.equal(state({ t: "power", st: "planned" }), "planned");
  assert.equal(state(tg("far")), "planned");
  // a start year, a withheld figure, a passed plan or no lifecycle tag are not proof of service
  assert.equal(state({ t: "fibre", wd: "Q2" }), "unstated");
  assert.match(cableService({ t: "fibre", wd: "Q2" }, doc, 2026).words, /started in 1995 \(Wikidata\), and no source we hold says whether it still runs/);
  assert.equal(state({ t: "fibre", wd: "Q5" }), "unstated");
  assert.equal(state(tg("late")), "unstated");
  assert.equal(cableService({ t: "untagged" }, doc, 2026).words, NOT_IN_SOURCES);
});

test("later news on a cable planned in 2022 replaces the 2022 answer, names its source and links it", () => {
  assert.match(cableService(tg("live"), doc, 2026).words, /^In service since July 2025 \(Maker, 2025-07-18\)$/);
  const part = cableService(tg("part"), doc, 2026);
  assert.match(part.words, /^Partly in service since 2024/);
  assert.match(part.about || "", /^Only the east leg is live\. Source: /);   // which part, and the page's own name
  assert.equal(state(tg("gone")), "out");
  const c = cableDetail(tg("part"), doc);
  assert.match(c.subtitle, /partly in service/);
  assert.ok(c.links.some((l) => l.href === "https://example.com/b"));
  assert.equal(facts(c).Operator, NOT_IN_SOURCES);
  assert.deepEqual(c.facts.slice(0, 5).map((f) => f.label), ["Type", "Status", "Owners", "Operator", "About its status"]);
});

test("the committed update list: every row is a cable planned in the 2022 release, with a source and a link", () => {
  const u = read("cables/cable_status_updates.json"), x = read("cables/submarine_cables_extra.json") as CableExtraDoc;
  assert.ok(u.updates.length >= 30);
  assert.equal(new Set(u.updates.map((r: CableStatusUpdate) => r.id)).size, u.updates.length);
  for (const r of u.updates as CableStatusUpdate[]) {
    assert.equal(x.telegeography?.[r.id]?.pl, 1, r.id);
    assert.ok(["in", "partial", "planned", "cancelled"].includes(r.state) && r.source.length > 3 && /^https:\/\//.test(r.url), r.id);
    assert.ok(!/submarinecablemap\.com/.test(r.url), `${r.id}: TeleGeography's current site is not a source we may use`);
    if (r.state === "partial") assert.ok(r.note, `${r.id}: partial says which part`);
  }
  for (const id of u.not_found) assert.equal(x.telegeography?.[id]?.pl, 1, id);
});

test("stamped lines carry the state the card states", () => {
  const fc = { features: [{ properties: { t: "fibre", st: "disused" } as Record<string, unknown> }, { properties: { ...tg("laid") } as Record<string, unknown> }] };
  assert.deepEqual(stampCableService(fc, doc, 2026), { in: 1, out: 1, planned: 0, unstated: 0 });
  assert.deepEqual(fc.features.map((f) => f.properties.sv), ["out", "in"]);
});

function fakeMap(ids: string[]) {
  const paint: Record<string, unknown> = {}, layout: Record<string, unknown> = {};
  return { paint, layout, getLayer: (id: string) => (ids.includes(id) ? {} : undefined),
    setPaintProperty: (id: string, k: string, v: unknown) => { assert.ok(ids.includes(id)); paint[`${id}.${k}`] = v; },
    setLayoutProperty: (id: string, k: string, v: unknown) => { layout[`${id}.${k}`] = v; } };
}

test("the switch recolours every drawn line layer in place and back, and is valid style", () => {
  const all = [...Object.values(CABLE_LAYER_IDS), CABLE_APPROX_LAYER_ID, ...Object.values(CABLE_EXTRA_LAYER_IDS)];
  const m = fakeMap(all);
  applyCableColorMode(m, "service");
  for (const id of all) assert.deepEqual(m.paint[`${id}.line-color`], cableServiceColorExpression());
  applyCableColorMode(m, "type");
  for (const id of all) assert.deepEqual(m.paint[`${id}.line-color`], cableColorExpression());
  applyCableColorMode(fakeMap([]), "service"); // nothing drawn yet: no throw

  const p = fakeMap([PIPELINE_LAYER_ID, PIPELINE_HALO_LAYER_ID]);
  applyPipelineColorMode(p, "service");
  assert.deepEqual(p.paint[`${PIPELINE_LAYER_ID}.line-color`], pipeServiceColorExpression());
  assert.equal(p.layout[`${PIPELINE_HALO_LAYER_ID}.visibility`], "none");
  applyPipelineColorMode(p, "type");
  assert.deepEqual(p.paint[`${PIPELINE_LAYER_ID}.line-color`], pipeColorExpression());
  assert.equal(p.layout[`${PIPELINE_HALO_LAYER_ID}.visibility`], "visible");

  const pipe = pipelineLayerDef() as { paint: Record<string, unknown> };
  pipe.paint["line-color"] = pipeServiceColorExpression();
  const cable = cableLayerDefs().active as { source: string; paint: Record<string, unknown> };
  cable.paint["line-color"] = cableServiceColorExpression();
  const style = { version: 8, sources: { [PIPELINE_SOURCE_ID]: { type: "vector", url: "pmtiles://x" }, [cable.source]: { type: "geojson", data: { type: "FeatureCollection", features: [] } } }, layers: [pipe, cable] };
  assert.deepEqual(validateStyleMin(style as never).map((e: { message: string }) => e.message), []);
});

test("pipelines: Global Energy Monitor's status fills only what the drawn source left unstated", () => {
  assert.equal(pipeStatusClass({ s: "eia", st: "operating", gs: "operating" }), "operating");
  assert.equal(pipeStatusClass({ s: "eia", st: "operating" }), "unknown");
  assert.equal(pipeStatusClass({ s: "osm", st: "inactive" }), "inactive_unsplit");
  assert.ok(JSON.stringify(pipeStatusClassExpression()).includes('["has","gs"],["get","gs"]'));
  for (const c of PIPE_STATUS_CLASS_ORDER) assert.ok(SERVICE_ORDER.includes(PIPE_SERVICE_OF[c]), c);
  assert.equal(PIPE_SERVICE_OF.unknown, "unstated");
});

test("pipeline card: owner, parent and status name Global Energy Monitor, its date and how the line was matched", () => {
  const gem: PipeGemDoc = { facts: [
    { n: "Basin Oil Pipeline", st: "operating", words: ["operating"], ow: ["Plains (87%); Other (13%)"], pa: ["Plains GP"], upd: "2025-01-02", w: "https://www.gem.wiki/Basin", by: "name" },
    { n: "ANR Gas Pipeline", st: "mixed", words: ["operating", "retired"], ow: ["A", "B", "C", "D"], upd: ["2022-01-01", "2025-01-01"], by: "table" },
  ] };
  const c = pipelineDetail({ s: "eia", c: "crude", st: "operating", el: 2, op: "Plains", n: "Basin", gk: 0, gs: "operating" }, "metric", gem);
  const f = facts(c);
  assert.equal(f.Operator, "Plains (EIA)");
  assert.equal(f.Owners, "Plains (87%); Other (13%) (Global Energy Monitor)");
  assert.equal(f["Parent companies"], "Plains GP (Global Energy Monitor)");
  assert.equal(f.Status, "Operating (Global Energy Monitor, row updated 2025-01-02)");
  assert.match(f["Matched to"], /Basin Oil Pipeline.*by name, country and commodity/);
  assert.deepEqual(c.links, [{ label: "Global Energy Monitor page", href: "https://www.gem.wiki/Basin" }]);
  const m = facts(pipelineDetail({ s: "eia", c: "gas", st: "operating", el: 3, op: "ANR Pipeline Co", gk: 1 }, "metric", gem));
  assert.match(m.Status, /publish no per-line status/);
  assert.match(m["Status in Global Energy Monitor"], /sections listed as operating and retired; which one this is, the source does not say/);
  assert.equal(m.Owners, "differs by section: A / B / C / and 1 more (Global Energy Monitor)");
  // without the side file the card still opens, saying what it does not know
  assert.equal(facts(pipelineDetail({ s: "eia", c: "crude", st: "operating", el: 2, gk: 0, gs: "operating" }, "metric", null)).Owners, "not in our sources");
});

test("a pipeline card says what it carries, then its status, then who runs and owns it", () => {
  const labels = pipelineDetail({ s: "osm", c: "gas", st: "operating", n: "X", km: 10 } as PipeProps).facts.map((f) => f.label);
  assert.deepEqual(labels.slice(0, 4), ["What it carries", "Status", "Operator", "Owners"]);
});
