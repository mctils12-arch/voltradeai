// Reported cable faults (client/src/lib/cableFaults.ts). Run: npx tsx --test client/src/lib/cableFaults.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { validateStyleMin } from "@maplibre/maplibre-gl-style-spec";
import {
  faultDetail, faultsForCable, faultFactRows, faultPeriod, faultLayerDef, addFaultLayer, removeFaultLayer, faultStatusNote,
  FAULT_ICON, FAULT_LAYER_ID, FAULT_SOURCE_ID, FAULT_DETECTION_NOTE, NOT_DETECTED, type FaultDoc,
} from "./cableFaults.ts";
import { cableDetail } from "./submarineCables.ts";
import { iconNames } from "./mapIcons.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const committed: FaultDoc = JSON.parse(readFileSync(path.resolve(here, "../../public/cables/cable_faults.json"), "utf8"));

const DOC: FaultDoc = {
  compiled: "2026-12-08", with_marker: 1,
  faults: [
    { id: "a", cable: "SEA-ME-WE 5", wd: "Q19828551", what: "Fault; traffic rerouted.", where: "About 11 km off Pakistan's coast", start: "2026-11-18", end: "2026-11-28", source: "Pakistan Telecommunication Authority", read_at: "https://example.org/a" },
    { id: "b", cable: "SEA-ME-WE 5", wd: "Q19828551", what: "Earlier fault.", where: "Not stated", start: "2026-07-01", end: "2026-07-03", source: "Pakistan Telecommunication Authority", read_at: "https://example.org/b" },
    { id: "c", cable: "SJC2", wd: null, what: "Shunt fault.", where: "About 105-146 km from Chung Hom Kok", start: "2026-08-25", end: null, source: "Taiwan MODA", read_at: "https://example.org/c", anchor: { name: "Chung Hom Kok, Hong Kong", wd: "Q5116292" } },
  ],
  markers: { type: "FeatureCollection", features: [{ type: "Feature", id: 1, properties: { fid: "c", source: "reported", confidence: "approximate", open: true }, geometry: { type: "Point", coordinates: [114.205, 22.2173] } }] },
};

test("periods say what the source said: a range, or 'since' with no repair reported", () => {
  assert.equal(faultPeriod({ start: "2026-11-18", end: "2026-11-28" }), "2026-11-18 to 2026-11-28");
  assert.equal(faultPeriod({ start: "2026-08-25", end: null }), "since 2026-08-25 (no repair reported)");
  assert.equal(faultPeriod({ start: "", end: null }), "date not stated");
  // 2026-12-09: an end stated AFTER the record's review date is a scheduled end (PEACE, 1-10 Dec), never "repaired"
  assert.equal(faultPeriod({ start: "2026-12-01", end: "2026-12-10", open: true }),
    "2026-12-01 to 2026-12-10 (end scheduled by the source; not reported done)");
  const one = (f: Partial<FaultDoc["faults"][number]>) => ({ ...DOC, faults: [{ ...DOC.faults[0], ...f }] });
  const sched = faultDetail(DOC.faults[0].id, one({ start: "2026-12-01", end: "2026-12-10", open: true }));
  assert.equal(sched?.stats.find((s) => s.label === "Status")?.value, "open");
  const done = faultDetail(DOC.faults[0].id, one({ start: "2026-11-18", end: "2026-11-28", open: false }));
  assert.equal(done?.stats.find((s) => s.label === "Status")?.value, "repaired");
});

test("faults join a cable by Wikidata id only, newest first", () => {
  assert.deepEqual(faultsForCable("Q19828551", DOC).map((f) => f.id), ["a", "b"]);
  assert.deepEqual(faultsForCable(null, DOC), []);
  assert.deepEqual(faultsForCable("SJC2", DOC), [], "a name is never a join key");
  const rows = faultFactRows(faultsForCable("Q19828551", DOC));
  assert.equal(rows[0].label, "Reported fault 1");
  assert.match(rows[0].value, /^2026-11-18 to 2026-11-28: Fault; traffic rerouted\. Where: About 11 km off Pakistan's coast\. \(reported by Pakistan Telecommunication Authority; not detected by us\)$/);
});

test("a cable card lists the faults reported on it, labelled as reported and not detected", () => {
  const c = cableDetail({ t: "fibre", id: 1, wd: "Q19828551" }, { faults: DOC.faults, wikidata: { Q19828551: { qid: "Q19828551", label: "SEA-ME-WE 5" } } }, "metric");
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.match(f["Reported fault 1"], /not detected by us/);
  assert.match(f["Reported fault 2"], /^2026-07-01 to 2026-07-03/);
  const none = cableDetail({ t: "fibre", id: 1 }, { faults: DOC.faults }, "metric");
  assert.ok(!none.facts.some((x) => /Reported fault/.test(x.label)));
});

test("the marker card says the marker is the named place, not the fault, and that we did not detect it", () => {
  const c = faultDetail("c", DOC)!;
  assert.equal(c.title, "Reported fault: SJC2");
  assert.equal(c.subtitle, `reported by Taiwan MODA; ${NOT_DETECTED}`);
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.match(f.Marker, /the place the source names \(Wikidata Q5116292\)\. The fault's own position is not published\./);
  assert.match(f["Detected by us"], /^No\./);
  assert.deepEqual(c.stats, [{ label: "Since", value: "2026-08" }, { label: "Status", value: "open" }]);
  assert.equal(c.sourceUrl, "https://example.org/c");
  assert.equal(faultDetail("nope", DOC), null);
});

test("layer: a registry symbol, valid under the style spec, colour = open/repaired, teardown leaves nothing", () => {
  assert.ok(iconNames().includes(FAULT_ICON));
  const def = faultLayerDef();
  assert.deepEqual(validateStyleMin({ version: 8, sources: { [FAULT_SOURCE_ID]: { type: "geojson", data: { type: "FeatureCollection", features: [] } } }, layers: [def] } as never), []);
  const layers = new Set<string>(); const sources = new Set<string>();
  const map = {
    getSource: (id: string) => (sources.has(id) ? {} : undefined), addSource: (id: string) => { sources.add(id); }, removeSource: (id: string) => { sources.delete(id); },
    getLayer: (id: string) => (layers.has(id) ? {} : undefined), addLayer: (d: { id: string }) => { layers.add(d.id); }, removeLayer: (id: string) => { layers.delete(id); },
  };
  addFaultLayer(map, DOC);
  assert.ok(layers.has(FAULT_LAYER_ID));
  assert.equal(removeFaultLayer(map), true);
  assert.equal(layers.size + sources.size, 0);
});

test("the detection note states the absence and why", () => {
  assert.match(FAULT_DETECTION_NOTE, /not available yet/);
  assert.match(FAULT_DETECTION_NOTE, /vessel archive covers too little/);
  assert.match(faultStatusNote(DOC), /3 cable faults reported in 2026 by named sources \(1 marked at the place the source names; the rest have no published location\)\. Not detected by us; the list is not complete\./);
  assert.match(faultStatusNote({ ...DOC, reviewed: "2026-12-08" }), /the list is not complete \(last reviewed 2026-12-08\)\./);
  assert.match(FAULT_DETECTION_NOTE, /the list is not complete/);
});

test("the committed file: every fault names its source and page; markers only for named places, approximate, hollow", () => {
  assert.equal(committed.count, committed.faults.length);
  for (const f of committed.faults) {
    assert.ok(f.source && /^https:\/\//.test(f.read_at) && f.what && f.where, f.id);
    assert.match(f.start, /^\d{4}-\d{2}-\d{2}$/);
  }
  const anchored = committed.faults.filter((f) => f.anchor).map((f) => f.id).sort();
  const marked = (committed.markers.features as { properties: { fid: string; confidence: string } }[]).map((m) => m.properties.fid).sort();
  assert.deepEqual(marked, anchored, "a marker exactly where the source names a place");
  for (const m of committed.markers.features as { id: number; properties: { confidence: string } }[]) {
    assert.equal(m.properties.confidence, "approximate");
    assert.ok(m.id >= 2 ** 51 && m.id < 2 ** 53);
  }
  assert.equal(committed.detector?.status, "not available");
});
