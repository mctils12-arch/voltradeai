import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import { liveLayers, verifyLayerContract } from "../../render/layerContract.ts";
import * as straitsModule from "./straitsReplay.ts";
import {
  StraitsReplayFollower, asStraitsAnswer, straitsUrl, straitsFeatures, straitLine, straitsStatusLine,
  COVERAGE_COLOR, UNDER_REVIEW_COLOR, STRAITS_LINE_ID, STRAITS_DASH_ID, STRAITS_SOURCE_ID, type StraitsAtAnswer, type StraitReading,
} from "./straitsReplay.ts";
import type maplibregl from "maplibre-gl";

const T0 = 1_796_400_000; // 2026-12-04T16:00Z, on the hour
const SOURCE = "IHO S-23 (1953); digitized by Sieger 2012, doi:10.1594/PANGAEA.777975, CC BY 3.0";
function gate(over: Partial<StraitReading> = {}): StraitReading {
  return {
    id: "dover", name: "Strait of Dover", s23: "x", line: [[1.37, 51.15], [1.62, 50.86]], seas: ["North Sea", "English Channel"],
    status: "ok", hour: { crossings: 12, dir: { "North Sea": 5, "English Channel": 7 }, class: { cargo: 8, tanker: 2, passenger: 1, other: 1 }, vessels_seen: 40, carry: true },
    why_no_data: null, last24h: { crossings: 300, hours_counted: 24, hours_no_data: 0, hours_not_recorded: 0, floor: false },
    coverage: { cls: "covered", share: 1, hours: 168 }, traffic_reading: true, age_sec: 0, ...over,
  };
}
const thin = (over: Partial<StraitReading> = {}) => gate({
  id: "hormuz", name: "Strait of Hormuz", hour: { crossings: 0, dir: {}, class: { cargo: 0, tanker: 0, passenger: 0, other: 0 }, vessels_seen: 1, carry: true },
  coverage: { cls: "thin", share: 0.03, hours: 168 }, traffic_reading: false, ...over,
});
function answer(over: Partial<StraitsAtAnswer> = {}): StraitsAtAnswer {
  return {
    kind: "raw", layer: "chokepoints", at: T0, hour: "2026-12-04T16", gates: [gate(), thin()], left_out: [],
    source: SOURCE, counts_source: "our own vessel archive", basis: "RAW derived counts, not a signal", ...over,
  };
}

test("contract, guard, URL on the hour", () => {
  assert.deepEqual(verifyLayerContract("straitsReplay", { maxFeatures: straitsModule.maxFeatures, vramBudget: straitsModule.vramBudget, dispose: () => {} }), []);
  assert.equal(asStraitsAnswer({}), null);
  assert.equal(asStraitsAnswer({ layer: "chokepoints", gates: [], at: 1 }), null, "an answer without its attribution is refused");
  assert.ok(asStraitsAnswer(answer()));
  assert.equal(straitsUrl(T0 + 3599), `/api/data/replay/chokepoints?at=${T0}`);
});

test("features: one line per strait; a thin strait is dashed grey, never a solid lane", () => {
  const fc = straitsFeatures(answer());
  assert.equal(fc.features.length, 2);
  assert.deepEqual(fc.features[0].properties, { id: "dover", cls: "covered", color: COVERAGE_COLOR.covered, dashed: 0 });
  assert.deepEqual(fc.features[1].properties, { id: "hormuz", cls: "thin", color: COVERAGE_COLOR.thin, dashed: 1 });
  assert.equal(straitsFeatures(null).features.length, 0);
});

test("a gate under review reads 'count under review' with its reason, grey and dashed; never crossed, never covered", () => {
  const sg = gate({ id: "singapore", name: "Singapore Strait (western entrance)", under_review: "our receivers see this strait almost only east of the gate line", traffic_reading: false });
  const line = straitLine(sg, T0 + 600, T0);
  assert.equal(line, "Singapore Strait (western entrance): count under review (our receivers see this strait almost only east of the gate line). 40 vessels seen this hour · hour 16 UTC, 10 min before the playhead.");
  assert.doesNotMatch(line, /crossed|closed|covered/);
  assert.deepEqual(straitsFeatures(answer({ gates: [sg] })).features[0].properties, { id: "singapore", cls: "review", color: UNDER_REVIEW_COLOR, dashed: 1 });
  assert.match(straitsStatusLine(answer({ gates: [gate(), sg] }), false), /1 of 2 straits have receiver coverage \(1 under review\)/);
});

test("wording: thin = no receiver coverage with the count only as vessels seen; partial and floors say 'at least'", () => {
  const t = straitLine(thin(), T0 + 600, T0);
  assert.equal(t, "Strait of Hormuz: no receiver coverage. 1 vessel seen this hour · hour 16 UTC, 10 min before the playhead.");
  assert.doesNotMatch(t, /crossed|closed/, "the zero is never read as traffic");
  assert.equal(straitLine(gate(), T0 + 600, T0),
    "Strait of Dover: 12 crossed this hour (5 into North Sea, 7 into English Channel) · 300 in the 24 h to this hour · hour 16 UTC, 10 min before the playhead.");
  assert.match(straitLine(gate({ coverage: { cls: "partial", share: 0.5, hours: 168 } }), T0, T0), /: at least 12 crossed/);
  assert.match(straitLine(gate({ hour: { ...gate().hour!, carry: false } }), T0, T0), /: at least 12 crossed/);
  assert.match(straitLine(gate({ last24h: { ...gate().last24h, floor: true } }), T0, T0), /at least 300 in the 24 h/);
  assert.equal(straitLine(gate({ status: "no_vessel_data", hour: null, why_no_data: "fetch_failed" }), T0, T0), "Strait of Dover: no vessel data for this hour (fetch failed).");
  assert.equal(straitLine(gate({ status: "not_recorded", hour: null }), T0, T0), "Strait of Dover: not in the record for this hour.");
  assert.equal(straitsStatusLine(answer(), false),
    "Strait crossings, hour 16 UTC: 1 of 2 straits have receiver coverage. Raw counts from our AIS archive, not official transits.");
  assert.match(straitsStatusLine(null, true), /reading the record/);
});

// ── the follower ─────────────────────────────────────────────────────────────
interface FakeMap { sources: Map<string, { data: unknown }>; layers: Set<string>; asMap(): maplibregl.Map }
function fakeMap(): FakeMap {
  const sources = new Map<string, { data: unknown }>();
  const layers = new Set<string>();
  const fm: FakeMap = { sources, layers, asMap: () => impl as unknown as maplibregl.Map };
  const impl = {
    getSource: (id: string) => { const s = sources.get(id); return s ? { setData: (d: unknown) => { s.data = d; } } : undefined; },
    addSource: (id: string, o: { data: unknown }) => { sources.set(id, { data: o.data }); },
    getLayer: (id: string) => (layers.has(id) ? { id } : undefined),
    addLayer: (l: { id: string }) => { layers.add(l.id); },
    removeLayer: (id: string) => { layers.delete(id); },
    removeSource: (id: string) => { sources.delete(id); },
    setPaintProperty: () => {},
  };
  return fm;
}
function manualLoop() {
  let clock = 1000;
  const host: FrameHost = { now: () => clock, scheduler: { request: () => 0, cancel: () => {} }, visibility: { isHidden: () => false, subscribe: () => () => {} } };
  const loop = new FrameLoop(() => host);
  return { loop, step: (ms: number, n = 1) => { for (let i = 0; i < n; i++) { clock += ms; loop.tick(clock); } } };
}
type Pending = { url: string; resolve: (v: unknown) => void };
function fakeFetch() {
  const pending: Pending[] = [];
  const impl = (url: string, init?: { signal?: AbortSignal }) => new Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>((resolve, reject) => {
    init?.signal?.addEventListener("abort", () => reject(Object.assign(new Error("aborted"), { name: "AbortError" })));
    pending.push({ url, resolve: resolve as (v: unknown) => void });
  });
  const respond = (p: Pending, body: unknown, ok = true) => p.resolve({ ok, status: ok ? 200 : 500, json: async () => body });
  return { impl, pending, respond };
}
const flush = () => new Promise((r) => setTimeout(r, 0));
const drawn = (m: FakeMap) => (m.sources.get(STRAITS_SOURCE_ID)!.data as GeoJSON.FeatureCollection).features.length;

test("follower: reads per hour at the leader's playhead, swaps in RENDER, clears on error, remembers, tears down", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let playhead = T0 + 10;
  const fol = new StraitsReplayFollower({ map: map.asMap(), clock: () => ({ value: playhead, target: playhead }), onState: () => {}, fetchImpl: f.impl, loop });
  step(16);
  assert.equal(f.pending.length, 1);
  assert.equal(f.pending[0].url, `/api/data/replay/chokepoints?at=${T0}`);
  f.respond(f.pending[0], answer());
  await flush();
  assert.equal(map.sources.size, 0, "stored only when it lands (Law I)");
  step(16);
  assert.ok(map.layers.has(STRAITS_LINE_ID) && map.layers.has(STRAITS_DASH_ID));
  assert.equal(drawn(map), 2);
  playhead = T0 + 1800;
  step(16, 40);
  assert.equal(f.pending.length, 1, "same hour: no second read");
  playhead = T0 + 7200;
  step(16, 40);
  f.respond(f.pending[1], { error: "boom" }, false);
  await flush();
  step(16);
  assert.equal(fol.getState().error, "boom");
  assert.equal(drawn(map), 0, "nothing from another hour stays up");
  playhead = T0 + 10;
  step(16, 40);
  assert.equal(f.pending.length, 2, "a scrub back to a read hour comes from memory");
  step(16);
  assert.equal(drawn(map), 2);
  assert.ok(liveLayers().some((l) => l.id === STRAITS_LINE_ID));
  fol.dispose();
  assert.equal(map.layers.size, 0);
  assert.equal(map.sources.size, 0);
  assert.ok(!liveLayers().some((l) => l.id === STRAITS_LINE_ID));
});
