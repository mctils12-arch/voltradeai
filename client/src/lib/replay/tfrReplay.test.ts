import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import { liveLayers, verifyLayerContract } from "../../render/layerContract.ts";
import * as tfrModule from "./tfrReplay.ts";
import {
  TfrReplayFollower, asTfrAnswer, tfrUrl, tfrFeatures, tfrKind, tfrStatusLine,
  TFR_FILL_ID, TFR_LINE_ID, TFR_SOURCE_ID, type TfrAtAnswer, type TfrRestriction,
} from "./tfrReplay.ts";
import { RESTRICTION_KIND_COLOR } from "../air/flightRestrictions.ts";
import type maplibregl from "maplibre-gl";

const T0 = 1_796_400_000;
const ring: Array<[number, number]> = [[-77, 38], [-76, 38], [-76, 39], [-77, 39], [-77, 38]];
function restriction(over: Partial<TfrRestriction> = {}): TfrRestriction {
  return {
    notice: "6/0001", citation: "FDC 6/0001", list: { type: "SECURITY", facility: "ZDC", state: "DC", description: "x" },
    listed_seen: T0 - 3600, listed_after: T0 - 5400, already_listed_at_record_start: false,
    published_start: null, published_end: null, rule: "99.7", rings: [ring], ...over,
  };
}
function answer(over: Partial<TfrAtAnswer> = {}): TfrAtAnswer {
  return {
    kind: "raw", layer: "tfr", at: T0, status: "ok", record_started_at: T0 - 86400 * 10, complete: true,
    restrictions: [restriction(), restriction({ notice: "6/0002", rule: "91.137(a)(2)", rings: [ring, ring] }), restriction({ notice: "6/0003", rule: null, rings: null })],
    listed_total: 3, with_outline: 2, without_outline: 1, outside_view: 0, capped: false,
    last_read: T0 - 600, age_sec: 600, age_max_sec: 1800, gap: null, note: "", basis: "RAW", ...over,
  };
}

test("contract, guard, URL", () => {
  assert.deepEqual(verifyLayerContract("tfrReplay", { maxFeatures: tfrModule.maxFeatures, vramBudget: tfrModule.vramBudget, dispose: () => {} }), []);
  assert.equal(asTfrAnswer({}), null);
  assert.equal(asTfrAnswer({ layer: "tfr", restrictions: [], at: 1 }), null);
  assert.ok(asTfrAnswer(answer()));
  assert.equal(tfrUrl(T0 + 59), `/api/data/replay/tfr?at=${Math.floor((T0 + 59) / 60) * 60}&bbox=${encodeURIComponent("-180,-90,180,90")}`);
});

test("kinds come from the rule the FAA names, with the live layer's colors; one polygon per outlined area", () => {
  assert.equal(tfrKind(restriction()), "security");
  assert.equal(tfrKind(restriction({ rule: "91.137(a)(2)" })), "hazard");
  assert.equal(tfrKind(restriction({ rule: null })), "not_cited");
  const fc = tfrFeatures(answer());
  assert.equal(fc.features.length, 3, "two areas for 6/0002, none for the notice without an outline");
  assert.equal(fc.features[0].properties?.color, RESTRICTION_KIND_COLOR.security);
  assert.equal(fc.features[1].properties?.kind, "hazard");
  assert.equal(tfrFeatures(answer({ status: "gap", restrictions: [restriction()] })).features.length, 0, "a gap draws nothing");
});

test("status lines: every state in plain words, and the record's age at the playhead", () => {
  assert.equal(tfrStatusLine(answer(), T0, false),
    "Flight restrictions: 3 on the FAA's list, 2 drawn, 1 without a published outline · last change in the record 10 min before the playhead; reads every 30 min");
  assert.match(tfrStatusLine(answer({ status: "before_record", restrictions: [] }), T0, false), /began .* after this time, so nothing is shown/);
  assert.match(tfrStatusLine(answer({ status: "before_record", record_started_at: null }), T0, false), /no record/);
  assert.match(tfrStatusLine(answer({ status: "not_recorded" }), T0, false), /not recorded on this day/);
  assert.match(tfrStatusLine(answer({ status: "gap", gap: { from: T0 - 7200, to: T0 + 600 } }), T0, false), /gap here \(no read from .* to .*\), so nothing is shown/);
  assert.match(tfrStatusLine(answer(), T0 + 300, false), /catching up/);
  assert.match(tfrStatusLine(null, T0, true), /reading the record/);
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
const drawn = (m: FakeMap) => (m.sources.get(TFR_SOURCE_ID)!.data as GeoJSON.FeatureCollection).features.length;

test("follower: reads at the leader's playhead, swaps in RENDER, re-reads per minute, clears for a gap, tears down", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let playhead = T0 + 10;
  const fol = new TfrReplayFollower({ map: map.asMap(), clock: () => ({ value: playhead, target: playhead }), onState: () => {}, fetchImpl: f.impl, loop });
  step(16);
  assert.equal(f.pending.length, 1);
  assert.match(f.pending[0].url, new RegExp(`at=${Math.floor((T0 + 10) / 60) * 60}&`));
  f.respond(f.pending[0], answer());
  await flush();
  assert.equal(map.sources.size, 0, "stored only when it lands (Law I)");
  step(16);
  assert.ok(map.layers.has(TFR_FILL_ID) && map.layers.has(TFR_LINE_ID));
  assert.equal(drawn(map), 3);
  step(16, 40);
  assert.equal(f.pending.length, 1, "same minute: no second read");
  playhead = T0 - 86400 * 20;
  step(16, 40);
  f.respond(f.pending[1], answer({ at: playhead, status: "before_record", restrictions: [] }));
  await flush();
  step(16);
  assert.equal(drawn(map), 0, "nothing from another time stays up");
  playhead = T0 + 3600;
  step(16, 40);
  f.respond(f.pending[2], { error: "boom" }, false);
  await flush();
  step(16);
  assert.equal(fol.getState().error, "boom");
  assert.equal(drawn(map), 0);
  playhead = T0 + 10;
  step(16, 40);
  assert.equal(f.pending.length, 3, "a scrub back to a read minute comes from memory");
  step(16);
  assert.equal(drawn(map), 3);
  assert.ok(liveLayers().some((l) => l.id === TFR_FILL_ID));
  fol.dispose();
  assert.equal(map.layers.size, 0);
  assert.equal(map.sources.size, 0);
  assert.ok(!liveLayers().some((l) => l.id === TFR_FILL_ID));
});
