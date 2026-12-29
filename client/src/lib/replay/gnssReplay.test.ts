import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import { liveLayers, verifyLayerContract } from "../../render/layerContract.ts";
import * as gnssModule from "./gnssReplay.ts";
import {
  GnssReplayFollower, asGnssAnswer, gnssUrl, serverBbox, gnssCellClass, gnssFeatures, gnssStatusLine,
  GNSS_FILL_ID, GNSS_SOURCE_ID, type GnssAtAnswer, type GnssFollowerState,
} from "./gnssReplay.ts";
import type maplibregl from "maplibre-gl";

const T0 = 1_796_400_000;

function answer(over: Partial<GnssAtAnswer> = {}): GnssAtAnswer {
  return {
    kind: "raw", layer: "gnss", at: T0, span_sec: 900, from: T0 - 900, bbox: [-180, -90, 180, 90], zoom: 5, cell_deg: 0.5,
    cells: [[54.5, 20, 40, 12, 10, 4], [50, 10, 30, 0, 8, 0], [10, 10, 2, 2, 1, 1]], cells_total: 3, capped: false,
    fixes: 72, fixes_without_integrity: 0, newest_fix: T0 - 30, age_sec: 30,
    hours: [{ hour: T0 - (T0 % 3600), state: "local" }], status: "ok", note: "", basis: "RAW counts", generated_at: "x",
    ...over,
  };
}

test("contract: the module declares Law IV's caps and teardown", () => {
  assert.deepEqual(verifyLayerContract("gnssReplay", { maxFeatures: gnssModule.maxFeatures, vramBudget: gnssModule.vramBudget, dispose: () => {} }), []);
});

test("only a real answer is accepted (the harness answers unknown routes with {})", () => {
  assert.equal(asGnssAnswer({}), null);
  assert.equal(asGnssAnswer(null), null);
  assert.equal(asGnssAnswer({ layer: "gnss", cells: [], at: 5 }), null);
  assert.ok(asGnssAnswer(answer()));
});

test("URL: playhead bucketed to the minute; view wrapped into the server's bbox", () => {
  assert.equal(gnssUrl(T0 + 59, { w: -10, s: 40, e: 10, n: 50 }, 5.678),
    `/api/data/replay/gnss?at=${Math.floor((T0 + 59) / 60) * 60}&bbox=${encodeURIComponent("-10.0000,40.0000,10.0000,50.0000")}&zoom=5.68`);
  assert.equal(serverBbox({ w: -400, s: -95, e: 300, n: 95 }), "-180,-90,180,90");
  assert.equal(serverBbox({ w: 170, s: 0, e: 190, n: 10 }), "170.0000,0.0000,-170.0000,10.0000");
  assert.equal(serverBbox({ w: 100, s: 0, e: 180, n: 10 }), "100.0000,0.0000,180.0000,10.0000");
});

test("classes: a thin cell is never colored by a share; bands at 2% and 10% of aircraft", () => {
  assert.equal(gnssCellClass(2, 2), "thin");
  assert.equal(gnssCellClass(100, 1), "low");
  assert.equal(gnssCellClass(100, 5), "mid");
  assert.equal(gnssCellClass(10, 4), "high");
  const fc = gnssFeatures(answer());
  assert.equal(fc.features.length, 3);
  assert.deepEqual(fc.features.map((f) => f.properties?.cls), ["high", "low", "thin"]);
  const ring = (fc.features[0].geometry as GeoJSON.Polygon).coordinates[0];
  assert.deepEqual(ring, [[20, 54.5], [20.5, 54.5], [20.5, 55], [20, 55], [20, 54.5]]);
  assert.equal(gnssFeatures(null).features.length, 0);
});

test("status line: plain words for every state, and the age against the playhead (Law V)", () => {
  assert.match(gnssStatusLine(answer(), T0, false), /^GPS integrity: 3 cells, 1 with over 10% of aircraft reporting no GPS accuracy · newest fix 30 s before the playhead$/);
  assert.match(gnssStatusLine(answer(), T0 + 600, false), /newest fix 11 min before the playhead · catching up/);
  assert.match(gnssStatusLine(answer({ status: "missing", cells: [] }), T0, false), /recorded no aircraft at this time/);
  assert.match(gnssStatusLine(answer({ status: "expired", cells: [] }), T0, false), /past the aircraft archive's replay retention/);
  assert.match(gnssStatusLine(answer({ status: "none", cells: [] }), T0, false), /no airborne aircraft/);
  assert.match(gnssStatusLine(null, T0, true), /reading the archive/);
  assert.match(gnssStatusLine(answer({ capped: true, cells_total: 9000 }), T0, false), /3 of 9000 cells/);
});

// ── the follower ─────────────────────────────────────────────────────────────
interface FakeMap { pose: { lng: number; lat: number; zoom: number; pitch: number; bearing: number }; sources: Map<string, { data: unknown }>; layers: Set<string>; paint: number[]; asMap(): maplibregl.Map }
function fakeMap(): FakeMap {
  const sources = new Map<string, { data: unknown }>();
  const layers = new Set<string>();
  const paint: number[] = [];
  const fm: FakeMap = { pose: { lng: 20, lat: 55, zoom: 6, pitch: 0, bearing: 0 }, sources, layers, paint, asMap: () => impl as unknown as maplibregl.Map };
  const impl = {
    getCenter: () => ({ lng: fm.pose.lng, lat: fm.pose.lat }),
    getZoom: () => fm.pose.zoom,
    getPitch: () => fm.pose.pitch,
    getBearing: () => fm.pose.bearing,
    getContainer: () => ({ clientWidth: 1000, clientHeight: 800 }),
    getSource: (id: string) => {
      const s = sources.get(id);
      return s ? { setData: (d: unknown) => { s.data = d; } } : undefined;
    },
    addSource: (id: string, o: { data: unknown }) => { sources.set(id, { data: o.data }); },
    getLayer: (id: string) => (layers.has(id) ? { id } : undefined),
    addLayer: (l: { id: string }) => { layers.add(l.id); },
    removeLayer: (id: string) => { layers.delete(id); },
    removeSource: (id: string) => { sources.delete(id); },
    setPaintProperty: (_id: string, _k: string, v: number) => { paint.push(v); },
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

test("follower: reads at the leader's playhead, swaps in RENDER, re-reads on a new minute, never on the same one", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let playhead = T0 + 30;
  const states: GnssFollowerState[] = [];
  const fol = new GnssReplayFollower({ map: map.asMap(), clock: () => ({ value: playhead, target: playhead }), onState: (s) => states.push(s), fetchImpl: f.impl, loop });
  step(16, 30); // the camera settles, then one read
  assert.equal(f.pending.length, 1);
  assert.match(f.pending[0].url, new RegExp(`^/api/data/replay/gnss\\?at=${Math.floor((T0 + 30) / 60) * 60}&`));
  f.respond(f.pending[0], answer());
  await flush();
  assert.equal(map.sources.size, 0, "the answer is only stored when it lands (Law I)");
  step(16);
  assert.equal(map.layers.has(GNSS_FILL_ID), true);
  assert.equal((map.sources.get(GNSS_SOURCE_ID)!.data as GeoJSON.FeatureCollection).features.length, 3);
  step(16, 20);
  assert.ok(map.paint.length > 0 && map.paint[map.paint.length - 1] > 0.3, "faded in by a lerp, not a jump");
  assert.equal(map.paint[0] < 0.3, true);
  step(16, 30);
  assert.equal(f.pending.length, 1, "same minute: no second read");
  playhead += 120;
  step(16, 40);
  assert.equal(f.pending.length, 2, "a new minute: one more read");
  assert.equal(liveLayers().some((l) => l.id === GNSS_FILL_ID), true);
  fol.dispose();
  assert.equal(map.layers.size, 0);
  assert.equal(map.sources.size, 0);
  assert.equal(liveLayers().some((l) => l.id === GNSS_FILL_ID), false, "teardown leaves the live registry");
  assert.ok(states.length > 0);
});

test("follower: a time the archive did not record clears the cells instead of keeping another time's", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let playhead = T0;
  const fol = new GnssReplayFollower({ map: map.asMap(), clock: () => ({ value: playhead, target: playhead }), onState: () => {}, fetchImpl: f.impl, loop });
  step(16, 30);
  f.respond(f.pending[0], answer());
  await flush();
  step(16, 2);
  playhead = T0 - 10 * 86400;
  step(16, 40);
  f.respond(f.pending[1], answer({ at: playhead, status: "expired", cells: [], newest_fix: null, age_sec: null }));
  await flush();
  step(16, 2);
  assert.equal((map.sources.get(GNSS_SOURCE_ID)!.data as GeoJSON.FeatureCollection).features.length, 0);
  assert.equal(fol.getState().data?.status, "expired");
  // a failed read also clears: an error never leaves stale cells up
  playhead = T0 + 3600;
  step(16, 40);
  f.respond(f.pending[2], { error: "boom" }, false);
  await flush();
  step(16, 2);
  assert.equal(fol.getState().error, "boom");
  assert.equal((map.sources.get(GNSS_SOURCE_ID)!.data as GeoJSON.FeatureCollection).features.length, 0);
  fol.dispose();
});

test("follower: a swap the style refuses is retried next frame and counted, never dropped", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  const impl = map.asMap() as unknown as { addSource: (id: string, o: { data: unknown }) => void };
  const real = impl.addSource;
  let refuse = 1;
  impl.addSource = (id, o) => { if (refuse-- > 0) throw new Error("Style is not done loading"); real(id, o); };
  const fol = new GnssReplayFollower({ map: map.asMap(), clock: () => ({ value: T0, target: T0 }), onState: () => {}, fetchImpl: f.impl, loop });
  step(16, 30);
  f.respond(f.pending[0], answer());
  await flush();
  step(16);
  assert.equal(fol.renderRetries, 1);
  assert.match(fol.lastRenderError ?? "", /not done loading/);
  step(16);
  assert.equal((map.sources.get(GNSS_SOURCE_ID)!.data as GeoJSON.FeatureCollection).features.length, 3, "the same answer lands on the next frame");
  fol.dispose();
});

test("follower: a scrub back to a minute already read comes from memory, not the network", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let playhead = T0;
  const fol = new GnssReplayFollower({ map: map.asMap(), clock: () => ({ value: playhead, target: playhead }), onState: () => {}, fetchImpl: f.impl, loop });
  step(16, 30);
  f.respond(f.pending[0], answer());
  await flush();
  playhead = T0 + 600;
  step(16, 40);
  f.respond(f.pending[1], answer({ at: T0 + 600 }));
  await flush();
  playhead = T0;
  step(16, 40);
  assert.equal(f.pending.length, 2);
  fol.dispose();
});
