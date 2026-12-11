import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import { liveLayers } from "../../render/layerContract.ts";
import { FleetReplayController, framingOffset, playRateSecPerSec, springEase, type FocusDebug, type ReplayState } from "./fleetReplayController.ts";
import type { FleetReplayLayer } from "./fleetReplayLayer.ts";
import { HEAD_STRIDE, LOD_FULL, headAt, type FleetTrack } from "./fleetModel.ts";
import type { CloseApproachEntry } from "./closeApproachView.ts";
import type maplibregl from "maplibre-gl";

const T0 = 1_759_000_000;

interface EaseCall { center: [number, number]; zoom: number; pitch: number; bearing: number; easing?: (x: number) => number }
interface FakeMap {
  pose: { lng: number; lat: number; zoom: number; pitch: number; bearing: number };
  layers: Map<string, FleetReplayLayer>;
  calls: { easeTo: EaseCall[]; repaint: number };
  asMap(): maplibregl.Map;
}

/** minimal MapLibre stand-in: only what the controller touches */
function fakeMap(pose = { lng: -100, lat: 40, zoom: 8, pitch: 0, bearing: 0 }): FakeMap {
  const layers = new Map<string, FleetReplayLayer>();
  const calls = { easeTo: [] as EaseCall[], repaint: 0 };
  const fm: FakeMap = { pose, layers, calls, asMap: () => impl as unknown as maplibregl.Map };
  const impl = {
    getCenter: () => ({ lng: fm.pose.lng, lat: fm.pose.lat }),
    getZoom: () => fm.pose.zoom,
    getPitch: () => fm.pose.pitch,
    getBearing: () => fm.pose.bearing,
    getContainer: () => ({ clientWidth: 1000, clientHeight: 800, appendChild() { return null; } }),
    getLayer: (id: string) => layers.get(id),
    addLayer: (l: FleetReplayLayer) => { layers.set(l.id, l); },
    removeLayer: (id: string) => { layers.delete(id); },
    isStyleLoaded: () => true,
    triggerRepaint: () => { calls.repaint++; },
    easeTo: (o: EaseCall) => { calls.easeTo.push(o); },
    getTerrain: () => null,
  };
  return fm;
}

function manualLoop(): { loop: FrameLoop; step: (ms: number, n?: number) => void; now: () => number } {
  let clock = 1000;
  const host: FrameHost = {
    now: () => clock,
    scheduler: { request: () => 0, cancel: () => {} },
    visibility: { isHidden: () => false, subscribe: () => () => {} },
  };
  const loop = new FrameLoop(() => host);
  return {
    loop,
    now: () => clock,
    step: (ms: number, n = 1) => { for (let i = 0; i < n; i++) { clock += ms; loop.tick(clock); } },
  };
}

function windowPayload(opts: { hexes?: number; from: number; to: number; capped?: boolean; ca?: CloseApproachEntry[] }) {
  const hexes = [];
  const n = opts.hexes ?? 3;
  for (let i = 0; i < n; i++) {
    const points: Array<[number, number, number, number | null]> = [];
    for (let k = 0; k <= 12; k++) points.push([opts.from + k * 300, 40 + i * 0.05 + k * 0.01, -100 + k * 0.02, 9000 + i * 100]);
    hexes.push({ i: `h${i.toString(16).padStart(5, "0")}`, c: `CS${i}`, points, raw_count: points.length, truncated: false });
  }
  return {
    kind: "aircraft", from: opts.from, to: opts.to, zoom: 8, step_sec: 300,
    hexes, hexes_seen: opts.capped ? n + 50 : n, total_points: hexes.length * 13,
    coverage: { requested_from: opts.from, scanned_from: opts.from, complete: true, files_scanned: 1 },
    closeApproaches: opts.ca ?? [],
    closeApproachesMeta: { evaluated_hexes: n, found: (opts.ca ?? []).length, returned: (opts.ca ?? []).length, capped: false, partial_scan: false },
  };
}

type Pending = { url: string; resolve: (v: unknown) => void; signal?: AbortSignal };
function fakeFetch() {
  const pending: Pending[] = [];
  const impl = ((url: string, init?: RequestInit) => new Promise((resolve, reject) => {
    const p: Pending = { url, resolve, signal: init?.signal ?? undefined };
    init?.signal?.addEventListener("abort", () => {
      reject(Object.assign(new Error("aborted"), { name: "AbortError" }));
    });
    pending.push(p);
  })) as unknown as typeof fetch;
  const respond = (p: Pending, body: unknown, ok = true) =>
    p.resolve({ ok, status: ok ? 200 : 500, json: async () => body });
  return { impl, pending, respond };
}

const flush = () => new Promise((r) => setTimeout(r, 170));

test("the window read follows the camera TARGET: settled pose, not mid-gesture frames", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  const states: ReplayState[] = [];
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: (s) => states.push(s), onPlayhead: () => {} });
  const from = T0, to = T0 + 3600;
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  step(16);
  assert.equal(f.pending.length, 1, "opening fetches immediately from the current pose");
  assert.match(f.pending[0].url, /\/api\/data\/aircraft\/window\?bbox=/);
  assert.match(f.pending[0].url, /&max=2000/, "full tier asks for the full fleet");
  f.respond(f.pending[0], windowPayload({ from, to }));
  await flush();
  step(16, 3);
  // a pan in progress: poses change every frame → no request
  for (let k = 0; k < 20; k++) { map.pose.lng += 0.2; step(16); }
  assert.equal(f.pending.length, 1, "no request while the destination is unknown");
  // the gesture stops; 250 ms of stillness → the settled pose is the target
  step(16, 20);
  assert.equal(f.pending.length, 2, "one re-read once the view settled outside the fetched box");
  c.dispose();
});

test("a newer target aborts the older read; the old fleet stays drawn until the new lands", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let last: ReplayState | null = null;
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "reduced", onState: (s) => { last = s; }, onPlayhead: () => {} });
  const from = T0, to = T0 + 3600;
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  step(16);
  f.respond(f.pending[0], windowPayload({ from, to, hexes: 4 }));
  await flush();
  step(16, 2);
  const layer = map.layers.get("fleet-replay-3d");
  assert.ok(layer, "the fleet layer is on the map");
  assert.equal(last!.data!.hexes.length, 4);
  // jump far, settle → read #2 in flight (settle 250 ms + the 400 ms
  // minimum spacing between reads)
  map.pose.lng = -80; step(16, 40);
  assert.equal(f.pending.length, 2);
  const second = f.pending[1];
  // jump again before #2 lands → #2 aborted, #3 issued
  map.pose.lng = -60; step(500); step(16, 20);
  assert.equal(f.pending.length, 3);
  assert.equal(second.signal?.aborted, true, "superseded read aborted");
  assert.equal(last!.data!.hexes.length, 4, "previous fleet still the drawn data");
  f.respond(f.pending[2], windowPayload({ from, to, hexes: 2 }));
  await flush();
  assert.equal(last!.data!.hexes.length, 2);
  assert.match(f.pending[2].url, /&max=1000/, "reduced tier asks for its own cap");
  c.dispose();
});

test("LOD: batched geometry per class, heads instanced; tier budgets bound the counts", async () => {
  const map = fakeMap({ lng: -99.9, lat: 40.2, zoom: 8, pitch: 0, bearing: 0 });
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let last: ReplayState | null = null;
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "minimal", onState: (s) => { last = s; }, onPlayhead: () => {} });
  const from = T0, to = T0 + 3600;
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  step(16);
  f.respond(f.pending[0], windowPayload({ from, to, hexes: 200 }));
  await flush();
  c.setPlayheadTarget(T0 + 1800);
  step(16, 40);
  await flush();
  const lod = last!.lod;
  assert.equal(lod.tracks, 200);
  assert.ok(lod.full <= 12, `minimal tier: ≤ 12 curtains (got ${lod.full})`);
  assert.ok(lod.full + lod.thin <= 12 + 120);
  assert.ok(lod.full > 0 && lod.thin > 0 && lod.headOnly > 0, JSON.stringify(lod));
  const counts = map.layers.get("fleet-replay-3d")!.getCounts();
  assert.ok(counts.full > 0 && counts.thin > 0, "one batched buffer per class");
  assert.ok(counts.heads > 0 && counts.heads <= 400);
  c.dispose();
});

test("close approach focus: playhead to t − 60 s, camera to the midpoint, full-res tracks, highlight", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let last: ReplayState | null = null;
  let ph = { value: 0, target: 0 };
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: (s) => { last = s; }, onPlayhead: (value, target) => { ph = { value, target }; } });
  const from = T0, to = T0 + 3600;
  const ca: CloseApproachEntry = { a: "h00000", b: "h00001", ca: "CS0", cb: "CS1", t: (T0 + 1500) * 1000, horizNm: 2.9, vertFt: 100, confidence: "high", basis: "x", lat: 40.1, lon: -99.8, altAFt: 29528, altBFt: 29856 };
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  step(16);
  f.respond(f.pending[0], windowPayload({ from, to, ca: [ca] }));
  await flush();
  step(16, 2);
  c.focusApproach(ca);
  assert.equal(map.calls.easeTo.length, 1);
  const e = map.calls.easeTo[0];
  assert.deepEqual(e.center, [-99.8, 40.1]);
  assert.equal(e.pitch, 55);
  assert.equal(typeof e.easing, "function");
  step(16, 60);
  assert.equal(Math.round(ph.target), T0 + 1440, "t − 60 s");
  assert.ok(Math.abs(ph.value - (T0 + 1440)) < 1, "the drawn playhead lerped there");
  // the pair's full-fidelity tracks are requested from the track endpoint
  const trackReqs = f.pending.filter((p) => p.url.startsWith("/api/data/track/aircraft/"));
  assert.equal(trackReqs.length, 2);
  for (const p of trackReqs) {
    f.respond(p, { points: [
      { t: T0 + 1400, la: 40.1, lo: -99.9, al: 9000 }, { t: T0 + 1430, la: 40.11, lo: -99.88, al: 9000 },
      { t: T0 + 1460, la: 40.12, lo: -99.86, al: 9000 },
    ] });
  }
  await flush();
  assert.equal(last!.focusFullRes, "ok");
  assert.match(last!.focusKey!, /^h00000\|h00001\|/);
  // the camera destination is the query target while the flight is in progress
  const before = f.pending.length;
  map.pose.lng = -99.85; step(16);
  assert.ok(f.pending.length >= before);
  c.focusApproach(null);
  await flush();
  assert.equal(last!.focusKey, null);
  c.dispose();
});

test("focus: a full-res response that does not cover the encounter is rejected (window tracks kept, honest 'failed')", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let last: ReplayState | null = null;
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: (s) => { last = s; }, onPlayhead: () => {} });
  const from = T0, to = T0 + 3600;
  const ca: CloseApproachEntry = { a: "h00000", b: "h00001", t: (T0 + 1500) * 1000, horizNm: 2.9, vertFt: 100, confidence: "high", basis: "x", lat: 40.1, lon: -99.8 };
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  step(16);
  f.respond(f.pending[0], windowPayload({ from, to, ca: [ca] }));
  await flush();
  step(16, 2);
  c.focusApproach(ca);
  for (const p of f.pending.filter((x) => x.url.startsWith("/api/data/track/"))) {
    // a track from somewhere else entirely (another time, another place)
    f.respond(p, { points: [{ t: T0 + 80_000, la: 36, lo: -97, al: 500 }, { t: T0 + 80_060, la: 36.1, lo: -97, al: 900 }] });
  }
  await flush();
  assert.equal(last!.focusFullRes, "failed");
  step(16, 30);
  await flush();
  const counts = map.layers.get("fleet-replay-3d")!.getCounts();
  assert.ok(counts.full > 0, "the focused pair still draws from its window tracks");
  c.dispose();
});

test("playback advances the target continuously and stops at the window end", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let ph = { value: 0, target: 0, playing: false };
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: () => {}, onPlayhead: (value, target, playing) => { ph = { value, target, playing }; } });
  const from = T0, to = T0 + 3600;
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  step(16);
  f.respond(f.pending[0], windowPayload({ from, to }));
  await flush();
  c.setPlaying(true); // at the end → restarts from the window start
  assert.equal(Math.round(ph.target), from);
  step(16, 1);
  const rate = playRateSecPerSec(3600, 300);
  step(100, 10);
  assert.ok(ph.target > from + rate * 0.9 && ph.target < from + rate * 1.2, `≈1 s of replay (${ph.target - from} vs ${rate})`);
  step(100, 200);
  assert.equal(ph.target, to);
  assert.equal(c.isPlaying(), false);
  c.dispose();
});

test("dispose tears everything down (Law IV): callbacks, layer, registry, in-flight reads", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  const before = loop.registrationCount;
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: () => {}, onPlayhead: () => {} });
  assert.equal(loop.registrationCount, before + 3);
  assert.ok(liveLayers().some((l) => l.id === "fleet-replay-3d"));
  c.setQuery({ kind: "aircraft", fromSec: T0, toSec: T0 + 3600, stepSec: 300 });
  step(16);
  const inflight = f.pending[0];
  c.dispose();
  assert.equal(loop.registrationCount, before);
  assert.equal(map.layers.has("fleet-replay-3d"), false);
  assert.equal(liveLayers().some((l) => l.id === "fleet-replay-3d"), false);
  assert.equal(inflight.signal?.aborted, true);
  c.dispose(); // idempotent
});

test("a failing read keeps the old fleet, reports the error, and backs off (no 400 ms hammering)", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let last: ReplayState | null = null;
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: (s) => { last = s; }, onPlayhead: () => {} });
  const from = T0, to = T0 + 3600;
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  step(16);
  f.respond(f.pending[0], windowPayload({ from, to, hexes: 5 }));
  await flush();
  map.pose.lng = -80; step(16, 40);
  assert.equal(f.pending.length, 2);
  f.respond(f.pending[1], { error: "window read failed" }, false);
  await flush();
  assert.equal(last!.error, "window read failed");
  assert.equal(last!.data!.hexes.length, 5, "previous fleet still drawn");
  step(16, 40); // 640 ms: inside the 1 s backoff
  assert.equal(f.pending.length, 2, "no retry inside the backoff");
  step(16, 40);
  assert.equal(f.pending.length, 3, "retried after the backoff");
  c.dispose();
});

test("framingOffset: the pair is framed in the map area the panel does not cover", () => {
  const container = { getBoundingClientRect: () => ({ left: 0, top: 48, right: 390, bottom: 780 }) };
  // phone bottom sheet (spans the width, covers the lower half) → shift up
  const [ox, oy] = framingOffset(container, { left: 8, top: 345, right: 382, bottom: 770 });
  assert.equal(ox, 0);
  const cy = (48 + 780) / 2;
  assert.equal(oy, Math.round((48 + (345 - 48) / 2) - cy));
  assert.ok(oy < 0);
  // desktop side panel on the left → shift right into the free band
  const desk = { getBoundingClientRect: () => ({ left: 0, top: 56, right: 1440, bottom: 900 }) };
  const [dx, dy] = framingOffset(desk, { left: 64, top: 218, right: 364, bottom: 700 });
  assert.equal(dy, 0);
  assert.equal(dx, Math.round((364 + (1440 - 364) / 2) - 720));
  // no overlap / no rect → no offset
  assert.deepEqual(framingOffset(desk, { left: 2000, top: 0, right: 2100, bottom: 10 }), [0, 0]);
  assert.deepEqual(framingOffset(null, null), [0, 0]);
});

test("helpers: play rate matches the old tick cadence; spring easing is monotone 0→1", () => {
  assert.equal(playRateSecPerSec(24 * 3600, 300), (24 * 3600 / 60) / 0.9);
  assert.equal(playRateSecPerSec(3600, 300), 300 / 0.9);
  assert.equal(springEase(0), 0);
  assert.equal(springEase(1), 1);
  let prev = 0;
  for (let x = 0.05; x <= 1; x += 0.05) { const v = springEase(x); assert.ok(v >= prev); prev = v; }
});

test("WORLD REPLAY: a follower rides the leader's clock and never plays on its own", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  const from = T0, to = T0 + 3600;
  const leader = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: () => {}, onPlayhead: () => {} });
  let fph = { value: 0, target: 0, playing: true };
  const follower = new FleetReplayController({
    map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", layerId: "fleet-replay-3d-vessels", debugHook: false,
    clock: () => leader.getPlayhead(), onState: () => {}, onPlayhead: (value, target, playing) => { fph = { value, target, playing }; },
  });
  assert.ok(map.layers.has("fleet-replay-3d") && map.layers.has("fleet-replay-3d-vessels"), "two layers, two ids");
  leader.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  follower.setQuery({ kind: "vessels", fromSec: from, toSec: to, stepSec: 300 });
  follower.setPlaying(true); // ignored: the leader owns play
  assert.equal(follower.isPlaying(), false);
  leader.setPlayheadTarget(from + 600);
  step(100, 30);
  const l = leader.getPlayhead();
  const fo = follower.getPlayhead();
  assert.equal(fo.target, l.target);
  assert.ok(Math.abs(fo.value - l.value) < 1, `same instant (${fo.value} vs ${l.value})`);
  assert.equal(fph.playing, false);
  follower.dispose();
  assert.ok(map.layers.has("fleet-replay-3d"), "disposing the follower leaves the leader's layer");
  leader.dispose();
});

// "Replay this flight" (replay agent, 2026-12-06): a single-track focus.
test("focusTrack: one track highlighted, the rest dimmed, full detail kept, the camera flies to its head", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let last: ReplayState | null = null;
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "minimal", onState: (s) => { last = s; }, onPlayhead: () => {} });
  const from = T0, to = T0 + 3600;
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  step(16);
  f.respond(f.pending[0], windowPayload({ from, to, hexes: 30 }));
  await flush();
  step(16, 3);
  c.setPlayheadTarget(from + 1800);
  step(16, 40);
  // upper-case on the way in: matched to the fleet's own spelling
  c.focusTrack("H0001B");
  assert.equal(c.getFocusedTrack(), "h0001b");
  const layer = map.layers.get("fleet-replay-3d")! as unknown as { uni: { hlA: number; hlB: number } };
  assert.ok(layer.uni.hlA >= 0, "the track's slot is highlighted");
  assert.equal(layer.uni.hlB, -1, "one track, not a pair");
  // the camera flies to the track's head at the playhead (track 0x1b: lat 40 + 27*0.05 + 6*0.01)
  assert.equal(map.calls.easeTo.length, 1);
  const e = map.calls.easeTo[0];
  assert.ok(Math.abs(e.center[1] - (40 + 27 * 0.05 + 0.06)) < 0.011, `flew to lat ${e.center[1]}`);
  assert.ok(e.zoom >= 9 && e.pitch >= 55);
  step(16, 20);
  await flush();
  assert.equal(last!.focusKey, "track:h0001b");
  // full detail on a minimal-tier budget: the focused track is never the one dropped
  const idx = (c as unknown as { idIndex: Map<string, number> }).idIndex.get("h0001b")!;
  const lods = (c as unknown as { lods: Uint8Array }).lods;
  assert.equal(lods[idx], LOD_FULL, "full detail for the focused track");
  // the other heads are dimmed
  const heads = (c as unknown as { headInst: Float32Array }).headInst;
  const counts = map.layers.get("fleet-replay-3d")!.getCounts();
  let dimmed = 0, bright = 0;
  for (let k = 0; k < counts.heads; k++) { const a = heads[k * HEAD_STRIDE + 7]; if (a >= 0.99) bright++; else dimmed++; }
  assert.ok(bright >= 1 && dimmed >= 1, `bright ${bright}, dimmed ${dimmed}`);
  // a pair focus replaces it, and clearing leaves nothing focused
  const ca: CloseApproachEntry = { a: "h00000", b: "h00001", t: (T0 + 1500) * 1000, horizNm: 2.9, vertFt: 100, confidence: "high", basis: "x", lat: 40.1, lon: -99.8 };
  c.focusApproach(ca);
  assert.equal(c.getFocusedTrack(), null);
  c.focusTrack("h00002", { fly: false });
  assert.equal(map.calls.easeTo.length, 2, "no flight with fly: false");
  assert.equal(c.getFocusedTrack(), "h00002");
  c.focusTrack(null);
  step(16);
  await flush();
  assert.equal(c.getFocusedTrack(), null);
  assert.equal(layer.uni.hlA, -1);
  assert.equal(last!.focusKey, null);
  c.dispose();
});

test("focusTrack before the window lands: the flight and the highlight happen when the track arrives", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: () => {}, onPlayhead: () => {} });
  const from = T0, to = T0 + 3600;
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  c.focusTrack("h00001");
  assert.equal(map.calls.easeTo.length, 0, "nothing to fly to yet");
  step(16);
  f.respond(f.pending[0], windowPayload({ from, to }));
  await flush();
  step(16, 2);
  assert.equal(map.calls.easeTo.length, 1, "flew once the track arrived");
  assert.ok((map.layers.get("fleet-replay-3d")! as unknown as { uni: { hlA: number } }).uni.hlA >= 0);
  c.dispose();
});

// "Replay this flight" (2026-12-08): the owner's watched N252QS flew Port
// Angeles → Las Vegas, 379 archived fixes over 2.2 h. The window read clips
// every track to the camera's query box, so a camera on the head holds only
// the part on screen; the focused flight is read whole over the range.
function longFlight(from: number, n = 379, spanSec = 2.2 * 3600) {
  const pts = [];
  for (let k = 0; k < n; k++) {
    const f = k / (n - 1);
    pts.push({ t: from + Math.round(f * spanSec), la: 48.12 - f * 12.04, lo: -123.5 + f * 8.35, al: 11000 });
  }
  return pts;
}

function focusOf(c: FleetReplayController): FocusDebug {
  return (c as unknown as { focusDebug(): FocusDebug }).focusDebug();
}

test("focusTrack holds the WHOLE focused flight over the range, whatever the window read clips", async () => {
  const map = fakeMap({ lng: -119, lat: 42, zoom: 6, pitch: 0, bearing: 0 });
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let last: ReplayState | null = null;
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: (s) => { last = s; }, onPlayhead: () => {} });
  const from = T0, to = T0 + 8000;
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 60 });
  c.focusTrack("A2F5C1");
  step(16);
  // the fleet's own read goes first; the flight's whole-range read right after it
  assert.match(f.pending[0].url, /^\/api\/data\/aircraft\/window\?/);
  const tr = f.pending.find((p) => p.url.startsWith("/api/data/track/aircraft/"));
  assert.ok(tr, "the focused flight is read on its own");
  assert.equal(tr!.url, `/api/data/track/aircraft/a2f5c1?from=${from}&to=${to}&time=receive&max=2000`);
  // the window read does not hold the flight at all (worst case: capped to the busiest hexes)
  f.respond(f.pending[0], windowPayload({ from, to, hexes: 30 }));
  await flush();
  assert.equal(focusOf(c).inFleet, false, "not in the fleet before its own read lands");
  f.respond(tr!, { points: longFlight(from) });
  await flush();
  step(16, 3);
  let d = focusOf(c);
  assert.equal(d.id, "a2f5c1");
  assert.equal(d.inFleet, true);
  assert.equal(d.fixes, 379, "every archived fix of the flight");
  assert.equal(d.firstT, from);
  assert.equal(d.lastT, from + 7920);
  assert.ok(d.slot != null && d.slot >= 0 && d.hlA === d.slot, `highlighted slot ${d.slot}, hlA ${d.hlA}`);
  assert.equal(last!.focusFullRes, "ok");
  assert.equal(last!.focusTrackFixes, 379);
  // it took the camera flight once it arrived
  assert.equal(map.calls.easeTo.length, 1);
  // the camera moves on (the head at zoom 9): a new window read holds a clipped
  // 5-fix piece of the same hex — the whole flight stays
  map.pose.lng = -116; map.pose.lat = 37; map.pose.zoom = 9;
  step(16, 40);
  const w2 = f.pending.filter((p) => p.url.startsWith("/api/data/aircraft/window")).pop()!;
  assert.notEqual(w2, f.pending[0], "the moved camera re-read the window");
  const clipped = windowPayload({ from, to, hexes: 30 });
  clipped.hexes.push({ i: "a2f5c1", c: "N252QS", points: longFlight(from).slice(300, 305).map((p) => [p.t, p.la, p.lo, p.al] as [number, number, number, number | null]), raw_count: 5, truncated: false });
  f.respond(w2, clipped);
  await flush();
  step(16, 3);
  d = focusOf(c);
  assert.equal(d.fixes, 379, "a later window read never shortens the focused flight");
  assert.ok(d.slot != null && d.slot >= 0 && d.hlA === d.slot);
  // re-focusing the same flight over the same range does not read it again
  const n0 = f.pending.filter((p) => p.url.startsWith("/api/data/track/")).length;
  c.focusTrack("a2f5c1", { fly: false });
  step(16, 2);
  assert.equal(f.pending.filter((p) => p.url.startsWith("/api/data/track/")).length, n0);
  // clearing drops it: back to window data only
  c.clearFocus();
  step(16, 3);
  assert.equal(focusOf(c).id, null);
  const tracks = (c as unknown as { tracks: Array<{ id: string; n: number }> }).tracks;
  assert.equal(tracks.find((t) => t.id === "a2f5c1")?.n, 5, "only the window's own clipped piece is left");
  c.dispose();
});

test("focusTrack: the focused flight survives the feature cap; a range change re-reads it; an empty read keeps the window track", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let last: ReplayState | null = null;
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: (s) => { last = s; }, onPlayhead: () => {} });
  const from = T0, to = T0 + 3600;
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  step(16);
  // a full window: as many tracks as the layer may draw
  f.respond(f.pending[0], windowPayload({ from, to, hexes: 2000 }));
  await flush();
  c.focusTrack("abc123", { fly: false });
  step(16);
  const tr = f.pending.find((p) => p.url.startsWith("/api/data/track/aircraft/abc123"))!;
  f.respond(tr, { points: longFlight(from, 120, 3000) });
  await flush();
  step(16, 2);
  const tracks = () => (c as unknown as { tracks: Array<{ id: string }> }).tracks;
  assert.equal(tracks().length, 2000, "the cap holds");
  assert.equal(tracks()[0].id, "abc123", "the focused flight is first, never the one cut");
  // the same kind over a new range: read again for that range
  c.setQuery({ kind: "aircraft", fromSec: from + 600, toSec: to, stepSec: 300 });
  step(16);
  const tr2 = f.pending.filter((p) => p.url.startsWith("/api/data/track/aircraft/abc123")).pop()!;
  assert.match(tr2.url, new RegExp(`from=${from + 600}&to=${to}&`));
  assert.equal(c.getFocusedTrack(), "abc123", "a range change keeps the focus");
  // nothing archived in it: honest 'failed', no empty track drawn
  f.respond(tr2, { points: [] });
  await flush();
  assert.equal(last!.focusFullRes, "failed");
  assert.equal(last!.focusTrackFixes, 0);
  // a vessel replay never reads the AIRCRAFT track endpoint for an MMSI; since 2026-12-10 ("Replay
  // this voyage") it reads the ship's own vessel track instead (its own test below)
  c.setQuery({ kind: "vessels", fromSec: from, toSec: to, stepSec: 300 });
  c.focusTrack("366999001", { fly: false });
  step(16);
  assert.equal(f.pending.filter((p) => p.url.includes("/api/data/track/aircraft/366999001")).length, 0);
  assert.equal(f.pending.filter((p) => p.url === `/api/data/track/vessels/366999001?from=${from}&to=${to}`).length, 1);
  assert.equal(focusOf(c).load, "loading");
  c.dispose();
});

test("a close-approach focus after a track focus drops the flight's whole-range track", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: () => {}, onPlayhead: () => {} });
  const from = T0, to = T0 + 3600;
  c.setQuery({ kind: "aircraft", fromSec: from, toSec: to, stepSec: 300 });
  step(16);
  f.respond(f.pending[0], windowPayload({ from, to }));
  await flush();
  c.focusTrack("abc123", { fly: false });
  step(16);
  f.respond(f.pending.find((p) => p.url.startsWith("/api/data/track/aircraft/abc123"))!, { points: longFlight(from, 50, 3000) });
  await flush();
  const ids = () => (c as unknown as { tracks: Array<{ id: string }> }).tracks.map((t) => t.id);
  assert.ok(ids().includes("abc123"));
  c.focusApproach({ a: "h00000", b: "h00001", t: (T0 + 1500) * 1000, horizNm: 2.9, vertFt: 100, confidence: "high", basis: "x", lat: 40.1, lon: -99.8 });
  assert.ok(!ids().includes("abc123"), "not window data: gone with its focus");
  step(16, 3);
  assert.equal(f.pending.filter((p) => p.url.startsWith("/api/data/track/aircraft/abc123")).length, 1, "and never read again");
  c.dispose();
});

// ── "Replay this voyage" (2026-12-10): the focused SHIP, from our vessel archive only ─────────────────
/** a ship's archived voyage: open-water fixes every 10 min (the archive's cadence), with one 3 h coverage hole */
function voyage(from: number, n = 60, holeAfter = 30, holeSec = 3 * 3600) {
  const pts = [];
  let t = from;
  for (let k = 0; k < n; k++) {
    pts.push({ t, la: 29.5 + k * 0.01, lo: -94.6 + k * 0.012 });
    t += k === holeAfter - 1 ? holeSec : 600;
  }
  return pts;
}

test("focusTrack on a ship: its own vessel track over the range, the archive's cadence drawn whole, a coverage hole left a hole", async () => {
  const map = fakeMap({ lng: -94, lat: 29, zoom: 7, pitch: 0, bearing: 0 });
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let last: ReplayState | null = null;
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: (s) => { last = s; }, onPlayhead: () => {} });
  const from = T0, to = T0 + 14 * 3600;
  c.setQuery({ kind: "vessels", fromSec: from, toSec: to, stepSec: 300 });
  c.focusTrack("366999001");
  step(16);
  assert.match(f.pending[0].url, /^\/api\/data\/aircraft\/window\?.*kind=vessels/);
  const tr = f.pending.find((p) => p.url.startsWith("/api/data/track/"));
  assert.ok(tr, "the focused ship is read on its own");
  assert.equal(tr!.url, `/api/data/track/vessels/366999001?from=${from}&to=${to}`, "the vessel archive, never the aircraft track route");
  // the window read does not hold the ship
  f.respond(f.pending[0], { ...windowPayload({ from, to, hexes: 4 }), kind: "vessels" });
  await flush();
  assert.equal(focusOf(c).inFleet, false);
  const pts = voyage(from);
  // a point outside the range and a broken one are dropped, never drawn
  f.respond(tr!, { points: [...pts, { t: to + 600, la: 30, lo: -94 }, { t: from + 30, la: null, lo: -94 }] });
  await flush();
  step(16, 3);
  const d = focusOf(c);
  assert.equal(d.id, "366999001");
  assert.equal(d.inFleet, true);
  assert.equal(d.fixes, 60, "every archived position of the voyage, nothing added");
  assert.equal(d.firstT, from);
  assert.equal(d.lastT, pts[59].t);
  assert.ok(d.slot != null && d.slot >= 0 && d.hlA === d.slot, "highlighted");
  assert.equal(last!.focusFullRes, "ok");
  assert.equal(last!.focusTrackFixes, 60);
  assert.equal(last!.focusTrackCapped, false);
  assert.equal(last!.focusKey, "track:366999001");
  assert.equal(map.calls.easeTo.length, 1, "the camera flew to the ship");
  // the gap rule: 10-min open-water fixes are one line; the 3 h hole is the only gap
  const ship = (c as unknown as { tracks: FleetTrack[] }).tracks.find((x) => x.id === "366999001")!;
  const gapAt = Array.from(ship.gapBefore).flatMap((g, k) => (g ? [k] : []));
  assert.deepEqual(gapAt, [30], "one gap, at the coverage hole");
  assert.equal(focusOf(c).gaps, 1, "the diagnostics report the same one gap");
  // no invented position inside the hole: the ship is held at its last fix briefly, then not drawn
  const holeMid = (ship.t[29] + ship.t[30]) / 2;
  assert.equal(headAt(ship, holeMid), null, "nothing drawn where the archive holds nothing");
  const between = headAt(ship, from + 300);
  assert.ok(between && Math.abs(between.lat - 29.505) < 1e-6, "between two 10-min fixes the ship is on the line between them");
  c.dispose();
});

test("focusTrack on a ship: an empty read says so; a read at the server's cap is flagged", async () => {
  const map = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  let last: ReplayState | null = null;
  const c = new FleetReplayController({ map: map.asMap(), loop, fetchImpl: f.impl, tier: "full", onState: (s) => { last = s; }, onPlayhead: () => {} });
  const from = T0, to = T0 + 3 * 86400;
  c.setQuery({ kind: "vessels", fromSec: from, toSec: to, stepSec: 900 });
  c.focusTrack("366999002", { fly: false });
  step(16);
  f.respond(f.pending.find((p) => p.url.startsWith("/api/data/track/vessels/366999002"))!, { points: [] });
  await flush();
  assert.equal(last!.focusFullRes, "failed");
  assert.equal(last!.focusTrackFixes, 0);
  // another ship: 2000 fixes is the server's cap (it keeps the newest 2000) — the panel is told
  c.focusTrack("366999003", { fly: false });
  step(16);
  const many = Array.from({ length: 2000 }, (_, k) => ({ t: to - (2000 - k) * 120, la: 29 + k * 1e-4, lo: -94 }));
  f.respond(f.pending.find((p) => p.url.startsWith("/api/data/track/vessels/366999003"))!, { points: many });
  await flush();
  assert.equal(last!.focusFullRes, "ok");
  assert.equal(last!.focusTrackFixes, 2000);
  assert.equal(last!.focusTrackCapped, true);
  c.clearFocus();
  await flush();
  step(16, 2);
  assert.equal(last!.focusTrackCapped, false, "a cleared focus is no longer capped");
  assert.equal(last!.focusTrackFixes, null);
  c.dispose();
});
