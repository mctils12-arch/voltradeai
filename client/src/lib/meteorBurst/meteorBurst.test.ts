import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import { liveLayers, verifyLayerContract, fitsBudget } from "../../render/layerContract.ts";
import * as layerModule from "./meteorBurstLayer.ts";
import { MeteorBurstLayer } from "./meteorBurstLayer.ts";
import { VOLUME_STRIDE } from "../volume/volumeRenderer.ts";
import { meteorSeverity } from "../meteors.ts";
import {
  buildBurstGeometry, burstRadiusM, burstsOf, burstStatusNote, pickBurst, worstCaseBytes,
  BURST_MAX_R_M, BURST_MIN_R_M, BURST_STRIDE, METEOR_BAND_CEIL_M, METEOR_BAND_FLOOR_M,
  METEOR_BURST_LAYER_ID, METEOR_HEIGHT_NOTE, PICK_RADIUS_PX, maxFeatures, vramBudget, type Burst,
} from "./meteorBurstModel.ts";
import type { Map as MapLibreMap } from "maplibre-gl";

// the shape /api/data/meteors serves (server/meteors.ts MeteorEvent)
const EV_ALT = { t: 1758931200, date: "2026-09-27 03:12:00", la: 41.2, lo: -95.9, e: 8.4, imp: 8.4, alt: 34.1, vel: 18.6, hdg: 245 };
const EV_NOALT = { t: 1758585600, date: "2026-09-23 10:00:00", la: -12.4, lo: 132.1, e: 1.2, imp: 1.2, alt: null, vel: null, hdg: null };
const payload = (events: unknown[]) => ({ kind: "raw", count: events.length, events });

test("contract: Law IV caps and teardown declared; the worst case fits the budget", () => {
  assert.deepEqual(verifyLayerContract("meteorBurst", { maxFeatures: layerModule.maxFeatures, vramBudget: layerModule.vramBudget, dispose: () => {} }), []);
  assert.ok(fitsBudget(worstCaseBytes(), vramBudget), `worst case ${worstCaseBytes()} B must fit ${vramBudget} MB`);
  assert.equal(BURST_STRIDE, VOLUME_STRIDE, "the shared volume renderer's vertex layout");
});

test("bursts: only a PUBLISHED altitude is placed; an event without one is counted, never given a height", () => {
  const r = burstsOf(payload([EV_ALT, EV_NOALT, { la: 1 }, null, "x"]));
  assert.equal(r.bursts.length, 1);
  assert.equal(r.unplaced, 1);
  assert.equal(r.total, 2, "rows without a position are not events");
  assert.equal(r.bursts[0].altM, 34_100, "km to metres, nothing else");
  assert.equal(r.capped, false);
  assert.deepEqual(burstsOf({}), { bursts: [], unplaced: 0, total: 0, capped: false });
  assert.deepEqual(burstsOf(null).bursts, []);
  assert.equal(burstsOf(payload([{ ...EV_ALT, alt: 0 }])).unplaced, 1, "a zero altitude is not a published burst height");
});

test("bursts: above the cap the smallest blasts go first and the cap is reported", () => {
  const evs = [];
  for (let i = 0; i < maxFeatures + 20; i++) evs.push({ ...EV_ALT, t: i, imp: i < 20 ? 0.01 : 2 });
  const r = burstsOf(payload(evs));
  assert.equal(r.bursts.length, maxFeatures);
  assert.equal(r.capped, true);
  assert.ok(r.bursts.every((b) => b.imp === 2));
});

test("geometry: the drop line runs from the ground to the published altitude; the burst is centred on it", () => {
  const b = burstsOf(payload([EV_ALT])).bursts;
  const g = buildBurstGeometry(b);
  assert.equal(g.verts.length % BURST_STRIDE, 0);
  assert.equal(g.verts.length / BURST_STRIDE, 14);
  assert.equal(g.indices.length, 36);
  const alts: number[] = [];
  for (let i = 2; i < g.verts.length; i += BURST_STRIDE) alts.push(g.verts[i]);
  const line = alts.slice(0, 8), burst = alts.slice(8);
  assert.deepEqual([...new Set(line)].sort((a, b) => a - b), [0, 34_100], "the line touches the ground and the burst height, nothing between");
  const r = burstRadiusM(EV_ALT.imp);
  assert.deepEqual([...new Set(burst)].sort((a, b) => a - b), [34_100 - r, 34_100, 34_100 + r].map(Math.fround), "float32 storage, nothing else");
  for (let i = 0; i < g.verts.length; i += BURST_STRIDE) {
    assert.ok(g.verts[i] >= 0 && g.verts[i] <= 1 && g.verts[i + 1] >= 0 && g.verts[i + 1] <= 1, "mercator 0..1");
  }
  for (const ix of g.indices) assert.ok(ix < g.verts.length / BURST_STRIDE, "no index past the vertices");
  // the line fades toward the ground
  assert.ok(g.verts[6] < g.verts[2 * BURST_STRIDE + 6]);
  assert.equal(buildBurstGeometry([]).indices.length, 0);
});

test("geometry: the published heights all sit inside the registry band", () => {
  for (const alt of [14, 34.1, 90.5]) {
    const g = buildBurstGeometry(burstsOf(payload([{ ...EV_ALT, alt, imp: 0 }])).bursts);
    const centre = g.verts[8 * BURST_STRIDE + 2];
    assert.ok(centre >= METEOR_BAND_FLOOR_M && centre <= METEOR_BAND_CEIL_M, `${alt} km`);
  }
});

test("colour: the surface symbol's severity ramp, so one legend reads both heights", () => {
  const g = buildBurstGeometry(burstsOf(payload([EV_ALT])).bursts);
  const hex = meteorSeverity(EV_ALT.imp).color;
  const n = parseInt(hex.slice(1), 16);
  assert.ok(Math.abs(g.verts[3] - ((n >> 16) & 255) / 255) < 1e-6);
  assert.ok(Math.abs(g.verts[4] - ((n >> 8) & 255) / 255) < 1e-6);
  assert.ok(Math.abs(g.verts[5] - (n & 255) / 255) < 1e-6);
});

test("radius: log-scaled by blast energy and bounded", () => {
  assert.equal(burstRadiusM(0), BURST_MIN_R_M);
  assert.ok(burstRadiusM(1) > burstRadiusM(0.1));
  assert.equal(burstRadiusM(1e6), BURST_MAX_R_M);
});

test("pick: the burst nearest the tap within the radius; the larger blast wins a tie", () => {
  const bursts: Burst[] = [
    { t: 1, date: "", la: 10, lo: 10, altM: 30_000, imp: 0.2, e: 1, vel: null, hdg: null },
    { t: 2, date: "", la: 10, lo: 10, altM: 30_000, imp: 3, e: 1, vel: null, hdg: null },
    { t: 3, date: "", la: 20, lo: 20, altM: 30_000, imp: 9, e: 1, vel: null, hdg: null },
  ];
  const project = (lon: number, lat: number) => ({ x: lon * 10, y: lat * 10 });
  assert.equal(pickBurst(bursts, project, 101, 99), 1);
  assert.equal(pickBurst(bursts, project, 100 + PICK_RADIUS_PX + 1, 100), -1);
  assert.equal(pickBurst(bursts, project, 199, 200), 2);
  assert.equal(pickBurst(bursts, () => null, 100, 100), -1, "behind the camera is never picked");
});

test("status note: says how many blasts are placed and how many have no published altitude", () => {
  assert.equal(burstStatusNote(1, 1), "1 at published burst altitude · 1 altitude not published (ground only)");
  assert.equal(burstStatusNote(3, 0), "3 at published burst altitude");
  assert.match(METEOR_HEIGHT_NOTE, /measured/);
});

test("the registry row is the one source: the band is held equal and says where the blast is drawn", async () => {
  const fs = await import("node:fs");
  const reg = JSON.parse(fs.readFileSync(new URL("../../../../datacore/layers.json", import.meta.url), "utf8"));
  const row = reg.layers.find((l: { id: string }) => l.id === "meteors");
  assert.equal(row.band.id, "upper_atmosphere");
  assert.equal(row.band.floorM, METEOR_BAND_FLOOR_M);
  assert.equal(row.band.ceilM, METEOR_BAND_CEIL_M);
  assert.equal(row.band.basis, "measured");
  assert.doesNotMatch(row.band.note, /ground track for now/, "the note no longer says the blasts sit on the ground");
  assert.match(row.band.note, /drawn at/);
  assert.equal(row.kind, "raw");
});

// ── the layer, with a fake map and a manual frame loop ───────────────────────
function fakeMap(onRepaint: () => void = () => {}) {
  const layers = new Set<string>();
  const impl = {
    getCenter: () => ({ lng: -95, lat: 41 }),
    getZoom: () => 4, getPitch: () => 50, getBearing: () => 0,
    getContainer: () => ({ clientWidth: 1000, clientHeight: 800 }),
    getLayer: (id: string) => (layers.has(id) ? { id } : undefined),
    removeLayer: (id: string) => { layers.delete(id); },
    triggerRepaint: onRepaint,
  };
  return { layers, map: impl as unknown as MapLibreMap };
}
function manualLoop() {
  let clock = 1000;
  const host: FrameHost = { now: () => clock, scheduler: { request: () => 0, cancel: () => {} }, visibility: { isHidden: () => false, subscribe: () => () => {} } };
  const loop = new FrameLoop(() => host);
  return { loop, step: (ms: number, n = 1) => { for (let i = 0; i < n; i++) { clock += ms; loop.tick(clock); } } };
}

test("layer: a payload is only stored; RENDER builds the bursts and fades in; torn down cleanly", () => {
  let repaints = 0;
  const fm = fakeMap(() => { repaints++; });
  fm.layers.add(METEOR_BURST_LAYER_ID);
  const { loop, step } = manualLoop();
  const layer = new MeteorBurstLayer({ map: fm.map, loop });
  layer.setPayload(payload([EV_ALT, EV_NOALT]));
  assert.equal(layer.getBursts().length, 0, "stored, not drawn, until the frame loop runs (Law I)");
  step(16);
  assert.equal(layer.getBursts().length, 1);
  assert.equal(layer.getUnplaced(), 1);
  assert.ok(repaints > 0);
  step(16, 60);
  assert.ok(layer.getAlpha() > 0.95, "faded in by a lerp, not an assignment");
  assert.equal(layer.pickAt(10, 10), null, "no pick before the first drawn frame");
  assert.equal(layer.burstScreenPoint(0), null);
  assert.equal(liveLayers().some((l) => l.id === METEOR_BURST_LAYER_ID), true);
  layer.setPayload({});
  step(16);
  assert.equal(layer.getBursts().length, 0, "an empty payload clears the bursts, never leaves the old ones up");
  layer.dispose();
  layer.dispose();
  assert.equal(fm.layers.has(METEOR_BURST_LAYER_ID), false);
  assert.equal(liveLayers().some((l) => l.id === METEOR_BURST_LAYER_ID), false, "teardown leaves the live registry");
  layer.setPayload(payload([EV_ALT]));
  step(16);
  assert.equal(layer.getBursts().length, 0, "a disposed layer ignores late payloads");
});
