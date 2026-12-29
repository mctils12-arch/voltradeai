import { test } from "node:test";
import assert from "node:assert/strict";
import { FrameLoop, type FrameHost } from "../../render/frameCore.ts";
import { liveLayers, verifyLayerContract, fitsBudget } from "../../render/layerContract.ts";
import * as layerModule from "./gnssCloudLayer.ts";
import { GnssCloudLayer, gnssCloudUrl, type GnssCloudState } from "./gnssCloudLayer.ts";
import { VOLUME_VERT_SRC as GC_VERT_SRC } from "../volume/volumeRenderer.ts";
import {
  asGnssCloudAnswer, buildSlabGeometry, cloudStatusLine, pickSlab, slabCard, slabsOf, subdivisionsFor, worstCaseBytes,
  GNSS_CLOUD_LAYER_ID, GNSS_CLOUD_LOD, GNSS_MIN_AIRCRAFT, SLAB_STRIDE, maxFeatures, vramBudget, type GnssCloudAnswer,
} from "./gnssCloudModel.ts";
import type { Map as MapLibreMap } from "maplibre-gl";

const T0 = 1_796_400_000;
const EDGES: Array<[number, number]> = [[0, 3048], [3048, 7620], [7620, 13700]];

function answer(over: Partial<GnssCloudAnswer> = {}): GnssCloudAnswer {
  return {
    kind: "raw", layer: "gnss_cloud", at: T0, span_sec: 900, from: T0 - 900, bbox: [-180, -90, 180, 90], zoom: 5, cell_deg: 0.5,
    // [south, west, band, fixes, fixes_nic0, aircraft, aircraft_nic0]
    cells: [[54.5, 20, 2, 40, 12, 10, 4], [54.5, 20, 0, 30, 0, 8, 0], [10, 10, 1, 2, 2, 2, 2]],
    cells_total: 3, capped: false, fixes: 72, fixes_without_altitude: 0, bands: ["low", "mid", "cruise"], band_edges_m: EDGES,
    newest_fix: T0 - 30, age_sec: 30, status: "ok", note: "", basis: "RAW counts", generated_at: "x",
    ...over,
  };
}

test("contract: Law IV caps and teardown declared; the worst case fits the budget", () => {
  assert.deepEqual(verifyLayerContract("gnssCloud", { maxFeatures: layerModule.maxFeatures, vramBudget: layerModule.vramBudget, dispose: () => {} }), []);
  assert.equal(maxFeatures, 3000, "the server's GNSS_CLOUD_MAX_SLABS");
  assert.ok(fitsBudget(worstCaseBytes(), vramBudget), `worst case ${worstCaseBytes()} B must fit ${vramBudget} MB`);
});

test("only a real banded answer is accepted", () => {
  assert.equal(asGnssCloudAnswer({}), null);
  assert.equal(asGnssCloudAnswer({ layer: "gnss", cells: [], at: 1, status: "ok" }), null, "the 2D replay answer is not a cloud");
  assert.ok(asGnssCloudAnswer(answer()));
});

test("slabs sit at their band's real height; too few aircraft is 'thin', never a clean green", () => {
  const s = slabsOf(answer());
  assert.equal(s.length, 3);
  const cruise = s[0], low = s[1], thin = s[2];
  assert.equal(cruise.cls, "high");
  assert.ok(cruise.floorM > 7620 && cruise.floorM < 8000 && cruise.ceilM < 13700 && cruise.ceilM > 13000);
  assert.equal(low.floorM, 0);
  assert.ok(low.ceilM < 3048 && low.ceilM > 2900);
  assert.equal(low.cls, "low");
  assert.ok(thin.aircraft < GNSS_MIN_AIRCRAFT);
  assert.equal(thin.cls, "thin", "2 of 2 aircraft at NIC 0 is still not enough data");
  // an unknown band index is dropped, not guessed
  assert.equal(slabsOf(answer({ cells: [[0, 0, 7, 1, 1, 5, 5]] })).length, 0);
});

test("geometry: built once per answer, subdivided on coarse cells, every index in range", () => {
  assert.equal(subdivisionsFor(2), 2);
  assert.equal(subdivisionsFor(0.5), 1);
  const g = buildSlabGeometry(slabsOf(answer()));
  const quads = 3 * (2 + 4);
  assert.equal(g.verts.length, quads * 4 * SLAB_STRIDE);
  assert.equal(g.indices.length, quads * 6);
  const nv = g.verts.length / SLAB_STRIDE;
  assert.ok(Array.from(g.indices).every((i) => i < nv));
  const alts = new Set<number>();
  for (let k = 0; k < nv; k++) alts.add(Math.round(g.verts[k * SLAB_STRIDE + 2]));
  assert.ok(alts.has(0) && [...alts].some((a) => a > 13000), "floors and ceilings are real metres");
  const coarse = buildSlabGeometry(slabsOf(answer({ cell_deg: 2, cells: [[50, 10, 0, 5, 0, 5, 0]] })));
  assert.equal(coarse.indices.length, (2 * 4 + 4 * 2) * 6);
});

test("pick: the top slab of a stack wins; a miss is -1", () => {
  const s = slabsOf(answer());
  // a flat top-down projection: x = lon, y = -lat, height ignored
  const project = (lon: number, lat: number) => ({ x: lon * 100, y: -lat * 100 });
  const k = pickSlab(s, project, 2025, -5475);
  assert.equal(s[k].band, 2, "cruise sits above low in the same cell");
  assert.equal(pickSlab(s, project, 9999, 9999), -1);
  assert.equal(pickSlab(s, () => null, 2025, -5475), -1, "a face behind the camera is never picked");
});

test("card: counts, share, band, window, thresholds and caveats", () => {
  const s = slabsOf(answer());
  const c = slabCard(s[0], answer({ note: "1 fixes carried no altitude and are in no band" }), T0 + 30);
  assert.match(c.title, /cruise band/);
  assert.match(c.body, /^GPS interference \(estimated from aircraft reports\)\. Newest report 60 s old/);
  assert.ok(c.stats.every((x) => x.value.length <= 8), "chip values fit the 390 px card");
  assert.equal(c.stats.find((x) => x.label === "NIC 0")!.value, "40%");
  assert.equal(c.stats.find((x) => x.label === "Aircraft")!.value, "4 of 10");
  assert.equal(c.stats.find((x) => x.label === "Age")!.value, "60 s");
  assert.match(c.facts.find((x) => x.label === "Window")!.value, /15 min/);
  assert.match(c.facts.find((x) => x.label === "Not enough data below")!.value, /3 aircraft/);
  assert.match(c.body, /equipment faults, spoofing/);
  assert.match(c.body, /a reported reading, not a forecast/);
  assert.match(c.body, /no altitude/);
  const thin = slabCard(s[2], answer(), T0);
  assert.equal(thin.stats[0].value, "too few");
  assert.match(thin.subtitle, /not enough data/);
});

test("status line states what is drawn and how old it is (Law V)", () => {
  assert.match(cloudStatusLine(answer(), T0 + 30, false), /^3 slabs, 1 red · newest report 60 s old$/);
  assert.match(cloudStatusLine(answer({ status: "missing", cells: [] }), T0, false), /recorded no aircraft/);
  assert.match(cloudStatusLine(null, T0, true), /reading/);
});

test("shader: projection through vtProject3D, far side culled", () => {
  const src = GC_VERT_SRC("// prelude", "#define GLOBE");
  assert.match(src, /vtProject3D\(a_pos\.xy, a_pos\.z\)/);
  assert.match(src, /v_cull = 1\.0/);
});

// ── the layer, with a fake map and a manual frame loop ───────────────────────
function fakeMap(onRepaint: () => void = () => {}) {
  const layers = new Set<string>();
  const pose = { lng: 20, lat: 55, zoom: 6, pitch: 0, bearing: 0 };
  const impl = {
    getCenter: () => ({ lng: pose.lng, lat: pose.lat }),
    getZoom: () => pose.zoom, getPitch: () => pose.pitch, getBearing: () => pose.bearing,
    getContainer: () => ({ clientWidth: 1000, clientHeight: 800 }),
    getLayer: (id: string) => (layers.has(id) ? { id } : undefined),
    removeLayer: (id: string) => { layers.delete(id); },
    triggerRepaint: onRepaint,
  };
  return { pose, layers, map: impl as unknown as MapLibreMap };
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

test("layer: one read once the camera settles, geometry swapped in RENDER, refreshed each minute, torn down cleanly", async () => {
  let repaints = 0;
  const fm = fakeMap(() => { repaints++; });
  fm.layers.add(GNSS_CLOUD_LAYER_ID);
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  const states: GnssCloudState[] = [];
  const layer = new GnssCloudLayer({ map: fm.map, onState: (s) => states.push(s), fetchImpl: f.impl, loop });
  step(16, 30);
  assert.equal(f.pending.length, 1);
  assert.match(f.pending[0].url, /^\/api\/data\/gnss_cloud\?bbox=.+&zoom=6\.00$/);
  f.respond(f.pending[0], answer());
  await flush();
  assert.equal(layer.getSlabs().length, 0, "an answer is only stored when it lands (Law I)");
  step(16);
  assert.equal(layer.getSlabs().length, 3);
  assert.ok(repaints > 0);
  step(16, 60);
  assert.equal(f.pending.length, 1, "same view inside the minute: no second read");
  step(1000, 61);
  assert.equal(f.pending.length, 2, "a new minute: one refresh");
  assert.equal(liveLayers().some((l) => l.id === GNSS_CLOUD_LAYER_ID), true);
  layer.dispose();
  layer.dispose(); // idempotent
  assert.equal(fm.layers.has(GNSS_CLOUD_LAYER_ID), false, "the custom layer is removed from the map");
  assert.equal(layer.getSlabs().length, 0);
  assert.equal(liveLayers().some((l) => l.id === GNSS_CLOUD_LAYER_ID), false, "teardown leaves the live registry");
  assert.ok(states.some((s) => s.data?.status === "ok"));
});

test("layer: a failed read clears the slabs instead of leaving an older answer up", async () => {
  const fm = fakeMap();
  const { loop, step } = manualLoop();
  const f = fakeFetch();
  const layer = new GnssCloudLayer({ map: fm.map, onState: () => {}, fetchImpl: f.impl, loop });
  step(16, 30);
  f.respond(f.pending[0], answer());
  await flush();
  step(16);
  assert.equal(layer.getSlabs().length, 3);
  step(1000, 61);
  f.respond(f.pending[1], { error: "boom" }, false);
  await flush();
  step(16);
  assert.equal(layer.getState().error, "boom");
  assert.equal(layer.getSlabs().length, 0);
  layer.dispose();
});

test("URL: the view wrapped into the server's bbox", () => {
  assert.equal(gnssCloudUrl({ w: -10, s: 40, e: 10, n: 50 }, 5.678),
    `/api/data/gnss_cloud?bbox=${encodeURIComponent("-10.0000,40.0000,10.0000,50.0000")}&zoom=5.68`);
});

test("the layer's LOD envelope is the registry's (one source, held equal)", async () => {
  const fs = await import("node:fs");
  const reg = JSON.parse(fs.readFileSync(new URL("../../../../datacore/layers.json", import.meta.url), "utf8"));
  const row = reg.layers.find((l: { id: string }) => l.id === "gnss_cloud");
  assert.deepEqual(row.lod, { ...GNSS_CLOUD_LOD });
  assert.equal(row.renderKind, "volume");
  assert.equal(row.kind, "raw", "a data-quality overlay, never a signal");
  assert.equal(row.name, "GPS interference (estimated from aircraft reports)");
});
