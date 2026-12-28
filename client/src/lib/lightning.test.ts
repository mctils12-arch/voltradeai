import { test } from "node:test";
import assert from "node:assert/strict";
import {
  lightningFeatures, fovFeatures, agePaint, lightningLayerDefs, addLightningLayers, removeLightningLayers, startAgeFade,
  lightningDetail, lightningStatusNote, nominalCloudKm, dispose, maxFeatures, vramBudget, FADE_EVERY_MS, AGE_BANDS,
  LIGHTNING_LAYER_ID, LIGHTNING_FOV_LAYER_ID, type LightningResponse, type FlashRow,
} from "./lightning.ts";
import { verifyLayerContract } from "../render/layerContract.ts";

const NOW = Date.parse("2026-12-16T09:00:00Z");
const row = (agoS: number, over: Partial<{ lat: number; lon: number; sat: number; area: number | null; qf: number | null }> = {}): FlashRow =>
  [NOW - agoS * 1000, over.lat ?? 30, over.lon ?? -90, 120.5, over.area === undefined ? 449.7 : over.area, over.qf === undefined ? 0 : over.qf, over.sat ?? 19];
const resp = (rows: FlashRow[], over: Partial<LightningResponse> = {}): LightningResponse => ({
  kind: "raw", window_s: 900, poll_ms: 60_000, count: rows.length, total: rows.length, flashes: rows,
  nominal_altitude: { equator: 14, pole: 6 },
  sats: [
    { code: 19, slot: "GOES-East", sub_lon: -75.2, fov: [-139.4, -57.6, -11, 57.6], last_file_end: NOW - 28_000, file_latency_s: 2, newest_age_s: 28, files_read: 7, files_failed: 0, last_error: null },
    { code: 18, slot: "GOES-West", sub_lon: -137, fov: [-201.2, -57.6, -72.8, 57.6], last_file_end: NOW - 28_000, file_latency_s: 1, newest_age_s: 28, files_read: 7, files_failed: 0, last_error: null },
  ],
  ...over,
});

test("Law IV contract: positive maxFeatures, vramBudget, and a dispose()", () => {
  assert.deepEqual(verifyLayerContract("lightning", { maxFeatures, vramBudget, dispose }), []);
});

test("features carry index and time in seconds; the coverage outline is each satellite's published FOV box", () => {
  type PtF = { geometry: { coordinates: number[] }; properties: { t: number } };
  const f = lightningFeatures(resp([row(10)])) as { features: PtF[] };
  assert.deepEqual(f.features[0].geometry.coordinates, [-90, 30]);
  assert.equal(f.features[0].properties.t, (NOW - 10_000) / 1000);
  const fov = fovFeatures(resp([])) as { features: Array<{ geometry: { coordinates: number[][] } }> };
  assert.equal(fov.features.length, 2);
  const c = fov.features[0].geometry.coordinates;
  assert.deepEqual(c[0], [-139.4, -57.6]);
  assert.deepEqual(c[c.length - 1], [-139.4, -57.6], "closed");
  assert.ok(c.length > 100, "densified so it follows lat/lon lines on the globe");
});

test("age paint: newest brightest, colour steps at the legend's band edges", () => {
  const p = agePaint(NOW / 1000);
  assert.equal(p.color[0], "step");
  assert.deepEqual(p.color.slice(2), [AGE_BANDS[2].color, NOW / 1000 - 300, AGE_BANDS[1].color, NOW / 1000 - 60, AGE_BANDS[0].color]);
  assert.equal(p.opacity[p.opacity.length - 1], 1);
  const defs = lightningLayerDefs(NOW / 1000);
  assert.deepEqual(defs.map((d) => d.id), [LIGHTNING_FOV_LAYER_ID, LIGHTNING_LAYER_ID]);
  assert.equal((defs[1] as { layout: Record<string, unknown> }).layout["icon-image"], "vt-lightning");
});

function fakeMap() {
  const layers: string[] = [];
  type Src = Record<string, unknown> & { data?: { features: unknown[] }; setData: (x: unknown) => void };
  const sources = new Map<string, Src>();
  const paints: Array<[string, string]> = [];
  return {
    layers, sources, paints,
    getSource: (id: string) => sources.get(id),
    addSource: (id: string, s: unknown) => { sources.set(id, { ...(s as Record<string, unknown>), setData: (x: unknown) => { sources.get(id)!.data = x as { features: unknown[] }; } }); },
    removeSource: (id: string) => { sources.delete(id); },
    getLayer: (id: string) => layers.includes(id) ? { id } : undefined,
    addLayer: (def: unknown) => { layers.push(String((def as { id: string }).id)); },
    removeLayer: (id: string) => { layers.splice(layers.indexOf(id), 1); },
    setPaintProperty: (l: string, p: string) => { paints.push([l, p]); },
  };
}

test("fade runs on the shared frame loop every FADE_EVERY_MS (Law I), stops on dispose; teardown removes everything", () => {
  const m = fakeMap();
  addLightningLayers(m, resp([row(5)]), NOW);
  addLightningLayers(m, resp([row(5), row(70)]), NOW);
  assert.equal(m.layers.length, 2, "refresh uses setData, no duplicate layers");
  assert.equal(m.sources.get("lightning")!.data!.features.length, 2);
  let cb = null as ((dt: number, now: number) => void) | null;
  let offCalls = 0;
  const register = (fn: (dt: number, now: number) => void) => { cb = fn; return () => { offCalls++; cb = null; }; };
  let clock = NOW;
  startAgeFade(m, register, () => clock);
  for (let f = 0; f < 60 * 60; f++) { clock += 1000 / 60; cb!(16, clock); } // one minute of frames
  const rewrites = m.paints.filter(([, p]) => p === "icon-opacity").length;
  const want = 60_000 / FADE_EVERY_MS;
  assert.ok(rewrites <= want + 1 && rewrites >= want - 1, `~${want} rewrites a minute, got ${rewrites}`);
  dispose();
  assert.equal(offCalls, 1);
  assert.equal(m.layers.length, 0);
  assert.equal(m.sources.size, 0);
  assert.equal(removeLightningLayers(m), true);
});

test("the fade is gentle on the map: a step is invisible, and flashes of one minute share a draw", () => {
  const o = agePaint(NOW / 1000).opacity as unknown[];
  const at = (stop: number) => o[o.indexOf(stop) + 1] as number;
  const perSecond = (at(NOW / 1000 - 20) - at(NOW / 1000 - 300)) / 280;
  assert.ok(perSecond * (FADE_EVERY_MS / 1000) < 0.02, "opacity change per rewrite");
  assert.ok(FADE_EVERY_MS >= 5_000, "each rewrite rebuilds every lightning tile");
  const sym = lightningLayerDefs(NOW / 1000).find((d) => d.id === LIGHTNING_LAYER_ID) as { layout: Record<string, unknown> };
  assert.deepEqual(sym.layout["symbol-sort-key"], ["round", ["/", ["get", "t"], 60]], "15 minutes of flashes = 16 keys, not one per flash");
});

test("nominal cloud height follows the GLM lightning ellipsoid and is labelled nominal, not measured", () => {
  assert.equal(nominalCloudKm(0), 14);
  const c = lightningDetail(0, resp([row(30, { lat: 0 })]), NOW, "metric")!;
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f["Nominal cloud height"], "14000 m: GLM's assumed lightning height here (14000 m at the equator to 6000 m at the poles); not measured");
  assert.deepEqual(c.stats[2], { label: "Cloud ht m", value: "14,000" });
  const imp = lightningDetail(0, resp([row(30, { lat: 0 })]), NOW, "imperial")!;
  assert.deepEqual(imp.stats[2], { label: "Cloud ht ft", value: "45,932" });
  assert.deepEqual(imp.stats[1], { label: "Area mi²", value: "174" });
});

test("card: time, satellite, area via units, quality decode, latency stated; missing values say so", () => {
  const c = lightningDetail(0, resp([row(30)]), NOW, "imperial", { mode: "zulu" })!;
  assert.equal(c.subtitle, "GOES-19 (GOES-East) · 30 s ago");
  const f = Object.fromEntries(c.facts.map((x) => [x.label, x.value]));
  assert.equal(f["Time (first light)"], "2026-12-16 08:59:30Z (30 s ago)");
  assert.equal(f["Area lit"], "174 mi²");
  assert.equal(f["Quality flag"], "good");
  assert.match(f["Latency"], /2 s after its 20 s window closed; we read new files every 60 s/);
  assert.match(c.body, /appear twice/);
  const m = lightningDetail(0, resp([row(30, { area: null, qf: null, sat: 18 })]), NOW, "metric")!;
  const g = Object.fromEntries(m.facts.map((x) => [x.label, x.value]));
  assert.equal(g["Area lit"], "not published");
  assert.equal(g["Seen by"], "GOES-18 (GOES-West)");
  assert.equal(lightningDetail(9, resp([row(1)]), NOW), null);
});

test("status line: per-satellite counts, data age, latency, coverage; decoder failure is loud", () => {
  const s = lightningStatusNote(resp([row(5), row(6, { sat: 18 }), row(7)]));
  assert.match(s, /^last 15 min of GLM flashes: GOES-East 2 \(newest file 28 s old\), GOES-West 1/);
  assert.match(s, /latency ~20 s/);
  assert.match(s, /outside them is unobserved, not clear/);
  const bad = lightningStatusNote(resp([], { decoder_error: "glm decoder: No module named 'h5py'", capped: true, count: 1, count_before_cap: 5 }));
  assert.match(bad, /DECODER DOWN: glm decoder/);
  assert.match(bad, /showing the newest 1 of 5 in view/);
});
