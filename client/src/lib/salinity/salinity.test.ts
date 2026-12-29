// npx tsx --test client/src/lib/salinity/salinity.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { SAL_NX, SAL_NY, SAT_NX, SAT_NY, type SalinityField } from "../../../../shared/salinityField.ts";
import { MASK_H, MASK_W, pointAt, sampleField, salColor, salinityCard, salinityNote, salinityTile, salPlace, salTicks, SAL_STOPS } from "./salinity.ts";
import { SalinityLayer, SALINITY_LAYER, salinityOpacity, type SalinityStatus, type WorkerLike } from "./salinityLayer.ts";
import type { SalinityAnswer, SalinityAsk } from "./salinityWorker.ts";

const header = { satelliteDate: "2026-12-15", modelRun: "2026-12-27T18:00:00.000Z", modelValid: "2026-12-28T00:00:00.000Z", modelDepthM: 5, bakedAt: "2026-12-28T02:00:00.000Z" };
// salinity rises from 34 at the south pole to 36 at the north; the west half is land
const field: SalinityField = { header, satPct: new Uint8Array(SAT_NX * SAT_NY).fill(80), values: Float32Array.from({ length: SAL_NX * SAL_NY }, (_, i) => 36 - (2 * Math.floor(i / SAL_NX)) / (SAL_NY - 1)) };
const mask = Uint8Array.from({ length: MASK_W * MASK_H }, (_, i) => (i % MASK_W < MASK_W / 2 ? 0 : 255));

test("values blend between cells, across the date line, and a gap stays a gap", () => {
  assert.ok(Math.abs(sampleField(field.values, 20, 0) - 35) < 0.01);
  assert.ok(Math.abs(sampleField(field.values, 179.99, 45) - sampleField(field.values, -179.99, 45)) < 1e-6);
  assert.ok(Number.isNaN(sampleField(new Float32Array(SAL_NX * SAL_NY).fill(NaN), 0, 0)));
});

test("a tap gives the value on water, nothing on land, in any copy of the world", () => {
  assert.equal(pointAt(field, mask, -20, 0), null);
  const p = pointAt(field, mask, 380, 0)!;
  assert.deepEqual([p.lon, p.value.toFixed(1), p.satPct], [20, "35.0", 80]);
});

test("a tile paints sea in the legend's own colours and leaves land clear; a land tile is empty", () => {
  const px = salinityTile(field, mask, 0, 0, 0, 64)!, at = (x: number, y: number) => [...px.slice((y * 64 + x) * 4, (y * 64 + x) * 4 + 4)];
  assert.equal(at(5, 32)[3], 0);
  assert.equal(at(50, 32)[3], 255);
  salColor(35).forEach((c, i) => assert.ok(Math.abs(at(50, 32)[i] - c) <= 3));
  assert.equal(salinityTile(field, mask, 1, 0, 0, 16), null);
});

test("the scale: lighter with every step, ends clamped, a tick at every stop", () => {
  const light = SAL_STOPS.map(([, r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b);
  for (let i = 1; i < light.length; i++) assert.ok(light[i] > light[i - 1] + 8, `stop ${i}`);
  assert.deepEqual([salPlace(5), salPlace(30), salPlace(39), salPlace(41)], [0, 0, 1, 1]);
  assert.deepEqual(salTicks().map((t) => t.label), ["30 or less", "32", "33", "34", "35", "36", "37", "39+"]);
});

test("the card and the note say it is an estimate, whose, and from when", () => {
  const sat = salinityCard({ lon: 20, lat: -3, value: 35.04, satPct: 98 }, header), mod = salinityCard({ lon: 5, lat: 60, value: 7.5, satPct: 0 }, header);
  assert.equal(sat.title, "Salinity 35.0 g/kg");
  assert.equal(sat.peek, "Satellite estimate, 8-day average of Dec 15");
  assert.equal(mod.peek, "Computer model estimate for Dec 28");
  assert.equal(mod.subtitle, "Barely salty. NOAA model estimate.");
  assert.match(sat.body, /not a reading taken here/);
  assert.match(salinityNote(header), /^Estimates, not readings: NASA satellite average of Dec 15, NOAA ocean model for Dec 28\./);
  assert.match(salinityNote({ ...header, satelliteDate: null }), /the model alone/);
});

test("the layer: added once under the symbols, put back after a style rebuild, follows its slider, leaves nothing behind", async () => {
  const layers: Array<{ id: string; type: string; paint?: Record<string, unknown> }> = [{ id: "land", type: "raster" }, { id: "road", type: "line" }], sources = new Map<string, unknown>(), on = new Map<string, () => void>();
  const map = {
    on: (t: string, f: () => void) => on.set(t, f), off: (t: string) => on.delete(t), getStyle: () => ({ layers }),
    getSource: (i: string) => sources.get(i), addSource: (i: string, s: unknown) => sources.set(i, s), removeSource: (i: string) => sources.delete(i),
    getLayer: (i: string) => layers.find((l) => l.id === i), addLayer: (l: { id: string; type: string }, before?: string) => { const k = layers.findIndex((q) => q.id === before); layers.splice(k < 0 ? layers.length : k, 0, l); },
    removeLayer: (i: string) => layers.splice(layers.findIndex((l) => l.id === i), 1),
    setPaintProperty: (i: string, p: string, v: unknown) => { layers.find((l) => l.id === i)!.paint![p] = v; },
  };
  const protocols = new Set<string>(), seen: SalinityStatus[] = []; let ended = false, stopped = false;
  const worker: WorkerLike = { onmessage: null, onerror: null, terminate: () => { ended = true; }, postMessage(m: SalinityAsk) {
    const a: SalinityAnswer = { id: m.id, ok: true, ...(m.type === "load" ? { header } : m.type === "point" ? { point: pointAt(field, mask, m.lon, m.lat) } : { image: null }) };
    queueMicrotask(() => worker.onmessage?.({ data: a } as MessageEvent<SalinityAnswer>));
  } };
  const l = new SalinityLayer({ map: map as never, maplibre: { addProtocol: (n) => { protocols.add(n); }, removeProtocol: (n) => { protocols.delete(n); } }, makeWorker: () => worker, urls: { field: "f", mask: "m" }, onStatus: (s) => seen.push(s), poll: () => () => { stopped = true; } }, 85);
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(seen.map((s) => s.kind), ["loading", "ok"]);
  assert.deepEqual(layers.map((q) => q.id), ["land", SALINITY_LAYER, "road"]);
  layers.splice(1, 1); sources.clear(); on.get("styledata")!();
  assert.equal(layers[1].id, SALINITY_LAYER);
  l.setOpacity(40);
  assert.deepEqual(layers[1].paint!["raster-opacity"], salinityOpacity(40));
  assert.equal((await l.at(20, 0))!.point.value.toFixed(1), "35.0");
  assert.equal(await l.at(-20, 0), null);
  l.dispose();
  assert.deepEqual([layers.length, sources.size, on.size, protocols.size, ended, stopped], [2, 0, 0, 0, true, true]);
});
