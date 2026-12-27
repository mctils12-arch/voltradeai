// Grid reads, colours, streaks and labels. Run: npx tsx --test client/src/lib/weather/field.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  CALM_KT, FLOW_SEGS, FLOW_STRIDE, FieldGrid, M_S_TO_KT, NI, NJ, TEMP_STOPS, WIND_STOPS, buildLut, flowTile, freezingLine,
  latToMercY, latticePoints, mercYToLat, renderTile, smoothGrid, speedGrid, streakPx, windFromDeg,
} from "./field.ts";
import { FieldEngine, readField } from "./fieldEngine.ts";
import { gfsAnswer, packMessage } from "../../../../scripts/gfsFixture.mjs";
import { GFS_HOSTS, fetchStep, gfsSteps } from "./gfs.ts";

const grid = (f: (lon: number, lat: number) => number) => {
  const v = new Float32Array(NI * NJ);
  for (let j = 0; j < NJ; j++) for (let i = 0; i < NI; i++) v[j * NI + i] = f(i * 0.25, 90 - j * 0.25);
  return new FieldGrid(v);
};
const flat = (c: number) => grid(() => c);

test("direction is where the wind comes FROM, clockwise from north, as a weather report gives it", () => {
  assert.equal(windFromDeg(0, -5), 0);     // air moving south: a north wind
  assert.equal(windFromDeg(-5, 0), 90);    // moving west: an east wind
  assert.equal(windFromDeg(0, 5), 180);
  assert.equal(windFromDeg(5, 0), 270);
  assert.ok(Math.abs(windFromDeg(5, 5) - 225) < 1e-9);
});

test("reads between points and across the date line and Greenwich", () => {
  const g = grid((lon) => Math.cos((lon * Math.PI) / 180));
  assert.ok(Math.abs(g.at(-0.125, 10) - 1) < 1e-4);
  assert.ok(Math.abs(g.at(180, 0) - -1) < 1e-6);
  assert.equal(g.at(-180, 0), g.at(180, 0));
  const lat = grid((_l, la) => la);
  assert.ok(Math.abs(lat.at(12.3, 41.1) - 41.1) < 1e-4);
  assert.equal(lat.at(0, 90), 90);
  assert.equal(lat.at(0, -90), -90);
  assert.throws(() => new FieldGrid(new Float32Array(10)), /wrong size/);
});

test("colours: calm air is clear, each ramp climbs, and the stops are what the legend shows", () => {
  const w = buildLut(WIND_STOPS), t = buildLut(TEMP_STOPS);
  assert.equal(w.rgba[3], 0, "0 kt is fully clear");
  for (const s of [WIND_STOPS, TEMP_STOPS]) for (let i = 1; i < s.length; i++) assert.ok(s[i][0] > s[i - 1][0]);
  for (let i = 1; i < WIND_STOPS.length; i++) assert.ok(WIND_STOPS[i][4] >= WIND_STOPS[i - 1][4], "stronger wind is never fainter");
  const last = TEMP_STOPS[TEMP_STOPS.length - 1];
  assert.deepEqual(Array.from(t.rgba.slice(-4, -1)), last.slice(1, 4));
});

test("a tile paints the value's colour, and values off the ramp stop at its ends", () => {
  const lut = buildLut(WIND_STOPS);
  const px = renderTile(flat(28 / M_S_TO_KT), 3, 2, 3, 8, lut, M_S_TO_KT);
  assert.ok(Math.abs(px[0] - 250) < 3 && Math.abs(px[1] - 204) < 3 && Math.abs(px[2] - 21) < 4);
  assert.deepEqual(Array.from(renderTile(flat(500), 0, 0, 0, 4, lut, M_S_TO_KT).slice(0, 3)), [233, 213, 255]);
});

test("the freezing line is drawn where the air is 0°C, and not on the whole-Earth view", () => {
  assert.equal(freezingLine(2), null);
  const t = grid((_l, lat) => 45 - lat), lut = buildLut(TEMP_STOPS), size = 256;
  const z = 4, y = Math.floor(latToMercY(45) * 16);
  const line = { grid: smoothGrid(t), contours: freezingLine(z)! };
  const a = renderTile(t, z, 4, y, size, lut, 1, line), b = renderTile(t, z, 4, y, size, lut, 1);
  const row = Math.round((latToMercY(45) * 16 - y) * size - 0.5);
  const sum = (px: Uint8ClampedArray, r: number) => px[(r * size + 9) * 4] + px[(r * size + 9) * 4 + 1] + px[(r * size + 9) * 4 + 2];
  assert.ok(sum(a, row) > sum(b, row) + 100, "white on the line");
  assert.equal(sum(a, (row + 60) % size), sum(b, (row + 60) % size), "nothing elsewhere");
});

test("streaks run the way the air goes, longer in stronger wind, and none in calm air", () => {
  const go = (u: number, v: number) => flowTile(flat(u), flat(v), 5, 8, 11, 6);
  const east = go(10, 0);
  assert.ok(east.count > 20);
  assert.equal(east.data.length, east.count * FLOW_SEGS * FLOW_STRIDE);
  for (let i = 0; i < east.data.length; i += FLOW_STRIDE) { assert.ok(east.data[i + 2] > east.data[i], "x grows eastward"); assert.ok(Math.abs(east.data[i + 3] - east.data[i + 1]) < 1e-6); }
  const north = go(0, 10);
  for (let i = 0; i < north.data.length; i += FLOW_STRIDE) assert.ok(north.data[i + 3] < north.data[i + 1], "mercator y shrinks northward");
  assert.equal(go(0.3, 0.3).count, 0);
  assert.ok(0.3 * Math.SQRT2 * M_S_TO_KT < CALM_KT);
  assert.ok(streakPx(40) > streakPx(10));
  assert.deepEqual(go(10, 3), go(10, 3), "the same tile is the same picture on every visit");
});

test("streaks keep off the numbers", () => {
  const clear = [{ perSide: 3, shift: 0.5, px: 38 }];
  const f = flowTile(flat(10), flat(2), 5, 8, 11, 11, clear);
  assert.ok(f.count > 5);
  for (let i = 0; i < f.data.length; i += FLOW_STRIDE) {
    const gx = f.data[i] * 3 - 0.5, gy = f.data[i + 1] * 3 - 0.5;
    assert.ok(Math.hypot(gx - Math.round(gx), gy - Math.round(gy)) * (512 / 3) >= 37.9);
  }
});

test("label points stay put on the world and never sit past 80° latitude", () => {
  const p = latticePoints({ z: 2, x0: 0, x1: 3, y0: 0, y1: 3, perSide: 3, shift: 0.5 });
  assert.ok(p.length > 100 && p.every(([lon, lat]) => Math.abs(lat) <= 80 && lon >= -180 && lon <= 180));
  assert.deepEqual(latticePoints({ z: 2, x0: 1, x1: 1, y0: 1, y1: 1, perSide: 2, shift: 0 })[0], [-90, mercYToLat(0.25)]);
});

test("the engine answers from what is loaded, and forgets what is dropped", () => {
  const e = new FieldEngine();
  assert.deepEqual(e.at(0, 0), { lon: 0, lat: 0, windMs: null, windFrom: null, tempC: null });
  assert.equal(e.tile("wind", 0, 0, 0, 8), null);
  assert.equal(e.flow(3, 1, 1, 4), null);
  e.setWind(flat(3), flat(4));
  e.setTemp(flat(-2));
  const p = e.at(-80.8, 35.2);
  assert.ok(Math.abs(p.windMs! - 5) < 1e-6 && Math.abs(p.windFrom! - 216.87) < 0.01 && p.tempC === -2);
  assert.ok(e.tile("temp", 5, 8, 11, 8));
  e.drop("wind");
  assert.equal(e.at(0, 0).windMs, null);
  assert.equal(e.at(0, 0).tempC, -2);
  assert.ok(Math.abs(speedGrid(flat(3), flat(4)).at(1, 1) - 5) < 1e-6);
});

test("a message is refused unless it is exactly the field and run asked for", () => {
  const step = gfsSteps(Date.UTC(2026, 11, 27, 21))[0];
  const make = (over: object) => packMessage({ category: 0, parameter: 0, refTimeMs: step.runMs, R: 230, E: -1, at: () => 273.15, ...over }).buffer as ArrayBuffer;
  assert.ok(Math.abs(readField("t2", make({}), step).at(5, 5) - 0) < 0.3, "kelvin becomes °C");
  assert.throws(() => readField("u10", make({}), step), /different field/);
  assert.throws(() => readField("t2", make({ refTimeMs: step.runMs - 21_600_000 }), step), /different model run/);
  assert.throws(() => readField("t2", make({ ni: 8, nj: 5, step: 45 }), step), /unexpected GFS grid/);
});

test("end to end on the harness fixture: index, byte range, decode, reading", async () => {
  const got = await fetchStep(["u10", "v10", "t2"], Date.UTC(2026, 11, 27, 21), async (u, init) => {
    const a = gfsAnswer(u, init?.headers?.Range)!;
    return new Response(a.body as BodyInit, { status: a.status });
  });
  assert.equal(got.host, GFS_HOSTS[0]);
  const e = new FieldEngine();
  e.setWind(readField("u10", got.bytes.u10, got.step), readField("v10", got.bytes.v10, got.step));
  e.setTemp(readField("t2", got.bytes.t2, got.step));
  const p = e.at(15, 45);
  assert.ok(Math.abs(p.windMs! - Math.hypot(16, 6)) < 0.3);
  assert.ok(p.windFrom! > 240 && p.windFrom! < 256, `${p.windFrom}`);
  assert.ok(Math.abs(p.tempC! - (303 - 0.011 * 2025 - 273.15)) < 0.4);
});
