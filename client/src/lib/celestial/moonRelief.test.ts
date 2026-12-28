import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  RELIEF, RELIEF_LIST, RELIEF_PATCHES, inReliefPatch, packRows, reliefFromPixels, samplePatchM, smallerLevels, tileInRelief, toHalf, wantedRelief,
} from "./moonRelief.ts";
import { MOON_RADIUS_M } from "./moonGlobeMath.ts";

const DIR = resolve(dirname(fileURLToPath(import.meta.url)), "../../../..", "client/public/space/moon/relief");
const fromHalf = (h: number): number => {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  return s * (e === 0 ? m * 2 ** -24 : (1 + m / 1024) * 2 ** (e - 15));
};
/** an elevation picture as the bake writes it, from a height function in metres */
const pixels = (w: number, h: number, f: (x: number, y: number) => number): Uint8ClampedArray => {
  const px = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const q = Math.round(f(x, y) - RELIEF.BASE_M), i = (y * w + x) * 4;
    px[i] = q >> 8; px[i + 1] = q & 255; px[i + 3] = 255;
  }
  return px;
};
const spec = (w: number, h: number) => ({ w, h, stepM: 1, baseM: RELIEF.BASE_M, radiusM: MOON_RADIUS_M });

test("half floats keep every height on the Moon to a couple of metres", () => {
  for (const m of [0, 1, -1, 3.5, -9130, 10786, 250, -2047]) {
    const back = fromHalf(toHalf(m / MOON_RADIUS_M)) * MOON_RADIUS_M;
    assert.ok(Math.abs(back - m) <= Math.max(0.11, Math.abs(m) / 2048), `${m} came back as ${back}`);
  }
  assert.equal(fromHalf(toHalf(0.99999)), 1, "rounding up carries into the exponent");
});

test("the picture becomes heights, and every smaller level down to one pixel is there and averaged", () => {
  const r = reliefFromPixels(pixels(8, 4, (x, y) => x * 100 - y * 40), spec(8, 4));
  assert.equal(r.grid[3 * 8 + 5], 500 - 120);
  assert.deepEqual(r.levels.map((l) => [l.w, l.h]), [[8, 4], [4, 2], [2, 1], [1, 1]]);
  for (const l of r.levels) assert.equal(l.d.length, l.w * l.h);
  const top = fromHalf(r.levels[3].d[0]) * MOON_RADIUS_M;
  assert.ok(Math.abs(top - 290) < 1.5, `mean height ${top}`);
  assert.equal(r.slope, null);
});

test("slopes point the right way: east is up when the ground climbs east, and a plane has one slope to its edges", () => {
  const n = 16, spanDeg = 0.176, mPerPx = ((spanDeg / n) * Math.PI) / 180 * MOON_RADIUS_M;
  const r = reliefFromPixels(pixels(n, n, (x, y) => (x * 0.25 - y * 0.09) * mPerPx), { ...spec(n, n), slopeFrom: { latTop: spanDeg / 2, spanDeg } });
  const dec = (b: number): number => { const s = (b / 255 - 0.5) * 2; return s * Math.abs(s); };
  for (const i of [0, 7 * n + 7, n * n - 1]) {
    assert.ok(Math.abs(dec(r.slope!.data[i * 2]) - 0.25) < 0.02, `east ${dec(r.slope!.data[i * 2])}`);
    assert.ok(Math.abs(dec(r.slope!.data[i * 2 + 1]) + 0.09) < 0.02, `south ${dec(r.slope!.data[i * 2 + 1])}`);
  }
});

test("smaller levels are averages, channel by channel, down to one pixel, in odd shapes too", () => {
  const m = smallerLevels(new Uint8Array([0, 100, 20, 104, 40, 108, 60, 112]), 4, 1);       // 4 x 1, two channels
  assert.deepEqual(m.map((x) => Array.from(x)), [[10, 102, 50, 110], [30, 106]]);
  assert.deepEqual(smallerLevels(new Uint8Array(8 * 4 * 4).fill(77), 8, 4).map((x) => [x.length / 4, x[0]]), [[8, 77], [2, 77], [1, 77]]);
});

test("a stacked grey picture becomes two channels, whatever strips it arrives in", () => {
  const w = 3, H = 8, px = new Uint8Array(w * H * 4);
  for (let i = 0; i < w * H; i++) px[i * 4] = i;
  for (const rows of [8, 3]) {
    const rg = new Uint8Array(w * 4 * 2), r = new Uint8Array(w * H);
    for (let y = 0; y < H; y += rows) {
      const strip = px.subarray(y * w * 4, Math.min(H, y + rows) * w * 4);
      packRows(strip, w, y, H, "rg-stacked", rg);
      packRows(strip, w, y, H, "r", r);
    }
    for (let i = 0; i < w * 4; i++) assert.deepEqual([rg[i * 2], rg[i * 2 + 1]], [i, i + w * 4], `${rows} rows, pixel ${i}`);
    assert.deepEqual(Array.from(r), Array.from({ length: w * H }, (_, i) => i));
  }
});

test("a drawn tile is wholly in a patch or not in it, also across the 180 degree line", () => {
  const p = RELIEF_LIST[RELIEF_PATCHES.findIndex(([x]) => x === 63)];    // Von Karman: starts at 174.4 east, ends past 180
  assert.ok(tileInRelief(p, { level: 5, x: 63, y: 23 }) && tileInRelief(p, { level: 5, x: 0, y: 24 }));
  assert.ok(!tileInRelief(p, { level: 5, x: 1, y: 23 }) && !tileInRelief(p, { level: 5, x: 62, y: 23 }));
  assert.ok(!tileInRelief(p, { level: 4, x: 31, y: 11 }), "a coarser tile reaches beyond it");
  assert.ok(tileInRelief(p, { level: 9, x: 5, y: 380 }));
  const at = inReliefPatch(p, -179, -45)!;
  assert.ok(at && Math.abs(at.x - (181 - p.lonMin) / RELIEF.SPAN_DEG) < 1e-9);
  // the shader's map (0..1 around the Moon) lands on the same spot
  for (const q of RELIEF_LIST) for (const d of [1, 10]) {
    const lon = q.lonMin + d, lat = q.latMax - 2, u = ((lon + 180) / 360) % 1, v = (90 - lat) / 180, w = inReliefPatch(q, lon, lat)!;
    const x = u * q.sx + q.ox + 8, wrapped = x - q.sx * Math.floor(x / q.sx) - 8;   // fineUv in moonGlobe.ts
    assert.ok(Math.abs(wrapped - w.x) < 1e-9 && Math.abs(v * q.sy + q.oy - w.y) < 1e-9, q.id);
  }
});

test("nothing is asked for from far out; near a site its own patch comes first", () => {
  assert.equal(wantedRelief(3.6, 26, 9000, 4).length, 0);
  assert.equal(wantedRelief(3.6, 26, 40, 4)[0].id, "32_10");
  assert.ok(wantedRelief(-11.4, -43.3, 300, 2).length <= 2);
  assert.equal(wantedRelief(80, 40, 20, 4).length, 0, "no patch near Mare Humboldtianum");
});

test("patch heights are read between pixels and clamp at the edge", () => {
  const g = new Int16Array([0, 10, 20, 30]);
  assert.equal(samplePatchM(g, 0.5, 0.5, 2), 15);
  assert.equal(samplePatchM(g, 0, 0, 2), 0);
  assert.equal(samplePatchM(g, 1, 1, 2), 30);
});

test("every patch in the list is in the repo, nothing else is, and each is small", () => {
  assert.ok(existsSync(DIR));
  assert.deepEqual(readdirSync(DIR).sort(), RELIEF_LIST.map((p) => `${p.id}.webp`).sort());
  let total = 0;
  for (const p of RELIEF_LIST) {
    const f = resolve(DIR, `${p.id}.webp`), b = readFileSync(f), v = b.readUInt32LE(21);
    assert.equal(b.toString("latin1", 12, 16), "VP8L", "lossless: a height is two bytes that must not change");
    assert.deepEqual([(v & 0x3fff) + 1, ((v >> 14) & 0x3fff) + 1], [RELIEF.PX, RELIEF.PX]);
    total += statSync(f).size;
  }
  assert.ok(total < 15e6, `${total} bytes`);
});
