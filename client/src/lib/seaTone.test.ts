// seaTone.test.ts — one water, one blue; what is not the painted sea stays.
// Run: npx tsx --test client/src/lib/seaTone.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { ownScale, reach, SEA_GLSL, SEA_LAST, seaTone, setSea, shownScale, type Rgb } from "./seaTone.ts";

/** Esri's sea at the same places, by level (median of thousands of pixels, 2026-12-29), deep to shallow. */
const WATER: Record<string, Record<number, Rgb>> = {
  "deep Atlantic": { 6: [1, 48, 68], 7: [1, 38, 57], 8: [2, 33, 50], 9: [11, 30, 44] },
  "slope": { 6: [22, 74, 89], 7: [16, 59, 74], 8: [15, 46, 61], 9: [14, 36, 50], 10: [11.9, 30, 44] },
  "shelf, 33.55 N": { 6: [45.9, 115.5, 127.5], 7: [32, 88, 101], 8: [26.7, 65.7, 80.7], 9: [21.9, 44.9, 58.9], 10: [14, 36, 49] },
  "Aegean": { 6: [46, 114, 127], 7: [32, 88, 101], 8: [26, 63, 79] },
  "Sea of Japan": { 6: [34, 94, 109], 7: [25, 74, 89], 8: [21, 55, 70] },
};
const gap = (a: Rgb, b: Rgb) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));

test("the same water has the same blue up to level 9, and small steps after that", () => {
  for (const [place, at] of Object.entries(WATER)) {
    const shown = Object.entries(at).map(([z, c]) => [Number(z), seaTone(c, Number(z))] as const);
    for (let i = 1; i < shown.length; i++) {
      const [z, c] = shown[i], [, before] = shown[i - 1];
      assert.ok(gap(c, before) <= (z <= 9 ? 6 : 10), `${place}: level ${z} ${c.map(Math.round)} beside ${before.map(Math.round)}`);
    }
  }
  assert.ok(gap(WATER["shelf, 33.55 N"][6], WATER["shelf, 33.55 N"][7]) > 25, "the line the owner saw");
});

test("the last step, to the dark water level 12 starts with, is a small one as well", () => {
  assert.ok(gap(shownScale(SEA_LAST).shallow, [9.1, 37.4, 49.3]) <= 11 && gap(shownScale(SEA_LAST).deep, [9, 25, 38]) <= 7);
  const c: Rgb = [9.1, 37.4, 49.3];
  assert.equal(seaTone(c, SEA_LAST + 1), c, "from there on the photo is as it comes");
});

test("lakes, bays, reefs, land, ice and coasts keep their colour", () => {
  const keeps: [string, number, Rgb][] = [
    ["Lake Michigan", 6, [18, 32, 43]], ["Lake Michigan", 7, [10, 27, 35]], ["Lake Superior", 6, [16, 22, 34]], ["Lake Superior", 7, [0, 18, 28]],
    ["Lake Ontario", 6, [2, 23, 40]], ["Bahama bank", 6, [32, 140, 178]], ["Bahama bank", 8, [30, 120, 160]], ["farmland", 7, [69, 77, 38]],
    ["forest", 6, [26, 52, 14]], ["Greenland", 3, [250, 250, 252]], ["muddy water", 8, [112, 104, 66]], ["green coast", 9, [22, 70, 52]],
  ];
  for (const [name, z, c] of keeps) assert.deepEqual([...seaTone(c, z)].map(Math.round), [...c], `${name}, level ${z}`);
  assert.ok(gap(seaTone([10, 23, 32], 9), [10, 23, 32]) < 1, "Lake Michigan close to the scale of level 9");
});

test("grain and relief are added to, never stretched", () => {
  for (const z of [6, 7, 8, 9, 10, 11]) {
    const o = ownScale(z), mid = o.deep.map((v, i) => (v + o.shallow[i]) / 2) as unknown as Rgb;
    const lit = mid.map((v) => v + 2) as unknown as Rgb;
    const a = seaTone(mid, z, mid, mid), b = seaTone(lit, z, mid, mid);
    for (let i = 0; i < 3; i++) assert.ok(Math.abs(b[i] - a[i] - 2) < 1e-9, `level ${z}`);
  }
});

test("the shader gets the same numbers", () => {
  const got: Record<string, number[]> = {};
  const gl = { uniform3f: (l: unknown, ...v: number[]) => { got[l as string] = v; }, uniform2f: (l: unknown, ...v: number[]) => { got[l as string] = v; }, getUniformLocation: () => null };
  const at = { seaDeep: "d", seaSpan: "s", seaDeepBy: "db", seaShallowBy: "sb", seaReach: "r" } as unknown as Parameters<typeof setSea>[1];
  for (const z of [0, 7, 9, 11]) {
    setSea(gl as unknown as Parameters<typeof setSea>[0], at, z);
    // the GLSL above, with these uniforms, at both ends of the scale
    for (const [t, end] of [[0, "deep"], [1, "shallow"]] as const) {
      const by = t ? got.sb : got.db;
      for (let i = 0; i < 3; i++) assert.ok(Math.abs((got.d[i] + t * got.s[i] + by[i]) * 255 - shownScale(z)[end][i]) < 1e-9);
    }
    assert.deepEqual(got.r.map((v) => Math.round(v * 2550) / 10), reach(z).map((v) => Math.round(v * 10) / 10));
  }
  for (const n of Object.keys(at)) assert.match(SEA_GLSL, new RegExp(`\\b${n}\\b`));
});

test("every picture of Esri's sea on the map goes through it: the photo, the copy under it and the poles", () => {
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /installPhotoTone\(tm, matcher\(\)\);/);
  assert.match(page, /tonePinned\(map, "imagery-pin", matcher\);/);
  assert.match(page, /cap\.setImage\(pole, bmp, mapPreset !== "daily"\);/);
});
