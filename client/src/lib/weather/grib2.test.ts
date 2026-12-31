// The GRIB2 reader on small messages packed here. Run: npx tsx --test client/src/lib/weather/grib2.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { decodeGrib2 } from "./grib2.ts";
import { packMessage } from "../../../../scripts/gfsFixture.mjs";

const RUN = Date.UTC(2026, 11, 27, 12);
const small = (over: object = {}) => packMessage({ category: 2, parameter: 2, refTimeMs: RUN, R: -10, E: -2, at: (lon: number, lat: number) => lon / 10 - lat / 30, ni: 8, nj: 5, step: 45, ...over });

/** a complex-packed (5.2 / 5.3) message around the same header: groups of `lens`, each with its own reference and width */
function complex(values: number[], order: 0 | 1 | 2, lens: number[]): Uint8Array {
  const src = small(); // sections 1, 3 and 4 are reused as they are
  const x = values.slice();
  const first = values.slice(0, order);
  if (order === 1) for (let i = x.length - 1; i >= 1; i--) x[i] -= values[i - 1];
  if (order === 2) for (let i = x.length - 1; i >= 2; i--) x[i] -= 2 * values[i - 1] - values[i - 2];
  for (let i = 0; i < order; i++) x[i] = 0;
  const gMin = order ? Math.min(...x.slice(order)) : 0;
  for (let i = order; i < x.length; i++) x[i] -= gMin;
  const bits: number[] = [];
  const put = (v: number, n: number) => { for (let k = n - 1; k >= 0; k--) bits.push(Math.floor(v / 2 ** k) % 2); };
  const align = () => { while (bits.length % 8) bits.push(0); };
  const sm = (v: number) => (v < 0 ? 0x8000 + -v : v);
  for (const f of first) put(sm(f), 16);
  if (order) put(sm(gMin), 16);
  const groups: number[][] = [];
  let at = 0;
  for (const L of lens) { groups.push(x.slice(at, at + L)); at += L; }
  assert.equal(at, x.length);
  const refs = groups.map((g) => Math.min(...g)), widths = groups.map((g, i) => (Math.max(...g) - refs[i]).toString(2).replace(/^0$/, "").length);
  refs.forEach((r) => put(r, 12)); align();
  widths.forEach((w) => put(w, 4)); align();
  lens.forEach((l) => put(l - 1, 5)); align();
  groups.forEach((g, i) => g.forEach((v) => put(v - refs[i], widths[i]))); align();
  const data = Uint8Array.from({ length: bits.length / 8 }, (_, i) => parseInt(bits.slice(i * 8, i * 8 + 8).join(""), 2));
  const s5 = new Uint8Array(49), d5 = new DataView(s5.buffer);
  d5.setUint32(0, 49); s5[4] = 5; d5.setUint32(5, values.length); d5.setUint16(9, order ? 3 : 2); d5.setFloat32(11, 100); d5.setUint16(17, 1); s5[19] = 12;
  s5[21] = 1; d5.setUint32(31, lens.length); s5[35] = 0; s5[36] = 4; d5.setUint32(37, 1); s5[41] = 1; d5.setUint32(42, lens[lens.length - 1]); s5[46] = 5; s5[47] = order; s5[48] = 2;
  const s7 = new Uint8Array(5 + data.length); new DataView(s7.buffer).setUint32(0, s7.length); s7[4] = 7; s7.set(data, 5);
  const head = src.slice(0, 16 + 21 + 72 + 34);
  return Uint8Array.from([...head, ...s5, 0, 0, 0, 6, 6, 255, ...s7, 0x37, 0x37, 0x37, 0x37]);
}

test("simple packing: header, grid and values", () => {
  const f = decodeGrib2(small());
  assert.deepEqual([f.ni, f.nj, f.lat0, f.lon0, f.dLat, f.dLon, f.northFirst], [8, 5, 90, 0, 45, 45, true]);
  assert.deepEqual([f.discipline, f.category, f.parameter, f.refTimeMs], [0, 2, 2, RUN]);
  assert.ok(Math.abs(f.values[0] - -3) < 0.13); // 0°E 90°N
  assert.ok(Math.abs(f.values[4 * 8 + 7] - 34.5) < 0.13); // 315°E 90°S
});

const wave = Array.from({ length: 40 }, (_, i) => 300 + Math.round(120 * Math.sin(i / 5)) + (i % 7));
for (const order of [0, 1, 2] as const) {
  test(`complex packing${order ? `, differences of order ${order} (what GFS ships)` : ""}: every value comes back`, () => {
    const f = decodeGrib2(complex(wave, order, [9, 1, 14, 16]));
    // value = (100 + n) / 10
    wave.forEach((n, i) => assert.ok(Math.abs(f.values[i] - (100 + n) / 10) < 1e-4, `point ${i}: ${f.values[i]}`));
  });
}

test("anything it cannot read is refused, never guessed at", () => {
  assert.throws(() => decodeGrib2(new Uint8Array(40)), /not a GRIB/);
  assert.throws(() => decodeGrib2(new TextEncoder().encode("<Error>AccessDenied</Error>")), /not a GRIB/);
  assert.throws(() => decodeGrib2(small().slice(0, 170)), /cut short|no data/);
  const ed1 = small(); ed1[7] = 1;
  assert.throws(() => decodeGrib2(ed1), /edition 1/);
  const jpeg = small(); jpeg[16 + 21 + 72 + 34 + 10] = 40;
  assert.throws(() => decodeGrib2(jpeg), /5\.40/);
  const bitmap = small(); bitmap[16 + 21 + 72 + 34 + 21 + 5] = 0;
  assert.throws(() => decodeGrib2(bitmap), /bitmaps/);
});
