import test from "node:test";
import assert from "node:assert/strict";
import { copies, packBc7, packedBytes } from "./bc7.ts";

/** reads a mode 6 block back by the BC7 specification, written on its own from the packer: bit by bit, with the standard's weights */
const W = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
function read(b: Uint8Array, at: number): number[][] {
  let n = 0; const bits = (k: number) => { let v = 0; for (let i = 0; i < k; i++, n++) v |= ((b[at + (n >> 3)] >> (n & 7)) & 1) << i; return v; };
  assert.equal(bits(7), 64, "mode 6"); const e = [0, 1, 2, 3].map(() => [bits(7), bits(7)]), p = [bits(1), bits(1)], c = e.map(([a, z]) => [(a << 1) | p[0], (z << 1) | p[1]]);
  const out = Array.from({ length: 16 }, (_, i) => { const w = W[bits(i ? 4 : 3)]; return c.map(([a, z]) => ((64 - w) * a + w * z + 32) >> 6); }); assert.equal(n, 128); return out;
}
const pack = (f: (i: number) => number[]) => { const px = new Uint8Array(64); for (let i = 0; i < 16; i++) px.set([...f(i), 255], i * 4); const out = new Uint8Array(16); packBc7(px, 4, 4, out); return { px, back: read(out, 0) }; };
const worst = ({ px, back }: ReturnType<typeof pack>) => Math.max(...back.flatMap((c, i) => [0, 1, 2].map((k) => Math.abs(c[k] - px[i * 4 + k]))));

test("one flat colour comes back as it was, black and white too", () => {
  for (const c of [[0, 0, 0], [255, 255, 255], [120, 121, 122], [31, 200, 90]]) assert.ok(worst(pack(() => c)) <= 1, String(c));
});
test("a wall with a window edge, light first or dark first, keeps both colours", () => {
  for (const turn of [0, 1]) assert.ok(worst(pack((i) => (((i & 3) > 1 ? 1 : 0) === turn ? [222, 205, 180] : [28, 36, 48]))) <= 2);
  assert.ok(worst(pack((i) => [40 + i * 11, 30 + i * 10, 20 + i * 9])) <= 6); // sixteen steps between two colours
});
test("solid: no block lets the light through", () => {
  const { back } = pack((i) => [i * 16, 128, 255 - i * 16]); assert.ok(back.every((c) => c[3] >= 254));
});
test("blocks lie in rows from the top, each written once, and the smaller copies add up", () => {
  const w = 8, h = 8, px = new Uint8Array(w * h * 4).fill(255); for (let y = 0; y < 4; y++) for (let x = 4; x < 8; x++) px.set([200, 0, 0, 255], (y * w + x) * 4);
  const out = new Uint8Array(5 * 16).fill(7); packBc7(px, w, h, out, 16); assert.ok(out.subarray(0, 16).every((v) => v === 7)); // starts where it was told to
  assert.deepEqual([1, 2, 3, 4].map((b) => read(out, b * 16)[0][1] < 9), [false, true, false, false]);
  assert.deepEqual(copies(3840), [3840, 1920, 960, 480, 240, 120, 60]); assert.equal(packedBytes(64), 64 * 64 + 32 * 32 + 16 * 16 + 8 * 8 + 4 * 4);
  assert.throws(() => packBc7(px, 6, 4, out), /blocks of 4/);
});
