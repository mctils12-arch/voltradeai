import test from "node:test";
import assert from "node:assert/strict";
import { gunzipSync } from "node:zlib";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { kitAt } from "./kits.ts";
import { STYLE_ROOF } from "./meshTile.ts";
import { buildAnyMesh, buildSolidMesh } from "./solidTile.ts";

const ab = (b: Buffer): ArrayBuffer => new Uint8Array(b).buffer;
type Face = { kind: number; rings: number[][][] };
/** the documented layout, written here a second time so that the reader is checked against the words, not against itself */
function pack(buildings: Array<{ ground: number; look?: number[]; faces: Face[] }>): ArrayBuffer {
  const split = (a: number[]) => Buffer.from([...a.map((x) => x & 255), ...a.map((x) => (x >> 8) & 255)]);
  const faces = buildings.flatMap((b) => b.faces), rings = faces.flatMap((f) => f.rings), code: number[] = [], pts: number[][] = [];
  for (const b of buildings) { const seen = new Map<string, number>(); for (const p of b.faces.flatMap((f) => f.rings.flat())) { const k = p.join(); let i = seen.get(k); if (i === undefined) { i = seen.size; code.push(0); seen.set(k, i); pts.push(p.map((x) => Math.round(x * 32))); } else code.push(seen.size - i); } }
  const head = Buffer.alloc(36); head.write("VTM1", 0, "latin1"); head.writeUInt16LE(2, 4); head.writeUInt16LE(32, 6); head.writeDoubleLE(1 / 24_500_000, 8);
  [buildings.length, faces.length, rings.length, code.length, pts.length].forEach((x, i) => head.writeUInt32LE(x, 16 + i * 4));
  const look = buildings.map((b) => b.look ?? [120, 80, 60, 64, 80, 90, 100, 0, 9]), step = (k: number) => split(pts.map((p, i) => (i ? p[k] - pts[i - 1][k] : p[k])));
  return ab(Buffer.concat([head, Buffer.alloc(8), split(buildings.map((b) => b.ground * 10)), split(buildings.map((b) => b.faces.length)), Buffer.from(Array.from({ length: 9 }, (_, k) => look.map((l) => l[k])).flat()),
    Buffer.from(faces.map((f) => f.kind)), split(faces.map((f) => f.rings.length)), split(rings.map((r) => r.length)), split(code), step(0), step(1), step(2)]));
}
/** a gabled house 8 x 10 m, eaves 6 m, ridge 10 m along y, closed with a floor so its volume can be checked */
const gable = (x = 0, y = 0): Face[] => {
  const p = (a: number, b: number, c: number) => [x + a, y + b, c];
  return [
    { kind: 0, rings: [[p(0, 0, 0), p(8, 0, 0), p(8, 0, 6), p(4, 0, 10), p(0, 0, 6)]] }, { kind: 0, rings: [[p(8, 10, 0), p(0, 10, 0), p(0, 10, 6), p(4, 10, 10), p(8, 10, 6)]] },
    { kind: 0, rings: [[p(8, 0, 0), p(8, 10, 0), p(8, 10, 6), p(8, 0, 6)]] }, { kind: 0, rings: [[p(0, 10, 0), p(0, 0, 0), p(0, 0, 6), p(0, 10, 6)]] },
    { kind: 128, rings: [[p(8, 0, 6), p(8, 10, 6), p(4, 10, 10), p(4, 0, 10)]] }, { kind: 128, rings: [[p(0, 10, 6), p(0, 0, 6), p(4, 0, 10), p(4, 10, 10)]] },
    { kind: 64, rings: [[p(0, 0, 0), p(0, 10, 0), p(8, 10, 0), p(8, 0, 0)]] },
  ];
};
function volume(m: ReturnType<typeof buildSolidMesh>): number {
  let v = 0; const p = (i: number) => [m.position[i * 3], m.position[i * 3 + 1], m.position[i * 3 + 2]];
  for (let i = 0; i < m.index.length; i += 3) { const [a, b, c] = [p(m.index[i]), p(m.index[i + 1]), p(m.index[i + 2])]; v += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6; }
  return v;
}

test("solid tile: a gabled house keeps its shape, every face points outward", () => {
  const m = buildSolidMesh(pack([{ ground: 1.5, faces: gable() }, { ground: -2, faces: gable(-100.5, 40) }]));
  assert.equal(m.parts, 2);
  assert.ok(Math.abs(volume(m) - 2 * (8 * 10 * 6 + 8 * 4 / 2 * 10)) < 0.01, `volume ${volume(m)}`);
  assert.equal(m.top, 11.5);
  assert.equal(m.radius, 100.5);
  assert.ok(Math.abs(m.ground[0] - 1.5) < 1e-6 && Math.abs(m.ground[m.ground.length - 1] + 2) < 1e-6);
  for (let i = 0; i < m.index.length; i += 3) { // the stored normal agrees with the way each triangle turns
    const [a, b, c] = [0, 1, 2].map((k) => m.index[i + k]), d = (p: number, q: number, k: number) => m.position[p * 3 + k] - m.position[q * 3 + k];
    const n = [d(b, a, 1) * d(c, a, 2) - d(b, a, 2) * d(c, a, 1), d(b, a, 2) * d(c, a, 0) - d(b, a, 0) * d(c, a, 2), d(b, a, 0) * d(c, a, 1) - d(b, a, 1) * d(c, a, 0)];
    assert.ok(n[0] * m.normal[a * 4] + n[1] * m.normal[a * 4 + 1] + n[2] * m.normal[a * 4 + 2] > 0);
  }
});

test("solid tile: roofs take the photo, walls get windows, undersides and windowless buildings do not", () => {
  const m = buildSolidMesh(pack([{ ground: 0, faces: gable() }])), roof = 4 * 5 - 2, half = 0.5 / 2 ** 15 * 24_500_000; // 18 wall corners come first
  assert.equal(m.glass[0 * 4 + 3] & STYLE_ROOF, 0);
  assert.equal(m.glass[roof * 4 + 3] & STYLE_ROOF, STYLE_ROOF);
  assert.ok(Math.abs(m.uv[roof * 2] - (8 + half) / (2 * half)) < 1e-6);
  assert.deepEqual([m.uv[0], m.uv[2]].map(Math.round), [0, 3], "8 m of front holds three windows a floor");
  assert.equal(m.uv[(roof + 8) * 2], -1, "no windows in an underside");
  const shed = buildSolidMesh(pack([{ ground: 0, look: [120, 80, 60, 0, 80, 90, 100, 0, 9], faces: gable() }]));
  assert.ok([0, 5, 10].every((i) => shed.uv[i * 2] === -1));
});

test("solid tile: a landmark's own wall type, and no roof-edge band on its windowless pieces", () => {
  const steel = kitAt("ribs"), m = buildSolidMesh(pack([{ ground: 0, look: [90, 95, 100, 0, steel + 1, 4, 1, 8, 9], faces: gable() }]));
  assert.equal(m.glass[0], steel);
  assert.equal(m.glass[3] & 8, 0, "the file's own flag does not reach the renderer");
  assert.ok(m.high[0] > 250);
});

test("solid tile: a wall with an opening", () => {
  const face: Face = { kind: 0, rings: [[[0, 0, 0], [10, 0, 0], [10, 0, 5], [0, 0, 5]], [[4, 0, 1], [4, 0, 3], [6, 0, 3], [6, 0, 1]]] }, m = buildSolidMesh(pack([{ ground: 0, faces: [face] }]));
  let area = 0; for (let i = 0; i < m.index.length; i += 3) { const [a, b, c] = [0, 1, 2].map((k) => m.index[i + k] * 3), P = m.position; area += ((P[b] - P[a]) * (P[c + 2] - P[a + 2]) - (P[c] - P[a]) * (P[b + 2] - P[a + 2])) / 2; }
  assert.ok(Math.abs(area - 46) < 1e-3, `area ${area}`);
});

test("solid tile: cut, foreign or damaged files are refused", () => {
  const good = pack([{ ground: 0, faces: gable() }]), bad = new Uint8Array(good.slice(0));
  assert.throws(() => buildSolidMesh(good.slice(0, -1)), /cut short/);
  assert.throws(() => buildSolidMesh(new ArrayBuffer(8)), /not a solid/);
  assert.throws(() => buildAnyMesh(new ArrayBuffer(40)), /not a building tile/);
  bad[44 + 4 + 9 + 7 * 3 + 7 * 2] = 200; // the first corner now points before the first point
  assert.throws(() => buildSolidMesh(bad.buffer), /damaged/);
  assert.equal(buildAnyMesh(good).parts, 1);
});

test("solid tile: what the Python writer packs, this reads", (t) => {
  const dir = fileURLToPath(new URL("../../../../scripts/city3d/", import.meta.url));
  const py = `
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import solid_tile as s
x = np.array([[0,0,0],[256,0,0],[256,0,192],[0,0,192],[0,0,192],[256,0,192],[256,320,192],[0,320,192],[640,0,-96],[960,0,-96],[640,320,-96]])
cb = np.array([0]*8+[1]*3); pts, pb, local = s.number_points(cb, x)
b = s.pack(1/24.5e6, 32, np.full((33,33), 1.2), np.array([1.2,-3.4]), np.array([2,1]), np.full((2,9), 90), np.array([0,128,128]), np.array([1,1,1]), np.array([4,4,3]), local, cb, pts)
sys.stdout.buffer.write(b)`;
  let out: Buffer;
  try { out = execFileSync("python3", ["-c", py, dir], { stdio: ["ignore", "pipe", "pipe"] }); } catch (e) { t.skip(`python3 with numpy is not here: ${String(e).slice(0, 80)}`); return; }
  const m = buildSolidMesh(ab(gunzipSync(out)));
  assert.equal(m.parts, 2);
  assert.deepEqual([...m.position.slice(0, 12)], [0, 0, 0, 8, 0, 0, 8, 0, 6, 0, 0, 6]);
  assert.deepEqual([...m.position.slice(24, 33)], [20, 0, -3, 30, 0, -3, 20, 10, -3]);
  assert.ok(Math.abs(m.ground[10] + 3.4) < 1e-6);
  assert.equal(m.index.length / 3, 2 + 2 + 1);
});
