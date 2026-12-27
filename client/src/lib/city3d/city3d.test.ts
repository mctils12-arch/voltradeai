import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { originAt, invert, mul, splitCamera } from "./camera.ts";
import { CITY_LAYER_ID, CityLayer, maxFeatures, vramBudget } from "./cityLayer.ts";
import { buildMesh, STYLE_ROOF } from "./meshTile.ts";
import { Governor } from "./quality.ts";
import { growTrees, parseTrees } from "./treeTile.ts";
import { MIN_ZOOM, STEPS, tileInView, wanted, type GridIndex, type TileFile } from "./worldGrid.ts";
import { verifyLayerContract } from "../../render/layerContract.ts";

const dir = new URL("../../../public/city3d/", import.meta.url);
const ab = (b: Buffer): ArrayBuffer => new Uint8Array(b).buffer;

/** a 2 x 2 ground grid and the given parts, as scripts/city3d/build.py packs them */
function tileOf(parts: Array<{ z0: number; z1: number; zr?: number; rings: number[][][]; style?: number }>): ArrayBuffer {
  const n = parts.length, rings = parts.flatMap((p) => p.rings), pts = rings.flat(), head = Buffer.alloc(28);
  head.write("VTB2", 0, "latin1"); head.writeUInt16LE(2, 4); head.writeDoubleLE(1 / 32_700_000, 8); head.writeUInt32LE(n, 16); head.writeUInt32LE(rings.length, 20); head.writeUInt32LE(pts.length, 24);
  const i16 = (a: number[]) => Buffer.from(Int16Array.from(a).buffer), by: number[] = [];
  const cols = parts.map((p) => [200, 100, 50, 128, 90, 100, 110, p.style ?? 0, 7, p.rings.length]);
  for (let k = 0; k < 10; k++) for (const c of cols) by.push(c[k]);
  return ab(Buffer.concat([head, i16([0, 0, 0, 0]), i16(parts.map((p) => p.z0 * 10)), i16(parts.map((p) => p.z1 * 10)), i16(parts.map((p) => (p.zr ?? 0) * 10)), i16(parts.map(() => 2000)),
    Buffer.from(by), Buffer.from(Uint16Array.from(rings.map((r) => r.length)).buffer), i16(pts.map((p) => p[0] * 32)), i16(pts.map((p) => p[1] * 32))]));
}
/** signed volume of the closed shape: right only when every face points outward (the floor is left open) */
function volume(m: ReturnType<typeof buildMesh>, z0: number): number {
  let v = 0; const p = (i: number) => [m.position[i * 3], m.position[i * 3 + 1], m.position[i * 3 + 2] - z0];
  for (let i = 0; i < m.index.length; i += 3) { const [a, b, c] = [p(m.index[i]), p(m.index[i + 1]), p(m.index[i + 2])]; v += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6; }
  return v;
}
const SQ = [[0, 0], [20, 0], [20, 10], [0, 10]];

test("a flat building with a courtyard: outward faces, right volume, roof and wall marked apart", () => {
  const m = buildMesh(tileOf([{ z0: -3, z1: 12, rings: [SQ, [[5, 3], [5, 7], [9, 7], [9, 3]]] }]));
  assert.equal(m.parts, 1);
  assert.ok(Math.abs(volume(m, -3) - (200 - 16) * 15) < 1, `volume ${volume(m, -3)}`);
  const roof = [...m.glass].filter((_, i) => i % 4 === 3 && m.glass[i] & STYLE_ROOF).length;
  assert.equal(roof, 8);
  assert.equal(m.ground[0], 200);
});

test("a pitched roof stands on the eaves, closed, along the outline's first side", () => {
  const m = buildMesh(tileOf([{ z0: 0, z1: 3, zr: 6, rings: [SQ] }]));
  assert.ok(Math.abs(volume(m, 0) - (200 * 3 + (10 * 3) / 2 * 20)) < 1, `volume ${volume(m, 0)}`);
  assert.equal(Math.max(...m.position.filter((_, i) => i % 3 === 2)), 6);
});

test("a broken tile is refused, never half drawn", () => {
  const good = tileOf([{ z0: 0, z1: 3, rings: [SQ] }]);
  assert.throws(() => buildMesh(good.slice(0, good.byteLength - 2)), /cut short/);
  assert.throws(() => buildMesh(new ArrayBuffer(64)), /not a building tile/);
  assert.throws(() => parseTrees(new ArrayBuffer(64)), /not a tree tile/);
});

test("trees: one leaf a measured cell (two under a tall crown), on the ground times the exaggeration, the same every time", () => {
  const n = 2, cells = 4, u = 1 / 2 ** 15 / 200, b = Buffer.alloc(16 + 8 + 16); // a 200 m tile, ground 100 m west to 200 m east
  b.write("VTT1", 0, "latin1"); b.writeUInt16LE(n, 4); b.writeUInt16LE(cells, 6); b.writeDoubleLE(u, 8);
  [1000, 2000, 1000, 2000].forEach((g, i) => b.writeInt16LE(g, 16 + i * 2)); b[24] = 20; b[24 + 15] = 60; // 4 m and 12 m
  const t = parseTrees(ab(b)), s = Buffer.from(growTrees(t, 2)), z = (i: number) => s.readIntLE(16 + i * 9 + 6, 3) / 8, x = (i: number) => s.readIntLE(16 + i * 9, 3) / 8;
  assert.equal(s.readUInt32LE(8), 3); assert.equal(s.length, 16 + 3 * 19);
  assert.ok(Math.abs(z(0) - (2 * 112.5 + 4 - 0.8)) < 0.3 && x(0) < -50, `${z(0)} ${x(0)}`);
  assert.ok(Math.abs(z(1) - (2 * 187.5 + 12 - 0.8)) < 0.3 && z(2) < z(1) - 1 && x(1) > 50);
  assert.deepEqual(growTrees(t, 2), growTrees(t, 2));
});

const f = (n: string): TileFile => [n, 1, 1];
const grid: GridIndex = { base: "/", tiles: {} };
const home = originAt(-80.8431, 35.2271), TX = Math.floor(home.x * 2 ** 15), TY = Math.floor(home.y * 2 ** 15);
for (let x = -9; x <= 9; x++) for (let y = -9; y <= 9; y++) grid.tiles[`${TX + x}/${TY + y}`] = { b: f("b"), t: f("t") };

test("what is asked for: nearest first, inside the step's limits, nothing when zoomed out", () => {
  const v = { ...home, zoom: 16 };
  for (const q of STEPS) {
    const w = wanted(grid, v, q);
    assert.ok(w.length > 0 && w.length <= q.tiles && w.every((t, i) => t.dist <= q.radiusM && (!i || t.dist >= w[i - 1].dist)));
    assert.ok(w.every((t) => !t.trees || t.dist < q.treeM));
  }
  assert.deepEqual(wanted(grid, { ...v, zoom: MIN_ZOOM - 0.1 }, STEPS[4]), []);
  assert.deepEqual(wanted({ base: "/", tiles: {} }, v, STEPS[4]), []);
});

test("nothing off the screen is asked for", () => {
  // straight down over the middle tile, seeing about a tile and a half each way
  const w = 2 ** 15, s = w / 1.5, m = [s, 0, 0, 0, 0, -s, 0, 0, 0, 0, 0, 0, -home.x * s, home.y * s, 0, 1];
  assert.ok(tileInView(m, TX, TY, home.unitsPerM));
  assert.ok(!tileInView(m, TX + 6, TY, home.unitsPerM) && !tileInView(m, TX, TY - 6, home.unitsPerM));
  const list = wanted(grid, { ...home, zoom: 16, mercToClip: m }, STEPS[3]);
  assert.ok(list.length >= 9 && list.every((t) => Math.abs(t.x - TX) <= 3 && Math.abs(t.y - TY) <= 3), `${list.length}`);
});

test("the governor follows measured frames: down when slow, up when there is room, never on a pause", () => {
  const g = new Governor({ phone: true }); assert.equal(g.step, 1);
  let now = 0; const run = (ms: number, n: number) => { for (let i = 0; i < n; i++) { now += ms; g.frame(ms, now); } };
  run(5000, 60); assert.equal(g.step, 1, "a hidden tab is not a slow frame");
  run(45, 24); assert.equal(g.step, 0);
  run(45, 240); assert.equal(g.step, 0, "never below the lightest");
  run(12, 24); assert.equal(g.step, 0, "it holds a while after a drop");
  now += 30_000; run(12, 2000); assert.equal(g.step, 3, "a phone's ceiling");
  assert.equal(new Governor({ phone: true, memoryGB: 2 }).step, 0);
});

test("the camera split draws every point where the map's own matrix does", () => {
  const world = 512 * 2 ** 15, o = home, k = 1 / Math.tan(0.6435 / 2), [n, z] = [18, 9000], P = [k / 1.5, 0, 0, 0, 0, k, 0, 0, 0.03, -0.02, (z + n) / (n - z), -1, 0, 0, (2 * z * n) / (n - z), 0], [c, s] = [Math.cos(1), Math.sin(1)];
  const M = [[1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -1050, 1], [1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -o.x * world, -o.y * world, 0, 1], [world, 0, 0, 0, 0, world, 0, 0, 0, 0, world, 0, 0, 0, 0, 1]].reduce<ArrayLike<number>>((a, b) => mul(a, b), P);
  const cam = splitCamera(M, P, o)!, mine = mul(cam.projection, cam.view), clip = (m: ArrayLike<number>, p: number[]) => [0, 1, 2, 3].map((r) => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
  for (const p of [[0, 0, 0], [800, -350, 120], [-420, 610, 265]]) { const a = clip(mine, p), b = clip(M, [o.x + p[0] * o.unitsPerM, o.y - p[1] * o.unitsPerM, p[2] * o.unitsPerM]); for (let i = 0; i < 3; i++) assert.ok(Math.abs(a[i] / a[3] - b[i] / b[3]) < 1e-6); }
  assert.equal(invert(new Float64Array(16)), null);
});

test("the tiles on disk: content-named, whole, readable, and OpenStreetMap's part kept apart", () => {
  const index = JSON.parse(readFileSync(new URL("index.json", dir), "utf8")) as GridIndex;
  let bytes = 0, parts = 0, densest = 0;
  for (const [key, t] of Object.entries(index.tiles)) for (const [kind, file] of Object.entries(t)) {
    const u = new URL(file![0], dir), raw = readFileSync(u);
    assert.ok(file![0].includes(`-${createHash("sha256").update(raw).digest("hex").slice(0, 10)}.`), file![0]);
    assert.ok(file![0].startsWith(key.replace("/", "_") + "_" + kind));
    assert.equal(raw.length, file![2]); bytes += raw.length;
    if (kind === "b" || kind === "o") { const m = buildMesh(ab(gunzipSync(raw))); parts += m.parts; densest = Math.max(densest, m.parts); assert.ok(m.index.length > 0 && m.top < 1200); }
    else if (kind === "t") assert.ok(parseTrees(ab(gunzipSync(raw))).height.some((h) => h > 0));
  }
  assert.ok(parts > 50_000 && bytes < 60e6, `${parts} parts, ${bytes} bytes`);
  assert.ok(parts / Object.keys(index.tiles).length * 150 < maxFeatures);
  assert.deepEqual(verifyLayerContract("city3d", { maxFeatures, vramBudget, dispose: () => undefined }), []);
});

test("the 3D view alone shows the city: it does not wait for the terrain layer (Mike, 2026-12-25: 3D on, no buildings)", () => {
  const page = readFileSync(new URL("../../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /const cityShown = cityOn && \(globeOn \|\| !!enabled\.terrain\);/);
  assert.match(page, /if \(!map \|\| !mapReady \|\| !cityShown\) return;/);
});

test("no trees where jets park: around CLT's gates the 2016 scan's planes are not grown as trees (Mike: strip the planes out)", () => {
  const index = JSON.parse(readFileSync(new URL("index.json", dir), "utf8")) as GridIndex;
  for (const [name, lng, lat] of [["concourse E", -80.9365, 35.2213], ["concourse C", -80.9455, 35.2165], ["concourse B", -80.9395, 35.2165], ["ramp", -80.9345, 35.2175]] as const) {
    const o = originAt(lng, lat), x = o.x * 2 ** 15, y = o.y * 2 ** 15, file = index.tiles[`${Math.floor(x)}/${Math.floor(y)}`]?.t;
    if (!file) continue; // no trees at all in this tile
    const t = parseTrees(ab(gunzipSync(readFileSync(new URL(file[0], dir))))), cx = Math.floor((x % 1) * t.cells), cy = Math.floor((1 - (y % 1)) * t.cells), r = Math.round((60 * o.unitsPerM * 2 ** 15) * t.cells);
    let n = 0; for (let j = Math.max(0, cy - r); j <= Math.min(t.cells - 1, cy + r); j++) for (let i = Math.max(0, cx - r); i <= Math.min(t.cells - 1, cx + r); i++) if (t.height[j * t.cells + i]) n++;
    assert.equal(n, 0, `${name}: ${n} tree cells`);
  }
});

test("leaving the map page never crashes the site: the layer lets go of a map that is already removed", () => {
  const loop = { register: () => () => undefined } as unknown as ConstructorParameters<typeof CityLayer>[0]["loop"];
  const make = (map: unknown) => new CityLayer({ map: map as ConstructorParameters<typeof CityLayer>[0]["map"], loop, phone: true });
  // what MapLibre does after map.remove(): the style is gone, so getLayer reads a property of undefined
  const gone = { style: undefined as undefined | { getLayer(id: string): unknown }, getLayer(id: string) { return this.style!.getLayer(id); }, removeLayer() { throw new Error("not reached"); } };
  assert.throws(() => gone.getLayer(CITY_LAYER_ID), TypeError);
  assert.doesNotThrow(() => make(gone).dispose());
  // a map that is still there gives the layer up as before
  const removed: string[] = [];
  const layer = make({ getLayer: () => ({}), removeLayer: (id: string) => { removed.push(id); } });
  layer.dispose(); layer.dispose();
  assert.deepEqual(removed, [CITY_LAYER_ID]);
});
