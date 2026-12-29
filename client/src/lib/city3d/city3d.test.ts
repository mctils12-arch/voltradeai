import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { originAt, invert, mul, splitCamera } from "./camera.ts";
import { CITY_LAYER_ID, CityLayer, maxFeatures, vramBudget } from "./cityLayer.ts";
import { KITS, kitAt, kitFor, kitOf, Made } from "./kits.ts";
import { buildMesh, STYLE_ROOF } from "./meshTile.ts";
import { Governor } from "./quality.ts";
import { buildAnyMesh } from "./solidTile.ts";
import { crownLight, growTrees, parseTrees, SUN_WAY } from "./treeTile.ts";
import { lookedAt, MIN_ZOOM, STEPS, tileInView, wanted, type GridIndex, type TileFile } from "./worldGrid.ts";
import { verifyLayerContract } from "../../render/layerContract.ts";

const dir = new URL("../../../public/city3d/", import.meta.url);
const ab = (b: Buffer): ArrayBuffer => new Uint8Array(b).buffer;

/** a 2 x 2 ground grid and the given parts, as scripts/city3d/build.py packs them */
function tileOf(parts: Array<{ z0: number; z1: number; zr?: number; rings: number[][][]; style?: number; known?: [number, number, number] }>): ArrayBuffer {
  const n = parts.length, rings = parts.flatMap((p) => p.rings), pts = rings.flat(), head = Buffer.alloc(28);
  head.write("VTB2", 0, "latin1"); head.writeUInt16LE(2, 4); head.writeDoubleLE(1 / 32_700_000, 8); head.writeUInt32LE(n, 16); head.writeUInt32LE(rings.length, 20); head.writeUInt32LE(pts.length, 24);
  const i16 = (a: number[]) => Buffer.from(Int16Array.from(a).buffer), by: number[] = [];
  const cols = parts.map((p) => [200, 100, 50, 128, 90, 100, 110, p.style ?? 0, 7, p.rings.length].map((v, k) => (p.known && k > 3 && k < 7 ? p.known[k - 4] : v)));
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

test("a taller flat roof lies a parapet's height below the wall's top", () => {
  const m = buildMesh(tileOf([{ z0: 0, z1: 30, rings: [SQ] }]));
  assert.equal(m.top, 230);
  const roof = [...m.position].filter((_, i) => i % 3 === 2 && m.glass[((i / 3) | 0) * 4 + 3] === (STYLE_ROOF | 0));
  assert.ok(roof.length >= 4 && roof.every((z) => Math.abs(z - 29.1) < 1e-4), `${roof}`);
});

test("a tile's pieces: every triangle in exactly one of them, tall before low before what stands on roofs", () => {
  const at = (x: number, y: number) => SQ.map(([a, b]) => [a + x, b + y]);
  const m = buildMesh(tileOf([{ z0: 0, z1: 40, rings: [at(100, 100)] }, { z0: 0, z1: 6, rings: [at(130, 100)] }, { z0: 0, z1: 9, rings: [at(-200, -90)] }]));
  assert.equal(m.chunks.reduce((n, c) => n + c.all - c.from, 0), m.index.length);
  const next = [...m.chunks].sort((a, b) => a.from - b.from); let end = 0;
  for (const c of next) { assert.equal(c.from, end); assert.ok(c.from <= c.tall && c.tall <= c.plain && c.plain <= c.all); end = c.all; }
  const ne = next.find((c) => c.x > 0)!; let low = 0;
  for (let i = ne.from; i < ne.tall; i++) if (m.position[m.index[i] * 3] > 125) low++;
  assert.equal(low, 0, "the low house is not among the tall ones");
  assert.ok(ne.tall > ne.from && next.find((c) => c.x < 0)!.tall === next.find((c) => c.x < 0)!.from);
});

test("a part that names its wall type and material gets them; one that does not gets a guess that exists", () => {
  const wall = (known: [number, number, number]) => { const m = buildMesh(tileOf([{ z0: 0, z1: 60, rings: [SQ], style: 8 | 1, known }])); return [m.glass[0], m.glass[1]]; };
  assert.equal(wall([kitAt("empire") + 1, 0, 0])[0], kitAt("empire"));
  assert.equal(wall([0, Made.Stone, 0])[0], kitAt("limestone"));
  assert.ok(wall([0, Made.Stone, 1])[1] > wall([0, Made.Stone, 0])[1], "the source's own color is laid on more fully than a guessed one");
  assert.ok(wall([255, 0, 0])[0] < KITS.length, "a wall type from a newer file than this page falls back");
  for (const city of ["ny", "london", ""] as const) for (let era = 0; era < 4; era++) for (let seed = 0; seed < 24; seed++) for (const c of [[150, 80, 60], [220, 215, 205], [90, 110, 140]] as const) assert.ok(KITS[kitOf(city, era, era === 3 ? 0 : 0.78, 40, seed, ...c)]);
  for (let made = 1; made <= Made.Plaster; made++) for (let seed = 0; seed < 8; seed++) assert.ok(KITS[kitFor(made, 40, seed, 150, 80, 60)]);
  assert.equal(kitFor(Made.Unknown, 40, 1, 150, 80, 60), -1);
});

test("the wall pictures: one square a wall type, content-named, in the same order as the renderer draws them", () => {
  const looks = (JSON.parse(readFileSync(new URL("index.json", dir), "utf8")) as { looks: { walls: string; relief: string; sky: string; mean: number[][] } }).looks;
  assert.equal(new Set(KITS.map((k) => k.id)).size, KITS.length);
  assert.equal(looks.mean.length, KITS.length);
  assert.ok(KITS.length <= 31, "a WebP picture is at most 16,383 px tall: 31 squares of 512");
  for (const k of ["walls", "relief", "sky"] as const) { const raw = readFileSync(new URL(looks[k], dir)); assert.ok(looks[k].includes(createHash("sha256").update(raw).digest("hex").slice(0, 10)), looks[k]); }
  const size = (f: string) => { const b = readFileSync(new URL(f, dir)); return [b.readUInt16LE(26) & 0x3fff, b.readUInt16LE(28) & 0x3fff]; };
  const vp8 = readFileSync(new URL(looks.walls, dir)).toString("latin1", 12, 16);
  if (vp8 === "VP8 ") assert.deepEqual(size(looks.walls), [512, 512 * KITS.length]);
  const made = [...readFileSync(new URL("../../../../scripts/city3d/facades.py", import.meta.url), "utf8").matchAll(/^@kit\ndef (\w+)\(/gm)].map((m) => m[1]);
  assert.deepEqual(KITS.map((k) => k.id).filter((id) => !made.includes(id)), [], "every wall type can be rendered again");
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

test("a crown is bright towards the sun and dark behind it, takes its green from the picture, and costs no leaf more", () => {
  const cells = 12, height = new Uint8Array(cells * cells); for (let j = 0; j < cells; j++) for (let k = 0; k < cells; k++) { const d = Math.hypot(k - 5.5, j - 5.5); if (d < 5) height[j * cells + k] = Math.round((8 + 1.2 * Math.sqrt(25 - d * d)) * 5); }
  const t = { n: 2, cells, unitsPerM: 1 / 2 ** 15 / (cells * 2), ground: new Int16Array(4), height }, light = crownLight(t, 2), at = (k: number, j: number) => light(j * cells + k);
  assert.ok(Math.abs(Math.hypot(...SUN_WAY) - 1) < 1e-9 && SUN_WAY[0] < 0 && SUN_WAY[1] < 0, "one sun for walls and trees, in the south-west");
  assert.ok(at(2, 3) > at(5, 5) && at(5, 5) > at(9, 8), "the sun stands in the south-west"); for (let i = 0; i < height.length; i++) if (height[i]) assert.ok(light(i) >= 0.3 && light(i) <= 1.2);
  const green = { size: 2, rgba: [10, 60, 10, 255, 10, 60, 10, 255, 120, 110, 40, 255, 120, 110, 40, 255] }, plain = growTrees(t, 1), painted = growTrees(t, 1, green), n = new DataView(plain.buffer).getUint32(8, true), C = 16 + n * 10;
  assert.equal(n, 2 * height.filter(Boolean).length); assert.equal(painted.length, plain.length); assert.deepEqual(painted.slice(16, C), plain.slice(16, C)); // same leaves, same places
  const red = (a: Uint8Array, north: boolean) => { let sum = 0, m = 0; for (let i = 0; i < n; i++) { const y = Buffer.from(a).readIntLE(16 + i * 9 + 3, 3); if (y > 0 === north) { sum += a[C + i * 3] - a[C + i * 3 + 1]; m++; } } return sum / m; };
  assert.ok(red(painted, true) < red(painted, false) - 10, "north row first: green there, tan in the south");
});

test("tree tiles packed tight read back the same: a step of height, the cells west and south as the guess", () => {
  const head = (kind: string, rest: number[]) => { const b = Buffer.alloc(16 + 8 + rest.length); b.write(kind, 0, "latin1"); b.writeUInt16LE(2, 4); b.writeUInt16LE(3, 6); b.writeDoubleLE(1e-8, 8); b.set(rest, 24); return ab(b); };
  // 3 x 3 cells, 2 m a step: 6 7 . | 4 . 5 | . . 1   south row first; guesses 6, 6, 6, 6, 6
  const t = parseTrees(head("VTT2", [2, 0b11010100, 0b10000000, 0, 2, 3, 1, 7])); // +0 +1 -2 -1 -4
  assert.deepEqual([...t.height].map((h) => h / 10), [6, 7, 0, 4, 0, 5, 0, 0, 1]);
  assert.throws(() => parseTrees(head("VTT2", [2, 0b11010100, 0b10000000, 0, 2])), /cut short/); assert.throws(() => parseTrees(head("VTT2", [2, 0b11010100, 0b10000000, 0, 2, 3, 1, 7, 9])), /cut short/);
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

test("a low camera that looks along the streets keeps the city it stands in", () => {
  const eye = { lng: -73.985, lat: 40.75, altM: 230 }, mid = { lng: -73.985, lat: 40.79 }, a = lookedAt(mid, 14, eye);
  assert.ok(Math.abs((a.lat - eye.lat) * 111_320 - 800) < 1 && a.lng === mid.lng && a.zoom > 16 && a.zoom < 17);
  const near = { lng: -73.985, lat: 40.754 };
  assert.deepEqual(lookedAt(near, 15, eye), { ...near, zoom: 15 });
  assert.deepEqual(lookedAt(mid, 14), { ...mid, zoom: 14 });
  assert.deepEqual(lookedAt({ lng: -73.985, lat: 40.765 }, 14, { ...eye, altM: 1000 }), { lng: -73.985, lat: 40.765, zoom: 14 }); // an ordinary tilt is left as it is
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
    if (kind === "b" || kind === "o" || kind === "s") { const m = buildAnyMesh(ab(gunzipSync(raw))); parts += m.parts; densest = Math.max(densest, m.parts); assert.ok(m.index.length > 0 && m.top < 1200); }
    else if (kind === "t") assert.ok(parseTrees(ab(gunzipSync(raw))).height.some((h) => h > 0));
  }
  assert.ok(parts > 50_000 && bytes < 60e6, `${parts} parts, ${bytes} bytes`);
  assert.ok(parts / Object.keys(index.tiles).length * 150 < maxFeatures);
  assert.deepEqual(verifyLayerContract("city3d", { maxFeatures, vramBudget, dispose: () => undefined }), []);
});

test("the tall towers of Canary Wharf stand at their real height in the tiles, not as stubs, and a tower still being built is not drawn finished", () => {
  const index = JSON.parse(readFileSync(new URL("index.json", dir), "utf8")) as GridIndex, w = 2 ** 15;
  for (const [name, lng, lat, metres] of [["Landmark Pinnacle", -0.02548, 51.50271, 233.2], ["Newfoundland", -0.02508, 51.50424, 219.8], ["Aspen", -0.02273, 51.50095, 215.8], ["2 World Trade Center, still being built", -74.01115, 40.71217, 25]] as const) {
    const x = ((lng + 180) / 360) * w, y = ((1 - Math.asinh(Math.tan((lat * Math.PI) / 180)) / Math.PI) / 2) * w, t = index.tiles[`${Math.floor(x)}/${Math.floor(y)}`];
    const m = buildAnyMesh(ab(gunzipSync(readFileSync(new URL(t.o![0], dir))))), px = ((x % 1) - 0.5) / w / m.unitsPerM, py = (0.5 - (y % 1)) / w / m.unitsPerM;
    let top = 0; for (let i = 0; i < m.position.length / 3; i++) if (Math.hypot(m.position[3 * i] - px, m.position[3 * i + 1] - py) < 45) top = Math.max(top, m.position[3 * i + 2]);
    assert.ok(Math.abs(top - metres) < 12, `${name}: ${top}`);
  }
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

test("leaves: small ones are joined, and while the map moves they are sorted a few times a second, with a last time at the end", () => {
  const src = readFileSync(new URL("./treeRender.ts", import.meta.url), "utf8"); assert.match(src, /lodRenderScale: LEAF_DOTS/);
  assert.match(src, /const due = !moving \|\| now - this\.sorted >= SORT_MS; this\.spark\.autoUpdate = due;/); assert.match(src, /else this\.again \?\?= setTimeout/);
});
