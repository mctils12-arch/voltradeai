// groundPass.test.ts — the lighter ground against MapLibre's own camera, shader arithmetic and mesh.
// Run: npx tsx --test client/src/lib/groundPass.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

import { blockedCells, BLOCKS, blocksInView, frontFirst, gridOnScreen, inViewOnly, installGroundPass, type TerrainLike } from "./groundPass.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const dir = mkdtempSync(join(tmpdir(), "groundpass-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want = { Terrain: "render/terrain.ts", OverscaledTileID: "tile/tile_id.ts", MercatorTransform: "geo/projection/mercator_transform.ts", GlobeTransform: "geo/projection/globe_transform.ts", LngLat: "geo/lng_lat.ts", coveringTiles: "geo/projection/covering_tiles.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } },
  define: { self: "globalThis", window: "globalThis" },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)}); globalThis.document ??= { createElement: () => ({ style: {}, getContext: () => null }), documentElement: { style: {} } }; for (const k of ["ImageData", "Image", "HTMLImageElement", "HTMLVideoElement", "HTMLCanvasElement", "Worker"]) globalThis[k] ??= class {};` },
});
const M = await import(join(dir, "ml.mjs"));
type ID = Parameters<TerrainLike["getTerrainMesh"]>[0] & { toUnwrapped(): unknown };

const SIZE: [number, number] = [1707, 870];
function camera(zoom: number, pitch: number, bearing: number, globeness: number, [w, h] = SIZE) {
  const o = { minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 85, renderWorldCopies: false };
  const t = globeness ? new M.GlobeTransform(o) : new M.MercatorTransform(o);
  if (globeness) t.setTransitionState(globeness, 0);
  t.resize(w, h); t.setZoom(zoom); t.setCenter(new M.LngLat(-105.7, 40.3)); t.setPitch(pitch); t.setBearing(bearing);
  return t;
}
const heights = { getMinMaxElevation: () => ({ minElevation: 1500, maxElevation: 4300 }) };
const tilesOf = (t: { zoom: number }): ID[] => M.coveringTiles(t, { tileSize: 512, minzoom: 0, maxzoom: 22, terrain: heights });
/** the ground shader's own arithmetic, point by point (terrain.vertex.glsl, _projection_*.vertex.glsl) */
function shader(p: { mainMatrix: number[]; fallbackMatrix: number[]; tileMercatorCoords: number[]; projectionTransition: number }, x: number, y: number, e: number) {
  const mul = (m: number[], v: number[]) => [0, 1, 2, 3].map((r) => m[r] * v[0] + m[r + 4] * v[1] + m[r + 8] * v[2] + m[r + 12] * v[3]);
  if (!p.projectionTransition) return mul(p.mainMatrix, [x, y, e, 1]);
  const mp = [p.tileMercatorCoords[0] + p.tileMercatorCoords[2] * x, p.tileMercatorCoords[1] + p.tileMercatorCoords[3] * y];
  const sx = mp[0] * Math.PI * 2 + Math.PI, sy = 2 * Math.atan(Math.exp(Math.PI - mp[1] * Math.PI * 2)) - Math.PI * 0.5, len = Math.cos(sy), r = 1 + e / 6371008.8;
  const g = mul(p.mainMatrix, [Math.sin(sx) * len * r, Math.sin(sy) * r, Math.cos(sx) * len * r, 1]), f = mul(p.fallbackMatrix, [x, y, e, 1]);
  return g.map((v, i) => f[i] + (v - f[i]) * p.projectionTransition);
}
const dataOf = (t: { getProjectionData(o: object): never }, id: ID) => t.getProjectionData({ overscaledTileID: id, applyTerrainMatrix: false, applyGlobeMatrix: true });
const CAMERAS: [number, number, number, number][] = [];
for (const z of [1.8, 3.4, 6.4, 9.2, 11.7, 14.3]) for (const pitch of [0, 45, 66, 84]) for (const b of [0, 110, 233]) CAMERAS.push([z, pitch, b, z < 9 ? 1 : z < 10 ? 0.6 : 0]);

test("the points are where the ground shader puts them: flat, globe, and between", () => {
  for (const [z, p, b, g] of CAMERAS) {
    const t = camera(z, p, b, g), id = tilesOf(t)[0], d = dataOf(t, id) as never, out = gridOnScreen(d, 4, 2100, new Float64Array(75));
    for (const [i, j] of [[0, 0], [4, 1], [2, 3], [4, 4]]) {
      const want = shader(d, i * 2048, j * 2048, 2100), k = (j * 5 + i) * 3;
      for (const [a, w] of [[out[k], want[0]], [out[k + 1], want[1]], [out[k + 2], want[3]]]) assert.ok(Math.abs(a - w) <= 1e-6 * Math.max(1, Math.abs(w)), `z${z} ${a} ${w}`);
    }
  }
});

test("no block with a visible point is left out, and a tilted view leaves out a good part", () => {
  const shares: number[] = [];
  for (const [z, p, b, g] of CAMERAS) {
    const t = camera(z, p, b, g);
    let kept = 0, all = 0;
    for (const id of tilesOf(t)) {
      const d = dataOf(t, id) as never, seen = blocksInView(d, 1500, 4300);
      for (let i = 0; i < BLOCKS * BLOCKS; i++) {
        kept += seen[i]; all++;
        if (seen[i]) continue;
        const bx = i % BLOCKS, by = Math.floor(i / BLOCKS), side = 8192 / BLOCKS;
        for (const fx of [0, 0.3, 0.5, 0.8, 1]) for (const fy of [0, 0.3, 0.5, 0.8, 1]) for (const e of [1500, 2600, 4300]) {
          const [x, y, , w] = shader(d, (bx + fx) * side, (by + fy) * side, e);
          assert.ok(!(w > 0 && Math.abs(x) <= w && Math.abs(y) <= w), `a point in view at z${z} pitch ${p} was left out`);
        }
      }
    }
    shares.push(kept / all);
  }
  const mean = shares.reduce((a, b) => a + b) / shares.length;
  assert.ok(mean < 0.65, `${(mean * 100).toFixed(0)}% of the blocks are drawn on average`);
});

function terrain(t: object, ids: ID[], n = 128) {
  const written: [number, Uint16Array][] = [], bound: unknown[] = [];
  const make = (a: { arrayBuffer: ArrayBuffer; length: number; bytesPerElement: number }) => ({ buffer: { data: new Uint16Array(a.arrayBuffer.slice(0, a.length * a.bytesPerElement)) }, destroy() {} });
  const painter = {
    transform: t, style: { projection: undefined },
    context: { gl: { ELEMENT_ARRAY_BUFFER: 7, bufferSubData: (_: number, at: number, d: Uint16Array) => written.push([at, d]) }, unbindVAO: () => bound.push("none"), bindElementBuffer: { set: (b: unknown) => bound.push(b) }, createVertexBuffer: make, createIndexBuffer: make },
  };
  const T = Object.create(M.Terrain.prototype);
  Object.assign(T, { painter, meshSize: n, _meshCache: {}, exaggeration: 1, tileManager: { getRenderableTiles: () => ids.map((tileID) => ({ tileID })) }, getMinMaxElevation: () => ({ minElevation: 1500, maxElevation: 4300 }) });
  return { T: T as TerrainLike & { _meshCache: object }, written, bound };
}

test("the same triangles: MapLibre's own mesh, in another order, with its edges behind", () => {
  for (const n of [128, 192, 240]) {
    const { T } = terrain(camera(11, 60, 0, 0), [], n), mesh = T.getTerrainMesh(new M.OverscaledTileID(11, 0, 11, 400, 700));
    const stock = (mesh.indexBuffer.buffer as { data: Uint16Array }).data, mine = blockedCells(n), key = (a: Uint16Array, i: number) => `${a[i]},${a[i + 1]},${a[i + 2]}`;
    assert.equal(mine.length, 6 * n * n);
    const of = (a: Uint16Array) => { const s = new Set<string>(); for (let i = 0; i < mine.length; i += 3) s.add(key(a, i)); return s; };
    const a = of(stock), b = of(mine);
    assert.equal(a.size, 2 * n * n);
    assert.ok([...a].every((k) => b.has(k)));
  }
});

test("a tile hands over its blocks in view and its edges, and shares one set of vertex settings", () => {
  const t = camera(11.7, 66, 30, 0), ids = tilesOf(t), { T, written } = terrain(t, ids, 192), undo = inViewOnly(T);
  let drawn = 0, whole = 0, ranges = 0;
  for (const id of ids) {
    const m = T.getTerrainMesh(id), segs = m.segments.get();
    assert.equal(T.getTerrainMesh(id), m, "worked out once a frame");
    for (const s of segs) { drawn += s.primitiveLength; assert.equal(s.vaos, segs[0].vaos); }
    for (let i = 1; i < segs.length; i++) assert.ok(segs[i].primitiveOffset > segs[i - 1].primitiveOffset + segs[i - 1].primitiveLength);
    whole += 75264; ranges += segs.length;
  }
  assert.equal(written.length, 1, "the buffer is put in order once");
  assert.ok(drawn < 0.7 * whole, `${drawn} of ${whole} triangles, ${ranges} draws for ${ids.length} tiles`);
  undo();
  assert.equal(T.getTerrainMesh(ids[0]).segments.get().length, 1);
  assert.ok(!Object.prototype.hasOwnProperty.call(T, "getTerrainMesh"));
});

test("a mesh made anew, or of a size that does not divide, is still right", () => {
  const t = camera(11.7, 66, 30, 0), ids = tilesOf(t), { T, written } = terrain(t, ids, 192);
  inViewOnly(T);
  T.getTerrainMesh(ids[0]);
  T.meshSize = 128; T._meshCache = {};
  T.painter.transform = camera(11.7, 60, 30, 0) as never;
  const m = T.getTerrainMesh(ids[0]);
  assert.equal(written.length, 2);
  assert.equal(written[1][1].length, 6 * 128 * 128);
  assert.ok(m.segments.get().every((s) => s.primitiveOffset + s.primitiveLength <= 2 * 128 * 128 + 8 * 128));
  T.meshSize = 100; T._meshCache = {};
  T.painter.transform = camera(11.7, 50, 30, 0) as never;
  assert.equal(T.getTerrainMesh(ids[0]).segments.get()[0].primitiveOffset, 0, "stock for 100 cells");
  assert.equal(written.length, 2);
});

test("the nearest tile comes first, no tile is lost, and undo gives the order back", () => {
  for (const [z, p, b, g] of CAMERAS) {
    if (p < 40) continue;
    const t = camera(z, p, b, g), ids = tilesOf(t), { T } = terrain(t, ids), was = T.tileManager.getRenderableTiles, undo = frontFirst(T);
    const got = T.tileManager.getRenderableTiles().map((x) => x.tileID as ID);
    assert.deepEqual(got.map((i) => i.key).sort(), ids.map((i) => i.key).sort());
    const w = (id: ID) => Math.max(0, Math.min(...[0, 4096, 8192].flatMap((x) => [0, 4096, 8192].map((y) => shader(dataOf(t, id) as never, x, y, 0)[3]))));
    for (let i = 1; i < got.length; i++) assert.ok(w(got[i]) >= w(got[i - 1]) - 1e-3 * Math.abs(w(got[i])), `z${z} pitch ${p}`);
    undo();
    assert.equal(T.tileManager.getRenderableTiles, was);
  }
});

test("switching the terrain off, on, and off again: the new one is lighter too, the old one is given back", () => {
  const t = camera(11.7, 66, 30, 0), ids = tilesOf(t), a = terrain(t, ids).T, b = terrain(t, ids).T, map: { terrain?: unknown } = {}, pass = installGroundPass(map);
  const light = (T: TerrainLike) => Object.prototype.hasOwnProperty.call(T, "getTerrainMesh");
  pass.look();
  map.terrain = a; pass.look(); pass.look();
  assert.ok(light(a));
  map.terrain = b; pass.look();
  assert.deepEqual([light(a), light(b)], [false, true]);
  map.terrain = null; pass.look();
  assert.equal(light(b), false);
  map.terrain = a; pass.look(); pass.restore();
  assert.equal(light(a), false);
});

test("a missing piece means stock", () => {
  for (const f of [frontFirst, inViewOnly] as ((x: unknown) => () => void)[]) for (const x of [null, undefined, {}, { painter: {}, tileManager: {}, context: {} }]) f(x)();
});

test("MapLibre still works the way this file leans on", () => {
  const draw = ml("webgl/draw/draw_terrain.ts"), program = ml("webgl/program.ts");
  assert.equal(draw.match(/terrain\.getTerrainMesh\(tile\.tileID\)/g)?.length, 3);
  assert.equal(draw.match(/terrain\.tileManager\.getRenderableTiles\(\)/g)?.length, 2);
  assert.ok(ml("webgl/render_to_texture.ts").includes("this._renderableTiles = this.terrain.tileManager.getRenderableTiles()"));
  assert.ok(program.includes("for (const segment of segments.get())") && program.includes("segment.vaos[layerID] ||=") && program.includes("segment.primitiveOffset * primitiveSize * 2"));
  assert.ok(ml("shaders/glsl/terrain.vertex.glsl").includes("gl_Position = projectTileFor3D(a_pos3d.xy, ele - ele_delta);"));
  assert.ok(ml("shaders/glsl/_projection_globe.vertex.glsl").includes("return mix(fallbackPosition, globePosition, u_projection_transition);"));
  assert.ok(ml("render/terrain.ts").includes("indexArray.emplaceBack(x + y, meshSize + x + y + 1, meshSize + x + y + 2);"));
});
