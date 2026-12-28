// The unseen depth picture at half size, and the ground's triangles in bands: against MapLibre's own classes.
import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { transformSync } from "esbuild";
import { bandedCells, depthsAtHalfSize, groundInBands } from "./groundDepth.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
// MapLibre's Terrain can't be loaded alone (its tiles pull in the vector tile readers): the methods this touches, word for word
const source = readFileSync(join(ML, "render/terrain.ts"), "utf8");
const method = (head: string) => { const i = source.indexOf(`    ${head}`), j = source.indexOf("\n    }\n", i); assert.ok(i > 0 && j > i, head); return source.slice(i, j + 6); };
const made = transformSync(`class Terrain { ${["destroy() {", "getFramebuffer(texture", "getTerrainMesh(tileId"].map(method).join("\n")} }
  Object.assign(out, { Terrain });`, { loader: "ts" }).code;
const draw = readFileSync(join(ML, "webgl/draw/draw_terrain.ts"), "utf8");

(globalThis as { devicePixelRatio?: number }).devicePixelRatio = 1;
const uploads: { at: number; data: Uint16Array; to: unknown }[] = [];
let alive = 0, bound: unknown = null, view: number[] = [];
const gl = { ELEMENT_ARRAY_BUFFER: 34963, bufferSubData: (_t: number, at: number, data: Uint16Array) => uploads.push({ at, data, to: bound }) };
class Texture { texture = {}; constructor() { alive++; } bind() {} destroy() { alive--; } }
class List { all: number[] = []; get length() { return this.all.length / 3; } emplaceBack(...v: number[]) { this.all.push(...v); } }
class Mesh { constructor(public vertexBuffer: unknown, public indexBuffer: unknown) {} }
const out: { Terrain?: new () => object } = {};
new Function("out", "Texture", "Pos3dArray", "TriangleIndexArray", "Mesh", "SegmentVector", "pos3dAttributes", "EXTENT", "NORTH_POLE_Y", "SOUTH_POLE_Y", made)(out, Texture, List, List, Mesh, { simpleSegment: () => ({}) }, { members: [] }, 8192, -32768, 32767);
const value = () => ({ set: () => undefined });
const context = {
  gl, viewport: { set: (v: number[]) => { view = v; } }, unbindVAO: () => { bound = null; }, bindElementBuffer: { set: (b: unknown) => { bound = b; } },
  createRenderbuffer: () => ({}),
  createFramebuffer: (width: number, height: number) => { alive++; return { width, height, colorAttachment: { v: null as unknown, set(t: unknown) { this.v = t; } }, depthAttachment: value(), destroy: () => { alive--; } }; },
  createVertexBuffer: () => ({}), createIndexBuffer: (a: List) => ({ buffer: { ids: Uint16Array.from(a.all) } }),
};
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
const ground = (painter: Any): Any => Object.assign(new out.Terrain!(), { painter, meshSize: 128, _meshCache: {}, tileManager: { destruct() {} } });
function scene(width = 2560, height = 1249) {
  const drawn: number[][] = [];
  const painter: Any = {
    context, width, height, style: { projection: { transitionState: 0 } }, terrainFacilitator: { depthDirty: false },
    // MapLibre's drawDepth, as far as its frame goes
    drawFunctions: { sky: 1, terrainDepth: (p: Any, t: Any) => { const f = t.getFramebuffer("depth"); drawn.push([f.width, f.height]); assert.equal(f.colorAttachment.v, t._fboDepthTexture.texture); context.viewport.set([0, 0, p.width, p.height]); } },
  };
  const terrain: Any = ground(painter);
  return { painter, terrain, drawn };
}

test("the depths are drawn at half size, the coordinates stay whole, and each keeps its own frame", () => {
  const { painter, terrain, drawn } = scene(), undo = depthsAtHalfSize(painter);
  assert.equal(painter.drawFunctions.sky, 1);
  for (let i = 0; i < 3; i++) {
    painter.drawFunctions.terrainDepth(painter, terrain);
    assert.deepEqual([drawn.at(-1), painter.width, painter.height, view], [[1280, 625], 2560, 1249, [0, 0, 2560, 1249]]);
    const depth = terrain._fboDepthTexture, coords = terrain.getFramebuffer("coords");
    assert.deepEqual([coords.width, coords.height, terrain._fboDepthTexture], [2560, 1249, depth], "asking for the coordinates leaves the depths");
  }
  const before = alive;
  for (let i = 0; i < 20; i++) { painter.drawFunctions.terrainDepth(painter, terrain); terrain.getFramebuffer("coords"); }
  assert.equal(alive, before, "nothing made again while the size stands");
  undo();
  painter.drawFunctions.terrainDepth(painter, terrain);
  assert.deepEqual(drawn.at(-1), [2560, 1249], "and back");
});

test("a window that changes size, a small one, and a terrain that is switched off: right size, nothing left behind", () => {
  const start = alive, { painter, terrain, drawn } = scene(), undo = depthsAtHalfSize(painter);
  for (const [w, h, dw, dh] of [[2560, 1249, 1280, 625], [1920, 1000, 960, 500], [900, 700, 900, 700], [2560, 1249, 1280, 625], [2560, 1300, 1280, 650]]) {
    painter.width = w; painter.height = h;
    painter.drawFunctions.terrainDepth(painter, terrain);
    assert.deepEqual(drawn.at(-1), [dw, dh]);
    const depth = terrain._fboDepthTexture, c = terrain.getFramebuffer("coords");
    assert.deepEqual([c.width, c.height, terrain._fboDepthTexture], [w, h, depth]);
  }
  // the browser's own zoom: the same screen pixels, another ratio
  (globalThis as { devicePixelRatio?: number }).devicePixelRatio = 1.25;
  painter.drawFunctions.terrainDepth(painter, terrain);
  assert.deepEqual(drawn.at(-1), [1024, 520]);
  const zoomed = terrain._fboDepthTexture, c = terrain.getFramebuffer("coords");
  assert.deepEqual([c.width, c.height, terrain._fboDepthTexture], [2048, 1040, zoomed]);
  (globalThis as { devicePixelRatio?: number }).devicePixelRatio = 1;
  terrain.destroy();
  const next: Any = ground(painter);
  painter.drawFunctions.terrainDepth(painter, next);
  assert.deepEqual(drawn.at(-1), [1280, 650]);
  undo(); next.destroy();
  assert.equal(alive, start);
});

test("the same triangles in bands: every one of MapLibre's, once, with its own corners; the skirts untouched", () => {
  const { terrain } = scene(), stock = terrain.getTerrainMesh({ canonical: { x: 0, y: 0, z: 3 } }).indexBuffer.buffer.ids as Uint16Array;
  const n = terrain.meshSize, ours = bandedCells(n), cells = 6 * n * n;
  const list = (a: Uint16Array) => { const out: string[] = []; for (let i = 0; i < cells; i += 3) out.push(`${a[i]},${a[i + 1]},${a[i + 2]}`); return out.sort(); };
  assert.equal(ours.length, cells);
  assert.deepEqual(list(ours), list(stock));
  // corners the chip has to work out again, with room to remember 32
  const misses = (a: ArrayLike<number>) => { const held: number[] = []; let m = 0; for (let i = 0; i < cells; i++) if (!held.includes(a[i])) { m++; held.push(a[i]); if (held.length > 32) held.shift(); } return m; };
  assert.ok(misses(ours) < 0.62 * misses(stock), `${misses(ours)} against ${misses(stock)}`);
  const fresh = scene().terrain, undo = groundInBands(fresh);
  uploads.length = 0;
  const mesh = fresh.getTerrainMesh({ canonical: { x: 0, y: 0, z: 3 } });
  fresh.getTerrainMesh({ canonical: { x: 1, y: 1, z: 3 } });
  assert.deepEqual([uploads.length, uploads[0].at, uploads[0].data.length, uploads[0].to === mesh.indexBuffer.buffer], [1, 0, cells, true]);
  undo();
});

test("MapLibre's internals this stands on", () => {
  assert.match(draw, /context\.bindFramebuffer\.set\(terrain\.getFramebuffer\('depth'\)\.framebuffer\);\s*context\.viewport\.set\(\[0, 0, painter\.width\s*\/ devicePixelRatio, painter\.height \/ devicePixelRatio\]\);/);
  assert.match(readFileSync(join(ML, "render/painter.ts"), "utf8"), /this\.drawFunctions\.terrainDepth\(this, this\.style\.map\.terrain\)/);
  assert.match(readFileSync(join(ML, "shaders/glsl/_prelude.vertex.glsl"), "utf8"), /texture\(u_depth, frag\.xy \* 0\.5 \+ 0\.5\)/, "by share of the screen, so any size will do");
  assert.equal(depthsAtHalfSize(null)(), undefined);
  assert.equal(groundInBands(null)(), undefined);
});
