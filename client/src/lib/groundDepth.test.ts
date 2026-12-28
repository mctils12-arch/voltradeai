// The unseen depth picture at half size, against MapLibre's own classes.
import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { transformSync } from "esbuild";
import { depthsAtHalfSize } from "./groundDepth.ts";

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
  terrain.destroy();
  const next: Any = ground(painter);
  painter.drawFunctions.terrainDepth(painter, next);
  assert.deepEqual(drawn.at(-1), [1280, 650]);
  undo(); next.destroy();
  assert.equal(alive, start);
});

test("the browser's own zoom: the same screen pixels at another ratio keep the depths the labels read", () => {
  const was = globalThis.devicePixelRatio, start = alive, { painter, terrain, drawn } = scene(2561, 1249), undo = depthsAtHalfSize(painter);
  try {
    for (const ratio of [1, 1.25, 1.25, 1.1, 0.9, 1]) {
      (globalThis as Any).devicePixelRatio = ratio;
      painter.drawFunctions.terrainDepth(painter, terrain);
      assert.deepEqual(drawn.at(-1), [1281 / ratio, 625 / ratio]);
      const depth = terrain._fboDepthTexture, c = terrain.getFramebuffer("coords");
      assert.deepEqual([c.width, c.height], [2561 / ratio, 1249 / ratio]);
      assert.equal(terrain._fboDepthTexture, depth, `still there at ${ratio}`);
    }
    undo(); terrain.destroy();
    assert.equal(alive, start);
  } finally { (globalThis as Any).devicePixelRatio = was; }
});

test("a phone: many screen pixels on a small page keep the whole picture", () => {
  const { painter, terrain, drawn } = scene(1080, 2200);
  painter.context = { ...context, gl: { ...gl, canvas: { clientWidth: 412, clientHeight: 860 } } };
  depthsAtHalfSize(painter);
  painter.drawFunctions.terrainDepth(painter, terrain);
  assert.deepEqual(drawn.at(-1), [1080, 2200]);
});

test("MapLibre's internals this stands on", () => {
  assert.match(draw, /context\.bindFramebuffer\.set\(terrain\.getFramebuffer\('depth'\)\.framebuffer\);\s*context\.viewport\.set\(\[0, 0, painter\.width\s*\/ devicePixelRatio, painter\.height \/ devicePixelRatio\]\);/);
  assert.match(readFileSync(join(ML, "render/painter.ts"), "utf8"), /this\.drawFunctions\.terrainDepth\(this, this\.style\.map\.terrain\)/);
  assert.match(readFileSync(join(ML, "shaders/glsl/_prelude.vertex.glsl"), "utf8"), /texture\(u_depth, frag\.xy \* 0\.5 \+ 0\.5\)/, "by share of the screen, so any size will do");
  assert.equal(depthsAtHalfSize(null)(), undefined);
});
