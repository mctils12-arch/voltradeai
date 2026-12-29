// lineNames.test.ts — every letter against MapLibre's own code: its arrays, its camera, its updateLineLabels.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { installLineNames, placeLineNames, sizeAt, type LineBucket } from "./lineNames.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const dir = mkdtempSync(join(tmpdir(), "linenames-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want: Record<string, string> = { "updateLineLabels, getPitchedLabelPlaneMatrix": "symbol/projection.ts", "PlacedSymbolArray, GlyphOffsetArray, SymbolLineVertexArray, SymbolDynamicLayoutArray": "data/array_types.g.ts", OverscaledTileID: "tile/tile_id.ts",
  MercatorTransform: "geo/projection/mercator_transform.ts", GlobeTransform: "geo/projection/globe_transform.ts", LngLat: "geo/lng_lat.ts", evaluateSizeForZoom: "symbol/symbol_size.ts", pixelsToTileUnits: "source/pixels_to_tile_units.ts", fastInvertTransformMat4: "util/fast_maths.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } }, define: { self: "globalThis", window: "globalThis" },
  banner: { js: `import { createRequire as __c } from "node:module"; const require = __c(${JSON.stringify(import.meta.url)}); globalThis.document ??= { createElement: () => ({ style: {}, getContext: () => null }), documentElement: { style: {} } }; for (const k of ["ImageData", "Image", "HTMLImageElement", "HTMLVideoElement", "HTMLCanvasElement", "Worker"]) globalThis[k] ??= class {};` },
});
const M = await import(join(dir, "ml.mjs"));
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

let seed = 1;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
/** names of 1 to 24 letters along crooked lines, some hidden, some with an offset along the line, some too long for it */
function names(count: number, mode = 3) {
  const placed = new M.PlacedSymbolArray(), glyphs = new M.GlyphOffsetArray(), line = new M.SymbolLineVertexArray();
  for (let s = 0; s < count; s++) {
    const bends = 2 + Math.floor(rnd() * 18), start = line.length; let x = rnd() * 8192, y = rnd() * 8192, dir = rnd() * 6.283;
    const xs: number[] = [], ys: number[] = [];
    for (let i = 0; i < bends; i++) { xs.push(Math.round(x)); ys.push(Math.round(y)); line.emplaceBack(xs[i], ys[i], 0); dir += rnd() * 0.8 - 0.4; const d = 30 + rnd() * 700; x += Math.cos(dir) * d; y += Math.sin(dir) * d; }
    const seg = Math.floor(rnd() * (bends - 1)), t = rnd(), n = 1 + Math.floor(rnd() * 24), first = glyphs.length;
    for (let g = 0; g < n; g++) glyphs.emplaceBack((g - (n - 1) / 2) * 14 + rnd());
    placed.emplaceBack(Math.round(xs[seg] + (xs[seg + 1] - xs[seg]) * t), Math.round(ys[seg] + (ys[seg + 1] - ys[seg]) * t), first, n, 0, start, bends, seg, Math.round((8 + rnd() * 6) * 128), Math.round((8 + rnd() * 6) * 128), rnd() < 0.2 ? 6 : 0, 0, mode, 0, rnd() < 0.15 ? 1 : 0, 0, -1);
  }
  return { placed, glyphs, line };
}
const linear = { name: "linear" };
const SIZES: Any[] = [{ kind: "constant", layoutSize: 12 }, { kind: "source" }, { kind: "camera", minZoom: 12, maxZoom: 13, minSize: 11.5, maxSize: 12, interpolationType: linear }, { kind: "composite", minZoom: 12, maxZoom: 13, interpolationType: { name: "exponential", base: 1.4 } }];
function camera(globe: boolean, zoom: number, pitch: number, bearing: number) {
  const o = { minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 85, renderWorldCopies: false }, t = globe ? new M.GlobeTransform(o) : new M.MercatorTransform(o);
  t.resize(1280, 585); t.setZoom(zoom); t.setCenter(new M.LngLat(-80.84, 35.23)); t.setPitch(pitch); t.setBearing(bearing);
  return t;
}
const x12 = Math.floor((-80.84 / 360 + 0.5) * 4096), y12 = Math.floor((0.5 - Math.log(Math.tan(Math.PI / 4 + (35.23 * Math.PI) / 360)) / (2 * Math.PI)) * 4096);
const tileAt = (dx = 0, dy = 0) => ({ tileID: new M.OverscaledTileID(12, 0, 12, x12 + dx, y12 + dy), tileSize: 512 });
let asked = 0;
const hill = (x: number, y: number) => { asked++; return 200 + 80 * Math.sin(x / 900) + 60 * Math.cos(y / 700); };
function bucketOf(m: ReturnType<typeof names>, size: Any): Any {
  const sent: Float32Array[] = [];
  const vb = { updateData(a: Any) { sent.push(a.float32.slice(0, a.length * 3)); } };
  return { sent, text: { placedSymbolArray: m.placed, dynamicLayoutVertexArray: new M.SymbolDynamicLayoutArray(), dynamicLayoutVertexBuffer: vb, segments: { get: () => [1] }, hasVisibleVertices: true }, icon: undefined, textSizeData: size, iconSizeData: size, lineVertexArray: m.line, glyphOffsetArray: m.glyphs };
}
function stock(b: Any, painter: Any, tile: Any, height: Any, upright = true) {
  const tr = painter.transform, s = M.pixelsToTileUnits(tile, 1, tr.zoom), m = M.getPitchedLabelPlaneMatrix(true, tr, s), inv = new Float32Array(16);
  M.fastInvertTransformMat4(inv, m);
  M.updateLineLabels(b, painter, true, m, inv, true, upright, true, tile.tileID.toUnwrapped(), tr.width, tr.height, [0, 0], height);
}
const ours = (b: Any, painter: Any, tile: Any, height: Any, upright = true) => placeLineNames(b as LineBucket, true, { transform: painter.transform, id: tile.tileID.toUnwrapped(), scale: 1 / M.pixelsToTileUnits(tile, 1, painter.transform.zoom),
  size: sizeAt(b.textSizeData, painter.transform.zoom)!, clipX: 256 / painter.width * 2 + 1, clipY: 256 / painter.height * 2 + 1, keepUpright: upright, height });
const same = (a: Float32Array, b: Float32Array) => { if (a.length !== b.length) return -2; for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i]) && !(a[i] === 0 && b[i] === 0)) return i; return -1; };

test("every letter stands where MapLibre puts it, to the last bit: flat, tilted, turned, on the globe, over hills", () => {
  let shown = 0, hidden = 0;
  for (const globe of [false, true]) for (const [zoom, pitch, bearing] of [[12.3, 0, 0], [12.7, 55, 40], [11.2, 80, 170], [6, 20, 250], [14.5, 68, -95]]) for (const size of SIZES) for (const h of [null, hill]) for (const upright of [true, false]) {
    const b = bucketOf(names(60), size), painter = { transform: camera(globe, zoom, pitch, bearing), width: 1920, height: 878 }, tile = tileAt(Math.round(rnd() * 2 - 1), Math.round(rnd() * 2 - 1));
    stock(b, painter, tile, h, upright);
    assert.equal(ours(b, painter, tile, h, upright), true);
    assert.equal(same(b.sent[1], b.sent[0]), -1, JSON.stringify([globe, zoom, pitch, size.kind, !!h]));
    for (let i = 0; i < b.sent[0].length; i += 12) if (b.sent[0][i] === -Infinity) hidden++; else shown++;
  }
  assert.ok(shown > 5000 && hidden > 5000, `${shown} letters shown, ${hidden} hidden`);
});

test("the height of the ground is asked for a few times a name, not at every bend", () => {
  const b = bucketOf(names(400), SIZES[0]), painter = { transform: camera(false, 11.5, 45, 20), width: 1920, height: 878 }, tile = tileAt();
  asked = 0; stock(b, painter, tile, hill); const before = asked;
  asked = 0; ours(b, painter, tile, hill);
  assert.ok(asked < before / 2, `${asked} against ${before}`);
});

test("names beside their line, or that can run top to bottom, are left to MapLibre", () => {
  const painter = { transform: camera(false, 12, 0, 0), width: 1920, height: 878 }, tile = tileAt();
  for (const mode of [1, 2]) assert.equal(ours(bucketOf(names(3, mode), SIZES[0]), painter, tile, null), false);
  const m = names(3); m.placed.float32[12 + 8] = 4;
  const b = bucketOf(m, SIZES[0]);
  assert.equal(ours(b, painter, tile, null), false);
  assert.equal(b.sent.length, 0);
});

test("the size at a zoom is MapLibre's", () => {
  for (const d of SIZES) for (const z of [11, 12, 12.31, 12.9, 14]) assert.deepEqual({ ...sizeAt(d, z) }, M.evaluateSizeForZoom(d, z));
  assert.equal(sizeAt({ kind: "camera", interpolationType: { name: "cubic-bezier" } } as Any, 12), null);
});

test("in a frame: MapLibre finds the names placed, sends nothing itself, and has its own arrays back afterwards", () => {
  const values = (o: Any) => ({ get: (k: string) => o[k] });
  const layer = { id: "road-names", layout: values({ "symbol-placement": "line", "text-rotation-alignment": "map", "text-pitch-alignment": "map", "icon-rotation-alignment": "map", "icon-pitch-alignment": "map", "text-keep-upright": true }), paint: values({ "text-translate": [0, 0], "icon-translate": [0, 0] }) };
  const m = names(20), b = bucketOf(m, SIZES[2]), tile = { ...tileAt(), getBucket: () => b }, coord = tile.tileID;
  let broken = false;
  const painter: Any = { transform: camera(true, 12.4, 60, 30), width: 1920, height: 878, renderPass: "translucent", style: { map: { terrain: { getElevation: (_c: Any, x: number, y: number) => hill(x, y) } } },
    drawFunctions: { sky: 1, symbol: (p: Any) => { stock(b, p, tile, hill); if (broken) throw new Error("context lost"); } } };
  const draw = () => painter.drawFunctions.symbol(painter, { getTile: () => tile }, layer, [coord], {}, {});
  draw(); let clock = 0; const undo = installLineNames({ painter }, () => clock); draw();
  assert.equal(b.sent.length, 2, "sent once a frame");
  assert.equal(same(b.sent[1], b.sent[0]), -1);
  assert.ok(b.text.placedSymbolArray === m.placed && b.text.dynamicLayoutVertexArray.length > 0);
  draw();
  assert.equal(b.sent.length, 2, "a camera that stands still: nothing is sent");
  m.placed.uint8[5 * 48 + 38] ^= 1; draw();
  assert.equal(b.sent.length, 3, "another name shows");
  painter.transform.setBearing(31); draw();
  assert.equal(b.sent.length, 4, "the camera turned");
  clock += 1001; draw();
  assert.equal(b.sent.length, 5, "and once a second, for heights that arrive late");
  clock += 1001;
  const vb = b.text.dynamicLayoutVertexBuffer.updateData;
  broken = true; assert.throws(draw); broken = false;
  assert.ok(b.text.placedSymbolArray === m.placed && b.text.dynamicLayoutVertexBuffer.updateData === vb, "also when the drawing fails");
  layer.paint = values({ "text-translate": [2, 0], "icon-translate": [0, 0] }); const n = b.sent.length; draw();
  assert.equal(b.sent.length, n + 1, "a shifted layer goes the ordinary way");
  painter.renderPass = "opaque"; undo();
  assert.equal(painter.drawFunctions.sky, 1);
  assert.equal(installLineNames(null)(), undefined);
});

test("MapLibre's internals this stands on, and the page switches it on", () => {
  const draw = readFileSync(join(ML, "webgl/draw/draw_symbol.ts"), "utf8"), painter = readFileSync(join(ML, "render/painter.ts"), "utf8");
  assert.match(draw, /if \(!buffers\?\.segments\.get\(\)\.length \|\| !buffers\.hasVisibleVertices\) continue;/);
  assert.match(draw, /const rotateToLine = layer\.layout\.get\('text-rotation-alignment'\) === 'map';\s*updateLineLabels\(/);
  assert.equal(draw.match(/placedSymbolArray/g)!.length, 2, "read only where variable anchors are worked out");
  assert.match(painter, /draw\.symbol\(painter, tileManager, layer, coords, this\.style\.placement\.variableOffsets, renderOptions\)/);
  assert.match(readFileSync(join(ML, "symbol/symbol_size.ts"), "utf8"), /SIZE_PACK_FACTOR = 128/);
  assert.match(readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../pages/datamap.tsx"), "utf8"), /installLineNames\(map\);/);
});
