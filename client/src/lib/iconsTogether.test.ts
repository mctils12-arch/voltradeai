// iconsTogether.test.ts — MapLibre's own segments, joined and checked triangle by triangle.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

import { installIconsTogether, joinPieces, outlineWithFill } from "./iconsTogether.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const { SegmentVector } = await import(join(ML, "data/segment.ts"));

type Seg = { sortKey?: number; vertexOffset: number; primitiveOffset: number; vertexLength: number; primitiveLength: number };

/** Icons as SymbolBucket.addSymbols writes them: 4 corners and 2 triangles each, a piece per key. */
function icons(keys: number[]) {
  const layout = { length: 0 }, segments = new SegmentVector();
  const indexArray = { length: 0, uint16: new Uint16Array(keys.length * 6), emplaceBack(...v: number[]) { this.uint16.set(v, this.length++ * 3); } }; // 3 per entry, as in TriangleIndexArray
  for (const key of keys) {
    const s = segments.prepareSegment(4, layout, indexArray, key), at = s.vertexLength;
    layout.length += 4;
    indexArray.emplaceBack(at, at + 2, at + 1); indexArray.emplaceBack(at + 1, at + 2, at + 3);
    s.vertexLength += 4; s.primitiveLength += 2;
  }
  return { layout, indexArray, segments };
}
/** the corners that are drawn, in order: what the graphics card sees */
const drawn = (b: ReturnType<typeof icons>) => (b.segments.get() as Seg[]).flatMap((s) =>
  Array.from({ length: s.primitiveLength * 3 }, (_, i) => s.vertexOffset + b.indexArray.uint16[s.primitiveOffset * 3 + i]));

test("pieces are joined into one: the same triangles in the same order", () => {
  const b = icons([-9, -7, -7, -3, 0, 2, 5]), before = drawn(b);
  assert.equal(b.segments.get().length, 6);
  assert.equal(joinPieces(b), true);
  assert.deepEqual(drawn(b), before);
  assert.equal(b.segments.get().length, 1);
  assert.equal((b.segments.get() as Seg[])[0].sortKey, -9, "the tile takes its place by its first icon");
  assert.equal(joinPieces(b), false, "nothing left to join");
});

test("a tile with more corners than one piece can point at keeps as many pieces as it needs", () => {
  const b = icons(Array.from({ length: 40000 }, (_, i) => i)), before = drawn(b);
  joinPieces(b);
  const segs = b.segments.get() as Seg[];
  assert.equal(segs.length, 3);
  assert.ok(segs.every((s) => s.vertexLength <= 65535));
  assert.equal(segs.reduce((n, s) => n + s.primitiveLength, 0), 80000);
  const after = drawn(b);
  assert.ok(before.every((v, i) => v === after[i]));
});

test("nothing to join, or nothing known: left alone", () => {
  assert.equal(joinPieces(undefined), false);
  assert.equal(joinPieces({}), false);
  assert.equal(joinPieces(icons([1])), false);
  assert.equal(joinPieces(icons([1, 1, 1])), false);
});

test("on the map: only tiles whose icons are cut up, once, and only their layers draw outline with fill", () => {
  const uploads: object[] = [], draws: [string, unknown][] = [];
  class Tile { constructor(public buckets: Record<string, object>) {} upload(c: object) { uploads.push(c); } }
  class Width { constantOr(_d: unknown) { return 1.3; } } // as in MapLibre, the method is the class's
  const layer = (id: string) => {
    const v = new Width();
    return { id, type: "symbol", paint: { get: () => v } };
  };
  const gauges = layer("gauges"), plain = layer("plain"), done = layer("done");
  const painter = { renderLayer(_p: unknown, _m: unknown, l: ReturnType<typeof layer>) { const w = l.paint.get(); draws.push([l.id, w.constantOr(null)]); assert.equal(w.constantOr(2), 1.3, "the width itself is untouched"); } };
  const cut = icons([1, 2, 3]), noKey = icons([1, 2]), up = icons([1, 2]);
  const t = new Tile({
    a: { uploaded: false, sortFeaturesByKey: true, canOverlap: true, icon: cut, layers: [gauges] },
    b: { uploaded: false, sortFeaturesByKey: false, canOverlap: true, icon: noKey, layers: [plain] },
    c: { uploaded: true, sortFeaturesByKey: true, canOverlap: true, icon: up, layers: [done] },
  });
  const undo = installIconsTogether(painter, new Tile({}));
  t.upload("ctx" as never);
  assert.deepEqual(uploads, ["ctx"]);
  assert.deepEqual([cut, noKey, up].map((b) => b.segments.get().length), [1, 2, 2]);
  for (const l of [gauges, plain, done]) painter.renderLayer(painter, null, l);
  assert.deepEqual(draws, [["gauges", 1], ["plain", 1.3], ["done", 1.3]]);
  undo();
  const again = icons([1, 2]);
  new Tile({ a: { uploaded: false, sortFeaturesByKey: true, canOverlap: true, icon: again, layers: [] } }).upload({});
  assert.equal(again.segments.get().length, 2);
  installIconsTogether(null, null)();
  installIconsTogether({}, {})();
  outlineWithFill({ type: "symbol" });
});

test("contract with the installed maplibre-gl: how a cut-up tile is drawn, and how outline and fill are mixed", () => {
  const draw = ml("webgl/draw/draw_symbol.ts"), bucket = ml("data/bucket/symbol_bucket.ts"), shader = ml("shaders/glsl/symbol_sdf.fragment.glsl");
  assert.match(bucket, /prepareSegment\(4 \* quads\.length, layoutVertexArray, indexArray, this\.canOverlap \? feature\.sortKey as number : undefined\)/);
  assert.match(draw, /if \(hasSortKey && bucket\.canOverlap\) \{[^]{0,400}segments: new SegmentVector\(\[segment\]\),\s*sortKey: segment\.sortKey/);
  assert.match(draw, /const haloWidthProperty = layer\.paint\.get\(isText \? 'text-halo-width' : 'icon-halo-width'\);\s*const haloWidth = haloWidthProperty\.constantOr\(null\) \?\? Infinity;/);
  assert.match(draw, /\|\| haloWidth > 1;/);
  assert.match(shader, /fragColor = color_alpha_out_text \+ \(1\. - color_alpha_out_text\.a\) \* color_alpha_out_halo;/);
  assert.match(ml("tile/tile.ts"), /upload\(context: Context\) \{\s*for \(const id in this\.buckets\) \{\s*const bucket = this\.buckets\[id\];\s*if \(bucket\.uploadPending\(\)\)/);
  assert.match(bucket, /sortFeatures\(angle: number\) \{\s*if \(!this\.sortFeaturesByY\) return;/);
  assert.match(ml("tile/tile_manager.ts"), /tile\.upload\(context\);/);
  assert.match(ml("data/array_types.g.ts"), /class StructArrayLayout3ui6 [^]{0,300}this\.uint16 = new Uint16Array\(this\.arrayBuffer\);/);
  assert.match(ml("data/array_types.g.ts"), /class TriangleIndexArray extends StructArrayLayout3ui6/);
});
