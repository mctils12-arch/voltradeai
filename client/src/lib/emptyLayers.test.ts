import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { BUCKET_TYPES, nothingIn, skipEmptyLayers } from "./emptyLayers.ts";
import { reuseTileMasks } from "./loadedMap.ts";

const ML = join(dirname(createRequire(import.meta.url).resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");

const coords = (...k: string[]) => k.map((key) => ({ key }));
const value = (v: number | object) => ({ constantOr: (d: number) => typeof v === "number" ? v : d });
const layer = (id: string, type = "line", o: { source?: string; paint?: Record<string, number | object>; hidden?: boolean } = {}) => ({
  id, type, source: o.source ?? "s", isHidden: () => !!o.hidden, isTileClipped: () => type === "line" || type === "fill",
  paint: { get: (n: string) => (o.paint && n in o.paint ? value(o.paint[n]) : value(1)) },
});

class Painter {
  drawn: string[] = []; masked: string[] = []; currentStencilSource?: string; _tileClippingMaskIDs: Record<string, number> = {}; transform = { zoom: 5 };
  style: { tileManagers: Record<string, { getTile(c: { key: string }): { buckets?: Record<string, unknown> } | undefined }> };
  constructor(tiles: Record<string, Record<string, Record<string, unknown> | undefined>>) {
    this.style = { tileManagers: Object.fromEntries(Object.entries(tiles).map(([s, t]) => [s, { getTile: (c: { key: string }) => c.key in t ? { buckets: t[c.key] } : undefined }])) };
  }
  // MapLibre's own first lines
  _renderTileClippingMasks(l: { source: string; isTileClipped(): boolean }, ids: { key: string }[] | undefined, _toTexture: boolean) {
    if (this.currentStencilSource === l.source || !l.isTileClipped() || !ids?.length) return;
    this.currentStencilSource = l.source; this._tileClippingMaskIDs = Object.fromEntries(ids.map((c, i) => [c.key, i + 1])); this.masked.push(l.source);
  }
  renderLayer(_p: unknown, _m: unknown, l: { id: string }, _c: unknown, _o: unknown) { this.drawn.push(l.id); }
  run(ls: ReturnType<typeof layer>[], ids: { key: string }[]) { for (const l of ls) { this._renderTileClippingMasks(l, ids, true); this.renderLayer(this, this.style.tileManagers[l.source], l, ids, {}); } }
}

test("a layer with nothing in the tiles at hand is passed over, and its mask with it", () => {
  const p = new Painter({ s: { a: {}, b: { two: {} } }, blank: { a: {}, b: {} } });
  const undo = skipEmptyLayers(p);
  p.run([layer("x", "fill", { source: "blank" }), layer("one"), layer("two"), layer("three")], coords("a", "b"));
  assert.deepEqual([p.drawn, p.masked], [["two"], ["s"]], "one mask, for the layer that is drawn");
  undo();
  p.drawn = []; p.masked = []; p.currentStencilSource = undefined;
  p.run([layer("x", "fill", { source: "blank" }), layer("one")], coords("a"));
  assert.deepEqual([p.drawn, p.masked], [["x", "one"], ["blank", "s"]]);
});

test("the mask of the layer that is drawn covers all its tiles, the empty ones too", () => {
  const p = new Painter({ s: { a: {}, b: { two: {} } } });
  skipEmptyLayers(p);
  p.run([layer("two")], coords("a", "b"));
  assert.deepEqual(Object.keys(p._tileClippingMaskIDs), ["a", "b"]);
});

test("photos, relief, backgrounds and the page's own drawings are never passed over", () => {
  const p = new Painter({ s: { a: {} } });
  skipEmptyLayers(p);
  const kinds = ["raster", "hillshade", "color-relief", "background", "custom", "heatmap", "something-new"];
  p.run(kinds.map((k) => layer(k, k)), coords("a"));
  assert.deepEqual(p.drawn, kinds);
  assert.ok(kinds.every((k) => !BUCKET_TYPES.has(k)));
});

test("anything unknown is drawn: a tile that isn't there, one without buckets, no tile list, no manager", () => {
  const l = layer("one"), of = (t: object | undefined) => ({ getTile: () => t });
  assert.equal(nothingIn(of({ buckets: {} }), l, coords("a")), true);
  assert.equal(nothingIn(of({ buckets: { one: {} } }), l, coords("a")), false);
  assert.equal(nothingIn(of({}), l, coords("a")), false);
  assert.equal(nothingIn(of(undefined), l, coords("a")), false);
  assert.equal(nothingIn({}, l, coords("a")), false);
  assert.equal(nothingIn(undefined, l, coords("a")), false);
  assert.equal(nothingIn(of({ buckets: {} }), l, undefined), false);
  const p = new Painter({ s: { a: {} } });
  skipEmptyLayers(p);
  p.renderLayer(p, p.style.tileManagers.s, layer("one"), [], {});
  assert.deepEqual(p.drawn, ["one"], "no tiles at all: MapLibre's own check answers");
});

test("no mask for a hidden or fully see-through layer; its settings may still differ by feature", () => {
  const full = { a: { h: {}, z: {}, w: {}, f: {}, d: {} } };
  const p = new Painter({ s: full, t: full });
  skipEmptyLayers(p);
  const mask = (l: ReturnType<typeof layer>) => { p.masked = []; p.currentStencilSource = undefined; p._renderTileClippingMasks(l, coords("a"), true); return p.masked.length; };
  assert.equal(mask(layer("h", "line", { hidden: true })), 0);
  assert.equal(mask(layer("z", "line", { paint: { "line-opacity": 0 } })), 0);
  assert.equal(mask(layer("w", "line", { paint: { "line-width": 0 } })), 0);
  assert.equal(mask(layer("f", "fill", { paint: { "fill-opacity": 0 } })), 0);
  assert.equal(mask(layer("d", "line", { paint: { "line-opacity": {}, "line-width": {} } })), 1, "worked out per feature");
  assert.equal(mask(layer("f", "fill", { paint: { "line-opacity": 0 } })), 1, "another kind's setting");
  assert.equal(mask(layer("d", "line")), 1);
});

test("works on top of the mask that is kept between sources, and comes off again", () => {
  const p = new Painter({ s: { a: { one: {} } }, t: { a: {} }, u: { a: { three: {} } } });
  const u1 = reuseTileMasks(p), u2 = skipEmptyLayers(p);
  p.run([layer("one"), layer("two", "line", { source: "t" }), layer("three", "line", { source: "u" })], coords("a"));
  assert.deepEqual([p.drawn, p.masked], [["one", "three"], ["s"]]);
  u2(); u1();
  assert.equal(p.renderLayer, Painter.prototype.renderLayer);
  const other = {};
  skipEmptyLayers(other)();
  assert.deepEqual(other, {}, "another MapLibre: nothing is touched");
});

test("MapLibre: each of these kinds passes over a tile without a bucket before it draws", () => {
  for (const [file, name] of [["fill", "drawFillTiles"], ["line", "drawLine"], ["circle", "drawCircles"], ["fill_extrusion", "drawExtrusionTiles"], ["symbol", "drawLayerSymbols"]]) {
    const src = ml(`webgl/draw/draw_${file}.ts`), at = src.search(new RegExp(`function ${name}\\(`));
    assert.ok(at > 0, name);
    const before = src.slice(at, src.indexOf("tile.getBucket(layer)", at));
    assert.ok(before.length > 100 && before.length < 4000, name);
    assert.doesNotMatch(before, /useProgram|\.draw\(|gl\.(clear|bind|activeTexture|enable)/, name);
    assert.match(src.slice(src.indexOf("tile.getBucket(layer)", at)), /^[^\n]*\n(?:\s*\n)*\s*if \(!bucket/, name);
  }
  assert.match(ml("tile/tile.ts"), /getBucket\(layer: StyleLayer\) \{\s*return this\.buckets\[layer\.id\];/);
  const line = ml("webgl/draw/draw_line.ts"), fill = ml("webgl/draw/draw_fill.ts");
  assert.match(line, /if \(opacity\.constantOr\(1\) === 0 \|\| width\.constantOr\(1\) === 0\) return;/);
  assert.match(fill, /if \(opacity\.constantOr\(1\) === 0\) \{\s*return;/);
  assert.match(ml("render/painter.ts"), /renderLayer\([^)]*\) \{\s*if \(layer\.isHidden\(this\.transform\.zoom\)\) return;/);
  assert.match(ml("webgl/render_to_texture.ts"), /painter\._renderTileClippingMasks\(layer, coords, true\);\s*painter\.renderLayer\(painter,/);
});
