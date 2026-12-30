// loadedMap.test.ts — the cost of a frame once every layer has loaded.
// Where MapLibre's own classes can be imported they are used, so these compare
// with the installed library and not with a copy of it.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  drapeDrapedOnly, drawActiveLayersOnly, installLoadedMap, letPagePaintFirst, layersToDraw, rememberLabelTiles, rememberTileOrder, reuseTileMasks,
  styleActiveLayersOnly, terrainDataOnce, terrainTileMatches, tilesTouch, uploadHeightsOnce, writeChangedLabels,
} from "./loadedMap.ts";

import { installTerrainCoordCache } from "./terrainCoordCache.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const load = (p: string): Promise<any> => import(join(ML, p));
const datamap = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../pages/datamap.tsx"), "utf8");

// ── A. terrain bookkeeping ──────────────────────────────────────────────────

test("tilesTouch: same tile, parent or child", () => {
  const c = (z: number, x: number, y: number) => ({ z, x, y });
  assert.equal(tilesTouch(c(3, 2, 5), c(3, 2, 5)), true);
  assert.equal(tilesTouch(c(5, 9, 21), c(3, 2, 5)), true);
  assert.equal(tilesTouch(c(3, 2, 5), c(5, 9, 21)), true);
  assert.equal(tilesTouch(c(3, 2, 5), c(3, 2, 4)), false);
  assert.equal(tilesTouch(c(5, 12, 21), c(3, 2, 5)), false);
});

test("terrain: a map tile is matched with the terrain tiles it touches, once while those stay", () => {
  const id = (z: number, x: number, y: number) => ({ key: `${z}/${x}/${y}`, canonical: { z, x, y } });
  let looked = 0;
  class Manager {
    _tiles: Record<string, { tileID: ReturnType<typeof id> }> = {};
    _renderableTilesKeys: string[] = [];
    set(...ids: ReturnType<typeof id>[]) { for (const t of ids) this._tiles[t.key] = { tileID: t }; this._renderableTilesKeys = ids.map((t) => t.key); }
    // the shape of MapLibre's: one entry for each terrain tile that touches
    _getTerrainCoordsForRegularTile(tile: ReturnType<typeof id>) {
      const out: Record<string, unknown> = {};
      for (const key of this._renderableTilesKeys) { looked++; if (tilesTouch(this._tiles[key].tileID.canonical, tile.canonical)) out[key] = tile.key; }
      return out;
    }
  }
  const m = new Manager();
  m.set(id(3, 2, 5), id(3, 3, 5), id(3, 2, 4));
  const stock = m._getTerrainCoordsForRegularTile(id(5, 9, 21));
  const undo = terrainTileMatches(m);
  looked = 0;
  assert.deepEqual(m._getTerrainCoordsForRegularTile(id(5, 9, 21)), stock);
  assert.equal(looked, 1, "only the terrain tile it touches");
  m._renderableTilesKeys = [...m._renderableTilesKeys]; // a new array each frame, same tiles
  m._getTerrainCoordsForRegularTile(id(5, 9, 21));
  assert.equal(looked, 1, "remembered");
  m.set(id(4, 4, 10), id(4, 5, 10));
  assert.deepEqual(Object.keys(m._getTerrainCoordsForRegularTile(id(5, 9, 21))), ["4/4/10"], "new terrain tiles, new answer");
  undo();
  assert.equal(Object.keys(m._getTerrainCoordsForRegularTile(id(5, 9, 21))).length, 1);
  terrainTileMatches(null)();
});

test("terrain: together with the 3D terrain's own memory of this (terrainCoordCache) the answers stay MapLibre's", () => {
  const id = (z: number, x: number, y: number) => ({ key: `${z}/${x}/${y}`, canonical: { z, x, y } });
  const ground = [[id(3, 2, 5), id(3, 3, 5)], [id(4, 4, 10), id(4, 5, 10)], [id(3, 2, 5), id(3, 3, 5)]];
  const asked = [id(5, 9, 21), id(3, 3, 5), id(2, 1, 2), id(5, 0, 0)];
  // terrain goes on and off, so either of the two can be the first to attach
  for (const order of ["cache first", "class first"]) {
    class Manager {
      _tiles: Record<string, { tileID: ReturnType<typeof id> }> = {};
      _renderableTilesKeys: string[] = [];
      set(ids: ReturnType<typeof id>[]) { this._tiles = Object.fromEntries(ids.map((t) => [t.key, { tileID: t }])); this._renderableTilesKeys = ids.map((t) => t.key); }
      _getTerrainCoordsForRegularTile(tile: ReturnType<typeof id>) {
        const out: Record<string, unknown> = {};
        for (const key of this._renderableTilesKeys) if (tilesTouch(this._tiles[key].tileID.canonical, tile.canonical)) out[key] = tile.key;
        return out;
      }
    }
    const plain = Manager.prototype._getTerrainCoordsForRegularTile;
    const m = new Manager();
    let undo = () => {};
    if (order === "class first") undo = terrainTileMatches(m);
    installTerrainCoordCache(m);
    if (order === "cache first") undo = terrainTileMatches(m);
    for (const g of ground) {
      m.set(g);
      for (let frame = 0; frame < 2; frame++) for (const t of asked) assert.deepEqual(m._getTerrainCoordsForRegularTile(t), plain.call(m, t), `${order} ${t.key}`);
    }
    undo();
  }
});

// ── B and C. layers without a tile ──────────────────────────────────────────

function styleRig() {
  const calls: string[] = [];
  class Layer {
    paint: unknown = {};
    evaluated = -1;
    constructor(public id: string, public type: string, public source?: string) {}
    recalculate(p: { zoom: number }) { this.evaluated = p.zoom; calls.push(this.id); }
  }
  const tiles: Record<string, Record<string, object>> = { a: { t: {} }, b: {}, c: { t: {} } };
  const mgr = (id: string) => ({ _inViewTiles: { get _tiles() { return tiles[id]; }, getAllIds: () => Object.keys(tiles[id]), getTileById: () => undefined } });
  const style = {
    _order: ["bg", "a1", "c1", "b1", "model"],
    _layers: { bg: new Layer("bg", "background"), a1: new Layer("a1", "fill", "a"), b1: new Layer("b1", "symbol", "b"), c1: new Layer("c1", "line", "c"), model: new Layer("model", "custom") } as Record<string, Layer>,
    tileManagers: { a: mgr("a"), b: mgr("b"), c: mgr("c") },
    update(p: { zoom: number }) { for (const id in this._layers) this._layers[id].recalculate(p); },
    _updateSources() { /* tiles come and go here */ },
  };
  return { style, tiles, calls, Layer };
}

test("draw: the painter gets the layers with a tile in view, in order, and the full order is back after", () => {
  const { style, tiles } = styleRig();
  let seen: string[] = [];
  const painter = { render(s: { _order: string[] }) { seen = [...s._order]; } };
  const undo = drawActiveLayersOnly({ painter });
  const order = style._order;
  painter.render(style);
  assert.deepEqual(seen, ["bg", "a1", "c1", "model"]);
  assert.equal(style._order, order);
  tiles.b.t = {};
  painter.render(style);
  assert.deepEqual(seen, order, "a tile arrives, the layer is drawn in the same frame");
  undo();
  delete tiles.b.t;
  painter.render(style);
  assert.deepEqual(seen, order, "undone");
});

test("draw: a layer added or removed by a custom layer's draw is kept, and an error leaves the order whole", () => {
  const { style, Layer } = styleRig();
  const painter = { act: (_s: typeof style) => undefined as void, render(s: typeof style) { this.act(s); } };
  drawActiveLayersOnly({ painter });
  painter.act = (s) => { s._layers.d1 = new Layer("d1", "fill", "a"); s._order.push("d1"); };
  painter.render(style);
  assert.deepEqual(style._order, ["bg", "a1", "c1", "b1", "model", "d1"]);
  painter.act = (s) => { s._order.splice(s._order.indexOf("a1"), 1); };
  painter.render(style);
  assert.deepEqual(style._order, ["bg", "c1", "b1", "model", "d1"]);
  painter.act = () => { throw new Error("x"); };
  assert.throws(() => painter.render(style));
  assert.deepEqual(style._order, ["bg", "c1", "b1", "model", "d1"]);
});

test("draw: the ground pictures keep their numbers whatever is in view", () => {
  type L = { id: string; type: string; source?: string; isHidden?(): boolean };
  const make = (spec: string) => { // "f:a s:b l:c" = type:source; upper case = hidden
    const layers: Record<string, L> = {}, order: string[] = [];
    spec.split(" ").forEach((p, i) => { const [t, src] = p.split(":"); const id = `${p}${i}`; order.push(id);
      layers[id] = { id, type: { f: "fill", l: "line", s: "symbol", c: "circle", b: "background" }[t.toLowerCase()] as string, source: src, isHidden: () => t !== t.toLowerCase() }; });
    return { layers, order };
  };
  const draped = (l: L) => l.type === "fill" || l.type === "line" || l.type === "background";
  /** as render_to_texture.ts: a new stack where a draped layer follows one that is not */
  const stacks = (order: string[], layers: Record<string, L>) => {
    const out: string[][] = []; let prev = false;
    for (const id of order) { const l = layers[id]; if (l.isHidden?.()) continue; if (draped(l)) { if (!prev) out.push([]); out[out.length - 1].push(id); } prev = draped(l); }
    return out;
  };
  for (const spec of ["b f:a l:b s:c c:d", "f:a s:b f:c s:d l:e s:f", "s:a f:b s:c", "f:a S:b f:c F:d s:e l:f", "s:a c:b", "f:a l:b"]) {
    const { layers, order } = make(spec);
    const sources = [...new Set(order.map((id) => layers[id].source).filter(Boolean))] as string[];
    for (let mask = 0; mask < 2 ** sources.length; mask++) {
      const on = (l: L) => !l.source || !!(mask & (1 << sources.indexOf(l.source)));
      const got = layersToDraw(order, layers, on as never, 4);
      const want = stacks(order, layers), have = stacks(got, layers);
      assert.equal(have.length, want.length, `${spec} ${mask}`);
      want.forEach((s, i) => assert.deepEqual(have[i].filter((id) => on(layers[id])), s.filter((id) => on(layers[id])), `${spec} ${mask}`));
      assert.deepEqual(got.filter((id) => on(layers[id])), order.filter((id) => on(layers[id])), "nothing in view is left out, order kept");
      assert.equal(new Set(got).size, got.length);
    }
  }
  const { layers, order } = make("b f:a l:b l:b l:b s:c s:c c:d");
  assert.equal(layersToDraw(order, layers, ((l: L) => !l.source || l.source === "a") as never).length, 2, "the page's order: nothing extra");
});

test("style: a paint change out of view fades to its end, so the map can come to rest", () => {
  const { style } = styleRig();
  let left = 0;
  const b1 = style._layers.b1 as unknown as { evaluated: number; recalculate(p: { zoom: number }): void; hasTransition(): boolean };
  const own = Object.getPrototypeOf(b1).recalculate;
  Object.setPrototypeOf(b1, Object.create(Object.getPrototypeOf(b1), { recalculate: { writable: true, value(p: { zoom: number }) { own.call(this, p); if (left) left--; } }, hasTransition: { value: () => left > 0 } }));
  const s = style as typeof style & { _updatedPaintProps: Record<string, boolean> };
  s._updatedPaintProps = {};
  const stock = style.update;
  style.update = function (p) { s._updatedPaintProps = {}; stock.call(this, p); }; // as _resetUpdates
  styleActiveLayersOnly({ style });
  s._updatedPaintProps = { b1: true };
  left = 3;
  for (let i = 0; i < 3; i++) style.update({ zoom: 4 });
  assert.equal(left, 0);
  style.update({ zoom: 7 });
  assert.equal(b1.evaluated, 4, "left alone again after");
});

test("style: a layer without a tile is evaluated when it gets one, with the latest values, before it is used", () => {
  const { style, tiles, calls } = styleRig();
  const undo = styleActiveLayersOnly({ style });
  style.update({ zoom: 4 });
  assert.deepEqual(calls, ["bg", "a1", "c1", "model"]);
  style.update({ zoom: 5 });
  style._updateSources();
  assert.equal(style._layers.b1.evaluated, -1, "still nothing in view");
  tiles.b.t = {};
  style._updateSources();
  assert.equal(style._layers.b1.evaluated, 5);
  calls.length = 0;
  style._updateSources();
  assert.deepEqual(calls, [], "once");
  delete tiles.b.t;
  style.update({ zoom: 6 });
  undo();
  assert.equal(style._layers.b1.evaluated, 6, "nothing is left behind when undone");
  assert.equal(Object.prototype.hasOwnProperty.call(style._layers.b1, "recalculate"), false);
});

test("style: a layer that was never evaluated is, tile or not", () => {
  const { style } = styleRig();
  style._layers.b1.paint = undefined;
  styleActiveLayersOnly({ style });
  style.update({ zoom: 4 });
  assert.equal(style._layers.b1.evaluated, 4);
});

// ── D. height pictures ──────────────────────────────────────────────────────

test("heights: one upload per height picture; a new neighbour, a new texture or another picture uploads again", async () => {
  const { DEMData } = await load("data/dem_data.ts");
  const dem = () => new DEMData("u", { width: 4, height: 4, data: new Uint8ClampedArray(64) }, "mapbox");
  let uploads = 0;
  class Texture { texture: unknown = {}; update(_image: unknown, _o?: unknown, _p?: unknown) { uploads++; } }
  const tile = { dem: dem(), demTexture: new Texture() };
  const undo = uploadHeightsOnce(tile);
  const draw = () => tile.demTexture.update(tile.dem.getPixels(), { premultiply: false });
  draw(); draw(); draw();
  assert.equal(uploads, 1);
  tile.dem.backfillBorder(dem(), 1, 0);
  draw(); draw();
  assert.equal(uploads, 2, "the border was rewritten in place");
  tile.demTexture.update({ width: 1 });
  draw();
  assert.equal(uploads, 4, "the texture held something else in between");
  tile.demTexture.texture = {};
  draw();
  assert.equal(uploads, 5, "a new graphics texture");
  tile.dem = dem();
  draw();
  assert.equal(uploads, 6);
  undo();
  draw(); draw();
  assert.equal(uploads, 8);
});

// ── E. tile order, on MapLibre's own InViewTiles ────────────────────────────

test("tile order: the same answers as MapLibre through a random run of tiles, fades, bearings and world wraps", async () => {
  const { InViewTiles } = await load("tile/tile_manager_in_view_tiles.ts");
  const { OverscaledTileID } = await load("tile/tile_id.ts");
  const stock = InViewTiles.prototype.getRenderableIds;
  class Manager {
    _inViewTiles = new InViewTiles();
    // as MapLibre's: the bearing is the camera's
    transform = { bearingInRadians: 0 };
    get bearing() { return this.transform.bearingInRadians; } set bearing(b: number) { this.transform.bearingInRadians = b; }
    getRenderableIds(s?: boolean): string[] { return this._inViewTiles.getRenderableIds(this.transform?.bearingInRadians, s); }
    getVisibleCoordinates(s?: boolean): object[] { return this.getRenderableIds(s).map((id) => this._inViewTiles.getTileById(id).tileID); }
  }
  const m = new Manager();
  const order = rememberTileOrder(m);
  assert.notEqual(InViewTiles.prototype.getRenderableIds, stock);
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  let kept = 0; const others = new Set<object>();
  const newTile = () => { const z = 3 + Math.floor(rnd() * 3), n = 2 ** z;
    const t = { tileID: new OverscaledTileID(z, 0, z, Math.floor(rnd() * n), Math.floor(rnd() * n)), ok: true, fading: false, isRenderable(s?: boolean) { return this.ok && (!!s || !this.fading); } };
    return t; };
  try {
    for (let i = 0; i < 3000; i++) {
      const all = m._inViewTiles.getAllTiles(), t = all[Math.floor(rnd() * all.length)], r = rnd();
      if (r < 0.2) { const x = newTile(); m._inViewTiles.setTile(x.tileID.key, x); }
      else if (r < 0.35 && t) m._inViewTiles.deleteTileById(t.tileID.key);
      else if (r < 0.45 && t) t.ok = !t.ok;
      else if (r < 0.55 && t) t.fading = !t.fading;
      else if (r < 0.57) m.bearing = rnd() < 0.5 ? 0 : rnd() < 0.5 ? 1e-9 : rnd() * 6; // rows level with the screen, and a hair off
      else if (r < 0.75) m.bearing += (rnd() - 0.5) * 0.05; // a small turn, as while flying
      else if (r < 0.76) m._inViewTiles.handleWrapJump(rnd() < 0.5 ? 1 : -1);
      if (rnd() < 0.5) assert.deepEqual(m._inViewTiles.getAllTiles(), Object.values(m._inViewTiles._tiles)); // others ask for the plain list too
      for (const s of [undefined, true]) {
        const want = stock.call(m._inViewTiles, m.bearing, s);
        assert.deepEqual(m._inViewTiles.getRenderableIds(m.bearing, s), want);
        assert.deepEqual(m.getVisibleCoordinates(s).map((c) => (c as { key: string }).key), want);
      }
      // a round of label placement: the list of the tiles, nearest zoom first, as style._updatePlacement writes it
      const labelTiles = () => m.getRenderableIds(true).map((id) => m._inViewTiles.getTileById(id)).sort((a, b) => (b.tileID.overscaledZ - a.tileID.overscaledZ) || (a.tileID.isLessThan(b.tileID) ? -1 : 1));
      const listed = labelTiles(), given = order.placing(labelTiles);
      assert.ok(given.length === listed.length && given.every((t, k) => t === listed[k]), `list ${i}`);
      assert.equal(order.placing(labelTiles), given, "made once");
      if (i % 3 === 0) { m.bearing += 1; if (order.placing(labelTiles) === given) kept++; m.bearing -= 1; } else if (given.length) others.add(given);
    }
    assert.equal(kept, 1000, "a turn of the map leaves the list alone");
    assert.ok(others.size > 500, "and a tile that came, went or changed makes a new one");
    m._inViewTiles.getRenderableIds().length = 0;
    assert.ok(m._inViewTiles.getRenderableIds(0, true).length > 0, "callers get a copy");
    const list = m.getVisibleCoordinates(true); list.reverse(); list.length = 1;
    assert.ok(m.getVisibleCoordinates(true).length > 1, "of the places too");
    assert.match(ml("tile/tile_manager.ts"), /getRenderableIds\(symbolLayer\?: boolean\): string\[\] \{\s*return this\._inViewTiles\.getRenderableIds\(this\.transform\?\.bearingInRadians, symbolLayer\);/);
  } finally { order.restore(); }
  assert.equal(InViewTiles.prototype.getRenderableIds, stock);
});

test("tile order: a small turn of the map sorts nothing again", async () => {
  const { InViewTiles } = await load("tile/tile_manager_in_view_tiles.ts");
  const { OverscaledTileID } = await load("tile/tile_id.ts");
  const m = Object.create({ getRenderableIds() { return []; }, getVisibleCoordinates() { return []; } });
  m._inViewTiles = new InViewTiles();
  for (let i = 0; i < 12; i++) { const z = 4 + (i & 1), tileID = new OverscaledTileID(z, 0, z, i % 4, i >> 2); m._inViewTiles.setTile(tileID.key, { tileID, isRenderable: () => true }); }
  const order = rememberTileOrder(m), sort = Array.prototype.sort;
  let sorted = 0;
  Array.prototype.sort = function (this: unknown[], ...a) { sorted++; return sort.apply(this, a as never); } as typeof sort;
  try {
    m._inViewTiles.getRenderableIds(0.1, true);
    assert.equal(sorted, 1);
    for (let i = 1; i < 10; i++) m._inViewTiles.getRenderableIds(0.1 + i * 0.01, true);
    assert.equal(sorted, 1);
    m._inViewTiles.getRenderableIds(2, true);
    assert.equal(sorted, 2, "turned round: another order");
  } finally { Array.prototype.sort = sort; order.restore(); }
});

test("tile order: held from placement to the end of the draw, dropped when a tile is added", async () => {
  const { InViewTiles } = await load("tile/tile_manager_in_view_tiles.ts");
  const { OverscaledTileID } = await load("tile/tile_id.ts");
  let asked = 0;
  const tile = (x: number) => ({ tileID: new OverscaledTileID(4, 0, 4, x, 3), isRenderable: () => { asked++; return true; } });
  const m = Object.create({ getRenderableIds(s?: boolean) { return this._inViewTiles.getRenderableIds(0, s); }, getVisibleCoordinates() { return []; } });
  m._inViewTiles = new InViewTiles();
  const order = rememberTileOrder(m);
  try {
    const a = tile(1), b = tile(2);
    m._inViewTiles.setTile(a.tileID.key, a);
    m.getRenderableIds();
    order.hold();
    m.getRenderableIds();
    asked = 0;
    m.getRenderableIds(); m.getVisibleCoordinates(); m.getRenderableIds();
    assert.equal(asked, 0);
    m._inViewTiles.setTile(b.tileID.key, b);
    assert.equal(m.getRenderableIds().length, 2);
    order.release();
    asked = 0;
    m.getRenderableIds();
    assert.ok(asked > 0, "checked again outside a frame");
  } finally { order.restore(); }
  rememberTileOrder(null).restore();
  rememberTileOrder({}).hold();
});

// ── F and G. labels, on MapLibre's own index and placement ──────────────────

async function labelRig(tilesSpec: { z: number; x: number; y: number; labels: number[] }[]) {
  const { CrossTileSymbolIndex } = await load("symbol/cross_tile_symbol_index.ts");
  const { Placement } = await load("symbol/placement.ts");
  const { OverscaledTileID } = await load("tile/tile_id.ts");
  const layer = { id: "L", layout: { get: () => false }, _unevaluatedLayout: { hasValue: (_n: string) => false } };
  const bucketOf = (labels: number[]) => {
    const inst = labels.map((k, i) => ({ key: `k${k}`, crossTileID: 0, anchorX: k * 100, anchorY: 0, numIconVertices: 4, numHorizontalGlyphVertices: 0, numVerticalGlyphVertices: 0, placedIconSymbolIndex: i, verticalPlacedIconSymbolIndex: -1 }));
    const data: number[] = [];
    return {
      bucketInstanceId: 0, layerIds: ["L"], layers: [layer], written: 0, out: data,
      symbolInstances: { length: inst.length, get: (i: number) => inst[i] },
      hasTextData: () => false, hasIconData: () => true, hasIconCollisionBoxData: () => false, hasTextCollisionBoxData: () => false,
      sortFeatures() { /* */ },
      text: { opacityVertexArray: { length: 0 }, layoutVertexArray: { length: 0 } },
      icon: {
        hasVisibleVertices: false, placedSymbolArray: { get: () => ({ hidden: 0 }) }, layoutVertexArray: { length: inst.length * 16 },
        opacityVertexArray: { length: 0, clear() { this.length = 0; data.length = 0; }, emplaceBack(v: number) { data.push(v); this.length += 4; } },
      },
    };
  };
  const tiles = tilesSpec.map((s) => {
    const b = bucketOf(s.labels);
    return { tileID: new OverscaledTileID(s.z, 0, s.z, s.x, s.y), buckets: { L: b }, latestFeatureIndex: {}, collisionBoxArray: null, getBucket(_l: unknown) { return this.buckets.L; } };
  });
  const index = new CrossTileSymbolIndex();
  const style = { placement: undefined as unknown, crossTileSymbolIndex: index };
  // a round of placement: which labels are shown, by their id across tiles
  const round = (prev: unknown, now: number, shown: (id: number) => boolean) => {
    const p = Object.create(Placement.prototype);
    Object.assign(p, {
      transform: { zoom: 4, bearingInRadians: 0 }, prevPlacement: prev, placements: {}, opacities: {}, variableOffsets: {}, placedOrientations: {},
      retainedQueryData: {}, collisionCircleArrays: {}, collisionBoxArrays: new Map(), fadeDuration: 300, zoomAtLastRecencyCheck: 4, stale: false,
    });
    for (const t of tiles) for (let i = 0; i < t.buckets.L.symbolInstances.length; i++) {
      const id = t.buckets.L.symbolInstances.get(i).crossTileID;
      p.placements[id] = { text: false, icon: shown(id), skipFade: false };
    }
    p.commit(now);
    style.placement = p;
    return p;
  };
  return { layer, tiles, index, style, round, bucketOf, Placement };
}

test("label index: tiles of the last frame are left alone; a new tile, new contents or a world wrap are not", async () => {
  const r = await labelRig([{ z: 4, x: 1, y: 3, labels: [1, 2] }, { z: 4, x: 2, y: 3, labels: [3] }]);
  let looked = 0;
  const stock = r.index.addLayer.bind(r.index);
  r.index.addLayer = function (...a: unknown[]) { looked++; return stock(...a); };
  const undo = rememberLabelTiles({ style: { crossTileSymbolIndex: r.index } }), kept = r.index.layerIndexes;
  const run = (tiles = r.tiles, lng = -90) => r.index.addLayer(r.layer, [...tiles], lng);
  assert.equal(run(), true);
  assert.equal(run(), false);
  assert.equal(run(undefined, -91), false);
  assert.equal(looked, 1);
  assert.equal(r.index.layerIndexes.L.lng, -91, "keeps following the centre");
  r.tiles[1].buckets = { L: r.bucketOf([3, 4]) };
  assert.equal(run(), true, "a tile was rebuilt");
  assert.equal(run([r.tiles[0]]), true, "a tile left");
  run([r.tiles[0]], 269);
  assert.equal(looked, 4, "one world further");
  // an index of a layer that is gone goes with it, whatever was asked before
  const order = ["other", "L"], has = () => Object.keys(r.index.layerIndexes).join();
  r.index.pruneUnusedLayers(order); r.index.pruneUnusedLayers(order);
  assert.equal(has(), "L");
  order.pop();
  r.index.pruneUnusedLayers(order);
  assert.equal(has(), "");
  order.push("L"); r.index.pruneUnusedLayers(order); run();
  assert.equal(has(), "L");
  assert.equal(r.index.layerIndexes, kept);
  looked = 0;
  undo();
  run(); run();
  assert.equal(looked, 2);
});

test("labels: written tiles are identical to MapLibre's through rounds of fades, and settled tiles are not rewritten", async () => {
  const spec = [
    { z: 4, x: 1, y: 3, labels: [1, 2, 3] }, { z: 4, x: 2, y: 3, labels: [11, 12] },
    { z: 3, x: 1, y: 1, labels: [21, 22, 1] }, // another zoom, as while tiles load
  ];
  for (const zooms of ["one", "two"]) {
    const s = zooms === "one" ? spec.slice(0, 2) : spec;
    const run = async (patched: boolean) => {
      const r = await labelRig(s);
      r.index.addLayer(r.layer, r.tiles, -90);
      let writes = 0;
      const own = r.Placement.prototype.updateBucketOpacities;
      r.Placement.prototype.updateBucketOpacities = function (...a: unknown[]) { writes++; return own.apply(this, a); };
      let p = r.round(null, 1000, () => true);
      const undo = patched ? writeChangedLabels(r.style) : () => undefined;
      const out: number[][][] = [], perRound: number[] = [];
      let seed = 3;
      try {
        for (let i = 0; i < 40; i++) {
          if (i) p = r.round(p, 1000 + i * 100, (id) => i > 30 || i < 10 || (id * 7 + seed) % 5 !== 0);
          if (i % 6 === 0) seed++;
          writes = 0;
          p.updateLayerOpacities(r.layer, r.tiles);
          perRound.push(writes);
          out.push(r.tiles.map((t) => [...t.buckets.L.out]));
          if (i === 20) { // a tile is rebuilt
            r.tiles[1].buckets = { L: r.bucketOf([11, 13]) };
            assert.equal(r.index.addLayer(r.layer, r.tiles, -90), true);
          }
        }
      } finally { undo(); r.Placement.prototype.updateBucketOpacities = own; }
      return { out, perRound };
    };
    const a = await run(false), b = await run(true);
    assert.deepEqual(b.out, a.out, zooms);
    assert.equal(a.perRound[9], s.length);
    assert.equal(b.perRound[9], 0, "all shown and settled");
    assert.equal(b.perRound[39], 0);
    assert.ok(b.perRound.reduce((x, y) => x + y) < a.perRound.reduce((x, y) => x + y));
  }
});

// ── H, I, J. drawing ────────────────────────────────────────────────────────

test("terrain look-up: once per tile within a draw, fresh outside it and when the depth picture is made", () => {
  let n = 0;
  class Terrain { _fboDepthTexture: unknown = null; getTerrainData(t: { key: string }) { return { t: t.key, n: ++n, depth: this._fboDepthTexture }; } }
  const t = new Terrain();
  const once = terrainDataOnce(t);
  const get = (key: string) => t.getTerrainData({ key }) as { n: number; depth: unknown };
  get("a"); get("a");
  assert.equal(n, 2);
  once.drawing(() => {
    assert.equal(get("a"), get("a"));
    assert.notEqual(get("a"), get("b"));
    assert.equal(n, 4);
    t._fboDepthTexture = {};
    assert.equal(get("a").depth, t._fboDepthTexture);
  });
  assert.throws(() => once.drawing(() => { throw new Error("x"); }));
  const before = n;
  get("a"); get("a");
  assert.equal(n, before + 2);
  once.restore();
  assert.equal(terrainDataOnce(null).drawing(() => 5), 5);
});

test("tile masks: used again for the same tiles, drawn for others or when the painter forgot the mask", () => {
  let drawn = 0;
  const p = {
    currentStencilSource: undefined as string | undefined, _tileClippingMaskIDs: {} as Record<string, number>,
    _renderTileClippingMasks(layer: { source: string; isTileClipped(): boolean }, ids: { key: string }[] | undefined, _t: boolean) {
      if (this.currentStencilSource === layer.source || !layer.isTileClipped() || !ids?.length) return;
      drawn++; this.currentStencilSource = layer.source; this._tileClippingMaskIDs = Object.fromEntries(ids.map((i, k) => [i.key, k]));
    },
  };
  const undo = reuseTileMasks(p);
  const l = (source: string, clipped = true) => ({ source, isTileClipped: () => clipped });
  const ids = (...k: string[]) => k.map((key) => ({ key }));
  p._renderTileClippingMasks(l("a"), ids("1", "2"), true);
  p._renderTileClippingMasks(l("b"), ids("2", "1"), true);
  assert.deepEqual([drawn, p.currentStencilSource], [1, "b"]);
  p._renderTileClippingMasks(l("c"), ids("1"), true);
  assert.equal(drawn, 2, "fewer tiles");
  p._renderTileClippingMasks(l("d"), ids("3"), true);
  assert.equal(drawn, 3);
  p.currentStencilSource = undefined; // another ground tile, or something else wrote there
  p._renderTileClippingMasks(l("e"), ids("3"), true);
  assert.equal(drawn, 4);
  p._renderTileClippingMasks(l("f", false), ids("3"), true);
  assert.equal(p.currentStencilSource, "e", "a layer that needs no mask does not claim it");
  undo();
  p._renderTileClippingMasks(l("g"), ids("3"), true);
  assert.equal(drawn, 5);
});

test("ground picture: prepared from the sources of fills, lines and pictures only", () => {
  let got: string[] = [], zoomSeen = 0, layersSeen: unknown;
  class R { prepareForRender(style: { tileManagers: object; _layers: object }, zoom: number) { got = Object.keys(style.tileManagers); zoomSeen = zoom; layersSeen = style._layers; } }
  const r = new R();
  const undo = drapeDrapedOnly(r);
  const style = {
    _order: ["bg", "f", "s", "l", "s2"], tileManagers: { a: {}, b: {}, c: {}, unused: {} },
    _layers: { bg: { id: "bg", type: "background" }, f: { id: "f", type: "fill", source: "a" }, s: { id: "s", type: "symbol", source: "b" }, l: { id: "l", type: "line", source: "c" }, s2: { id: "s2", type: "circle", source: "c" } },
  };
  r.prepareForRender(style, 4);
  assert.deepEqual([got, zoomSeen], [["a", "c"], 4]);
  assert.equal(layersSeen, style._layers);
  assert.deepEqual(Object.keys(style.tileManagers), ["a", "b", "c", "unused"], "the style itself is untouched");
  undo();
  r.prepareForRender(style, 4);
  assert.equal(got.length, 4);
});

// ── K. a panel over a busy map ──────────────────────────────────────────────

/** MapLibre's own triggerRepaint / resize / redraw rule for `_frameRequest` */
function framedMap() {
  const m = { drawn: 0, _frameRequest: null as AbortController | null,
    triggerRepaint() { if (!m._frameRequest) m._frameRequest = new AbortController(); },
    frame() { if (m._frameRequest && !m._frameRequest.signal.aborted) { m._frameRequest = null; m.drawn++; } } };
  return m;
}

test("K: the map leaves one refresh to the page, then draws again", () => {
  const m = framedMap(), queue: (() => void)[] = [];
  const refresh = () => queue.splice(0).forEach((f) => f());
  m.triggerRepaint();
  const waiting = m._frameRequest!;
  letPagePaintFirst(m, (f) => queue.push(f));
  assert.ok(waiting.signal.aborted, "the frame that was waiting is called off");
  const held = m._frameRequest;
  m.triggerRepaint();
  assert.equal(m._frameRequest, held, "whatever moves the map asks for no frame meanwhile");
  refresh();
  assert.equal(m._frameRequest, held, "the panel is painted after this one");
  refresh();
  assert.ok(m._frameRequest && m._frameRequest !== held, "and the map asks for its frame again");
  m.frame();
  assert.equal(m.drawn, 1);
});

test("K: a resize, a removal or a second tap in between is not undone, and the map always goes on", () => {
  const m = framedMap(), queue: (() => void)[] = [];
  const refresh = () => queue.splice(0).forEach((f) => f());
  letPagePaintFirst(m, (f) => queue.push(f));
  m._frameRequest!.abort(); m._frameRequest = null; // what MapLibre does in resize(), redraw() and remove()
  refresh(); refresh();
  assert.equal(m._frameRequest, null, "nothing asked for on a map that was removed");
  letPagePaintFirst(m, (f) => queue.push(f));
  letPagePaintFirst(m, (f) => queue.push(f));
  refresh(); refresh();
  assert.ok(m._frameRequest && !m._frameRequest.signal.aborted);
  m.frame();
  assert.equal(m.drawn, 1);
  for (const odd of [null, undefined, {}, { triggerRepaint() {} }]) letPagePaintFirst(odd, () => assert.fail("a map it does not know"));
});

test("K: contract with MapLibre, and the page uses it for the Layers button; an empty list says it is loading", () => {
  const map = ml("ui/map.ts");
  assert.match(map, /triggerRepaint\(\) \{\s*if \(this\.style && !this\._frameRequest\) \{\s*this\._frameRequest = new AbortController\(\);/);
  assert.equal([...map.matchAll(/this\._frameRequest\.abort\(\);\s*this\._frameRequest = null;/g)].length, 4);
  assert.match(datamap, /aria-label="Open layers panel"\s*onClick=\{openLayers\}/);
  assert.match(datamap, /const openLayers = \(\) => \{\s*letPagePaintFirst\(mapRef\.current\);/, "first of all");
  assert.match(datamap, /layers\.length === 0 && registryRetry === 0 && \(\s*<div className="[^"]*vt-registry-loading" role="status">/);
});

// ── the installer and the page ──────────────────────────────────────────────

test("installLoadedMap leaves a map it does not know alone", () => {
  for (const map of [null, undefined, {}, { style: {} }, { style: {}, painter: {} }]) installLoadedMap(map)();
});

test("contract with the installed maplibre-gl: the pieces these stand on", () => {
  const painter = ml("render/painter.ts"), rtt = ml("webgl/render_to_texture.ts"), view = ml("tile/tile_manager_in_view_tiles.ts");
  const placement = ml("symbol/placement.ts"), style = ml("style/style.ts"), map = ml("ui/map.ts"), index = ml("symbol/cross_tile_symbol_index.ts");
  // A
  assert.match(ml("tile/terrain_tile_manager.ts"), /_getTerrainCoordsForRegularTile\(tileID: OverscaledTileID\)[^]*?for \(const key of this\._renderableTilesKeys\) \{/);
  // B: a layer without a tile in view draws nothing
  assert.match(painter, /const layerIds = this\.style\._order;/);
  assert.match(painter, /if \(layer\.type !== 'background' && layer\.type !== 'custom' && !\(coords \|\| \[\]\)\.length\) return;/);
  // C: tiles come into view in _updateSources, after the evaluation and before placement and drawing
  const at = (s: string) => { const i = map.indexOf(s); assert.ok(i > 0, s); return i; };
  assert.ok(at("this.style.update(parameters)") < at("this.style._updateSources(this.transform)"));
  assert.ok(at("this.style._updateSources(this.transform)") < at("this.style?._updatePlacement("));
  assert.ok(at("this.style?._updatePlacement(") < at("this.painter.render(this.style"));
  assert.match(style, /layer\.recalculate\(parameters, this\._availableImages\)/);
  assert.match(style, /for \(const id in this\._updatedPaintProps\) \{\s*this\._layers\[id\]\.updateTransitions\(parameters\);/);
  // C: which sources are used must not hang on an evaluation: hidden or not is set at once
  const layer = ml("style/style_layer.ts");
  assert.match(layer, /this\._visibilityExpression\.setValue\(value\);\s*this\.recalculateVisibility\(\);/);
  assert.doesNotMatch(layer.slice(layer.indexOf("    recalculate(parameters"), layer.indexOf("    recalculate(parameters") + 700), /isibility\(\)|_evaluatedVisibility/);
  // D
  assert.match(ml("webgl/draw/draw_color_relief.ts"), /\.update\(\w*\.?getPixels\(\)|demTexture\.update\(/);
  // E: every change of the tiles in view goes through these three
  assert.deepEqual([...view.matchAll(/(?:this\._tiles(?:\[\w+\])? = |delete this\._tiles)/g)].length, 3);
  assert.match(ml("tile/tile_manager.ts"), /this\.transform\.populateCache\(coords\);/);
  assert.match(ml("geo/projection/mercator_transform.ts"), /Return value is thrown away/);
  // F and G
  assert.match(index, /if \(layerIndex\.addBucket\(tile\.tileID, symbolBucket, this\.crossTileIDs\)\) \{/);
  // E: what a round of placement does with a source's label tiles, the only place that asks for them by name
  assert.match(style, /tileManager\.getRenderableIds\(true\)\s*\.map\(\(id\) => tileManager\.getTileByID\(id\)\)\s*\.sort\(\(a, b\) => \(b\.tileID\.overscaledZ - a\.tileID\.overscaledZ\) \|\| \(a\.tileID\.isLessThan\(b\.tileID\) \? -1 : 1\)\);/);
  assert.equal([...style.matchAll(/getRenderableIds\(/g)].length, 1);
  assert.match(index, /pruneUnusedLayers\(usedLayers: string\[\]\) \{\s*const usedLayerMap = \{\};/);
  assert.match(style, /this\.placement = this\.pauseablePlacement\.commit\(now\(\)\);/);
  assert.match(placement, /this\.opacities\[crossTileID\] = opacityState;/);
  // H: the depth picture is the only part made during a draw
  assert.match(ml("render/terrain.ts"), /depthTexture: \(this\._fboDepthTexture \|\| this\._emptyDepthTexture\)\.texture/);
  // I: a new ground tile starts without a mask
  assert.match(rtt, /painter\.currentStencilSource = undefined;/);
  assert.match(painter, /if \(this\.currentStencilSource === layer\.source \|\| !layer\.isTileClipped\(\) \|\| !tileIDs\?\.length\) \{/);
  // J: the same six types as here
  assert.match(rtt, /background: true,\s*fill: true,\s*line: true,\s*raster: true,\s*hillshade: true,\s*'color-relief': true\s*\}/);
});

test("datamap installs it after the many-layers fixes, on the same map", () => {
  const at = (s: string) => { const i = datamap.indexOf(s); assert.ok(i > 0, s); return i; };
  assert.ok(at("installLoadedMap(map)") > at("installPlacementPace(map, undefined, { movingMs"));
  assert.ok(at("installLoadedMap(map)") > at("installSourceUpdateBudget(map"));
});
