// groundLookups.test.ts — MapLibre's own terrain, transforms and listeners, with and without the answers kept.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

import { askOncePerMouseMove, heightsWithoutTheWalk, hoveredLayers, installGroundLookups, RIDE_MS, RIDE_PX } from "./groundLookups.ts";
import { attachLayerInteractions, clickTargetFor } from "./mapInteractions.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const { MercatorTransform } = await import(join(ML, "geo/projection/mercator_transform.ts"));
const { GlobeTransform } = await import(join(ML, "geo/projection/globe_transform.ts"));
const { LngLat } = await import(join(ML, "geo/lng_lat.ts"));
const { coveringTiles } = await import(join(ML, "geo/projection/covering_tiles.ts"));

type Tile = { canonical: { x: number; y: number; z: number } };
let looks = 0;
/** terrain.ts's two look-ups (pinned below) with MapLibre's coveringTiles, over made-up ground: the answer depends on the zoom, so a wrong zoom is a wrong answer */
class Terrain {
  tileManager = { minzoom: 0, maxzoom: 22 }; exaggeration = 1;
  constructor(public loaded = 12) {}
  getMinMaxElevation({ canonical: c }: Tile) { looks++; return c.z > this.loaded ? { minElevation: null, maxElevation: null } : { minElevation: 0, maxElevation: 300 * this.exaggeration }; }
  getElevationForLngLat(p: { lng: number; lat: number }, transform: unknown): number {
    let zoom = 0;
    for (const t of coveringTiles(transform, { maxzoom: this.tileManager.maxzoom, minzoom: this.tileManager.minzoom, tileSize: 512, terrain: this })) if (t.canonical.z > zoom) zoom = Math.min(t.canonical.z, this.tileManager.maxzoom);
    return this.getElevationForLngLatZoom(p, zoom);
  }
  getElevationForLngLatZoom(p: { lng: number; lat: number }, zoom: number) { return (zoom * 1000 + p.lng + p.lat) * this.exaggeration; }
}
const ground = (deepest = 12) => new Terrain(deepest);
const OPTS = { minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 85, renderWorldCopies: false };
function view(globe: boolean, zoom: number, pitch: number, elevation = 3452) {
  const t = globe ? new GlobeTransform(OPTS) : new MercatorTransform(OPTS);
  t.resize(1538, 743); t.setCenter(new LngLat(-80.5, 36)); t.setZoom(zoom); t.setPitch(pitch); t.setElevation(elevation);
  if (globe) t.setTransitionState(1, 0);
  return t;
}
const spots = Array.from({ length: 40 }, (_, i) => new LngLat(-81 + i * 0.025, 35.6 + (i % 7) * 0.1));

test("A: every height is the one MapLibre gives, whatever the camera or the ground does in between", () => {
  const terrain = ground(), views = [view(false, 11, 66), view(false, 13, 75), view(true, 6, 40)];
  const steps: (() => void)[] = [
    () => undefined, () => views[0].setZoom(13.2), () => views[0].setPitch(20), () => views[0].setBearing(80), () => views[0].setElevation(0),
    () => views[0].setCenter(new LngLat(-80.7, 35.9)), () => views[0].resize(400, 800), () => { terrain.exaggeration = 2; },
  ];
  const walk = () => views.flatMap((v) => spots.map((p) => terrain.getElevationForLngLat(p, v)));
  for (const step of steps) {
    step();
    const plain = walk();
    const kept = heightsWithoutTheWalk(terrain);
    assert.deepEqual(walk(), plain);
    assert.deepEqual(walk(), plain);
    kept.restore();
  }
});

test("A: riding with a plane, a pixel a frame, walks four times a second and gives MapLibre's own heights", () => {
  const terrain = ground(), stock = Object.getPrototypeOf(terrain).getElevationForLngLat, v = view(true, 11, 66, 0);
  let t = 0, walks = 0;
  Object.getPrototypeOf(terrain).getElevationForLngLat = function (this: Terrain, p: never, tr: unknown) { walks++; return stock.call(this, p, tr); };
  const kept = heightsWithoutTheWalk(terrain, () => t);
  const pxLng = 360 / (512 * 2 ** 11);
  for (let f = 0; f < 240; f++, t += 1000 / 60) { // four seconds, half a pixel a frame
    v.setCenter(new LngLat(-80.5 + f * 0.5 * pxLng, 36));
    for (const p of spots.slice(0, 5)) assert.equal(terrain.getElevationForLngLat(p, v), stock.call(terrain, p, v));
  }
  assert.ok(walks >= 15 && walks <= 18, `${walks} walks in four seconds`);
  // a jump, a zoom, a tilt: at once, however soon
  for (const step of [() => v.setCenter(new LngLat(-80.4 + RIDE_PX * 2 * pxLng, 36)), () => v.setZoom(11.01), () => v.setPitch(65)]) {
    const before = walks; step(); terrain.getElevationForLngLat(spots[0], v); assert.equal(walks, before + 1);
  }
  t += RIDE_MS + 1; v.setCenter(new LngLat(v.center.lng + 0.1 * pxLng, 36));
  const before = walks; terrain.getElevationForLngLat(spots[0], v); assert.equal(walks, before + 1);
  kept.restore();
  Object.getPrototypeOf(terrain).getElevationForLngLat = stock;
});

test("A: a step while the answers are kept is seen at once, and new ground tiles after forget()", () => {
  const terrain = ground(), v = view(false, 11, 60), at = (z: number) => { v.setZoom(z); return terrain.getElevationForLngLat(spots[0], v); };
  const plain = [9.5, 11, 12.5, 14].map(at);
  const kept = heightsWithoutTheWalk(terrain);
  assert.deepEqual([9.5, 11, 12.5, 14].map(at), plain);
  assert.ok(new Set(plain).size > 2, "the made-up ground tells the zooms apart");
  terrain.loaded = 6; kept.forget();
  const after = terrain.getElevationForLngLat(spots[0], v);
  kept.restore();
  assert.equal(after, terrain.getElevationForLngLat(spots[0], v));
});

test("A: a track of 5,857 points finds the ground tiles in view once, not 5,857 times", () => {
  const terrain = ground(), v = view(false, 12, 66), track = Array.from({ length: 5857 }, (_, i) => new LngLat(-90 + i * 0.002, 36));
  looks = 0; terrain.getElevationForLngLat(track[0], v); const one = looks;
  const kept = heightsWithoutTheWalk(terrain);
  looks = 0; for (const p of track) terrain.getElevationForLngLat(p, v);
  assert.equal(looks, one);
  kept.restore();
  assert.equal(Object.prototype.hasOwnProperty.call(terrain, "getElevationForLngLatZoom"), false);
  for (const t of [null, undefined, {}]) { const n = heightsWithoutTheWalk(t); n.forget(); n.restore(); }
});

/** the listener part of MapLibre's Map, cut from its source, over a fake picture */
function hoverMap(layers: string[], under: () => string[]) {
  const src = ml("ui/map.ts"), from = src.indexOf("_createDelegatedListener(type"), to = src.indexOf("_saveDelegatedListener(type");
  const body = src.slice(from, to).replace(/\/\*\*[\s\S]*$/, "").replace("type: keyof MapEventType | string, layerIds: string[], listener: Listener): DelegatedListener", "type, layerIds, listener)");
  const make = new Function("MapMouseEvent", `return { ${body} };`) as (E: unknown) => { _createDelegatedListener(t: string, ids: string[], f: unknown): { layers: string[]; delegates: Record<string, (e: unknown) => void> } };
  class MouseEv { constructor(public type: string, _m: unknown, _o: unknown, data?: object) { Object.assign(this, data); } }
  let asks = 0, reads = 0;
  class Fake {
    _delegatedListeners: Record<string, unknown[]> = {};
    plain: ((e: unknown) => void)[] = [];
    clicks: ((e: unknown) => void)[] = [];
    transform = view(false, 11, 60);
    terrain = Object.create({ pointCoordinate: (p: { x: number; y: number }) => { reads++; return { x: p.x, y: p.y }; } });
    getLayer(id: string) { return layers.includes(id) ? {} : undefined; }
    queryRenderedFeatures(p: { x: number; y: number }, o: { layers: string[] }) {
      asks++; this.terrain.pointCoordinate(p); this.terrain.pointCoordinate({ ...p });
      return under().filter((id) => o.layers.includes(id)).map((id) => ({ layer: { id }, id: 1 }));
    }
    listen(type: string, ids: string[], f: unknown) {
      const d = make(MouseEv)._createDelegatedListener.call(this, type, ids, f);
      (this._delegatedListeners[type] ||= []).push(d);
      if (d.delegates.mousemove) this.plain.push(d.delegates.mousemove);
      if (d.delegates.click) this.clicks.push(d.delegates.click);
    }
    fire(e: { type: string }) { if (e.type === "mousemove") for (const f of this.plain) f(e); if (e.type === "click") for (const f of this.clicks) f(e); return this; }
  }
  return { map: new Fake(), counts: () => ({ asks, reads }), clear: () => { asks = 0; reads = 0; } };
}

test("B: the same layers are entered and left at the same moves, in one question instead of two per layer", () => {
  const ids = Array.from({ length: 47 }, (_, i) => `l${i}`);
  const moves = [["l3"], ["l3", "l9"], [], ["l9", "l3"], ["l46"], ["gone"], []];
  const run = (once: boolean) => {
    let now: string[] = [];
    const log: string[] = [], { map, counts, clear } = hoverMap(ids, () => now);
    for (const id of ids) { map.listen("mouseenter", [id], () => log.push(`in ${id}`)); map.listen("mouseleave", [id], () => log.push(`out ${id}`)); }
    map.listen("mousemove", ["l3", "l9"], (e: { features: { layer: { id: string } }[] }) => log.push(e.features.map((f) => f.layer.id).join("+")));
    map.listen("click", ["l3"], () => log.push("click"));
    const undo = once ? askOncePerMouseMove(map) : () => undefined;
    clear();
    const each = moves.map((m, i) => { now = m; const a = counts(); map.fire({ type: "mousemove", point: { x: i, y: 2 } } as never); const b = counts(); return [b.asks - a.asks, b.reads - a.reads]; });
    undo();
    assert.equal(Object.keys(map).includes("queryRenderedFeatures"), false);
    assert.equal(Object.prototype.hasOwnProperty.call(map.terrain, "pointCoordinate"), false);
    return { log, each };
  };
  const stock = run(false), once = run(true);
  assert.deepEqual(once.log, stock.log);
  assert.ok(stock.log.includes("in l3") && stock.log.includes("out l3"));
  assert.deepEqual(stock.each[0], [95, 190]);
  assert.deepEqual(once.each[0], [1, 1], "one question for all layers, one read of the ground");
  assert.deepEqual(once.each[1], [2, 1], "two layers hit in one question: MapLibre says which is on top");
});

test("B: a tap opens the same things in the same order, and asks once more after each thing it hit", () => {
  const ids = Array.from({ length: 47 }, (_, i) => `l${i}`);
  const taps = [[], ["l3"], ["l9", "l3"], ["l46"], ["gone"]];
  const run = (once: boolean) => {
    let now: string[] = [];
    const log: string[] = [], { map, counts } = hoverMap(ids, () => now);
    const say = (id: string) => (e: { features: { layer: { id: string } }[] }) => log.push(`${id}: ${e.features.map((f) => f.layer.id).join("+")}`);
    for (const id of ids) { map.listen("click", [id], say(id)); map.listen("mouseenter", [id], say(id)); }
    map.listen("click", ["l3", "l9"], say("both"));
    const undo = once ? askOncePerMouseMove(map) : () => undefined;
    const each = taps.map((t, i) => { now = t; const a = counts(); map.fire({ type: "click", point: { x: i, y: 2 } } as never); const b = counts(); return [b.asks - a.asks, b.reads - a.reads]; });
    undo();
    return { log, each };
  };
  const stock = run(false), once = run(true);
  assert.deepEqual(once.log, stock.log);
  assert.ok(stock.log.includes("both: l9+l3") && stock.log.includes("l46: l46"));
  assert.deepEqual(stock.each[0], [48, 96]);
  assert.deepEqual(once.each[0], [1, 1], "nothing there: one question");
  assert.ok(once.each.every(([asks]) => asks <= 5), JSON.stringify(once.each));
});

test("B: a tap whose listener moves the map, or takes a layer off it, is answered from what is there now", () => {
  const run = (once: boolean) => {
    const on = ["a", "b", "c", "d"], log: string[] = [];
    const { map } = hoverMap(on, () => (map.transform.zoom > 12 ? ["b", "d"] : ["a", "c"]).filter((id) => on.includes(id)));
    map.clicks.push(() => undefined);
    map.listen("click", ["b"], () => log.push("b"));
    map.clicks.push(() => map.transform.setZoom(13)); // a plain listener that jumps, between two layers' questions
    map.listen("click", ["d"], () => { log.push("d"); on.splice(on.indexOf("b"), 1); map.transform.setZoom(11); });
    for (const id of ["a", "b", "c"]) map.listen("click", [id], () => log.push(id));
    const undo = once ? askOncePerMouseMove(map) : () => undefined;
    map.fire({ type: "click", point: { x: 1, y: 1 } } as never);
    undo();
    return log;
  };
  assert.deepEqual(run(false), ["d", "a", "c"]);
  assert.deepEqual(run(true), ["d", "a", "c"]);
});

test("B: with one decision per tap (tapPick), only the picked thing opens, and the map is still asked once", () => {
  const ids = Array.from({ length: 24 }, (_, i) => `l${i}`);
  const run = (once: boolean, picked: string | null) => {
    const { map, counts } = hoverMap(ids, () => ["l9", "l3"]), log: string[] = [];
    const real = Object.assign(map, { on: (t: string, id: string, f: unknown) => map.listen(t, [id], f), off: () => undefined, getCanvas: () => ({ style: { cursor: "" } }) });
    // hooks/useTapPick.tsx: told of the click before the layers, hands it to the one chosen
    map.clicks.push((e) => { const pick = (e as { originalEvent: { __vtPick?: { id: string } } }).originalEvent.__vtPick; if (pick) clickTargetFor(map, pick.id)!({ ...(e as object), features: [{ layer: { id: pick.id } }], vtChosen: true }); });
    for (const id of ids) attachLayerInteractions(real as never, id, (e) => log.push(`${id}: ${e.features[0].layer.id}`));
    const undo = once ? askOncePerMouseMove(map) : () => undefined;
    const originalEvent = picked ? { __vtPick: { id: picked } } : {};
    map.fire({ type: "click", point: { x: 1, y: 1 }, originalEvent } as never);
    undo();
    return { log, originalEvent, asks: counts().asks };
  };
  for (const picked of ["l3", "l9", "l20", null]) {
    const stock = run(false, picked), once = run(true, picked);
    assert.deepEqual(once.log, stock.log);
    assert.deepEqual(once.originalEvent, stock.originalEvent);
    assert.deepEqual(once.log, picked ? [`${picked}: ${picked}`] : ["l3: l3", "l9: l9"]);
    assert.equal(stock.asks, 24);
    assert.ok(once.asks <= 3, String(once.asks));
  }
});

test("B: other events and other questions go to MapLibre, an error in a listener leaves nothing behind", () => {
  const { map, counts } = hoverMap(["a", "b"], () => ["a"]);
  map.listen("mouseenter", ["a"], () => { throw new Error("x"); });
  const undo = askOncePerMouseMove(map);
  assert.throws(() => map.fire({ type: "mousemove", point: { x: 1, y: 1 } } as never), /x/);
  assert.equal(Object.prototype.hasOwnProperty.call(map, "queryRenderedFeatures"), false);
  map.plain = [() => { map.queryRenderedFeatures({ x: 5, y: 5 }, { layers: ["a"] }); map.queryRenderedFeatures({ x: 6, y: 5 }, { layers: ["a"] }); }];
  const before = counts().asks;
  map.fire({ type: "mousemove", point: { x: 1, y: 1 } } as never);
  assert.equal(counts().asks - before, 2);
  assert.deepEqual(hoveredLayers(map as never), ["a"]);
  undo();
  assert.equal(Object.prototype.hasOwnProperty.call(map, "fire"), false);
  for (const m of [null, {}, { fire() { return 1; } }]) askOncePerMouseMove(m)();
});

test("installed on a map: waits for the terrain, forgets on every tile, comes off", () => {
  const on = new Map<string, (e: never) => void>();
  const terrain = ground(), map = { on: (t: string, f: (e: never) => void) => on.set(t, f), off: (t: string) => on.delete(t), terrain: null as unknown };
  const undo = installGroundLookups(map), v = view(false, 12, 60);
  on.get("data")!({ tile: {} } as never);
  map.terrain = terrain; on.get("terrain")!({} as never);
  terrain.getElevationForLngLat(spots[0], v);
  looks = 0; terrain.getElevationForLngLat(spots[1], v); assert.equal(looks, 0);
  on.get("data")!({} as never); terrain.getElevationForLngLat(spots[1], v); assert.equal(looks, 0);
  on.get("data")!({ tile: {} } as never); terrain.getElevationForLngLat(spots[1], v); assert.ok(looks > 0);
  undo();
  looks = 0; terrain.getElevationForLngLat(spots[1], v); terrain.getElevationForLngLat(spots[1], v); assert.ok(looks > 0);
  assert.equal(on.size, 0);
  installGroundLookups(null)(); installGroundLookups({})();
});

test("contract with the installed maplibre-gl", () => {
  const terrain = ml("render/terrain.ts");
  assert.match(terrain, /getElevationForLngLat\(lnglat: LngLat, transform: IReadonlyTransform\) \{\s*const terrainCoveringTiles = coveringTiles\(transform, \{maxzoom: this\.tileManager\.maxzoom, minzoom: this\.tileManager\.minzoom, tileSize: 512, terrain: this\}\);[\s\S]{0,300}return this\.getElevationForLngLatZoom\(lnglat, zoom\);/);
  assert.match(terrain, /pointCoordinate\(p: Point\): MercatorCoordinate \{/);
  const map = ml("ui/map.ts");
  assert.match(map, /this\.queryRenderedFeatures\(e\.point, \{layers: existingLayers\}\)/);
  assert.match(map, /this\._delegatedListeners\[type\]\.push\(delegatedListener\)/);
  assert.match(map, /this\.fire\(new Event\('terrain', \{terrain: options\}\)\)/);
  assert.match(ml("ui/handler/map_event.ts"), /mousemove\(e: MouseEvent\) \{[\s\S]{0,140}this\._map\.fire\(new MapMouseEvent\(e\.type, this\._map, e\)\)/);
  assert.match(ml("ui/handler/map_event.ts"), /click\(e: MouseEvent, point: Point\) \{[\s\S]{0,140}this\._map\.fire\(new MapMouseEvent\(e\.type, this\._map, e\)\)/);
  assert.match(map, /return \{layers: layerIds, listener, delegates: \{\[type\]: delegate\}\};/);
  assert.match(ml("tile/tile_manager.ts"), /const project = \(point: Point\) => transform\.screenPointToMercatorCoordinate\(point, this\.terrain\);/);
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.match(page, /installGroundLookups\(map\)/);
});
