// dateLine.test.ts — MapLibre's own transforms and tile walk, at the 180° line and away from it.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { installDateLine } from "./dateLine.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const { GlobeTransform } = await import(join(ML, "geo/projection/globe_transform.ts"));
const { MercatorTransform } = await import(join(ML, "geo/projection/mercator_transform.ts"));
const { coveringTiles } = await import(join(ML, "geo/projection/covering_tiles.ts"));
const { LngLat } = await import(join(ML, "geo/lng_lat.ts"));

function view(T: typeof GlobeTransform, lng: number, lat: number, z: number, pitch: number, bearing: number) {
  const t = new T({ minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 85, renderWorldCopies: true });
  t.resize(1280, 585); t.setZoom(z); t.setCenter(new LngLat(lng, lat)); t.setPitch(pitch); t.setBearing(bearing); t.setTransitionState?.(1, 0);
  return t;
}
const tiles = (t: unknown): string[] => coveringTiles(t, { tileSize: 512, minzoom: 0, maxzoom: 14, reparseOverscaled: true }).map((id: { canonical: { z: number; x: number; y: number } }) => `${id.canonical.z}/${id.canonical.x}/${id.canonical.y}`);
const SIDES: [number, number][] = [[-179.999, 90], [179.999, -90], [-179.99, 30], [179.99, -30]];

test("tilted on the globe at the 180° line: thousands of tiles as MapLibre has it, the usual handful with the fix", () => {
  for (const z of [5, 6, 9, 10.3]) for (const [lng, bearing] of SIDES) {
    const t = view(GlobeTransform, lng, 35.23, z, 50, bearing), stock = tiles(t).length;
    const undo = installDateLine({ transform: t }), ours = tiles(t).length; undo();
    // the same view a quarter of the world away, from the same place on its tiles
    const usual = tiles(view(GlobeTransform, lng > 0 ? lng - 90 : lng + 90, 35.23, z, 50, bearing)).length;
    assert.ok(Math.abs(ours - usual) <= 2, `zoom ${z}, ${lng}: ${ours} for ${usual}`);
    assert.ok(stock > 20 * ours, `stock asks for ${stock}, zoom ${z}, ${lng}`);
  }
});

test("everywhere else, flat or globe, the very same tiles", () => {
  for (const T of [GlobeTransform, MercatorTransform]) for (const lng of [-150, -80.84, 0, 100, 140]) for (const z of [2, 6.5, 10.3, 14]) for (const [p, b] of [[0, 0], [50, 40], [80, 200]]) {
    const t = view(T, lng, 35.23, z, p, b), stock = tiles(t), undo = installDateLine({ transform: t });
    assert.deepEqual(tiles(t), stock, `${T.name} ${[lng, z, p, b]}: ${tiles(t).length} for ${stock.length}`); undo();
  }
});

test("a click is answered as before, and undo leaves nothing behind", () => {
  const t = view(GlobeTransform, -179.999, 35.23, 6, 50, 90), p = { x: 100, y: 500 }, was = t.screenPointToMercatorCoordinate(p);
  const a = GlobeTransform.prototype.getCameraPoint, b = GlobeTransform.prototype.screenPointToMercatorCoordinate;
  const undo = installDateLine({ transform: t });
  t.getCameraPoint();
  assert.deepEqual(t.screenPointToMercatorCoordinate(p), was);
  undo();
  assert.equal(GlobeTransform.prototype.getCameraPoint, a); assert.equal(GlobeTransform.prototype.screenPointToMercatorCoordinate, b);
  for (const m of [null, {}, { transform: {} }]) installDateLine(m)();
});
