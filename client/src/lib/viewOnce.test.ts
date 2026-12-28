// viewOnce.test.ts — MapLibre's own coveringTiles and transforms, with and without the answers kept.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

import { installViewOnce, keepingView } from "./viewOnce.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const { MercatorTransform } = await import(join(ML, "geo/projection/mercator_transform.ts"));
const { GlobeTransform } = await import(join(ML, "geo/projection/globe_transform.ts"));
const { coveringTiles } = await import(join(ML, "geo/projection/covering_tiles.ts"));
const { LngLat } = await import(join(ML, "geo/lng_lat.ts"));

const OPTS = { minZoom: 0, maxZoom: 22, minPitch: 0, maxPitch: 85, renderWorldCopies: true };
function view(globe: boolean, lng: number, lat: number, zoom: number, pitch: number, bearing: number, w: number, h: number) {
  const t = globe ? new GlobeTransform(OPTS) : new MercatorTransform(OPTS);
  t.resize(w, h); t.setCenter(new LngLat(lng, lat)); t.setZoom(zoom); t.setPitch(pitch); t.setBearing(bearing);
  if (globe) t.setTransitionState(zoom < 12 ? 1 : 0, 0);
  return t;
}
let looks = 0;
/** ground that differs from tile to tile */
const terrain = { getMinMaxElevation: ({ canonical: c }: { canonical: { x: number; y: number; z: number } }) => { looks++; const e = ((c.x * 7 + c.y * 13 + c.z) % 11) * 90; return { minElevation: e, maxElevation: e + 200 }; } };
const SOURCES = [0, 1].flatMap((g) => [[512, 0, 22, false], [256, 0, 18, false], [512, 4, 10, true], [512, 0, 8, false], [256, 2, 12, true]].map(([tileSize, minzoom, maxzoom, reparseOverscaled]) =>
  ({ tileSize, minzoom, maxzoom, reparseOverscaled, terrain: g ? terrain : undefined })));
const VIEWS: Parameters<typeof view>[] = [];
for (const globe of [false, true]) for (const [lng, lat, z] of [[-80.8431, 35.2271, 14.8], [-80.8431, 35.2271, 10.2], [179.9, -16.5, 5.3], [-91.5, 29.6, 6.8], [0, 0, 1.2]])
  for (const pitch of [0, 50, 64, 80]) for (const [w, h] of [[412, 780], [2560, 1305]]) VIEWS.push([globe, lng, lat, z, pitch, pitch / 2, w, h]);

test("every source gets the very tiles MapLibre finds, in the same order", () => {
  for (const v of VIEWS) {
    const t = view(...v);
    const tiles = () => SOURCES.map((o) => coveringTiles(t, o).map((id: { key: string; wrap: number }) => `${id.key}|${id.wrap}`));
    const plain = tiles();
    assert.deepEqual(keepingView(t, tiles), plain, JSON.stringify(v));
    assert.deepEqual(tiles(), plain, "and nothing stays behind");
  }
});

test("the height of the ground is looked up once per tile, not once per source", () => {
  const t = view(false, -80.8431, 35.2271, 10.2, 64, 20, 2560, 1305);
  const all = () => { for (let i = 0; i < 20; i++) coveringTiles(t, { ...SOURCES[5], maxzoom: 8 + (i % 5) * 3 }); };
  looks = 0; all(); const before = looks;
  looks = 0; keepingView(t, all); const after = looks;
  assert.ok(before > 10 * after, `${before} to ${after}`);
});

test("an error leaves the transform as it was, and a call inside a call shares the answers", () => {
  const t = view(false, 0, 40, 9, 60, 0, 800, 600), own = () => Object.keys(t).filter((k) => /^get/.test(k));
  assert.throws(() => keepingView(t, () => { throw new Error("x"); }), /x/);
  assert.deepEqual(own(), []);
  keepingView(t, () => { const n = own().length; keepingView(t, () => assert.equal(own().length, n)); assert.equal(own().length, n); });
  assert.deepEqual(own(), []);
  assert.equal(keepingView(null, () => 5), 5);
  assert.equal(keepingView({}, () => 6), 6);
});

test("installViewOnce goes around the source update that is there, and comes off", () => {
  const seen: [unknown, boolean][] = [];
  class Style { _updateSources(t: object) { seen.push([t, Object.prototype.hasOwnProperty.call(t, "getCameraFrustum")]); } }
  const style = new Style(), t = view(false, 0, 40, 9, 60, 0, 800, 600);
  const undo = installViewOnce({ style });
  style._updateSources(t);
  undo();
  style._updateSources(t);
  assert.deepEqual(seen.map((s) => s[1]), [true, false]);
  assert.equal(Object.prototype.hasOwnProperty.call(style, "_updateSources"), false);
  for (const map of [null, {}, { style: {} }]) installViewOnce(map)();
});

test("contract with the installed maplibre-gl: what a walk down the tiles asks", () => {
  const cover = ml("geo/projection/covering_tiles.ts");
  assert.match(cover, /const frustum = transform\.getCameraFrustum\(\);\s*const plane = transform\.getClippingPlane\(\);/);
  assert.match(cover, /const detailsProvider = transform\.getCoveringTilesDetailsProvider\(\);/);
  assert.match(cover, /tileBoundingVolume\.intersectsFrustum\(frustum\)/);
  assert.match(cover, /tileBoundingVolume\.intersectsPlane\(plane\)/);
  assert.match(cover, /detailsProvider\.distanceToTile2d\(cameraCoord\.x, cameraCoord\.y, tileID, boundingVolume\)/);
  const asks = [...cover.matchAll(/detailsProvider\.(\w+)/g)].map((m) => m[1]);
  assert.deepEqual([...new Set(asks)].sort(), ["allowVariableZoom", "allowWorldCopies", "distanceToTile2d", "getTileBoundingVolume", "getWrap"]);
  assert.match(ml("style/style.ts"), /_updateSources\(transform: ITransform\) \{\s*for \(const id in this\.tileManagers\) \{\s*this\.tileManagers\[id\]\.update\(transform, this\.map\.terrain\);/);
  // the page goes around the budgeted update, so it must come after it
  const page = readFileSync(new URL("../pages/datamap.tsx", import.meta.url), "utf8");
  assert.ok(page.indexOf("installViewOnce(map)") > page.indexOf("installSourceUpdateBudget(map"));
});
