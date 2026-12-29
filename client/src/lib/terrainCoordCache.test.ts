// The kept tile-to-terrain answers (lib/terrainCoordCache.ts).
// Run: npx tsx --test client/src/lib/terrainCoordCache.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { COORD_CACHE_CAP, installTerrainCoordCache, type CoordTileManagerLike } from "./terrainCoordCache";

function manager() {
  let calls = 0;
  const tm: CoordTileManagerLike & { calls(): number } = {
    _renderableTilesKeys: ["a", "b"],
    _getTerrainCoordsForRegularTile(id) { calls++; return Object.fromEntries((this._renderableTilesKeys ?? []).map((k) => [k, `${id.key}@${k}`])); },
    calls: () => calls,
  };
  return tm;
}

test("the same terrain tiles give the same answer without asking again, across frames", () => {
  const tm = manager();
  const stats = installTerrainCoordCache(tm)!;
  const first = tm._getTerrainCoordsForRegularTile!({ key: "t1" });
  assert.deepEqual(first, { a: "t1@a", b: "t1@b" });
  tm._renderableTilesKeys = ["a", "b"]; // a new frame: new list, same tiles
  assert.equal(tm._getTerrainCoordsForRegularTile!({ key: "t1" }), first);
  assert.equal(tm.calls(), 1);
  assert.deepEqual(stats, { hits: 1, misses: 1 });
});

test("any change in the terrain tiles asks MapLibre again", () => {
  const tm = manager();
  installTerrainCoordCache(tm);
  tm._getTerrainCoordsForRegularTile!({ key: "t1" });
  tm._renderableTilesKeys = ["a", "c"];
  assert.deepEqual(tm._getTerrainCoordsForRegularTile!({ key: "t1" }), { a: "t1@a", c: "t1@c" });
  tm._renderableTilesKeys = ["a", "b"];
  assert.deepEqual(tm._getTerrainCoordsForRegularTile!({ key: "t1" }), { a: "t1@a", b: "t1@b" });
  assert.equal(tm.calls(), 3);
});

test("attaching twice is one attachment; a manager without the method is left alone", () => {
  const tm = manager();
  assert.equal(installTerrainCoordCache(tm), installTerrainCoordCache(tm));
  assert.equal(installTerrainCoordCache(null), null);
  assert.equal(installTerrainCoordCache({ _renderableTilesKeys: [] }), null);
});

test("what is kept is bounded", () => {
  const tm = manager();
  installTerrainCoordCache(tm);
  for (let i = 0; i <= COORD_CACHE_CAP; i++) tm._getTerrainCoordsForRegularTile!({ key: `t${i}` });
  tm._getTerrainCoordsForRegularTile!({ key: "t0" }); // dropped at the cap, so asked again
  assert.equal(tm.calls(), COORD_CACHE_CAP + 2);
});

test("the installed maplibre-gl still answers per pair from ids alone, and rebuilds its list each frame", () => {
  const pkgDir = dirname(createRequire(import.meta.url).resolve("maplibre-gl/package.json"));
  const dev = readFileSync(join(pkgDir, "dist", "maplibre-gl-dev.js"), "utf8");
  const at = dev.indexOf("_getTerrainCoordsForRegularTile(tileID) {");
  assert.ok(at > 0);
  const body = dev.slice(at, dev.indexOf("_getTerrainCoordsForTileRanges(tileID, terrainTileRanges) {", at));
  assert.ok(body.includes("for (const key of this._renderableTilesKeys)"));
  assert.ok(!/transform|zoom\b/.test(body), "the answer now depends on the camera: it cannot be kept");
  assert.ok(dev.includes("this._renderableTilesKeys = [];"));
});

test("a cheaper method put on the class afterwards is the one that is asked", () => {
  class Manager { _renderableTilesKeys = ["a"]; _getTerrainCoordsForRegularTile(id: { key: string }): Record<string, unknown> { return { a: `stock ${id.key}` }; } }
  const tm = new Manager();
  installTerrainCoordCache(tm);
  assert.deepEqual(tm._getTerrainCoordsForRegularTile({ key: "t1" }), { a: "stock t1" });
  // loadedMap.ts terrainTileMatches does this once it sees the terrain, after the page has attached this
  Manager.prototype._getTerrainCoordsForRegularTile = (id) => ({ a: `cheap ${id.key}` });
  assert.deepEqual(tm._getTerrainCoordsForRegularTile({ key: "t2" }), { a: "cheap t2" });
});
