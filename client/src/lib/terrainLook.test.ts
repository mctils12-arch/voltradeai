// How the 3D terrain is lit and detailed (lib/terrainLook.ts).
// Run: npx tsx --test client/src/lib/terrainLook.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  DAYLIGHT_SKY, MESH_FINE, MESH_SHARED, MESH_STOCK, PHOTO_RELIEF_PAINT, TERRAIN_FLATTEN_ZOOM, TERRAIN_LANDING_PITCH,
  applyMeshSize, applyPhotoTileSize, applyPhotoTone, applyProjection, isPhotoBase, photoTileSize, projectionFor,
  terrainMeshSize, terrainSky, type DetailBudget,
} from "./terrainLook";
import { DEFAULT_SKY, SOFTWARE_GL_SKY } from "./globeAtmosphere";

const here = dirname(fileURLToPath(import.meta.url));
const pkgDir = dirname(createRequire(import.meta.url).resolve("maplibre-gl/package.json"));
const dev = readFileSync(join(pkgDir, "dist", "maplibre-gl-dev.js"), "utf8");

test("the globe flattens early only while 3D terrain is on; the flat map stays flat", () => {
  assert.deepEqual(projectionFor(false, true), { type: "mercator" });
  assert.deepEqual(projectionFor(true, false), { type: "globe" });
  assert.deepEqual(projectionFor(true, true).type,
    ["interpolate", ["linear"], ["zoom"], TERRAIN_FLATTEN_ZOOM[0], "vertical-perspective", TERRAIN_FLATTEN_ZOOM[1], "mercator"]);
});

/** a map that treats projections as MapLibre does: a change between two
 *  globe-class projections is recorded but not carried out */
function projMap(start?: unknown) {
  let spec: { type?: unknown } | undefined = start ? { type: start } : undefined;
  let live: unknown = start ?? "mercator";
  const cls = (t: unknown) => (t === "mercator" ? "mercator" : "globe");
  return {
    getProjection: () => spec,
    setProjection: (p: { type: unknown }) => { spec = p; if (cls(p.type) !== cls(live)) live = p.type; },
    live: () => live,
  };
}

test("every change of projection takes effect, also between two globe-class ones", () => {
  const m = projMap("globe");
  const terrain = projectionFor(true, true), plain = projectionFor(true, false), flat = projectionFor(false, true);
  assert.equal(applyProjection(m, plain), false);
  for (const want of [terrain, plain, terrain, flat, plain]) {
    assert.equal(applyProjection(m, want), true);
    assert.deepEqual(m.live(), want.type);
    assert.equal(applyProjection(m, want), false, "a second call does nothing");
  }
});

test("a map that never had a projection counts as flat", () => {
  const m = projMap();
  assert.equal(applyProjection(m, { type: "mercator" }), false);
});

test("photo bases get a daylight sky, dark bases keep theirs, software GL keeps skipping the atmosphere pass", () => {
  assert.equal(terrainSky(DEFAULT_SKY, false), DEFAULT_SKY);
  assert.equal(terrainSky(DEFAULT_SKY, true)["sky-color"], DAYLIGHT_SKY["sky-color"]);
  assert.deepEqual(terrainSky(DEFAULT_SKY, true)["atmosphere-blend"], DEFAULT_SKY["atmosphere-blend"]);
  assert.equal(terrainSky(SOFTWARE_GL_SKY, true)["atmosphere-blend"], 0);
  for (const p of ["natural", "terrain", "daily"]) assert.equal(isPhotoBase(p), true);
  for (const p of ["night", "minimal", ""]) assert.equal(isPhotoBase(p), false);
});

const b = (o: Partial<DetailBudget>): DetailBudget => ({ tier: "full", overloaded: false, pixelRatio: 2, sharedMemoryGpu: false, ...o });

test("detail follows the device: full machines get more, weak or overloaded ones MapLibre's own", () => {
  assert.equal(terrainMeshSize(b({})), MESH_FINE);
  assert.equal(terrainMeshSize(b({ sharedMemoryGpu: true })), MESH_SHARED);
  for (const o of [{ tier: "reduced" }, { tier: "minimal" }, { tier: undefined }, { overloaded: true }] as Partial<DetailBudget>[]) {
    assert.equal(terrainMeshSize(b(o)), MESH_STOCK);
    assert.equal(photoTileSize(b(o)), 256);
  }
  assert.equal(photoTileSize(b({})), 160);
  assert.equal(photoTileSize(b({ sharedMemoryGpu: true, pixelRatio: 1.5 })), 192);
  assert.equal(photoTileSize(b({ pixelRatio: 1 })), 256, "a standard screen has nothing to gain");
});

test("the fine mesh, with its edge skirts, fits MapLibre's 16-bit indices and the elevation tile", () => {
  const n = MESH_FINE + 1;
  assert.ok(n * n + 2 * n + 4 * n <= 65_535);
  assert.ok(MESH_FINE <= 256); // 512 px elevation tile, one level coarser than the terrain tile
});

test("a mesh change drops the built meshes once", () => {
  let destroyed = 0;
  const t = { meshSize: 128, _meshCache: { m__: { destroy: () => { destroyed++; } } } as Record<string, { destroy: () => void }> };
  assert.equal(applyMeshSize(t, MESH_FINE), true);
  assert.equal(destroyed, 1);
  assert.deepEqual(Object.keys(t._meshCache), []);
  assert.equal(applyMeshSize(t, MESH_FINE), false);
  assert.equal(applyMeshSize(null, MESH_FINE), false);
  assert.equal(applyMeshSize({}, MESH_FINE), false);
});

test("the photo's tile size changes on the live source and asks for one re-plan", () => {
  const src = { tileSize: 256 };
  let updates = 0;
  const m = { getSource: (id: string) => (id === "imagery" ? src : undefined), _update: () => { updates++; } };
  assert.equal(applyPhotoTileSize(m, "imagery", 192), true);
  assert.equal(src.tileSize, 192);
  assert.equal(applyPhotoTileSize(m, "imagery", 192), false);
  assert.equal(applyPhotoTileSize(m, "nope", 192), false);
  assert.equal(updates, 1);
});

test("the tone is written only to layers that exist", () => {
  const set: string[] = [];
  const m = { getLayer: (id: string) => id === "imagery", setPaintProperty: (id: string, k: never) => { set.push(`${id}:${String(k)}`); } };
  applyPhotoTone(m, ["imagery", "imagery-pin"], "relief");
  assert.deepEqual(set, ["imagery:raster-saturation", "imagery:raster-contrast", "imagery:raster-brightness-min"]);
});

test("the landing tilt is inside the range where MapLibre draws haze, and below its limit", () => {
  assert.ok(TERRAIN_LANDING_PITCH > 60 && TERRAIN_LANDING_PITCH <= 75);
  assert.equal(PHOTO_RELIEF_PAINT["hillshade-illumination-anchor"], "map"); // the sun does not turn with the camera
});

// PINS: what this module leans on in the installed maplibre-gl. An upgrade
// that moves one must fail here, not leave a lever silently inert.
test("the installed maplibre-gl still has the internals", () => {
  assert.ok(dev.includes("this.meshSize = 128;"), "Terrain.meshSize");
  assert.ok(dev.includes("const meshSize = this.meshSize;"), "the mesh is no longer built from meshSize");
  assert.ok(/this\._meshCache\[key\] = mesh;/.test(dev), "Terrain._meshCache");
  assert.ok(/if \(this\.projection\.name === resolvedProjection\.type\)/.test(dev) || /\.projection\.name === \w+\.type/.test(dev),
    "Style.setProjection's early return changed: applyProjection's detour may no longer be needed");
  assert.ok(/this\.tileManager\.tileSize = null|tileSize: this\.usedForTerrain \? this\.tileSize : this\._source\.tileSize/.test(dev), "tile size is no longer read from the source");
});

test("datamap applies all of it", () => {
  const src = readFileSync(join(here, "..", "pages", "datamap.tsx"), "utf8");
  for (const s of ["applyProjection(map, projectionFor(globeOn, !!enabled.terrain))", "terrainSky(base, imageryVisible)",
    "PHOTO_RELIEF_PAINT", "pitch: TERRAIN_LANDING_PITCH", "installTerrainCamera(", "installTerrainCoordCache(", "applyMeshSize(", "applyPhotoTileSize("]) {
    assert.ok(src.includes(s), `datamap.tsx no longer uses ${s}`);
  }
});
