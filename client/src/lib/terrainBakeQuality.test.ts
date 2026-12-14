// The terrain bake resolution under the device budget (lib/terrainBakeQuality.ts).
// Run: npx tsx --test client/src/lib/terrainBakeQuality.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { TERRAIN_BAKE, applyTerrainBakeQuality, bakeNotice, terrainBakeQuality } from "./terrainBakeQuality";

const here = dirname(fileURLToPath(import.meta.url));

test("a capable machine keeps MapLibre's own bake; software GL or a sustained overload gets the lean one", () => {
  assert.equal(terrainBakeQuality("full", false), 2);
  assert.equal(terrainBakeQuality("reduced", false), 2);
  assert.equal(terrainBakeQuality(undefined, false), 2); // not classified yet: no change
  assert.equal(terrainBakeQuality("minimal", false), 1);
  assert.equal(terrainBakeQuality("full", true), 1);
  assert.equal(terrainBakeQuality("reduced", true), 1);
});

/** a stand-in for MapLibre's RenderToTexture: records what it was built with */
function fakeMap(q = 2) {
  const log: string[] = [];
  class Rtt {
    painter: unknown; terrain: { qualityFactor: number };
    constructor(painter: unknown, terrain: { qualityFactor: number }) { this.painter = painter; this.terrain = terrain; log.push(`new@${terrain.qualityFactor}`); }
    destruct() { log.push("destruct"); }
  }
  const terrain = { qualityFactor: q, tileManager: { freeRtt: () => log.push("freeRtt") } };
  const painter: { renderToTexture: Rtt | null } = { renderToTexture: null };
  painter.renderToTexture = new Rtt(painter, terrain);
  log.length = 0;
  return { map: { terrain, painter }, log, Rtt };
}

test("applying a quality rebuilds the bake pool at the new size and frees every tile's bake", () => {
  const { map, log, Rtt } = fakeMap(2);
  const before = map.painter.renderToTexture;
  assert.equal(applyTerrainBakeQuality(map as never, 1), "applied");
  assert.equal(map.terrain.qualityFactor, 1);
  assert.notEqual(map.painter.renderToTexture, before);
  assert.ok(map.painter.renderToTexture instanceof Rtt);
  assert.deepEqual(log, ["destruct", "new@1", "freeRtt"]); // old pool freed before the new one is built
  assert.equal(applyTerrainBakeQuality(map as never, 1), "unchanged");
  assert.equal(applyTerrainBakeQuality(map as never, 2), "applied"); // overload cleared: full resolution back
  assert.equal(map.terrain.qualityFactor, 2);
});

test("no terrain, a MapLibre without the internals, or a value outside the two levels changes nothing", () => {
  assert.equal(applyTerrainBakeQuality(null, 1), "unsupported");
  assert.equal(applyTerrainBakeQuality({ terrain: null, painter: null }, 1), "unsupported");
  const { map } = fakeMap(2);
  assert.equal(applyTerrainBakeQuality({ terrain: { qualityFactor: "2" }, painter: map.painter } as never, 1), "unsupported");
  assert.equal(applyTerrainBakeQuality(map as never, 3), "unsupported");
  assert.equal(applyTerrainBakeQuality(map as never, 0.5), "unsupported");
  assert.equal(map.terrain.qualityFactor, 2);
});

test("a pool whose destruct throws (context already lost) does not stop the switch", () => {
  const { map } = fakeMap(2);
  (map.painter.renderToTexture as { destruct: () => void }).destruct = () => { throw new Error("lost"); };
  assert.equal(applyTerrainBakeQuality(map as never, 1), "applied");
  assert.equal(map.terrain.qualityFactor, 1);
});

test("the user is told when the bake is lean, and nothing when it is full", () => {
  assert.match(bakeNotice(TERRAIN_BAKE.lean) ?? "", /half resolution.*stay on/);
  assert.equal(bakeNotice(TERRAIN_BAKE.full), null);
});

// PIN: the installed MapLibre still sizes the bake from terrain.qualityFactor
// and builds it the way applyTerrainBakeQuality rebuilds it. An upgrade that
// moves either must fail here, not leave the lever silently inert.
test("the installed maplibre-gl sizes its terrain bake from terrain.qualityFactor", () => {
  const req = createRequire(import.meta.url);
  const pkgDir = dirname(req.resolve("maplibre-gl/package.json"));
  const prod = readFileSync(join(pkgDir, "dist", "maplibre-gl.js"), "utf8");
  assert.ok(prod.includes("qualityFactor=2"), "maplibre-gl no longer defaults terrain qualityFactor to 2");
  const dev = readFileSync(join(pkgDir, "dist", "maplibre-gl-dev.js"), "utf8");
  assert.ok(/new RenderPool\(painter\.context, \d+, terrain\.tileManager\.tileSize \* terrain\.qualityFactor\)/.test(dev),
    "the bake pool is no longer sized tileSize * qualityFactor");
  assert.ok(dev.includes("this.painter.renderToTexture = new RenderToTexture(this.painter, this.terrain);"),
    "Map.setTerrain no longer builds the bake as new RenderToTexture(painter, terrain)");
  assert.ok(/freeRtt\(tileID\) \{/.test(dev), "the terrain tile manager no longer has freeRtt");
});

test("datamap applies the bake quality after every setTerrain and on the governor's readings", () => {
  const src = readFileSync(join(here, "..", "pages", "datamap.tsx"), "utf8");
  const set = src.indexOf("map.setTerrain(meshSource ?");
  assert.ok(set > 0, "terrain effect not found");
  assert.ok(src.slice(set, set + 600).includes("syncTerrainBake("), "the terrain effect does not size the new bake");
  assert.ok((src.match(/syncTerrainBake\(/g) ?? []).length >= 3, "the governor does not resize the bake on tier/overload changes");
});
