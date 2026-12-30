import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { cutterOf, fixedSource, LeanPoints } from "./leanPoints.ts";
import { EXTENT, LAST_ZOOM, LeanShapes, MARGIN, serveShapes, SHAPES_LAYER, TOLERANCE, type ShapeProps } from "./leanShapes.ts";
import { dcFeatures, dcLayerDef, addDataCenterLayer, removeDataCenterLayer } from "./dataCenters.ts";
import { sensorFeatures, sensorLayerDef } from "./oceanSensors.ts";
import { platformLayerDef } from "./offshorePlatforms.ts";
import { mineralLayerDef } from "./criticalMinerals.ts";
import { cableLandingLayerDef, cableLandingPoints } from "./submarineCables.ts";

const require = createRequire(import.meta.url), of = (name: string, file: string) => import(pathToFileURL(join(dirname(require.resolve("maplibre-gl/package.json")), "..", name, file)).href);
// the very libraries MapLibre's helper cuts and its tiles are read with
const { GeoJSONVT } = await of("@maplibre/geojson-vt", "dist/geojson-vt.mjs");
const { VectorTile } = await of("@mapbox/vector-tile", "index.js");
const { PbfReader, default: Pbf } = await of("pbf", "index.js");
const file = (name: string) => JSON.parse(readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../../public", name), "utf8"));
type Fc = { type: string; features: { properties: ShapeProps; geometry: { type: string; coordinates: [number, number] } }[] };
type Dot = { props: Record<string, unknown>; at: [number, number] };
const read = (bytes: Uint8Array): Dot[] => {
  if (!bytes.length) return [];
  const layer = new VectorTile(new (PbfReader ?? Pbf)(bytes)).layers[SHAPES_LAYER];
  assert.equal(layer.extent, EXTENT);
  return Array.from({ length: layer.length }, (_, i) => { const f = layer.feature(i), g = f.loadGeometry(); assert.deepEqual([f.type, g.length, g[0].length], [1, 1, 1]); return { props: { ...f.properties }, at: [g[0][0].x, g[0][0].y] }; });
};
/** a tag as it comes out of a tile of a GeoJSON source: nothing for null, JSON for a list or an object */
const told = (p: ShapeProps) => Object.fromEntries(Object.entries(p).filter(([, v]) => v != null).map(([k, v]) => [k, typeof v === "object" ? JSON.stringify(v) : v]));
const lean = (fc: Fc) => LeanPoints.of(fc.features.map((f) => ({ lon: f.geometry.coordinates[0], lat: f.geometry.coordinates[1], props: f.properties })));

const LISTS: [string, () => Fc][] = [
  ["data centers", () => dcFeatures(file("datacenters/data_centers.json")) as Fc],
  ["ocean sensors", () => sensorFeatures(file("ocean/ocean_sensors.json")) as Fc],
  ["offshore platforms", () => file("platforms/offshore_platforms.json")],
  ["critical minerals", () => file("minerals/critical_minerals.json")],
  ["cable landings", () => cableLandingPoints(file("cables/submarine_cables_extra.json")) as Fc],
];
for (const [name, load] of LISTS) test(`${name}: every tile holds the same points, in the same order, at the same dot, with the same tags`, () => {
  const fc = load(), index = new GeoJSONVT(fc, { buffer: MARGIN, tolerance: TOLERANCE, extent: EXTENT, maxZoom: LAST_ZOOM, indexMaxZoom: 5, indexMaxPoints: 100000, lineMetrics: false, generateId: false }), mine = lean(fc);
  assert.ok(fc.features.length > 1000 && fc.features.every((f) => f.geometry.type === "Point"));
  assert.equal(mine.count, fc.features.length);
  let seen = 0;
  const same = (z: number, x: number, y: number) => {
    const want = ((index.getTile(z, x, y)?.features ?? []) as { tags: ShapeProps; geometry: [number, number][] }[]).map((f) => ({ props: told(f.tags), at: f.geometry[0].map((v) => v + 0) }));
    assert.deepEqual(read(mine.tile(z, x, y)), want, `${z}/${x}/${y}`);
    seen += want.length;
  };
  for (let z = 0; z <= 3; z++) for (let x = 0; x < 2 ** z; x++) for (let y = 0; y < 2 ** z; y++) same(z, x, y);
  for (const f of fc.features.filter((_, i) => i % Math.ceil(fc.features.length / 25) === 0)) {
    const [lon, lat] = f.geometry.coordinates;
    for (const z of [5, 8, 11, 14, 18]) same(z, Math.min(2 ** z - 1, Math.floor((lon / 360 + 0.5) * 2 ** z)), Math.floor((0.5 - Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)) / (2 * Math.PI)) * 2 ** z));
  }
  assert.ok(seen > fc.features.length * 4);
});

test("odd tags, the date line, and an empty list", () => {
  const p = LeanPoints.of([{ lon: 179.9, lat: -17, props: { a: null, b: [1, "x"], c: { d: 1 }, e: true, f: -2.5, g: "é" } }, { lon: -179.9, lat: -17, props: {} }]);
  assert.deepEqual(read(p.tile(4, 0, 8)).map((d) => d.props), [{}, { b: '[1,"x"]', c: '{"d":1}', e: true, f: -2.5, g: "é" }], "the one from beyond the line too");
  assert.deepEqual(read(p.tile(4, 15, 8)).map((d) => d.at[0]), [read(p.tile(4, 15, 8))[0].at[0], read(p.tile(4, 15, 8))[1].at[0]]);
  assert.equal(read(p.tile(4, 15, 8)).length, 2);
  assert.equal(LeanPoints.of([]).tile(0, 0, 0).length, 0);
});

test("the helper gives the very bytes the page would, for points and for lines", () => {
  const p = lean(LISTS[0][1]()), copy = cutterOf(structuredClone(p.parts()));
  assert.ok(copy instanceof LeanPoints);
  assert.equal(Buffer.compare(Buffer.from(copy.tile(5, 8, 12)), Buffer.from(p.tile(5, 8, 12))), 0);
  const line = new LeanShapes([{ props: { k: 1 }, rings: [[[0, 0], [5, 5]]] }], false), back = cutterOf(structuredClone(line.parts()));
  assert.ok(back instanceof LeanShapes);
  assert.equal(Buffer.compare(Buffer.from(back.tile(1, 1, 0)), Buffer.from(line.tile(1, 1, 0))), 0);
});

test("the layers name the part of the tile they draw; a source comes and goes with its list", async () => {
  for (const def of [dcLayerDef(), sensorLayerDef(), platformLayerDef(), mineralLayerDef(), cableLandingLayerDef()]) assert.equal(def["source-layer"], SHAPES_LAYER, String(def.id));
  let load: ((p: { url: string }) => Promise<{ data: Uint8Array | ArrayBuffer }>) | null = null;
  serveShapes({ addProtocol: (_n, f) => { load = f; } });
  const at = new Map<string, { type?: string; tiles?: string[]; attribution?: string }>(), layers = new Map<string, unknown>();
  const map = { getSource: (id: string) => at.get(id), addSource: (id: string, s: unknown) => { at.set(id, s as object); }, removeSource: (id: string) => { at.delete(id); }, getLayer: (id: string) => layers.get(id), addLayer: (d: unknown) => { layers.set((d as { id: string }).id, d); }, removeLayer: (id: string) => { layers.delete(id); } };
  addDataCenterLayer(map, { rows: [{ lat: 10, lon: 20, op: "A" }] } as never);
  const s = at.get("data-centers")!, ask = async () => read(new Uint8Array((await load!({ url: s.tiles![0].replace("{z}/{x}/{y}", "0/0/0") })).data));
  assert.equal(s.type, "vector"); assert.match(s.attribution!, /OpenStreetMap/);
  assert.deepEqual((await ask()).map((d) => d.props), [{ i: 0, c: "named" }]);
  assert.equal(removeDataCenterLayer(map), true);
  assert.deepEqual([at.size, layers.size, await ask()], [0, 0, []]);
  assert.match(fixedSource("lines", { features: [{ properties: {}, geometry: { type: "LineString", coordinates: [[0, 0], [1, 1]] } }] }).tiles[0], /^vt-shapes:\/\/lines\//);
});
