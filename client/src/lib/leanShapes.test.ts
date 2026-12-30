import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";

import { dropShapes, EXTENT, LAST_ZOOM, LeanShapes, MARGIN, SHAPES_LAYER, SHAPES_SCHEME, shapesSource, TOLERANCE, type Shape } from "./leanShapes.ts";
import { outlineFeatures, type CaDoc } from "./classAirspace/classAirspaceModel.ts";

const require = createRequire(import.meta.url), of = (name: string, file: string) => import(pathToFileURL(join(dirname(require.resolve("maplibre-gl/package.json")), "..", name, file)).href);
// the very libraries MapLibre's helper cuts and its tiles are read with
const { GeoJSONVT } = await of("@maplibre/geojson-vt", "dist/geojson-vt.mjs");
const { VectorTile } = await of("@mapbox/vector-tile", "index.js");
const { PbfReader, default: Pbf } = await of("pbf", "index.js");
type Ring = [number, number][];
const read = (bytes: Uint8Array): { props: Record<string, unknown>; type: number; rings: Ring[] }[] => {
  if (!bytes.length) return [];
  const layer = new VectorTile(new (PbfReader ?? Pbf)(bytes)).layers[SHAPES_LAYER];
  assert.equal(layer.extent, EXTENT);
  return Array.from({ length: layer.length }, (_, i) => { const f = layer.feature(i); return { props: { ...f.properties }, type: f.type, rings: f.loadGeometry().map((r: { x: number; y: number }[]) => r.map((p) => [p.x, p.y] as [number, number])) }; });
};
type Fc = { type: "FeatureCollection"; features: { properties: Record<string, string | number>; geometry: { type: string; coordinates: never } }[] };
const stock = (fc: Fc) => new GeoJSONVT(fc, { buffer: MARGIN, tolerance: TOLERANCE, extent: EXTENT, maxZoom: LAST_ZOOM, indexMaxZoom: 5, indexMaxPoints: 100000, lineMetrics: false, generateId: false });
const SEEN = 1024; // dots around a tile that a line's width could still show
const inside = (r: Ring) => r.filter(([x, y]) => x > -SEEN && y > -SEEN && x < EXTENT + SEEN && y < EXTENT + SEEN);
/** both ways of cutting the same tile: the same shapes, tags, order and corners, one dot of 8,192 apart at most */
function same(index: ReturnType<typeof stock>, lean: LeanShapes, z: number, x: number, y: number): number {
  const want = ((index.getTile(z, x, y)?.features ?? []) as { type: number; tags: Record<string, unknown>; geometry: Ring[] }[])
    .map((f) => ({ ...f, geometry: f.geometry.filter((r) => r.length > (f.type === 3 ? 3 : 1)) })).filter((f) => f.geometry.some((r) => inside(r).length));
  const got = read(lean.tile(z, x, y)).filter((f) => f.rings.some((r) => inside(r).length));
  const at = `${z}/${x}/${y}`; let corners = 0;
  assert.deepEqual(got.map((f) => f.props), want.map((f) => ({ ...f.tags })), at);
  got.forEach((f, i) => {
    assert.equal(f.type, want[i].type);
    assert.equal(f.rings.length, want[i].geometry.length, at);
    f.rings.forEach((r, k) => {
      const a = inside(r), b = inside(want[i].geometry[k]);
      assert.equal(a.length, b.length, `${at} shape ${i} ring ${k}`);
      a.forEach((p, j) => assert.ok(Math.abs(p[0] - b[j][0]) <= 1 && Math.abs(p[1] - b[j][1]) <= 1, `${at} shape ${i} corner ${j}: ${p} / ${b[j]}`));
      corners += a.length;
    });
  });
  return corners;
}
const tileAt = (lon: number, lat: number, z: number): [number, number] => { const s = Math.sin((lat * Math.PI) / 180), n = 2 ** z; return [Math.floor((lon / 360 + 0.5) * n), Math.floor((0.5 - Math.log((1 + s) / (1 - s)) / 4 / Math.PI) * n)]; };

const doc = JSON.parse(readFileSync(new URL("../../public/airspace/class_airspace.json", import.meta.url), "utf8")) as CaDoc;
const fc = outlineFeatures(doc) as unknown as Fc;
const shapes: Shape[] = fc.features.map((f) => ({ props: f.properties, rings: f.geometry.coordinates }));

test("the real airspace file: every tile holds what MapLibre's own helper would cut, corner by corner", () => {
  const index = stock(fc), lean = new LeanShapes(shapes);
  let corners = 0, tiles = 0;
  const seen = new Set<string>();
  const look = (z: number, x: number, y: number) => { const k = `${z}/${x}/${y}`; if (seen.has(k) || y < 0 || y >= 2 ** z) return; seen.add(k); corners += same(index, lean, z, x, y); tiles++; };
  for (let z = 0; z <= 4; z++) for (let x = 0; x < 2 ** z; x++) for (let y = 0; y < 2 ** z; y++) look(z, x, y);
  // cities, Alaska, Hawaii, Puerto Rico, Guam, and the Aleutians across the 180° line, at every zoom, with the neighbours
  for (const [lon, lat] of [[-80.84, 35.22], [-73.9, 40.7], [-118.3, 33.9], [-149.9, 61.2], [-157.9, 21.3], [-66, 18.4], [144.8, 13.5], [179.3, 51.6], [-176.6, 51.9]])
    for (let z = 5; z <= LAST_ZOOM; z++) { const [x, y] = tileAt(lon, lat, z); for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) look(z, (x + i + 2 ** z) % 2 ** z, y + j); }
  assert.ok(tiles > 1000 && corners > 100_000, `${tiles} tiles, ${corners} corners compared`);
});

test("it holds the corners to the last published digit, in a small part of the memory", () => {
  const lean = new LeanShapes(shapes);
  assert.equal(lean.step, 1e5);
  let k = 0;
  for (const s of shapes) for (const r of s.rings) for (const p of r) { assert.equal(lean.corners[k++] / lean.step, p[0]); assert.equal(lean.corners[k++] / lean.step, p[1]); }
  assert.ok(lean.bytes < 3.5e6, `${lean.bytes} bytes`);
  // more digits than any step holds: kept as they are
  const odd = new LeanShapes([{ props: { a: 1 }, rings: [[[Math.PI, 1 / 3], [4, 0], [4, 1], [Math.PI, 1 / 3]]] }]);
  assert.equal(odd.step, 1); assert.equal(odd.corners[0], Math.PI);
});

test("lines, holes, words and numbers of every kind, and a shape across the 180° line", () => {
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const walk = (lon: number, lat: number, n: number, d: number) => { const l: number[][] = []; for (let i = 0; i < n; i++) { l.push([+lon.toFixed(5), +lat.toFixed(5)]); lon += (rnd() - .4) * d; lat += (rnd() - .5) * d; } return l; };
  const lines = [walk(-80, 35, 400, .3), walk(178, 10, 300, .2), walk(20, -30, 50, 2)].map((l, i) => ({ props: { n: `é${i}`, v: i - 1.5, big: 2 ** 33, neg: -1 - i } as Record<string, string | number>, rings: [l] }));
  const lfc = { type: "FeatureCollection", features: lines.map((s) => ({ type: "Feature", properties: s.props, geometry: { type: "LineString", coordinates: s.rings[0] } })) } as unknown as Fc;
  const index = stock(lfc), lean = new LeanShapes(lines, false); let n = 0;
  for (let z = 0; z <= 4; z++) for (let x = 0; x < 2 ** z; x++) for (let y = 0; y < 2 ** z; y++) n += same(index, lean, z, x, y);
  for (const l of lines) for (let z = 5; z <= 14; z++) for (const p of l.rings[0].filter((_, i) => i % 40 === 0)) if (Math.abs(p[0]) < 180) n += same(index, lean, z, ...tileAt(p[0], p[1], z));
  assert.ok(n > 5000, `${n}`);
  const box = (x: number, y: number, d: number) => [[x - d, y - d], [x + d, y - d], [x + d, y + d], [x - d, y + d], [x - d, y - d]];
  const holes = [{ props: { i: 0 }, rings: [box(180, 0, 6), box(180, 0, 2)] }, { props: { i: 1 }, rings: [box(-179, 3, 3)] }];
  const hfc = { type: "FeatureCollection", features: holes.map((s) => ({ type: "Feature", properties: s.props, geometry: { type: "Polygon", coordinates: s.rings } })) } as unknown as Fc;
  const hi = stock(hfc), hl = new LeanShapes(holes);
  for (let z = 0; z <= 6; z++) for (let x = 0; x < 2 ** z; x++) for (let y = 0; y < 2 ** z; y++) same(hi, hl, z, x, y);
});

test("the protocol: set up once a map library, tiles by name, nothing after the shapes are gone", async () => {
  let load: ((p: { url: string }) => Promise<{ data: Uint8Array }>) | undefined, added = 0;
  const lib = { addProtocol: (name: string, f: typeof load) => { assert.equal(name, SHAPES_SCHEME); added++; load = f; } };
  const one = [{ props: { i: 3 }, rings: [[[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]] }], a = shapesSource(lib, "box", new LeanShapes(one)), b = shapesSource(lib, "box", new LeanShapes(one));
  assert.equal(added, 1); assert.notEqual(a.tiles[0], b.tiles[0], "new shapes, new addresses: no old tile is taken for a new one");
  assert.deepEqual([b.type, b.minzoom, b.maxzoom], ["vector", 0, LAST_ZOOM]);
  const ask = (t: string) => load!({ url: t.replace("{z}", "0").replace("{x}", "0").replace("{y}", "0") });
  assert.deepEqual(read((await ask(b.tiles[0])).data).map((f) => f.props), [{ i: 3 }]);
  assert.equal((await ask(b.tiles[0].replace("/{z}/{x}/{y}", "/3/0/0"))).data.length, 0, "an empty tile");
  dropShapes("box");
  assert.equal((await ask(b.tiles[0])).data.length, 0);
});

test("contract with the installed maplibre-gl: the settings its GeoJSON source cuts with", () => {
  const ml = (f: string) => readFileSync(join(dirname(require.resolve("maplibre-gl/package.json")), "src", f), "utf8"), g = ml("source/geojson_source.ts");
  assert.match(g, /this\.maxzoom = 18;/); assert.match(g, /this\.tileSize = 512;/);
  assert.match(g, /options\.buffer !== undefined \? options\.buffer : 128/); assert.match(g, /options\.tolerance !== undefined \? options\.tolerance : 0\.375/);
  assert.match(g, /return pixelValue \* \(EXTENT \/ this\.tileSize\);/); assert.match(ml("data/extent.ts"), /EXTENT = 8192/);
  assert.equal(128 * (EXTENT / 512), MARGIN); assert.equal(0.375 * (EXTENT / 512), TOLERANCE);
});
