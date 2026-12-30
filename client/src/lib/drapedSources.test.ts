// drapedSources.test.ts — which ground tile each source's tiles lie on, kept from frame to frame (loadedMap.ts J):
// MapLibre's own class run beside it.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { drapeDrapedOnly, terrainTileMatches } from "./loadedMap.ts";
import { installTerrainBakeBatcher } from "./terrainBakeBatcher.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const dir = mkdtempSync(join(tmpdir(), "draped-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
const want: Record<string, string> = { RenderToTexture: "webgl/render_to_texture.ts", TerrainTileManager: "tile/terrain_tile_manager.ts", OverscaledTileID: "tile/tile_id.ts", ImageSource: "source/image_source.ts" };
(require("esbuild") as typeof import("esbuild")).buildSync({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } }, define: { self: "globalThis", window: "globalThis" },
});
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
let copies = 0;
const load = async (): Promise<Any> => import(`${join(dir, "ml.mjs")}?${++copies}`);
const rnd = (seed: number) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;

interface Look { ground: [number, number][]; sources: { z: number; tiles: [number, number][]; revision: number; type: string; image?: boolean }[] }
/** one map flown through `looks`; what each frame sorted, and which ground tiles have to be drawn again */
async function fly(ours: boolean, looks: Look[]) {
  const M = await load(), tm = Object.create(M.TerrainTileManager.prototype), rtt = Object.create(M.RenderToTexture.prototype), out: unknown[] = [];
  let read = 0;
  Object.assign(tm, { _tiles: {}, _renderableTilesKeys: [] }); rtt.terrain = { tileManager: tm };
  if (ours) { terrainTileMatches(tm); drapeDrapedOnly(rtt); }
  const id = new Map<string, Any>(), tileID = (z: number, x: number, y: number) => { const k = `${z}/${x}/${y}`; return id.get(k) ?? id.set(k, new M.OverscaledTileID(z, 0, z, x, y)).get(k); };
  const picture = Object.create(M.ImageSource.prototype), ranges = { minTileX: 1120, maxTileX: 1121, minTileXWrapped: 1120, maxTileXWrapped: 1121, minTileY: 1600, maxTileY: 1601 };
  const tileManagers: Any = {}, layers: Any = {}, order: string[] = [];
  looks[0].sources.forEach((_, s) => {
    let at: Look["sources"][0];
    tileManagers[`s${s}`] = { set: (l: Any) => { at = l; }, getVisibleCoordinates: () => { read++; return at.tiles.map(([x, y]) => tileID(at.z, x, y)); }, getSource: () => (at.image ? picture : {}), getState: () => ({ revision: at.revision }) };
    for (const k of [0, 1]) { order.push(`l${s}-${k}`); layers[`l${s}-${k}`] = { id: `l${s}-${k}`, source: `s${s}`, isHidden: () => false, get type() { return at.type; } }; }
  });
  for (const l of looks) {
    picture.terrainTileRanges = { 12: { ...ranges, maxTileX: 1121 + (out.length >> 5) % 3, maxTileXWrapped: 1121 + (out.length >> 5) % 3 } }; // it is moved now and then
    tm._renderableTilesKeys = l.ground.map(([x, y]) => { const t = tileID(12, x, y); tm._tiles[t.key] ??= { tileID: t, rtt: [], rttFingerprint: {} }; return t.key; });
    l.sources.forEach((s, i) => tileManagers[`s${i}`].set(s));
    rtt.prepareForRender({ _order: order, _layers: layers, tileManagers }, 12);
    const draped = Object.keys(rtt._rttFingerprints).filter((s) => l.sources[+s.slice(1)].type !== "symbol").sort();
    out.push({ again: rtt._renderableTiles.map((t: Any) => t.rtt.length === 0), draped: draped.map((s) => [s, Object.fromEntries(Object.entries(rtt._rttFingerprints[s]).sort()), Object.fromEntries(Object.entries(rtt._coordsAscending[s] as Any).sort().map(([k, v]: Any) => [k, v.map((c: Any) => [c.key, [...(c.terrainRttPosMatrix32f ?? [])]])]))]) });
    // drawn into the ground, as MapLibre notes it; a busy map keeps some old pictures for a later frame (terrainBakeBatcher)
    for (const [i, t] of rtt._renderableTiles.entries()) { t.rtt = [{}]; if ((i * 7 + out.length) % 5 === 0) continue; for (const s of draped) t.rttFingerprint[s] = rtt._rttFingerprints[s][t.tileID.key]; }
  }
  return { out, read };
}

test("every ground tile gets the same tiles of every source, and is drawn again in the same frames", async () => {
  const r = rnd(11), looks: Look[] = [];
  let l: Look = { ground: Array.from({ length: 20 }, (_, i) => [1120 + (i % 5), 1600 + Math.floor(i / 5)]), sources: Array.from({ length: 16 }, (_, s) => ({ z: 9 + (s % 4), tiles: [], revision: 0, type: ["fill", "line", "raster", "symbol"][s % 4 === 3 ? s % 3 : s % 4], image: s === 5 })) };
  for (const s of l.sources) s.tiles = Array.from({ length: 6 }, (_, i) => [(1120 >> (12 - s.z)) + (i % 3), (1600 >> (12 - s.z)) + Math.floor(i / 3)]);
  for (let f = 0; f < 400; f++) {
    l = structuredClone(l);
    const s = l.sources[Math.floor(r() * 16)], e = r();
    if (e < 0.15) s.revision++; // new colours, new data
    else if (e < 0.3) { if (s.tiles.length) s.tiles.splice(Math.floor(r() * s.tiles.length), 1); }
    else if (e < 0.45) s.tiles.push([(1120 >> (12 - s.z)) + 3 + Math.floor(r() * 3), (1600 >> (12 - s.z)) + Math.floor(r() * 3)]);
    else if (e < 0.5) s.tiles.reverse();
    else if (e < 0.6) { l.ground.shift(); l.ground.push([1120 + Math.floor(r() * 9), 1605 + Math.floor(f / 40)]); l.ground = [...new Map(l.ground.map((g) => [g.join(), g])).values()]; }
    else if (e < 0.63) s.type = s.type === "symbol" ? "fill" : "symbol"; // a layer's place in the ground comes and goes
    looks.push(l);
  }
  const a = await fly(false, looks), b = await fly(true, looks);
  for (let i = 0; i < looks.length; i++) assert.deepEqual(b.out[i], a.out[i], `frame ${i}`);
  assert.ok(a.out.some((o: Any) => o.again.some(Boolean)) && a.out.some((o: Any) => !o.again.some(Boolean)));
});

test("a large window that turns: pieces of the ground come and go on every frame, layers are switched off and on", async () => {
  const r = rnd(5), looks: Look[] = [], types = ["fill", "line", "raster"];
  const at = (z: number, n: number, x: number, y: number): [number, number][] => [...new Map(Array.from({ length: n }, () => [(1120 + x + Math.floor(r() * 7)) >> (12 - z), (1600 + y + Math.floor(r() * 5)) >> (12 - z)] as [number, number]).map((t) => [t.join(), t])).values()];
  let l: Look = { ground: at(12, 22, 0, 0), sources: Array.from({ length: 12 }, (_, s) => ({ z: 9 + (s % 5), tiles: s % 5 === 4 ? [[2241, 3201], [2242, 3203]] as [number, number][] : at(9 + (s % 5), 9, 0, 0), revision: s % 2 ? 0 : 3, type: types[s % 3] })) };
  for (let f = 0; f < 500; f++) {
    l = structuredClone(l);
    const x = Math.floor(f / 60);
    if (r() < 0.8) { l.ground.splice(Math.floor(r() * l.ground.length), 1 + Math.floor(r() * 2)); l.ground = [...new Map([...l.ground, ...at(12, 2, x, 0)].map((g) => [g.join(), g])).values()]; }
    if (r() < 0.05) l.ground.reverse();
    for (const [i, s] of l.sources.entries()) {
      if (r() < 0.06) s.type = s.type === "symbol" ? types[i % 3] : "symbol"; // away for a while, or for one frame
      if (s.z < 13 && r() < 0.15) s.tiles = [...new Map([...s.tiles.slice(r() < 0.5 ? 1 : 0), ...at(s.z, 1, x, 0)].map((t) => [t.join(), t])).values()];
      if (r() < 0.02) s.revision++;
    }
    looks.push(l);
  }
  const a = await fly(false, looks), b = await fly(true, looks);
  for (let i = 0; i < looks.length; i++) assert.deepEqual(b.out[i], a.out[i], `frame ${i}`);
});

test("nothing is sorted while nothing moves", async () => {
  const { RenderToTexture, TerrainTileManager, OverscaledTileID } = await load();
  const tm = Object.create(TerrainTileManager.prototype), rtt = Object.create(RenderToTexture.prototype), g = new OverscaledTileID(5, 0, 5, 3, 3);
  let sorted = 0;
  Object.assign(tm, { _tiles: { [g.key]: { tileID: g, rtt: [], rttFingerprint: {} } }, _renderableTilesKeys: [g.key], getTerrainCoords: () => { sorted++; return { [g.key]: g }; } });
  rtt.terrain = { tileManager: tm };
  const undo = drapeDrapedOnly(rtt), style = { _order: ["l"], _layers: { l: { id: "l", type: "fill", source: "s", isHidden: () => false } }, tileManagers: { s: { getVisibleCoordinates: () => [g], getSource: () => ({}), getState: () => ({ revision: 1 }) } } };
  for (let i = 0; i < 9; i++) rtt.prepareForRender(style, 5);
  assert.equal(sorted, 1); assert.equal(rtt._coordsAscending.s[g.key][0], g);
  undo(); rtt.prepareForRender(style, 5); assert.equal(sorted, 2);
});

test("a ground picture the batcher keeps back stays back, whichever of the two came first", async () => {
  for (const first of ["batcher", "sources"]) {
    const { RenderToTexture, TerrainTileManager, OverscaledTileID } = await load();
    const tm = Object.create(TerrainTileManager.prototype), rtt = Object.create(RenderToTexture.prototype);
    const ground = [0, 1, 2].map((x) => new OverscaledTileID(5, 0, 5, 3 + x, 3));
    Object.assign(tm, { _tiles: Object.fromEntries(ground.map((g) => [g.key, { tileID: g, rtt: [], rttFingerprint: {} }])), _renderableTilesKeys: ground.map((g) => g.key) });
    let revision = 1, now = 0;
    const transform = { zoom: 5, pitch: 0, bearing: 0, center: { lng: 0, lat: 0 } };
    const painter = { renderToTexture: rtt, transform };
    Object.assign(rtt, { terrain: { tileManager: tm }, painter, pool: {} });
    const batcher = () => installTerrainBakeBatcher({ painter, on() {}, off() {}, triggerRepaint() {} }, undefined, () => now);
    if (first === "batcher") batcher();
    const undo = drapeDrapedOnly(rtt);
    if (first === "sources") batcher();
    const style = { _order: ["l"], _layers: { l: { id: "l", type: "fill", source: "s", isHidden: () => false } }, tileManagers: { s: { getVisibleCoordinates: () => ground, getSource: () => ({}), getState: () => ({ revision }) } } };
    let drawn = 0;
    const frame = () => { // the map moves; what has no picture is drawn, as MapLibre does
      now += 30; transform.center.lng += 0.01;
      rtt.prepareForRender(style, 5);
      for (const t of rtt._renderableTiles) if (!t.rtt.length) { drawn++; t.rtt = [{}]; t.rttFingerprint.s = rtt._rttFingerprints.s[t.tileID.key]; }
    };
    frame(); frame();
    assert.equal(drawn, 3, first);
    revision++; // the source has something new, and then stays as it is
    for (let i = 0; i < 20; i++) frame();
    assert.equal(drawn, 3, `${first}: nothing is drawn again while the map moves`);
    undo();
  }
});
