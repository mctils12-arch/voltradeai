// groundStandIn.test.ts — new pieces of 3D ground, on MapLibre's own render-to-texture
// class, tile ids and picture pool. The graphics chip is played by arrays: every dot of
// a picture says which place on Earth it shows, from which layer, and how sharp.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { createStandIns, LEVELS, newPictures, NEW_LEAST, NEW_MS, planNew, STILL } from "./groundStandIn.ts";
import { installTerrainBakeBatcher } from "./terrainBakeBatcher.ts";
import { drapeDrapedOnly, terrainTileMatches } from "./loadedMap.ts";
import { installGroundPictures } from "./groundPictures.ts";

const require = createRequire(import.meta.url);
const ML = join(dirname(require.resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const dir = mkdtempSync(join(tmpdir(), "stand-in-"));
writeFileSync(join(dir, "none.cjs"), "module.exports = {}");
writeFileSync(join(dir, "draw_terrain.ts"), "export const drawTerrain = (painter, terrain, tiles, options) => painter.show(tiles, options);");
const want: Record<string, string> = { RenderToTexture: "webgl/render_to_texture.ts", TerrainTileManager: "tile/terrain_tile_manager.ts", OverscaledTileID: "tile/tile_id.ts" };
await (require("esbuild") as typeof import("esbuild")).build({
  stdin: { contents: Object.entries(want).map(([n, p]) => `export { ${n} } from ${JSON.stringify(join(ML, p))};`).join("\n"), resolveDir: ML, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: join(dir, "ml.mjs"), alias: { "@maplibre/mlt": join(dir, "none.cjs") }, logLevel: "error", tsconfigRaw: { compilerOptions: { useDefineForClassFields: false } }, define: { self: "globalThis", window: "globalThis" },
  plugins: [{ name: "screen", setup(b) { b.onResolve({ filter: /draw\/draw_terrain$/ }, () => ({ path: join(dir, "draw_terrain.ts") })); } }],
});
type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any
let copies = 0;

const N = 32; // dots along the side of a picture
/** a dot: the place it shows (0 to 1 across the world), its zoom level, and the layers drawn there */
interface Dot { x: number; y: number; z: number; layers: string[] }

interface Opts { ours?: boolean; layers?: number; cost?: number; photo?: boolean; split?: boolean; most?: number }
async function rig({ ours = true, layers = 40, cost = 5, photo = true, split = false }: Opts = {}) {
  const M = await import(`${join(dir, "ml.mjs")}?${++copies}`);
  let now = 1000, read: Any = null, draw: Any = null;
  const box = (a: number, b: number) => [Math.min(a, b), Math.max(a, b)];
  const gl: Any = { READ_FRAMEBUFFER: 1, COLOR_BUFFER_BIT: 2, LINEAR: 3, blits: 0,
    bindFramebuffer(_: number, f: Any) { read = f; },
    blitFramebuffer(sx0: number, sy0: number, sx1: number, sy1: number, dx0: number, dy0: number, dx1: number, dy1: number) {
      assert.notEqual(read, draw, "a picture is never copied onto itself"); gl.blits++;
      for (const v of [sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1]) assert.ok(v >= 0 && v <= N && Number.isInteger(v));
      const from = read.dots.slice(); assert.ok(from.length, "what is copied has been drawn");
      const [l, r] = box(dx0, dx1), [b, t] = box(dy0, dy1);
      for (let y = b; y < t; y++) for (let x = l; x < r; x++)
        draw.dots[y * N + x] = from[Math.floor(sy0 + (y + 0.5 - dy0) * (sy1 - sy0) / (dy1 - dy0)) * N + Math.floor(sx0 + (x + 0.5 - dx0) * (sx1 - sx0) / (dx1 - dx0))];
    } };
  const context: Any = { gl, bindFramebuffer: { set: (f: Any) => { draw = read = f; } }, viewport: { set() {} }, clear: () => { draw.dots = []; }, createRenderbuffer: () => ({}) };
  const tm = Object.create(M.TerrainTileManager.prototype);
  Object.assign(tm, { _tiles: {}, _renderableTilesKeys: [], tileSize: N });
  const drawn: { key: string; layers: number }[] = [];
  let screen: { key: string; stack: number; dots: Dot[] }[] = [];
  const ids = Array.from({ length: layers }, (_, i) => `l${i}`);
  const _order = [...(photo ? ["pin", "photo"] : []), ...(split ? [...ids.slice(0, layers / 2), "names", ...ids.slice(layers / 2)] : ids), "top"];
  const _layers: Any = Object.fromEntries(_order.map((id) => [id, { id, source: id === "photo" ? "imagery" : id === "pin" ? "imagery-pin" : `s${id}`, type: id === "photo" || id === "pin" ? "raster" : id === "names" || id === "top" ? "symbol" : "line", paint: { get: () => 1 }, isHidden: () => false }]));
  const tiles = (): Any[] => tm.getRenderableTiles();
  const tileManagers: Any = {};
  for (const id of _order) tileManagers[_layers[id].source] = { getVisibleCoordinates: () => tiles().map((t) => t.tileID), getSource: () => ({}), getState: () => ({ revision: 0 }) };
  const style: Any = { _order, _layers, tileManagers };
  const transform = { zoom: 5, pitch: 0, bearing: 0, center: { lng: 0, lat: 0 } };
  const painter: Any = { context, style, transform, _renderTileClippingMasks() {},
    renderLayer(_p: Any, _m: Any, layer: Any, coords: Any[]) {
      if (!coords?.length) return;
      now += cost / layers; // the page's time
      const c = coords[0].canonical;
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
        const d: Dot = draw.dots[y * N + x] ??= { x: (c.x + (x + 0.5) / N) / 2 ** c.z, y: (c.y + 1 - (y + 0.5) / N) / 2 ** c.z, z: c.z, layers: [] }; // north at the top
        d.layers.push(layer.id);
      }
      const last = drawn.at(-1);
      if (last?.key === coords[0].key && (last as Any).draw === draw) last!.layers++; else drawn.push({ key: coords[0].key, layers: 1, draw } as Any);
    },
    show(list: Any[]) { const r = painter.renderToTexture; for (const t of list) screen.push({ key: t.tileID.key, stack: r._stacks.length - 1, dots: r.pool.getObjectForId(t.rtt[r._stacks.length - 1].id).fbo.framebuffer.dots.slice() }); } };
  const terrain: Any = { tileManager: tm, qualityFactor: 1 };
  const fresh = () => { const r = new M.RenderToTexture(painter, terrain);
    r.pool._createObject = (id: number) => ({ id, stamp: -1, inUse: false, texture: {}, fbo: { width: N, height: N, framebuffer: { dots: [] } } }); return r; };
  painter.renderToTexture = fresh();
  const whole = new Set<string>(); let all = true;
  const batcher = ours ? installTerrainBakeBatcher({ painter, on() {}, off() {}, triggerRepaint() {} }, undefined, () => now, photo ? { source: "imagery", whole: (id) => all || whole.has(id.key) } : null) : null;
  if (ours) { terrainTileMatches(tm); drapeDrapedOnly(painter.renderToTexture); }
  installGroundPictures(painter.renderToTexture);
  const known = new Map<string, Any>();
  /** the ground tiles in view, nearest first; `move`: the camera moves in this frame */
  const look = (list: [number, number, number][], move = true) => {
    const keys = list.map(([z, x, y]) => { const n = `${z}/${x}/${y}`, id = known.get(n) ?? known.set(n, new M.OverscaledTileID(z, 0, z, x, y)).get(n); tm._tiles[id.key] ??= { tileID: id, rtt: [], rttFingerprint: {} }; return id.key; });
    for (const k in tm._tiles) if (!keys.includes(k)) delete tm._tiles[k];
    tm._renderableTilesKeys = keys;
    if (move) transform.center.lng += 0.01;
    transform.zoom = list[0][0];
    drawn.length = 0; screen = [];
    const from = now, r = painter.renderToTexture;
    r.prepareForRender(style, transform.zoom);
    for (const id of _order) r.renderLayer(_layers[id], {});
    const ms = now - from; now += 12;
    // whatever the frame did, every piece in view is on the screen, full, and shows its own place
    for (const [z, x, y] of list) {
      const key = known.get(`${z}/${x}/${y}`).key, parts = screen.filter((s) => s.key === key);
      assert.equal(parts.length, split ? 2 : 1, "every piece is on the screen");
      for (const { dots } of parts) for (let i = 0; i < N * N; i++) {
        const d = dots[i], wx = (x + ((i % N) + 0.5) / N) / 2 ** z, wy = (y + 1 - (Math.floor(i / N) + 0.5) / N) / 2 ** z;
        if (!d) { assert.ok(split, `a hole in ${z}/${x}/${y}`); continue; }
        const off = 1.01 / N / 2 ** Math.min(d.z, z); // one dot of the picture it came from
        assert.ok(Math.abs(d.x - wx) <= off && Math.abs(d.y - wy) <= off, `${z}/${x}/${y} shows its own place`);
        assert.ok(z - d.z <= LEVELS, "never coarser than three levels up");
      }
    }
    return { ms, full: drawn.filter((d) => d.layers > 2).length, light: drawn.filter((d) => d.layers === 2).length, screen, blits: gl.blits };
  };
  const real = (s: { dots: Dot[] }[], z: number) => s.every((p) => p.dots.every((d) => d.z === z && d.layers.length > 2));
  return { look, real, batcher, tm, painter, style, fresh, whole, allWhole: (v: boolean) => { all = v; }, now: () => now, idle: (ms: number) => { now += ms; } };
}
/** `w` by `h` ground tiles about a place on Earth, nearest first */
const view = (z: number, x: number, y: number, w = 5, h = 4): [number, number, number][] => {
  const cx = x * 2 ** z, cy = y * 2 ** z, out: [number, number, number][] = [];
  for (let i = 0; i < w; i++) for (let j = 0; j < h; j++) out.push([z, Math.round(cx - w / 2) + i, Math.round(cy - h / 2) + j]);
  return out.sort((a, b) => Math.hypot(a[1] + 0.5 - cx, a[2] + 0.5 - cy) - Math.hypot(b[1] + 0.5 - cx, b[2] + 0.5 - cy));
};
const P = [0.31, 0.42] as const;
/** a zoom from level `a` to `b`, `each` frames a level, then the frames until all is drawn */
async function zoom(o: Opts, a: number, b: number, each = 3) {
  const r = await rig(o); r.look(view(a, ...P)); r.look(view(a, ...P)); r.look(view(a, ...P));
  const ms: number[] = []; let light = 0;
  for (let z = a; z !== b; ) { z += Math.sign(b - a); for (let i = 0; i < each; i++) { const f = r.look(view(z, ...P)); ms.push(f.ms); light += f.light; } }
  let left = 0;
  for (; left < 60; left++) { const f = r.look(view(b, ...P), false); if (r.real(f.screen, b)) break; ms.push(f.ms); }
  return { ms, begun: light, max: Math.max(...ms), sum: ms.reduce((s, x) => s + x, 0), left, r };
}

test("a fast zoom out or in: a few pictures a frame, no hole, each place in its place, and all drawn soon after", async () => {
  for (const [a, b] of [[12, 6], [6, 12]]) {
    const old = await zoom({ ours: false }, a, b), mine = await zoom({}, a, b);
    assert.ok(old.max >= 90, `MapLibre draws the whole view in one frame (${old.max.toFixed(0)} ms)`);
    assert.ok(mine.max <= 22, `now ${mine.max.toFixed(1)} ms at most`);
    assert.ok(mine.sum < old.sum * 0.75, `and less in all: ${mine.sum.toFixed(0)} for ${old.sum.toFixed(0)} ms`);
    assert.ok(mine.left <= 6, `all of the last view drawn ${mine.left} frames after it stops`);
    const { each, light, copied } = mine.r.batcher!.stats();
    assert.ok(each! > 4 && each! < 6, `it knows what a picture costs: ${each}`);
    assert.ok(b < a ? copied > 0 && light > copied : copied > light, "zooming in, larger pieces cover most; zooming out, only the middle is covered");
    assert.equal(mine.begun, light, "begun with the photo and the coarse one under it, nothing else");
    if (process.env.SHOW) console.log(a, b, [old, mine].map((x) => ({ max: +x.max.toFixed(1), sum: +x.sum.toFixed(0), left: x.left, pool: x.r.painter.renderToTexture.pool._objects.length })), mine.r.batcher!.stats());
  }
});

test("few layers: a view is still drawn in the frame it comes into view", async () => {
  const r = await rig({ layers: 4, cost: 0.2 });
  r.look(view(9, ...P)); r.look(view(9, ...P));
  const f = r.look(view(8, ...P));
  assert.equal(f.full, 20); assert.ok(r.real(f.screen, 8));
});

test("without a photo there is nothing to begin with: pieces nothing covers are drawn at once", async () => {
  const r = await rig({ photo: false });
  r.look(view(9, ...P)); r.look(view(9, ...P));
  const f = r.look(view(8, ...P));
  assert.ok(f.full >= 14 && f.light === 0, `${f.full} drawn`); // look() has checked that there is no hole
});

test("ground drawn in two parts (names between the lines) keeps both", async () => {
  for (const [a, b] of [[10, 7], [7, 10]]) { const z = await zoom({ split: true }, a, b); assert.ok(z.left <= 8, `${z.left}`); assert.ok(z.max <= 30, `${z.max}`); }
});

test("a new piece whose photo is still coming in is drawn once, when it is there", async () => {
  const r = await rig(), low = view(7, ...P, 2, 2), high = view(8, ...P, 2, 2);
  for (let i = 0; i < 4; i++) r.look(low);
  r.allWhole(false);
  let full = 0, f = r.look(high); full += f.full;
  assert.equal(full, 0, "the larger pieces stand in");
  for (let i = 0; i < 10; i++) full += r.look(high).full;
  assert.equal(full, 0, "150 ms: still waiting for the photo");
  r.allWhole(true);
  for (let i = 0; i < 3; i++) { f = r.look(high); full += f.full; }
  assert.equal(full, 4); assert.ok(r.real(f.screen, 8));
  // and if it never comes: what there is, after a while
  const s = await rig(); for (let i = 0; i < 4; i++) s.look(low);
  s.allWhole(false); s.look(high); s.idle(900);
  for (let i = 0; i < 3; i++) f = s.look(high);
  assert.ok(s.real(f.screen, 8));
});

test("back to a place just left: its own picture again if it is still there, not another look's, and never one drawn over", () => {
  const picture = { id: 0, stamp: 7, inUse: false, fbo: {} }, never = () => assert.fail("nothing is copied");
  const pool = { _objects: [picture], _context: { gl: { blitFramebuffer: never }, bindFramebuffer: { set: never } }, getOrCreateFreeObject: never, useObject: never, stampObject: never, isFull: () => false };
  const tile = (rtt: Any[] = []) => ({ tileID: { canonical: { z: 9, x: 5, y: 6 }, overscaledZ: 9, wrap: 0 }, rtt }), s = createStandIns(), mine = [{ id: 0, stamp: 7 }];
  s.remember([tile(mine)], "1");
  const back = tile();
  assert.ok(s.give(pool, [back], "1").has(back)); assert.equal(back.rtt, mine); assert.equal(picture.inUse, false);
  assert.equal(s.has(pool, tile(), "2"), false);
  assert.equal(s.has(pool, { ...tile(), tileID: { ...tile().tileID, wrap: 1 } }, "1"), false, "another copy of the world");
  picture.stamp = 8;
  assert.equal(s.has(pool, tile(), "1"), false);
  picture.stamp = 7; s.forget();
  assert.equal(s.has(pool, tile(), "1"), false);
});

test("the pool of pictures hardly grows: a picture's room is free again after its last copy", async () => {
  for (const [a, b] of [[12, 6], [6, 12]]) {
    const old = (await zoom({ ours: false }, a, b)).r.painter.renderToTexture.pool._objects.length;
    const mine = (await zoom({}, a, b)).r.painter.renderToTexture.pool._objects.length;
    assert.ok(mine <= old + 4, `${mine} pictures, ${old} before`);
  }
  const r = await rig(); // every piece has its own picture, then all of them are copied from at once
  for (let i = 0; i < 20; i++) r.look(view(8, ...P));
  const f = r.look([0, 1, 2, 3].flatMap((i) => view(8, ...P).slice(i * 5, i * 5 + 5).map(([z, x, y]) => [z + 1, x * 2 + (i & 1), y * 2 + (i >> 1)] as [number, number, number])));
  assert.equal(f.blits, 18); assert.equal(f.full, 2);
  assert.ok(r.painter.renderToTexture.pool._objects.length <= 22, `${r.painter.renderToTexture.pool._objects.length}`);
});

test("a new picture pool: nothing of the old one is shown, though its numbers fit", async () => {
  const r = await rig(); for (let i = 0; i < 8; i++) r.look(view(9, ...P));
  r.painter.renderToTexture = r.fresh();
  for (const k in r.tm._tiles) r.tm._tiles[k].rtt = []; // as MapLibre does
  const f = r.look(view(8, ...P)); // look() checks that each piece shows its own place
  assert.equal(f.blits, 0);
  for (const z of [8, 8, 8, 9, 9, 9, 10, 10, 9, 8]) r.look(view(z, ...P)); // and later, when its numbers come round again
});

test("planNew: what nothing can stand in for goes first, never more than fits, never left out", () => {
  const p = (key: string, copy: boolean, whole = true) => ({ key, copy, whole });
  const some = [p("a", true), p("b", false), p("c", true, false), p("d", false), p("e", true)];
  assert.deepEqual(planNew(some, 3, true), { draw: ["b", "d", "a"], copy: ["c", "e"], light: [] });
  assert.deepEqual(planNew(some, 1, true), { draw: ["b"], copy: ["a", "c", "e"], light: ["d"] });
  assert.deepEqual(planNew(some, 1, false), { draw: ["b", "d"], copy: ["a", "c", "e"], light: [] });
  assert.deepEqual(planNew(some, Infinity, true).copy, ["c"]);
});

test("newPictures: by what they cost here", () => {
  assert.equal(newPictures(null), Infinity);
  assert.equal(newPictures(5), NEW_LEAST);
  assert.equal(newPictures(0.4), NEW_MS / 0.4);
  assert.equal(newPictures(4, true), NEW_MS * STILL / 4);
  assert.equal(newPictures(40, true), NEW_LEAST * 2);
});

test("a map without what this needs is left as it is", () => {
  const s = createStandIns(), t = { tileID: { canonical: { z: 3, x: 1, y: 1 }, overscaledZ: 3 }, rtt: [] };
  assert.equal(s.give(undefined, [t], "1").size, 0);
  assert.equal(s.give({ _objects: [], _context: { gl: {} } }, [t], "1").size, 0);
  assert.equal(s.has({ _objects: [] }, { tileID: {}, rtt: [] }, "1"), false);
});

test("contract with the installed maplibre-gl: the pieces this stands on", () => {
  const pool = ml("webgl/render_pool.ts"), rtt = ml("webgl/render_to_texture.ts"), painter = ml("render/painter.ts"), ttm = ml("tile/terrain_tile_manager.ts"), value = ml("webgl/value.ts");
  assert.match(pool, /private readonly _context: Context/); assert.match(pool, /return \{id, fbo, texture, stamp: -1, inUse: false\};/);
  assert.match(ttm, /mat4\.ortho\(tileID\.terrainRttPosMatrix32f, 0, EXTENT, EXTENT, 0, 0, 1\);/, "north is at the top of a picture");
  assert.match(value, /gl\.bindFramebuffer\(gl\.FRAMEBUFFER, v\);/, "binding a picture binds it for reading too");
  assert.match(rtt, /const coords = layer\.source \? this\._coordsAscending\[layer\.source\]\[tile\.tileID\.key\] : \[tile\.tileID\];/);
  assert.match(painter, /layer\.type !== 'background' && layer\.type !== 'custom' && !\(coords \|\| \[\]\)\.length\) return;/, "a source taken off the list draws nothing");
  const page = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "../pages/datamap.tsx"), "utf8");
  assert.match(page, /installGroundFill\(map, "imagery",/); assert.match(page, /id: "imagery-pin", type: "raster", source: "imagery-pin"/);
  assert.match(painter, /tileManager\.prepare\(this\.context\);[^]*this\.renderToTexture\.prepareForRender\([^]*this\.context\.bindFramebuffer\.set\(null\);/, "copies are made between two pictures, before the screen is bound");
  assert.doesNotMatch(ml("webgl/context.ts") + ml("webgl/value.ts"), /SCISSOR_TEST/, "nothing cuts a copy");
});
