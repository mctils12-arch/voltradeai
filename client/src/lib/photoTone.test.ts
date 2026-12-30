// photoTone.test.ts — which tile waits for which, what is drawn, and the curve.
// Run: npx tsx --test client/src/lib/photoTone.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";

import type { PhotoManagerLike, TileIDLike } from "./groundFill.ts";
import { createMatcher, CURVE, installPhotoTone, toneCurve, tonePinned, type TonedTile } from "./photoTone.ts";

const ML = join(dirname(createRequire(import.meta.url).resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
const tick = () => new Promise((r) => setImmediate(r));

const id = (z: number, x: number, y: number): TileIDLike => ({
  key: `${z}/${x}/${y}`, overscaledZ: z, wrap: 0, canonical: { x, y, z },
  scaledTo: (to) => id(to, x >> (z - to), y >> (z - to)),
});
function rig() {
  const tiles = new Map<string, TonedTile>(), net = new Map<string, { ok(): void; no(e: Error): void }>(), log: string[] = [];
  const source = {
    minzoom: 0,
    loadTile: (t: TonedTile) => new Promise<void>((ok, no) => net.set(t.tileID.key, { ok: () => { if (!t.aborted) t.state = "loaded"; ok(); }, no: (e) => { t.state = "errored"; no(e); } })),
    abortTile: (t: TonedTile) => { log.push(`abort ${t.tileID.key}`); },
  };
  const tm = { _source: source, getTile: (i: TileIDLike) => tiles.get(i.key) } as unknown as PhotoManagerLike;
  const undo = installPhotoTone(tm, (t, up) => { log.push(`${t.tileID.key} from ${up.tileID.key}`); return true; })!;
  const ask = (z: number, x: number, y: number) => {
    const t: TonedTile = { tileID: id(z, x, y), state: "loading", hasData() { return this.state === "loaded"; } };
    tiles.set(t.tileID.key, t);
    const p = (source.loadTile(t) as Promise<unknown>).then(() => log.push(`shown ${t.tileID.key}`), () => log.push(`failed ${t.tileID.key}`));
    return { t, p };
  };
  return { source, tiles, net, log, ask, undo };
}

test("the curve: same tone, no change; ends stay; never beyond its limits", () => {
  for (const v of [0, 0.2, 0.7, 1]) assert.ok(Math.abs(toneCurve(v, 0.4, 0.4) - v) < 1e-12);
  assert.ok(Math.abs(toneCurve(0.3, 0.3, 0.42) - 0.42) < 1e-9, "the broad tone becomes the wanted one");
  assert.equal(toneCurve(0, 0.3, 0.5), 0); assert.equal(toneCurve(1, 0.3, 0.5), 1);
  assert.equal(toneCurve(0.5, 0.9, 0.05), 0.5 ** CURVE[1]);
  assert.equal(toneCurve(0.5, 0.05, 0.9), 0.5 ** CURVE[0]);
});

test("a tile takes its tone from the coarser one, which had its own first", async () => {
  const r = rig();
  r.ask(9, 1, 2); r.ask(12, 8, 16); r.ask(14, 32, 64);
  r.net.get("14/32/64")!.ok(); await tick();
  assert.equal(r.tiles.get("14/32/64")!.state, "loading", "arrived early: not on the map yet");
  r.net.get("12/8/16")!.ok(); await tick();
  assert.deepEqual(r.log, []);
  r.net.get("9/1/2")!.ok(); await tick(); await tick();
  assert.deepEqual(r.log.filter((l) => l.includes("from")), ["12/8/16 from 9/1/2", "14/32/64 from 12/8/16"]);
  assert.equal(r.tiles.get("14/32/64")!.state, "loaded");
  assert.ok(r.log.includes("shown 14/32/64"));
});

test("up to level 11 the photo is left alone", async () => {
  const r = rig();
  r.ask(9, 0, 0); r.ask(11, 0, 0);
  r.net.get("11/0/0")!.ok(); await tick();
  assert.deepEqual(r.log, ["shown 11/0/0"]);
});

test("nobody waits for a coarser tile that fails, is given up or is not there", async () => {
  const r = rig();
  r.ask(12, 8, 16); // its own coarser one (9/1/2) was never asked for
  r.net.get("12/8/16")!.ok(); await tick();
  assert.deepEqual(r.log, ["shown 12/8/16"]);
  r.ask(12, 1, 1); r.ask(14, 4, 4); r.net.get("14/4/4")!.ok(); await tick();
  r.net.get("12/1/1")!.no(new Error("404")); await tick(); await tick();
  assert.ok(r.log.includes("failed 12/1/1") && r.log.includes("shown 14/4/4"));
  const up = r.ask(12, 2, 2); r.ask(14, 8, 8); r.net.get("14/8/8")!.ok(); await tick();
  up.t.aborted = true; (r.source.abortTile as (t: TonedTile) => void)(up.t); await tick(); await tick();
  assert.ok(r.log.includes("shown 14/8/8"), "MapLibre never answers a request it gave up");
});

test("a tile given up while it waits is not drawn into: its picture is somebody else's by then", async () => {
  const r = rig();
  r.ask(9, 1, 2); const w = r.ask(12, 8, 16);
  r.net.get("12/8/16")!.ok(); await tick();
  w.t.aborted = true;
  r.net.get("9/1/2")!.ok(); await tick(); await tick();
  assert.ok(!r.log.some((l) => l.includes("from")));
  assert.equal(w.t.state, "unloaded");
});

test("the painted sea is toned as a tile arrives, before anyone takes a tone from it, and what is kept goes with the tile", async () => {
  const log: string[] = [], tiles = new Map<string, TonedTile>();
  const source = { minzoom: 0, loadTile: async () => {}, unloadTile: async (t: TonedTile) => { log.push(`unload ${t.tileID.key}`); } };
  const match = Object.assign((t: TonedTile, up: TonedTile) => { log.push(`${t.tileID.key} from ${up.tileID.key}`); return true; },
    { sea: (t: TonedTile) => { log.push(`sea ${t.tileID.key}`); return true; }, drop: (t: TonedTile) => { log.push(`drop ${t.tileID.key}`); } });
  const undo = installPhotoTone({ _source: source, getTile: (i: TileIDLike) => tiles.get(i.key) } as unknown as PhotoManagerLike, match)!;
  const add = async (z: number, x: number, y: number, ok = true) => { const t: TonedTile = { tileID: id(z, x, y), hasData: () => ok }; tiles.set(t.tileID.key, t); await (source.loadTile as (t: TonedTile) => Promise<void>)(t); return t; };
  const nine = await add(9, 1, 2); await add(12, 8, 16); await add(7, 0, 0, false);
  assert.deepEqual(log, ["sea 9/1/2", "sea 12/8/16", "12/8/16 from 9/1/2"], "a tile without a picture is left alone");
  await source.unloadTile(nine);
  assert.deepEqual(log.slice(-2), ["drop 9/1/2", "unload 9/1/2"]);
  undo(); log.length = 0; await source.unloadTile(nine);
  assert.deepEqual(log, ["unload 9/1/2"]);
});

test("the copy under the photo gets the same tone, also after a new style", async () => {
  let asked = 0, load: (() => void) | undefined; const seen: string[] = [];
  const mk = () => ({ _source: { minzoom: 0, loadTile: async () => {} } });
  const map = { style: { tileManagers: {} as Record<string, ReturnType<typeof mk>> }, on: (_e: string, f: () => void) => { load = f; } };
  tonePinned(map, "imagery-pin", () => { asked++; return Object.assign(() => true, { sea: (t: TonedTile) => { seen.push(t.tileID.key); return true; } }); });
  assert.equal(asked, 0, "no such source yet");
  for (const n of [1, 2]) {
    map.style.tileManagers["imagery-pin"] = mk(); load!(); load!();
    assert.equal(asked, n, "once for each");
    await (map.style.tileManagers["imagery-pin"]._source.loadTile as (t: unknown) => Promise<void>)({ tileID: id(5, n, 0), hasData: () => true });
  }
  assert.deepEqual(seen, ["5/1/0", "5/2/0"]);
});

test("undo gives the source its own functions back", () => {
  const r = rig();
  const patched = r.source.loadTile;
  r.undo();
  assert.notEqual(r.source.loadTile, patched);
  assert.equal(installPhotoTone(undefined, () => true), null);
  assert.equal(installPhotoTone({ _source: { minzoom: 0 } } as unknown as PhotoManagerLike, () => true), null);
});

test("the draw: reads the same ground in both tiles, and leaves no state behind", () => {
  const calls: [string, unknown[]][] = [];
  const gl = new Proxy({} as Record<string, unknown>, { get: (_t, k: string) => /^[A-Z0-9_]+$/.test(k) ? k : (...a: unknown[]) => { calls.push([k, a]); return k === "isContextLost" ? false : k === "getProgramParameter" ? true : k === "getUniformLocation" ? a[1] : k === "checkFramebufferStatus" ? "FRAMEBUFFER_COMPLETE" : {}; } });
  gl.TEXTURE0; let dirty = 0;
  const match = createMatcher({ gl: gl as unknown as WebGL2RenderingContext, setDirty: () => { dirty++; } })!;
  const tex = () => ({ texture: {} as WebGLTexture, size: [256, 256] as [number, number] });
  const t = (z: number, x: number, y: number, texture: ReturnType<typeof tex> | null = tex()): TonedTile => ({ tileID: id(z, x, y), texture, hasData: () => true });
  assert.equal(match(t(14, 35, 66), t(12, 8, 16)), true);
  const last = (n: string) => calls.filter((c) => c[0] === n).at(-1)![1];
  assert.deepEqual(last("uniform4f"), ["at", 0.75, 0.5, 0.25, 0]);
  assert.deepEqual(last("uniform1f"), ["lod", 4], "64 of its pixels cover the tile, 16 a cell");
  assert.deepEqual(last("bindFramebuffer"), ["FRAMEBUFFER", null]);
  assert.equal(calls.at(-1)![0], "bindFramebuffer"); assert.equal(dirty, 1);
  assert.equal(match(t(14, 35, 66, null), t(12, 8, 16)), false, "no picture");
  // the sea: level 9 keeps a copy of itself first, and level 12 reads that copy, two halvings smaller
  const nine = t(9, 1, 2); calls.length = 0;
  assert.equal(match.sea!(nine), true);
  assert.ok(calls.findIndex((c) => c[0] === "copyTexSubImage2D" && c[1][6] === 64) < calls.findIndex((c) => c[0] === "drawArrays"), "copied before it is drawn over");
  assert.equal(match(t(12, 8, 16), nine), true);
  assert.deepEqual(last("uniform1f"), ["lod", 1]);
  calls.length = 0; match.drop!(nine); match.drop!(nine);
  assert.deepEqual(calls.map((c) => c[0]), ["deleteTexture"]);
  assert.equal(match(t(12, 8, 16), nine), true);
  assert.deepEqual(last("uniform1f"), ["lod", 3]);
  assert.equal(match.sea!(t(12, 8, 16)), false, "from level 12 on it is real photo");
  assert.equal(match(t(12, 8, 16), t(12, 8, 16)), false, "not coarser");
  assert.equal(createMatcher(null), null);
});

test("MapLibre still works the way this file leans on", () => {
  const raster = ml("source/raster_tile_source.ts");
  assert.match(raster, /tile\.texture = new Texture\(context, img, gl\.RGBA, \{useMipmap: true\}\);\s*tile\.texture\.bind\(gl\.LINEAR, gl\.CLAMP_TO_EDGE, gl\.LINEAR_MIPMAP_NEAREST\);/);
  assert.match(raster, /if \(tile\.aborted\) \{\s*tile\.state = 'unloaded';/);
  assert.match(ml("tile/tile_manager.ts"), /const result = await this\._source\.loadTile\(tile\) as LoadTileResult;\s*this\._tileLoaded\(tile, id, state, result\);/);
  assert.match(ml("util/image_request.ts"), /if \(topItemInQueue\.abortController\.signal\.aborted\) \{\s*numImageRequests--;\s*continue;/, "a request given up in the queue never answers");
  assert.match(ml("webgl/context.ts"), /setDirty\(\) \{/);
});
