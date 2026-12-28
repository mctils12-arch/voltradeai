// Run: npx tsx --test client/src/lib/photoLoader.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { createPhotoLoader, installPhotoLoader, PHOTO_SCHEME, type PhotoWorkerLike } from "./photoLoader.ts";

const here = dirname(fileURLToPath(import.meta.url));
const ML = join(dirname(createRequire(import.meta.url).resolve("maplibre-gl/package.json")), "src");
const ml = (p: string) => readFileSync(join(ML, p), "utf8");
type Ask = { id: number; url?: string };
const picture = () => { const p = { closed: false, close() { p.closed = true; } }; return p as unknown as ImageBitmap & { closed: boolean }; };
function fake() {
  const asks: Ask[] = [];
  const w = { postMessage: (m: unknown) => { asks.push(m as Ask); }, onmessage: null as ((ev: object) => void) | null, onerror: null as ((ev: object) => void) | null };
  return { w: w as typeof w & PhotoWorkerLike, asks, answer: (id: number, a: { image?: ImageBitmap; status?: number; error?: string }) => w.onmessage!({ data: { id, ...a } }) };
}
const tick = () => new Promise((r) => setImmediate(r));

test("as many at a time as there are places, in the order asked for", async () => {
  const { w, asks, answer } = fake(), l = createPhotoLoader(w, 2);
  const got = ["a", "b", "c", "d"].map((u) => l.get(u));
  assert.deepEqual(asks.map((a) => a.url), ["a", "b"]);
  const p = picture(); answer(asks[1].id, { image: p });
  assert.equal(await got[1], p);
  assert.deepEqual(asks.map((a) => a.url), ["a", "b", "c"]);
});

test("a tile given up while it waits is never fetched; one on its way is stopped and its place is free", async () => {
  const { w, asks, answer } = fake(), l = createPhotoLoader(w, 1);
  const a = new AbortController(), b = new AbortController();
  const got = [l.get("a", a.signal), l.get("b", b.signal), l.get("c")];
  b.abort(); a.abort();
  await assert.rejects(got[0], { name: "AbortError" }); await assert.rejects(got[1], { name: "AbortError" });
  assert.deepEqual(asks.map((x) => x.url), ["a", undefined, "c"]);
  assert.equal(asks[1].id, asks[0].id);
  const late = picture(); answer(asks[0].id, { image: late });
  assert.ok(late.closed, "an answer nobody waits for is let go");
});

test("the server's answer comes with its number, and a worker that does not start is reported", async () => {
  const { w, asks, answer } = fake(), l = createPhotoLoader(w);
  const a = l.get("a"); answer(asks[0].id, { status: 404, error: "HTTP 404" });
  await assert.rejects(a, { status: 404 });
  const b = l.get("b"); w.onerror!({} as ErrorEvent & string);
  await assert.rejects(b); assert.equal(l.dead, true);
});

function lib() {
  const config = { MAX_PARALLEL_IMAGE_REQUESTS: 32, MAX_PARALLEL_IMAGE_REQUESTS_PER_FRAME: 8 };
  const load: Record<string, (p: { url: string }, stop: AbortController) => Promise<{ data: ImageBitmap }>> = {};
  return { config, load, addProtocol: (n: string, f: (typeof load)[string]) => { load[n] = f; } };
}

test("the source's tiles go through the worker, and other sources keep their places", async () => {
  const L = lib(), { w, asks, answer } = fake();
  let seen: unknown[] = [];
  const source = { tiles: ["https://photos.example/{z}"], mark: 7,
    async loadTile(this: { tiles: string[]; mark: number }) { seen = [this.tiles[0], this.mark, L.config.MAX_PARALLEL_IMAGE_REQUESTS_PER_FRAME]; return (await L.load[PHOTO_SCHEME]({ url: this.tiles[0] }, new AbortController())).data; } };
  const stock = source.loadTile, undo = installPhotoLoader(L, source, () => w)!;
  const got = source.loadTile();
  assert.deepEqual(seen, [`${PHOTO_SCHEME}://photos.example/{z}`, 7, 9], "a photo brings its own place");
  assert.equal(asks[0].url, "https://photos.example/{z}", "the address is the same");
  const p = picture(); answer(asks[0].id, { image: p });
  assert.equal(await got, p); await tick();
  assert.deepEqual(L.config, { MAX_PARALLEL_IMAGE_REQUESTS: 32, MAX_PARALLEL_IMAGE_REQUESTS_PER_FRAME: 8 });
  assert.equal(source.tiles[0], "https://photos.example/{z}");

  const lost = source.loadTile(); w.onerror!({} as ErrorEvent & string); await assert.rejects(lost);
  assert.equal(L.config.MAX_PARALLEL_IMAGE_REQUESTS, 32);
  L.load[PHOTO_SCHEME] = async () => { throw new Error("not this way"); };
  source.loadTile = Object.assign(source.loadTile, {});
  undo(); assert.equal(source.loadTile, stock);
});

test("without a worker, or without MapLibre's pieces, nothing is touched", () => {
  const src = { tiles: ["https://x"], loadTile: async () => 1 }, was = src.loadTile;
  assert.equal(installPhotoLoader(lib(), src, () => null), null);
  assert.equal(installPhotoLoader(lib(), src, () => { throw new Error("no workers"); }), null);
  assert.equal(installPhotoLoader({ addProtocol() {} }, src, () => fake().w), null);
  assert.equal(src.loadTile, was);
});

test("MapLibre still works the way this file leans on", () => {
  assert.match(ml("index.ts"), /^\s+config,$/m);
  assert.match(ml("source/raster_tile_source.ts"), /async loadTile\(tile: Tile\): Promise<void> \{\s*const url = tile\.tileID\.canonical\.url\(this\.tiles, this\.map\.getPixelRatio\(\), this\.scheme\);/);
  const q = ml("util/image_request.ts");
  assert.match(q, /isThrottled\(\) \?\s*config\.MAX_PARALLEL_IMAGE_REQUESTS_PER_FRAME :\s*config\.MAX_PARALLEL_IMAGE_REQUESTS;/);
  assert.match(q, /!getProtocol\(requestParameters\.url\)/, "an address of ours is not loaded as an <img>");
  assert.match(q, /isImageBitmap\(response\.data\)/);
  assert.match(ml("ui/map.ts"), /addThrottleControl\(\(\) => this\.isMoving\(\)\)/);
});

test("the map page sends its photo through it, inside the tone match", () => {
  const page = readFileSync(join(here, "../pages/datamap.tsx"), "utf8");
  const a = page.indexOf("installPhotoLoader(maplibregl"), b = page.indexOf("installPhotoTone(tm");
  assert.ok(a > 0 && b > a);
  assert.match(page.slice(a, b), /new Worker\(new URL\("\.\.\/lib\/photoWorker\.ts", import\.meta\.url\), \{ type: "module" \}\)/);
});
