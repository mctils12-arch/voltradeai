/**
 * The worker, run as the browser runs it: its event handlers, a store, and a
 * real HTTP server behind it. (No browser here; what only a browser can show is
 * listed in research/device_tile_store_2026-12-27.md.)
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { MemoryCaches } from "./lib/deviceStore/memoryCaches";

type Handler = (e: Record<string, unknown>) => void;
const FILE = Buffer.from(Array.from({ length: 5000 }, (_, i) => i % 251));

test("worker: second read of a map file needs no network; everything else is left alone", async () => {
  const seen: string[] = [];
  let version = "0a1b2c3d";
  const srv = http.createServer((q, r) => {
    seen.push(`${q.url} ${q.headers.range ?? ""}`.trim());
    const m = /bytes=(\d+)-(\d+)/.exec(q.headers.range ?? "");
    const keep = q.url!.endsWith(`v=${version}`) ? { "cache-control": "public, max-age=31536000, immutable" } : { "cache-control": "public, max-age=0" };
    if (!m) { r.writeHead(200, keep); r.end(FILE); return; }
    const a = Number(m[1]), b = Math.min(Number(m[2]), FILE.length - 1);
    r.writeHead(206, { ...keep, "content-range": `bytes ${a}-${b}/${FILE.length}`, etag: `"${version}"` });
    r.end(FILE.subarray(a, b + 1));
  });
  await new Promise<void>((ok) => srv.listen(0, "127.0.0.1", () => ok()));
  const origin = `http://127.0.0.1:${(srv.address() as { port: number }).port}`;

  const on: Record<string, Handler> = {};
  const caches = new MemoryCaches();
  const scope = { location: new URL(origin), caches, navigator: { storage: { estimate: async () => ({ quota: 2e9 }) } }, clients: { claim: async () => {} }, skipWaiting: async () => {}, addEventListener: (t: string, f: Handler) => { on[t] = f; } };
  Object.assign(globalThis, { self: scope });
  await import("./sw");

  const read = async (url: string, range?: string, cache: RequestCache = "default") => {
    const waits: Promise<unknown>[] = [];
    let answer: Promise<Response> | null = null;
    on.fetch({ request: new Request(url, { headers: range ? { range } : {}, cache }), respondWith: (p: Promise<Response>) => { answer = p; }, waitUntil: (p: Promise<unknown>) => waits.push(p) });
    if (!answer) return null;
    const res = await (answer as Promise<Response>);
    const body = Buffer.from(await res.arrayBuffer());
    await Promise.all(waits);
    return { res, body };
  };
  const send = (type: string) => new Promise<{ ok: boolean; stats: { bytes: number; hits: number } }>((ok) => on.message({ data: { type }, ports: [{ postMessage: ok }], waitUntil: () => {} }));

  try {
    const u = `${origin}/tiles/places.pmtiles?v=0a1b2c3d`;
    const first = (await read(u, "bytes=100-199", "no-store"))!, second = (await read(u, "bytes=100-199", "no-store"))!;
    assert.equal(seen.length, 1, "the second read never left the device");
    for (const r of [first, second]) {
      assert.equal(r.res.status, 206);
      assert.equal(r.res.headers.get("content-range"), "bytes 100-199/5000");
      assert.equal(r.res.headers.get("etag"), '"0a1b2c3d"');
      assert.deepEqual(r.body, FILE.subarray(100, 200));
    }
    await read(u, "bytes=100-199", "reload");
    assert.equal(seen.length, 2, "reload goes to the network");

    // a tab from before a release asks for the old version and is sent the new file: not kept
    version = "ffffffff";
    const old = `${origin}/tiles/roads_us.pmtiles?v=0a1b2c3d`;
    await read(old, "bytes=0-9"); await read(old, "bytes=0-9");
    assert.equal(seen.filter((s) => s.includes("roads_us")).length, 2);

    for (const p of ["/api/data/aircraft", "/", "/assets/index-abc.js", "/tiles/places.pmtiles"]) assert.equal(await read(origin + p), null, p);

    assert.equal((await send("vt-store-stats")).stats.bytes, 200, "the file and its reload, counted");
    assert.equal((await send("vt-store-clear")).stats.bytes, 0);
    assert.equal(caches.bytes(), 0);

    // a broken store never breaks the map
    caches.open = async () => { throw new Error("blocked"); };
    version = "0a1b2c3d";
    assert.deepEqual((await read(u, "bytes=100-199"))!.body, FILE.subarray(100, 200));
  } finally { srv.closeAllConnections(); srv.close(); }
});
