// /tiles-r2 range cache (2026-12-08): the first 16 KB and the metadata range of a
// CONTENT-NAMED archive are kept in memory; nothing else. A cached answer must be
// what an uncached read gives: same status, same headers, same bytes.
import { test } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import express from "express";
import type { AddressInfo } from "node:net";
import { TileRangeCache, TILE_HEAD_SPAN, parseSingleRange, pmtilesMetadataRange, tilesR2Handler } from "./tilesR2Proxy";

const NAMED = "wells_20261208t001206z_3f2a9c1b.pmtiles";
const FIXED = "power_tx.pmtiles";
const META_OFF = 40_000, META_LEN = 3_000;

function archive(): Buffer {
  const b = Buffer.alloc(300_000);
  for (let i = 0; i < b.length; i++) b[i] = (i * 31 + 7) & 0xff;
  b.write("PMTiles", 0, "latin1"); b[7] = 3;
  b.writeBigUInt64LE(BigInt(META_OFF), 24); b.writeBigUInt64LE(BigInt(META_LEN), 32);
  return b;
}
const BYTES = archive();

/** a stand-in bucket: ranges, ETag, 304 on a matching If-None-Match; `fail` names answer 500 */
async function bucket(fail = new Set<string>()) {
  let calls = 0;
  const srv = http.createServer((req, res) => {
    calls++;
    const name = String(req.url).split("/").pop()!;
    if (fail.has(name)) { res.statusCode = 500; res.end("boom"); return; }
    if (req.headers["if-none-match"] === '"e1"') { res.statusCode = 304; res.setHeader("etag", '"e1"'); res.end(); return; }
    const r = parseSingleRange(req.headers.range);
    res.setHeader("content-type", "application/octet-stream"); res.setHeader("etag", '"e1"'); res.setHeader("accept-ranges", "bytes");
    if (!r) { res.statusCode = 200; res.setHeader("content-length", BYTES.length); res.end(BYTES); return; }
    const body = BYTES.subarray(r[0], r[1] + 1);
    res.statusCode = 206; res.setHeader("content-range", `bytes ${r[0]}-${r[1]}/${BYTES.length}`); res.setHeader("content-length", body.length);
    res.end(body);
  });
  await new Promise<void>((ok) => srv.listen(0, ok));
  return { base: `http://127.0.0.1:${(srv.address() as AddressInfo).port}`, calls: () => calls, close: () => srv.close() };
}

async function proxy(base: string, cache: TileRangeCache | null) {
  const app = express();
  app.get("/tiles-r2/:name", tilesR2Handler({ base, cache }));
  const srv = app.listen(0);
  await new Promise((ok) => srv.once("listening", ok));
  const url = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
  const get = async (name: string, range?: string, extra: Record<string, string> = {}) => {
    const r = await fetch(`${url}/tiles-r2/${name}`, { headers: { ...(range ? { range } : {}), ...extra } });
    const h: Record<string, string> = {};
    r.headers.forEach((v, k) => { if (!["date", "connection", "keep-alive", "x-powered-by"].includes(k)) h[k] = v; });
    return { status: r.status, headers: h, body: Buffer.from(await r.arrayBuffer()) };
  };
  return { get, close: () => srv.close() };
}

test("a cached answer is byte for byte the uncached one: status, headers and body", async () => {
  const b = await bucket();
  const cache = new TileRangeCache();
  const plain = await proxy(b.base, null), cached = await proxy(b.base, cache);
  try {
    for (const range of ["bytes=0-16383", `bytes=${META_OFF}-${META_OFF + META_LEN - 1}`, "bytes=0-126"]) {
      const want = await plain.get(NAMED, range);
      const first = await cached.get(NAMED, range);   // miss, stored
      const before = b.calls();
      const again = await cached.get(NAMED, range);   // hit: the bucket is not asked
      assert.equal(b.calls(), before, `${range}: served from the cache`);
      for (const got of [first, again]) {
        assert.equal(got.status, want.status, range);
        assert.deepEqual(got.headers, want.headers, range);
        assert.ok(got.body.equals(want.body), range);
      }
      assert.equal(want.headers["cache-control"], "public, max-age=31536000, immutable");
    }
    const s = cache.stats();
    assert.equal(s.hits, 3); assert.equal(s.misses, 3); assert.equal(s.entries, 3);
    assert.equal(s.bytes, 16_384 + META_LEN + 127);
    assert.equal(s.archives_with_metadata_range, 1);
  } finally { plain.close(); cached.close(); b.close(); }
});

test("never cached: a tile range, a fixed name, a conditional request, an open-ended range, a failed read", async () => {
  const b = await bucket(new Set(["broken_20261208t001206z_3f2a9c1b.pmtiles"]));
  const cache = new TileRangeCache();
  const p = await proxy(b.base, cache);
  try {
    await p.get(NAMED, "bytes=0-16383"); // learns the metadata range
    for (const [name, range, extra] of [
      [NAMED, "bytes=100000-200000", {}],                                  // a tile range
      [NAMED, `bytes=${META_OFF + META_LEN}-${META_OFF + META_LEN + 10}`, {}], // just past the metadata
      [FIXED, "bytes=0-16383", {}],                                         // a fixed name can be re-uploaded
      [NAMED, "bytes=0-16383", { "if-none-match": '"zz"' }],                // conditional: goes upstream as before
      [NAMED, "bytes=0-", {}],                                              // no explicit end
    ] as Array<[string, string, Record<string, string>]>) {
      const n = b.calls();
      await p.get(name, range, extra);
      await p.get(name, range, extra);
      assert.equal(b.calls(), n + 2, `${name} ${range}: both reads went to the bucket`);
    }
    const broken = "broken_20261208t001206z_3f2a9c1b.pmtiles";
    assert.equal((await p.get(broken, "bytes=0-16383")).status, 502);
    const n = b.calls();
    assert.equal((await p.get(broken, "bytes=0-16383")).status, 502);
    assert.equal(b.calls(), n + 1, "a failed read is never cached");
    assert.equal(cache.stats().entries, 1);
    // a fixed name's revalidation still answers 304, through the bucket
    const nm = await p.get(FIXED, "bytes=0-16383", { "if-none-match": '"e1"' });
    assert.equal(nm.status, 304); assert.equal(nm.body.length, 0); assert.equal(nm.headers["cache-control"], "public, max-age=3600");
  } finally { p.close(); b.close(); }
});

test("LRU by bytes under the cap; the oldest goes first", () => {
  const c = new TileRangeCache(40_000);
  const e = (n: number) => ({ status: 206, headers: {}, body: Buffer.alloc(n) });
  c.put("a|0-1", "a", e(16_000)); c.put("b|0-1", "b", e(16_000));
  c.get("a|0-1");                         // a is now the most recent
  c.put("c|0-1", "c", e(16_000));         // over 40,000: b (least recent) goes
  assert.equal(c.get("b|0-1"), null);
  assert.ok(c.get("a|0-1") && c.get("c|0-1"));
  assert.equal(c.stats().evictions, 1);
  assert.ok(c.stats().bytes <= 40_000);
  c.put("big|0-1", "big", e(50_000));     // larger than the whole cap: not kept
  assert.equal(c.get("big|0-1"), null);
  c.put("x|0-1", "x", { status: 500, headers: {}, body: Buffer.alloc(10) });
  assert.equal(c.get("x|0-1"), null);     // only 200/206 are kept
});

test("range and header parsing", () => {
  assert.deepEqual(parseSingleRange("bytes=0-16383"), [0, 16383]);
  for (const bad of ["bytes=0-", "bytes=-500", "bytes=0-1,5-9", "items=0-1", "bytes=9-1", undefined]) assert.equal(parseSingleRange(bad), null, String(bad));
  assert.deepEqual(pmtilesMetadataRange(BYTES.subarray(0, 127)), [META_OFF, META_LEN]);
  assert.equal(pmtilesMetadataRange(Buffer.from("SQLite format 3".padEnd(127, "\0"))), null);
  assert.equal(TILE_HEAD_SPAN, 16_384);
});

test("wiring: the route registers the handler and the pipeline-health readout carries the counters", async () => {
  const fs = await import("node:fs");
  const path = await import("node:path");
  const routes = fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "routes.ts"), "utf8");
  assert.match(routes, /const r2TileHandler = tilesR2Handler\(\{ base: R2_TILES_BASE \}\);/);
  assert.match(routes, /return r2TileHandler\(req, res\);/);
  assert.match(routes, /tile_range_cache: tileRangeCache\.stats\(\)/);
});
