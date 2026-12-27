import test from "node:test";
import assert from "node:assert/strict";
import express from "express";
import type { AddressInfo } from "node:net";
import { cityFileCache, cityTilesHandler } from "./cityTiles";

test("only names the builder writes pass; hashed names are kept, the list is asked for again", () => {
  for (const n of ["16826_10765_b-fc441d3701.bin", "16826_10765_t-5e88549b52.bin", "16826_10765_r-f23dd553e1.webp", "index_262_168-1f8418f6f2.json"]) assert.match(cityFileCache("nl", n) ?? "", /immutable/, n);
  assert.equal(cityFileCache("nl", "index_parts.json"), "public, max-age=300");
  for (const n of ["index_part.json", "test_index_parts.json", "write_test.json", "16826_10765_r-f23dd553e1.bin", "../tiles/x.pmtiles", "16826_10765_b-FC441D3701.bin", ""]) assert.equal(cityFileCache("nl", n), null, n);
  for (const p of ["NL", "..", "nld", ""]) assert.equal(cityFileCache(p, "index_parts.json"), null, p);
});

test("the route streams the bucket's bytes, passes 404 and 304 on, and hides other failures", async () => {
  const asked: string[] = []; let status = 200;
  const fetchImpl = (async (u: string) => { asked.push(u); return new Response(status === 304 ? null : "hello", { status, headers: { etag: '"e"', "content-length": "5", "content-type": "text/html" } }); }) as unknown as typeof fetch;
  const app = express(); app.get("/tiles-r2/city3d/:place/:name", cityTilesHandler({ base: "https://b", fetchImpl }));
  const s = app.listen(0); const at = `http://127.0.0.1:${(s.address() as AddressInfo).port}/tiles-r2/city3d/`;
  try {
    let r = await fetch(at + "nl/16826_10765_b-fc441d3701.bin");
    assert.equal(r.status, 200); assert.equal(await r.text(), "hello"); assert.equal(r.headers.get("content-type"), "application/octet-stream"); assert.match(r.headers.get("cache-control")!, /immutable/);
    assert.equal(asked[0], "https://b/city3d/nl/16826_10765_b-fc441d3701.bin");
    for (const [up, out] of [[404, 404], [304, 304], [403, 502], [500, 502]]) { status = up; r = await fetch(at + "nl/index_parts.json"); assert.equal(r.status, out); await r.arrayBuffer(); }
    const n = asked.length; r = await fetch(at + "nl/secret.txt"); assert.equal(r.status, 400); await r.arrayBuffer(); assert.equal(asked.length, n);
  } finally { s.close(); }
});
