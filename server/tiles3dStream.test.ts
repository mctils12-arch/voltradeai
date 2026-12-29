// One Google 3D tile handed on as it arrives, through the real route and the real compression layer, from a
// stand-in for Google on this machine. Nothing here reaches a network.
import { test } from "node:test";
import assert from "node:assert/strict";
import http, { type IncomingMessage, type ServerResponse } from "node:http";
import { gzipSync, gunzipSync } from "node:zlib";
import type { AddressInfo } from "node:net";
import express from "express";
import compression from "compression";
import { registerTiles3dRoutes } from "./tiles3dRoutes";
import type { TileGet } from "./tiles3dStream";

const TILE = "https://tile.googleapis.com/v1/3dtiles/datasets/CgA/files/x.json?session=S";
const CACHE = "private, max-age=14400, must-revalidate, no-transform";
const INDEX = JSON.stringify({ root: { children: Array.from({ length: 3000 }, (_, i) => ({ geometricError: i })) } });

async function harness(google: (req: IncomingMessage, res: ServerResponse) => void, env: Record<string, string> = {}, timeoutMs?: number) {
  const seen: IncomingMessage[] = [];
  const up = http.createServer((q, s) => { seen.push(q); google(q, s); }).listen(0);
  await new Promise((r) => up.once("listening", r));
  const at = `http://127.0.0.1:${(up.address() as AddressInfo).port}`;
  let whole = 0;
  const tileGet: TileGet = (url, o, cb) => { const u = new URL(url), q = http.get(at + u.pathname + u.search, o, cb); if (timeoutMs) q.setTimeout = ((_ms: number, f: () => void) => http.ClientRequest.prototype.setTimeout.call(q, timeoutMs, f)) as typeof q.setTimeout; return q; };
  const app = express();
  app.use(compression());
  registerTiles3dRoutes(app, { ownerGate: (_q, _s, next) => next(), env: { GOOGLE_MAPS_API_KEY: "K", ...env } as NodeJS.ProcessEnv, tileGet,
    fetchImpl: (async () => { whole++; return new Response("whole"); }) as unknown as typeof fetch });
  const server = app.listen(0);
  await new Promise((r) => server.once("listening", r));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/data/3dtiles/proxy?u=${encodeURIComponent(TILE)}`;
  /** The bytes as they travel: fetch would unpack them. */
  const raw = (headers: Record<string, string>) => new Promise<{ status: number; headers: http.IncomingHttpHeaders; body: Buffer }>((ok, no) => {
    http.get(base, { headers }, (r) => { const b: Buffer[] = []; r.on("data", (d) => b.push(d)); r.on("end", () => ok({ status: r.statusCode!, headers: r.headers, body: Buffer.concat(b) })); r.on("error", no); }).on("error", no);
  });
  return { base, raw, seen, whole: () => whole, close: async () => { server.closeAllConnections(); up.closeAllConnections(); await Promise.all([new Promise((r) => server.close(r)), new Promise((r) => up.close(r))]); } };
}

test("Google's own gzip reaches the browser byte for byte, with Google's caching rules unchanged", async () => {
  const packed = gzipSync(INDEX);
  const h = await harness((q, s) => { assert.equal(q.headers["accept-encoding"], "gzip"); s.writeHead(200, { "content-type": "application/json", "content-encoding": "gzip", "content-length": packed.length, "cache-control": CACHE, etag: '"e1"' }).end(packed); });
  try {
    const r = await h.raw({ "accept-encoding": "gzip, deflate, br" });
    assert.equal(r.status, 200);
    assert.ok(r.body.equals(packed));
    assert.equal(gunzipSync(r.body).toString(), INDEX);
    assert.equal(r.headers["content-encoding"], "gzip");
    assert.equal(r.headers["cache-control"], CACHE);
    assert.equal(r.headers.etag, '"e1"');
    assert.match(String(r.headers.vary), /Accept-Encoding/);
    assert.match(h.seen[0].url!, /key=K/);
    assert.equal(await (await fetch(h.base)).text(), INDEX, "a browser unpacks it");
    assert.equal(h.whole(), 0);
  } finally { await h.close(); }
});

test("a reader without gzip gets plain bytes; no caching headers from Google means nothing is stored", async () => {
  const h = await harness((q, s) => { assert.equal(q.headers["accept-encoding"], "identity"); s.writeHead(200).end(Buffer.from([1, 2, 3])); });
  try {
    const r = await h.raw({});
    assert.deepEqual([...r.body], [1, 2, 3]);
    assert.equal(r.headers["cache-control"], "private, no-store");
    assert.equal(r.headers["content-type"], "application/octet-stream");
  } finally { await h.close(); }
});

test("an answer that breaks off half-way breaks off for the browser too, and the next one is whole", async () => {
  let n = 0;
  const h = await harness((_q, s) => { s.writeHead(200, { "content-type": "application/json", "cache-control": CACHE, ...(n % 2 ? {} : { "content-length": INDEX.length }) });
    if (n++ < 2) { s.write(INDEX.slice(0, 20_000)); setTimeout(() => s.destroy(), 20); } else s.end(INDEX); });
  try {
    for (const how of ["with a length", "without one"]) await assert.rejects(fetch(h.base).then((r) => r.text()), how);
    assert.equal(await (await fetch(h.base)).text(), INDEX);
  } finally { await h.close(); }
});

test("a refusal, a dead line and a silent one are a 502 without Google's words", async () => {
  let how = 0;
  const h = await harness((_q, s) => { if (how === 0) s.writeHead(403).end("secret words"); else if (how === 1) s.destroy(); /* else: silence */ }, {}, 150);
  try {
    for (how = 0; how < 3; how++) {
      const r = await fetch(h.base);
      assert.equal(r.status, 502, String(how));
      assert.equal(await r.text(), "");
    }
  } finally { await h.close(); }
});

test("a slow reader holds Google back instead of filling memory, and one that leaves stops the request", async () => {
  const BIG = 64 * 1024 * 1024;
  let sent = 0, gone = false;
  const h = await harness((_q, s) => {
    s.writeHead(200, { "content-length": BIG, "cache-control": CACHE });
    const piece = Buffer.alloc(64 * 1024);
    const more = () => { while (sent < BIG && !gone) { sent += piece.length; if (!s.write(piece)) { s.once("drain", more); return; } } };
    s.on("close", () => { gone = true; });
    more();
  });
  try {
    const q = http.get(h.base, (r) => r.pause());
    q.on("error", () => {});
    await new Promise((r) => setTimeout(r, 400));
    assert.ok(sent > 0 && sent < BIG / 2, `${sent} bytes taken from Google for a reader that takes none`);
    q.destroy();
    for (let i = 0; i < 50 && !gone; i++) await new Promise((r) => setTimeout(r, 20));
    assert.ok(gone, "Google's side is closed");
  } finally { await h.close(); }
});

test("TILES3D_STREAM=off goes back to the whole tile at a time", async () => {
  const h = await harness((_q, s) => s.end("streamed"), { TILES3D_STREAM: "off" });
  try {
    assert.equal(await (await fetch(h.base)).text(), "whole");
    assert.equal(h.seen.length, 0);
  } finally { await h.close(); }
});
