/**
 * Unchanged map files stay unchanged for the browser across releases.
 *
 * Regression (2026-12-27): static files carried a tag made from the file's
 * DATE and max-age=0. Every release re-dates every file, so every visitor
 * downloaded unchanged map files again after each one.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { brotliDecompressSync } from "node:zlib";
import compression from "compression";
import express from "express";
import { computeFileVersions, pageTable } from "../script/fileVersions";
import { precompress } from "../script/precompress";
import { bucketAnswerIsVersion, loadFileVersions } from "./fileVersions";
import { serveStatic } from "./static";
import { tilesR2Handler } from "./tilesR2Proxy";

const V = "0a1b2c3d";
const JSON_BODY = JSON.stringify({ rows: Array.from({ length: 500 }, (_, i) => ({ i, name: "cable" })) });

async function dist(): Promise<string> {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "vt-fv-")), pub = path.join(root, "public");
  for (const d of ["tiles", "cables", "assets"]) fs.mkdirSync(path.join(pub, d), { recursive: true });
  fs.writeFileSync(path.join(pub, "index.html"), "<!doctype html>");
  fs.writeFileSync(path.join(pub, "sw.js"), "self;");
  fs.writeFileSync(path.join(pub, "tiles", "places.pmtiles"), Buffer.from("PMTiles-0123456789"));
  fs.writeFileSync(path.join(pub, "cables", "a.json"), JSON_BODY);
  fs.writeFileSync(path.join(pub, "assets", "index-abc.js"), "var a=1;".repeat(1000));
  fs.writeFileSync(path.join(root, "file-versions.json"), JSON.stringify({ files: { "tiles/places.pmtiles": V, "cables/a.json": V }, bucket: {} }));
  await precompress(pub);
  return pub;
}
async function serve(app: express.Express, fn: (base: string) => Promise<void>) {
  const srv = http.createServer(app);
  await new Promise<void>((r) => srv.listen(0, "127.0.0.1", () => r()));
  try { await fn(`http://127.0.0.1:${(srv.address() as { port: number }).port}`); } finally { srv.closeAllConnections(); await new Promise((r) => srv.close(r)); }
}
/** the answer as it is on the wire, never decompressed for us */
const raw = (url: string, headers: Record<string, string> = {}) => new Promise<{ status: number; headers: http.IncomingHttpHeaders; body: Buffer }>((ok, no) => {
  http.get(url, { headers }, (r) => { const c: Buffer[] = []; r.on("data", (d) => c.push(d)); r.on("end", () => ok({ status: r.statusCode!, headers: r.headers, body: Buffer.concat(c) })); }).on("error", no);
});
const site = (pub: string) => { const a = express(); a.use(compression()); serveStatic(a, pub); return a; };

test("the right version is kept for a year; a wrong or missing one is not", async () => {
  await serve(site(await dist()), async (b) => {
    const range = { Range: "bytes=0-6" };
    const good = await raw(`${b}/tiles/places.pmtiles?v=${V}`, range);
    assert.equal(good.status, 206);
    assert.equal(good.body.toString(), "PMTiles");
    assert.match(good.headers["cache-control"]!, /max-age=31536000, immutable, no-transform/);
    assert.equal(good.headers.etag, `"${V}"`);
    for (const q of ["", "?v=ffffffff", "?v="]) assert.doesNotMatch((await raw(`${b}/tiles/places.pmtiles${q}`, range)).headers["cache-control"]!, /immutable/, q);
  });
});

test("REGRESSION: a release that re-dates the files does not change their tag", async () => {
  const pub = await dist();
  await serve(site(pub), async (b) => {
    const before = await raw(`${b}/cables/a.json`);
    for (const f of ["cables/a.json", "cables/a.json.br", "tiles/places.pmtiles"]) fs.utimesSync(path.join(pub, f), new Date(), new Date(Date.now() + 86_400_000));
    const after = await raw(`${b}/cables/a.json`, { "If-None-Match": before.headers.etag! });
    assert.equal(after.status, 304);
    assert.equal(after.body.length, 0);
  });
});

test("text files leave compressed as the build made them; others get the plain file", async () => {
  await serve(site(await dist()), async (b) => {
    for (const p of ["/cables/a.json", "/assets/index-abc.js"]) {
      const br = await raw(b + p, { "Accept-Encoding": "gzip, deflate, br" }), plain = await raw(b + p, { "Accept-Encoding": "identity" });
      assert.equal(br.headers["content-encoding"], "br", p);
      assert.match(String(br.headers.vary), /Accept-Encoding/i);
      assert.equal(br.headers["content-type"], plain.headers["content-type"], p);
      assert.equal(br.headers["cache-control"], plain.headers["cache-control"], p);
      assert.equal(Number(br.headers["content-length"]), br.body.length, "sent whole, with its length");
      assert.equal(plain.headers["content-encoding"], undefined);
      assert.deepEqual(brotliDecompressSync(br.body), plain.body);
      assert.equal((await raw(b + p, { "Accept-Encoding": "gzip" })).headers["content-encoding"], "gzip");
    }
    const part = await raw(`${b}/cables/a.json`, { "Accept-Encoding": "br", Range: "bytes=0-9" });
    assert.equal(part.body.toString(), JSON_BODY.slice(0, 10));
  });
});

test("the store's worker and the page are always checked again", async () => {
  await serve(site(await dist()), async (b) => {
    assert.equal((await raw(`${b}/sw.js`)).headers["cache-control"], "no-cache");
    assert.match((await raw(`${b}/index.html`)).headers["cache-control"]!, /no-store/);
    for (const p of ["/../file-versions.json", "/%2e%2e/file-versions.json"]) assert.equal((await raw(b + p)).status, 404, p);
  });
});

test("a bucket archive is kept for a year only when the bucket sent the recorded version", async () => {
  const versions = { files: {}, bucket: { power_us: { v: V, etag: "abc-3" } } };
  assert.equal(bucketAnswerIsVersion("power_us.pmtiles", V, '"abc-3"', versions), true);
  for (const [v, tag] of [["ffffffff", '"abc-3"'], [V, '"replaced"'], [undefined, '"abc-3"'], [V, null]] as const) assert.equal(bucketAnswerIsVersion("power_us.pmtiles", v, tag, versions), false);
  assert.equal(bucketAnswerIsVersion("power_zz.pmtiles", V, '"abc-3"', versions), false);
  let tag = '"abc-3"';
  const fetchImpl = (async () => new Response("PMT", { status: 206, headers: { etag: tag, "content-range": "bytes 0-2/9", "content-length": "3" } })) as unknown as typeof fetch;
  const app = express();
  app.get("/tiles-r2/:name", tilesR2Handler({ base: "http://bucket.invalid", fetchImpl, cache: null, versions }));
  await serve(app, async (b) => {
    const u = `${b}/tiles-r2/power_us.pmtiles?v=${V}`, h = { Range: "bytes=0-2" };
    assert.match((await raw(u, h)).headers["cache-control"]!, /immutable, no-transform/);
    tag = '"replaced"';
    assert.equal((await raw(u, h)).headers["cache-control"], "public, max-age=3600");
  });
});

test("the real table: every tileset, hashes match the manifest, small enough for the page", () => {
  const root = path.resolve(import.meta.dirname, "..");
  const v = computeFileVersions(root);
  const doc = JSON.parse(fs.readFileSync(path.join(root, "datacore/dataset_manifests.json"), "utf-8")) as { datasets: Record<string, { artifacts?: { path: string; sha256?: string }[] }> };
  let checked = 0;
  for (const d of Object.values(doc.datasets)) for (const a of d.artifacts ?? []) {
    const rel = a.path.replace(/^client\/public\//, "");
    if (rel !== a.path && a.sha256 && v.files[rel]) { assert.equal(v.files[rel], a.sha256.slice(0, 8), rel); checked++; }
  }
  assert.ok(checked >= 15, `${checked}`);
  assert.ok(v.bucket.power_us && v.files["tiles/places.pmtiles"] && v.files["space/moon_8k.jpg"]);
  const models = Object.entries(v.files).filter(([k]) => k.startsWith("models/")).map(([, h]) => h);
  assert.ok(models.length > 100 && new Set(models).size === 1, "the 3D craft share one version");
  assert.equal(JSON.parse(pageTable(v)).files["models/"], models[0]);
  assert.ok(pageTable(v).length < 8000, `${pageTable(v).length}`);
  assert.deepEqual(loadFileVersions("/nonexistent.json"), { files: {}, bucket: {} });
});
