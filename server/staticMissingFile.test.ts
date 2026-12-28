/**
 * A missing FILE is a 404; a page-like path still gets the app.
 *
 * Regression (2026-12-08): every unmatched request got index.html with a
 * success status. `/tiles/power_hifld.pmtiles` (not in the repo since
 * 2026-07-31) answered 206 text/html, and three map layers drew nothing for
 * four months with no error.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import express from "express";
import { FILE_EXTENSIONS, isFileRequest, serveStatic } from "./static";

function distDir(): string {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "vt-static-"));
  fs.writeFileSync(path.join(d, "index.html"), "<!doctype html><title>app</title>");
  fs.mkdirSync(path.join(d, "tiles"));
  fs.writeFileSync(path.join(d, "tiles", "places.pmtiles"), Buffer.from("PMTiles-bytes-0123456789"));
  fs.mkdirSync(path.join(d, "assets"));
  fs.writeFileSync(path.join(d, "assets", "index-abc123.js"), "console.log(1)");
  return d;
}

async function withServer(app: express.Express, fn: (base: string) => Promise<void>) {
  const srv = http.createServer(app);
  await new Promise<void>((r) => srv.listen(0, "127.0.0.1", () => r()));
  const port = (srv.address() as { port: number }).port;
  try { await fn(`http://127.0.0.1:${port}`); } finally { await new Promise((r) => srv.close(r)); }
}

test("isFileRequest: by the last segment's extension; pages and .html are not files", () => {
  for (const p of ["/tiles/power_hifld.pmtiles", "/cables/submarine_cables.json", "/assets/index-abc.js", "/assets/index-abc.css",
    "/favicon.ico", "/models/a320.glb", "/tiles/places.PMTILES", "/a/b/c.d/file.png", "/x.js.map"]) {
    assert.equal(isFileRequest(p), true, p);
  }
  for (const p of ["/", "/app", "/developers", "/data", "/newsletter/2026-12", "/moon.html", "/app/", "/.well-known", "/v1.0", "/name.", "/api/nope"]) {
    assert.equal(isFileRequest(p), false, p);
  }
  assert.equal(FILE_EXTENSIONS.has("html"), false, "a page-like .html path still gets the app");
});

test("a file the folder holds is served; a missing one is 404, not the page; pages still get the app", async () => {
  const app = express();
  app.get("/api/ok", (_q, r) => { r.json({ ok: 1 }); });
  serveStatic(app, distDir());
  await withServer(app, async (base) => {
    // held: served as itself, range reads included (what PMTiles does)
    const held = await fetch(`${base}/tiles/places.pmtiles`, { headers: { range: "bytes=0-6" } });
    assert.equal(held.status, 206);
    assert.equal(await held.text(), "PMTiles");
    assert.equal((await fetch(`${base}/assets/index-abc123.js`)).status, 200);

    // the 2026-12-08 shape: a tile archive the repo does not hold
    const missing = await fetch(`${base}/tiles/power_hifld.pmtiles`, { headers: { range: "bytes=0-15" } });
    assert.equal(missing.status, 404, "not 206 with the page in it");
    assert.match(missing.headers.get("content-type") ?? "", /text\/plain/);
    assert.doesNotMatch(await missing.text(), /<!doctype html>/i);
    assert.match(missing.headers.get("cache-control") ?? "", /no-store/, "a 404 is never cached: the file may arrive with the next deploy");

    for (const p of ["/cables/nope.json", "/assets/index-OLDHASH.js", "/platforms/x.json", "/favicon-missing.ico"]) {
      assert.equal((await fetch(`${base}${p}`)).status, 404, p);
    }
    // a query string does not hide the extension
    assert.equal((await fetch(`${base}/tiles/gone.pmtiles?v=2`)).status, 404);

    // pages: the app, as before, never cached
    // (2026-12-28: each with its own title, and an address that is no page is a 404)
    for (const [p, status, title] of [["/", 200, "app"], ["/app", 200, "app"], ["/developers", 200, "Developers | VolTradeAI"],
      ["/data?utm_source=x", 404, "Page not found | VolTradeAI"], ["/some/deep/page", 404, "Page not found | VolTradeAI"]] as const) {
      const r = await fetch(`${base}${p}`);
      assert.equal(r.status, status, p);
      assert.ok((await r.text()).includes(`<title>${title}</title>`), p);
      assert.match(r.headers.get("cache-control") ?? "", /no-store/, p);
    }
    // a route mounted before static is untouched
    assert.deepEqual(await (await fetch(`${base}/api/ok`)).json(), { ok: 1 });
  });
});

test("a page whose address is also a folder answers at that address, without a redirect", async () => {
  const dir = distDir();
  fs.mkdirSync(path.join(dir, "newsletter"));
  const app = express();
  serveStatic(app, dir);
  await withServer(app, async (base) => {
    const r = await fetch(`${base}/newsletter`, { redirect: "manual" });
    assert.equal(r.status, 200);
    assert.match(await r.text(), /<title>Newsletter \| VolTradeAI<\/title>/);
  });
});
