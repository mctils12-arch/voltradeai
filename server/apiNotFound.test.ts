import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { AddressInfo } from "node:net";
import express from "express";
import { apiBadPath, apiMiss, apiNotFound, isV1Address } from "./apiNotFound";
import { serveStatic } from "./static";

test("a v1 address is recognised with its values, in any case, with or without a closing slash", () => {
  for (const p of ["/api/v1/data/cot", "/API/v1/data/cot/", "/api/v1/tracks/aircraft/a1b2c3", "/api/v1/meta", "/api/v1/openapi.json", "/api/v1/agent-tools"]) assert.equal(isV1Address(p), true, p);
  for (const p of ["/api/v1", "/api/v1/data", "/api/v1/tracks/aircraft", "/api/v1/tracks//a1b2c3", "/api/v1/data/cot/x", "/api/data/cot"]) assert.equal(isV1Address(p), false, p);
});

test("a wrong method on a v1 address is 405; anything else nobody answered is 404", () => {
  assert.equal(apiMiss("POST", "/api/v1/data/cot").status, 405);
  assert.equal(apiMiss("POST", "/api/v1/data/nope").status, 404);
  assert.deepEqual(apiMiss("GET", "/api/nope"), { status: 404, body: { error: "no such API address", docs: "/developers" } });
});

test("mounted as index.ts mounts it: pages, files and real routes are untouched", async () => {
  const dist = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "api404-")), "public");
  fs.mkdirSync(dist);
  fs.writeFileSync(path.join(dist, "index.html"), "<html>the site</html>");
  const app = express();
  app.get("/api/health", (_q, r) => { r.json({ status: "ok" }); });
  app.post("/api/billing/webhook", (_q, r) => { r.json({ received: true }); });
  app.get("/api/v1/data/cot", (_q, r) => { r.json({ api_version: "v1" }); });
  app.get("/api/v1/tracks/:kind/:id", (_q, r) => { r.json({ api_version: "v1" }); });
  app.use("/api", apiNotFound);
  app.use("/api", apiBadPath);
  serveStatic(app, dist);
  const s = app.listen(0);
  try {
    await new Promise((r) => s.once("listening", r));
    const base = `http://127.0.0.1:${(s.address() as AddressInfo).port}`;
    const ask = async (p: string, method = "GET") => {
      const r = await fetch(base + p, { method });
      const text = await r.text();
      return { status: r.status, type: r.headers.get("content-type") ?? "", allow: r.headers.get("allow"), body: text.startsWith("{") ? JSON.parse(text) : text };
    };
    assert.equal((await ask("/api/health")).body.status, "ok");
    assert.equal((await ask("/api/billing/webhook", "POST")).body.received, true);
    for (const p of ["/", "/apikeys", "/developers", "/app"]) assert.equal((await ask(p)).body, "<html>the site</html>", p);
    for (const p of ["/api", "/api/nope", "/api/v1/data/nope", "/api/nope.json"]) {
      const r = await ask(p);
      assert.equal(r.status, 404, p);
      assert.match(r.type, /json/, p);
      assert.deepEqual(r.body, { error: "no such API address", docs: "/developers" });
    }
    const wrong = await ask("/api/v1/data/cot", "POST");
    assert.deepEqual([wrong.status, wrong.allow, wrong.body.error], [405, "GET, HEAD", "this address only answers GET"]);
    const bad = await ask("/api/v1/tracks/aircraft/%zz");
    assert.equal(bad.status, 400);
    assert.match(bad.body.error, /% sign/);
    assert.equal((await ask("/api/v1/data/cot", "HEAD")).status, 200);
  } finally { s.close(); }
});

test("index.ts mounts it after the routes and before both page fallbacks", () => {
  const src = fs.readFileSync(new URL("./index.ts", import.meta.url), "utf8");
  const at = src.indexOf('app.use("/api", apiNotFound)');
  assert.ok(at > src.indexOf("await registerRoutes(httpServer, app)"));
  assert.ok(at < src.indexOf("serveStatic(app);") && at < src.indexOf("await setupVite(httpServer, app)"));
  assert.ok(src.indexOf('app.use("/api", apiBadPath)') < src.indexOf("app.use((err: any"));
});
