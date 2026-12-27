import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import express from "express";
import { warmupNoStore } from "./warmupNoStore";

test("a warm-up answer is never kept, a real one keeps its own cache time", async () => {
  const app = express();
  app.use("/api", warmupNoStore);
  app.get("/api/a", (_q, r) => { r.set("Cache-Control", "public, max-age=86400"); r.json({ warming_up: true, rows: [] }); });
  app.get("/api/b", (_q, r) => { r.set("Cache-Control", "public, max-age=86400"); r.json({ rows: [1] }); });
  const srv = app.listen(0);
  try {
    const base = `http://127.0.0.1:${(srv.address() as any).port}`;
    assert.equal((await fetch(`${base}/api/a`)).headers.get("cache-control"), "no-store");
    assert.equal((await fetch(`${base}/api/b`)).headers.get("cache-control"), "public, max-age=86400");
  } finally { srv.close(); }
});

test("index.ts mounts it for the API before the routes register", () => {
  const src = fs.readFileSync(new URL("./index.ts", import.meta.url), "utf8");
  const at = src.indexOf('app.use("/api", warmupNoStore)');
  assert.ok(at > 0 && at < src.indexOf("registerRoutes(httpServer"));
});
