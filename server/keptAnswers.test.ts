import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import type { AddressInfo } from "node:net";
import { KEPT_ROUTES, KEEP_EVERY_MS, askHandler, installKeptAnswers, isKeepable, keptName } from "./keptAnswers";
import { SNAPSHOT_MAX_AGE_MS, loadSnapshot } from "./derivedSnapshot";
import { warmupNoStore } from "./warmupNoStore";

type Answer = { kind?: string; owners?: number[]; kept_at?: string };

const ROUTE = "/api/data/fleet-utilization";
const tmp = () => fs.mkdtempSync(path.join(os.tmpdir(), "kept-"));

/** A server with the real wrapper around one route, as index.ts mounts it. */
async function serve(dir: string, clock: { t: number }, answer: (req: express.Request, res: express.Response) => unknown,
                     run: (get: (p: string) => Promise<{ status: number; body: Answer; headers: Headers }>, kept: ReturnType<typeof installKeptAnswers>) => Promise<void>) {
  const app = express();
  app.use("/api", warmupNoStore);
  const kept = installKeptAnswers(app, { dir, now: () => clock.t, firstRoundMs: null, spacingMs: 0 });
  app.get(ROUTE, answer);
  app.get("/api/data/alerts", answer);
  const s = app.listen(0);
  try {
    await new Promise((r) => s.once("listening", r));
    const base = `http://127.0.0.1:${(s.address() as AddressInfo).port}`;
    await run(async (p) => { const r = await fetch(base + p); return { status: r.status, body: await r.json(), headers: r.headers }; }, kept);
  } finally { s.close(); }
}
const warm503 = (_q: unknown, res: express.Response) => res.status(503).set("Retry-After", "60").json({ error: "warming up", warming_up: true });
const good = (n: number) => (_q: unknown, res: express.Response) => { res.set("Cache-Control", "public, max-age=1800"); res.json({ kind: "derived", owners: [n] }); };

test("after a restart the saved answer goes out, with the time it was saved", async () => {
  const dir = tmp(); const clock = { t: Date.parse("2026-12-27T20:00:00Z") };
  await serve(dir, clock, good(1), async (get) => {
    const r = await get(ROUTE);
    assert.deepEqual(r.body, { kind: "derived", owners: [1] }, "a fresh answer is unchanged");
  });
  clock.t += 3 * 3600_000;
  await serve(dir, clock, warm503, async (get) => {
    const r = await get(ROUTE);
    assert.equal(r.status, 200);
    assert.deepEqual(r.body, { kind: "derived", owners: [1], kept_at: "2026-12-27T20:00:00.000Z" });
    assert.equal(r.headers.get("cache-control"), "no-store", "a browser must not hold on to it");
    assert.equal(r.headers.get("retry-after"), null);
    const again = await get(ROUTE);
    assert.equal(again.body.kept_at, "2026-12-27T20:00:00.000Z", "never re-stamped");
  });
});

test("a warm-up said with status 200 is replaced too", async () => {
  const dir = tmp(); const clock = { t: Date.now() };
  await serve(dir, clock, good(2), async (get) => { await get(ROUTE); });
  await serve(dir, clock, (_q, res) => res.json({ warming_up: true, count: 0 }), async (get) => {
    assert.deepEqual((await get(ROUTE)).body.owners, [2]);
  });
});

test("with nothing saved, or a copy older than a week, the warm-up answer stands", async () => {
  const dir = tmp(); const clock = { t: Date.now() };
  await serve(dir, clock, warm503, async (get) => {
    const r = await get(ROUTE);
    assert.equal(r.status, 503); assert.equal(r.headers.get("retry-after"), "60");
  });
  await serve(dir, clock, good(1), async (get) => { await get(ROUTE); });
  clock.t += SNAPSHOT_MAX_AGE_MS + 1;
  await serve(dir, clock, warm503, async (get) => { assert.equal((await get(ROUTE)).status, 503); });
});

test("a route that is not listed is untouched, and a query string is neither saved nor answered from the copy", async () => {
  const dir = tmp(); const clock = { t: Date.now() };
  await serve(dir, clock, good(1), async (get) => {
    await get("/api/data/alerts"); await get(`${ROUTE}?top=3`);
    assert.deepEqual(fs.readdirSync(dir), []);
    await get(ROUTE);
    assert.equal(fs.readdirSync(dir).length, 1);
  });
  await serve(dir, clock, warm503, async (get) => {
    assert.equal((await get("/api/data/alerts")).status, 503);
    assert.equal((await get(`${ROUTE}?top=3`)).status, 503);
  });
});

test("one save an hour: a busy page does not write on every request", async () => {
  const dir = tmp(); const clock = { t: 1_800_000_000_000 }; let n = 0;
  await serve(dir, clock, (q, res) => good(++n)(q, res), async (get) => {
    await get(ROUTE); await get(ROUTE);
    assert.deepEqual(loadSnapshot(keptName(ROUTE), dir, clock.t)?.data, { kind: "derived", owners: [1] });
    clock.t += KEEP_EVERY_MS;
    await get(ROUTE);
    assert.deepEqual(loadSnapshot(keptName(ROUTE), dir, clock.t)?.data, { kind: "derived", owners: [3] });
  });
});

test("the hourly round keeps a page nobody opened, and saves no warm-up answer over a good one", async () => {
  const dir = tmp(); const clock = { t: Date.now() };
  await serve(dir, clock, good(7), async (_get, kept) => {
    assert.equal(await kept.round(), 1);
    assert.equal(await kept.round(), 0, "saved within the hour");
  });
  await serve(dir, clock, warm503, async (_get, kept) => {
    clock.t += KEEP_EVERY_MS;
    assert.equal(await kept.round(), 0);
    assert.deepEqual((loadSnapshot(keptName(ROUTE), dir, clock.t)?.data as Answer).owners, [7]);
  });
});

test("errors, switched-off feeds and kept copies are never saved", () => {
  assert.equal(isKeepable(200, { rows: [] }), true);
  for (const b of [{ error: "x" }, { enabled: false }, { awaiting_key: true }, { warming_up: true }, { kept_at: "x" }, null, [1]]) assert.equal(isKeepable(200, b), false);
  assert.equal(isKeepable(500, { rows: [] }), false);
});

test("a handler that throws, rejects or never answers gives no answer", async () => {
  assert.equal(await askHandler(() => { throw new Error("x"); }, ROUTE), null);
  assert.equal(await askHandler(async () => { throw new Error("x"); }, ROUTE), null);
  const alive = setTimeout(() => {}, 1_000); // the round's own timers never hold the server open
  try { assert.equal(await askHandler(() => undefined, ROUTE, 5), null); } finally { clearTimeout(alive); }
});

test("every listed page is a real route with one handler, and the wrapper is installed before them", () => {
  const src = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  const at = src.indexOf("installKeptAnswers(app)");
  assert.ok(at > 0);
  for (const r of KEPT_ROUTES) {
    const i = src.search(new RegExp(`app\\.get\\("${r}", (?:async )?\\(`));
    assert.ok(i > at, `${r} is registered in routes.ts, after the wrapper`);
  }
  assert.equal(new Set(KEPT_ROUTES.map(keptName)).size, KEPT_ROUTES.length, "no two pages share a file");
});

test("warnings, live status and air quality are never kept", () => {
  for (const p of ["alerts", "plants-under-alerts", "fires-near-facilities", "airport-status", "border-waits", "air-quality", "hurricanes", "earthquakes"]) {
    assert.ok(!KEPT_ROUTES.includes(`/api/data/${p}`), p);
  }
});
