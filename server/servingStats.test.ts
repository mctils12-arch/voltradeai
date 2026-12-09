// Serving rows battery (2026-12-06). The regression is the 2026-12-04 shape:
// /api/data/aircraft answered 502 to 977 of 8,824 requests (11%) in one hour,
// while the worldwide sweep was healthy and the archive kept every hour, so
// nothing alarmed.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import express from "express";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import {
  ServingStats, servingErrorText, servingRows, servingStatsMiddleware, shareStatus, SERVING_MAX_ROUTES, SERVING_MIN_REQUESTS, SERVING_WARMUP_MS,
} from "./servingStats";
import { buildFreshnessTable } from "./freshnessTable";

const here = path.dirname(fileURLToPath(import.meta.url));
const T0 = Date.UTC(2026, 11, 4, 16, 30);
const QUOTA_ERR = "aircraft feed unavailable: adsblol held by its daily quota | airplaneslive in backoff | adsbfi in backoff";

/** spread n requests (k of them 5xx) evenly over `minutes` from `start` */
function feed(s: ServingStats, clock: { t: number }, route: string, n: number, k: number, start: number, minutes: number, status = 502, err: string | null = null) {
  for (let i = 0; i < n; i++) {
    clock.t = start + Math.floor((i / n) * minutes * 60_000);
    s.record(route, i % Math.round(n / Math.max(k, 1)) === 0 && k > 0 ? status : 200, err);
  }
}

test("2026-12-04 shape: 977 of 8,824 aircraft requests answered 502 reads LATE; a healthy worldwide sweep does not mask it", () => {
  const clock = { t: T0 - 2 * 3_600_000 };
  const s = new ServingStats(() => clock.t); // process started two hours earlier
  // 8,824 requests over the hour, exactly 977 of them 502 with the route's own error text
  for (let i = 0; i < 8824; i++) {
    clock.t = T0 + Math.floor((i / 8824) * 59 * 60_000);
    s.record("/api/data/aircraft", i < 977 ? 502 : 200, i < 977 ? QUOTA_ERR : null);
    if (i % 3 === 0) s.record("/api/data/aircraft/global", 200);
  }
  const rows = servingRows(s, clock.t);
  const air = rows.find((r) => r.id === "serving:/api/data/aircraft")!;
  assert.equal(air.status, "late", "11% is above 5% and below 25%");
  assert.match(String(air.note), /^502 on 977 of 8,824 requests \(11\.1%\) in the last 60 min/);
  assert.match(String(air.note), /last error: aircraft feed unavailable: adsblol held by its daily quota/);
  assert.ok(!rows.some((r) => r.id === "serving:/api/data/aircraft/global"), "a route with no 5xx is not its own row");
  const other = rows.find((r) => r.id === "serving:all-other")!;
  assert.equal(other.status, "fresh");
  assert.match(String(other.note), /2,942 requests on 1 routes, none answered 5xx/);
  // in the whole table: the archive and the sweep fresh, the table still degraded on the serving row
  const table = buildFreshnessTable({
    streams: [{ stream: "aircraft", age_hours: 0.1, newest_file: "x" }],
    faa: { cifp: null, dtpp: null, nasr: null, aero: null }, jobs: [], serving: rows,
  }, clock.t);
  assert.equal(table.status, "degraded");
  assert.deepEqual(table.not_fresh, ["serving:/api/data/aircraft"]);
  assert.equal(table.rows.find((r) => r.id === "archive:aircraft")!.status, "fresh");
});

test("share thresholds: <= 5% fresh, <= 25% late, above stale; fewer than the minimum requests not judged", () => {
  assert.equal(shareStatus(100, 5), "fresh");
  assert.equal(shareStatus(100, 6), "late");
  assert.equal(shareStatus(100, 25), "late");
  assert.equal(shareStatus(100, 26), "stale");
  assert.equal(shareStatus(SERVING_MIN_REQUESTS - 1, SERVING_MIN_REQUESTS - 1), "idle");
});

test("the window rolls: errors older than an hour leave the row; the last error is only shown while it is in the window", () => {
  const clock = { t: T0 };
  const s = new ServingStats(() => clock.t - 3 * 3_600_000);
  feed(s, clock, "/api/data/trains", 100, 50, T0, 10, 500, "upstream timeout");
  assert.equal(servingRows(s, clock.t).find((r) => r.id === "serving:/api/data/trains")!.status, "stale");
  // 61 minutes later, only clean traffic
  feed(s, clock, "/api/data/trains", 100, 0, T0 + 61 * 60_000, 10);
  const rows = servingRows(s, clock.t);
  assert.ok(!rows.some((r) => r.id === "serving:/api/data/trains"), "no 5xx in the window, no row");
  assert.equal(s.window().find((w) => w.route === "/api/data/trains")!.lastErrText, null);
});

test("a fresh process reads as a labelled restart, not as stale: counting since its start, too few requests not judged", () => {
  const clock = { t: T0 };
  const s = new ServingStats(() => clock.t); // started at T0 (a deploy)
  clock.t = T0 + 90_000;
  s.record("/api/data/aircraft", 200);
  s.record("/api/data/aircraft", 502, "x");
  const rows = servingRows(s, clock.t);
  const air = rows.find((r) => r.id === "serving:/api/data/aircraft")!;
  assert.equal(air.status, "idle");
  assert.match(String(air.note), /since 16:30 UTC \(process start: counters begin again after each deploy or restart\)/);
  assert.match(String(air.note), /fewer than 20 requests, not judged/);
  assert.match(String(air.note), /a deploy switchover, answered 502 by Railway's proxy\) are not counted/);
  assert.equal(rows.find((r) => r.id === "serving:all-other")!.status, "idle");
});

test("warming up after a start is not an error for 15 minutes; the same answer later is, and so is a 503 without Retry-After", async () => {
  // The shape after every deploy: about thirty routes answer 503 + Retry-After
  // while their first archive scan runs. Counted as errors, each deploy would
  // read late or stale for an hour.
  const clock = { t: T0 };
  const s = new ServingStats(() => clock.t); // process starts at T0
  for (let i = 0; i < 40; i++) { clock.t = T0 + i * 5_000; s.record("/api/data/short-volume", 503, "warming up", true); }
  for (let i = 0; i < 60; i++) { clock.t = T0 + 4 * 60_000 + i * 5_000; s.record("/api/data/short-volume", 200); }
  let rows = servingRows(s, clock.t);
  assert.ok(!rows.some((r) => r.id === "serving:/api/data/short-volume"), "no error, no row of its own");
  const other = rows.find((r) => r.id === "serving:all-other")!;
  assert.equal(other.status, "fresh");
  assert.match(String(other.note), /100 requests on 1 routes, none answered 5xx/);
  assert.match(String(other.note), /40 answered "warming up" \(503 with Retry-After\) in the first 15 min after the start, not counted as errors/);
  // control 1: the same 40 answers counted as errors would read stale (40%)
  assert.equal(shareStatus(100, 40), "stale");
  // control 2: a 503 without Retry-After in the same minutes IS an error
  clock.t = T0 + 9 * 60_000;
  for (let i = 0; i < 30; i++) s.record("/api/data/trains", 503, "trains fetch failed");
  assert.equal(servingRows(s, clock.t).find((r) => r.id === "serving:/api/data/trains")!.status, "stale");
  // control 3: still "warming up" after the 15 minutes is an error like any other
  clock.t = T0 + SERVING_WARMUP_MS + 1_000;
  for (let i = 0; i < 30; i++) s.record("/api/data/short-volume", 503, "warming up", true);
  rows = servingRows(s, clock.t);
  const sv = rows.find((r) => r.id === "serving:/api/data/short-volume")!;
  assert.equal(sv.status, "late", "30 of 130 = 23%");
  assert.match(String(sv.note), /^503 on 30 of 130 requests/);
  assert.match(String(sv.note), /40 answered "warming up"/);
  // the middleware reads the header the route set
  const s2 = new ServingStats();
  const app = express();
  app.use(servingStatsMiddleware(() => s2));
  app.get("/api/data/warm", (_req, res) => { res.status(503).set("Retry-After", "60").json({ error: "warming up — first archive scan in progress" }); });
  app.get("/api/data/down", (_req, res) => { res.status(503).json({ error: "trains fetch failed" }); });
  const srv = app.listen(0);
  await new Promise<void>((r) => srv.once("listening", () => r()));
  const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
  try {
    const r = await fetch(`${base}/api/data/warm`);
    assert.equal(r.status, 503);
    assert.equal(r.headers.get("retry-after"), "60");
    assert.equal((await fetch(`${base}/api/data/down`)).status, 503);
    await new Promise((r2) => setTimeout(r2, 20));
    const w = Object.fromEntries(s2.window().map((x) => [x.route, x]));
    assert.deepEqual([w["/api/data/warm"].total, w["/api/data/warm"].warm, w["/api/data/warm"].err], [1, 1, 0]);
    assert.deepEqual([w["/api/data/down"].total, w["/api/data/down"].warm, w["/api/data/down"].err], [1, 0, 1]);
  } finally {
    srv.close();
  }
});

test("route cap: past the cap a new route is not counted, and the summary says how many were dropped", () => {
  const clock = { t: T0 };
  const s = new ServingStats(() => clock.t - 7_200_000);
  for (let i = 0; i < SERVING_MAX_ROUTES + 5; i++) s.record(`/api/data/r${i}`, 200);
  assert.equal(s.window().length, SERVING_MAX_ROUTES);
  assert.equal(s.dropped, 5);
  assert.match(String(servingRows(s, clock.t).find((r) => r.id === "serving:all-other")!.note), /5 requests on routes past the 300-route cap not counted/);
});

test("middleware: counts /api/data/* by the matched route pattern, keeps a 5xx JSON error text, never changes the response", async () => {
  const s = new ServingStats();
  const app = express();
  app.use(servingStatsMiddleware(() => s));
  app.get("/api/data/plates/:airport/:pdf", (_req, res) => { res.json({ ok: true }); });
  app.get("/api/data/aircraft", (_req, res) => { res.status(502).json({ error: QUOTA_ERR, aircraft: [] }); });
  app.get("/api/health", (_req, res) => { res.status(503).json({ error: "not a data route" }); });
  const srv = app.listen(0);
  await new Promise<void>((r) => srv.once("listening", () => r()));
  const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
  try {
    assert.equal((await fetch(`${base}/api/data/plates/KAUS/A.PDF`)).status, 200);
    assert.equal((await fetch(`${base}/api/data/plates/KSFO/B.PDF`)).status, 200);
    const r = await fetch(`${base}/api/data/aircraft`);
    assert.equal(r.status, 502);
    assert.deepEqual(await r.json(), { error: QUOTA_ERR, aircraft: [] }, "the body is untouched");
    assert.equal((await fetch(`${base}/api/health`)).status, 503);
    assert.equal((await fetch(`${base}/api/data/nope`)).status, 404);
    await new Promise((r2) => setTimeout(r2, 20)); // let "finish" handlers run
    const w = Object.fromEntries(s.window().map((x) => [x.route, x]));
    assert.deepEqual(Object.keys(w).sort(), ["/api/data/aircraft", "/api/data/plates/:airport/:pdf"], "one key per pattern; non-data and unmatched paths not counted");
    assert.equal(w["/api/data/plates/:airport/:pdf"].total, 2);
    assert.equal(w["/api/data/aircraft"].err, 1);
    assert.equal(w["/api/data/aircraft"].lastErrText, QUOTA_ERR);
    assert.equal(w["/api/data/aircraft"].lastErrStatus, 502);
  } finally {
    srv.close();
  }
});

test("wiring: index.ts mounts the counter before the routes register; the live table carries the serving rows", () => {
  const idx = fs.readFileSync(path.join(here, "index.ts"), "utf8");
  const m = idx.indexOf("app.use(servingStatsMiddleware())");
  assert.ok(m > 0 && m < idx.indexOf("await registerRoutes(httpServer, app)"));
  const ft = fs.readFileSync(path.join(here, "freshnessTable.ts"), "utf8");
  assert.match(ft, /servingRows\(servingStats\(\), nowMs\)/);
});

// Replay onto main (2026-12-09): the stored error text and the middleware's own failures.
test("the kept error text has no query string, address, credential or e-mail, and is at most 200 characters", () => {
  const raw = "upstream GET https://api.example.com/v1/x?key=abc123&user=jo@x.com failed from 10.1.2.3: Bearer abcdef123456 token=zzz " + "y".repeat(500);
  const t = servingErrorText(raw);
  assert.ok(t.length <= 200);
  for (const bad of ["key=abc123", "jo@x.com", "10.1.2.3", "abcdef123456", "zzz"]) assert.ok(!t.includes(bad), `${bad} kept in: ${t}`);
  assert.match(t, /https:\/\/api\.example\.com\/v1\/x\?\[query removed\]/);
  assert.equal(servingErrorText(QUOTA_ERR), QUOTA_ERR, "a plain provider message is kept as it is");
  assert.equal(servingErrorText("is it down? yes"), "is it down? yes", "a question mark in prose is not a query string");
});

test("the middleware stores the scrubbed text, and a counter that throws never touches the response", async () => {
  const s = new ServingStats();
  const app = express();
  let boom = false;
  app.use(servingStatsMiddleware(() => { if (boom) throw new Error("counter broke"); return s; }));
  app.get("/api/data/x", (_req, res) => { res.status(500).json({ error: "failed GET /feed?token=sekret from 192.168.0.9" }); });
  const srv = app.listen(0);
  await new Promise<void>((r) => srv.once("listening", () => r()));
  const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
  try {
    const r = await fetch(`${base}/api/data/x`);
    assert.deepEqual(await r.json(), { error: "failed GET /feed?token=sekret from 192.168.0.9" }, "the visitor still gets the body unchanged");
    await new Promise((r2) => setTimeout(r2, 20));
    assert.equal(s.window()[0].lastErrText, "failed GET /feed?[query removed] from [ip]");
    boom = true;
    const mod = await import("./servingStats");
    const before = mod.servingRecordFailures;
    const r2 = await fetch(`${base}/api/data/x`);
    assert.equal(r2.status, 500);
    await new Promise((r3) => setTimeout(r3, 20));
    assert.equal(mod.servingRecordFailures, before + 1, "a failure to count is counted, never thrown into the request");
  } finally { srv.close(); }
});

test("bounded: a route keeps at most an hour of per-minute buckets however long it runs", () => {
  const clock = { t: T0 };
  const s = new ServingStats(() => clock.t);
  for (let m = 0; m < 3 * 60; m++) { clock.t = T0 + m * 60_000; s.record("/api/data/a", 200); }
  const buckets = (s as unknown as { routes: Map<string, { buckets: unknown[] }> }).routes.get("/api/data/a")!.buckets.length;
  assert.ok(buckets <= 61, `buckets ${buckets}`);
  assert.equal(SERVING_MAX_ROUTES, 300);
});
