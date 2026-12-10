// ph-1 ([RULE-REVIEW] 2026-12-10): the hourly pipeline-health sample is one
// /api/health request over loopback. A tiny local HTTP server stands in for
// /api/health and records through the REAL recordHealthSnapshot, as the bot's
// handler does; nothing here imports or touches server/bot.ts.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import http from "node:http";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import {
  healthSamplerTick, bootHealthSampler, healthSamplerEnabled, healthSamplerState, listeningPort,
  _resetHealthSamplerForTests, SAMPLER_FIRST_MS, SAMPLER_EVERY_MS, SAMPLER_SKIP_IF_NEWER_MS,
} from "./pipelineHealthSampler";
import { recordHealthSnapshot, readHealthHistory, resetHealthHistoryThrottleForTest, newestHealthLineMs } from "./pipelineHealthHistory";
import { archiveRows } from "./freshnessTable";

const here = path.dirname(fileURLToPath(import.meta.url));
const OK = { status: "ok", checks: { server: { heap_used_mb: 1, rss_mb: 2 }, database: { status: "ok" }, alpaca: { status: "ok" }, python: { status: "ok" }, scanner: { status: "ok" }, licensing: { status: "ok" }, bot: { status: "active" } } };

/** A stand-in /api/health: records a snapshot (the real function) and answers `code`. */
async function fakeHealth(base: string, code = 200, clock: () => number = Date.now) {
  const hits: string[] = [];
  const srv = http.createServer((req, res) => {
    hits.push(`${req.method} ${req.url} ${req.headers["user-agent"]}`);
    if (req.url === "/api/health") {
      recordHealthSnapshot(OK, base, clock());
      res.writeHead(code, { "content-type": "application/json" });
      res.end(JSON.stringify(OK));
      return;
    }
    res.writeHead(404);
    res.end();
  });
  srv.listen(0, "127.0.0.1");
  await new Promise((r) => srv.once("listening", r));
  return { srv, port: (srv.address() as AddressInfo).port, hits, close: () => new Promise((r) => srv.close(r)) };
}

const tmp = (n: string) => fs.mkdtempSync(path.join(os.tmpdir(), `phs-${n}-`));
beforeEach(() => { _resetHealthSamplerForTests(); resetHealthHistoryThrottleForTest(); });

test("a tick asks loopback /api/health once and the handler's line appears", async () => {
  const base = tmp("ask");
  const T = Date.parse("2026-12-10T10:00:00Z");
  const h = await fakeHealth(base, 200, () => T);
  try {
    const r = await healthSamplerTick({ port: h.port, baseDir: base, now: () => T });
    assert.deepEqual(r, { outcome: "asked", reason: null });
    assert.deepEqual(h.hits, ["GET /api/health voltradeai-health-sampler/1.0"]);
    const rows = readHealthHistory(1, base, T);
    assert.equal(rows.length, 1);
    assert.equal(rows[0].t, T / 1000);
    assert.equal(newestHealthLineMs(base, T), T);
    assert.equal(healthSamplerState().asked, 1);
  } finally { await h.close(); }
});

test("a tick is skipped when the newest line is under 55 min old (somebody already asked)", async () => {
  const base = tmp("skip");
  const T = Date.parse("2026-12-10T10:00:00Z");
  recordHealthSnapshot(OK, base, T - (SAMPLER_SKIP_IF_NEWER_MS - 60_000));
  const h = await fakeHealth(base, 200, () => T);
  try {
    assert.equal((await healthSamplerTick({ port: h.port, baseDir: base, now: () => T })).outcome, "skipped");
    assert.equal(h.hits.length, 0, "no request");
    // 56 min later than that line: asked
    resetHealthHistoryThrottleForTest();
    const r = await healthSamplerTick({ port: h.port, baseDir: base, now: () => T + 2 * 60_000 });
    assert.equal(r.outcome, "asked");
    assert.equal(h.hits.length, 1);
  } finally { await h.close(); }
});

test("a failed or non-200 answer is counted with its reason and writes nothing", async () => {
  const base = tmp("fail");
  const T = Date.parse("2026-12-10T10:00:00Z");
  // a 503 that writes nothing (a fake that does not record)
  const srv = http.createServer((_req, res) => { res.writeHead(503); res.end("{}"); });
  srv.listen(0, "127.0.0.1");
  await new Promise((r) => srv.once("listening", r));
  try {
    const port = (srv.address() as AddressInfo).port;
    const r = await healthSamplerTick({ port, baseDir: base, now: () => T });
    assert.deepEqual(r, { outcome: "failed", reason: "/api/health answered 503" });
  } finally { await new Promise((r) => srv.close(r)); }
  // nothing listening
  const dead = await healthSamplerTick({ port: 1, baseDir: base, now: () => T, timeoutMs: 2000 });
  assert.equal(dead.outcome, "failed");
  assert.ok(dead.reason && dead.reason.length > 0);
  // not listening yet
  assert.deepEqual(await healthSamplerTick({ port: null, baseDir: base, now: () => T }), { outcome: "failed", reason: "the server is not listening yet (no port)" });
  assert.equal(healthSamplerState().failed, 3);
  assert.equal(readHealthHistory(1, base, T).length, 0, "no line written");
});

test("the switch: VOLTRADE_HEALTH_SAMPLER off means no timer at all", () => {
  assert.equal(healthSamplerEnabled({}), true, "default on");
  for (const v of ["0", "false", "off", "OFF"]) assert.equal(healthSamplerEnabled({ VOLTRADE_HEALTH_SAMPLER: v }), false, v);
  assert.equal(healthSamplerEnabled({ VOLTRADE_HEALTH_SAMPLER: "1" }), true);
  const fake = { address: () => null } as unknown as http.Server;
  assert.equal(bootHealthSampler(fake, { env: { VOLTRADE_HEALTH_SAMPLER: "0" } }), false);
  assert.equal(bootHealthSampler(fake, { env: {}, firstMs: 3_600_000 }), true);
  assert.equal(bootHealthSampler(fake, { env: {} }), false, "idempotent");
});

test("the timer: nothing at import; first tick 12 min after boot, then hourly", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
  const fake = { address: () => null } as unknown as http.Server;
  try {
    assert.equal(healthSamplerState().ticks, 0, "importing the module starts nothing");
    bootHealthSampler(fake, { env: {} });
    t.mock.timers.tick(SAMPLER_FIRST_MS - 1);
    assert.equal(healthSamplerState().ticks, 0);
    t.mock.timers.tick(1);
    assert.equal(healthSamplerState().ticks, 1);
    t.mock.timers.tick(SAMPLER_EVERY_MS * 2);
    assert.equal(healthSamplerState().ticks, 3);
  } finally { t.mock.timers.reset(); }
});

test("the deploy-gate smoke's server never lives long enough for a first tick", () => {
  const smoke = fs.readFileSync(path.join(here, "..", "scripts", "deploy_gate_smoke.mjs"), "utf8");
  const n = (name: string) => Number(new RegExp(`const ${name} = (\\d+)`).exec(smoke)?.[1]);
  const lifeMs = (n("HEALTHCHECK_TIMEOUT_S") + n("BOOT_GRACE_S")) * 1000;
  assert.ok(lifeMs > 0, "the smoke's time limits were read");
  assert.ok(SAMPLER_FIRST_MS > lifeMs, `first tick ${SAMPLER_FIRST_MS} ms vs the smoke's ${lifeMs} ms`);
});

test("booted only from registerRoutes, never from the bot's own code", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.match(routes, /bootHealthSampler\(httpServer\);/);
  const bot = fs.readFileSync(path.join(here, "bot.ts"), "utf8");
  assert.doesNotMatch(bot, /pipelineHealthSampler|bootHealthSampler/);
  assert.equal(listeningPort({ address: () => ({ port: 5123, address: "0.0.0.0", family: "IPv4" }) } as unknown as http.Server), 5123);
});

test("the freshness row: fresh after a tick, late then stale with the sampler dead (control)", () => {
  const now = Date.parse("2026-12-10T09:30:00Z");
  const row = (ageH: number) => archiveRows([{ stream: "pipeline_health", age_hours: ageH, newest_file: "x" }], now)[0];
  assert.equal(row(0.5).status, "fresh");
  assert.equal(row(1.9).status, "fresh");
  assert.equal(row(3).status, "late");
  assert.equal(row(5.1).status, "stale", "the sampler dead for 5 h");
  assert.equal(row(8).status, "stale", "the production reading of 2026-12-10 09:38Z");
  assert.match(String(row(0.5).note), /every hour from the server's own timer/);
});
