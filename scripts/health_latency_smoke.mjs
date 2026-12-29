#!/usr/bin/env node
// health_latency_smoke.mjs — how LONG /api/health takes when the broker is silent.
//
// WHY (KNOWN BROKEN #67, 2026-12-15): a deploy failed Railway's health check
// although the new container was listening 7 s after it started. No probe was
// answered in the 60 s window. The handler awaited the Alpaca account read
// (15 s limit) and a Python start before it wrote a byte, and the bot's first
// scan starts about 10 s after boot. This service has a volume, so Railway had
// already stopped the old container: the site answered 502 for 8 minutes,
// until a person redeployed. deploy_gate_smoke.mjs could not see it: with no
// broker credentials Alpaca refuses at once, so the answer is always quick.
//
// WHAT IT DOES: boots `node dist/index.cjs` as deploy_gate_smoke.mjs does, with
// one difference: a preload (health_latency_stall.cjs) makes the Alpaca account
// read hang. Then it asks /api/health PROBES times and requires every answer
// to be HTTP 200 inside BUDGET_MS. It also requires the payload to SAY the
// account read was given up at the deadline; otherwise the stall did not take
// and the run proved nothing.
//
// Run after deploy_gate_smoke.mjs: it reuses that build unless --build is passed.
// Exit 0 = every answer inside the budget. 1 = an answer was late or not 200. 2 = could not run.
import { spawn, spawnSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
// BUDGET: the handler's deadline is 3 s (server/healthGate.ts). The process is asked right after boot,
// when its event loop stalls: production logs stalls of up to 4.7 s in the first seconds, and on
// 2026-12-15 a CI runner answered one of three in 5,142 ms (3 s deadline + a 2 s stall) and failed the
// first budget of 5 s. The thing this smoke exists to catch is a wait on the broker's own 15 s limit
// (measured: 15.1 s per answer). 10 s sits 5 s clear of both.
const BUDGET_MS = 10_000;
const PROBES = 3;
const LISTEN_WAIT_MS = 60_000;

function log(msg) { console.log(`[health-latency-smoke] ${msg}`); }
function fail(code, msg) { console.error(`[health-latency-smoke] ${msg}`); process.exit(code); }

function dataIsMounted() {
  try { return fs.readFileSync("/proc/mounts", "utf8").split("\n").some((l) => l.split(" ")[1] === "/data"); }
  catch (e) { void e; return false; }
}
if (dataIsMounted() || process.env.RAILWAY_ENVIRONMENT) fail(2, "refusing to run: /data is a mounted volume (or RAILWAY_ENVIRONMENT is set)");

if (process.argv.includes("--build")) {
  const b = spawnSync("npm", ["run", "build"], { cwd: repoRoot, stdio: "inherit", env: process.env });
  if (b.status !== 0) fail(2, `build failed (exit ${b.status})`);
}
const bundle = path.join(repoRoot, "dist", "index.cjs");
if (!fs.existsSync(bundle) || !fs.existsSync(path.join(repoRoot, "dist", "public"))) fail(2, "dist/ is missing: run deploy_gate_smoke.mjs first, or pass --build");
const preload = path.join(repoRoot, "scripts", "health_latency_stall.cjs");

const port = await new Promise((resolve, reject) => {
  const srv = net.createServer();
  srv.listen(0, "127.0.0.1", () => { const p = srv.address().port; srv.close(() => resolve(p)); });
  srv.on("error", reject);
});
// the same environment deploy_gate_smoke.mjs boots with: production mode, no broker or billing keys, no daemon
const DROPPED_KEYS = ["ALPACA_KEY", "ALPACA_SECRET", "STRIPE_SECRET_KEY", "RESEND_KEY"];
// this boot's own operator token: the alpaca check read below is in the full answer only (healthAnswer.ts)
const DIAG = randomBytes(24).toString("hex");
const env = { ...process.env, NODE_ENV: "production", PORT: String(port), VOLTRADE_DAEMON_ENABLED: "false", DIAG_TOKEN: DIAG };
for (const k of DROPPED_KEYS) delete env[k];
log(`booting node dist/index.cjs on :${port} with the Alpaca account read made to hang`);
const child = spawn("node", ["--max-old-space-size=1024", "--require", preload, bundle], { cwd: repoRoot, env, detached: true, stdio: ["ignore", "pipe", "pipe"] });
let bootLog = "";
const keep = (c) => { bootLog += c.toString(); if (bootLog.length > 64_000) bootLog = bootLog.slice(-64_000); };
child.stdout.on("data", keep);
child.stderr.on("data", keep);
let exited = null;
child.on("exit", (code, signal) => { exited = { code, signal }; });
function shutdown() {
  try { process.kill(-child.pid, "SIGTERM"); } catch (e) { void e; }
  setTimeout(() => { try { process.kill(-child.pid, "SIGKILL"); } catch (e) { void e; } }, 3000).unref();
}
process.on("SIGINT", () => { shutdown(); process.exit(2); });
process.on("SIGTERM", () => { shutdown(); process.exit(2); });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const t0 = Date.now();
let listening = false;
while (Date.now() - t0 < LISTEN_WAIT_MS && !listening && !exited) {
  await sleep(250);
  listening = await new Promise((resolve) => {
    const c = net.connect(port, "127.0.0.1", () => { c.end(); resolve(true); });
    c.on("error", () => resolve(false));
  });
}
if (!listening) {
  shutdown();
  console.error(bootLog.slice(-3000));
  fail(2, exited ? `the process exited during boot (code ${exited.code}, signal ${exited.signal})` : `not listening after ${LISTEN_WAIT_MS / 1000} s`);
}

const results = [];
for (let i = 0; i < PROBES; i++) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 30_000);
  const s = Date.now();
  let r;
  try {
    const res = await fetch(`http://127.0.0.1:${port}/api/health`, { signal: ctrl.signal, headers: { "x-diag-token": DIAG } });
    const json = await res.json().catch(() => null);
    r = { ms: Date.now() - s, status: res.status, alpaca: json?.checks?.alpaca ?? null, overall: json?.status ?? null };
  } catch (e) {
    r = { ms: Date.now() - s, status: 0, alpaca: null, overall: null, err: String(e?.message || e) };
  } finally {
    clearTimeout(timer);
  }
  results.push(r);
  await sleep(500);
}
shutdown();

for (const [i, r] of results.entries()) log(`answer ${i + 1}: HTTP ${r.status} in ${r.ms} ms; alpaca check: ${JSON.stringify(r.alpaca)}`);
const late = results.filter((r) => r.status !== 200 || r.ms > BUDGET_MS);
if (late.length) {
  fail(1, `LATE: ${late.length} of ${PROBES} health answers were not HTTP 200 inside ${BUDGET_MS} ms with the broker silent. ` +
    `Railway's probe would have gone unanswered, the deploy would fail, and with the old container already stopped the site would be down (KNOWN BROKEN #67). ` +
    `Something in the /api/health handler waits on a non-serving check without server/healthGate.ts withHealthDeadline.`);
}
const proved = results.every((r) => r.alpaca && r.alpaca.status === "error" && /no answer within/.test(String(r.alpaca.detail || "")));
if (!proved) {
  fail(2, `the stall did not take: the payload does not say the account read was given up at the deadline (${JSON.stringify(results.map((r) => r.alpaca))}), so this run proved nothing. Did the Alpaca URL or the check's wording change?`);
}
if (results.some((r) => r.overall !== "degraded")) fail(1, `a silent broker must still read "degraded" in the payload; got ${JSON.stringify(results.map((r) => r.overall))}`);
log(`PASS: ${PROBES} of ${PROBES} answers were HTTP 200 inside ${BUDGET_MS} ms (slowest ${Math.max(...results.map((r) => r.ms))} ms) with the Alpaca account read hanging; the payload says so and reads "degraded"`);
process.exit(0);
