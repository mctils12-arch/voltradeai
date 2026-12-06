// Sentry on the server, WITHOUT SENTRY_DSN_SERVER: a no-op. Nothing is loaded,
// nothing is installed, nothing is sent. This file never sets the variable, so
// the SDK must never be imported in this process (the tests that run it live in
// sentryServer.test.ts, a separate process).
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  TRACES_SAMPLE_RATE_DEFAULT, _resetSentryServer, reportRequestError, sentryRequestSpans, sentryServerConfig, _sentryServerState, startSentryServer,
  type SentrySdk,
} from "./sentryServer";
import { installCrashHandlers, _resetCrashStats, crashStats, type ProcessLike } from "./crashVisibility";
import pkg from "../package.json";

const here = path.dirname(fileURLToPath(import.meta.url));
const OFF_ENVS: Array<Record<string, string | undefined>> = [{}, { SENTRY_DSN_SERVER: "" }, { SENTRY_DSN_SERVER: "   " }, { SENTRY_TRACES_SAMPLE_RATE: "1" }];

test("without the variable the SDK is never loaded and nothing is started", async () => {
  _resetSentryServer();
  let loads = 0;
  const load = async (): Promise<SentrySdk> => { loads += 1; throw new Error("the SDK must not be loaded when Sentry is off"); };
  const timersBefore = process.getActiveResourcesInfo().length;
  const listenersBefore = [process.listenerCount("uncaughtException"), process.listenerCount("unhandledRejection")];
  const warn = console.warn, error = console.error;
  for (const env of OFF_ENVS) {
    assert.equal(await startSentryServer({ env, load }), false);
    assert.deepEqual(_sentryServerState(env), { enabled: false, running: false, release: pkg.version, traces_sample_rate: sentryServerConfig(env).tracesSampleRate, logs_dropped_by_cap: 0 });
  }
  assert.equal(loads, 0, "no import of the SDK");
  assert.equal(process.getActiveResourcesInfo().length, timersBefore, "no timer, socket or handle was created");
  assert.deepEqual([process.listenerCount("uncaughtException"), process.listenerCount("unhandledRejection")], listenersBefore, "no process handler was added");
  assert.ok(console.warn === warn && console.error === error, "console is not wrapped");
});

test("off: the request middleware passes every request straight through and the error hook does nothing", () => {
  _resetSentryServer();
  const mw = sentryRequestSpans();
  let nexts = 0;
  const res = { statusCode: 200, once: (): never => { throw new Error("off: a response listener must not be attached"); } };
  for (const p of ["/api/data/layers", "/api/health", "/api/bot/status", "/", "/assets/app.js"]) {
    mw({ method: "GET", path: p }, res, () => { nexts += 1; });
  }
  assert.equal(nexts, 5);
  assert.doesNotThrow(() => reportRequestError(new Error("x"), { method: "GET", path: "/api/x" }, 500));
});

test("off: the crash handlers behave exactly as before (audit, keep running or exit), with no reporter", () => {
  _resetSentryServer();
  _resetCrashStats();
  const listeners: Record<string, (...a: unknown[]) => void> = {};
  const proc = { on: (event: string, l: (...a: unknown[]) => void) => { listeners[event] = l; } } as unknown as ProcessLike;
  const audits: string[] = [];
  const scheduled: number[] = [];
  installCrashHandlers(proc, { audit: (a) => audits.push(a), exit: () => undefined, schedule: (_fn, ms) => { scheduled.push(ms); } });
  listeners.unhandledRejection(new Error("r"), Promise.resolve());
  listeners.uncaughtException(new Error("e"), "uncaughtException");
  assert.deepEqual(audits, ["FATAL-REJECTION", "FATAL-EXCEPTION"]);
  assert.deepEqual(scheduled, [250]);
  assert.equal(crashStats().handlerFaults, 0);
});

test("a start that fails (unreadable SDK) leaves the server running without Sentry and says so once", async () => {
  _resetSentryServer();
  const errors: string[] = [];
  const realError = console.error;
  console.error = (...a: unknown[]) => { errors.push(a.map(String).join(" ")); };
  try {
    const ok = await startSentryServer({ env: { SENTRY_DSN_SERVER: "https://public@o1.ingest.sentry.example/1" }, load: async () => { throw new Error("module not found for ops@corp.example"); } });
    assert.equal(ok, false);
  } finally {
    console.error = realError;
  }
  assert.equal(errors.length, 1);
  assert.match(errors[0], /could not start; the server runs without it: module not found for \[email\]/);
  assert.equal(_sentryServerState({ SENTRY_DSN_SERVER: "https://public@o1.ingest.sentry.example/1" }).running, false);
  _resetSentryServer();
});

test("what the SDK is told: collect nothing about the request or its sender, patch nothing, propagate nothing", async () => {
  _resetSentryServer();
  let options: Record<string, unknown> = {};
  const span = { updateName: () => undefined, setAttribute: () => undefined, setStatus: () => undefined, end: () => undefined };
  const fake: SentrySdk = {
    init: (o) => { options = o; },
    captureException: () => "id",
    startInactiveSpan: () => span,
    flush: async () => true,
    consoleLoggingIntegration: (o) => ({ name: "ConsoleLogs", levels: o?.levels }),
    dedupeIntegration: () => ({ name: "Dedupe" }),
    linkedErrorsIntegration: () => ({ name: "LinkedErrors" }),
    makeNodeTransport: () => ({ send: async () => ({}), flush: async () => true }),
  };
  const realLog = console.log;
  console.log = () => undefined;
  try {
    assert.equal(await startSentryServer({ env: { SENTRY_DSN_SERVER: "https://public@o1.ingest.sentry.example/1" }, load: async () => fake }), true);
  } finally {
    console.log = realLog;
  }
  assert.equal(options.defaultIntegrations, false, "no automatic instrumentation: nothing patches http, fetch or Express");
  assert.deepEqual(options.integrations, [{ name: "Dedupe" }, { name: "LinkedErrors" }, { name: "ConsoleLogs", levels: ["warn", "error"] }]);
  assert.equal(options.enableRuntimeChannelInjection, false, "no module hooks");
  assert.equal(options.enableOpenTelemetrySetup, false);
  assert.deepEqual(options.tracePropagationTargets, [], "no trace header on any outgoing request");
  assert.deepEqual(options.dataCollection, {
    userInfo: false, cookies: false, httpHeaders: false, httpBodies: [], urlQueryParams: false,
    stackFrameVariables: false, databaseQueryData: false, queues: false,
  });
  assert.equal(options.includeLocalVariables, false);
  assert.equal(options.release, pkg.version);
  assert.equal(options.environment, "production");
  assert.equal(options.tracesSampleRate, 0.1);
  for (const hook of ["beforeSend", "beforeSendTransaction", "beforeSendSpan", "beforeSendLog", "beforeBreadcrumb", "transport"]) {
    assert.equal(typeof options[hook], "function", `${hook} is set`);
  }
  _resetSentryServer();
});

test("configuration: release is the package.json version; the trace rate is low, bounded and configurable", () => {
  const cfg = sentryServerConfig({ SENTRY_DSN_SERVER: " https://public@o1.ingest.sentry.example/1 " });
  assert.equal(cfg.dsn, "https://public@o1.ingest.sentry.example/1");
  assert.equal(cfg.release, pkg.version);
  assert.equal(cfg.environment, "production");
  assert.equal(TRACES_SAMPLE_RATE_DEFAULT, 0.1);
  assert.equal(cfg.tracesSampleRate, 0.1);
  const rate = (v: string | undefined): number => sentryServerConfig({ SENTRY_TRACES_SAMPLE_RATE: v }).tracesSampleRate;
  assert.equal(rate("0.25"), 0.25);
  assert.equal(rate("0"), 0, "0 turns tracing off");
  assert.equal(rate("1"), 1);
  for (const bad of ["2", "-0.1", "abc", "", undefined, "NaN", "Infinity"]) assert.equal(rate(bad), 0.1, `"${bad}" falls back to the default`);
});

test("the status never carries the DSN", () => {
  const dsn = "https://publickey123@o1.ingest.sentry.example/1";
  assert.ok(!JSON.stringify(_sentryServerState({ SENTRY_DSN_SERVER: dsn })).includes("publickey123"));
});

test("source: the SDK is only ever imported lazily, and the frozen and trading files are untouched", () => {
  const offenders: string[] = [];
  for (const f of fs.readdirSync(here)) {
    if (!f.endsWith(".ts") || f.endsWith(".test.ts")) continue;
    const src = fs.readFileSync(path.join(here, f), "utf8");
    if (/^import (?!type\b)[^;]*from "@sentry\//m.test(src) || /require\("@sentry\//.test(src)) offenders.push(f);
  }
  assert.deepEqual(offenders, [], "a static import would load the SDK at boot for everyone");
  const sentry = fs.readFileSync(path.join(here, "sentryServer.ts"), "utf8");
  assert.equal([...sentry.matchAll(/import\("@sentry\/node"\)/g)].length, 1, "one lazy import, inside the loader");
  for (const f of ["auth.ts", "billing.ts", "bot.ts", "routes.ts"]) {
    assert.ok(!/@sentry\/|sentryServer|sentryScrub/.test(fs.readFileSync(path.join(here, f), "utf8")), `${f} must not reference Sentry`);
  }
  // no committed DSN anywhere in the server
  for (const f of fs.readdirSync(here)) {
    if (!f.endsWith(".ts") || f.endsWith(".test.ts")) continue;
    assert.ok(!/https:\/\/[a-f0-9]{16,}@[a-z0-9.-]*sentry\.io/i.test(fs.readFileSync(path.join(here, f), "utf8")), `${f} holds something shaped like a DSN`);
  }
});

test("in the shipped form (one minified CJS bundle, SDK external) the SDK is absent without the variable and loads with it", async () => {
  // the same esbuild settings script/build.ts uses for the server bundle, applied to this module alone
  const { build } = await import("esbuild");
  const { execFileSync } = await import("node:child_process");
  const outDir = path.join(here, "..", "node_modules", ".cache");
  fs.mkdirSync(outDir, { recursive: true });
  const outfile = path.join(outDir, `vt-sentry-server-${process.pid}.cjs`);
  await build({ entryPoints: [path.join(here, "sentryServer.ts")], bundle: true, platform: "node", format: "cjs", minify: true, external: ["@sentry/node"], outfile, logLevel: "silent" });
  try {
    const bundled = fs.readFileSync(outfile, "utf8");
    assert.ok(!bundled.includes("sentry.javascript"), "the SDK's own code is not in the bundle: it stays an external, loaded on demand");
    // `globalThis.__SENTRY__` is the SDK's carrier object: it exists once the SDK has been loaded and initialised
    const probe = `
      const m = require(${JSON.stringify(outfile)});
      (async () => {
        const off = await m.startSentryServer({ env: {} });
        const carrierWhenOff = typeof globalThis.__SENTRY__;
        const on = await m.startSentryServer({ env: { SENTRY_DSN_SERVER: "http://publickey@127.0.0.1:9/1" } });
        process.stdout.write("RESULT " + JSON.stringify({ off, carrierWhenOff, on, carrierWhenOn: typeof globalThis.__SENTRY__, running: m._sentryServerState({ SENTRY_DSN_SERVER: "x" }).running }) + "\\n");
        process.exit(0);
      })();`;
    const out = execFileSync(process.execPath, ["-e", probe], { encoding: "utf8", timeout: 60_000 });
    const line = out.split("\n").find((l) => l.startsWith("RESULT "));
    assert.ok(line, out);
    assert.deepEqual(JSON.parse(line.slice(7)), { off: false, carrierWhenOff: "undefined", on: true, carrierWhenOn: "object", running: true });
    assert.match(out, /\[sentry\] server reporting on: release \d+\.\d+\.\d+, environment production, traces 0\.1/);
  } finally {
    fs.rmSync(outfile, { force: true });
  }
});

test("wiring in index.ts: spans are mounted before the routes, 5xx errors are reported, and the SDK starts only after the port is open", () => {
  const index = fs.readFileSync(path.join(here, "index.ts"), "utf8");
  const at = (s: string): number => { const i = index.indexOf(s); assert.ok(i > -1, `${s} missing from index.ts`); return i; };
  assert.ok(at("app.use(sentryRequestSpans());") < at("registerBillingRoutes(app);"));
  assert.ok(at("app.use(sentryRequestSpans());") < at("await registerRoutes("));
  assert.ok(at("reportRequestError(err, req, status);") > at("await registerRoutes("));
  assert.ok(at("void startSentryServer();") > at('markBootStage("listening");'), "after the server is listening, so the deploy gate's first /api/health is never delayed");
  assert.ok(!/await startSentryServer\(/.test(index), "boot never waits for it");
});
