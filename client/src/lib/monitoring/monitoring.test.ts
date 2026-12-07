// Browser monitoring (lib/monitoring): started after the first paint, only
// when a key is configured, with the replay masked and error-only, and with
// nothing personal in what is sent. The SDK here is a recording stand-in: no
// browser, no network. The real SDK in a real browser is exercised by hand
// (see the PR), not in this suite.
// Run: npx tsx --test client/src/lib/monitoring/monitoring.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FALLBACK_DELAY_MS, IDLE_TIMEOUT_MS, afterFirstPaint, startConfiguredMonitoring } from "./index";
import { EMPTY_CLIENT_CONFIG, _resetClientConfig, fetchClientConfig, parseClientConfig, type ClientConfig } from "./clientConfig";
import { BROWSER_TRACES_SAMPLE_RATE, _resetSentryBrowser, pageName, sentryBrowserOptions, startSentryBrowser, type BrowserSdk } from "./sentryBrowser";

const here = path.dirname(fileURLToPath(import.meta.url));
const DSN = "https://0123456789abcdef0123456789abcdef@o1.ingest.sentry.example/1";
const CFG: ClientConfig = { sentry_dsn_web: DSN, posthog_key: null, posthog_host: null, release: "1.0.9999" };

/** A stand-in SDK that records what each integration and init were given. */
function fakeSdk() {
  const calls: Record<string, unknown> = {};
  const sentEnvelopes: unknown[] = [];
  const integration = (name: string) => (options?: unknown) => { calls[name] = options ?? null; return { name }; };
  const S: BrowserSdk = {
    init: (o) => { calls.init = o; },
    globalHandlersIntegration: integration("GlobalHandlers"),
    linkedErrorsIntegration: integration("LinkedErrors"),
    dedupeIntegration: integration("Dedupe"),
    httpContextIntegration: integration("HttpContext"),
    breadcrumbsIntegration: integration("Breadcrumbs"),
    browserTracingIntegration: integration("BrowserTracing"),
    replayIntegration: integration("Replay"),
    makeFetchTransport: () => ({ send: async (e) => { sentEnvelopes.push(e); return {}; }, flush: async () => true }),
  };
  return { S, calls, sentEnvelopes };
}

// ── after the first paint ────────────────────────────────────────────────────

test("nothing starts before the load event; then it waits for an idle moment, with a bound", () => {
  const listeners: Array<() => void> = [];
  const idle: Array<{ cb: () => void; timeout: number | undefined }> = [];
  const w = {
    document: { readyState: "loading" },
    addEventListener: (_t: "load", l: () => void) => { listeners.push(l); },
    requestIdleCallback: (cb: () => void, o?: { timeout: number }) => { idle.push({ cb, timeout: o?.timeout }); },
    setTimeout: () => { throw new Error("the fallback timer is not used where requestIdleCallback exists"); },
  };
  let ran = 0;
  afterFirstPaint(() => { ran += 1; }, w);
  assert.deepEqual([ran, listeners.length, idle.length], [0, 1, 0], "still loading: only a load listener exists");
  listeners[0]();
  assert.deepEqual([ran, idle.length, idle[0].timeout], [0, 1, IDLE_TIMEOUT_MS], "loaded: queued for idle, not run");
  idle[0].cb();
  assert.equal(ran, 1);
});

test("a page that has already loaded goes straight to idle; without requestIdleCallback a timer stands in", () => {
  const timers: number[] = [];
  let ran = 0;
  afterFirstPaint(() => { ran += 1; }, {
    document: { readyState: "complete" },
    addEventListener: () => { throw new Error("already loaded: no listener needed"); },
    setTimeout: (cb: () => void, ms: number) => { timers.push(ms); cb(); },
  });
  assert.deepEqual([ran, timers], [1, [FALLBACK_DELAY_MS]]);
});

// ── only when configured ─────────────────────────────────────────────────────

test("no DSN in the config: the Sentry code is never even imported", async () => {
  let loads = 0;
  for (const cfg of [EMPTY_CLIENT_CONFIG, { ...CFG, sentry_dsn_web: null }, parseClientConfig({}), parseClientConfig(null), parseClientConfig("{}")]) {
    const r = await startConfiguredMonitoring({ config: async () => cfg, loadSentry: async () => { loads += 1; throw new Error("must not load"); } });
    assert.deepEqual(r, { sentry: false });
  }
  assert.equal(loads, 0);
  _resetSentryBrowser();
  let sdkLoads = 0;
  assert.equal(await startSentryBrowser(EMPTY_CLIENT_CONFIG, { load: async () => { sdkLoads += 1; return fakeSdk().S; } }), false);
  assert.equal(sdkLoads, 0);
});

test("a DSN in the config: the Sentry code is imported and started, once", async () => {
  let loads = 0;
  const r = await startConfiguredMonitoring({ config: async () => CFG, loadSentry: async () => { loads += 1; return { startSentryBrowser: async () => true }; } });
  assert.deepEqual([r, loads], [{ sentry: true }, 1]);
  _resetSentryBrowser();
  const f = fakeSdk();
  let sdkLoads = 0;
  const load = async () => { sdkLoads += 1; return f.S; };
  assert.equal(await startSentryBrowser(CFG, { load, release: "1.0.1234", location: { pathname: "/app", hash: "#/data" } }), true);
  assert.equal(await startSentryBrowser(CFG, { load }), true);
  assert.equal(sdkLoads, 1, "a second start is the first one");
  _resetSentryBrowser();
});

test("monitoring can never break the page: a failed config, import or start is swallowed and said once", async () => {
  const warned: string[] = [];
  const realWarn = console.warn;
  console.warn = (...a: unknown[]) => { warned.push(a.map(String).join(" ")); };
  try {
    assert.deepEqual(await startConfiguredMonitoring({ config: async () => { throw new Error("config unreachable"); } }), { sentry: false });
    assert.deepEqual(await startConfiguredMonitoring({ config: async () => CFG, loadSentry: async () => { throw new Error("chunk failed to load"); } }), { sentry: false });
    _resetSentryBrowser();
    assert.equal(await startSentryBrowser(CFG, { load: async () => { throw new Error("blocked by an extension"); } }), false);
    _resetSentryBrowser();
  } finally {
    console.warn = realWarn;
  }
  assert.equal(warned.length, 3);
  assert.match(warned.join("\n"), /config unreachable[\s\S]*chunk failed to load[\s\S]*blocked by an extension/);
});

test("the config is fetched once per tab, without cookies, and any failure reads as nothing configured", async () => {
  _resetClientConfig();
  const calls: Array<{ url: string; credentials: string | undefined }> = [];
  const ok = async (url: string, init?: { credentials?: "omit" }) => { calls.push({ url, credentials: init?.credentials }); return { ok: true, json: async () => ({ sentry_dsn_web: DSN, release: "1.0.1", extra: "ignored", posthog_key: 5 }) }; };
  const a = await fetchClientConfig(ok);
  const b = await fetchClientConfig(ok);
  assert.deepEqual(a, { sentry_dsn_web: DSN, posthog_key: null, posthog_host: null, release: "1.0.1" });
  assert.equal(a, b);
  assert.deepEqual(calls, [{ url: "/api/client-config", credentials: "omit" }]);
  _resetClientConfig();
  assert.deepEqual(await fetchClientConfig(async () => ({ ok: false, json: async () => ({ sentry_dsn_web: DSN }) })), EMPTY_CLIENT_CONFIG, "a non-200 answer configures nothing");
  _resetClientConfig();
  assert.deepEqual(await fetchClientConfig(async () => { throw new Error("offline"); }), EMPTY_CLIENT_CONFIG);
  _resetClientConfig();
  // the visual harness answers "{}" for an API path it has no fixture for
  assert.deepEqual(await fetchClientConfig(async () => ({ ok: true, json: async () => ({}) })), EMPTY_CLIENT_CONFIG);
  _resetClientConfig();
});

// ── what the SDK is told ─────────────────────────────────────────────────────

test("replay: on errors only, every text and input masked, all media blocked, no request bodies", () => {
  const f = fakeSdk();
  const o = sentryBrowserOptions(f.S, DSN, "1.0.1234", { pathname: "/app", hash: "#/data" });
  assert.equal(o.replaysSessionSampleRate, 0, "no session is recorded for its own sake");
  assert.equal(o.replaysOnErrorSampleRate, 1);
  const replay = f.calls.Replay as Record<string, unknown>;
  assert.deepEqual([replay.maskAllText, replay.maskAllInputs, replay.blockAllMedia], [true, true, true]);
  assert.deepEqual(replay.networkDetailAllowUrls, []);
  assert.equal(replay.networkCaptureBodies, false);
  assert.equal(replay.useCompression, false, "sent as plain JSON so the transport can read and scrub it");
  // every replay entry that is not a DOM snapshot is scrubbed: the page address, navigations, network entries
  const before = replay.beforeAddRecordingEvent as (e: unknown) => unknown;
  const crumb = { type: 5, timestamp: 1, data: { tag: "performanceSpan", payload: { description: "https://app.example/api/x?find=N560QS&token=reset-token-zzz999", data: { email: "jane.doe@corp.example" } } } };
  const meta = { type: 4, timestamp: 1, data: { href: "https://app.example/app?token=reset-token-zzz999#/data?find=N560QS", width: 1440, height: 900 } };
  for (const e of [crumb, meta]) {
    const scrubbed = JSON.stringify(before(e));
    for (const secret of ["reset-token-zzz999", "jane.doe@corp.example", "N560QS"]) assert.ok(!scrubbed.includes(secret), `${secret} in a replay entry of type ${e.type}`);
  }
  assert.deepEqual((before(meta) as typeof meta).data, { href: "https://app.example/app#/data", width: 1440, height: 900 });
  // DOM snapshots are left to the recorder's masking (and are too large to walk)
  for (const snapshot of [{ type: 2, data: { node: { id: 1 } } }, { type: 3, data: { source: 0 } }]) assert.equal(before(snapshot), snapshot);
});

test("release, environment and sampling; nothing collected about the visitor", () => {
  const f = fakeSdk();
  const o = sentryBrowserOptions(f.S, DSN, "1.0.1234");
  assert.deepEqual([o.dsn, o.release, o.environment], [DSN, "1.0.1234", "production"]);
  assert.equal(BROWSER_TRACES_SAMPLE_RATE, 0.1);
  assert.equal(o.tracesSampleRate, 0.1);
  assert.deepEqual(o.tracePropagationTargets, [], "no trace header on any request");
  assert.deepEqual(o.dataCollection, {
    userInfo: false, cookies: false, httpBodies: [], urlQueryParams: false,
    httpHeaders: { request: { allow: ["User-Agent"] }, response: false },
  });
});

test("the SDK wraps nothing the map depends on: no fetch, XHR, timer, frame or listener instrumentation", () => {
  const f = fakeSdk();
  const o = sentryBrowserOptions(f.S, DSN, "1.0.1234");
  assert.equal(o.defaultIntegrations, false, "an explicit list only");
  assert.deepEqual((o.integrations as Array<{ name: string }>).map((i) => i.name),
    ["GlobalHandlers", "LinkedErrors", "Dedupe", "HttpContext", "Breadcrumbs", "BrowserTracing", "Replay"],
    "BrowserApiErrors (which wraps timers, requestAnimationFrame and listeners) is not in the list");
  assert.deepEqual(f.calls.Breadcrumbs, { console: true, dom: true, history: true, sentry: true, fetch: false, xhr: false });
  const tracing = f.calls.BrowserTracing as Record<string, unknown>;
  assert.deepEqual([tracing.traceFetch, tracing.traceXHR, tracing.enableLongTask, tracing.enableLongAnimationFrame, tracing.enableHTTPTimings], [false, false, false, false, false]);
  assert.deepEqual([tracing.instrumentPageLoad, tracing.instrumentNavigation], [true, true]);
  assert.ok((tracing.ignoreResourceSpans as string[]).includes("resource.img") && (tracing.ignoreResourceSpans as string[]).includes("resource.fetch"), "tile and feed requests are not spans");
  assert.deepEqual(f.calls.GlobalHandlers, { onerror: true, onunhandledrejection: true }, "errors arrive through the two global handlers");
});

test("a page-load span is named by the page and its route, never by a query", () => {
  assert.equal(pageName({ pathname: "/app", hash: "#/data" }), "/app#/data");
  assert.equal(pageName({ pathname: "/app", hash: "#/data/air-quality?site=jane.doe@corp.example&token=abc123" }), "/app#/data/air-quality");
  assert.equal(pageName({ pathname: "/pricing", hash: "" }), "/pricing");
  assert.equal(pageName({ pathname: "/app", hash: "#section-anchor" }), "/app", "an anchor that is not a route is dropped");
  const f = fakeSdk();
  const loc = { pathname: "/app", hash: "#/data" };
  sentryBrowserOptions(f.S, DSN, "1.0.1234", loc);
  const beforeStart = (f.calls.BrowserTracing as { beforeStartSpan: (o: Record<string, unknown>) => Record<string, unknown> }).beforeStartSpan;
  assert.deepEqual(beforeStart({ name: "/app", op: "pageload" }), { name: "/app#/data", op: "pageload" });
  loc.hash = "#/bot?ticker=SPY";
  assert.equal(beforeStart({ name: "/app", op: "navigation" }).name, "/app#/bot", "read at the time of the navigation");
});

// ── what leaves the browser ──────────────────────────────────────────────────

test("an event leaves with the page route and the User-Agent, and nothing personal", () => {
  const f = fakeSdk();
  const o = sentryBrowserOptions(f.S, DSN, "1.0.1234");
  const event = {
    event_id: "e1", level: "error",
    user: { id: "7", email: "jane.doe@corp.example", ip_address: "{{auto}}" },
    request: {
      url: "https://app.example/app?session_id=cs_test_secret123#/data?find=N560QS&token=reset-token-zzz999",
      headers: { "User-Agent": "Mozilla/5.0 (X11; Linux x86_64)", Referer: "https://app.example/login?email=jane.doe@corp.example", Cookie: "session=abc123sessiontoken" },
    },
    exception: { values: [{ type: "TypeError", value: "cannot read layer for jane.doe@corp.example" }] },
    breadcrumbs: [{ category: "navigation", data: { from: "/app#/data", to: "/app#/bot?key=sk_test_51Abcdefghijklmnop" } }],
  };
  const out = (o.beforeSend as (e: unknown) => Record<string, unknown>)(event);
  const text = JSON.stringify(out);
  for (const secret of ["jane.doe@corp.example", "cs_test_secret123", "reset-token-zzz999", "abc123sessiontoken", "sk_test_51Abcdefghijklmnop", "N560QS"]) {
    assert.ok(!text.includes(secret), `"${secret}" would have been sent`);
  }
  assert.equal("user" in out, false);
  assert.deepEqual(out.request, { url: "/app#/data", headers: { "User-Agent": "Mozilla/5.0 (X11; Linux x86_64)" } });
  assert.deepEqual((out.exception as { values: Array<{ value: string }> }).values[0].value, "cannot read layer for [email]");
  // spans, breadcrumbs and the envelope header go through the same scrubber
  assert.equal((o.beforeSendSpan as (s: unknown) => { name: string })({ name: "/app#/data for jane.doe@corp.example", attributes: {} }).name, "/app#/data for [email]");
  assert.ok(!JSON.stringify((o.beforeBreadcrumb as (c: unknown) => unknown)({ message: "clicked", data: { url: "/api/x?token=reset-token-zzz999" } })).includes("reset-token-zzz999"));
});

test("the envelope header's transaction name is scrubbed on the way out", async () => {
  const f = fakeSdk();
  const o = sentryBrowserOptions(f.S, DSN, "1.0.1234");
  const transport = (o.transport as (opts: unknown) => { send(e: unknown): Promise<unknown>; flush(): Promise<boolean> })({});
  await transport.send([{ sent_at: "t", trace: { trace_id: "abc", transaction: "/app#/data for jane.doe@corp.example" } }, [["item"]]]);
  await transport.send([{ sent_at: "t" }, [["item"]]]);
  await transport.send([{ sent_at: "t" }, [[{ type: "replay_event" }, { urls: ["https://app.example/app?find=N560QS#/data?token=abc123"] }]]]);
  // a recording the transport cannot read (compressed bytes) is withheld, with its summary: nothing is sent
  await transport.send([{ sent_at: "t" }, [[{ type: "replay_event" }, { urls: [] }], [{ type: "replay_recording", length: 3 }, new Uint8Array([1, 2, 3])]]]);
  assert.deepEqual(f.sentEnvelopes, [
    [{ sent_at: "t", trace: { trace_id: "abc", transaction: "/app#/data for [email]" } }, [["item"]]],
    [{ sent_at: "t" }, [["item"]]],
    [{ sent_at: "t" }, [[{ type: "replay_event" }, { urls: ["https://app.example/app#/data"] }]]],
  ]);
  assert.equal(await transport.flush(), true);
});

// ── where it lives in the bundle ─────────────────────────────────────────────

test("source: the SDK is imported lazily in one place, and the entry bundle holds only the scheduler", () => {
  const read = (rel: string): string => fs.readFileSync(path.join(here, rel), "utf8");
  const walk = (dir: string): string[] => fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) =>
    e.isDirectory() ? walk(path.join(dir, e.name)) : /\.(ts|tsx)$/.test(e.name) && !/\.test\.tsx?$/.test(e.name) ? [path.join(dir, e.name)] : []);
  const src = path.join(here, "..", "..");
  const staticImporters = walk(src).filter((f) => /^import (?!type\b)[^;]*from ["']@sentry\//m.test(fs.readFileSync(f, "utf8")));
  assert.deepEqual(staticImporters, [], "a static import would put the SDK in the entry bundle");
  const lazy = walk(src).filter((f) => /import\(["']@sentry\//.test(fs.readFileSync(f, "utf8"))).map((f) => path.relative(src, f));
  assert.deepEqual(lazy, [path.join("lib", "monitoring", "sentryBrowser.ts")]);
  const index = read("index.ts");
  assert.ok(/import\("\.\/sentryBrowser"\)/.test(index) && !/^import [^;]*from "\.\/sentryBrowser"/m.test(index), "index.ts reaches sentryBrowser.ts only through a dynamic import");
  const main = read(path.join("..", "..", "main.tsx"));
  assert.ok(main.indexOf("startMonitoring();") > main.indexOf(".render(<App />)"), "started after the app is handed to React, never before");
  // no committed DSN anywhere in the client
  assert.deepEqual(walk(src).filter((f) => /https:\/\/[a-f0-9]{16,}@[a-z0-9.-]*sentry\.io/i.test(fs.readFileSync(f, "utf8"))), []);
});
