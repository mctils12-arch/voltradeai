// Sentry on the server, WITH a DSN: the real SDK, started once for this file,
// with a transport that records what would be sent instead of sending it. No
// network: the DSN is a synthetic address on a reserved domain, and the only
// sockets opened are to servers this file starts on 127.0.0.1.
//
// What is held here: the release and environment, errors arriving through the
// crash handlers and Express's error handler, one span per traced request named
// by its route, warning/error logs with a cap, the scrubber applied to
// everything that leaves, and that outgoing requests are not touched.
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import type { AddressInfo } from "node:net";
import express from "express";
import * as Sentry from "@sentry/node";
import {
  LOGS_PER_MINUTE_MAX, reportRequestError, sentryRequestSpans, _sentryServerState, startSentryServer, tracedPath, routeName,
} from "./sentryServer";
import { installCrashHandlers, crashStats, setCrashReporter, _resetCrashStats, EXIT_GRACE_MS, type ProcessLike } from "./crashVisibility";
import pkg from "../package.json";

const ENV = { SENTRY_DSN_SERVER: "https://publickey@o1.ingest.sentry.example/1", SENTRY_TRACES_SAMPLE_RATE: "1" };
const SECRETS = ["jane.doe@corp.example", "eyJhbGciOiJIUzI1NiJ9.payload.sig", "sk_test_51Abcdefghijklmnop", "reset-token-zzz999", "abc123sessiontoken", "hunter2-password", "diagtoken-0123456789abcdef"];

interface Item { type: string; payload: Record<string, unknown> }
const sent: string[] = [];
let clock = 1_800_000_000_000;
let handlersBefore: number[] = [];

/** Every item in every envelope recorded so far. */
function items(): Item[] {
  const out: Item[] = [];
  for (const body of sent) {
    const lines = body.split("\n").filter((l) => l.length > 0);
    for (let i = 1; i + 1 < lines.length; i += 2) {
      const header = JSON.parse(lines[i]) as { type?: string };
      out.push({ type: String(header.type), payload: JSON.parse(lines[i + 1]) as Record<string, unknown> });
    }
  }
  return out;
}
const ofType = (t: string): Array<Record<string, unknown>> => items().filter((i) => i.type === t).map((i) => i.payload);
const errorValues = (): string[] => ofType("event").flatMap((e) => ((e.exception as { values?: Array<{ value: string }> } | undefined)?.values ?? []).map((v) => v.value));
const logBodies = (): string[] => ofType("log").flatMap((p) => (p.items as Array<{ body: string }>).map((l) => l.body));
const spanNames = (): string[] => ofType("span").flatMap((p) => (p.items as Array<{ name: string }>).map((s) => s.name));
async function flushed(): Promise<void> { assert.equal(await Sentry.flush(3000), true); }

before(async () => {
  handlersBefore = [process.listenerCount("uncaughtException"), process.listenerCount("unhandledRejection")];
  const transport = (opts: Parameters<typeof Sentry.createTransport>[0]) => Sentry.createTransport(opts, async (req) => {
    sent.push(typeof req.body === "string" ? req.body : Buffer.from(req.body).toString("utf8"));
    return { statusCode: 200 };
  });
  assert.equal(await startSentryServer({ env: ENV, transport, now: () => clock }), true);
});

after(async () => {
  setCrashReporter(null);
  await Sentry.close(2000);
});

test("started: release is the package.json version, environment is production, and the status says so without the DSN", async () => {
  assert.deepEqual(_sentryServerState(ENV), { enabled: true, running: true, release: pkg.version, traces_sample_rate: 1, logs_dropped_by_cap: 0 });
  assert.equal(await startSentryServer({ env: ENV }), true, "a second start is the first one, not a second init");
  Sentry.captureException(new Error("release probe"));
  await flushed();
  const ev = ofType("event").find((e) => errorValues().includes("release probe") && (e.exception as { values: Array<{ value: string }> }).values[0].value === "release probe");
  assert.ok(ev);
  assert.equal(ev.release, pkg.version);
  assert.equal(ev.environment, "production");
  assert.equal("user" in ev, false);
  assert.equal("request" in ev, false, "no request data is attached to an error");
});

test("starting installed no process handler of its own: crashVisibility's stay the only ones", () => {
  assert.deepEqual([process.listenerCount("uncaughtException"), process.listenerCount("unhandledRejection")], handlersBefore);
});

test("crash handlers: a rejection and an exception are reported after the audit line; the process lives or exits exactly as before", async () => {
  _resetCrashStats();
  const listeners: Record<string, (...a: unknown[]) => void> = {};
  const proc = { on: (event: string, l: (...a: unknown[]) => void) => { listeners[event] = l; } } as unknown as ProcessLike;
  const audits: string[] = [];
  const scheduled: number[] = [];
  let exits = 0;
  installCrashHandlers(proc, { audit: (a) => audits.push(a), exit: () => { exits += 1; }, schedule: (_fn, ms) => { scheduled.push(ms); } });

  listeners.unhandledRejection(new Error("poller rejected for jane.doe@corp.example"), Promise.resolve());
  assert.deepEqual([audits, scheduled, exits], [["FATAL-REJECTION"], [], 0], "audited, kept alive");
  listeners.uncaughtException(new Error("fatal in tick: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig"), "uncaughtException");
  assert.deepEqual([audits, scheduled], [["FATAL-REJECTION", "FATAL-EXCEPTION"], [EXIT_GRACE_MS]], "audited, exit scheduled after the same grace");

  await flushed();
  const fatal = ofType("event").filter((e) => (e.tags as { fatal?: string } | undefined)?.fatal);
  assert.deepEqual(fatal.map((e) => (e.tags as { fatal: string }).fatal).sort(), ["exception", "rejection"]);
  assert.ok(errorValues().includes("poller rejected for [email]"));
  assert.ok(errorValues().includes("fatal in tick: Bearer [redacted]"));
});

test("a reporter that throws is counted and changes nothing else", () => {
  _resetCrashStats();
  const listeners: Record<string, (...a: unknown[]) => void> = {};
  const proc = { on: (event: string, l: (...a: unknown[]) => void) => { listeners[event] = l; } } as unknown as ProcessLike;
  const audits: string[] = [];
  const scheduled: number[] = [];
  installCrashHandlers(proc, { audit: (a) => audits.push(a), exit: () => undefined, schedule: (_fn, ms) => { scheduled.push(ms); } });
  const real = Sentry.captureException;
  setCrashReporter(() => { throw new Error("reporter broke"); });
  listeners.unhandledRejection(new Error("r"), Promise.resolve());
  listeners.uncaughtException(new Error("e"), "uncaughtException");
  assert.deepEqual(audits, ["FATAL-REJECTION", "FATAL-EXCEPTION"]);
  assert.deepEqual(scheduled, [EXIT_GRACE_MS]);
  assert.equal(crashStats().handlerFaults, 2);
  assert.equal(Sentry.captureException, real);
});

test("express: one span per traced request, named by its route and never by its URL; 5xx reported, 4xx not", async () => {
  const app = express();
  app.use(sentryRequestSpans());
  app.get("/api/data/thing/:id", (_req, res) => { res.json({ ok: true }); });
  app.get("/api/health", (_req, res) => { res.json({ ok: true }); });
  app.get("/api/bot/status", (_req, res) => { res.json({ ok: true }); });
  app.post("/api/auth/login", (_req, res) => { res.json({ ok: true }); });
  app.get("/api/billing/status", (_req, res) => { res.json({ ok: true }); });
  app.get("/api/data/broken", () => { throw new Error("handler failed for jane.doe@corp.example"); });
  app.get("/api/data/refused", () => { throw Object.assign(new Error("bad request marker"), { status: 400 }); });
  app.use((err: Error & { status?: number }, req: express.Request, res: express.Response, _next: express.NextFunction) => {
    const status = err.status || 500;
    reportRequestError(err, req, status);
    res.status(status).json({ message: "x" });
  });
  const server = app.listen(0, "127.0.0.1");
  await new Promise<void>((r) => server.once("listening", () => r()));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  const headers = { Cookie: "session=abc123sessiontoken", Authorization: "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig", "x-diag-token": "diagtoken-0123456789abcdef" };
  await fetch(`${base}/api/data/thing/N560QS-jane.doe@corp.example?token=reset-token-zzz999`, { headers });
  await fetch(`${base}/api/health`, { headers });
  await fetch(`${base}/api/bot/status`, { headers });
  await fetch(`${base}/api/auth/login`, { method: "POST", headers, body: JSON.stringify({ password: "hunter2-password" }) });
  await fetch(`${base}/api/billing/status`, { headers });
  await fetch(`${base}/api/data/broken?token=reset-token-zzz999`, { headers });
  await fetch(`${base}/api/data/refused`, { headers });
  await fetch(`${base}/api/data/nothing-here`, { headers });
  await new Promise<void>((r) => server.close(() => r()));
  await flushed();

  assert.deepEqual(spanNames().filter((n) => n.includes("/api/")).sort(), ["GET /api/data/broken", "GET /api/data/refused", "GET /api/data/thing/:id"],
    "health, bot, auth and billing are never traced; a traced request is named by its route pattern");
  assert.ok(spanNames().includes("GET (no route)"), "a request no route matched is named by a fixed word, not its URL");
  const span = (ofType("span").flatMap((p) => p.items as Array<{ name: string; status: string; attributes: Record<string, { value: unknown }> }>)).find((s) => s.name === "GET /api/data/thing/:id");
  assert.ok(span);
  assert.equal(span.attributes["http.response.status_code"].value, 200);
  assert.equal(span.attributes["http.route"].value, "/api/data/thing/:id");
  const broken = (ofType("span").flatMap((p) => p.items as Array<{ name: string; status: string }>)).find((s) => s.name === "GET /api/data/broken");
  assert.equal(broken?.status, "error");

  assert.ok(errorValues().includes("handler failed for [email]"), "the 5xx was reported, scrubbed");
  assert.ok(!errorValues().some((v) => v.includes("bad request marker")), "a 4xx is the caller's and is not reported");
  const reported = ofType("event").find((e) => (e.tags as { route?: string } | undefined)?.route === "GET /api/data/broken");
  assert.deepEqual(reported?.tags, { route: "GET /api/data/broken", status: "500" });
});

test("a span is scrubbed on its way out, whoever created it", async () => {
  Sentry.startInactiveSpan({
    name: "nightly job for jane.doe@corp.example", forceTransaction: true,
    attributes: { "url.query": "token=reset-token-zzz999&plan=annual", "http.request.header.cookie": "session=abc123sessiontoken", rows: 12 },
  }).end();
  await flushed();
  const span = (ofType("span").flatMap((p) => p.items as Array<{ name: string; attributes: Record<string, { value: unknown }> }>)).find((s) => s.name.startsWith("nightly job"));
  assert.ok(span, "the span was sent");
  assert.equal(span.name, "nightly job for [email]");
  assert.equal(span.attributes["url.query"].value, "token=[redacted]&plan=annual");
  assert.equal(span.attributes["http.request.header.cookie"].value, "[redacted]");
  assert.equal(span.attributes.rows.value, 12);
});

test("path rules for tracing", () => {
  for (const p of ["/api/data/layers", "/api/v1/data/x", "/api/admin/site-report"]) assert.equal(tracedPath(p), true, p);
  for (const p of ["/api/health", "/api/bot/orders", "/api/auth/login", "/api/billing/checkout", "/api/system/x", "/", "/assets/app.js", "/data"]) assert.equal(tracedPath(p), false, p);
  assert.equal(routeName({ method: "GET", path: "/api/x/1", baseUrl: "", route: { path: "/api/x/:id" } }), "GET /api/x/:id");
  assert.equal(routeName({ method: "GET", path: "/api/x/secret-in-url" }), "GET (no route)");
});

test("logs: console.warn and console.error are forwarded, scrubbed; console.log is not", async () => {
  console.error("reset mail to jane.doe@corp.example failed with key sk_test_51Abcdefghijklmnop");
  console.warn("slow archive read marker-warn-1");
  console.log("ordinary line marker-plain-1");
  await flushed();
  const bodies = logBodies();
  assert.ok(bodies.includes("reset mail to [email] failed with key [redacted]"));
  assert.ok(bodies.includes("slow archive read marker-warn-1"));
  assert.ok(!bodies.some((b) => b.includes("marker-plain-1")), "console.log volume stays on the server");
});

test("logs are capped per minute; what the cap drops is counted", async () => {
  clock += 61_000; // a fresh minute
  const before = logBodies().filter((b) => b.startsWith("flood ")).length;
  const realWarn = console.warn;
  for (let i = 0; i < LOGS_PER_MINUTE_MAX + 40; i++) console.warn(`flood ${i}`);
  assert.equal(console.warn, realWarn);
  await flushed();
  assert.equal(logBodies().filter((b) => b.startsWith("flood ")).length - before, LOGS_PER_MINUTE_MAX);
  assert.equal(_sentryServerState(ENV).logs_dropped_by_cap, 40);
  clock += 61_000; // the next minute forwards again, and says once what the last one dropped
  // the SDK runs its callbacks with the original console, so the notice is read off stdout itself
  const said: string[] = [];
  const realWrite = process.stdout.write.bind(process.stdout);
  process.stdout.write = ((chunk: string | Uint8Array, ...rest: unknown[]) => {
    said.push(String(chunk));
    return (realWrite as (...a: unknown[]) => boolean)(chunk, ...rest);
  }) as typeof process.stdout.write;
  try {
    console.warn("flood after the window");
    await flushed();
  } finally {
    process.stdout.write = realWrite;
  }
  assert.ok(logBodies().includes("flood after the window"));
  const notices = said.join("").split("\n").filter((l) => l.includes("[sentry] log cap:"));
  assert.deepEqual(notices, [`[sentry] log cap: 40 warning/error line(s) were not forwarded in the last minute (cap ${LOGS_PER_MINUTE_MAX})`]);
  assert.ok(!logBodies().some((x) => x.includes("log cap:")), "the notice itself is not forwarded");
});

test("outgoing requests are not touched: no trace header is added to fetch or http (the order path stays as it is)", async () => {
  const seen: http.IncomingHttpHeaders[] = [];
  const upstream = http.createServer((req, res) => { seen.push(req.headers); res.end("ok"); }).listen(0, "127.0.0.1");
  await new Promise<void>((r) => upstream.once("listening", () => r()));
  const port = (upstream.address() as AddressInfo).port;
  await fetch(`http://127.0.0.1:${port}/v2/orders`, { method: "POST", body: "{}" });
  await new Promise<void>((r) => { http.get(`http://127.0.0.1:${port}/v2/orders`, (res) => { res.resume(); res.on("end", () => r()); }); });
  await new Promise<void>((r) => upstream.close(() => r()));
  assert.equal(seen.length, 2);
  for (const h of seen) {
    assert.equal(h["sentry-trace"], undefined);
    assert.equal(h.baggage, undefined);
    assert.equal(h.traceparent, undefined);
  }
});

test("nothing that left this process carried a secret, a cookie, a token, a body or an e-mail", async () => {
  await flushed();
  const all = sent.join("\n");
  assert.ok(all.length > 1000, "something was sent");
  for (const s of SECRETS) assert.ok(!all.includes(s), `"${s}" was sent`);
  assert.ok(!/"cookies?"\s*:/i.test(all) && !/"authorization"\s*:/i.test(all) && !/x-diag-token/i.test(all), "no cookie, authorization or diag-token field");
  assert.ok(all.includes("[email]") && all.includes("[redacted]"), "the scrubber ran on what was sent");
  for (const e of ofType("event")) {
    assert.equal("user" in e, false);
    assert.equal("request" in e, false);
  }
  // the DSN's key rides only in the transport's URL and envelope header, never in an event, span or log
  for (const i of items()) assert.ok(!JSON.stringify(i.payload).includes("publickey"));
});
