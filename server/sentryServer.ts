/**
 * sentryServer.ts — server errors, request traces and warning/error logs go to
 * Sentry (project gridvision-server) when, and only when, SENTRY_DSN_SERVER is
 * set (owner directive 2026-12-06: "Wire errors + tracing (... logs on the
 * server). Release = package.json version.").
 *
 * WITHOUT THE VARIABLE THIS IS A NO-OP. The SDK is not imported (it is loaded
 * with a dynamic import, never a static one), no timer is created, no handler
 * is installed and nothing is sent. The request middleware is one boolean
 * test. server/sentryServer.test.ts holds each of those.
 *
 * WITH IT:
 *   - release = the package.json version; environment = "production";
 *   - ERRORS: what the process-wide handlers already catch
 *     (server/crashVisibility.ts: unhandled rejections and uncaught
 *     exceptions) and what Express's error handler answers 5xx for. Nothing
 *     else is wrapped: no route, no bot code, no order path is touched;
 *   - TRACES: one span per sampled /api request, named by its route pattern
 *     ("GET /api/data/aircraft/track/:hex"), never by its URL. The rate is
 *     SENTRY_TRACES_SAMPLE_RATE, default 0.1 (see TRACES_SAMPLE_RATE_DEFAULT);
 *   - LOGS: console.warn and console.error lines, capped per minute.
 *
 * WHAT IS DELIBERATELY OFF:
 *   - every default integration. The SDK's automatic instrumentation patches
 *     http, fetch and Express, and adds trace headers to OUTGOING requests;
 *     here that would touch how orders reach the broker, which is a frozen
 *     path. With `defaultIntegrations: false`, no module hooks and no trace
 *     propagation targets, this module observes and never rewrites a request;
 *   - the SDK's own uncaughtException / unhandledRejection handlers:
 *     crashVisibility.ts decides whether the process lives, and reports to
 *     this module through its reporter hook;
 *   - all request data: no cookies, headers, bodies, query strings or user
 *     (`dataCollection`, all false), and sentryScrub.ts runs on every error,
 *     span and log before it is sent.
 *
 * AN UNCAUGHT EXCEPTION HAS 250 ms. crashVisibility.ts exits the process that
 * long after recording it (so Railway restarts a clean one); the report is
 * flushed inside that window and may not make it. The audit log remains the
 * durable record of why a process died.
 *
 * STACK TRACES ARE MINIFIED. The server ships as one minified bundle and no
 * source map is uploaded (that needs a build step in the frozen Dockerfile).
 */
import { version as pkgVersion } from "../package.json";
import { setCrashReporter, EXIT_GRACE_MS } from "./crashVisibility";
import { scrubEvent, scrubLog, scrubSpan, scrubString } from "./sentryScrub";

type Env = Record<string, string | undefined>;

/**
 * One request in ten. WHY: Railway counted 26,510 requests to this service in
 * the 7 days to 2026-12-06 (about 3,800 a day, one six-hour stretch at 9,000),
 * so 0.1 is roughly 2,650 spans a week: enough to see a slow route, a small
 * fraction of any Sentry plan. Health checks and non-API paths are never
 * traced. Raise or lower it with SENTRY_TRACES_SAMPLE_RATE (0 to 1; 0 turns
 * tracing off).
 */
export const TRACES_SAMPLE_RATE_DEFAULT = 0.1;
/** console.warn / console.error lines forwarded per minute, at most. A loop
 *  that logs an error on every tick must not become a bill. */
export const LOGS_PER_MINUTE_MAX = 120;
export const ENVIRONMENT = "production";

export interface SentryServerConfig {
  dsn: string | null;
  tracesSampleRate: number;
  release: string;
  environment: string;
}

export function sentryServerConfig(env: Env = process.env): SentryServerConfig {
  const dsn = String(env.SENTRY_DSN_SERVER || "").trim();
  const raw = String(env.SENTRY_TRACES_SAMPLE_RATE ?? "").trim();
  const rate = raw === "" ? NaN : Number(raw);
  return {
    dsn: dsn || null,
    tracesSampleRate: Number.isFinite(rate) && rate >= 0 && rate <= 1 ? rate : TRACES_SAMPLE_RATE_DEFAULT,
    release: pkgVersion,
    environment: ENVIRONMENT,
  };
}

// ── the slice of the SDK this module uses ────────────────────────────────────

interface SpanHandle {
  updateName(name: string): unknown;
  setAttribute(key: string, value: string | number | boolean): unknown;
  setStatus(status: { code: number; message?: string }): unknown;
  end(): void;
}

/** Structural type of the parts of `@sentry/node` used here; the real module
 *  is assigned to it, so a renamed export fails the type check. */
export interface SentrySdk {
  init(options: Record<string, unknown>): unknown;
  captureException(error: unknown, hint?: { tags?: Record<string, string> }): string;
  startInactiveSpan(options: { name: string; op?: string; forceTransaction?: boolean; attributes?: Record<string, string | number | boolean> }): SpanHandle;
  flush(timeoutMs?: number): PromiseLike<boolean>;
  consoleLoggingIntegration(options?: { levels: Array<"warn" | "error"> }): unknown;
  makeNodeTransport(options: never): TransportLike;
  dedupeIntegration(): unknown;
  linkedErrorsIntegration(): unknown;
}

interface TransportLike {
  send(envelope: never): PromiseLike<unknown>;
  flush(timeout?: number): PromiseLike<boolean>;
}
type TransportFactory = (options: never) => TransportLike;

export interface SentryServerDeps {
  env?: Env;
  /** tests inject a recording loader; production loads the real SDK lazily */
  load?: () => Promise<SentrySdk>;
  /** tests inject a transport that records instead of sending */
  transport?: TransportFactory;
  now?: () => number;
}

/**
 * The last thing before the wire. An envelope's own header repeats the name of
 * the span that started the trace (`trace.transaction`), and no before-send
 * callback sees that header, so it is scrubbed here. Everything else in the
 * envelope has already been through beforeSend / beforeSendSpan / beforeSendLog.
 */
export function scrubbingTransport(inner: TransportLike): TransportLike {
  return {
    flush: (timeout) => inner.flush(timeout),
    send: (envelope) => {
      const env = envelope as unknown as [Record<string, unknown>, unknown];
      const trace = env[0] && typeof env[0] === "object" ? (env[0].trace as Record<string, unknown> | undefined) : undefined;
      if (trace && typeof trace.transaction === "string") {
        const header = { ...env[0], trace: { ...trace, transaction: scrubString(trace.transaction) } };
        return inner.send([header, env[1]] as never);
      }
      return inner.send(envelope);
    },
  };
}

let sdk: SentrySdk | null = null;
let starting: Promise<boolean> | null = null;
let tracing = false;
let logWindowStart = 0;
let logsInWindow = 0;
let logsDropped = 0;
let droppedInWindow = 0;

const loadRealSdk = async (): Promise<SentrySdk> => {
  const real: SentrySdk = await import("@sentry/node");
  return real;
};

/** True when a log may go. What the cap drops is counted, and said once per
 *  minute on stdout (console.log is not forwarded, so this cannot feed itself). */
function logAllowed(now: number): boolean {
  if (now - logWindowStart >= 60_000) {
    if (droppedInWindow > 0) console.log(`[sentry] log cap: ${droppedInWindow} warning/error line(s) were not forwarded in the last minute (cap ${LOGS_PER_MINUTE_MAX})`);
    logWindowStart = now;
    logsInWindow = 0;
    droppedInWindow = 0;
  }
  if (logsInWindow >= LOGS_PER_MINUTE_MAX) { logsDropped += 1; droppedInWindow += 1; return false; }
  logsInWindow += 1;
  return true;
}

/**
 * Starts Sentry if SENTRY_DSN_SERVER is set. Resolves true when it is running.
 * Never throws: monitoring that breaks the server is worse than none.
 */
export function startSentryServer(deps: SentryServerDeps = {}): Promise<boolean> {
  const cfg = sentryServerConfig(deps.env ?? process.env);
  if (!cfg.dsn) return Promise.resolve(false); // off: the SDK is never loaded
  if (starting) return starting;
  const now = deps.now ?? Date.now;
  starting = (async (): Promise<boolean> => {
    try {
      const S = await (deps.load ?? loadRealSdk)();
      S.init({
        dsn: cfg.dsn,
        release: cfg.release,
        environment: cfg.environment,
        // no automatic instrumentation of any kind (see the header)
        defaultIntegrations: false,
        integrations: [S.dedupeIntegration(), S.linkedErrorsIntegration(), S.consoleLoggingIntegration({ levels: ["warn", "error"] })],
        enableRuntimeChannelInjection: false,
        enableOpenTelemetrySetup: false,
        tracePropagationTargets: [],
        tracesSampleRate: cfg.tracesSampleRate,
        // collect nothing about the request or its sender
        dataCollection: {
          userInfo: false, cookies: false, httpHeaders: false, httpBodies: [], urlQueryParams: false,
          stackFrameVariables: false, databaseQueryData: false, queues: false,
        },
        includeLocalVariables: false,
        maxBreadcrumbs: 20,
        beforeSend: (event: Record<string, unknown>) => scrubEvent(event),
        beforeSendTransaction: (event: Record<string, unknown>) => scrubEvent(event),
        beforeSendSpan: (span: { name: string; attributes?: unknown }) => scrubSpan(span),
        beforeSendLog: (log: { message: unknown; attributes?: Record<string, unknown> }) => (logAllowed(now()) ? scrubLog(log) : null),
        beforeBreadcrumb: (crumb: Record<string, unknown>) => scrubEvent(crumb),
        transport: (options: never) => scrubbingTransport((deps.transport ?? S.makeNodeTransport)(options)),
      });
      sdk = S;
      tracing = cfg.tracesSampleRate > 0;
      // the process-wide handlers stay crashVisibility's; they tell us what they saw
      setCrashReporter((kind, reason) => {
        S.captureException(reason, { tags: { fatal: kind } });
        if (kind === "exception") void S.flush(EXIT_GRACE_MS - 50);
      });
      console.log(`[sentry] server reporting on: release ${cfg.release}, environment ${cfg.environment}, traces ${cfg.tracesSampleRate}`);
      return true;
    } catch (e) {
      sdk = null;
      tracing = false;
      console.error("[sentry] could not start; the server runs without it:", scrubString(e instanceof Error ? e.message : String(e)));
      return false;
    }
  })();
  return starting;
}

/** test hook: the module's state, never the DSN */
export function _sentryServerState(env: Env = process.env): { enabled: boolean; running: boolean; release: string; traces_sample_rate: number; logs_dropped_by_cap: number } {
  const cfg = sentryServerConfig(env);
  return { enabled: cfg.dsn !== null, running: sdk !== null, release: cfg.release, traces_sample_rate: cfg.tracesSampleRate, logs_dropped_by_cap: logsDropped };
}

// ── Express ──────────────────────────────────────────────────────────────────

interface ReqLike { method: string; path: string; baseUrl?: string; route?: { path?: unknown } }
interface ResLike { statusCode: number; once(event: "finish" | "close", listener: () => void): unknown }

/** The route as Express matched it ("/api/x/:id"), or a fixed word when none
 *  did. A raw URL is never used: it can carry a tail number, an e-mail or a token. */
export function routeName(req: ReqLike): string {
  const pattern = req.route && typeof req.route.path === "string" ? `${req.baseUrl || ""}${req.route.path}` : null;
  return `${req.method} ${pattern ?? "(no route)"}`;
}

/** Never traced: the liveness probe (it arrives every few seconds and says
 *  nothing), and the bot, auth and billing surfaces, which this module leaves
 *  entirely alone (order submission, sign-in and payment paths). */
const UNTRACED_PATHS = new Set(["/api/health"]);
const UNTRACED_PREFIXES = ["/api/bot/", "/api/auth/", "/api/billing/", "/api/system/"];
export function tracedPath(path: string): boolean {
  return path.startsWith("/api/") && !UNTRACED_PATHS.has(path) && !UNTRACED_PREFIXES.some((p) => path.startsWith(p));
}

/**
 * One span per sampled /api request. Mounted always; while Sentry is off it is
 * a single boolean test per request.
 */
export function sentryRequestSpans() {
  return (req: ReqLike, res: ResLike, next: () => void): void => {
    if (!tracing || !sdk || !tracedPath(req.path)) { next(); return; }
    let span: SpanHandle | null = null;
    try {
      span = sdk.startInactiveSpan({ name: `${req.method} (pending)`, op: "http.server", forceTransaction: true, attributes: { "http.request.method": req.method } });
    } catch (e) {
      console.error("[sentry] span not started:", scrubString(e instanceof Error ? e.message : String(e)));
    }
    if (span) {
      const s = span;
      let ended = false;
      const finish = (): void => {
        if (ended) return;
        ended = true;
        try {
          s.updateName(routeName(req));
          s.setAttribute("http.route", routeName(req).split(" ")[1]);
          s.setAttribute("http.response.status_code", res.statusCode);
          s.setStatus({ code: res.statusCode >= 500 ? 2 : 1 });
          s.end();
        } catch (e) {
          console.error("[sentry] span not ended:", scrubString(e instanceof Error ? e.message : String(e)));
        }
      };
      res.once("finish", finish);
      res.once("close", finish);
    }
    next();
  };
}

/** Called from Express's error handler: a 5xx is a server fault worth a
 *  report; a 4xx is the caller's and is not. Never throws. */
export function reportRequestError(err: unknown, req: ReqLike, status: number): void {
  if (!sdk || status < 500) return;
  try {
    sdk.captureException(err, { tags: { route: routeName(req), status: String(status) } });
  } catch (e) {
    console.error("[sentry] error not reported:", scrubString(e instanceof Error ? e.message : String(e)));
  }
}

/** test hook */
export function _resetSentryServer(): void {
  sdk = null;
  starting = null;
  tracing = false;
  logWindowStart = 0;
  logsInWindow = 0;
  logsDropped = 0;
  droppedInWindow = 0;
  setCrashReporter(null);
}
