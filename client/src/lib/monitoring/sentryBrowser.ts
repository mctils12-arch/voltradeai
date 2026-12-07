// Sentry in the browser (project gridvision-web): errors, page-load traces, and
// a replay of the last minute ONLY when an error happens (owner directive
// 2026-12-06: "errors + tracing (+ replay on errors in the browser ...).
// Release = package.json version").
//
// LOADED LATE. This module and the SDK behind it are imported by
// monitoring/index.ts after the first paint, and only when the server's
// run-time config carries a DSN. Neither is in the entry bundle. The cost of
// that choice: an error thrown before the SDK has loaded is not reported.
//
// REPLAY IS ERROR-ONLY AND MASKED. No session is recorded for its own sake
// (session rate 0). The SDK keeps a rolling buffer in memory and sends it only
// if an error occurs. In that buffer every text node and every input is masked
// and every image, video and canvas is blocked: the recording shows the shape
// of the page and what was clicked, never what was written on it or typed into
// it. The map is a canvas, so the map itself is a blank box in a replay.
//
// WHAT IS DELIBERATELY NOT INSTRUMENTED. The map issues thousands of tile and
// feed requests and runs a frame loop, so the SDK does not wrap fetch, XHR,
// timers, requestAnimationFrame or event listeners, records no resource or
// long-task spans, and adds no header to any request. Errors still arrive
// through window.onerror and unhandledrejection. Traces are the page load and
// route changes with their web vitals, nothing per request.
//
// NOTHING PERSONAL IS SENT. No user, no cookies, no bodies, no query strings;
// shared/sentryScrub.ts then replaces e-mail addresses, credentials and
// token=...-style pairs in every string of every event, span and replay
// entry, and cuts the query off every address (the page's own, each
// navigation, the replay's list of pages and the recording's own record of
// the address). Of the request only the page path, the route after `#` and
// the User-Agent remain.
// ONE LIMIT, stated: link targets written in the page's own HTML (an `href`
// attribute) are recorded by the replay as written. Text and inputs are not.
import { scrubDeep, scrubEnvelope, scrubEvent, scrubPageUrl, scrubReplayEntry, scrubSpan } from "../../../../shared/sentryScrub";
import { readClientVersion } from "../clientVersion";
import type { ClientConfig } from "./clientConfig";

/**
 * One page load in ten is traced. A visit is one page load and a handful of
 * route changes, so this stays small at any traffic this site has seen, and a
 * tenth of visits is enough to watch load time and web vitals by release. It
 * is a constant on purpose: the run-time config route carries keys only.
 */
export const BROWSER_TRACES_SAMPLE_RATE = 0.1;
export const ENVIRONMENT = "production";

const RESOURCE_SPANS_OFF = ["resource.script", "resource.css", "resource.img", "resource.link", "resource.fetch", "resource.xmlhttprequest", "resource.beacon", "resource.other"];
const BROWSER_SCRUB = { keepHeaders: ["user-agent"], pageUrl: true } as const;

interface TransportLike {
  send(envelope: never): PromiseLike<unknown>;
  flush(timeout?: number): PromiseLike<boolean>;
}

/** The parts of `@sentry/browser` used here. The real module is assigned to
 *  this type, so a renamed export fails the type check. */
export interface BrowserSdk {
  init(options: Record<string, unknown>): unknown;
  globalHandlersIntegration(options?: { onerror: boolean; onunhandledrejection: boolean }): unknown;
  linkedErrorsIntegration(): unknown;
  dedupeIntegration(): unknown;
  httpContextIntegration(): unknown;
  breadcrumbsIntegration(options?: { console: boolean; dom: boolean; fetch: boolean; history: boolean; sentry: boolean; xhr: boolean }): unknown;
  browserTracingIntegration(options?: Record<string, unknown>): unknown;
  replayIntegration(options?: Record<string, unknown>): unknown;
  makeFetchTransport(options: never): TransportLike;
}

/** The page as a span name: the path and the route after `#`, never a query. */
export function pageName(loc: { pathname: string; hash: string }): string {
  return scrubPageUrl(`${loc.pathname}${loc.hash}`);
}

/** Everything handed to the SDK. Pure given the SDK, so a test can read it. */
export function sentryBrowserOptions(S: BrowserSdk, dsn: string, release: string, loc?: { pathname: string; hash: string }): Record<string, unknown> {
  return {
    dsn,
    release,
    environment: ENVIRONMENT,
    // an explicit list: no integration that wraps fetch, XHR, timers, rAF or listeners
    defaultIntegrations: false,
    integrations: [
      S.globalHandlersIntegration({ onerror: true, onunhandledrejection: true }),
      S.linkedErrorsIntegration(),
      S.dedupeIntegration(),
      S.httpContextIntegration(),
      S.breadcrumbsIntegration({ console: true, dom: true, history: true, sentry: true, fetch: false, xhr: false }),
      S.browserTracingIntegration({
        instrumentPageLoad: true, instrumentNavigation: true,
        traceFetch: false, traceXHR: false, enableHTTPTimings: false,
        enableLongTask: false, enableLongAnimationFrame: false,
        ignoreResourceSpans: RESOURCE_SPANS_OFF,
        beforeStartSpan: (o: Record<string, unknown>) => (loc ? { ...o, name: pageName(loc) } : o),
      }),
      S.replayIntegration({
        maskAllText: true, maskAllInputs: true, blockAllMedia: true,
        networkDetailAllowUrls: [], networkCaptureBodies: false,
        // Sent as plain JSON, not compressed in a worker: the SDK offers its recording callback only some entry
        // kinds (not the one that carries the page's address), so the recording is scrubbed again at the transport,
        // which can only read it uncompressed. A replay is sent only when an error happens.
        useCompression: false,
        beforeAddRecordingEvent: (e: unknown) => scrubReplayEntry(e),
      }),
    ],
    tracesSampleRate: BROWSER_TRACES_SAMPLE_RATE,
    tracePropagationTargets: [], // no trace header on any request
    replaysSessionSampleRate: 0, // never record a session for its own sake
    replaysOnErrorSampleRate: 1, // send the buffered minute when an error happens
    dataCollection: {
      userInfo: false, cookies: false, httpBodies: [], urlQueryParams: false,
      httpHeaders: { request: { allow: ["User-Agent"] }, response: false },
    },
    beforeSend: (event: Record<string, unknown>) => scrubEvent(event, BROWSER_SCRUB),
    beforeSendTransaction: (event: Record<string, unknown>) => scrubEvent(event, BROWSER_SCRUB),
    beforeSendSpan: (span: { name: string; attributes?: unknown }) => scrubSpan(span),
    beforeBreadcrumb: (crumb: Record<string, unknown>) => scrubDeep(crumb),
    transport: (options: never) => {
      const inner = S.makeFetchTransport(options);
      return {
        flush: (t?: number) => inner.flush(t),
        send: (envelope: never) => {
          const clean = scrubEnvelope(envelope, BROWSER_SCRUB);
          // null: a recording that could not be read and so could not be checked. Nothing is sent.
          return clean === null ? Promise.resolve({}) : inner.send(clean);
        },
      };
    },
  };
}

export interface SentryBrowserDeps {
  load?: () => Promise<BrowserSdk>;
  release?: string;
  location?: { pathname: string; hash: string };
}

const loadRealSdk = async (): Promise<BrowserSdk> => {
  const real: BrowserSdk = await import("@sentry/browser");
  return real;
};

let started: Promise<boolean> | null = null;

/** Starts the SDK when the config carries a DSN. Resolves true when it runs.
 *  Never rejects: monitoring that breaks a page is worse than none. */
export function startSentryBrowser(cfg: ClientConfig, deps: SentryBrowserDeps = {}): Promise<boolean> {
  if (!cfg.sentry_dsn_web) return Promise.resolve(false);
  if (started) return started;
  const dsn = cfg.sentry_dsn_web;
  started = (async (): Promise<boolean> => {
    try {
      const S = await (deps.load ?? loadRealSdk)();
      // the release is the bundle this tab is running (index.html's meta tag); the server's is the fallback
      const release = deps.release ?? (readClientVersion() || cfg.release);
      const loc = deps.location ?? (typeof window !== "undefined" ? window.location : undefined);
      S.init(sentryBrowserOptions(S, dsn, release, loc));
      return true;
    } catch (e) {
      console.warn("[monitoring] Sentry not started:", e instanceof Error ? e.message : String(e));
      return false;
    }
  })();
  return started;
}

/** test hook */
export function _resetSentryBrowser(): void {
  started = null;
}
