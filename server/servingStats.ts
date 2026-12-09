// servingStats.ts — the "serving" rows of the freshness table (2026-12-06,
// approved after the 2026-12-04 incident). Per data route, the share of
// requests answered 5xx over a rolling hour.
//
// THE INCIDENT IT WOULD HAVE SHOWN: on 2026-12-04, 16:30-18:00Z, GET
// /api/data/aircraft answered 502 to 977 of 8,824 requests (11%): "aircraft
// feed unavailable: adsblol held by its daily quota | airplaneslive in backoff |
// adsbfi in backoff". Nothing alarmed. The archive kept every hour through the
// worldwide sweep, so `feeds` stayed ok. Only Railway's HTTP log saw it.
//
// RULES: a route's 5xx share over the window: fresh <= 5% < late <= 25% <
// stale. A route with fewer than MIN_REQUESTS in the window is not judged
// ("idle"). Every route with a 5xx in the window gets a row; routes with none
// are summarised in one "all data routes" row. Never gates the HTTP code.
//
// WARMING UP IS NOT AN ERROR, FOR 15 MINUTES: about thirty data routes answer
// 503 with a Retry-After header while their first archive scan runs after a
// start. That is the route's own "ask again" and it follows every deploy, so
// in the first WARMUP_MS of a process such an answer is counted as a request
// and as "warming", not as an error. After WARMUP_MS the same answer is an
// error like any other 5xx: a route still warming then is broken.
//
// WHAT IT CANNOT SEE (stated in every row's note, not hidden): a request that
// never reaches this process. During a deploy switchover Railway's proxy
// answers 502 itself (about 15 s with no process, 2026-12-05). The counters
// start over with each process, so a fresh process reads as a labelled restart
// ("counting since HH:MM UTC, process start"), not as stale.
//
// Bounded: per-minute buckets for the last hour, at most MAX_ROUTES route
// patterns (Express's matched pattern, so /plates/:airport/:pdf is one key,
// not one per airport), error text truncated.
import type { Request, Response, NextFunction } from "express";
import type { FreshRow, FreshStatus } from "./freshnessTable";
import { scrubString } from "./sentryScrub";

export const SERVING_WINDOW_MS = 60 * 60_000;
const BUCKET_MS = 60_000;
export const SERVING_LATE_SHARE = 0.05;
export const SERVING_STALE_SHARE = 0.25;
export const SERVING_MIN_REQUESTS = 20;
export const SERVING_MAX_ROUTES = 300;
export const SERVING_WARMUP_MS = 15 * 60_000;
const ERROR_TEXT_MAX = 200;
export const SERVING_PREFIX = "/api/data/";

interface Bucket { minute: number; total: number; err: number; warm: number }
interface RouteStat { buckets: Bucket[]; lastErrAt: number | null; lastErrStatus: number | null; lastErrText: string | null }

export class ServingStats {
  private routes = new Map<string, RouteStat>();
  readonly startedAt: number;
  dropped = 0;
  constructor(private readonly now: () => number = () => Date.now()) { this.startedAt = now(); }

  record(route: string, status: number, errText: string | null = null, retryAfter = false): void {
    const t = this.now();
    let r = this.routes.get(route);
    if (!r) {
      if (this.routes.size >= SERVING_MAX_ROUTES) { this.dropped++; return; }
      r = { buckets: [], lastErrAt: null, lastErrStatus: null, lastErrText: null };
      this.routes.set(route, r);
    }
    const minute = Math.floor(t / BUCKET_MS);
    let b = r.buckets[r.buckets.length - 1];
    if (!b || b.minute !== minute) { b = { minute, total: 0, err: 0, warm: 0 }; r.buckets.push(b); }
    b.total++;
    if (status === 503 && retryAfter && t - this.startedAt < SERVING_WARMUP_MS) {
      b.warm++;
    } else if (status >= 500) {
      b.err++;
      r.lastErrAt = t; r.lastErrStatus = status;
      r.lastErrText = errText ? errText.slice(0, ERROR_TEXT_MAX) : null;
    }
    // drop buckets older than the window
    const oldest = Math.floor((t - SERVING_WINDOW_MS) / BUCKET_MS);
    while (r.buckets.length && r.buckets[0].minute <= oldest) r.buckets.shift();
  }

  /** totals per route over the window ending now */
  window(): Array<{ route: string; total: number; err: number; warm: number; lastErrAt: number | null; lastErrStatus: number | null; lastErrText: string | null }> {
    const oldest = Math.floor((this.now() - SERVING_WINDOW_MS) / BUCKET_MS);
    const out = [];
    for (const [route, r] of Array.from(this.routes.entries())) {
      let total = 0, err = 0, warm = 0;
      for (const b of r.buckets) if (b.minute > oldest) { total += b.total; err += b.err; warm += b.warm; }
      const errInWindow = r.lastErrAt != null && Math.floor(r.lastErrAt / BUCKET_MS) > oldest;
      out.push({ route, total, err, warm, lastErrAt: errInWindow ? r.lastErrAt : null, lastErrStatus: errInWindow ? r.lastErrStatus : null, lastErrText: errInWindow ? r.lastErrText : null });
    }
    return out;
  }
}

export function shareStatus(total: number, err: number): FreshStatus {
  if (total < SERVING_MIN_REQUESTS) return "idle";
  const s = err / total;
  return s <= SERVING_LATE_SHARE ? "fresh" : s <= SERVING_STALE_SHARE ? "late" : "stale";
}

const pct = (n: number, d: number) => (d ? `${Math.round((n / d) * 1000) / 10}%` : "0%");
const hhmm = (ms: number) => new Date(ms).toISOString().slice(11, 16);

/** The serving rows: one per route that answered a 5xx in the window, plus
 *  one summary row for every other data route. */
export function servingRows(stats: ServingStats, nowMs: number): FreshRow[] {
  const w = stats.window();
  const sinceStart = nowMs - stats.startedAt < SERVING_WINDOW_MS;
  const span = sinceStart ? `since ${hhmm(stats.startedAt)} UTC (process start: counters begin again after each deploy or restart)` : "in the last 60 min";
  const blind = "requests that never reached this process (a deploy switchover, answered 502 by Railway's proxy) are not counted";
  const rows: FreshRow[] = [];
  let okTotal = 0, okRoutes = 0, okWarm = 0;
  const warmText = (n: number) => `${n.toLocaleString("en-US")} answered "warming up" (503 with Retry-After) in the first ${SERVING_WARMUP_MS / 60_000} min after the start, not counted as errors`;
  for (const r of w) {
    if (r.err === 0) { okTotal += r.total; okWarm += r.warm; if (r.total) okRoutes++; continue; }
    const st = shareStatus(r.total, r.err);
    rows.push({
      id: `serving:${r.route}`, group: "serving", label: r.route,
      newest: r.lastErrAt ? new Date(r.lastErrAt).toISOString() : null, cadence_h: null, age_h: null, status: st,
      note: `${r.lastErrStatus ?? "5xx"} on ${r.err.toLocaleString("en-US")} of ${r.total.toLocaleString("en-US")} requests (${pct(r.err, r.total)}) ${span}` +
        `${st === "idle" ? `; fewer than ${SERVING_MIN_REQUESTS} requests, not judged` : ""}` +
        `${r.warm ? `; ${warmText(r.warm)}` : ""}` +
        `${r.lastErrText ? `; last error: ${r.lastErrText}` : ""}; ${blind}`,
    });
  }
  rows.push({
    id: "serving:all-other", group: "serving", label: "all other data routes",
    newest: null, cadence_h: null, age_h: null, status: okTotal >= SERVING_MIN_REQUESTS ? "fresh" : "idle",
    note: `${okTotal.toLocaleString("en-US")} requests on ${okRoutes} routes, none answered 5xx ${span}` +
      `${okWarm ? `; ${warmText(okWarm)}` : ""}; ${blind}` +
      `${stats.dropped ? `; ${stats.dropped} requests on routes past the ${SERVING_MAX_ROUTES}-route cap not counted` : ""}`,
  });
  return rows;
}

// ── what of an error text is kept ─────────────────────────────────────────
// The text of a 5xx answer's `error` field is shown on the Data quality page
// and in /api/health. It is the server's own message, but a message can quote
// an upstream URL or a value a visitor sent, so before it is kept: every query
// string is cut, every IPv4 address replaced, and the shared scrubber
// (sentryScrub.ts: e-mail addresses, bearer/basic credentials, key-shaped
// secrets, token=... pairs) runs; then it is cut to ERROR_TEXT_MAX characters.
const QUERY_RE = /\?[^\s"'<>)\]]+/g;
const IPV4_RE = /\b\d{1,3}(?:\.\d{1,3}){3}\b/g;
export function servingErrorText(raw: string): string {
  const s = scrubString(raw.slice(0, 4 * ERROR_TEXT_MAX).replace(QUERY_RE, "?[query removed]").replace(IPV4_RE, "[ip]"));
  return s.slice(0, ERROR_TEXT_MAX);
}

// ── the process-wide counter + middleware ─────────────────────────────────
/** a counter never breaks a response; a failure to count is itself counted */
export let servingRecordFailures = 0;
export let servingLastFailure: string | null = null;
let shared: ServingStats | null = null;
export function servingStats(): ServingStats { return (shared ??= new ServingStats()); }

/** Express middleware: counts /api/data/* responses by their matched route
 *  pattern; keeps the `error` text of a 5xx JSON body. Mounted before routes. */
export function servingStatsMiddleware(stats: () => ServingStats = servingStats) {
  return (req: Request, res: Response, next: NextFunction): void => {
    if (!req.path.startsWith(SERVING_PREFIX)) { next(); return; }
    let errText: string | null = null;
    const json = res.json.bind(res);
    res.json = ((body: unknown) => {
      try {
        if (res.statusCode >= 500 && body && typeof body === "object" && typeof (body as { error?: unknown }).error === "string") {
          errText = servingErrorText((body as { error: string }).error);
        }
      } catch (e: unknown) { servingRecordFailures++; servingLastFailure = e instanceof Error ? e.message : String(e); }
      return json(body);
    }) as Response["json"];
    res.on("finish", () => {
      // the matched pattern (bounded set); an unmatched path is not a data route's answer
      const pattern = (req.route && typeof req.route.path === "string") ? `${req.baseUrl || ""}${req.route.path}` : null;
      if (!pattern) return;
      try { stats().record(pattern, res.statusCode, errText, res.statusCode === 503 && res.getHeader("Retry-After") != null); } catch (e: unknown) { servingRecordFailures++; servingLastFailure = e instanceof Error ? e.message : String(e); }
    });
    next();
  };
}
