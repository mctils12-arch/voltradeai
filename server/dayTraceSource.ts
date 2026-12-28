// dayTraceSource.ts — adsb.lol's whole-day track of one aircraft, asked politely
// and with every failure recorded (2026-12-28).
//
// THE SOURCE. GET api.adsb.lol/1/trace/full/{hex}, "every point the aircraft
// reported for the day", from the provider's documented API
// (api.adsb.lol/api/openapi.json). Data under ODbL 1.0.
//
// NOT THE MAP'S FILES. Until 2026-12-28 this asked for the file the provider's live
// map reads (adsb.lol/data/traces/...). Its agents.txt keeps programs off the live
// map and names the API for them, and the first request from production was answered
// 403. Do not go back to those files, and never solve the map's browser check.
//
// THE QUOTA IS SHARED. The API counts requests per day (500 without a key), and the
// watched planes live on the same count. So each request goes through the adsb.lol
// governor and is held back once it would eat into the others' part of the day:
// opened planes leave KEEP_OPENED of the limit alone, the watched planes' backfill
// leaves KEEP_BACKFILL, so an opened plane goes first when little is left.
//
// A REFUSAL IS AN ANSWER. On 401, 403 or 429 nothing is asked here until the pause
// ends (Retry-After when it is longer). Never answer a refusal with another address
// or another User-Agent: read the provider's rules, or ask (info@adsb.lol).
//
// Both callers share ONE gate, so a refusal met by one stops the other.

import { gunzipSync } from "node:zlib";
import { adsbLolGovernor, adsbLolRequestHeaders, parseRetryAfter, type UpstreamGovernor } from "./adsbGovernor";

export const DAY_TRACE_HOST = "api.adsb.lol";
/** share of the daily limit an opened plane's track leaves for everybody else ... */
export const KEEP_OPENED = 0.65;
/** ... and the watched planes' backfill */
export const KEEP_BACKFILL = 0.85;
export const DAY_TRACE_REFUSED_PAUSE_MS = 6 * 3_600_000;
export const DAY_TRACE_LIMITED_PAUSE_MS = 30 * 60_000;
export const DAY_TRACE_REQUEST_TIMEOUT_MS = 10_000;

/** ok: a track came. none: the provider has no track of this aircraft today (404).
 *  refused: 401/403/429. failed: anything else (0 = no answer at all).
 *  paused: not asked, a refusal's pause is running. held: not asked, what is left of
 *  the daily quota belongs to the watched planes, or adsb.lol is struggling. */
export type DayTraceState = "ok" | "none" | "refused" | "failed" | "paused" | "held";
export interface DayTraceFetch { state: DayTraceState; http: number | null; body: unknown }
export interface DayTraceSourceStatus {
  host: string;
  state: DayTraceState | "not_asked";
  http: number | null;
  at: number | null;
  last_ok_at: number | null;
  paused_until: number | null;
  requests: number; ok: number; none: number; refused: number; failed: number; held: number;
}
export interface DayTraceSource {
  get: (url: string, fetchImpl: typeof fetch, keep?: number) => Promise<DayTraceFetch>;
  status: () => DayTraceSourceStatus;
}

/** the API answers "gzip-compressed JSON": fetch unpacks it when the answer says so in its header, this does when not */
function readJson(buf: Buffer): unknown {
  return JSON.parse((buf[0] === 0x1f && buf[1] === 0x8b ? gunzipSync(buf) : buf).toString("utf8"));
}

/** `governor`: the shared adsb.lol accounting. Left out (tests), nothing is accounted or held. */
export function createDayTraceSource(o: { now?: () => number; log?: (line: string) => void; governor?: UpstreamGovernor } = {}): DayTraceSource {
  const gov = o.governor, now = o.now ?? Date.now, log = o.log ?? ((l: string) => console.error(l));
  const s: DayTraceSourceStatus = {
    host: DAY_TRACE_HOST, state: "not_asked", http: null, at: null, last_ok_at: null, paused_until: null,
    requests: 0, ok: 0, none: 0, refused: 0, failed: 0, held: 0,
  };
  let said = "";
  /** one line per CHANGE of outcome, never one per request; "no track today" is ordinary */
  const note = (state: Exclude<DayTraceState, "paused" | "held">, http: number | null, detail = ""): void => {
    s.state = state; s.http = http; s.at = now(); s[state]++;
    if (state === "ok") s.last_ok_at = s.at;
    if (state === "none") return;
    const key = `${state} ${http}`;
    if (key === said) return;
    const first = said === "";
    said = key;
    if (state === "ok") { log(`[day-trace] ${DAY_TRACE_HOST} serves whole-day tracks${first ? "" : " again"}`); return; }
    const until = s.paused_until ? `; not asked again before ${new Date(s.paused_until).toISOString()}` : "";
    log(`[day-trace] ${DAY_TRACE_HOST} ${state}: ${http || "no answer"}${detail ? ` (${detail})` : ""}${until}`);
  };
  const get = async (url: string, fetchImpl: typeof fetch, keep = KEEP_OPENED): Promise<DayTraceFetch> => {
    if (s.paused_until != null) {
      if (now() < s.paused_until) return { state: "paused", http: s.http, body: null };
      s.paused_until = null;
    }
    if (gov && !gov.dayTrackAllowed(now(), keep)) { s.held++; return { state: "held", http: s.http, body: null }; }
    s.requests++;
    gov?.noteRequest("fg", now());
    let http = 0, answered = false; // kept when the answer came but could not be read (a web page in place of a track)
    try {
      const res = await fetchImpl(url, { headers: adsbLolRequestHeaders(), signal: AbortSignal.timeout(DAY_TRACE_REQUEST_TIMEOUT_MS) });
      http = res.status; answered = true;
      gov?.noteQuota(res.headers, now(), http); // before noteResult: it says whether a 429 is the daily quota's
      gov?.noteResult("fg", http, now(), parseRetryAfter(res.headers.get("retry-after"), now()));
      if (res.ok) {
        const body = readJson(Buffer.from(await res.arrayBuffer()));
        note("ok", res.status);
        return { state: "ok", http: res.status, body };
      }
      if (res.status === 404) { note("none", 404); return { state: "none", http: 404, body: null }; }
      if (res.status === 401 || res.status === 403 || res.status === 429) {
        const asked = (parseRetryAfter(res.headers.get("retry-after"), now()) ?? 0) * 1000;
        const least = res.status === 429 ? DAY_TRACE_LIMITED_PAUSE_MS : DAY_TRACE_REFUSED_PAUSE_MS;
        s.paused_until = Math.max(now() + Math.max(least, asked), gov?.quotaExhaustedUntil(now()) ?? 0);
        note("refused", res.status);
        return { state: "refused", http: res.status, body: null };
      }
      note("failed", res.status);
      return { state: "failed", http: res.status, body: null };
    } catch (e) {
      if (!answered) gov?.noteResult("fg", 0, now());
      note("failed", http, e instanceof Error ? e.message : String(e));
      return { state: "failed", http, body: null };
    }
  };
  return { get, status: () => ({ ...s }) };
}

/** the one gate the server's callers share */
export const dayTraceSource = createDayTraceSource({ governor: adsbLolGovernor });
