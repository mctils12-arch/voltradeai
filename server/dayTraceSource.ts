// dayTraceSource.ts — adsb.lol's whole-day track of one aircraft, asked politely
// and with every failure recorded (2026-12-28).
//
// WHAT WAS WRONG. fetchDayTrace (trackedPlanes.ts) asked globe.adsb.lol and turned
// ANY failure into "no fixes", without a line in the log. adsb.lol's live map is at
// https://adsb.lol now (its own llms.txt), and the old name no longer gives this
// server a track: the 15-minute backfill of the tracked planes and the opened
// plane's day (aircraftDayTrace.ts) were empty, and nothing said so.
//
// THE SOURCE. The file the provider's own map reads for one aircraft's current UTC
// day (readsb trace_full). adsb.lol publishes its data under ODbL 1.0. Its pages set
// a daily limit for api.adsb.lol and say nothing about these files, so this module
// keeps its own: one request at a time per caller, and a pause after any refusal.
//
// A REFUSAL IS AN ANSWER. On 401, 403 or 429 nothing is asked of this host until the
// pause ends (Retry-After when it is longer). Never answer a refusal with another
// address, another User-Agent or a Referer that pretends to be the map: ask the
// provider (info@adsb.lol) instead.
//
// Both callers share ONE gate, so a refusal met by one stops the other.

export const DAY_TRACE_HOST = "adsb.lol";
export const DAY_TRACE_UA = "voltradeai-datacore/1.0 (+https://voltradeai.com)";
export const DAY_TRACE_REFUSED_PAUSE_MS = 6 * 3_600_000;
export const DAY_TRACE_LIMITED_PAUSE_MS = 30 * 60_000;
export const DAY_TRACE_REQUEST_TIMEOUT_MS = 10_000;

/** ok: a track came. none: the provider has no track of this aircraft today (404).
 *  refused: 401/403/429. failed: anything else (0 = no answer at all).
 *  paused: not asked, a refusal's pause is running. */
export type DayTraceState = "ok" | "none" | "refused" | "failed" | "paused";
export interface DayTraceFetch { state: DayTraceState; http: number | null; body: unknown }
export interface DayTraceSourceStatus {
  host: string;
  state: DayTraceState | "not_asked";
  http: number | null;
  at: number | null;
  last_ok_at: number | null;
  paused_until: number | null;
  requests: number; ok: number; none: number; refused: number; failed: number;
}
export interface DayTraceSource {
  get: (url: string, fetchImpl: typeof fetch) => Promise<DayTraceFetch>;
  status: () => DayTraceSourceStatus;
}

export function createDayTraceSource(o: { now?: () => number; log?: (line: string) => void } = {}): DayTraceSource {
  const now = o.now ?? Date.now, log = o.log ?? ((l: string) => console.error(l));
  const s: DayTraceSourceStatus = {
    host: DAY_TRACE_HOST, state: "not_asked", http: null, at: null, last_ok_at: null, paused_until: null,
    requests: 0, ok: 0, none: 0, refused: 0, failed: 0,
  };
  let said = "";
  /** one line per CHANGE of outcome, never one per request; "no track today" is ordinary */
  const note = (state: Exclude<DayTraceState, "paused">, http: number | null, detail = ""): void => {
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
  const get = async (url: string, fetchImpl: typeof fetch): Promise<DayTraceFetch> => {
    if (s.paused_until != null) {
      if (now() < s.paused_until) return { state: "paused", http: s.http, body: null };
      s.paused_until = null;
    }
    s.requests++;
    let http = 0; // kept when the answer came but could not be read (a web page in place of a track)
    try {
      const res = await fetchImpl(url, { headers: { "User-Agent": DAY_TRACE_UA }, signal: AbortSignal.timeout(DAY_TRACE_REQUEST_TIMEOUT_MS) });
      http = res.status;
      if (res.ok) {
        const body: unknown = await res.json();
        note("ok", res.status);
        return { state: "ok", http: res.status, body };
      }
      if (res.status === 404) { note("none", 404); return { state: "none", http: 404, body: null }; }
      if (res.status === 401 || res.status === 403 || res.status === 429) {
        const asked = Number(res.headers.get("retry-after")) * 1000;
        const least = res.status === 429 ? DAY_TRACE_LIMITED_PAUSE_MS : DAY_TRACE_REFUSED_PAUSE_MS;
        s.paused_until = now() + Math.max(least, Number.isFinite(asked) ? asked : 0);
        note("refused", res.status);
        return { state: "refused", http: res.status, body: null };
      }
      note("failed", res.status);
      return { state: "failed", http: res.status, body: null };
    } catch (e) {
      note("failed", http, e instanceof Error ? e.message : String(e));
      return { state: "failed", http, body: null };
    }
  };
  return { get, status: () => ({ ...s }) };
}

/** the one gate the server's callers share */
export const dayTraceSource = createDayTraceSource();
