// GET /api/data/aircraft/daytrace/:hex — one aircraft's whole recorded day, asked for
// only when somebody opens that plane in the plane app (2026-12-27).
//
// WHY. Our own archive holds a fix every few minutes for an ordinary plane, and often
// nothing from before anyone looked at it, so a flight seemed to begin where it was
// tapped. adsb.lol serves the day as its whole receiver network heard it
// (trackedPlanes.ts already reads it for the tracked tails; ODbL).
//
// LIMITS. One request per plane per DAY_TRACE_TTL_MS however many people look, at most
// DAY_TRACE_MAX_PER_MIN a minute in all, answers held in memory only. A failure is an
// empty answer that says so: the app then draws the filed route, dashed, instead.
// The requests count against adsb.lol's daily quota, which the watched planes live on
// (dayTraceSource.ts): ten minutes between two for one plane, since the app joins its
// own newer fixes to the day, and none once only the watched planes' part is left.
// `upstream` says how the provider last answered (ok | none | refused | failed), so an
// empty day can be told apart from a source that stopped answering (2026-12-28).
import type { Express } from "express";
import { createDayTraceSource, dayTraceSource, type DayTraceSource } from "./dayTraceSource";
import { fetchDayTrace } from "./trackedPlanes";
import { registerHeapGauge } from "./heapDiag";
import { clearOnHiddenChange } from "./hiddenAircraft";

export const DAY_TRACE_TTL_MS = 10 * 60_000;
export const DAY_TRACE_EMPTY_TTL_MS = 60_000;
export const DAY_TRACE_MAX_PER_MIN = 20;
export const DAY_TRACE_CACHE = 24;
/** fixes kept per plane: a fix every few seconds for a full day is more than a phone can draw */
export const DAY_TRACE_MAX_ROWS = 6000;
export const DAY_TRACE_FIELDS = ["t", "lat", "lon", "alt_baro_m", "on_ground"] as const;
export type DayTraceRow = [t: number, lat: number, lon: number, altM: number | null, ground: 0 | 1];
export interface DayTraceAnswer { status: "ok" | "empty" | "busy"; at: number; rows: DayTraceRow[] }

type Fix = Awaited<ReturnType<typeof fetchDayTrace>>[number];
/** Pure: every fix, or evenly every n-th with the first and the last kept. */
export function dayTraceRows(fixes: readonly Fix[], max = DAY_TRACE_MAX_ROWS): DayTraceRow[] {
  const step = Math.max(1, Math.ceil(fixes.length / max)), out: DayTraceRow[] = [];
  fixes.forEach((f, i) => {
    if (i % step && i !== fixes.length - 1) return;
    out.push([Math.round(f.tSec), +f.lat.toFixed(5), +f.lon.toFixed(5), f.on_ground ? null : f.altitude_m, f.on_ground ? 1 : 0]);
  });
  return out;
}

export function createDayTraces(deps: { fetchImpl: typeof fetch; now?: () => number; source?: DayTraceSource }) {
  const now = deps.now ?? Date.now;
  const held = new Map<string, DayTraceAnswer>(), pending = new Map<string, Promise<DayTraceAnswer>>();
  const source = deps.source ?? createDayTraceSource({ now });
  clearOnHiddenChange(held);
  let sent: number[] = [];
  const get = (hex: string): Promise<DayTraceAnswer> => {
    const t = now(), hit = held.get(hex);
    if (hit && t - hit.at < (hit.rows.length ? DAY_TRACE_TTL_MS : DAY_TRACE_EMPTY_TTL_MS)) return Promise.resolve(hit);
    const going = pending.get(hex);
    if (going) return going;
    sent = sent.filter((s) => t - s < 60_000);
    // over the limit: what is already held, however old, rather than one more request
    if (sent.length >= DAY_TRACE_MAX_PER_MIN) return Promise.resolve(hit ?? { status: "busy", at: t, rows: [] });
    sent.push(t);
    const p = fetchDayTrace(hex, deps.fetchImpl, source).then((fixes): DayTraceAnswer => {
      const rows = dayTraceRows(fixes);
      const a: DayTraceAnswer = rows.length || !hit ? { status: rows.length ? "ok" : "empty", at: now(), rows } : { ...hit, at: now() };
      held.delete(hex); held.set(hex, a);
      for (const k of held.keys()) { if (held.size <= DAY_TRACE_CACHE) break; held.delete(k); }
      return a;
    }).finally(() => { pending.delete(hex); });
    pending.set(hex, p);
    return p;
  };
  return { get, size: () => held.size, upstream: () => source.status() };
}

const HEX_RE = /^[0-9a-f]{6}$/;
export function registerAircraftDayTraceRoute(app: Express, deps: Parameters<typeof createDayTraces>[0]): void {
  const traces = createDayTraces({ source: dayTraceSource, ...deps }); // one gate with the tracked planes' backfill
  registerHeapGauge("aircraftDayTrace.held", () => ({ entries: traces.size(), cap: DAY_TRACE_CACHE }));
  app.get("/api/data/aircraft/daytrace/:hex", async (req, res) => {
    const hex = String(req.params.hex || "").toLowerCase();
    if (!HEX_RE.test(hex)) return res.status(400).json({ error: "icao24 hex required (6 hex digits)" });
    const a = await traces.get(hex);
    // `upstream` = the shared source's last answer, whichever aircraft it was about. No rows: this one has none.
    // The source's running counts are the owner's (GET /api/data/aircraft/tracked, day_trace).
    const { host, state, http, at, paused_until } = traces.upstream(), none = a.status === "empty" && state === "ok";
    const upstream = { host, state: none ? "none" : state, http: none ? 404 : http, at, paused_until };
    res.set("Cache-Control", "public, max-age=60");
    res.json({ hex, kind: "raw", at: a.at, status: a.status, fields: DAY_TRACE_FIELDS, rows: a.rows, upstream, source: "adsb.lol receiver network, current day (ODbL)", honesty: "recorded fixes only: nothing is filled in between them" });
  });
}
