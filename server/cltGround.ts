// CLT GROUND WATCH (2026-12-28, human request: see airportArrivals.ts). Asks adsb.fi for
// the aircraft within AREA_NM of Charlotte Douglas every GROUND_POLL_MS, because a taxi of a few
// minutes cannot be timed from the world sweep's fix every few minutes, and adsb.fi is the
// source that hears planes standing at CLT's gates (adsb.lol loses most of them two or
// three minutes after touchdown: recorded days, December 2026).
//
// (The address, on opendata.adsb.fi, is the provider entry's own.)
//
// ONE AIRPORT, ON PURPOSE. Another airport needs its own go-ahead: every one costs about
// 4 of the ~57 requests a minute that all of this site's paths share at adsb.fi.
//
// HOW IT ASKS (the same way as trackedBackup.ts):
//   - a turn from providerBudget("adsbfi"), then providerLane("adsbfi") as "clt-ground";
//     it waits TURN_WAIT_MS at most and otherwise skips the round. No retry and no
//     backoff of its own: a refusal on any path holds the lane, and this one with it.
//   - GROUND_POLL_MS is counted from the END of the last round, 6 AM to midnight at the airport.
//   - a round is skipped when another path already brought adsb.fi's CLT planes in the
//     last GROUND_POLL_MS (viewers looking at Charlotte pay for it already).
// WHAT IT DOES WITH THE ANSWER: publishes it on the fix bus, so the map is fresher too. The
// raw positions are NOT archived here; only landings are kept (arrivalLog.ts).
//
// LICENSING. adsb.fi is personal, non-commercial: nothing is sent in commercial mode or
// while billing is active (legacyCallAllowed / billingActive).
// OFF SWITCH: CLT_GROUND_ENABLED=0 (default on).

import { mapPointAircraft } from "./aircraftTiling";
import { providerClockMs, publishFixes, type FixBatch } from "./aircraftFixBus";
import { UA } from "./globalSweep";
import { billingActive } from "./providerCompliance";
import { ADSB_FI } from "./providers/aircraft/adsbfi";
import { legacyCallAllowed } from "./providers/aircraft/index";
import { TURN_ORDER, providerBudget, type ProviderBudget } from "./providers/aircraft/budget";
import { providerLane, type ProviderLane } from "./providers/aircraft/lane";
import { AREA_NM, localHour, metres } from "./airportArrivals";
import type { AircraftPoint } from "./datacoreArchive";

export const GROUND_PROVIDER = "adsbfi";
export const GROUND_CALLER = "clt-ground";
export const GROUND_POLL_MS = 15_000;
export const TURN_WAIT_MS = 3_000;
export const GROUND_TIMEOUT_MS = 8_000;
export const START_DELAY_MS = 20_000;
/** hours at the airport: from 6 AM up to midnight */
export const FIRST_HOUR = 6;
const M_PER_NM = 1852;

export function groundOffReason(env: NodeJS.ProcessEnv = process.env): string | null {
  const v = String(env.CLT_GROUND_ENABLED ?? "1").trim().toLowerCase();
  if (["0", "false", "off", "no"].includes(v)) return "CLT_GROUND_ENABLED=0";
  if (billingActive(env)) return "billing is active: adsb.fi is non-commercial";
  if (!legacyCallAllowed(GROUND_PROVIDER, env)) return "commercial mode: adsb.fi is non-commercial";
  return null;
}

/** did this batch bring adsb.fi's planes for the whole airport? */
export function coversAirport(b: FixBatch, c: { lat: number; lon: number }): boolean {
  if (b.provider !== GROUND_PROVIDER || !b.disc) return false;
  // the field itself (3 nm) is what the taxis are timed on
  return metres(b.disc.lat, b.disc.lon, c.lat, c.lon) + 3 * M_PER_NM <= b.disc.radiusNm * M_PER_NM;
}

export interface GroundStatus {
  enabled: boolean; off_reason: string | null; poll_s: number; hours: string;
  asked: number; answered: number; failed: number;
  skipped: { hours: number; fresh: number; turn: number };
  last_ok_at: number | null; last_error: string | null; planes_last: number | null;
}

export interface GroundWatch { round(): Promise<"off" | "hours" | "fresh" | "turn" | "failed" | "ok">; onBatch(b: FixBatch): void; feedOkAt(): number | null; status(): GroundStatus; start(): void; stop(): void }

export function createGroundWatch(deps: {
  center: { lat: number; lon: number }; tz: string;
  fetchImpl?: typeof fetch; env?: NodeJS.ProcessEnv; now?: () => number; publish?: (b: FixBatch) => void;
  budget?: Pick<ProviderBudget, "acquire"> | null; lane?: Pick<ProviderLane, "send" | "heldUntil"> | null; sleep?: (ms: number) => Promise<void>;
}): GroundWatch {
  const env = deps.env ?? process.env, now = deps.now ?? Date.now, publish = deps.publish ?? publishFixes, fetchImpl = deps.fetchImpl ?? fetch;
  const budget = deps.budget !== undefined ? deps.budget : providerBudget(GROUND_PROVIDER);
  const lane = deps.lane !== undefined ? deps.lane : providerLane(GROUND_PROVIDER);
  const sleep = deps.sleep ?? ((ms: number) => new Promise<void>((r) => { const t = setTimeout(r, ms); (t as { unref?: () => void }).unref?.(); }));
  const url = ADSB_FI.endpoints.disc!(deps.center.lat, deps.center.lon, AREA_NM);
  const c = { asked: 0, answered: 0, failed: 0, hours: 0, fresh: 0, turn: 0 };
  let okAt: number | null = null, lastError: string | null = null, planes: number | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null, stopped = false;

  const fail = (why: string) => {
    c.failed++;
    if (lastError !== why) console.error(`[clt-ground] ${why}`);
    lastError = why;
    return "failed" as const;
  };

  const self: GroundWatch = {
    onBatch(b) { if (coversAirport(b, deps.center)) okAt = Math.max(okAt ?? 0, b.fetchedAt); },
    feedOkAt: () => okAt,
    async round() {
      if (groundOffReason(env)) return "off";
      const t = now();
      if (localHour(t, deps.tz) < FIRST_HOUR) { c.hours++; return "hours"; }
      if (okAt != null && t - okAt < GROUND_POLL_MS) { c.fresh++; return "fresh"; }
      if (!lane || !budget || lane.heldUntil()) { c.turn++; return "turn"; }
      // last in the line: people looking at a map and the watched planes go first
      if (!(await budget.acquire(GROUND_CALLER, TURN_WAIT_MS, sleep, now, { rank: TURN_ORDER.ground, asked: t }))) { c.turn++; return "turn"; }
      const ac = new AbortController();
      let limit: ReturnType<typeof setTimeout> | undefined;
      try {
        const out = await lane.send(GROUND_CALLER, () => {
          c.asked++;
          limit = setTimeout(() => ac.abort(), GROUND_TIMEOUT_MS);
          return fetchImpl(url, { headers: { ...UA }, signal: ac.signal });
        }, TURN_WAIT_MS);
        if (!out.sent) { c.turn++; return "turn"; }
        if (!out.res.ok) return fail(`adsb.fi answered ${out.res.status}`);
        const raw = (await out.res.json()) as { ac?: unknown; aircraft?: unknown; now?: unknown };
        const key = Array.isArray(raw?.ac) ? "ac" : Array.isArray(raw?.aircraft) ? "aircraft" : null;
        if (!key) return fail("adsb.fi answered without an aircraft list");
        const aircraft = mapPointAircraft(raw, key, GROUND_PROVIDER) as AircraftPoint[];
        const at = now();
        c.answered++; okAt = at; lastError = null; planes = aircraft.length;
        publish({ provider: GROUND_PROVIDER, origin: GROUND_CALLER, aircraft, fetchedAt: at, upstreamNowMs: providerClockMs(raw.now, at), disc: { ...deps.center, radiusNm: AREA_NM } });
        return "ok";
      } catch (e) {
        return fail(e instanceof Error ? e.message : String(e));
      } finally { clearTimeout(limit); }
    },
    status: () => ({
      enabled: groundOffReason(env) == null, off_reason: groundOffReason(env), poll_s: GROUND_POLL_MS / 1000, hours: "6 AM to midnight at the airport",
      asked: c.asked, answered: c.answered, failed: c.failed, skipped: { hours: c.hours, fresh: c.fresh, turn: c.turn },
      last_ok_at: okAt, last_error: lastError, planes_last: planes,
    }),
    start() {
      const go = (ms: number) => {
        if (stopped) return;
        timer = setTimeout(() => { void self.round().catch(() => undefined).finally(() => go(GROUND_POLL_MS)); }, ms);
        (timer as { unref?: () => void }).unref?.();
      };
      go(START_DELAY_MS);
    },
    stop() { stopped = true; if (timer) clearTimeout(timer); },
  };
  return self;
}
