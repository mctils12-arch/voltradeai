/**
 * pipelineHealthSampler.ts — one /api/health request an hour over loopback,
 * so the pipeline-health history has a line every hour even when nobody else
 * asks (ph-1, [RULE-REVIEW] 2026-12-10).
 *
 * WHY: the history (server/pipelineHealthHistory.ts) is written only by the
 * /api/health handler, throttled to one line per 5 min. Railway probes
 * /api/health only while a deploy comes up, so on 2026-12-10 there was no line
 * from 01:38Z to past 09:30Z and the freshness row measured who was asking.
 *
 * HOW: this module never computes a check and never touches the trading bot's
 * code. It asks this server's own /api/health at http://127.0.0.1:<port>,
 * where <port> is the port the HTTP server actually listens on (read from the
 * server at tick time). The existing handler computes the checks and writes
 * the line through its existing throttle. The load is one ordinary /api/health
 * request an hour, what any visitor or monitor does.
 *
 *  - First tick 12 min after boot (the boot-time jobs hold 1.5-5, 7 and
 *    10 min), then hourly; timers unref'd.
 *  - A tick is skipped when the newest line is under 55 min old: somebody
 *    already asked.
 *  - 10 s timeout. A failed or non-200 answer is counted and logged with its
 *    reason and writes nothing, so a dead server still reads late, then stale.
 *  - VOLTRADE_HEALTH_SAMPLER=0 (or "false"/"off") turns it off: the history is
 *    then written exactly as before, by requests only.
 *  - Nothing runs at import. Only bootHealthSampler(), called from
 *    registerRoutes (server/routes.ts), starts the timer.
 */
import type { Server } from "http";
import type { AddressInfo } from "net";
import { newestHealthLineMs } from "./pipelineHealthHistory";

export const SAMPLER_FIRST_MS = 12 * 60_000;
export const SAMPLER_EVERY_MS = 60 * 60_000;
export const SAMPLER_SKIP_IF_NEWER_MS = 55 * 60_000;
export const SAMPLER_TIMEOUT_MS = 10_000;

export function healthSamplerEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  const v = String(env.VOLTRADE_HEALTH_SAMPLER ?? "").trim().toLowerCase();
  return !(v === "0" || v === "false" || v === "off");
}

export interface SamplerState { ticks: number; asked: number; skipped: number; failed: number; lastReason: string | null; lastAt: number | null }
const state: SamplerState = { ticks: 0, asked: 0, skipped: 0, failed: 0, lastReason: null, lastAt: null };
export function healthSamplerState(): Readonly<SamplerState> { return { ...state }; }

export type TickResult = { outcome: "asked" | "skipped" | "failed"; reason: string | null };

/** One tick: skip if a line under 55 min old exists, else GET /api/health on
 *  loopback. Never throws. */
export async function healthSamplerTick(opts: {
  port: number | null; baseDir?: string; now?: () => number; fetchImpl?: typeof fetch; timeoutMs?: number;
}): Promise<TickResult> {
  const now = opts.now ?? Date.now;
  state.ticks++;
  state.lastAt = now();
  const newest = newestHealthLineMs(opts.baseDir, now());
  if (newest != null && now() - newest < SAMPLER_SKIP_IF_NEWER_MS) {
    state.skipped++;
    state.lastReason = null;
    return { outcome: "skipped", reason: null };
  }
  const fail = (reason: string): TickResult => {
    state.failed++;
    state.lastReason = reason;
    console.error(`[pipeline-health] hourly sample failed: ${reason}`);
    return { outcome: "failed", reason };
  };
  if (opts.port == null) return fail("the server is not listening yet (no port)");
  try {
    const r = await (opts.fetchImpl ?? fetch)(`http://127.0.0.1:${opts.port}/api/health`, {
      headers: { "User-Agent": "voltradeai-health-sampler/1.0" },
      signal: AbortSignal.timeout(opts.timeoutMs ?? SAMPLER_TIMEOUT_MS),
    });
    await r.arrayBuffer().catch(() => new ArrayBuffer(0)); // drain; the answer's content is not needed here
    if (r.status !== 200) return fail(`/api/health answered ${r.status}`);
    state.asked++;
    state.lastReason = null;
    return { outcome: "asked", reason: null };
  } catch (e: unknown) {
    return fail(e instanceof Error ? `${e.name}: ${e.message}` : String(e));
  }
}

/** The port the HTTP server listens on, or null before it listens. */
export function listeningPort(server: Server): number | null {
  const a = server.address();
  return a && typeof a === "object" ? (a as AddressInfo).port : null;
}

let booted = false;
/** Start the hourly sampler (from registerRoutes). Idempotent; a no-op when
 *  VOLTRADE_HEALTH_SAMPLER is off. */
export function bootHealthSampler(server: Server, opts: { env?: NodeJS.ProcessEnv; firstMs?: number; everyMs?: number; baseDir?: string } = {}): boolean {
  if (booted || !healthSamplerEnabled(opts.env)) return false;
  booted = true;
  const tick = () => { void healthSamplerTick({ port: listeningPort(server), baseDir: opts.baseDir }); };
  const first = setTimeout(() => {
    tick();
    const iv = setInterval(tick, opts.everyMs ?? SAMPLER_EVERY_MS);
    iv.unref?.();
  }, opts.firstMs ?? SAMPLER_FIRST_MS);
  first.unref?.();
  return true;
}

export function _resetHealthSamplerForTests(): void {
  booted = false;
  Object.assign(state, { ticks: 0, asked: 0, skipped: 0, failed: 0, lastReason: null, lastAt: null });
}
