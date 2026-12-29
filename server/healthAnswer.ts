/**
 * healthAnswer.ts: which of the two /api/health answers a request gets. Pure.
 *
 * Everyone gets the short one: the status, the running version, and whether the
 * bot is running. The full one, with every check, is for the signed-in owner and
 * for the operator's read-only checks (x-diag-token, diag.ts).
 *
 * The HTTP code is not decided here and is the same for both: healthGate.ts does
 * that from the full checks, so Railway's own probe, which sends nothing, reads
 * what it always read. The hourly history (pipelineHealthHistory.ts) is written
 * by the handler from the full checks too, whoever asked.
 */
import type { HealthPayload } from "./healthGate";

export interface ShortHealth {
  timestamp: unknown;
  /** "ok" or "degraded", the same word as in the full answer */
  status: string;
  server_version: string;
  /** trading loop on and no kill switch, on the server's side or the engine's */
  bot_running: boolean;
}

/** Is the bot running, by the full answer's own bot check? */
export function botRunning(full: HealthPayload): boolean {
  const bot = full.checks.bot;
  const engine = bot?.engineKill as { status?: string } | undefined;
  return bot?.status === "active" && engine?.status !== "latched";
}

export function shortHealth(full: HealthPayload, version: string): ShortHealth {
  return { timestamp: full.timestamp, status: full.status, server_version: version, bot_running: botRunning(full) };
}

/** The answer to send: the full checks with the same two fields added, or the short one alone. */
export function healthAnswer(full: HealthPayload, version: string, trusted: boolean): ShortHealth | (HealthPayload & ShortHealth) {
  const short = shortHealth(full, version);
  return trusted ? { ...full, ...short } as HealthPayload & ShortHealth : short;
}
