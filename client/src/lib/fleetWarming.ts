// What the fleet-utilization page and its /data map row say about the
// server's answer (2026-12-09, cold-scan [REPAIR]). The server builds the
// fleet series in the background after a restart and answers 503 +
// Retry-After with `warming_up: true` until the first archive pass finishes.
// That is said in words, with when the client will ask again — never a
// spinner that never ends, never an empty table read from an error body.
// Pure: the page and the row pass in the status, the header and the body.

export const WARM_RETRY_S_DEFAULT = 60;
export const WARM_RETRY_S_MIN = 5;

export interface FleetWarmingBody {
  warming_up?: boolean;
  first_pass_due_at?: string | null;
}

export type FleetAnswer =
  | { kind: "warming"; retryS: number; dueAt: string | null }
  | { kind: "error"; status: number }
  | { kind: "ok" };

/** Classify one answer of /api/data/fleet-utilization. */
export function classifyFleetAnswer(status: number, retryAfter: string | null, body: FleetWarmingBody | null): FleetAnswer {
  if (status === 503 && body?.warming_up) {
    const n = Number(retryAfter);
    const retryS = Number.isFinite(n) && n > 0 ? Math.max(WARM_RETRY_S_MIN, Math.round(n)) : WARM_RETRY_S_DEFAULT;
    return { kind: "warming", retryS, dueAt: body.first_pass_due_at ?? null };
  }
  if (status < 200 || status >= 300) return { kind: "error", status };
  return { kind: "ok" };
}

/** HH:MM in the reader's locale. */
export const clockOf = (ms: number): string => new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

/** The page's line while the series is being built. The start time is named
 *  only when it is still ahead of the moment the page asked. */
export function fleetWarmingLine(w: { retryS: number; dueAt: string | null }, askedAtMs: number, clock = clockOf): string {
  const due = w.dueAt ? Date.parse(w.dueAt) : NaN;
  const start = Number.isFinite(due) && due > askedAtMs ? ` (the build starts at ${clock(due)})` : "";
  return `Building the fleet series from the aircraft archive after a server restart${start} — asked at ${clock(askedAtMs)}; asking again in ${w.retryS} s.`;
}

/** The map row's status note while the series is being built. */
export const FLEET_ROW_WARMING_NOTE = "building from the aircraft archive after a restart — asking again in 5 min";
