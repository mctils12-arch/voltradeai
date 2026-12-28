// How long a provider is left alone after a failed request. Moved here from
// sweepFailover.ts on 2026-12-27 (which still exports it), so that the shared
// send lane (lane.ts) and the paths that use it read one rule and no import
// goes in a circle. Pure.

export const FAILOVER_BACKOFF_BASE_MS = 30_000;
export const FAILOVER_BACKOFF_MAX_MS = 15 * 60_000;
/** 401/403: the provider is refusing this server, not having a bad minute */
export const FAILOVER_REFUSED_BACKOFF_MS = 30 * 60_000;

/** Backoff after the n-th failure in a row (n >= 1). */
export function failoverBackoffMs(status: number, failures: number, retryAfterMs: number | null): number {
  if (status === 401 || status === 403) return Math.max(FAILOVER_REFUSED_BACKOFF_MS, retryAfterMs ?? 0);
  const own = Math.min(FAILOVER_BACKOFF_MAX_MS, FAILOVER_BACKOFF_BASE_MS * 2 ** Math.max(0, failures - 1));
  return Math.max(own, retryAfterMs ?? 0);
}
