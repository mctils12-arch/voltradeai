// PROVIDER EVENTS — one audit line per state change, never one per request
// (2026-12-06).
//
// WHY. On 2026-12-04, 16:30-18:00Z, GET /api/data/aircraft answered 502 to
// one browser 972 times ("aircraft feed unavailable: adsblol held by its
// daily quota | airplaneslive in backoff | adsbfi in backoff") while the
// worldwide feed kept answering 200, and NOTHING recorded that it happened:
// each path's backoff lived in a local variable and was said, at most, on the
// console. This module is where a provider's backoff, on any path, becomes a
// line in the persistent audit log when it STARTS and when it ENDS, and where
// /api/health reads each provider's current backoff state.
//
// Transitions only:
//   - noteBackoff(provider, path, ...): the first failure writes
//     "<provider> entered backoff"; later failures while it lasts only move
//     the numbers (until, failures);
//   - noteRecovered(provider, path): the first success after it writes
//     "<provider> left backoff"; a success with no backoff writes nothing;
//   - noteViewportOutage / noteViewportServed: the same for the viewport
//     route answering "unavailable" at all.
//
// No import: adsbGovernor.ts, routes.ts and the feed modules all load it. The
// audit writer is injected by routes.ts (as providerCompliance.ts's is);
// without one (tests, a boot in progress) the line goes to the console only.

type AuditWriter = (type: string, message: string) => void;
let auditWriter: AuditWriter | null = null;
/** the audit-log type every line of this module carries */
export const PROVIDER_AUDIT_TYPE = "AIRCRAFT-PROVIDER";

export function setProviderAuditWriter(w: AuditWriter | null): void {
  auditWriter = w;
}

/** One line: console and, when a writer is wired, the audit log. Never throws. */
export function providerAudit(message: string): void {
  const m = message.slice(0, 500);
  console.error(`[aircraft-provider] ${m}`);
  providerAuditWrite(m);
}

/** The audit log only (the caller has already said it on the console). An
 *  audit failure is said and never breaks a feed. */
export function providerAuditWrite(message: string): void {
  try {
    auditWriter?.(PROVIDER_AUDIT_TYPE, message.slice(0, 500));
  } catch (e) {
    console.error("[aircraft-provider] audit write failed:", e instanceof Error ? e.message : String(e));
  }
}

export interface BackoffState {
  provider: string;
  path: string;
  in_backoff: boolean;
  /** when the current backoff ends (ms); null when none */
  until: number | null;
  /** failures in a row on this path */
  failures: number;
  /** when it started (ms) */
  since: number | null;
  /** the last failure, in a few words ("403", "429", "timeout") */
  last_error: string | null;
  /** how many times this path has entered backoff since boot */
  entered_total: number;
}

const states = new Map<string, BackoffState>();
const keyOf = (provider: string, path: string) => `${provider}|${path}`;
function stateOf(provider: string, path: string): BackoffState {
  const k = keyOf(provider, path);
  let s = states.get(k);
  if (!s) {
    s = { provider, path, in_backoff: false, until: null, failures: 0, since: null, last_error: null, entered_total: 0 };
    states.set(k, s);
  }
  return s;
}

/** A request on `path` to `provider` failed and the path now waits until
 *  `untilMs`. Writes ONE line when the backoff starts; nothing while it lasts. */
export function noteBackoff(provider: string, path: string, untilMs: number, error: string | null, now: number = Date.now()): void {
  const s = stateOf(provider, path);
  s.failures++;
  s.until = untilMs;
  s.last_error = error ? String(error).slice(0, 120) : s.last_error;
  if (s.in_backoff) return;
  s.in_backoff = true;
  s.since = now;
  s.entered_total++;
  const wait = Math.max(0, Math.ceil((untilMs - now) / 1000));
  providerAudit(`${provider} entered backoff on the ${path} path: ${s.last_error ?? "request failed"}; not asked for ${wait} s`);
}

/** A request on `path` to `provider` succeeded. Writes ONE line if it ends a backoff. */
export function noteRecovered(provider: string, path: string, now: number = Date.now()): void {
  const s = states.get(keyOf(provider, path));
  if (!s || !s.in_backoff) return;
  const lasted = s.since == null ? 0 : Math.max(0, Math.round((now - s.since) / 1000));
  providerAudit(`${provider} left backoff on the ${path} path after ${lasted} s and ${s.failures} failed request(s)`);
  s.in_backoff = false;
  s.until = null;
  s.failures = 0;
  s.since = null;
}

/** Every (provider, path) that has ever backed off, with its state now. A
 *  backoff whose time has run out but that no success has ended yet still
 *  reads in_backoff: the next request decides. */
export function providerBackoffStates(): BackoffState[] {
  return Array.from(states.values()).map((s) => ({ ...s }));
}

// ── the viewport route answering "unavailable" ───────────────────────────

const outage = { active: false, since: 0, refused: 0, total: 0, last: null as string | null };

/** The viewport route could not answer live (every provider held, in backoff
 *  or failing). ONE line when it starts; each later one is only counted.
 *  `served` says whether last-known rows went out instead of a 502. */
export function noteViewportOutage(detail: string, served: "held rows" | "cached rows" | "502", now: number = Date.now()): void {
  outage.refused++;
  outage.last = detail.slice(0, 300);
  if (outage.active) return;
  outage.active = true;
  outage.since = now;
  outage.total++;
  providerAudit(`viewport aircraft feed unavailable (answering with ${served}): ${outage.last}`);
}

/** The viewport route answered live again. ONE line if it ends an outage. */
export function noteViewportServed(now: number = Date.now()): void {
  if (!outage.active) return;
  const lasted = Math.max(0, Math.round((now - outage.since) / 1000));
  providerAudit(`viewport aircraft feed answering again after ${lasted} s; ${outage.refused} request(s) got no live answer meanwhile`);
  outage.active = false;
  outage.refused = 0;
}

export function viewportOutageState(now: number = Date.now()) {
  return {
    active: outage.active,
    since: outage.active ? outage.since : null,
    for_s: outage.active ? Math.max(0, Math.round((now - outage.since) / 1000)) : 0,
    requests_without_live_answer: outage.active ? outage.refused : 0,
    outages_total: outage.total,
    last_detail: outage.last,
  };
}

/** tests */
export function resetProviderEvents(): void {
  states.clear();
  outage.active = false;
  outage.since = 0;
  outage.refused = 0;
  outage.total = 0;
  outage.last = null;
}
