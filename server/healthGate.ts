/**
 * healthGate.ts — the ONE place that decides which HTTP code /api/health
 * returns. Pure (node:test safe — no sqlite, no fs, no network).
 *
 * WHY THIS MODULE EXISTS (KNOWN BROKEN #41, the 2026-09-10 -> 2026-09-16
 * five-day outage — full account in research/open_questions.md):
 *
 * /api/health answers TWO different questions with one payload:
 *   - to a human / the DAILY routine: "is anything wrong?" -> `status`
 *   - to Railway: "may this container serve traffic?" -> the HTTP code
 *     (railway.json, FROZEN: healthcheckPath=/api/health, timeout 60s —
 *     a non-2xx answer FAILS the deploy and the new container never
 *     takes over).
 *
 * Until 2026-09-16 the handler mapped ANY `status !== "ok"` to HTTP 503,
 * so every alarm that is genuinely worth raising (liveness dark, Alpaca
 * unreachable, scanner back-off, a licensing warning) was also a veto on
 * every future deploy. The 2026-08-12 feed dead-air alarm took the site
 * down for ~15 minutes that way (OPS GOTCHAS, open_questions.md) and was
 * exempted by hand; the LIVENESS ALARM was not. On 2026-09-10 the
 * drawdown kill switch latched (persisted on the volume, restored on
 * every boot, by design), the loop went dark, the liveness alarm flipped
 * `status` to "degraded" after 2 market hours, and from that moment every
 * fresh container — 30 merged PRs' worth over 5 days — answered Railway's
 * probe with 503 and was rejected. The site stayed at Railway's 502 edge
 * fallback the whole time while every session re-confirmed "still down".
 * A monitoring signal must never be able to veto the deploy that would
 * fix it.
 *
 * THE CONTRACT: the HTTP code reflects ONLY whether this container can
 * serve HTTP — the process is up and its database opens. Everything else
 * (broker, python engine, trading-loop liveness, scanner, feeds,
 * licensing) reports INSIDE the payload, keeps flipping `status` to
 * "degraded" exactly as before (CLAUDE.md Amendment 1: the loop going
 * dark IS a degraded state on /api/health — that is unchanged), and never
 * touches the HTTP code. `serving` in the payload makes the split visible
 * to anyone reading it.
 *
 * Adding a check to SERVING_CHECKS is a deploy-gate change: it must be a
 * condition under which the container genuinely cannot answer requests
 * AND under which a restart is a plausible remedy. A provider outage
 * satisfies neither.
 */

export const SERVING_CHECKS = ["server", "database"] as const;

export interface HealthCheckBlock {
  status?: string;
  [k: string]: unknown;
}

export interface HealthPayload {
  status: string;
  checks: Record<string, HealthCheckBlock | undefined>;
  [k: string]: unknown;
}

export interface ServingVerdict {
  /** true -> HTTP 200; false -> HTTP 503 (Railway rejects the container). */
  ok: boolean;
  /** the checks that decide the HTTP code — nothing else does */
  gates: string[];
  /** which of those gates is currently not "ok" (empty when serving) */
  failing: string[];
  /** printed so a reader of the payload learns the contract without the source */
  note: string;
}

export const SERVING_NOTE =
  "HTTP code reflects only whether this container can serve traffic (the " +
  "checks in `gates`); `status` carries every alarm and never gates the deploy";

export function servingVerdict(payload: HealthPayload): ServingVerdict {
  const failing = SERVING_CHECKS.filter((name) => payload.checks?.[name]?.status !== "ok");
  return {
    ok: failing.length === 0,
    gates: [...SERVING_CHECKS],
    failing: [...failing],
    note: SERVING_NOTE,
  };
}

export function healthHttpCode(payload: HealthPayload): 200 | 503 {
  return servingVerdict(payload).ok ? 200 : 503;
}

// ── HOW LONG THE ANSWER MAY TAKE (2026-12-15, KNOWN BROKEN #67) ─────────────
// The contract above says the HTTP CODE depends only on the serving checks.
// Until 2026-12-15 the TIME to answer still depended on the non-serving ones:
// the handler awaited the Alpaca account read (its own limit: 15 s) and a
// Python start (5 s) before it wrote a byte. Railway's probe does not wait
// that long. On 2026-12-15 a fresh container was listening 7 s after it
// started and no probe was answered in the 60 s window; the deploy failed,
// and because the volume lets only one container run, the old one had
// already been stopped: the site answered 502 for 8 minutes until a person
// redeployed. Measured on the built bundle with the account read made to
// hang: every /api/health took 15.1 s.
//
// THE RULE: a non-serving check gets HEALTH_CHECK_DEADLINE_MS to answer. Past
// it the check reports "error" with the detail below (so `status` still reads
// "degraded", exactly as a failed read does) and the handler moves on. The
// underlying call is not cancelled here; it ends on its own limit.

export const HEALTH_CHECK_DEADLINE_MS = 3_000;

export function healthDeadlineDetail(what: string, ms: number = HEALTH_CHECK_DEADLINE_MS): string {
  return `${what}: no answer within ${ms / 1000} s (the health answer does not wait longer for a non-serving check)`;
}

/** Resolves or rejects with `p`, or rejects with healthDeadlineDetail after `ms`, whichever is first. */
export function withHealthDeadline<T>(p: Promise<T>, what: string, ms: number = HEALTH_CHECK_DEADLINE_MS): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const t = setTimeout(() => reject(new Error(healthDeadlineDetail(what, ms))), ms);
    p.then(
      (v) => { clearTimeout(t); resolve(v); },
      (e) => { clearTimeout(t); reject(e); },
    );
  });
}
