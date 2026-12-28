// The values a caller sends to /api/v1 (2026-12-28). A value that can't be read
// answers 400 with the reason, instead of quietly becoming the default. A
// number outside its range is still brought into the range by its route and
// echoed in the answer. /api/v1/replay/window and /api/v1/disruptions check
// their own values (replayWindow.ts, disruptionEvents.ts).

type Query = Record<string, unknown>;

interface V1Check {
  numbers?: readonly string[];
  /** [from, to] pairs of YYYY-MM-DD days */
  days?: readonly (readonly [string, string])[];
  choices?: Readonly<Record<string, readonly string[]>>;
}

const FILED: V1Check = { numbers: ["days", "limit"], days: [["from", "to"], ["filed_from", "filed_to"]] };

export const V1_CHECKS: Readonly<Record<string, V1Check>> = {
  "/api/v1/tracks": { numbers: ["hours"] },
  "/api/v1/graph": { numbers: ["hops"] },
  "/api/v1/data/earnings-language-history": { numbers: ["days", "limit"], days: [["from", "to"]] },
  "/api/v1/data/13f-holdings-history": FILED,
  "/api/v1/data/insider-history": FILED,
  "/api/v1/data/appstore-rankings-history": { numbers: ["days"] },
  "/api/v1/data/github-activity-history": { numbers: ["weeks"] },
  "/api/v1/data/crop-conditions-history": { numbers: ["weeks"], choices: { commodity: ["CORN", "SOYBEANS"] } },
  "/api/v1/data/attention-history": { numbers: ["days"] },
  "/api/v1/data/cot-history": { numbers: ["weeks"] },
  "/api/v1/data/short-volume-history": { numbers: ["days"] },
  "/api/v1/data/fleet-utilization": { numbers: ["top"] },
  "/api/v1/data/flight-restrictions-history": { numbers: ["days"] },
};

const utcDay = (ms: number): string => new Date(ms).toISOString().slice(0, 10);

/** YYYY-MM-DD and a day that exists (2026-02-30 is not one). */
export function isDay(s: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(s)) return false;
  const ms = Date.parse(`${s}T00:00:00Z`);
  return Number.isFinite(ms) && utcDay(ms) === s;
}

/** The value sent, trimmed; null when it was left out or left empty. */
function sent(q: Query, name: string): string | null | { error: string } {
  const v = q[name];
  if (v === undefined) return null;
  if (typeof v !== "string") return { error: `${name} was sent more than once` };
  return v.trim() || null;
}

/** Why this query can't be answered, or null when every value in it can be read. */
export function queryProblem(check: V1Check, q: Query, nowMs: number): string | null {
  for (const name of check.numbers ?? []) {
    const v = sent(q, name);
    if (v === null) continue;
    if (typeof v !== "string") return v.error;
    if (!/^[+-]?\d+(\.\d+)?$/.test(v)) return `${name} must be a number`;
  }
  for (const [fromName, toName] of check.days ?? []) {
    const from = sent(q, fromName), to = sent(q, toName);
    for (const [name, v] of [[fromName, from], [toName, to]] as const) {
      if (v === null) continue;
      if (typeof v !== "string") return v.error;
      if (!isDay(v)) return `${name} must be a day written YYYY-MM-DD`;
    }
    if (typeof from !== "string") continue;
    if (typeof to === "string" && from > to) return `${fromName} must not be after ${toName}`;
    if (from > utcDay(nowMs)) return `${fromName} is in the future`;
  }
  for (const [name, allowed] of Object.entries(check.choices ?? {})) {
    const v = sent(q, name);
    if (v === null) continue;
    if (typeof v !== "string") return v.error;
    if (!allowed.includes(v.toUpperCase())) return `${name} must be ${allowed.join(" or ")}`;
  }
  return null;
}

/** The same question for a request path; an address with no entry above has nothing to check. */
export function v1QueryProblem(pathname: string, q: Query, nowMs = Date.now()): string | null {
  const p = pathname.toLowerCase().replace(/\/+$/, "");
  const check = V1_CHECKS[p.startsWith("/api/v1/tracks/") ? "/api/v1/tracks" : p];
  return check ? queryProblem(check, q, nowMs) : null;
}
