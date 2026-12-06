// freshnessView.ts — the Data quality panel's reading of the freshness table
// (GET /api/data/freshness, server/freshnessTable.ts; the same table
// /api/health carries). Pure: types, labels and formatting only.

export type FreshStatus = "fresh" | "late" | "stale" | "dead" | "idle" | "event" | "session" | "off";
export interface FreshRow {
  id: string;
  group: "archive" | "faa" | "job";
  label: string;
  newest: string | null;
  cadence_h: number | null;
  age_h: number | null;
  status: FreshStatus;
  note: string | null;
}
export interface FreshnessTable {
  evaluated_at: string;
  status: "ok" | "degraded" | "unknown";
  counts: Record<FreshStatus, number>;
  not_fresh: string[];
  rows: FreshRow[];
  missing_inputs: string[];
  rules: string;
}

export const FRESH_ALARM: readonly FreshStatus[] = ["dead", "stale", "late"];
/** summary order: the alarms first, then the rest */
export const FRESH_ORDER: readonly FreshStatus[] = ["dead", "stale", "late", "idle", "fresh", "off", "event", "session"];

export const FRESH_LABEL: Record<FreshStatus, string> = {
  fresh: "fresh", late: "late", stale: "stale", dead: "no record", idle: "not loaded",
  event: "on events", session: "session-run", off: "out of season",
};
export const FRESH_COLOR: Record<FreshStatus, string> = {
  fresh: "var(--accent-green)",
  late: "var(--accent-orange)",
  stale: "var(--accent-red)",
  dead: "var(--accent-red)",
  idle: "var(--text-tertiary)",
  event: "var(--text-tertiary)",
  session: "var(--text-tertiary)",
  off: "var(--text-tertiary)",
};
export const FRESH_GROUP_LABEL: Record<FreshRow["group"], string> = { archive: "archive", faa: "FAA cycle", job: "scheduled job" };

/** an age or a cadence in hours, read at a glance */
export function fmtHours(h: number | null): string {
  if (h == null || !Number.isFinite(h)) return "—";
  if (h < 1) return `${Math.max(1, Math.round(h * 60))} min`;
  if (h < 48) return `${Math.round(h * 10) / 10} h`;
  return `${Math.round((h / 24) * 10) / 10} d`;
}

export function fmtCadence(h: number | null): string {
  return h == null ? "—" : `every ${fmtHours(h)}`;
}

/** "2026-12-06 20:12 UTC" */
export function fmtUtc(iso: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (!Number.isFinite(d.getTime())) return "—";
  return `${d.toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

/** "1 stale · 2 late · 62 fresh · …" — non-zero counts in FRESH_ORDER */
export function freshnessSummary(t: FreshnessTable): string {
  return FRESH_ORDER.filter((s) => (t.counts[s] ?? 0) > 0).map((s) => `${t.counts[s]} ${FRESH_LABEL[s]}`).join(" · ");
}

/** Rows shown before "show all": every alarm, then the rest in the table's
 *  own order, up to `n` (never fewer than the alarms). */
export function shownFreshRows(t: FreshnessTable, all: boolean, n = 12): FreshRow[] {
  if (all) return t.rows;
  const alarms = t.rows.filter((r) => FRESH_ALARM.includes(r.status));
  const rest = t.rows.filter((r) => !FRESH_ALARM.includes(r.status));
  return [...alarms, ...rest.slice(0, Math.max(0, n - alarms.length))];
}
