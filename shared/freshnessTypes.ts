// freshnessTypes.ts — the freshness table's row shape, declared once for both
// sides: server/freshnessTable.ts builds rows of this shape (GET
// /api/data/freshness, /api/health) and client/src/lib/freshnessView.ts reads
// them. Types only, so nothing here runs on either side. (2026-12-16: the
// client had re-declared both types; one copy can no longer drift.)

export type FreshStatus = "fresh" | "late" | "stale" | "dead" | "idle" | "event" | "session" | "off";

export interface FreshRow {
  id: string;
  group: "archive" | "faa" | "job" | "dataset" | "serving" | "imagery";
  label: string;
  newest: string | null;
  cadence_h: number | null;
  age_h: number | null;
  status: FreshStatus;
  note: string | null;
  /** words shown in place of the status's own ("waiting on clouds") */
  status_text?: string;
  /** the note is the point of the row: shown under its name, problem or not */
  explain?: boolean;
}
