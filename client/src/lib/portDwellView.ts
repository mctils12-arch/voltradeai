// portDwellView.ts — pure helpers for the port-dwell dedicated /data page
// (client/src/pages/portDwell.tsx). Same split as nrcReactorStatus.ts: the
// sort/filter logic gets a real behavioral unit test, the page component
// stays presentation-only.
//
// Data source: server/portDwell.ts's computePortDwellAsync output, served
// live at /api/data/portdwell (`ports` field). GATE 1 (DATA) passed
// 2026-09-02 for the port-presence reader (datacore/signal_ladder.json,
// port_dwell_maritime_transit) — the dwell-anomaly-vs-forward-returns
// SIGNAL hypothesis stays gate-2-locked (still accumulating weekly
// snapshots, datacore/port_dwell_weekly.json). This view is RAW display
// only: no predictive claim, per-vessel anomaly flags are the 3x-median
// rule already computed server-side (server/portDwell.ts's ANOMALY_FACTOR),
// not a new claim invented here.

import { fmtDateTime } from "./timeDisplay";
import { dayWords } from "./dayWords";

export interface PortAnomalyExample {
  mmsi: string;
  name?: string;
  dwell_h: number;
  median_h: number;
}

export interface PortDwellPortRow {
  id: string;
  name: string;
  lat: number;
  lon: number;
  visits_completed: number;
  unique_vessels: number;
  in_port_now: number;
  /** false: no ship position from this port lately, so in_port_now says nothing */
  in_port_known?: boolean;
  last_position_at?: string | null;
  dwell_median_h: number | null;
  dwell_p90_h: number | null;
  dwell_max_h: number | null;
  anomaly_count: number;
  anomaly_examples: PortAnomalyExample[];
}

export type PortDwellFilter = "all" | "active" | "anomaly";

// Busiest-first: in_port_now (what's happening right now) outranks
// visits_completed (historical activity within the window), then name for
// a stable, readable order. Never mutates the input array.
export function sortPortsByActivity<T extends { in_port_now: number; visits_completed: number; name: string }>(
  ports: T[],
): T[] {
  return ports.slice().sort((a, b) => {
    if (a.in_port_now !== b.in_port_now) return b.in_port_now - a.in_port_now;
    if (a.visits_completed !== b.visits_completed) return b.visits_completed - a.visits_completed;
    return a.name.localeCompare(b.name);
  });
}

export function filterPorts<T extends { in_port_now: number; anomaly_count: number }>(
  ports: T[],
  filter: PortDwellFilter,
): T[] {
  if (filter === "active") return ports.filter((p) => p.in_port_now > 0);
  if (filter === "anomaly") return ports.filter((p) => p.anomaly_count > 0);
  return ports;
}

export function totalAnomalies<T extends { anomaly_count: number }>(ports: T[]): number {
  return ports.reduce((sum, p) => sum + p.anomaly_count, 0);
}

/** Finished visits a port needs before one of them can be called long
 *  (server/portDwell.ts MIN_VISITS_FOR_ANOMALY). */
export const LONG_STAY_MIN_VISITS = 10;
type PortStays = Pick<PortDwellPortRow, "name" | "visits_completed" | "anomaly_count">;
const canJudgeStays = (p: Pick<PortStays, "visits_completed">): boolean => p.visits_completed >= LONG_STAY_MIN_VISITS;

/** The long-stay cell: a dash is "can't tell", 0 is "none". */
export const longStayText = (p: Omit<PortStays, "name">): string =>
  p.anomaly_count > 0 || canJudgeStays(p) ? String(p.anomaly_count) : "—";

/** What the list below the table holds. Only finished visits are measured, so
 *  a ship that is still in port is never on it. */
export function longStaysLine(p: PortStays): string {
  return `Long stays at ${p.name}: finished visits that lasted at least three times as long as is typical for this port. Ships still in port are not counted.`;
}

/** Why a port's list of long stays is empty. */
export function noLongStaysLine(p: PortStays): string {
  if (canJudgeStays(p)) return "None of the finished visits to this port was a long stay.";
  const n = p.visits_completed;
  return `${n === 0 ? "No visit has finished" : n === 1 ? "Only 1 visit has finished" : `Only ${n} visits have finished`} here, and we need ${LONG_STAY_MIN_VISITS} to tell which stays are long.`;
}

/** Why a filter leaves no port. `note` is portCountNote's line. */
export function noPortsLine(filter: PortDwellFilter, ports: readonly PortStays[], note: string): string {
  if (filter === "active") return note || "No ship is in any of these ports right now.";
  return ports.some(canJudgeStays)
    ? "No finished visit to these ports was a long stay."
    : `No port has the ${LONG_STAY_MIN_VISITS} finished visits yet that we need to tell which stays are long.`;
}

/** The server names a few ships only: "These are the 3 longest of 8." */
export const longestShownLine = (shown: number, total: number): string =>
  shown > 0 && shown < total ? `${shown === 1 ? "This is the longest" : `These are the ${shown} longest`} of ${total}.` : "";

/** When the figures were worked out; "" when the server did not say. */
export function workedOutLine(iso: string | null | undefined): string {
  const t = iso ? Date.parse(iso) : NaN;
  return Number.isFinite(t) ? `Worked out ${dayWords(fmtDateTime(t))}.` : "";
}

type PortNow = Pick<PortDwellPortRow, "in_port_now" | "in_port_known" | "last_position_at">;

/** Whether the count of ships in port means anything. An answer saved by an
 *  older server does not say; there a 0 is taken as not known, never as empty. */
export const inPortKnown = (p: PortNow): boolean => p.in_port_known ?? p.in_port_now > 0;
export const inPortText = (p: PortNow): string => (inPortKnown(p) ? String(p.in_port_now) : "not available");

/** Why ports show no count; "" when every port has one. */
export function portCountNote(ports: readonly PortNow[]): string {
  const silent = ports.filter((p) => !inPortKnown(p));
  if (!silent.length) return "";
  if (silent.length < ports.length) {
    return `The count of ships in port now isn't available for ${silent.length} of the ${ports.length} ports, because no ship position has reached us from there in the last hours.`;
  }
  const newest = silent.reduce((mx, p) => ((p.last_position_at ?? "") > mx ? p.last_position_at ?? "" : mx), "");
  return "The count of ships in port isn't available now, because no ship position is reaching us from these ports."
    + (newest ? ` The newest one is from ${dayWords(fmtDateTime(Date.parse(newest)))}.` : "")
    + " Visits and stays cover the positions we did receive.";
}

/** The server's own honesty note, said for a reader: the same facts (lower bounds, thin history, no forecast) without
 *  the working words. The number of visits comes from the server's text; a text this does not know passes through. */
export function dwellCaveatText(caveat: string | null | undefined): string | undefined {
  const text = String(caveat ?? "").trim();
  if (!text) return undefined;
  const min = /below (\d+) completed calls per port/.exec(text)?.[1];
  if (!min || !/lower bounds/.test(text) || !/began 2026-07-03/.test(text)) return text;
  return "Counted from the ship positions we have received ourselves since Jul 3, 2026. " +
    "A stay can be longer than shown: when a ship's signal drops out, one visit counts as two shorter ones. " +
    `Unusually long stays are only pointed out once a port has ${min} finished visits. This is a reported reading, not a forecast.`;
}
