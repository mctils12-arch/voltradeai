// dtccSourceDays.ts — the one line the DTCC swaps page says about which
// vendor files the archive has read (server/dtccSwaps.ts SOURCE-DAY LEDGER,
// 2026-11-25, open_questions.md (an2)). Each dated vendor file holds one
// day's events and no later file repeats them, so "N events archived" is only
// as complete as the list of files read. The line states that list's counts
// as the server holds them: nothing is inferred here.

import { dayWords } from "./dayWords";

export interface DtccSourceDaysSummary {
  enabled: boolean;
  floor: string;
  through: string | null;
  expected: number;
  read: number;
  unavailable: number;
  pending: number;
  refilledDays: number;
  refilledRows: number;
  lastRefilled: { date: string; at: string; newRows: number } | null;
  /** Vendor days older than the floor, read before the vendor's two-year
   *  limit took them (server/dtccSwaps.ts THE EDGE). Absent on an older server. */
  edge?: { enabled: boolean; days: number; rows: number; oldest: string | null; newest: string | null };
}

const n = (x: number) => x.toLocaleString("en-US");
const days = (x: number) => `${n(x)} ${x === 1 ? "day" : "days"}`;

/** How complete our saved daily files are, in one line. null when the server
 *  sent no summary or has not read a file yet. "Every" is said only when no
 *  day is waiting and none was refused. */
export function dtccSourceDaysLine(s: DtccSourceDaysSummary | null | undefined): string | null {
  if (!s || !s.through || !(s.expected > 0)) return null;
  const whole = s.pending === 0 && s.unavailable === 0;
  const parts: string[] = [whole
    ? `We have every daily file from ${dayWords(s.floor)} to ${dayWords(s.through)}.`
    : `We have the files for ${n(s.read)} of ${days(s.expected)} from ${dayWords(s.floor)} to ${dayWords(s.through)}.`];
  if (s.pending > 0) parts.push(`${days(s.pending)} ${s.pending === 1 ? "is" : "are"} still missing${s.enabled ? ", and we are filling them in" : ""}.`);
  if (s.unavailable > 0) parts.push(`DTCC did not provide ${days(s.unavailable)}.`);
  if (s.refilledDays > 0) parts.push(`${days(s.refilledDays)} came in late (${n(s.refilledRows)} reports).`);
  return parts.join(" ");
}

/** What was read just before DTCC removed it: it deletes a file two years
 *  after writing it. null when no such day has been read (or the server sent
 *  no edge block). */
export function dtccEdgeLine(s: DtccSourceDaysSummary | null | undefined): string | null {
  const e = s?.edge;
  if (!e || !(e.days > 0) || !e.oldest || !e.newest) return null;
  const span = e.oldest === e.newest ? dayWords(e.oldest) : `${dayWords(e.oldest)} to ${dayWords(e.newest)}`;
  return `DTCC removes a file two years after writing it. We saved ${days(e.days)} just before that: ${span}, ${n(e.rows)} reports.`
    + (e.enabled ? "" : " We are not saving more of these now.");
}
