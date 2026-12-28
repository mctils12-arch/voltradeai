// dtccNotional.ts — how the DTCC swaps page prints a notional and what it
// says about the ranking (server/dtccSwaps.ts DtccNotionalClass, 2026-11-27,
// open_questions.md (aq2)). The list ranks dollars only. The source writes a
// value at or above its dissemination cap as "250,000,000+"; the page prints
// it the same way. Everything the list leaves out is counted by the server
// and said here: nothing is inferred on the client.

import { listWords } from "./dataPageWords";

export interface DtccNotionalMix {
  usd: number;
  usd_capped: number;
  other_currency: number;
  over_cap_unmarked: number;
  blank: number;
}

const n = (x: number) => x.toLocaleString("en-US");

/** One table cell. A capped value keeps the source's "+"; a blank is not a zero. */
export function dtccNotionalText(amount: number | null, currency: string, capped?: boolean): string {
  if (amount == null) return "— (not reported)";
  return `${currency} ${amount.toLocaleString("en-US", { maximumFractionDigits: 0 })}${capped ? "+" : ""}`;
}

/** How the list is ordered and what it leaves out, in one line. null when the
 *  server sent no counts (an older server). */
export function dtccRankingLine(mix: DtccNotionalMix | null | undefined, capUsd?: number): string | null {
  if (!mix) return null;
  const parts: string[] = ["Ranked by amount in US dollars."];
  if (mix.usd_capped > 0) {
    parts.push(`An amount ending in + is ${capUsd && capUsd > 0 ? `${n(capUsd)} or more` : "at the source's limit"}, because the source does not publish the exact figure.`);
  }
  const out: string[] = [];
  if (mix.other_currency > 0) out.push(`${n(mix.other_currency)} in other currencies`);
  if (mix.over_cap_unmarked > 0) out.push(`${n(mix.over_cap_unmarked)} with an amount that looks like a placeholder`);
  if (mix.blank > 0) out.push(`${n(mix.blank)} with no amount`);
  if (out.length > 0) parts.push(`Not ranked: ${listWords(out)}.`);
  return parts.join(" ");
}

/** What the page says when the list is empty. "No reports" is said only when
 *  the server counted none; a day of other-currency reports is not that. */
export function dtccEmptyLine(usRows: number | null | undefined): string {
  if (usRows === 0) return "The newest file has no reports on US stocks.";
  if (typeof usRows === "number" && usRows > 0) {
    return `The newest file has ${n(usRows)} ${usRows === 1 ? "report" : "reports"} on US stocks, but none with an amount in US dollars that we can rank.`;
  }
  return "We have no reports to show from the newest file.";
}

/** The cap-mark record against the vendor days read (server/dtccCapMarks.ts,
 *  open_questions.md (bc1)). Absent on an older server. */
export interface DtccCapMarksSummary {
  enabled: boolean;
  days_read: number;
  recorded: number;
  owed: number;
  lost: number;
  lost_days: string[];
  capped_events: number;
}

const files = (x: number) => `${n(x)} ${x === 1 ? "file" : "files"}`;

/** What the archive knows about the cap mark on events it stored before the
 *  page could read it. null when the server sent no counts or has read no
 *  file. Says "all" only when nothing is owed and nothing was lost. */
export function dtccCapMarksLine(s: DtccCapMarksSummary | null | undefined): string | null {
  if (!s || !(s.days_read > 0)) return null;
  const complete = s.owed === 0 && s.lost === 0;
  const parts: string[] = [
    "Reports we saved before 2026-11-27 show no amount where the source wrote its highest one, the kind ending in +."
    + ` We have since marked which ones those are in ${complete ? `all ${files(s.days_read)}` : `${n(s.recorded)} of ${files(s.days_read)}`}`
    + ` (${n(s.capped_events)} ${s.capped_events === 1 ? "report" : "reports"}).`,
  ];
  if (s.owed > 0) parts.push(s.enabled ? `${files(s.owed)} still to go.` : `${files(s.owed)} will not be checked for now.`);
  if (s.lost > 0) {
    const named = s.lost_days.length > 0 && s.lost_days.length <= 4 ? ` (${s.lost_days.join(", ")})` : "";
    parts.push(`DTCC removed ${files(s.lost)} before we could check${named}, so on ${s.lost === 1 ? "that day" : "those days"} a missing amount can mean either.`);
  }
  return parts.join(" ");
}
