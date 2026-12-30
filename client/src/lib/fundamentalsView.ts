// fundamentalsView.ts — every word and number the Company fundamentals page
// (#/data/xbrl-fundamentals) shows, as pure functions of what the server
// sent (server/xbrlFrames.ts xbrlPublicView / xbrlCompanyView). The page
// only lays these out.

import { dayWords } from "./dayWords";

export interface FundamentalsRun {
  day: string; started: string; finished: string | null; status: string; detail: string;
  frames: { roster: number; read: number; not_published: number; failed: number };
  rows: { first: number; revised: number; dropped: number; refiled: number; backfill: number };
  companies: number;
}
export interface FundamentalsCoverage { tag: string; period: string; state: string; held: number; first: number; revised: number; dropped: number; backfill: boolean }
export interface FundamentalsRevision {
  seen: string; tag: string; period: string; cik: number; name: string | null; ticker: string | null; end: string;
  val: number | null; prev_val: number | null; unit: string; filing: string; prev_filing: string | null;
}
export interface FundamentalsConcept { tag: string; label: string; unit: string; kind: string }
export interface FundamentalsPayload {
  kind?: string; source?: string; attribution?: string; note?: string; warming_up?: boolean;
  concepts?: FundamentalsConcept[]; last_run?: FundamentalsRun | null; nights?: number;
  coverage?: FundamentalsCoverage[]; revisions?: FundamentalsRevision[];
}
export interface CompanyFact { tag: string; label: string; unit: string; period: string; end: string; val: number; filing: string }
export interface CompanyPayload { cik: number; name: string | null; loc: string | null; ticker: string | null; facts: CompanyFact[]; error?: string }

/** `CY2026Q3` -> "calendar Q3 2026"; `CY2026Q3I` -> "calendar Q3 2026 balance";
 *  `CY2025` -> "year 2025". The SEC files each company's own quarter under the
 *  calendar quarter it is nearest to, so this never says that the calendar
 *  quarter has ended: a quarter that closed on 30 November is in Q4. */
export function periodLabel(period: string): string {
  const q = /^CY(\d{4})Q([1-4])(I?)$/.exec(period);
  if (q) return `calendar Q${q[2]} ${q[1]}${q[3] ? " balance" : ""}`;
  const y = /^CY(\d{4})$/.exec(period);
  return y ? `year ${y[1]}` : period;
}

/** The company's own period, by the end date in its filing: "three months to
 *  2026-11-30", "balance on 2026-11-30", "year to 2026-09-30". */
export function periodWithEnd(period: string, end: string | null | undefined): string {
  if (!end) return periodLabel(period);
  if (/^CY\d{4}Q[1-4]I$/.test(period)) return `balance on ${dayWords(end)}`;
  if (/^CY\d{4}Q[1-4]$/.test(period)) return `three months to ${dayWords(end)}`;
  return /^CY\d{4}$/.test(period) ? `year to ${dayWords(end)}` : periodLabel(period);
}

/** Newest period first; within a quarter the three-month figure before the balance. */
export function periodOrder(period: string): number {
  const q = /^CY(\d{4})Q([1-4])(I?)$/.exec(period);
  if (q) return Number(q[1]) * 10 + Number(q[2]);
  const y = /^CY(\d{4})$/.exec(period);
  return y ? Number(y[1]) * 10 + 4.5 : 0; // a full year sorts just after its own fourth quarter
}

const STEPS: ReadonlyArray<[number, string]> = [[1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "K"]];

/** 404548000000 USD -> "$404.5B"; -3531000 -> "-$3.53M"; shares -> "14.53B shares". */
export function fmtAmount(val: number | null, unit: string): string {
  if (val === null || !Number.isFinite(val)) return "—";
  const abs = Math.abs(val);
  let body = abs.toLocaleString("en-US", { maximumFractionDigits: 0 });
  for (const [size, letter] of STEPS) {
    if (abs >= size) {
      const n = abs / size;
      body = `${n >= 100 ? n.toFixed(1) : n.toFixed(2)}${letter}`;
      break;
    }
  }
  if (unit === "USD") return `${val < 0 ? "-" : ""}$${body}`;
  return `${val < 0 ? "-" : ""}${body} ${unit}`;
}

/** The change from the number first held to the number held now, in percent
 *  of the first; null when the first was zero or either is missing. */
export function revisionPct(prev: number | null, now: number | null): number | null {
  if (prev === null || now === null || prev === 0) return null;
  return ((now - prev) / Math.abs(prev)) * 100;
}

export function fmtPct(p: number | null): string {
  if (p === null) return "—";
  const a = Math.abs(p);
  if (a > 0 && a < 0.005) { // would read 0.00%: show the first digit that is not a zero
    const small = a < 1e-6 ? "under 0.000001" : a.toFixed(Math.min(6, Math.ceil(-Math.log10(a))));
    return a < 1e-6 ? `${small}%` : `${p > 0 ? "+" : "-"}${small}%`;
  }
  const digits = a >= 10 ? 0 : a >= 1 ? 1 : 2;
  return `${p > 0 ? "+" : p < 0 ? "-" : ""}${a.toFixed(digits)}%`;
}

/** The two amounts of a change. When both round to the same words they are
 *  written in full, so that the change can be seen. */
export function amountPair(prev: number | null, now: number | null, unit: string): [string, string] {
  const a = fmtAmount(prev, unit), b = fmtAmount(now, unit);
  if (a !== b || prev === now || prev === null || now === null) return [a, b];
  const full = (v: number) => {
    const body = Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: 2 });
    return `${v < 0 ? "-" : ""}${unit === "USD" ? `$${body}` : `${body} ${unit}`}`;
  };
  return [full(prev), full(now)];
}

/** The record also holds entries where only the period's end date changed. The
 *  list is about numbers, so those are left out and counted. */
export function changedNumbers(revisions: readonly FundamentalsRevision[]): { changed: FundamentalsRevision[]; sameNumber: number } {
  const changed = revisions.filter((r) => r.val !== r.prev_val);
  return { changed, sameNumber: revisions.length - changed.length };
}

/** "3 h ago", "2 d ago": how old the last read is. */
export function ageLabel(iso: string | null | undefined, nowMs: number): string {
  const t = iso ? Date.parse(iso) : NaN;
  if (!Number.isFinite(t)) return "age unknown";
  const h = (nowMs - t) / 3_600_000;
  if (h < 1) return "under an hour ago";
  if (h < 48) return `${Math.floor(h)} h ago`;
  return `${Math.floor(h / 24)} d ago`;
}

export type LookupProblem = "none" | "tickers" | "error";
/** Why a company search showed nothing. "No match" is a fact about the company,
 *  so it is said only when the server really looked. */
export function lookupProblem(status: number, body: unknown): LookupProblem {
  if (status === 404) return "none";
  const reason = (body as { reason?: unknown } | null)?.reason;
  return status === 503 && reason === "ticker_list" ? "tickers" : "error";
}
export const LOOKUP_WORDS: Record<LookupProblem, string> = {
  none: "No company matches that ticker or CIK.",
  tickers: "We can't look up tickers right now, because the SEC's list of tickers didn't load. The company's SEC number (CIK) still works.",
  error: "The search didn't load. It may be a short outage.",
};

/** One sentence on the last read, with its age. Says so when it was not a full read. */
export function runLine(p: FundamentalsPayload, nowMs: number): string {
  const r = p.last_run;
  if (!r) return "No read has run yet. The first one runs tonight between 02:00 and 05:00 ET.";
  const when = `Last read ${dayWords(r.day)} (${ageLabel(r.finished ?? r.started, nowMs)})`;
  if (r.status === "skipped_low_disk") return `The read on ${dayWords(r.day)} (${ageLabel(r.finished ?? r.started, nowMs)}) did not run, because our server was short of storage space.`;
  if (r.status === "refused") return `${when} was stopped: SEC refused the request. ${r.frames.read} of ${r.frames.roster} tables were read.`;
  const tables = `${r.frames.read} of ${r.frames.roster} tables read`
    + (r.frames.not_published ? `, ${r.frames.not_published} not published by SEC yet` : "")
    + (r.frames.failed ? `, ${r.frames.failed} failed and will be read again tonight` : "");
  return `${when}: ${tables}. ${r.companies.toLocaleString("en-US")} companies on record.`;
}

/** What the last night added, in words. */
export function changeLine(p: FundamentalsPayload): string {
  const r = p.last_run;
  if (!r) return "";
  const live = r.rows.first - r.rows.backfill;
  if (r.rows.backfill > 0 && live === 0 && r.rows.revised === 0) {
    return `That read was the starting copy: ${r.rows.backfill.toLocaleString("en-US")} numbers already published before recording began. Their dates say when we started, not when they were filed.`;
  }
  const parts = [`${live.toLocaleString("en-US")} new numbers`, `${r.rows.revised.toLocaleString("en-US")} changed`];
  if (r.rows.dropped) parts.push(`${r.rows.dropped.toLocaleString("en-US")} removed by SEC`);
  return `That night: ${parts.join(", ")}.`;
}

/** A null count means that the last read did not get the item, which is not a count of 0. */
export interface ConceptRow { tag: string; label: string; newestPeriod: string | null; companies: number | null; added: number | null; revised: number | null }

/** One line per concept: companies in its newest published quarter, and what
 *  last night added or changed across all its periods (the starting copy is
 *  not counted as added). An item that the last read did not get has no counts. */
export function conceptRows(p: FundamentalsPayload): ConceptRow[] {
  const cov = p.coverage ?? [];
  return (p.concepts ?? []).map((c) => {
    const mine = cov.filter((f) => f.tag === c.tag);
    const quarters = mine.filter((f) => /Q[1-4]I?$/.test(f.period) && f.state === "read" && f.held > 0)
      .sort((a, b) => periodOrder(b.period) - periodOrder(a.period));
    // the quarter in progress holds a handful of early reporters; show the newest quarter that is at least half as full as the fullest
    const fullest = quarters.reduce((m, f) => Math.max(m, f.held), 0);
    const shown = quarters.find((f) => f.held >= fullest / 2) ?? null;
    const got = mine.filter((f) => f.state !== "failed");
    // no filled quarter is a real 0 only when every quarter was asked for and answered
    const askedQuarters = mine.filter((f) => /Q[1-4]I?$/.test(f.period));
    const none = askedQuarters.length > 0 && askedQuarters.every((f) => f.state !== "failed") ? 0 : null;
    return {
      tag: c.tag, label: c.label, newestPeriod: shown ? shown.period : null, companies: shown ? shown.held : none,
      added: got.length ? got.reduce((n, f) => n + (f.backfill ? 0 : f.first), 0) : null,
      revised: got.length ? got.reduce((n, f) => n + f.revised, 0) : null,
    };
  });
}

export const countText = (n: number | null): string => (n === null ? "—" : n.toLocaleString("en-US"));

/** What the dashes in the table mean; "" when every item has its counts. */
export function missingCountsLine(rows: readonly ConceptRow[], anyRead: boolean): string {
  if (!rows.some((r) => r.companies === null || r.added === null)) return "";
  return anyRead
    ? "A dash means that the last read didn't get that figure. It does not mean zero."
    : "A dash means that nothing is recorded yet. It does not mean zero.";
}

export interface FactRow { key: string; label: string; period: string; end: string; amount: string; filing: string }

/** A company's numbers, grouped by concept in the roster's order, newest period first. */
export function factRows(c: CompanyPayload, concepts: readonly FundamentalsConcept[]): FactRow[] {
  const order = new Map(concepts.map((k, i) => [k.tag, i] as const));
  return c.facts.slice().sort((a, b) => (order.get(a.tag) ?? 99) - (order.get(b.tag) ?? 99) || periodOrder(b.period) - periodOrder(a.period))
    .map((f) => ({ key: `${f.tag}/${f.period}`, label: f.label, period: periodLabel(f.period), end: f.end, amount: fmtAmount(f.val, f.unit), filing: f.filing }));
}

export function companyTitle(c: CompanyPayload): string {
  const name = c.name ?? `CIK ${c.cik}`;
  return c.ticker ? `${name} (${c.ticker})` : name;
}

export function conceptLabel(tag: string, concepts: readonly FundamentalsConcept[]): string {
  return concepts.find((c) => c.tag === tag)?.label ?? tag;
}
