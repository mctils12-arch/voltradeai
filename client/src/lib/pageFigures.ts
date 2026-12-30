// Small rules that data pages use to say a figure truthfully. Pure and tested.
// Each was a wrong or misleading figure on the live site on 2026-12-27.

/** A change as a whole number with its sign. A change that rounds to nothing
 *  is "0", never "-0" or "+0". */
export function signedWhole(n: number): string {
  const r = Math.round(n);
  return r === 0 ? "0" : `${r > 0 ? "+" : ""}${r}`;
}

/** FINRA writes no days-to-cover figure above this one: thousands of rows carry
 *  exactly 999.99, some of them for stocks that would take 1,500 days. */
export const DAYS_TO_COVER_CAP = 999.99;
export const daysToCoverText = (n: number): string =>
  n >= DAYS_TO_COVER_CAP ? "1,000 or more" : n.toFixed(1);

// ── swaps: the source's name field ─────────────────────────────────────────

const CLASS_WORDS = "COM|COMMON|STOCK|STK|SPONSORED|SPON|UNSPONSORED|SPD|ADS|ADR|ADRS|ORD|ORDINARY|SHS|SHARES|SHARE|SH|UNIT|UNITS|NEW|CAP|CAPITAL|VTG|VOTING|NON|NPV|DEPOSITARY|AMERICAN|REPSTG|(?:CL|CLASS|SER|SERIES)(?: [A-Z0-9])?";
const CLASS_ONLY = new RegExp(`^(?:(?:${CLASS_WORDS})(?: |$))+$`);

/** Whether the source gave only a share class ("COM", "SPONSORED ADS",
 *  "CL A") where the name of the stock belongs. */
export const isShareClassOnly = (name: string): boolean =>
  CLASS_ONLY.test(name.toUpperCase().replace(/[^A-Z0-9]+/g, " ").trim());

/** The stock or fund of one swap report. Where the source gives no issuer the
 *  identifier stands in for it, with the share class behind it. */
export function underlierLabel(name: string | null | undefined, id: string): string {
  const n = (name ?? "").trim();
  if (!n) return id ? `${id} (no name given)` : "—";
  return isShareClassOnly(n) && id ? `${id} (${n} shares, issuer not named)` : n;
}

// ── economy figures: a spread and the two rates it is made of ──────────────

const SPREAD_LEGS: Record<string, [string, string]> = { T10Y2Y: ["DGS10", "DGS2"], T10Y3M: ["DGS10", "DGS3MO"] };
interface DatedSeries { id: string; label: string; latest: { d: string } | null }

/** Why a spread tile does not equal the two yields beside it: they are for
 *  other days. "" when the days are the same or a series is missing. */
export function spreadDateNote(id: string, series: readonly DatedSeries[]): string {
  const legs = SPREAD_LEGS[id];
  const own = series.find((s) => s.id === id)?.latest?.d;
  if (!legs || !own) return "";
  const other = legs.map((l) => series.find((s) => s.id === l)?.latest?.d).filter((d): d is string => !!d && d !== own);
  if (!other.length) return "";
  const days = [...new Set(other)].sort().join(" and ");
  return `The yields it compares are shown for ${days}, so they don't subtract to this figure.`;
}

// ── 13F filings that report nothing ────────────────────────────────────────

interface FilingTotals {
  submissionType: string | null;
  entryTotal: number | null;
  valueTotal: number | null;
  holdings: ReadonlyArray<{ value: number | null; shares: number | null }> | null;
}

/** Why a filing lists no positions, or null when it lists some. A manager with
 *  nothing to report files one empty line worth $0, which is not a position.
 *  A 13F-NT is a notice that another manager reports the holdings. */
export function noHoldingsReason(f: FilingTotals): "notice" | "none" | null {
  if (/^13F-NT/i.test(f.submissionType ?? "")) return "notice";
  if ((f.holdings ?? []).some((h) => (h.value ?? 0) > 0 || (h.shares ?? 0) > 0)) return null;
  const worthNothing = f.valueTotal === 0 || (f.valueTotal == null && f.entryTotal === 0);
  return worthNothing && (f.entryTotal ?? 0) <= 1 ? "none" : null;
}

/** What an amended filing's figures are. Without this, one that only adds
 *  holdings reads as everything the manager owns. */
export function amendmentWords(f: { submissionType: string | null; amendmentType?: string | null }): string | null {
  if (!/\/A$/i.test(f.submissionType ?? "")) return null;
  if (/new holdings/i.test(f.amendmentType ?? "")) return "adds to an earlier filing, not all holdings";
  return /restatement/i.test(f.amendmentType ?? "") ? "replaces an earlier filing" : "changes an earlier filing";
}

// ── Treasury auctions ──────────────────────────────────────────────────────

interface AuctionKind { type: string; inflation_indexed?: boolean | null; floating_rate?: boolean | null }
export const isInflationProtected = (a: AuctionKind): boolean => a.inflation_indexed === true || a.type === "TIPS";

/** What was sold: "Note 10-Year, inflation-protected (more of an earlier issue)". */
export function auctionLabel(a: AuctionKind & { term: string | null; reopening: boolean | null }): string {
  const kind = isInflationProtected(a) ? ", inflation-protected" : a.floating_rate === true ? ", floating rate" : "";
  return `${a.type}${a.term ? ` ${a.term}` : ""}${kind}${a.reopening ? " (more of an earlier issue)" : ""}`;
}

/** The rate set at the sale and which kind it is. A sale without one says "n/a". */
export function auctionRateText(a: AuctionKind & { high_yield: number | null; high_discount_rate: number | null; /** floating rate notes: what is paid on top of the 13-week bill's rate */ high_discount_margin?: number | null }): string {
  if (a.high_yield != null) return `${a.high_yield.toFixed(3)}%${isInflationProtected(a) ? " real yield" : ""}`;
  if (a.high_discount_margin != null) return `${a.high_discount_margin.toFixed(3)}% over the 13-week bill`;
  return a.high_discount_rate != null ? `${a.high_discount_rate.toFixed(3)}% discount` : "n/a";
}

// ── world oil stocks: countries that stopped reporting ─────────────────────

const monthNumber = (p: string): number => {
  const m = /^(\d{4})-(\d{2})$/.exec(p);
  return m ? Number(m[1]) * 12 + Number(m[2]) : NaN;
};
export const OIL_STOCKS_CURRENT_MONTHS = 12;

/** Rows within twelve months of the newest month keep their order and are the
 *  ranking; the rest come after them, newest first. */
export function splitByMonthAge<T extends { period: string }>(rows: readonly T[], newest?: string): { current: T[]; older: T[] } {
  const last = newest ?? rows.reduce((mx, r) => (r.period > mx ? r.period : mx), "");
  const isCurrent = (r: T) => monthNumber(last) - monthNumber(r.period) <= OIL_STOCKS_CURRENT_MONTHS;
  return {
    current: rows.filter(isCurrent),
    older: rows.filter((r) => !isCurrent(r)).sort((a, b) => b.period.localeCompare(a.period)),
  };
}

// ── GPS interference over the Baltic ───────────────────────────────────────

interface GnssBand { band: string; candidate_k: number; candidate_n: number; elevated: boolean; expected_to_elevate: boolean }
const HEIGHT_WORDS: Record<string, string> = { cruise: "cruising", mid: "middle" };
const listWords = (w: string[]) => w.join(" and ");

/** What the heights in the table show, from the table's own figures. */
export function gnssResultLine(bands: readonly GnssBand[]): string {
  if (bands.some((b) => !b.expected_to_elevate && b.elevated)) {
    return "Rates are higher near the ground too, which a jammer would not cause, so we don't count this as a finding.";
  }
  const expected = bands.filter((b) => b.expected_to_elevate && HEIGHT_WORDS[b.band]);
  const yes = expected.filter((b) => b.elevated).map((b) => HEIGHT_WORDS[b.band]);
  const no = expected.filter((b) => !b.elevated).map((b) => HEIGHT_WORDS[b.band]);
  if (yes.length && !no.length) return `In the days read here the rate is higher at ${listWords(yes)} height.`;
  if (yes.length) return `In the days read here the rate is higher at ${listWords(yes)} height, but not at ${listWords(no)} height.`;
  return "In the days read here the rate is not clearly higher at those heights.";
}

/** Shares found when the pattern was tested on 2026-08-11 to 2026-08-14
 *  (datacore/signal_ladder.json, gnss_integrity_adsb). */
const GNSS_AUGUST_SHARE: Record<string, number> = { cruise: 15 / 414, mid: 12 / 277 };

/** The August shares beside today's, so that a fall shows as a fall. */
export function gnssSinceAugustLine(bands: readonly GnssBand[]): string {
  const parts = bands.filter((b) => GNSS_AUGUST_SHARE[b.band] !== undefined && b.candidate_n > 0)
    .map((b) => `${((b.candidate_k / b.candidate_n) * 100).toFixed(1)}% at ${HEIGHT_WORDS[b.band]} height (${(GNSS_AUGUST_SHARE[b.band] * 100).toFixed(1)}% in August 2026)`);
  return parts.length ? `The share of reports without GPS accuracy is now ${listWords(parts)}.` : "";
}
