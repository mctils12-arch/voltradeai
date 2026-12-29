// Plain words for the map's cards (card audit 2026-12-28): one place that turns
// what a source writes in capitals, in raw timestamps or not at all into text a
// reader can take in. Nothing here adds a fact; it only rewords what the source gave.
//
// Hermetic: no React, no maplibre. `npx tsx --test client/src/lib/cardText.test.ts`.

import { fmtDateTime, type ClockOpts } from "./timeDisplay";

export interface KV { label: string; value: string }

// ── names a source writes in capitals ───────────────────────────────────────
/** Kept as written: company forms, countries, services, compass points, and the US water-district initials that hold a vowel. */
const KEEP = new Set(("LLC LP LLP PLC USA US UK UN EU BP CHS CVR CPI ONEOK CITGO SE NE ESE ENE NNE SSE WNW WSW NAS AFB ANG AFS NWS USAF USACE "
  + "MUD SUD MUA DPW PUD WCID PWSD FWSD PWA DWID MDWCA SAWS LCA DCWA BCWSA MWUA WUA GWA HCPUD WLSA NRA PA IL II III IV VI VII VIII IX XI XII XIII").split(" "));
/** Short words with no vowel that are words, not initials. */
const ABBREVIATION: Readonly<Record<string, string>> = {
  LTD: "Ltd", ST: "St", MT: "Mt", FT: "Ft", DR: "Dr", RD: "Rd", TWP: "Twp", GRP: "Grp", PTNRS: "Ptnrs", WTR: "Wtr", MTN: "Mtn", SPGS: "Spgs", CTR: "Ctr", HTS: "Hts", MGMT: "Mgmt",
};
const BRAND: Readonly<Record<string, string>> = { CONOCOPHILLIPS: "ConocoPhillips", EXXONMOBIL: "ExxonMobil", TOTALENERGIES: "TotalEnergies" };
const SMALL = new Set(["OF", "AND", "THE", "AT", "ON", "IN", "BY", "FOR", "TO"]);
/** In a name that is only partly in capitals, the short ones that are plainly words. */
const SHORT_WORD = new Set(["OF", "AND", "THE", "ST", "BAY", "SEA", "SAN", "NEW", "FT", "MT"]);

function wordCase(w: string, first: boolean): string {
  if (w.length < 2 || KEEP.has(w)) return w;
  if (BRAND[w]) return BRAND[w];
  if (ABBREVIATION[w]) return ABBREVIATION[w];
  if (!/[AEIOUY]/.test(w)) return w; // no vowel: initials
  if (!first && SMALL.has(w)) return w.toLowerCase();
  const cap = (s: string) => s.charAt(0) + s.slice(1).toLowerCase();
  if (/^MC[A-Z]{3,}$/.test(w)) return `Mc${cap(w.slice(2))}`;
  if (/^[DO]'[A-Z]{2,}/.test(w)) return `${w.slice(0, 2)}${cap(w.slice(2))}`;
  return cap(w);
}

/** "ALON USA ENERGY INC" -> "Alon USA Energy Inc". A name already in mixed case keeps its short capitals
 *  ("ATTU - 175 NM South of Attu, AK" -> "Attu - 175 NM South of Attu, AK"); one with no capitals run is untouched. */
export function titleCaseName(name: string | null | undefined): string {
  const s = String(name ?? "").replace(/\s+/g, " ").trim();
  if (!/[A-Z]{2}/.test(s)) return s;
  const mixed = /[a-z]{2}/.test(s);
  return s.replace(/[A-Z0-9][A-Z0-9'&/]*/g, (w, at: number) => {
    if (/[a-z]/.test(s.charAt(at + w.length)) || /[a-z]/.test(s.charAt(at - 1))) return w; // part of a mixed-case word
    if (/\d/.test(w)) return w; // "700NM", "11"
    if (w.length === 2 && /,\s$/.test(s.slice(0, at)) && !/^\s+\w/.test(s.slice(at + 2))) return w; // ", AK"
    if (mixed && !BRAND[w] && w.length < 4 && !SHORT_WORD.has(w)) return w;
    if (/[&/]/.test(w)) return w.split(/[&/]/).every((x) => x.length <= 3) ? w : w.replace(/[A-Z']+/g, (x) => wordCase(x, true));
    return wordCase(w, !/[A-Za-z0-9]/.test(s.slice(0, at)));
  });
}

// ── dates and times ─────────────────────────────────────────────────────────
const MONTH = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
/** A calendar date as published, "2023-08-01 00:00:00" -> "Aug 1, 2023", "2023-08" -> "Aug 2023"; anything else as written. */
export function plainDate(d: unknown): string {
  const s = String(d ?? "").trim();
  const m = /^(\d{4})-(\d{2})(?:-(\d{2}))?(?:[T ].*)?$/.exec(s);
  const month = m && MONTH[Number(m[2]) - 1];
  return !m || !month ? s : m[3] ? `${month} ${Number(m[3])}, ${m[1]}` : `${month} ${m[1]}`;
}

/** A source's instant in the reader's Local / Zulu setting. A time with no zone is UTC (every source read here
 *  says so); null when there is none that can be read. */
export function cardTime(t: unknown, clock: ClockOpts = {}): string | null {
  if (t == null || t === "" || t === "null") return null;
  let ms = typeof t === "number" ? t : NaN;
  if (typeof t === "string") {
    const s = t.trim();
    const bare = /^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$/.test(s);
    ms = /^\d{12,}$/.test(s) ? Number(s) : Date.parse(bare ? s.replace(" ", "T").concat("Z") : s);
  }
  return Number.isFinite(ms) ? fmtDateTime(ms, clock) : null;
}

// ── rows with nothing in them ───────────────────────────────────────────────
/** One row for all that the card's sources don't state, in place of a row each; null when nothing is missing. */
export function notPublishedRow(missing: readonly string[]): KV | null {
  return missing.length ? { label: "Not published", value: `${missing.join(", ")} (in the sources we use)` } : null;
}

/** The chips of a card: the ones a source filled, at most four; a value too long for a chip is a row instead. */
export const CHIP_VALUE_MAX = 12;
export function chipsAndRows(items: ReadonlyArray<{ label: string; value: string | null | undefined }>): { stats: KV[]; facts: KV[] } {
  const stats: KV[] = [], facts: KV[] = [];
  for (const it of items) {
    const value = String(it.value ?? "").trim();
    if (!value || value === "null") continue;
    (stats.length < 4 && value.length <= CHIP_VALUE_MAX ? stats : facts).push({ label: it.label, value });
  }
  return { stats, facts };
}

// ── companies ─────────── ───────────────────────────────────────────────────
/** "Steel Co [100.0%]; Fund [12.50%]" -> "Steel Co (100%); Fund (12.5%)". */
export const shareWords = (s: string): string => s.replace(/\s*\[([\d.]+)%[\]}]/g, (_m, n: string) => ` (${Number(n)}%)`).replace(/\s*\[unknown ?%?\]/g, "");
