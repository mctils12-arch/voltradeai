// THE FAA'S OWN PRIVATE-AIRCRAFT LIST, "IndustryLADD" (2026-12-27).
//
// laddRegistry.ts knows a private aircraft from what community receivers saw.
// The agreement the SWIM feed comes under (SWIM Cloud Distribution Service,
// Service Access Agreement, version 1.0) asks for more: no flight position or
// other feed data may be shown for any registration or call sign while it is
// on the Limiting Aircraft Data Displayed list, and the list to use is the one
// the FAA publishes to industry on the first Thursday of each month, put into
// use within five business days.
//
// This module holds that list. Without a list that is in date NOTHING drawn
// from the feed's positions is shown (server/usFlightReports.ts): missing,
// unreadable, too short or out of date all answer `ready: false` with a
// reason. The list never goes into the repository (it names the aircraft whose
// owners asked for privacy) and is never served; only its date and size are.
//
// THE FILE. `LADD_INDUSTRY_LIST_FILE`, else `ladd_industry.txt` beside the
// aircraft archive on the volume. Plain text:
//     published 2027-01-07
//     N12345
//     ABC123
// one registration or call sign a line (commas and spaces also separate). The
// FAA's own file layout has not been seen yet: turning it into this one is
// part of putting the list in place, once the account that can download it
// exists.

import fs from "fs";
import path from "path";
import { archiveBaseDir } from "./datacoreArchive";
import { nNumberToIcao, normalizeNNumber } from "../shared/nNumber";

const DAY_MS = 86_400_000;
/** "within five business days" of publication */
export const LADD_APPLY_BUSINESS_DAYS = 5;
/** a list shorter than this is taken for a cut-off or wrong file and refused */
export const LADD_MIN_ENTRIES = 1_000;
/** how often the file is looked at again */
export const LADD_RECHECK_MS = 60_000;

/** the first Thursday (UTC midnight) of the month `monthsBack` before `t`'s */
export function firstThursday(t: number, monthsBack = 0): number {
  const d = new Date(t);
  const first = Date.UTC(d.getUTCFullYear(), d.getUTCMonth() - monthsBack, 1);
  return first + ((4 - new Date(first).getUTCDay() + 7) % 7) * DAY_MS;
}

/** end of the fifth business day (Monday to Friday) after `day`. Federal
 *  holidays are not left out, which only makes the limit stricter. */
export function applyBy(day: number): number {
  let t = day;
  for (let left = LADD_APPLY_BUSINESS_DAYS; left > 0;) {
    t += DAY_MS;
    const wd = new Date(t).getUTCDay();
    if (wd !== 0 && wd !== 6) left--;
  }
  return t + DAY_MS;
}

/** The oldest publication date a list in use at `now` may carry. */
export function oldestAllowedPublication(now: number): number {
  const thisMonth = firstThursday(now);
  if (now >= applyBy(thisMonth)) return thisMonth;
  return firstThursday(now, 1);
}

export interface IndustryLaddList {
  publishedAt: number;
  /** registrations and call signs, upper case, no dash */
  idents: ReadonlySet<string>;
  /** Mode S addresses of the listed US registrations */
  hexes: ReadonlySet<string>;
}

export const cleanIdent = (s: string | null | undefined): string => String(s ?? "").trim().toUpperCase().replace(/-/g, "");

/** Read the file format above; an Error says what is wrong with it. */
export function parseIndustryLadd(text: string): IndustryLaddList {
  const head = /^\s*published\s+(\d{4}-\d{2}-\d{2})\s*$/im.exec(text);
  const publishedAt = head ? Date.parse(`${head[1]}T00:00:00Z`) : NaN;
  if (!head || !Number.isFinite(publishedAt)) throw new Error("no line saying when the list was published");
  const idents = new Set<string>();
  const hexes = new Set<string>();
  const body = text.slice(0, head.index) + text.slice(head.index + head[0].length);
  for (const raw of body.split(/[\s,;]+/)) {
    const id = cleanIdent(raw);
    if (!id) continue;
    // a word that cannot be a registration or call sign means the file is not in the format above
    if (!/^[A-Z0-9]{2,8}$/.test(id)) throw new Error("holds an entry that is neither a registration nor a call sign");
    idents.add(id);
    const hex = normalizeNNumber(id) === id ? nNumberToIcao(id) : null;
    if (hex) hexes.add(hex);
  }
  if (idents.size < LADD_MIN_ENTRIES) throw new Error(`holds ${idents.size} entries, fewer than the ${LADD_MIN_ENTRIES} a whole list has`);
  return { publishedAt, idents, hexes };
}

export interface IndustryLaddState {
  /** a whole list, in date */
  ready: boolean;
  /** plain words, when not ready */
  reason: string | null;
  /** YYYY-MM-DD */
  published: string | null;
  entries: number;
}

export class IndustryLadd {
  private list: IndustryLaddList | null = null;
  private problem: string | null = "the FAA's private-aircraft list has not been put in place";
  private checkedAt = -Infinity;
  private mark = "";

  constructor(private file: string, private now: () => number = Date.now) {}

  private refresh(): void {
    const t = this.now();
    if (t - this.checkedAt < LADD_RECHECK_MS) return;
    this.checkedAt = t;
    try {
      const st = fs.statSync(this.file);
      const mark = `${st.mtimeMs}|${st.size}`;
      if (mark === this.mark) return;
      this.mark = mark;
      this.list = null; // a new file that cannot be read never leaves the old one in force
      this.list = parseIndustryLadd(fs.readFileSync(this.file, "utf8"));
      this.problem = null;
    } catch (e: unknown) {
      this.list = null;
      if ((e as { code?: string })?.code === "ENOENT") {
        this.mark = "";
        this.problem = "the FAA's private-aircraft list has not been put in place";
      } else {
        this.problem = `the FAA's private-aircraft list could not be used: ${e instanceof Error ? e.message : String(e)}`;
        console.error("[industry-ladd]", this.problem);
      }
    }
  }

  state(): IndustryLaddState {
    this.refresh();
    const published = this.list ? new Date(this.list.publishedAt).toISOString().slice(0, 10) : null;
    const entries = this.list?.idents.size ?? 0;
    if (!this.list) return { ready: false, reason: this.problem, published, entries };
    const t = this.now();
    if (this.list.publishedAt > t + DAY_MS) return { ready: false, reason: "the FAA's private-aircraft list carries a date in the future", published, entries };
    if (this.list.publishedAt < oldestAllowedPublication(t)) {
      return { ready: false, reason: `the FAA's private-aircraft list in place (${published}) is out of date`, published, entries };
    }
    return { ready: true, reason: null, published, entries };
  }

  /** Is any of these on the list held (in date or not)? */
  lists(o: { hex?: string | null; callsign?: string | null; registration?: string | null }): boolean {
    this.refresh();
    const l = this.list;
    if (!l) return false;
    return (!!o.callsign && l.idents.has(cleanIdent(o.callsign)))
      || (!!o.registration && l.idents.has(cleanIdent(o.registration)))
      || (!!o.hex && l.hexes.has(o.hex.trim().toLowerCase()));
  }
}

let shared: IndustryLadd | null = null;
export function industryLadd(): IndustryLadd {
  return (shared ??= new IndustryLadd(process.env.LADD_INDUSTRY_LIST_FILE?.trim() || path.join(archiveBaseDir(), "ladd_industry.txt")));
}
