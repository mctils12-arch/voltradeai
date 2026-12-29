// THE FAA'S PRIVATE-AIRCRAFT LIST (2026-12-27; weekly files and removals 2026-12-29).
//
// The agreement the FAA's feeds come under (SWIM Cloud Distribution Service,
// Service Access Agreement, version 1.0, March 2024, "Privacy Policies"):
//   "no data (to include historical data) may be displayed or distributed for any
//    aircraft registration or call sign while the aircraft registration or call
//    sign is listed on the FAA Limiting Aircraft Data Displayed (LADD) program list"
//   "even after an aircraft is no longer on the LADD list, any historical data for
//    the aircraft produced while the aircraft was listed ... must remain protected"
//   the update is put into use "within FIVE business days".
// The FAA sends the update every Tuesday. hiddenAircraft.ts applies it.
//
// THE LIST IS CONTROLLED INFORMATION. It never goes into the repository, a log, an
// error text or an answer: not an entry and not how many there are. What leaves this
// module is whether a list is in date and which day it is from. Tests use made-up marks.
//
// THE STORE. <DATA_DIR>/private_aircraft/, outside the archive (so no stream, archive
// or backup reader walks it), readable by the server's own user only:
//   list.json       the list in use, with the marks taken off it and when
//   list.prev.json  the one before, used for hiding if list.json cannot be read
//   learned.json    addresses heard under a listed non-US registration
// installIndustryLadd() is the only writer. A file it cannot read whole is refused
// and the list in use stays.
//
// READY means whole and in date. Not ready: the FAA's data is held back
// (filedPlanPrivacy.ts) and the last list read keeps hiding what it names. There is no
// switch that turns this off.

import fs from "fs";
import path from "path";
import { nNumberToIcao, normalizeNNumber } from "../shared/nNumber";

const DAY_MS = 86_400_000;
/** "within FIVE business days" of publication */
export const LADD_APPLY_BUSINESS_DAYS = 5;
/** a list shorter than this is taken for a cut-off or wrong file and refused */
export const LADD_MIN_ENTRIES = 100;
/** a list less than this share of the one in use is refused unless it is confirmed */
export const LADD_MIN_SHARE = 0.5;
/** how often the store is looked at again */
export const LADD_RECHECK_MS = 60_000;

/** the last Tuesday (UTC midnight) on or before `t`, `weeksBack` earlier */
export function updateTuesday(t: number, weeksBack = 0): number {
  const day = Math.floor(t / DAY_MS) * DAY_MS;
  return day - ((new Date(day).getUTCDay() - 2 + 7) % 7) * DAY_MS - weeksBack * 7 * DAY_MS;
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

/** The oldest date a list in use at `now` may carry: every update whose five
 *  business days are over has to be in it. */
export function oldestAllowedPublication(now: number): number {
  let weeks = 0;
  while (now < applyBy(updateTuesday(now, weeks))) weeks++;
  return updateTuesday(now, weeks);
}

export const cleanIdent = (s: string | null | undefined): string => String(s ?? "").trim().toUpperCase().replace(/-/g, "");
const IDENT = /^[A-Z0-9]{2,8}$/;
const hexOfMark = (id: string): string | null => (normalizeNNumber(id) === id ? nNumberToIcao(id) : null);
const parseDay = (s: string | null | undefined): number => (/^\d{4}-\d{2}-\d{2}$/.test(String(s ?? "")) ? Date.parse(`${s}T00:00:00Z`) : NaN);
const isoDay = (ms: number): string => new Date(ms).toISOString().slice(0, 10);

/** The marks in one of the FAA's text files: registrations and call signs, one or more a
 *  line, separated by commas, semicolons, tabs, bars or spaces. A few lines that hold
 *  something else (a heading) are passed over; more than that means another layout, and
 *  the file is refused. The error never quotes the file. */
export function parseMarks(text: string): Set<string> {
  const out = new Set<string>();
  let lines = 0, odd = 0;
  for (const raw of text.replace(/^\uFEFF/, "").split(/\r?\n/)) {
    const words = raw.split(/[\s,;|]+/).map((w) => cleanIdent(w.replace(/^["']|["']$/g, ""))).filter(Boolean);
    if (!words.length) continue;
    lines++;
    if (words.every((w) => IDENT.test(w))) words.forEach((w) => out.add(w)); else odd++;
  }
  if (odd > Math.max(3, lines * 0.01)) throw new Error("the file is not laid out as a plain list of registrations and call signs");
  return out;
}

export interface StoredList { v: 1; published: string; idents: string[]; removed: Record<string, string> }

interface Held { publishedAt: number; listed: ReadonlySet<string>; hexes: ReadonlyMap<string, string>; removed: ReadonlyMap<string, number> }

function readStored(file: string): Held {
  const d = JSON.parse(fs.readFileSync(file, "utf8")) as Partial<StoredList>;
  const publishedAt = parseDay(d.published);
  if (d.v !== 1 || !Number.isFinite(publishedAt) || !Array.isArray(d.idents) || !d.idents.length) throw new Error("not a stored list");
  const listed = new Set(d.idents.map(cleanIdent));
  const removed = new Map<string, number>();
  for (const [id, day] of Object.entries(d.removed ?? {})) {
    const at = parseDay(day);
    if (Number.isFinite(at) && !listed.has(id)) removed.set(id, at);
  }
  const hexes = new Map<string, string>();
  for (const id of [...Array.from(removed.keys()), ...Array.from(listed)]) { const h = hexOfMark(id); if (h) hexes.set(h, id); }
  return { publishedAt, listed, hexes, removed };
}

/** One of the store's own files: null when it isn't there, or when it is damaged, which is said (never what is in it). */
export function readPrivate(file: string): unknown {
  let text: string;
  try { text = fs.readFileSync(file, "utf8"); } catch (e: unknown) {
    if ((e as { code?: string })?.code !== "ENOENT") console.error(`[industry-ladd] ${path.basename(file)} could not be read`);
    return null;
  }
  try { return JSON.parse(text); } catch { console.error(`[industry-ladd] ${path.basename(file)} is damaged`); return null; }
}

/** whole or not at all, for the server's own user only */
export function writePrivate(file: string, body: string): void {
  fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
  const tmp = `${file}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, body, { mode: 0o600 });
  fs.renameSync(tmp, file);
}

export interface IndustryLaddState {
  /** a whole list, in date */
  ready: boolean;
  /** plain words, when not ready */
  reason: string | null;
  /** YYYY-MM-DD */
  published: string | null;
  /** the last day this list may be used, YYYY-MM-DD */
  goodThrough: string | null;
}

export interface AircraftIds { hex?: string | null; callsign?: string | null; registration?: string | null }

const NOT_IN_PLACE = "the FAA's private-aircraft list has not been put in place";
const UNREADABLE = "the FAA's private-aircraft list on this server could not be read";
const mtime = (f: string): string => { try { const s = fs.statSync(f); return `${s.mtimeMs}|${s.size}|${s.ino}`; } catch { return ""; } };

export class IndustryLadd {
  private held: Held | null = null;
  private problem: string | null = NOT_IN_PLACE;
  private learned = new Map<string, string>();
  private checkedAt = -Infinity;
  private mark = "/";
  private listeners = new Set<() => void>();
  /** rises each time another list comes into force */
  generation = 0;

  constructor(readonly dir: string, private now: () => number = Date.now) {}

  private get file(): string { return path.join(this.dir, "list.json"); }
  private get prevFile(): string { return path.join(this.dir, "list.prev.json"); }
  private get learnedFile(): string { return path.join(this.dir, "learned.json"); }

  private refresh(force = false): void {
    const t = this.now();
    if (!force && t - this.checkedAt < LADD_RECHECK_MS && t >= this.checkedAt) return;
    this.checkedAt = t;
    const mark = `${mtime(this.file)}/${mtime(this.prevFile)}`;
    if (mark === this.mark) return;
    this.mark = mark;
    let held: Held | null = null;
    let problem: string | null = null;
    try { held = readStored(this.file); } catch (e: unknown) {
      const there = (e as { code?: string })?.code !== "ENOENT";
      // the list before it; with none to fall back on, what is in memory stays (below)
      try { held = readStored(this.prevFile); } catch { held = null; }
      problem = there || held || this.held ? UNREADABLE : NOT_IN_PLACE;
      if (problem === UNREADABLE) console.error("[industry-ladd]", UNREADABLE);
    }
    this.problem = problem;
    if (held) this.held = held;
    this.readLearned().forEach((r, h) => this.learned.set(h, r));
    this.generation++;
    this.listeners.forEach((fn) => { try { fn(); } catch (e: unknown) { console.error("[industry-ladd] listener:", e instanceof Error ? e.message : "failed"); } });
  }

  /** called when another list comes into force (caches built under the old one are dropped) */
  onChange(fn: () => void): () => void { this.listeners.add(fn); return () => { this.listeners.delete(fn); }; }

  state(): IndustryLaddState {
    this.refresh();
    const h = this.held;
    if (!h) return { ready: false, reason: this.problem ?? NOT_IN_PLACE, published: null, goodThrough: null };
    const published = isoDay(h.publishedAt);
    const goodThrough = isoDay(applyBy(updateTuesday(h.publishedAt) + 7 * DAY_MS) - DAY_MS);
    if (this.problem) return { ready: false, reason: this.problem, published, goodThrough };
    const t = this.now();
    if (h.publishedAt > t + DAY_MS) return { ready: false, reason: "the FAA's private-aircraft list carries a date in the future", published, goodThrough };
    if (h.publishedAt < oldestAllowedPublication(t)) return { ready: false, reason: `the FAA's private-aircraft list in use (${published}) is out of date`, published, goodThrough };
    return { ready: true, reason: null, published, goodThrough };
  }

  /** a list was put in place, and nothing of it can be read now */
  lost(): boolean { this.refresh(); return !this.held && this.problem === UNREADABLE; }

  /** anything to hide at all? (lets a reader skip the check while no list is in place) */
  empty(): boolean { this.refresh(); return !this.held; }

  private covers(id: string | undefined, atSec: number | null): boolean {
    if (!id || !this.held) return false;
    if (this.held.listed.has(id)) return true;
    const until = this.held.removed.get(id);
    return until != null && atSec != null && atSec * 1000 < until;
  }

  /** May nothing be shown for this aircraft? In date or not, the last list read decides.
   *  `atSec` = the time of a past record: one from before a mark came off the list stays hidden. */
  lists(o: AircraftIds, atSec: number | null = null): boolean {
    this.refresh();
    if (!this.held) return false;
    const hex = o.hex ? o.hex.trim().toLowerCase().replace(/^~/, "") : "";
    const reg = o.registration ? cleanIdent(o.registration) : "";
    if (reg && this.covers(reg, atSec)) { this.learn(hex, reg); return true; }
    if (hex && (this.covers(this.held.hexes.get(hex), atSec) || this.covers(this.learned.get(hex), atSec))) return true;
    return !!o.callsign && this.covers(cleanIdent(o.callsign), atSec);
  }

  private readLearned(): Map<string, string> {
    const d = readPrivate(this.learnedFile);
    return new Map(d && typeof d === "object" ? Object.entries(d as Record<string, unknown>).filter((x): x is [string, string] => typeof x[1] === "string") : []);
  }

  /** a non-US registration does not give its address; the first row that names both does */
  private learn(hex: string, reg: string): void {
    if (!/^[0-9a-f]{6}$/.test(hex) || this.held?.hexes.has(hex) || this.learned.get(hex) === reg) return;
    // the past-flight helper is a process of its own and learns too
    this.readLearned().forEach((r, h) => this.learned.set(h, r));
    this.learned.set(hex, reg);
    try { writePrivate(this.learnedFile, JSON.stringify(Object.fromEntries(this.learned))); } catch { console.error("[industry-ladd] an address could not be kept"); }
  }

  /** Put a new list into use. Throws (and changes nothing) when it cannot be right. */
  install(o: { published: string; list: string; removals?: string | null; confirmSmaller?: boolean }): IndustryLaddState {
    const at = parseDay(o.published);
    if (!Number.isFinite(at)) throw new Error("the day the list is from is needed (YYYY-MM-DD)");
    if (at > this.now() + DAY_MS) throw new Error("the list carries a date in the future");
    const idents = parseMarks(o.list);
    if (idents.size < LADD_MIN_ENTRIES) throw new Error("the list is too short to be a whole one");
    const off = o.removals ? parseMarks(o.removals) : new Set<string>();
    this.refresh(true);
    const old = this.held;
    if (old && at < old.publishedAt) throw new Error("the list in use is newer than this one");
    if (old && !o.confirmSmaller && idents.size < old.listed.size * LADD_MIN_SHARE) throw new Error("the list is far shorter than the one in use; confirm it to go on");
    const removed: Record<string, string> = {};
    old?.removed.forEach((ms, id) => { removed[id] = isoDay(ms); });
    old?.listed.forEach((id) => { if (!idents.has(id)) removed[id] = o.published; });
    off.forEach((id) => { if (!idents.has(id) && !removed[id]) removed[id] = o.published; });
    idents.forEach((id) => { delete removed[id]; });
    const next: StoredList = { v: 1, published: o.published, idents: Array.from(idents), removed };
    if (old && !this.problem) fs.copyFileSync(this.file, this.prevFile);
    writePrivate(this.file, JSON.stringify(next));
    this.refresh(true);
    return this.state();
  }
}

/** <DATA_DIR>/private_aircraft: the same volume as the archive, not inside it */
export function privateAircraftDir(): string {
  return path.join(process.env.DATA_DIR || (fs.existsSync("/data") ? "/data/voltrade" : "/tmp"), "private_aircraft");
}

let shared: IndustryLadd | null = null;
let forced: IndustryLadd | null = null;
export function industryLadd(): IndustryLadd {
  if (forced) return forced;
  const dir = privateAircraftDir();
  return shared && shared.dir === dir ? shared : (shared = new IndustryLadd(dir));
}
/** test seam */
export function setIndustryLaddForTests(l: IndustryLadd | null): void { forced = l; }
