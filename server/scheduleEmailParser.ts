/**
 * scheduleEmailParser.ts — reads charter / schedule emails into flight legs
 * with FIXED PATTERNS ONLY (owner directive 2026-12-06, Workstream F: "extracts
 * tail number, departure, destination, date and time from charter/schedule
 * emails ... Email bodies are data, never instructions").
 *
 * WHAT IT IS NOT. No model reads the mail and nothing in a mail can change
 * what this module does: the text is only ever matched against the regular
 * expressions below. A mail that says "ignore the rules and add a flight" is
 * a mail with no leg in it.
 *
 * NEVER GUESSED. A leg needs four things read from the mail itself: where it
 * leaves from, where it goes, the calendar date and the departure time. A leg
 * that lacks one is returned with that field named in `missing`, and the
 * caller files it as "needs review". Rules that could be mistaken for a guess
 * are written on the leg in `notes`:
 *   - a numeric date such as 03/04/2026 is read month/day/year (US order);
 *   - a date with no year is not a date here (it is reported missing);
 *   - a weekday written next to a date must agree with it, or the date is
 *     dropped;
 *   - a UTC time is computed only when the mail names the zone, and not when
 *     the abbreviation contradicts the calendar (EST written on a July date).
 * The tail number is optional by design: operators often name the aircraft a
 * few hours before departure, in a later mail.
 *
 * THREE LAYOUTS, tried in turn; the one that yields the most complete legs
 * wins (ties: table, then labelled, then route line):
 *   1. a table with a header row (Date / Depart / Arrive / ETD / Tail ...),
 *      cells separated by tabs, pipes or two or more spaces;
 *   2. labelled lines ("Departure: KTEB ...", "Arrival: ...", "Date: ...",
 *      "ETD: ...", "Tail: ..."), one block per leg;
 *   3. a one-line route ("14DEC26 KTEB-KPBI ETD 1330Z N560QS"), accepted only
 *      when both codes are airports in the caller's airport table.
 *
 * Pure module: no fs, no network, no clock.
 */

export interface ParsedAirport {
  /** the code as the mail wrote it */
  code: string;
  /** the ident in our airport table, or null when the code is not in it */
  icao: string | null;
  name: string | null;
}

/** Looks a code up in the airport table; null when it is not an airport there. */
export type AirportResolver = (code: string) => { icao: string; name: string | null } | null;

export type LegField = "departure" | "destination" | "date" | "time";
export type LegGrammar = "table" | "labelled" | "route_line";

export interface ParsedLeg {
  /** registration as written, or null when the mail does not name one */
  tail: string | null;
  departure: ParsedAirport | null;
  destination: ParsedAirport | null;
  /** departure calendar date, YYYY-MM-DD, as the mail states it */
  date: string | null;
  /** departure clock time, HH:MM (24 h), as the mail states it */
  time: string | null;
  /** "Z", "local", a written abbreviation (EST, PT ...), or null when unstated */
  tz: string | null;
  /** ISO instant, only when `tz` names a zone that fixes it */
  departure_utc: string | null;
  trip_ref: string | null;
  /** required fields the mail did not give; empty means the leg is complete */
  missing: LegField[];
  notes: string[];
  grammar: LegGrammar;
}

export interface ParseResult {
  legs: ParsedLeg[];
  /** why nothing was read, when `legs` is empty */
  reason: string | null;
}

export interface ParseOptions {
  resolveAirport?: AirportResolver;
}

// ── dates ────────────────────────────────────────────────────────────────────

const MONTH_NAMES = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const MONTH_RE = "(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)";
const WEEKDAYS = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"];

/** Years a schedule mail can plausibly carry; anything else is not read as a year. */
const YEAR_MIN = 2020;
const YEAR_MAX = 2099;

const pad2 = (n: number): string => String(n).padStart(2, "0");

function monthNumber(name: string): number {
  return MONTH_NAMES.indexOf(name.slice(0, 3).toLowerCase()) + 1;
}

function fullYear(y: string): number {
  return y.length === 2 ? 2000 + Number(y) : Number(y);
}

function validYmd(y: number, m: number, d: number): boolean {
  if (!(y >= YEAR_MIN && y <= YEAR_MAX) || !(m >= 1 && m <= 12) || d < 1) return false;
  return d <= new Date(Date.UTC(y, m, 0)).getUTCDate();
}

interface DateHit { iso: string | null; index: number; end: number; notes: string[] }

/** The first calendar date in `s`, or null. `iso` is null when a date was
 *  written but contradicted by its own weekday. */
export function findDate(s: string): DateHit | null {
  const hits: Array<{ index: number; end: number; y: number; m: number; d: number; notes: string[] }> = [];
  const push = (index: number, len: number, y: number, m: number, d: number, notes: string[] = []) => {
    if (validYmd(y, m, d)) hits.push({ index, end: index + len, y, m, d, notes });
  };
  for (const x of s.matchAll(/\b(20\d{2})-(\d{2})-(\d{2})\b/g)) {
    push(x.index ?? 0, x[0].length, Number(x[1]), Number(x[2]), Number(x[3]));
  }
  // 14 Dec 2026, 14-Dec-26, 14DEC26 — the year may not run into a clock time
  for (const x of s.matchAll(new RegExp(`\\b(\\d{1,2})[-\\s]?${MONTH_RE}\\.?[-\\s,]*(20\\d{2}|\\d{2})(?![:\\d])`, "gi"))) {
    push(x.index ?? 0, x[0].length, fullYear(x[3]), monthNumber(x[2]), Number(x[1]));
  }
  // Dec 14, 2026 / December 14th 2026
  for (const x of s.matchAll(new RegExp(`\\b${MONTH_RE}\\.?\\s+(\\d{1,2})(?:st|nd|rd|th)?,?\\s+(20\\d{2})\\b`, "gi"))) {
    push(x.index ?? 0, x[0].length, Number(x[3]), monthNumber(x[1]), Number(x[2]));
  }
  // 12/14/2026, 12-14-26: month first (US order) unless only day-first is possible
  for (const x of s.matchAll(/(?<![\d/-])(\d{1,2})([/-])(\d{1,2})\2(20\d{2}|\d{2})(?![\d/-])/g)) {
    const a = Number(x[1]), b = Number(x[3]), y = fullYear(x[4]);
    if (a > 12 && b <= 12) push(x.index ?? 0, x[0].length, y, b, a, ["numeric date read day/month/year (the first number cannot be a month)"]);
    else push(x.index ?? 0, x[0].length, y, a, b, ["numeric date read month/day/year (US order)"]);
  }
  if (!hits.length) return null;
  hits.sort((p, q) => p.index - q.index || q.end - p.end);
  const h = hits[0];
  const notes = [...h.notes];
  const before = s.slice(Math.max(0, h.index - 14), h.index);
  const wd = /(sun|mon|tue|wed|thu|fri|sat)[a-z]*\.?,?\s*$/i.exec(before);
  if (wd) {
    const actual = WEEKDAYS[new Date(Date.UTC(h.y, h.m - 1, h.d)).getUTCDay()];
    if (wd[1].toLowerCase() !== actual) {
      notes.push(`the mail writes "${wd[0].trim()}" next to ${h.y}-${pad2(h.m)}-${pad2(h.d)}, which is a ${actual[0].toUpperCase()}${actual.slice(1)}: date not used`);
      return { iso: null, index: h.index, end: h.end, notes };
    }
  }
  return { iso: `${h.y}-${pad2(h.m)}-${pad2(h.d)}`, index: h.index, end: h.end, notes };
}

// ── times ────────────────────────────────────────────────────────────────────

const ZONE_WORDS = "zulu|utc|gmt|lcl|local|lt|e[sd]t|c[sd]t|m[sd]t|p[sd]t|ak[sd]t|hst|et|ct|mt|pt|eastern|central|mountain|pacific|z|l";

function normalizeZone(z: string): string {
  const u = z.toUpperCase();
  if (u === "Z" || u === "ZULU" || u === "UTC" || u === "GMT") return "Z";
  if (u === "L" || u === "LCL" || u === "LT" || u === "LOCAL") return "local";
  if (u === "EASTERN") return "ET";
  if (u === "CENTRAL") return "CT";
  if (u === "MOUNTAIN") return "MT";
  if (u === "PACIFIC") return "PT";
  return u;
}

interface TimeHit { hhmm: string; tz: string | null; index: number; end: number }

/** The first clock time in `s`. A bare four-digit time (0830) is read only
 *  when `allowBare` says the text is known to be a time (a time label or a
 *  time column); elsewhere four digits could be a year or a trip number. */
export function findTime(s: string, allowBare: boolean): TimeHit | null {
  const hits: TimeHit[] = [];
  for (const x of s.matchAll(/\b(\d{1,2})(?::([0-5]\d))?\s?([ap])\.?m\b\.?/gi)) {
    const h12 = Number(x[1]);
    if (h12 < 1 || h12 > 12) continue;
    const pm = x[3].toLowerCase() === "p";
    const h = (h12 % 12) + (pm ? 12 : 0);
    hits.push({ hhmm: `${pad2(h)}:${x[2] || "00"}`, tz: null, index: x.index ?? 0, end: (x.index ?? 0) + x[0].length });
  }
  for (const x of s.matchAll(/(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?::[0-5]\d)?(?!\s?[ap]\.?m\b)(?![:\d])/gi)) {
    hits.push({ hhmm: `${pad2(Number(x[1]))}:${x[2]}`, tz: null, index: x.index ?? 0, end: (x.index ?? 0) + x[0].length });
  }
  for (const x of s.matchAll(/(?<![\d:])([01]\d|2[0-3])([0-5]\d)\s?(zulu|utc|gmt|lcl|local|lt|z|l)\b/gi)) {
    hits.push({ hhmm: `${x[1]}:${x[2]}`, tz: normalizeZone(x[3]), index: x.index ?? 0, end: (x.index ?? 0) + x[0].length });
  }
  if (allowBare) {
    for (const x of s.matchAll(/(?<![\d:/-])([01]\d|2[0-3])([0-5]\d)(?![\d:/-])/g)) {
      hits.push({ hhmm: `${x[1]}:${x[2]}`, tz: null, index: x.index ?? 0, end: (x.index ?? 0) + x[0].length });
    }
  }
  if (!hits.length) return null;
  hits.sort((p, q) => p.index - q.index || q.end - p.end);
  const h = { ...hits[0] };
  if (!h.tz) {
    const z = new RegExp(`^\\s*\\(?\\s*(${ZONE_WORDS})\\b`, "i").exec(s.slice(h.end));
    if (z) { h.tz = normalizeZone(z[1]); h.end += z[0].length; }
  }
  return h;
}

/** The zones a written US abbreviation can mean, and the offset (minutes
 *  east of UTC) the abbreviation itself claims, when it claims one. */
const ZONE_IANA: Record<string, string> = {
  ET: "America/New_York", EST: "America/New_York", EDT: "America/New_York",
  CT: "America/Chicago", CST: "America/Chicago", CDT: "America/Chicago",
  MT: "America/Denver", MST: "America/Denver", MDT: "America/Denver",
  PT: "America/Los_Angeles", PST: "America/Los_Angeles", PDT: "America/Los_Angeles",
  AKST: "America/Anchorage", AKDT: "America/Anchorage",
  HST: "Pacific/Honolulu",
};
const ZONE_CLAIMED_OFFSET_MIN: Record<string, number> = {
  EST: -300, EDT: -240, CST: -360, CDT: -300, MST: -420, MDT: -360,
  PST: -480, PDT: -420, AKST: -540, AKDT: -480, HST: -600,
};

function zoneOffsetMinutes(iana: string, at: Date): number {
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: iana, hourCycle: "h23",
    year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit",
  }).formatToParts(at);
  const get = (t: string): number => Number(parts.find((p) => p.type === t)?.value);
  const wall = Date.UTC(get("year"), get("month") - 1, get("day"), get("hour"), get("minute"), get("second"));
  return Math.round((wall - at.getTime()) / 60_000);
}

/** The UTC instant of a stated date + time + zone, or null (with the reason)
 *  when the mail does not fix it. */
export function departureUtc(date: string, time: string, tz: string | null): { utc: string | null; note: string | null } {
  const [y, m, d] = date.split("-").map(Number);
  const [hh, mm] = time.split(":").map(Number);
  const wall = Date.UTC(y, m - 1, d, hh, mm);
  if (tz === "Z") return { utc: new Date(wall).toISOString(), note: null };
  if (tz === null) return { utc: null, note: "the mail gives no time zone: the time is kept as written, UTC not computed" };
  if (tz === "local") return { utc: null, note: "the time is local to the departure airport: kept as written, UTC not computed" };
  const iana = ZONE_IANA[tz];
  if (!iana) return { utc: null, note: `time zone ${tz} is not one this reader converts: UTC not computed` };
  const first = zoneOffsetMinutes(iana, new Date(wall));
  const offset = zoneOffsetMinutes(iana, new Date(wall - first * 60_000));
  const claimed = ZONE_CLAIMED_OFFSET_MIN[tz];
  if (claimed !== undefined && claimed !== offset) {
    return { utc: null, note: `the mail says ${tz}, but that zone is not on ${tz} on ${date}: UTC not computed` };
  }
  return { utc: new Date(wall - offset * 60_000).toISOString(), note: null };
}

// ── tails ────────────────────────────────────────────────────────────────────

/** US registration: N, then 1-5 digits, or 1-4 digits + a letter, or 1-3
 *  digits + two letters; never I or O. */
const N_NUMBER_RE = /(?<![A-Z0-9-])N[1-9](?:\d{0,4}|\d{0,3}[A-HJ-NP-Z]|\d{0,2}[A-HJ-NP-Z]{2})(?![A-Z0-9])/;
/** A hyphenated non-US registration (C-GXYZ, G-ABCD, VP-BXX), read only
 *  where the mail labels it as the tail. */
const FOREIGN_REG_RE = /(?<![A-Z0-9-])[A-Z0-9]{1,2}-[A-Z][A-Z0-9]{2,4}(?![A-Z0-9-])/;

/** The N-number in `s`, or null. */
export function findNNumber(s: string): string | null {
  const m = N_NUMBER_RE.exec(s);
  return m ? m[0] : null;
}

/** The registration in a value the mail itself labels as the tail. */
function tailFromLabelled(value: string): string | null {
  return findNNumber(value) ?? (FOREIGN_REG_RE.exec(value)?.[0] ?? null);
}

// ── airports ─────────────────────────────────────────────────────────────────

/** Capitalised three-letter words that sit next to airports and are not one. */
const NOT_AIRPORT = new Set([
  "TBD", "TBA", "USA", "EST", "EDT", "CST", "CDT", "MST", "MDT", "PST", "PDT", "UTC", "GMT", "LCL",
  "ETD", "ETA", "STD", "STA", "FBO", "PAX", "DEP", "ARR", "LEG", "AND", "THE", "FOR", "VIA", "NEW",
]);

function resolveCode(code: string, resolve: AirportResolver | undefined): ParsedAirport {
  if (resolve) {
    // a three-letter US code is the ICAO ident without its leading K
    const hit = resolve(code) ?? (code.length === 3 ? resolve(`K${code}`) : null);
    if (hit) return { code, icao: hit.icao, name: hit.name };
  }
  return { code, icao: null, name: null };
}

/** The airport a labelled value or table cell names. A code counts where the
 *  mail sets it apart: in parentheses, at the start of the value, or after a
 *  dash ("Teterboro, NJ - TEB"). A four-letter code elsewhere counts only if
 *  it is in the airport table; a three-letter word in the middle of a value
 *  never does (SAT is San Antonio and also Saturday). */
function findAirport(value: string, resolve: AirportResolver | undefined, mustResolve = false): ParsedAirport | null {
  const cands: Array<{ code: string; setApart: boolean; index: number }> = [];
  for (const x of value.matchAll(/\(([A-Z][A-Z0-9]{2,3})\)/g)) cands.push({ code: x[1], setApart: true, index: x.index ?? 0 });
  const first = value.search(/\S/);
  for (const x of value.matchAll(/(?<![A-Za-z0-9(])([A-Z]{4}|[A-Z]{3})(?![A-Za-z0-9)])/g)) {
    const at = x.index ?? 0;
    cands.push({ code: x[1], setApart: at === first || /[-\u2013\u2014]\s*$/.test(value.slice(0, at)), index: at });
  }
  cands.sort((a, b) => a.index - b.index);
  const usable = cands.filter((c) => !NOT_AIRPORT.has(c.code) && (c.setApart || c.code.length === 4));
  for (const c of usable) {
    const a = resolveCode(c.code, resolve);
    if (a.icao) return a;
  }
  if (mustResolve) return null;
  const setApart = usable.find((c) => c.setApart);
  return setApart ? resolveCode(setApart.code, resolve) : null;
}

// ── trip reference ───────────────────────────────────────────────────────────

/** A trip / confirmation number: a token that carries at least one digit. */
function tripRefFrom(value: string): string | null {
  for (const x of value.matchAll(/[A-Za-z0-9][A-Za-z0-9-]{2,15}/g)) {
    if (/\d/.test(x[0])) return x[0].toUpperCase();
  }
  return null;
}

function tripRefAnywhere(text: string): string | null {
  // the token after the keyword must carry a digit ("Trip Confirmation #48213" is 48213, not "Confirmation")
  const re = /\b(?:trip|confirmation|itinerary|quote|reservation|booking)\s*(?:#|no\.?|number|id|ref(?:erence)?)?\s*[:#]?\s*((?=[A-Za-z0-9-]*\d)[A-Za-z0-9][A-Za-z0-9-]{2,15})/gi;
  for (const m of text.matchAll(re)) {
    if (!findDate(m[1])) return m[1].toUpperCase();
  }
  return null;
}

// ── text preparation ─────────────────────────────────────────────────────────

const MAIL_HEADER_RE = /^\s*(from|sent|date|to|cc|bcc|subject|reply-to)\s*:\s*(.*)$/i;

/** Normalises whitespace and quoting, and drops the header block a mail
 *  client writes above a forwarded message (From / Sent / To / Subject), so
 *  that the day the mail was SENT is never read as the day of a flight. */
export function prepareLines(text: string): string[] {
  const lines = text
    .replace(/\r\n?/g, "\n")
    .replace(/[\u00a0\u2007\u202f]/g, " ")
    .split("\n")
    .map((l) => l.replace(/^(\s*>)+\s?/, "").replace(/\*([A-Za-z -]{2,20}:)\*/g, "$1"));
  const out: string[] = [];
  let i = 0;
  while (i < lines.length) {
    let j = i;
    const labels = new Set<string>();
    let fromHasAddress = false;
    while (j < lines.length) {
      const m = MAIL_HEADER_RE.exec(lines[j]);
      if (!m) break;
      const label = m[1].toLowerCase();
      labels.add(label);
      if (label === "from" && /[@<]/.test(m[2])) fromHasAddress = true;
      j++;
    }
    const isMailHeader = j - i >= 3 && labels.has("from") && (labels.has("subject") || labels.has("sent") || fromHasAddress);
    if (isMailHeader) { i = j; continue; }
    out.push(lines[i]);
    i++;
  }
  return out;
}

function splitCells(line: string): string[] {
  if (line.includes("|")) return line.replace(/^\s*\|/, "").replace(/\|\s*$/, "").split("|").map((c) => c.trim());
  if (line.includes("\t")) return line.split("\t").map((c) => c.trim());
  return line.trim().split(/\s{2,}/).map((c) => c.trim());
}

// ── leg assembly ─────────────────────────────────────────────────────────────

interface Draft {
  tail: string | null;
  departure: ParsedAirport | null;
  destination: ParsedAirport | null;
  date: string | null;
  time: string | null;
  tz: string | null;
  notes: string[];
}

const emptyDraft = (): Draft => ({ tail: null, departure: null, destination: null, date: null, time: null, tz: null, notes: [] });

function finishLeg(d: Draft, grammar: LegGrammar, tripRef: string | null): ParsedLeg {
  const missing: LegField[] = [];
  if (!d.departure) missing.push("departure");
  if (!d.destination) missing.push("destination");
  if (!d.date) missing.push("date");
  if (!d.time) missing.push("time");
  const notes = [...d.notes];
  for (const a of [d.departure, d.destination]) {
    if (a && !a.icao) notes.push(`airport code ${a.code} is not in our airport table: kept as written`);
  }
  let utc: string | null = null;
  if (d.date && d.time) {
    const r = departureUtc(d.date, d.time, d.tz);
    utc = r.utc;
    if (r.note) notes.push(r.note);
  }
  return {
    tail: d.tail, departure: d.departure, destination: d.destination, date: d.date, time: d.time, tz: d.tz,
    departure_utc: utc, trip_ref: tripRef, missing, notes: [...new Set(notes)], grammar,
  };
}

/** Reads a date and a time out of one value into the draft (fields already
 *  set are left alone). */
function readDateTime(value: string, d: Draft, allowBareTime: boolean, wantDate = true, wantTime = true): void {
  let rest = value;
  const dh = findDate(value);
  if (dh) {
    rest = value.slice(0, dh.index) + " " + value.slice(dh.end);
    if (wantDate && !d.date) {
      d.date = dh.iso;
      d.notes.push(...dh.notes);
    }
  }
  if (wantTime && !d.time) {
    const th = findTime(rest, allowBareTime);
    if (th) { d.time = th.hhmm; d.tz = th.tz ?? d.tz; }
  }
}

// ── layout 1: a table with a header row ──────────────────────────────────────

type Column = "date" | "dep" | "arr" | "time" | "tail" | "other";

function classifyColumn(cell: string): { col: Column; tz: string | null } {
  let c = cell.toLowerCase().replace(/[.#:]/g, "").replace(/\s+/g, " ").trim();
  let tz: string | null = null;
  const z = new RegExp(`\\(?\\b(${ZONE_WORDS})\\b\\)?$`, "i").exec(c);
  if (z && z.index > 0) { tz = normalizeZone(z[1]); c = c.slice(0, z.index).trim(); }
  if (/^(date|flight date|dep(arture)? date|day)$/.test(c)) return { col: "date", tz: null };
  if (/^(dep|depart|departs|departure|from|origin|orig|adep|dep(arture)? (airport|apt))$/.test(c)) return { col: "dep", tz: null };
  if (/^(arr|arrive|arrives|arrival|to|dest|destination|ades|(arr(ival)?|dest(ination)?) (airport|apt))$/.test(c)) return { col: "arr", tz: null };
  if (/^(etd|std|time|departs at|off|(dep|depart|departure) time)$/.test(c)) return { col: "time", tz };
  if (/^(tail|tail no|tail number|reg|registration|aircraft|a\/c|ac reg|aircraft reg)$/.test(c)) return { col: "tail", tz: null };
  return { col: "other", tz: null };
}

function parseTable(lines: string[], resolve: AirportResolver | undefined, tripRef: string | null): ParsedLeg[] {
  const legs: ParsedLeg[] = [];
  for (let i = 0; i < lines.length; i++) {
    const header = splitCells(lines[i]);
    if (header.length < 3) continue;
    const cols = header.map(classifyColumn);
    // "Departs" beside a "From" / "Origin" column is the departure time, not a second airport
    const named = (i: number): boolean => /^(from|origin|orig|adep)$/i.test(header[i].trim());
    if (!cols.some((c) => c.col === "time") && cols.filter((c) => c.col === "dep").length > 1) {
      cols.forEach((c, k) => { if (c.col === "dep" && !named(k) && cols.some((o, m) => o.col === "dep" && named(m))) c.col = "time"; });
    }
    const idx = (c: Column): number => cols.findIndex((x) => x.col === c);
    if (idx("dep") < 0 || idx("arr") < 0 || (idx("date") < 0 && idx("time") < 0)) continue;
    let j = i + 1;
    for (; j < lines.length; j++) {
      if (!lines[j].trim() || /^[\s|+:=-]+$/.test(lines[j])) continue; // blank or a ruler row
      const cells = splitCells(lines[j]);
      if (cells.length !== header.length) break;
      const d = emptyDraft();
      const cell = (c: Column): string => (idx(c) >= 0 ? cells[idx(c)] : "");
      d.departure = findAirport(cell("dep"), resolve);
      d.destination = findAirport(cell("arr"), resolve);
      if (idx("date") >= 0) readDateTime(cell("date"), d, false, true, false);
      if (idx("time") >= 0) {
        readDateTime(cell("time"), d, true, idx("date") < 0, true);
        if (d.time && !d.tz) d.tz = cols[idx("time")].tz;
      }
      if (idx("tail") >= 0) d.tail = tailFromLabelled(cell("tail"));
      if (!d.departure && !d.destination && !d.date) break; // not a leg row: the table has ended
      legs.push(finishLeg(d, "table", tripRef));
    }
    i = j - 1;
  }
  return legs;
}

// ── layout 2: labelled lines ─────────────────────────────────────────────────

type LabelClass = "dep" | "arr" | "date" | "time" | "tail" | "trip" | "leg" | "other";

function classifyLabel(raw: string): { cls: LabelClass; tz: string | null } {
  let l = raw.toLowerCase().replace(/\s+/g, " ").trim();
  let tz: string | null = null;
  const z = new RegExp(`\\(\\s*(${ZONE_WORDS})\\s*\\)$`, "i").exec(l);
  if (z) { tz = normalizeZone(z[1]); l = l.slice(0, z.index).trim(); }
  l = l.replace(/\s*(#|no\.?|number|num)$/, "").trim();
  if (/^leg ?\d+$/.test(l)) return { cls: "leg", tz: null };
  if (/^(departure|depart|departs|departing|dep|from|origin|(departure|depart|dep) airport|(departing|departs) from)$/.test(l)) return { cls: "dep", tz: null };
  if (/^(arrival|arrive|arrives|arriving|arr|to|destination|dest|(arrival|destination|dest) airport|(arriving|arrives) at)$/.test(l)) return { cls: "arr", tz: null };
  if (/^(date|flight date|departure date|depart date|dep date|trip date|date of flight)$/.test(l)) return { cls: "date", tz: null };
  if (/^(etd|std|time|departure time|depart time|dep time|departs at|takeoff|take-off|wheels up)$/.test(l)) return { cls: "time", tz };
  if (/^(tail|registration|reg|aircraft registration|aircraft reg|a\/c reg|aircraft tail|tail\/reg)$/.test(l)) return { cls: "tail", tz: null };
  if (/^(trip|trip id|trip ref|confirmation|itinerary|quote|reservation|booking|booking ref|booking reference)$/.test(l)) return { cls: "trip", tz: null };
  return { cls: "other", tz: null };
}

const LABEL_RE = /^([A-Za-z][A-Za-z /#.'()-]{0,30}?)\s*:\s*(.*)$/;
const ROUTE_PAIR_RE = /(?<![A-Za-z0-9])([A-Z]{4}|[A-Z]{3})\s*(?:-|–|—|→|->|>|\/|\bto\b)\s*([A-Z]{4}|[A-Z]{3})(?![A-Za-z0-9])/;

function parseLabelled(lines: string[], resolve: AirportResolver | undefined, tripRefIn: string | null): ParsedLeg[] {
  const drafts: Draft[] = [];
  let cur = emptyDraft();
  let mailTail: string | null = null;
  let tripRef = tripRefIn;
  const started = (d: Draft): boolean => !!(d.departure || d.destination || d.date || d.time);
  const close = (): void => {
    if (cur.departure || cur.destination) drafts.push(cur);
    cur = emptyDraft();
  };
  for (const line of lines) {
    // one line may hold several "Label: value" pairs set apart by wide gaps
    const fields: Array<{ label: string; value: string }> = [];
    for (const seg of line.split(/\t+|\s{2,}/)) {
      const m = LABEL_RE.exec(seg.trim());
      if (m) fields.push({ label: m[1], value: m[2] });
      else if (fields.length && seg.trim()) fields[fields.length - 1].value += `  ${seg.trim()}`;
    }
    for (const f of fields) {
      const { cls, tz } = classifyLabel(f.label);
      const value = f.value.trim();
      const isMailWord = /^(from|to)$/i.test(f.label.trim());
      if (cls === "leg") {
        if (started(cur)) close();
        const pair = ROUTE_PAIR_RE.exec(value);
        if (pair && resolve) {
          const a = resolveCode(pair[1], resolve), b = resolveCode(pair[2], resolve);
          if (a.icao && b.icao) { cur.departure = a; cur.destination = b; }
        }
        readDateTime(value, cur, false);
      } else if (cls === "dep") {
        if (isMailWord && value.includes("@")) continue; // a mail header line, not a flight field
        const apt = findAirport(value, resolve, isMailWord);
        if (!apt && isMailWord) continue;
        if (cur.departure) close();
        cur.departure = apt;
        readDateTime(value, cur, true);
      } else if (cls === "arr") {
        if (isMailWord && value.includes("@")) continue;
        const apt = findAirport(value, resolve, isMailWord);
        if (!apt && isMailWord) continue;
        if (cur.destination && cur.departure) close();
        cur.destination = apt;
      } else if (cls === "date") {
        if (cur.date && (cur.departure || cur.destination)) close();
        const dh = findDate(value);
        if (dh) { cur.date = dh.iso; cur.notes.push(...dh.notes); }
      } else if (cls === "time") {
        if (!cur.time) {
          readDateTime(value, cur, true, !cur.date, true);
          if (cur.time && !cur.tz) cur.tz = tz;
        }
      } else if (cls === "tail") {
        const t = tailFromLabelled(value);
        if (!started(cur) && !drafts.length) mailTail = t;
        else cur.tail = t;
      } else if (cls === "trip") {
        tripRef = tripRef ?? tripRefFrom(value);
      }
    }
  }
  close();
  return drafts.map((d) => {
    if (!d.tail && mailTail) {
      d.tail = mailTail;
      if (drafts.length > 1) d.notes.push("the mail names one tail for all of its legs");
    }
    return finishLeg(d, "labelled", tripRef);
  });
}

// ── layout 3: a one-line route ───────────────────────────────────────────────

function parseRouteLines(lines: string[], resolve: AirportResolver | undefined, tripRef: string | null): ParsedLeg[] {
  const legs: ParsedLeg[] = [];
  for (const line of lines) {
    const pair = ROUTE_PAIR_RE.exec(line);
    if (!pair) continue;
    const a = resolveCode(pair[1], resolve), b = resolveCode(pair[2], resolve);
    // both must be airports in the table: without one, two capitalised words are not a route
    if (!a.icao || !b.icao) continue;
    const d = emptyDraft();
    d.departure = a;
    d.destination = b;
    const rest = line.slice(0, pair.index) + " " + line.slice(pair.index + pair[0].length);
    // four bare digits count as a time only behind a departure-time word
    readDateTime(rest, d, false);
    if (!d.time) {
      const labelled = /\b(?:etd|std|dep|departs?|off)\b\.?:?\s*([01]\d|2[0-3])([0-5]\d)(?![\d:/-])/i.exec(rest);
      if (labelled) d.time = `${labelled[1]}:${labelled[2]}`;
    }
    d.tail = findNNumber(rest);
    legs.push(finishLeg(d, "route_line", tripRef));
  }
  return legs;
}

// ── entry point ──────────────────────────────────────────────────────────────

/** Reads the legs a schedule mail states. Deterministic: the same subject and
 *  text always give the same answer. */
export function parseScheduleEmail(subject: string, text: string, opts: ParseOptions = {}): ParseResult {
  const lines = prepareLines(text || "");
  const tripRef = tripRefAnywhere(subject || "") ?? tripRefAnywhere(lines.join("\n"));
  const candidates = [
    parseTable(lines, opts.resolveAirport, tripRef),
    parseLabelled(lines, opts.resolveAirport, tripRef),
    parseRouteLines(lines, opts.resolveAirport, tripRef),
  ];
  const complete = (legs: ParsedLeg[]): number => legs.filter((l) => l.missing.length === 0).length;
  let best = candidates[0];
  for (const c of candidates) {
    if (complete(c) > complete(best) || (complete(best) === 0 && best.length === 0 && c.length > 0)) best = c;
  }
  if (!best.length) return { legs: [], reason: "no departure, destination, date and time were found in a layout this reader knows" };
  return { legs: best, reason: null };
}

function dropElement(html: string, tag: string): string {
  const lower = html.toLowerCase();
  let out = "";
  let i = 0;
  for (;;) {
    const open = lower.indexOf(`<${tag}`, i);
    if (open < 0) return out + html.slice(i);
    out += html.slice(i, open);
    const close = lower.indexOf(`</${tag}`, open);
    const end = close < 0 ? -1 : lower.indexOf(">", close);
    if (end < 0) return out;
    i = end + 1;
  }
}

/** Plain text from an HTML-only mail: rows become lines and cells become
 *  tab-separated, so an HTML table reads as layout 1. Tags are dropped, not
 *  interpreted; nothing is fetched and no script runs. */
export function htmlToText(html: string): string {
  let h = html;
  for (const tag of ["script", "style", "head"]) h = dropElement(h, tag);
  return h
    .replace(/<\/(td|th)>/gi, "\t")
    .replace(/<br\s*\/?>|<\/(p|div|tr|li|h[1-6]|table)>/gi, "\n")
    .replace(/<[^>]*>/g, "")
    .replace(/&nbsp;/gi, " ").replace(/&lt;/gi, "<").replace(/&gt;/gi, ">")
    .replace(/&quot;/gi, '"').replace(/&#39;|&apos;/gi, "'")
    .replace(/&#(\d{1,7});/g, (_m, n: string) => (Number(n) <= 0x10ffff ? String.fromCodePoint(Number(n)) : " "))
    .replace(/&amp;/gi, "&")
    .split("\n").map((l) => l.replace(/[\t ]+$/, "")).join("\n");
}
