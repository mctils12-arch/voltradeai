// timeDisplay — ONE site-wide setting for how clock times are shown on the
// map (Mike, Map Master Prompt Part 16, 2026-12-15: "one site-wide
// time-display setting next to the units setting … Local (default, the
// viewer's own time zone with its abbreviation, e.g. 4:40 PM EST), Zulu
// (1640Z), and optionally the destination airport's local time. Persisted
// like the units setting, and every time on the map … goes through it. No
// hardcoded Zulu-only strings.").
//
// Same shape as lib/units.ts (read/get/set/subscribe, localStorage-guarded,
// hermetic). Times are always stored and computed as epoch ms (UTC); only
// display converts. Local reads the device's own zone through Intl (never
// guessed from anything else); destination-local reads the airport's zone
// from its coordinates (tz-lookup, CC0) and falls back to Local, saying so,
// when there is no destination. DST is the browser's IANA database
// evaluated AT the displayed instant, so a time on the other side of a DST
// change carries that side's abbreviation.

import tzlookup from "@photostructure/tz-lookup";

export type TimeMode = "local" | "zulu" | "dest";

export const TIME_PREF_KEY = "vt-time-display";
const DEFAULT_MODE: TimeMode = "local";

export function readTimePref(): TimeMode {
  try {
    const v = globalThis.localStorage?.getItem(TIME_PREF_KEY);
    if (v === "local" || v === "zulu" || v === "dest") return v;
  } catch (e) { void e; /* no storage (SSR/tests) */ }
  return DEFAULT_MODE;
}

let current: TimeMode = readTimePref();
const listeners = new Set<() => void>();

export function getTimeMode(): TimeMode {
  return current;
}

export function setTimeMode(m: TimeMode): void {
  if (m === current) return;
  current = m;
  try { globalThis.localStorage?.setItem(TIME_PREF_KEY, m); } catch (e) { void e; /* best-effort */ }
  listeners.forEach((fn) => { try { fn(); } catch (e) { void e; /* listener owns its errors */ } });
}

/** Subscribe to setting changes (useSyncExternalStore-compatible). */
export function subscribeTimeMode(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/** The IANA zone at a point (an airport), or null if the lookup fails. */
export function zoneAt(lat: number, lon: number): string | null {
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  try { return tzlookup(lat, lon); } catch { return null; }
}

export interface ClockOpts {
  /** override the setting (tests, a forced Zulu field) */
  mode?: TimeMode;
  /** the destination airport's IANA zone, for "dest" */
  destZone?: string | null;
  /** override the device zone (tests); undefined = the device's own */
  localZone?: string;
  /** include seconds */
  seconds?: boolean;
}

/** "16:40Z" (the site's existing aviation convention; "16:40:05Z" with seconds) */
export function fmtZuluClock(ms: number, seconds = false): string {
  const d = new Date(ms);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getUTCHours())}:${p(d.getUTCMinutes())}${seconds ? `:${p(d.getUTCSeconds())}` : ""}Z`;
}

function fmtZoned(ms: number, zone: string | undefined, seconds = false): string {
  // "4:40 PM EST" — hour/minute in that zone, with the zone's short name at
  // that instant (EST vs EDT is decided by the instant, not by today). ICU
  // puts a narrow no-break space before AM/PM; plain space reads the same.
  // formatters are cached: the flight profile's clock calls this per frame
  const key = `${zone ?? ""}|${seconds ? 1 : 0}`;
  let f = FMT_CACHE.get(key);
  if (!f) {
    f = new Intl.DateTimeFormat("en-US", {
      hour: "numeric", minute: "2-digit", ...(seconds ? { second: "2-digit" as const } : {}), timeZone: zone, timeZoneName: "short",
    });
    if (FMT_CACHE.size > 32) FMT_CACHE.clear();
    FMT_CACHE.set(key, f);
  }
  return f.format(new Date(ms)).replace(/[\u202f\u00a0]/g, " ");
}
const FMT_CACHE = new Map<string, Intl.DateTimeFormat>();

/** The zone a mode displays in (undefined = the device's own; "UTC" for Zulu). */
function zoneFor(o: ClockOpts): string | undefined {
  const mode = o.mode ?? current;
  if (mode === "zulu") return "UTC";
  if (mode === "dest" && o.destZone) return o.destZone;
  return o.localZone;
}

/** fmtClock, with "Nov 21 " in front when the instant is not on the same
 *  calendar day as `nowMs` in the displayed zone. */
export function fmtClockDay(ms: number, nowMs: number, o: ClockOpts = {}): string {
  const t = fmtClock(ms, o);
  if (!Number.isFinite(ms) || !Number.isFinite(nowMs)) return t;
  try {
    const day = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: zoneFor(o) });
    const a = day.format(new Date(ms)), b = day.format(new Date(nowMs));
    return a === b ? t : `${a} ${t}`;
  } catch { return t; }
}

/** One clock time in the chosen mode: "4:40 PM EST" | "16:40Z" | "8:40 PM GMT+1 at destination". */
export function fmtClock(ms: number, o: ClockOpts = {}): string {
  if (!Number.isFinite(ms)) return "—";
  const mode = o.mode ?? current;
  if (mode === "zulu") return fmtZuluClock(ms, o.seconds);
  if (mode === "dest" && o.destZone) {
    try { return `${fmtZoned(ms, o.destZone, o.seconds)} at destination`; } catch (e) { void e; /* unknown zone: fall through */ }
  }
  try { return fmtZoned(ms, o.localZone, o.seconds); } catch { return fmtZuluClock(ms, o.seconds); }
}

/** The calendar date "2026-12-06" at an instant in a zone (undefined = the device's own). */
function ymdIn(ms: number, zone: string | undefined): string {
  if (zone === "UTC") return new Date(ms).toISOString().slice(0, 10);
  const parts = new Intl.DateTimeFormat("en-US", { year: "numeric", month: "2-digit", day: "2-digit", timeZone: zone }).formatToParts(new Date(ms));
  const get = (t: string) => parts.find((p) => p.type === t)?.value ?? "";
  return `${get("year")}-${get("month")}-${get("day")}`;
}

/** A date and a clock time in the chosen mode, the date being the calendar
 *  day in the displayed zone: "2026-12-06 4:40 PM EST" | "2026-12-06 16:40Z"
 *  | "2026-12-07 8:40 AM GMT+9 at destination". The one date+time display
 *  for the map (replay stamps, the Time Machine, status lines). */
export function fmtDateTime(ms: number, o: ClockOpts = {}): string {
  if (!Number.isFinite(ms)) return "—";
  let day: string;
  try { day = ymdIn(ms, zoneFor(o)); } catch { try { day = ymdIn(ms, o.localZone); } catch { day = new Date(ms).toISOString().slice(0, 10); } }
  return `${day} ${fmtClock(ms, o)}`;
}

/** "2026-12-06 20:12 UTC": the FIXED-UTC record stamp, NOT the time setting.
 *  Only for text whose exact wording a test pins (the data-quality table, the
 *  Time Machine axis helper, the cable-ship card); new map text uses
 *  fmtDateTime / fmtClock so the Local / Zulu setting applies. */
export function fmtUtcStamp(ms: number): string {
  if (!Number.isFinite(ms)) return "—";
  return `${new Date(ms).toISOString().slice(0, 16).replace("T", " ")} UTC`;
}

/** "38 min" / "2 h 5 min" / "now" for a span in ms (rounded to the minute). */
export function fmtSpan(ms: number): string {
  const mins = Math.round(Math.abs(ms) / 60_000);
  if (mins === 0) return "now";
  return mins >= 60 ? `${Math.floor(mins / 60)} h${mins % 60 ? ` ${mins % 60} min` : ""}` : `${mins} min`;
}

/** "45 s" / "3 min": how old a read is, to the second under 90 s (the
 *  cards' "Fetched … ago" / "Read … ago" source lines; one copy, was two). */
export function fmtAge(ms: number): string {
  const s = Math.max(0, Math.round(ms / 1000));
  return s < 90 ? `${s} s` : `${Math.round(s / 60)} min`;
}

/** "in 38 min" / "25 min ago" / "now" */
export function fmtRelative(ms: number, nowMs: number): string {
  const d = ms - nowMs;
  const s = fmtSpan(d);
  return s === "now" ? "now" : d > 0 ? `in ${s}` : `${s} ago`;
}

/** "ETA 4:40 PM EST, in 38 min" */
export function fmtEta(etaMs: number, nowMs: number, o: ClockOpts = {}): string {
  return `ETA ${fmtClock(etaMs, o)}, ${fmtRelative(etaMs, nowMs)}`;
}

/** The setting's label for the panel: "Local (EST)" etc. */
export function timeModeLabel(m: TimeMode, nowMs: number, localZone?: string): string {
  if (m === "zulu") return "Zulu";
  if (m === "dest") return "Dest.";
  try {
    const abbr = new Intl.DateTimeFormat("en-US", { timeZone: localZone, timeZoneName: "short" })
      .formatToParts(new Date(nowMs)).find((p) => p.type === "timeZoneName")?.value;
    return abbr ? `Local (${abbr})` : "Local";
  } catch { return "Local"; }
}
