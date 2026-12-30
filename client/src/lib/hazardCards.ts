// The words on the hazard layers' cards (earthquakes, weather alerts, fire detections, volcanoes, buoys, border
// waits, radiation stations): plain text, times in the reader's Local / Zulu setting, and no more than the source says.
//
// Hermetic: no React, no maplibre. `npx tsx --test client/src/lib/hazardCards.test.ts`.

import { cardTime, titleCaseName, type KV } from "./cardText";
import { fmtClock, type ClockOpts } from "./timeDisplay";
import { fmtKm, getUnits, splitUnit, type UnitSystem } from "./units";

type Props = Record<string, unknown>;
const str = (v: unknown): string | null => { const s = v == null ? "" : String(v).trim(); return s && s !== "null" ? s : null; };
const num = (v: unknown): number | null => (v == null || v === "" || !Number.isFinite(Number(v)) ? null : Number(v));
const yes = (v: unknown): boolean => v === true || v === 1 || v === "true";

// ── earthquakes ─────────────────────────────────────────────────────────────
/** USGS sets its `tsunami` flag to 1 for large events in oceanic regions and 0 otherwise. The flag does not say that a
 *  tsunami did or will exist, so the card only points to where warnings are published. */
export const OCEAN_QUAKE_NOTE = "Large ocean quake. Check tsunami.gov for warnings.";
export const TSUNAMI_GOV = "https://www.tsunami.gov/";
const MAG_TYPE: Readonly<Record<string, string>> = {
  mw: "moment magnitude", mww: "moment magnitude", mwc: "moment magnitude", mwb: "moment magnitude", mwr: "moment magnitude",
  ml: "local (Richter) magnitude", mb: "body-wave magnitude", md: "duration magnitude", ms: "surface-wave magnitude", ms_20: "surface-wave magnitude",
};
/** "mww" -> "moment magnitude"; one we have no words for stays as the source wrote it. */
export const magnitudeTypeWords = (t: unknown): string | null => { const s = str(t); return s && (MAG_TYPE[s.toLowerCase()] ?? s); };

/** "17 km NNE of Parral, Mexico" in the reader's own units; a place with no distance as written. */
export const quakePlace = (place: unknown, units: UnitSystem = getUnits()): string =>
  (str(place) ?? "").replace(/^(\d+(?:\.\d+)?) ?km (?=[NSEW]{1,3} of )/i, (_m, km: string) => `${fmtKm(Number(km), 0, units)} `);

export interface QuakeCard { title: string; subtitle: string; stats: KV[]; body: string; links: { label: string; href: string }[]; sourceTag: string }
export function quakeCard(p: Props, units: UnitSystem = getUnits(), clock: ClockOpts = {}): QuakeCard {
  const mag = num(p.mag), depth = num(p.depth), ocean = yes(p.tsunami);
  const d = depth == null ? null : splitUnit(fmtKm(depth, 0, units));
  const stats: KV[] = [{ label: "Mag", value: mag == null ? "—" : `M${mag.toFixed(1)}` }];
  if (d) stats.push({ label: `Depth${d.unit ? ` ${d.unit}` : ""}`, value: d.num });
  if (str(p.status)) stats.push({ label: "Status", value: str(p.status)! });
  const url = str(p.url), kind = str(p.type), measure = magnitudeTypeWords(p.magType);
  return {
    title: `M${mag == null ? "?" : mag.toFixed(1)}, ${quakePlace(p.place, units) || "location not stated"}`,
    subtitle: cardTime(p.time, clock) ?? "time not stated",
    stats,
    body: [
      ocean ? OCEAN_QUAKE_NOTE : null,
      kind && kind !== "earthquake" ? `Reported type: ${kind}` : null,
      measure ? `Measured as: ${measure}` : null,
      "\nUSGS Earthquake Hazards Program, shown as published. Not for safety-of-life use.",
    ].filter(Boolean).join("\n"),
    links: [...(ocean ? [{ label: "Tsunami warnings (tsunami.gov)", href: TSUNAMI_GOV }] : []), ...(url ? [{ label: "USGS event page", href: url }] : [])],
    sourceTag: "USGS",
  };
}

// ── weather alerts ──────────────────────────────────────────────────────────
export function alertCard(p: Props, clock: ClockOpts = {}): { title: string; subtitle: string; body: string } {
  const ends = cardTime(p.ends, clock);
  return {
    title: str(p.event) || "Weather alert",
    subtitle: ["National Weather Service", str(p.severity) ? `${str(p.severity)!.toLowerCase()} severity` : null].filter(Boolean).join(" · "),
    body: [str(p.area), ends ? `Ends ${ends}` : null, "\nOfficial National Weather Service alert, shown as published. " +
      "Not for safety-of-life use: see weather.gov for the official guidance."].filter(Boolean).join("\n"),
  };
}

// ── satellite fire detections ───────────────────────────────────────────────
/** FIRMS gives a UTC date and an HHMM number ("2026-12-16", 312). */
export function fireDetectedAt(date: unknown, hhmm: unknown, clock: ClockOpts = {}): string {
  const d = str(date), t = str(hhmm)?.padStart(4, "0");
  return (d && t && /^\d{4}$/.test(t) ? cardTime(`${d} ${t.slice(0, 2)}:${t.slice(2)}`, clock) : null) ?? d ?? "time not stated";
}

// ── border waits ────────────────────────────────────────────────────────────
const US_ZONE_HOURS: Readonly<Record<string, number>> = { AST: -4, ADT: -3, EST: -5, EDT: -4, CST: -6, CDT: -5, MST: -7, MDT: -6, PST: -8, PDT: -7, AKST: -9, AKDT: -8 };
/** CBP writes a lane's update as "At 2:00 pm CDT", "En 2:00 pm CDT" or "At Noon EST", with no date: the last time that
 *  clock was reached before `now`. Null when it says something else. */
export function borderUpdateMs(text: unknown, now: number = Date.now()): number | null {
  const s = str(text);
  const m = s === null ? null : /(?:(\d{1,2}):(\d{2})\s*([ap])\.?m\.?|(noon|midnight|mediod[ií]a|medianoche))\s+([A-Z]{3,4})\b/i.exec(s);
  const zone = m && US_ZONE_HOURS[m[5].toUpperCase()];
  if (!m || zone == null) return null;
  const hour = m[4] ? (/^(noon|mediod)/i.test(m[4]) ? 12 : 0) : (Number(m[1]) % 12) + (m[3].toLowerCase() === "p" ? 12 : 0);
  const day = 86_400_000, local = now + zone * 3_600_000;
  let at = Math.floor(local / day) * day + (hour * 60 + (m[4] ? 0 : Number(m[2]))) * 60_000 - zone * 3_600_000;
  if (at > now + 10 * 60_000) at -= day; // a clock a few minutes ahead of ours is still today's
  return at;
}
/** "updated 3:00 PM EST", in the reader's setting; the source's own words when they can't be read as a time. */
export function borderUpdatedText(text: unknown, now: number = Date.now(), clock: ClockOpts = {}): string | null {
  const ms = borderUpdateMs(text, now), s = str(text);
  return ms != null ? `updated ${fmtClock(ms, clock)}` : s ? `updated ${s.replace(/^(At|En)\s+/i, "")}` : null;
}
const LANE_STATUS: Readonly<Record<string, string>> = { demora: "delay", "sin demora": "no delay", "carriles cerrados": "lanes closed", "actualización pendiente": "update pending" };
/** CBP's Spanish feed rows in English; anything else as written. */
export const laneStatusWords = (s: unknown): string => { const t = str(s); return t ? LANE_STATUS[t.toLowerCase()] ?? t : "not stated"; };

// ── NCI county cancer rates ─────────────────────────────────────────────────
const NCI_STATE_NOTE = /^\[P\d+ note\]$/;
/** A county's rate, or why there is none. NCI withholds a rate under 16 records; where its table carries a "[P1 note]"
 *  in the trend column instead (every Kansas county's incidence), the reason is a state rule and no count is implied. */
export function countyRateText(rate: unknown, trend: unknown): string {
  const n = num(rate), t = str(trend);
  if (n != null) return `${n} per 100,000 (trend: ${t && !NCI_STATE_NOTE.test(t) ? t : "not stated"})`;
  return t && NCI_STATE_NOTE.test(t)
    ? "not released for this county; the source gives a state rule as the reason"
    : "not shown: fewer than 16 reported records";
}

// ── nuclear tests ───────────────────────────────────────────────────────────
/** "TRINITY" -> "Trinity"; the catalogue's "NA" -> "Unnamed test, 1962". */
export function nuclearTestName(name: unknown, date: unknown): string {
  const n = str(name), year = /^\d{4}/.exec(str(date) ?? "")?.[0];
  return n && n.toUpperCase() !== "NA" ? titleCaseName(n) : year ? `Unnamed test, ${year}` : "Unnamed test";
}
