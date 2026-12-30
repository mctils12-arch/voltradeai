// cloudCard - the words of the 3D weather layer: the row's line, the colors'
// names, and the card a tap opens. Each height says whether it was measured or
// worked out, and by what. Never for flying. Pure.

import { fmtClock, fmtClockDay, type ClockOpts } from "../timeDisplay.ts";
import { M_PER_FT, fmtKm, fmtMeters, type UnitSystem } from "../units.ts";
import { BASE_FROM } from "./column.ts";
import type { CloudTimes } from "./view.ts";
import type { SpotReading } from "./worker.ts";

export const NOT_FOR_FLYING = "Not for flying.";

/** "31,700 ft" or "9,650 m": as exact as these heights are, no more */
export function cloudHeight(m: number, units: UnitSystem): string {
  const step = units === "imperial" ? 100 * M_PER_FT : 50, r = Math.round(m / step) * step;
  return fmtMeters(r, 0, units).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

/** the row's line: how old each part is, and what is missing */
export function cloudNote(t: CloudTimes, nowMs: number, clock: ClockOpts = {}): string {
  const at = (ms: number): string => fmtClockDay(ms, nowMs, clock), out: string[] = [];
  if (t.skyMs == null) {
    if (t.modelMs == null) return t.failed.world ? "the satellite pictures did not load, trying again" : "loading the satellite pictures";
    const model = `NOAA's forecast for ${at(t.modelMs)}`;
    out.push(t.close ? `clouds ${at(t.close.atMs)} here (${t.close.name}), elsewhere ${model}` : `clouds from ${model}`, t.failed.world ? "the satellite pictures did not load, trying again" : "the satellite pictures are loading");
  } else out.push(t.close ? `clouds ${at(t.close.atMs)} here (${t.close.name}), ${at(t.skyMs)} worldwide` : `clouds seen ${at(t.skyMs)}`);
  if (t.failed.rain && t.rainMs == null) out.push("rain radar did not load");
  else if (t.rainMs != null) out.push(`US rain ${at(t.rainMs)}`);
  out.push(t.stations > 0 ? `cloud bases measured at ${t.stations.toLocaleString("en-US")} airports, estimated between them` : "cloud bases estimated");
  if (t.failed.world && t.skyMs != null) out.push("the newest satellite picture did not load");
  return `${out.join(", ")}. ${NOT_FOR_FLYING}`;
}

export interface CloudCard {
  kind: "weather"; title: string; subtitle: string; peek: string;
  stats: Array<{ label: string; value: string }>;
  facts: Array<{ label: string; value: string }>;
  body: string; sourceTag: string; sourceUrl: string;
}

export const rainWords = (dbz: number): string => (dbz < 20 ? "very light rain or drizzle" : dbz < 30 ? "light rain" : dbz < 40 ? "rain" : dbz < 50 ? "heavy rain" : dbz < 58 ? "very heavy rain" : "very heavy rain, hail possible");
const COVER: Record<string, string> = { CLR: "clear", SKC: "clear", NSC: "no cloud that matters to flying", NCD: "no cloud found", CAVOK: "clear below 5,000 ft", FEW: "a few clouds", SCT: "scattered clouds", BKN: "broken clouds", OVC: "overcast", OVX: "sky hidden by fog, snow or rain" };

/** The card for one tapped spot. */
export function cloudCard(s: SpotReading, lon: number, lat: number, units: UnitSystem, clock: ClockOpts = {}, nowMs = Date.now()): CloudCard {
  const at = (ms: number): string => fmtClockDay(ms, nowMs, clock), h = (m: number): string => cloudHeight(m, units), a = s.airport;
  const airport = a ? `${a.id}, ${fmtKm(a.km, 0, units)} away, at ${at(a.atMs)}` : "";
  const top = s.topBy === "goes" ? `measured by ${s.satellite} at ${at(s.skyAtMs)}` : s.topBy === "mosaic" ? `estimated from how cold the cloud is, seen from space at ${at(s.skyAtMs)}` : s.early ? `from NOAA's forecast for ${at(s.skyAtMs)}: the satellite picture is still loading` : "from a forecast: no satellite sees this far north or south well", seen = s.topBy === "model" ? "NOAA's forecast for" : "Seen from space at";
  const base = s.from === BASE_FROM.airport ? `measured at ${airport}` : s.from === BASE_FROM.model ? "estimated: where NOAA's forecast says rising air starts to form cloud" : "estimated from how thick the cloud looks from space";
  const rain = s.rain && s.rain.dbz >= 10 ? s.rain : null, low = Math.max(0, s.baseM);
  return {
    kind: "weather",
    title: s.cloud ? `Cloud, ${h(low).replace(/ \D+$/, "")} to ${h(s.topM)}` : rain ? "Rain, with little cloud seen above it" : "Little or no cloud here",
    subtitle: rain ? `${rainWords(rain.dbz)[0].toUpperCase()}${rainWords(rain.dbz).slice(1)} at ${at(rain.atMs)}` : `${seen} ${at(s.skyAtMs)}`,
    peek: s.cloud ? `Base ${s.from === BASE_FROM.airport ? "measured" : "estimated"}, ${s.topBy === "model" ? "forecast for" : "seen"} ${fmtClock(s.skyAtMs, clock)}` : `${s.topBy === "model" ? "Forecast for" : "Seen"} ${fmtClock(s.skyAtMs, clock)}`,
    stats: s.cloud ? [{ label: "BASE", value: h(low) }, { label: "TOP", value: h(s.topM) }, { label: "BASE IS", value: s.from === BASE_FROM.airport ? "measured" : "estimated" }] : [],
    facts: [
      ...(s.cloud ? [
        { label: "Cloud base", value: `${h(low)} above the sea, ${base}` },
        { label: "Cloud top", value: `${h(s.topM)} above the sea, ${top}` },
        ...(s.under ? [{ label: "Below it", value: "more low cloud likely, from NOAA's forecast: satellites can't see under the high cloud" }] : []),
      ] : []),
      ...(rain ? [{ label: "Rain radar", value: `${rainWords(rain.dbz)} (${rain.dbz} dBZ)${rain.topKm > 0 ? `, up to ${h(rain.topKm * 1000)}` : ""}, at ${at(rain.atMs)}` }] : []),
      ...(a ? [{ label: "Nearest airport", value: `${airport}: ${a.baseFt == null ? COVER[a.cover ?? ""] ?? "no cloud height reported" : `${COVER[a.cover ?? ""] ?? "cloud"} at ${cloudHeight(a.baseFt * M_PER_FT, units)} above the airport`}` }] : []),
      { label: "Place", value: `${Math.abs(lat).toFixed(2)}°${lat >= 0 ? "N" : "S"} ${Math.abs(lon).toFixed(2)}°${lon >= 0 ? "E" : "W"}` },
    ],
    body: `Where clouds are and how thick they look comes from weather satellites. Airports measure the base above themselves, most in the US only up to ${cloudHeight(12000 * M_PER_FT, units)}. Between airports the base is an estimate, drawn softer. The small billows are for looks. ${NOT_FOR_FLYING}`,
    sourceTag: "NOAA",
    sourceUrl: "https://registry.opendata.aws/noaa-goes/",
  };
}
