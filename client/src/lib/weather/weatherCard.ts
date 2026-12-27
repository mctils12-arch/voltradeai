// weatherCard — the words for the wind and temperature layers: map labels,
// the row's status line, and the card a tap opens. Pure.
//
// Wind is written the way every weather report gives it: the direction it
// comes FROM. Knots first (the site's rule for wind), then mph or m/s.

import { compassPoint } from "../meteors.ts";
import { fmtClock, type ClockOpts } from "../timeDisplay.ts";
import { fmtCelsius, fmtKm, fmtMeters, fmtMetersPerSec, type UnitSystem } from "../units.ts";
import { CALM_KT, M_S_TO_KT } from "./field.ts";
import type { PointReading } from "./fieldEngine.ts";
import type { GfsStep } from "./gfs.ts";

/** heights the two fields are published at */
export const WIND_HEIGHT_M = 10;
export const TEMP_HEIGHT_M = 2;

const FROM_WORDS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"];
export const fromWords = (deg: number): string => FROM_WORDS[Math.round((((deg % 360) + 360) % 360) / 45) % 8];

export const windKt = (ms: number): number => Math.round(ms * M_S_TO_KT);
/** "12 kt" on the map */
export const windLabel = (ms: number): string => `${windKt(ms)} kt`;
/** "36°F" on the map */
export const tempLabel = (c: number, units: UnitSystem): string => fmtCelsius(c, 0, units).replace(" °", "°").replace(/^-0°/, "0°");

/** the layer row's note: which hour this is and how high */
export function weatherNote(kind: "wind" | "temp", step: GfsStep, units: UnitSystem, clock: ClockOpts = {}): string {
  const h = fmtMeters(kind === "wind" ? WIND_HEIGHT_M : TEMP_HEIGHT_M, 0, units);
  return `NOAA forecast for ${fmtClock(step.validMs, clock)}, ${h} above the ground`;
}

export interface WeatherCard {
  kind: "weather";
  title: string;
  subtitle: string;
  peek: string;
  stats: Array<{ label: string; value: string }>;
  facts: Array<{ label: string; value: string }>;
  body: string;
  sourceTag: string;
  sourceUrl: string;
}

/** The card for one tapped point; null when neither layer has a value there. */
export function weatherCard(p: PointReading, step: GfsStep, units: UnitSystem, clock: ClockOpts = {}): WeatherCard | null {
  const wind = p.windMs !== null && p.windFrom !== null ? { ms: p.windMs, from: Math.round(p.windFrom) % 360 || 360 } : null;
  if (!wind && p.tempC === null) return null;
  const calm = wind !== null && wind.ms * M_S_TO_KT < CALM_KT;
  const temp = p.tempC === null ? null : tempLabel(p.tempC, units);
  const windLine = !wind ? null : calm ? "Calm wind" : `Wind from the ${fromWords(wind.from)} at ${windKt(wind.ms)} kt`;
  const at = `${Math.abs(p.lat).toFixed(2)}°${p.lat >= 0 ? "N" : "S"} ${Math.abs(p.lon).toFixed(2)}°${p.lon >= 0 ? "E" : "W"}`;
  return {
    kind: "weather",
    title: windLine ? [windLine, temp].filter(Boolean).join(", ") : `Air temperature ${temp}`,
    subtitle: `NOAA forecast for ${fmtClock(step.validMs, clock)}`,
    // the title already carries the numbers: the folded bar adds the hour
    peek: `NOAA forecast for ${fmtClock(step.validMs, clock)}`,
    stats: [
      ...(wind ? [
        { label: "WIND KT", value: String(windKt(wind.ms)) },
        { label: "FROM", value: calm ? "calm" : `${compassPoint(wind.from)} ${wind.from}°` },
      ] : []),
      ...(temp ? [{ label: "TEMP", value: temp }] : []),
    ],
    facts: [
      ...(wind ? [
        { label: "Wind speed", value: `${windKt(wind.ms)} kt (${fmtMetersPerSec(wind.ms, units)})` },
        { label: "Wind comes from", value: calm ? "no steady direction" : `the ${fromWords(wind.from)}, ${wind.from}° true` },
        { label: "Wind height", value: `${fmtMeters(WIND_HEIGHT_M, 0, units)} above the ground` },
      ] : []),
      ...(p.tempC !== null ? [
        { label: "Air temperature", value: fmtCelsius(p.tempC, 0, units).replace(/^-0 /, "0 ") },
        { label: "Temperature height", value: `${fmtMeters(TEMP_HEIGHT_M, 0, units)} above the ground` },
      ] : []),
      { label: "Forecast for", value: fmtClock(step.validMs, clock) },
      { label: "Model run", value: fmtClock(step.runMs, clock) },
      { label: "Place", value: at },
    ],
    body:
      "A forecast from NOAA's Global Forecast System, not a reading from a weather station. " +
      `Its points are about ${fmtKm(28, 0, units)} apart and the map blends between them, so gusts, sea breezes and ` +
      "mountain valleys can differ from what is shown.",
    sourceTag: "NOAA GFS",
    sourceUrl: "https://www.nco.ncep.noaa.gov/pmb/products/gfs/",
  };
}

/** what a tap says when the 3D clouds are on too (lib/clouds3d/cloudCard.ts) */
export type SkyCard = Omit<WeatherCard, "kind"> & { kind: "weather" };

/** One card for one tap: the cloud's, with the wind and temperature under it; with no cloud or rain there, the weather's own, with a line on the sky. */
export function withSky(w: WeatherCard, sky: SkyCard): WeatherCard {
  const place = w.facts.filter((f) => f.label === "Place");
  if (!sky.stats.length && !sky.facts.some((f) => f.label === "Rain radar")) {
    return { ...w, facts: [...w.facts.filter((f) => f.label !== "Place"), { label: "Clouds", value: `little or none. ${sky.subtitle}` }, ...place] };
  }
  const own = w.facts.filter((f) => f.label !== "Place" && f.label !== "Model run");
  return {
    ...sky,
    facts: [...sky.facts.filter((f) => f.label !== "Place"), ...own.map((f) => (f.label === "Forecast for" ? { ...f, label: "Wind and temperature for" } : f)), ...place],
    body: `${sky.body}\n${w.title}: ${w.body[0].toLowerCase()}${w.body.slice(1)}`,
  };
}
