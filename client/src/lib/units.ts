// units — ONE user preference (imperial | metric) that every user-facing
// measurement on the site renders through (human directive 2026-07-13:
// "have the ability to change these variables all over to imperial system
// or metric ... and always transfer this info or feature when adding new
// data sources").
//
// CONTRACT for new data sources/layers: store and compute in the source's
// native units (usually SI — never convert archived data), and render ANY
// distance/speed/temperature/length/mass through these formatters. Direct
// `${x} km`-style display strings in new code are a review defect.
//
// Deliberately NOT unit-switched (domain conventions, same in both systems):
// knots for vessels/aircraft/wind arrows, hPa for barometric pressure (NDBC/
// NWS marine convention), MW for plant capacity, Kelvin for fire radiative
// brightness, µSv/h for dose rate, earthquake magnitude.
//
// Hermetic: no React, no DOM requirement (localStorage guarded), pure
// conversion math — unit-testable with `npx tsx --test`.

export type UnitSystem = "imperial" | "metric";

export const UNITS_PREF_KEY = "vt-units";

// Imperial default: US-centric product (US grid, NYSE, FEMA, NOAA surfaces)
// and consistent with the weather layer's existing °F-default toggle.
const DEFAULT_SYSTEM: UnitSystem = "imperial";

export function readUnitsPref(): UnitSystem {
  try {
    const v = globalThis.localStorage?.getItem(UNITS_PREF_KEY);
    if (v === "imperial" || v === "metric") return v;
  } catch { /* no storage (SSR/tests) */ }
  return DEFAULT_SYSTEM;
}

let current: UnitSystem = readUnitsPref();
const listeners = new Set<() => void>();

export function getUnits(): UnitSystem {
  return current;
}

export function setUnits(u: UnitSystem): void {
  if (u === current) return;
  current = u;
  try { globalThis.localStorage?.setItem(UNITS_PREF_KEY, u); } catch { /* best-effort */ }
  listeners.forEach((fn) => { try { fn(); } catch { /* listener owns its errors */ } });
}

/** Subscribe to preference changes (useSyncExternalStore-compatible). */
export function subscribeUnits(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

// ── conversions (exact factors) ──────────────────────────────────────────────
// The ONE home of these factors on the client: a source-grep test
// (units.ratchet.test.ts) fails if a 1.852 / 1852 / 0.3048 literal appears
// anywhere else under client/src (lib/mapScale.ts keeps its own, by design).
export const KM_PER_MI = 1.609344;
/** international nautical mile, exact */
export const KM_PER_NM = 1.852;
export const M_PER_NM = 1852;
/** international foot, exact */
export const M_PER_FT = 0.3048;
const KG_PER_SHORT_TON = 907.18474;

// ── formatters ───────────────────────────────────────────────────────────────
// All take the value in the source's native METRIC unit and return a display
// string in the CURRENT system (or an explicit `system` for testability).
// null/undefined/NaN → "no data" (matching the buoy card's honesty rule:
// a missing sensor is not a zero).

const bad = (v: unknown): v is null | undefined =>
  v == null || Number.isNaN(Number(v));

/** Distance in km → "85 km" | "53 mi". */
export function fmtKm(km: number | null | undefined, digits = 0, system: UnitSystem = current): string {
  if (bad(km)) return "no data";
  return system === "imperial"
    ? `${(Number(km) / KM_PER_MI).toFixed(digits)} mi`
    : `${Number(km).toFixed(digits)} km`;
}

/** Length/altitude in meters → "12 m" | "39 ft". */
export function fmtMeters(m: number | null | undefined, digits = 0, system: UnitSystem = current): string {
  if (bad(m)) return "no data";
  return system === "imperial"
    ? `${(Number(m) / M_PER_FT).toFixed(digits)} ft`
    : `${Number(m).toFixed(digits)} m`;
}

/** Compact altitude for axis ticks and stat chips, meters → "106k ft" | "32 km". */
export function fmtAltitudeCompact(m: number | null | undefined, system: UnitSystem = current): string {
  if (bad(m)) return "no data";
  return system === "imperial"
    ? `${Math.round(Number(m) / M_PER_FT / 1000)}k ft`
    : `${Math.round(Number(m) / 1000)} km`;
}

/** Wave height & similar small lengths in meters → "0.6 m" | "2.0 ft". */
export function fmtMetersSmall(m: number | null | undefined, system: UnitSystem = current): string {
  return fmtMeters(m, 1, system);
}

/** Pipe diameters & similar sizes in millimetres → "914 mm" | "36 in". */
export function fmtMillimeters(mm: number | null | undefined, system: UnitSystem = current): string {
  if (bad(mm)) return "no data";
  return system === "imperial"
    ? `${(Number(mm) / (M_PER_FT * 1000 / 12)).toFixed(0)} in`
    : `${Number(mm).toFixed(0)} mm`;
}

/** Small sizes published in INCHES (hail stones) → "1.75 in" | "44 mm". The source
 *  unit stays inches; only display converts (2026-12-16, severe storms layer). */
export function fmtInches(inches: number | null | undefined, digits = 2, system: UnitSystem = current): string {
  if (bad(inches)) return "no data";
  return system === "imperial"
    ? `${Number(inches).toFixed(digits)} in`
    : `${(Number(inches) * 25.4).toFixed(0)} mm`;
}

/** Snow depth & similar lengths in centimetres → "81 cm" | "32 in" (2026-12-16, snow_depth layer). */
export function fmtCentimeters(cm: number | null | undefined, digits = 0, system: UnitSystem = current): string {
  if (bad(cm)) return "no data";
  return system === "imperial"
    ? `${(Number(cm) / 2.54).toFixed(digits)} in`
    : `${Number(cm).toFixed(digits)} cm`;
}

/** Speed in m/s → "3.0 m/s" | "6.7 mph". */
export function fmtMetersPerSec(ms: number | null | undefined, system: UnitSystem = current): string {
  if (bad(ms)) return "no data";
  return system === "imperial"
    ? `${(Number(ms) * 3600 / (KM_PER_MI * 1000)).toFixed(1)} mph`
    : `${Number(ms).toFixed(1)} m/s`;
}

/** Speed in km/h → "121 km/h" | "75 mph". */
export function fmtKmh(kmh: number | null | undefined, system: UnitSystem = current): string {
  if (bad(kmh)) return "no data";
  return system === "imperial"
    ? `${(Number(kmh) / KM_PER_MI).toFixed(0)} mph`
    : `${Number(kmh).toFixed(0)} km/h`;
}

/** Area in km² → "450 km²" | "174 mi²" (2026-12-16, GLM lightning flash
 *  area; storage stays km²). Under 10 shows one decimal. */
export function fmtKm2(km2: number | null | undefined, system: UnitSystem = current): string {
  if (bad(km2)) return "no data";
  const v = system === "imperial" ? Number(km2) / (KM_PER_MI * KM_PER_MI) : Number(km2);
  const s = Math.abs(v) < 10 ? v.toFixed(1) : Math.round(v).toLocaleString("en-US");
  return `${s} ${system === "imperial" ? "mi²" : "km²"}`;
}

/** Mass in kilograms → "18.2M t" | "20.0M short tons".
 *
 *  Compact, because cargo masses span kilograms to teragrams in one column and
 *  "18,173,621,123" is unreadable next to "22,349,471" — callers put the exact
 *  figure in a title/tooltip. The K/M/B/T scaling is done here rather than with
 *  `Intl.NumberFormat`'s compact notation so the output is byte-stable across
 *  ICU versions (a test asserting "18.2M t" must not depend on the runtime's
 *  CLDR data). "short tons" is spelled out: a US ton and a metric tonne differ
 *  by ~10%, so a bare "tons" would be genuinely ambiguous. */
export function fmtKilograms(kg: number | null | undefined, system: UnitSystem = current): string {
  if (bad(kg)) return "no data";
  const v = system === "imperial" ? Number(kg) / KG_PER_SHORT_TON : Number(kg) / 1000;
  const unit = system === "imperial" ? "short tons" : "t";
  const a = Math.abs(v);
  const scaled =
    a >= 1e12 ? `${(v / 1e12).toFixed(1)}T`
    : a >= 1e9 ? `${(v / 1e9).toFixed(1)}B`
    : a >= 1e6 ? `${(v / 1e6).toFixed(1)}M`
    : a >= 1e3 ? `${(v / 1e3).toFixed(1)}K`
    : v.toFixed(a > 0 && a < 1 ? 2 : 0);
  return `${scaled} ${unit}`;
}

/** Split a formatter's OUTPUT into { num, unit } for stat-chip layouts where
 *  the unit belongs in the LABEL ("ALT MI / 254" — satellite-UX design
 *  2026-07-18 §1). The value is still produced by the unit-system formatter —
 *  this only re-typesets it (plus thousands grouping on big integers, e.g.
 *  "17139" → "17,139"). "no data" and non-numeric strings pass through whole. */
export function splitUnit(formatted: string): { num: string; unit: string | null } {
  const i = formatted.lastIndexOf(" ");
  if (i <= 0) return { num: formatted, unit: null };
  const rawNum = formatted.slice(0, i);
  const unit = formatted.slice(i + 1);
  if (!/^-?[\d.,]+$/.test(rawNum)) return { num: formatted, unit: null };
  const num = /^-?\d{5,}$/.test(rawNum) ? Number(rawNum).toLocaleString("en-US") : rawNum;
  return { num, unit };
}

/** Temperature in °C → "28.3 °C" | "82.9 °F". */
export function fmtCelsius(c: number | null | undefined, digits = 1, system: UnitSystem = current): string {
  if (bad(c)) return "no data";
  return system === "imperial"
    ? `${(Number(c) * 9 / 5 + 32).toFixed(digits)} °F`
    : `${Number(c).toFixed(digits)} °C`;
}

/** Floor / footprint area in m² → "6,000 m²" | "64,600 sq ft" (3 significant figures; data-centers layer, 2026-12-16).
 *  Under 10 it keeps 2 significant figures: a tracked fragment's radar size is often 0.02 m² (space junk layer). */
export function fmtSquareMeters(m2: number | null | undefined, system: UnitSystem = current): string {
  if (bad(m2)) return "no data";
  const v = system === "imperial" ? Number(m2) / (M_PER_FT * M_PER_FT) : Number(m2);
  const r = v >= 1000 ? Number(v.toPrecision(3)) : v >= 10 ? Math.round(v) : Number(v.toPrecision(2));
  return `${r.toLocaleString("en-US")} ${system === "imperial" ? "sq ft" : "m²"}`;
}

// ── area (2026-12-16, fire perimeters) ───────────────────────────────────────
/** Exact: 1 international acre = 4046.8564224 m² = 0.40468564224 ha. */
export const HA_PER_ACRE = 0.40468564224;

/** Land area. Takes ACRES, the native unit of US fire reporting (NIFC/IRWIN
 *  publish acres; archives are never converted) → "102,003 acres" |
 *  "41,279 ha". Under 10 shows one decimal ("2.7 acres") so a small spot
 *  fire does not read as zero; grouped thousands for large incidents. */
export function fmtAcres(acres: number | null | undefined, system: UnitSystem = current): string {
  if (bad(acres)) return "no data";
  const v = system === "imperial" ? Number(acres) : Number(acres) * HA_PER_ACRE;
  const unit = system === "imperial" ? "acres" : "ha";
  const a = Math.abs(v);
  const s = a < 10 ? (a === 0 ? "0" : v.toFixed(1)) : Math.round(v).toLocaleString("en-US");
  return `${s} ${unit}`;
}

/** Volumetric flow (river discharge) in m³/s → "4,842 m³/s" | "171,000 ft³/s".
 *  USGS publishes ft³/s natively — callers convert to m³/s (× CFS_TO_M3S) only
 *  for this call; archives keep the native unit. Added 2026-12-16 for the
 *  national river-gauge card. */
export const CFS_TO_M3S = 0.028316846592;
export function fmtCubicMetersPerSec(m3s: number | null | undefined, system: UnitSystem = current): string {
  if (bad(m3s)) return "no data";
  const v = system === "imperial" ? Number(m3s) / CFS_TO_M3S : Number(m3s);
  const unit = system === "imperial" ? "ft³/s" : "m³/s";
  const a = Math.abs(v);
  const s = a >= 100 ? Math.round(v).toLocaleString("en-US") : v.toFixed(a >= 10 ? 1 : 2);
  return `${s} ${unit}`;
}

/** Global Energy Monitor's "ttpa" is thousand metric tonnes per annum: 1950 -> "1.95 million tonnes a year". */
export function kilotonnesWords(kt: number, perYear = true): string {
  const n = Math.abs(kt) >= 1000 ? `${(kt / 1000).toLocaleString("en-US", { maximumFractionDigits: 2 })} million tonnes` : `${kt.toLocaleString("en-US")} thousand tonnes`;
  return perYear ? `${n} a year` : n;
}
