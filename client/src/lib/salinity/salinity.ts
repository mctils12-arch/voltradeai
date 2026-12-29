// How salty the sea is: the colours, the words, and the arithmetic that turns the server's 0.25 degree field
// (shared/salinityField.ts) into map tiles and tapped values. Pure: no DOM, no map.
import { SAL_NX, SAL_NY, SAL_STEP, SAT_NX, SAT_NY, type SalinityField, type SalinityHeader } from "../../../../shared/salinityField.ts";

export const MASK_W = 3600, MASK_H = 1800;

/** [salinity, r, g, b]: deep indigo (fresher) through teal and green to pale yellow (saltier). Lightness rises all the
 *  way, so it also reads in grey and with colour blindness. Half of the open ocean is between 34 and 36, so the steps
 *  there are the widest in colour. */
export const SAL_STOPS: ReadonlyArray<readonly [number, number, number, number]> = [
  [30, 46, 30, 122], [32, 27, 70, 160], [33, 14, 104, 158], [34, 28, 138, 143], [35, 74, 173, 116], [36, 156, 204, 84], [37, 233, 224, 98], [39, 255, 247, 200],
];
/** place of a salinity on the legend bar, 0-1: every stop is the same distance from the next */
export function salPlace(v: number): number {
  const n = SAL_STOPS.length - 1;
  if (v <= SAL_STOPS[0][0]) return 0;
  for (let i = 0; i < n; i++) if (v < SAL_STOPS[i + 1][0]) return (i + (v - SAL_STOPS[i][0]) / (SAL_STOPS[i + 1][0] - SAL_STOPS[i][0])) / n;
  return 1;
}
export function salColor(v: number): [number, number, number] {
  const t = salPlace(v) * (SAL_STOPS.length - 1), i = Math.min(SAL_STOPS.length - 2, Math.floor(t)), a = SAL_STOPS[i], b = SAL_STOPS[i + 1];
  return [1, 2, 3].map((k) => Math.round(a[k] + (b[k] - a[k]) * (t - i))) as [number, number, number];
}
export const salGradient = (): string => `linear-gradient(90deg, ${SAL_STOPS.map(([, r, g, b], i) => `rgb(${r},${g},${b}) ${((i / (SAL_STOPS.length - 1)) * 100).toFixed(1)}%`).join(", ")})`;
export const salTicks = (): Array<{ pct: number; label: string }> => SAL_STOPS.map(([v], i) => ({ pct: (i / (SAL_STOPS.length - 1)) * 100, label: i === 0 ? `${v} or less` : i === SAL_STOPS.length - 1 ? `${v}+` : String(v) }));

/** what a number means next to the ocean's average of about 35 */
export function salWords(v: number): string {
  return v < 10 ? "Barely salty" : v < 30 ? "Much fresher than the open ocean" : v < 33.5 ? "Fresher than the average ocean" : v <= 36 ? "About as salty as the average ocean" : v < 38 ? "Saltier than the average ocean" : "Among the saltiest seas";
}

/** the field at a point, blended between cells; NaN on land and where there is no value */
export function sampleField(values: Float32Array, lon: number, lat: number): number {
  const fy = (90 - lat) / SAL_STEP - 0.5, fx = (((lon + 540) % 360) / SAL_STEP) - 0.5;
  const y0 = Math.floor(fy), x0 = Math.floor(fx), ty = fy - y0, tx = fx - x0;
  let s = 0, w = 0;
  for (let j = 0; j < 2; j++) {
    const y = y0 + j;
    if (y < 0 || y >= SAL_NY) continue;
    for (let i = 0; i < 2; i++) {
      const v = values[y * SAL_NX + ((x0 + i + SAL_NX) % SAL_NX)], k = (j ? ty : 1 - ty) * (i ? tx : 1 - tx);
      if (v === v) { s += v * k; w += k; }
    }
  }
  return w > 0.25 ? s / w : NaN;
}
/** how much of a point is open sea, 0-1 (mask: 0-255 a cell, row 0 at 90 N, column 0 at 180 W) */
export function sampleSea(mask: Uint8Array, lon: number, lat: number): number {
  const fy = ((90 - lat) / 180) * MASK_H - 0.5, fx = (((lon + 540) % 360) / 360) * MASK_W - 0.5;
  const y0 = Math.floor(fy), x0 = Math.floor(fx), ty = fy - y0, tx = fx - x0;
  const at = (y: number, x: number) => mask[Math.max(0, Math.min(MASK_H - 1, y)) * MASK_W + ((x + MASK_W) % MASK_W)];
  return ((at(y0, x0) * (1 - tx) + at(y0, x0 + 1) * tx) * (1 - ty) + (at(y0 + 1, x0) * (1 - tx) + at(y0 + 1, x0 + 1) * tx) * ty) / 255;
}

export interface SalinityPoint { lon: number; lat: number; value: number; satPct: number }
/** the value under a tap; null on land and where neither source reads */
export function pointAt(f: SalinityField, mask: Uint8Array, lon: number, lat: number): SalinityPoint | null {
  if (sampleSea(mask, lon, lat) < 0.5) return null;
  const value = sampleField(f.values, lon, lat);
  if (value !== value) return null;
  const x = Math.floor((((lon + 540) % 360) / 360) * SAT_NX) % SAT_NX, y = Math.max(0, Math.min(SAT_NY - 1, Math.floor(((90 - lat) / 180) * SAT_NY)));
  return { lon: ((lon + 540) % 360) - 180, lat, value, satPct: f.satPct[y * SAT_NX + x] };
}

/** RGB for salinities 0-41 in steps of 0.02, so a pixel is a table look-up */
const LUT = (() => { const a = new Uint8Array(2051 * 3); for (let i = 0; i <= 2050; i++) a.set(salColor(i / 50), i * 3); return a; })();

/** one web-mercator picture tile, RGBA, not premultiplied; null when it holds no sea */
export function salinityTile(f: SalinityField, mask: Uint8Array, z: number, x: number, y: number, size: number): Uint8ClampedArray | null {
  const px = new Uint8ClampedArray(size * size * 4), world = size * 2 ** z;
  let any = false;
  for (let j = 0; j < size; j++) {
    const lat = (Math.atan(Math.sinh(Math.PI * (1 - (2 * (y * size + j + 0.5)) / world))) * 180) / Math.PI;
    for (let i = 0; i < size; i++) {
      const lon = ((x * size + i + 0.5) / world) * 360 - 180, sea = sampleSea(mask, lon, lat);
      if (sea <= 0.3) continue;
      const v = sampleField(f.values, lon, lat);
      if (v !== v) continue;
      const k = Math.max(0, Math.min(2050, Math.round(v * 50))) * 3, p = (j * size + i) * 4;
      px[p] = LUT[k]; px[p + 1] = LUT[k + 1]; px[p + 2] = LUT[k + 2];
      px[p + 3] = sea >= 0.7 ? 255 : Math.round(((sea - 0.3) / 0.4) * 255); // the shore, softened over a pixel or two
      any = true;
    }
  }
  return any ? px : null;
}

const day = (iso: string): string => new Date(iso.length === 10 ? `${iso}T12:00:00Z` : iso).toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
/** "NASA satellite average of Dec 15, NOAA ocean model for Dec 28" */
export const salinityDates = (h: SalinityHeader): string => [h.satelliteDate && `NASA satellite average of ${day(h.satelliteDate)}`, `NOAA ocean model for ${day(h.modelValid)}`].filter(Boolean).join(", ");
/** a panel note: what is on the map, and that it is an estimate */
export const salinityNote = (h: SalinityHeader): string =>
  `Estimates, not readings: ${salinityDates(h)}. ${h.satelliteDate ? "The satellite is used in warm open water, the model near the poles, in enclosed seas and where the two disagree." : "The satellite has no recent data, so this is the model alone."} Black Sea and Caspian left blank: neither source reads them.`;

export interface SalinityCard {
  kind: "salinity"; title: string; subtitle: string; peek: string;
  stats: Array<{ label: string; value: string }>; facts: Array<{ label: string; value: string }>;
  body: string; sourceTag: string; sourceUrl: string;
}
export function salinityCard(p: SalinityPoint, h: SalinityHeader): SalinityCard {
  const v = p.value.toFixed(1), sat = h.satelliteDate !== null && p.satPct >= 50;
  const from = sat ? `Satellite estimate, 8-day average of ${day(h.satelliteDate!)}` : `Computer model estimate for ${day(h.modelValid)}`;
  return {
    kind: "salinity",
    title: `Salinity ${v} g/kg`,
    subtitle: `${salWords(p.value)}. ${sat ? "NASA satellite" : "NOAA model"} estimate.`,
    peek: from,
    stats: [{ label: "SALT", value: `${v} g/kg` }, { label: "BY WEIGHT", value: `${(p.value / 10).toFixed(1)}%` }],
    facts: [
      { label: "What it means", value: `${v} grams of salt in every kilogram of seawater. The ocean averages about 35.` },
      { label: "How it is known", value: from },
      { label: "Made from", value: p.satPct >= 95 ? "NASA's satellite" : p.satPct <= 5 ? "NOAA's ocean model" : `NASA's satellite ${p.satPct}%, NOAA's ocean model ${100 - p.satPct}%` },
      { label: "Place", value: `${Math.abs(p.lat).toFixed(2)}°${p.lat >= 0 ? "N" : "S"} ${Math.abs(p.lon).toFixed(2)}°${p.lon >= 0 ? "E" : "W"}` },
    ],
    body: "An estimate for the water at the surface, not a reading taken here. For a measured value, turn on Underwater sensors and tap a float: its card shows the salinity it read at each depth.",
    sourceTag: sat ? "NASA SMAP" : "NOAA CFSv2",
    sourceUrl: sat ? "https://podaac.jpl.nasa.gov/dataset/SMAP_JPL_L3_SSS_CAP_8DAY-RUNNINGMEAN_V5" : "https://registry.opendata.aws/noaa-cfs/",
  };
}
