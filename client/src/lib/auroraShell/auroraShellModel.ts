// AURORA ON THE IONOSPHERE SHELL — the pure half (Map Master Prompt Part 19.4).
//
// What it draws: the NOAA SWPC OVATION Prime aurora FORECAST the spaceweather
// layer already serves (/api/data/spaceweather: 2° cells, each the MAX
// viewing probability of its 1° cells, kept at >= 2%) — no new feed. The cells
// become one soft glow between AURORA_FLOOR_M and AURORA_CEIL_M, the band
// where auroral emission sits (roughly 100 to 300 km up), in the manner of the
// space radiation cloud (lib/beltCloud). Until v1.0.1996 each cell was a
// flat-sided slab, and the oval read as blocks.
//
// WHAT IS FORECAST, WHAT IS MODELLED, WHAT IS DECORATION (the page says so)
//  · where the lights are and how strong: NOAA's forecast, smoothed from one
//    cell into the next, no light added or lost;
//  · the height, and the colours by height (green low, violet and rose above):
//    MODELLED on how real aurora glows. NOAA publishes a 2D probability map;
//  · the curtains: decoration, 1 on average over a few hundred km.
//
// RAW overlay of an official forecast. No predictive claim of ours, no
// trading use (the grid/utility hypothesis stays validation-gated).

import { flatPose, globePose, type CloudPose } from "../clouds3d/camera.ts";
import { EARTH_KM as MEAN_KM, dirOf, lonLatOf, type V3 } from "../clouds3d/geo.ts";

export type GlowPose = CloudPose;
export const EARTH_KM = MEAN_KM;

export const AURORA_REGISTRY_ID = "spaceweather";
export const AURORA_LAYER_ID = "aurora-shell";

/** The registry band (datacore/layers.json spaceweather.band; a test holds them equal). */
export const AURORA_FLOOR_M = 100_000;
export const AURORA_CEIL_M = 300_000;
export const AURORA_FLOOR_KM = AURORA_FLOOR_M / 1000, AURORA_CEIL_KM = AURORA_CEIL_M / 1000;

/** The registry lod envelope (held equal by a test): the shell is read from
 *  space and fades as the camera comes down through it, fully gone by 800 km
 *  (Part 19.2: "the ionosphere shell shows from space and fades as you come
 *  down"). Below that the layer row says so (see shellStatusNote). */
export const AURORA_LOD = { camMinKm: 800, fadeBandKm: 1200 } as const;

/** At most this many cells are drawn; above it the faintest go first (a
 *  2° grid holds 16,200 cells; a strong storm's two ovals reach a few thousand). */
export const maxFeatures = 8000;
/** pixels walked at most, computer and phone, at rest and while the view moves */
export const MAX_PIXELS = { wide: { rest: 320_000, moving: 90_000 }, narrow: { rest: 120_000, moving: 40_000 } } as const;
/** the chart's side, dots, computer and phone */
export const CHART_PX = { wide: 1024, narrow: 896 } as const;

/** GL memory at its fullest, while a new forecast is being laid out: the chart
 *  and the curtains it is made from, each with their smaller copies, and four
 *  small pictures. Four bytes a dot throughout. */
export function worstCaseBytes(): number {
  return CHART_PX.wide ** 2 * 4 * (4 / 3) * 2 + MAX_PIXELS.wide.rest * 4 * 4 + 360 * 180;
}
/** MB */
export const vramBudget = 18;

/** [lonW, latS, probability %] as server/spaceWeather.ts parseOvation emits */
export type AuroraCellTuple = [number, number, number];

export interface AuroraCell {
  west: number;
  south: number;
  deg: number;
  p: number;
}

/** Cells from the served payload, capped at maxFeatures keeping the strongest. */
export function auroraCellsOf(d: unknown): { cells: AuroraCell[]; total: number; capped: boolean } {
  const a = (d && typeof d === "object" ? (d as { aurora?: unknown }).aurora : null) as
    { aggDeg?: unknown; cells?: unknown } | null | undefined;
  if (!a || !Array.isArray(a.cells)) return { cells: [], total: 0, capped: false };
  const deg = typeof a.aggDeg === "number" && a.aggDeg > 0 ? a.aggDeg : 2;
  const out: AuroraCell[] = [];
  for (const c of a.cells as unknown[]) {
    if (!Array.isArray(c) || c.length < 3) continue;
    const [w, s, p] = c as number[];
    if (![w, s, p].every((x) => typeof x === "number" && Number.isFinite(x))) continue;
    out.push({ west: w, south: s, deg, p });
  }
  const total = out.length;
  if (total <= maxFeatures) return { cells: out, total, capped: false };
  out.sort((x, y) => y.p - x.p);
  return { cells: out.slice(0, maxFeatures), total, capped: true };
}

// ── how it glows ────────────────────────────────────────────────────────────

/** The walk's own numbers (auroraGlowShader.ts reads them): one source for the picture and the legend. */
export const GLOW = {
  /** light per km at 100%, and how it falls off toward faint; nothing below the sill's start */
  strength: 0.034, power: 0.8, sill: 0.05,
  /** km: how fast the light rises from the floor, thins upward (green), and where the rose part sits */
  riseKm: 14, greenKm: 40, roseAtKm: 205, roseKm: 48, rose0: 0.1, rose1: 0.24,
  green0: [0.0, 0.62, 0.36], green1: [0.3, 1.16, 0.56],
  roseLow: [0.24, 0.34, 1.0], roseTop: [1.0, 0.2, 0.62],
} as const;

const mix = (a: number, b: number, t: number): number => a + (b - a) * t;
const step = (a: number, b: number, x: number): number => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** Light (r, g, b) and how solid (a) the glow is seen from straight above, for a probability: the walk of the shader without curtains. */
export function auroraLook(p: number): [number, number, number, number] {
  const chance = Math.min(1, Math.max(0, p / 100)), n = 40, km = (AURORA_CEIL_KM - AURORA_FLOOR_KM) / n;
  const sum = [0, 0, 0];
  let clear = 1;
  for (let i = 0; i < n; i++) {
    const h = AURORA_CEIL_KM - (i + 0.5) * km, end = 1 - step(AURORA_CEIL_KM - 40, AURORA_CEIL_KM, h);
    const low = step(AURORA_FLOOR_KM, AURORA_FLOOR_KM + GLOW.riseKm, h) * Math.exp(-Math.max(0, h - AURORA_FLOOR_KM - GLOW.riseKm) / GLOW.greenKm) * end;
    const high = Math.exp(-(((h - GLOW.roseAtKm) / GLOW.roseKm) ** 2)) * (GLOW.rose0 + GLOW.rose1 * chance) * end;
    const a = 1 - Math.exp(-GLOW.strength * chance ** GLOW.power * step(0, GLOW.sill, chance) * (low + high) * km);
    const g = step(0, 0.75, chance), r = step(150, 265, h);
    for (let c = 0; c < 3; c++) sum[c] += clear * a * (mix(GLOW.green0[c], GLOW.green1[c], g) * low + mix(GLOW.roseLow[c], GLOW.roseTop[c], r) * high) / Math.max(low + high, 1e-5);
    clear *= 1 - a;
  }
  return [sum[0], sum[1], sum[2], 1 - clear];
}

const NIGHT = [14, 20, 34] as const;
/** The legend's chip for a probability: the glow as it looks over the dark side of the Earth. */
export function auroraChip(p: number): string {
  const l = auroraLook(p);
  return `#${[0, 1, 2].map((c) => Math.round(Math.min(255, NIGHT[c] * (1 - l[3] * 0.7) + l[c] * 255)).toString(16).padStart(2, "0")).join("")}`;
}
/** name and colour, faint to strong */
export const AURORA_LEGEND: ReadonlyArray<readonly [string, string]> = [["Aurora 2–15%", auroraChip(8)], ["15–35%", auroraChip(25)], ["35–60%", auroraChip(47)], ["60%+", auroraChip(80)]];

// ── the forecast as pictures ────────────────────────────────────────────────

/** Where the forecast's magnetic pole points (geographic axes, x to 0E, z north): beltField.json's own, held equal by a test. */
export const MAG_POLE: V3 = [0.04681, -0.151594, 0.987334];
/** geographic to magnetic axes, column by column as WebGL wants it */
export function magMatrix(): Float32Array {
  const z = MAG_POLE, l = Math.hypot(z[2], z[0]), x: V3 = [z[2] / l, 0, -z[0] / l]; // across the pole's own meridian
  const y: V3 = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return Float32Array.from([x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]);
}

export interface CellPicture { w: number; h: number; dots: Uint8Array }
/** The cells as a picture of the whole Earth, one dot a cell: west to east from 180 W, south to north; 255 = 100%. */
export function cellPicture(cells: readonly AuroraCell[]): CellPicture {
  const deg = cells[0]?.deg ?? 2, w = Math.max(1, Math.round(360 / deg)), h = Math.max(1, Math.round(180 / deg)), dots = new Uint8Array(w * h);
  for (const c of cells) {
    const x = ((Math.round((c.west + 180) / deg) % w) + w) % w, y = Math.round((c.south + 90) / deg);
    if (y >= 0 && y < h) dots[y * w + x] = Math.max(dots[y * w + x], Math.round(Math.min(100, Math.max(0, c.p)) * 2.55));
  }
  return { w, h, dots };
}

/** The chart's rim, tan(half its angle from the pole): far enough out for every cell and the smoothing's reach. */
export function chartSpan(cells: readonly AuroraCell[]): number {
  let low = 90;
  for (const c of cells) low = Math.min(low, c.south >= 0 ? c.south : c.south + c.deg <= 0 ? -(c.south + c.deg) : 0);
  const reach = 2.5 * (cells[0]?.deg ?? 2);
  return Math.tan(((Math.min(90, 90 - low + reach)) / 2) * (Math.PI / 180));
}

// ── the camera ──────────────────────────────────────────────────────────────

/** This frame's camera from the map's matrix; null when it can't be read. */
export const glowPose = (m: ArrayLike<number>, flat: boolean): GlowPose | null => (flat ? flatPose(m) : globePose(m));

const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const HALF_WORLD_KM = Math.PI * EARTH_KM;
const mercOf = (lon: number, lat: number): [number, number] => [lon / 360 + 0.5, 0.5 - Math.asinh(Math.tan((lat * Math.PI) / 180)) / (2 * Math.PI)];

/** The camera in km, geographic axes from the Earth's middle (globe). */
const eyeOf = (p: GlowPose): V3 => { const r = EARTH_KM + p.heightKm; return [p.at[0] * r, p.at[1] * r, p.at[2] * r]; };

/** A place `km` up to -1..1 across and up, with its depth; null behind the camera or (globe) behind the Earth. */
export function projectGlow(p: GlowPose, lon: number, lat: number, km: number): { x: number; y: number; depth: number } | null {
  let v: V3;
  if (p.flat) {
    const m = mercOf(lon, Math.max(-85.05, Math.min(85.05, lat)));
    let dx = m[0] - p.at[0];
    dx -= Math.round(dx); // the nearest copy of the world
    v = [dx * p.scale, (m[1] - p.at[1]) * p.scale, km * p.scale * Math.cosh(Math.PI * (1 - 2 * m[1])) / (2 * HALF_WORLD_KM) - p.heightKm];
  } else {
    const d = dirOf(lon, lat), e = eyeOf(p), r = EARTH_KM + km;
    v = [d[0] * r - e[0], d[1] * r - e[1], d[2] * r - e[2]];
    const b = dot(e, v), a = dot(v, v), q = b * b - a * (dot(e, e) - EARTH_KM ** 2);
    if (q > 0) { const t = (-b - Math.sqrt(q)) / a; if (t > 0 && t < 1) return null; }
  }
  const n = cross(p.right, p.up), depth = dot(v, n) / dot(p.fwd, n);
  if (!(depth > 0)) return null;
  const off: V3 = [v[0] / depth - p.fwd[0], v[1] / depth - p.fwd[1], v[2] / depth - p.fwd[2]];
  return { x: dot(off, p.right) / dot(p.right, p.right), y: dot(off, p.up) / dot(p.up, p.up), depth };
}

/** Patches of about 440 km that hold any light: what has to be on screen for the glow to be drawn at all. */
export function litPatches(cells: readonly AuroraCell[]): Float32Array {
  const seen = new Map<number, [number, number]>();
  for (const c of cells) {
    const lat = Math.floor((c.south + c.deg / 2) / 4) * 4 + 2, wide = Math.min(360, 4 / Math.max(0.03, Math.cos((lat * Math.PI) / 180))), n = Math.max(1, Math.round(360 / wide));
    const i = Math.floor((((c.west + c.deg / 2 + 180) % 360 + 360) % 360) / (360 / n));
    seen.set(Math.round(lat + 90) * 1000 + i, [((i + 0.5) * 360) / n - 180, lat]);
  }
  const out = new Float32Array(seen.size * 3);
  let k = 0;
  for (const [lon, lat] of seen.values()) { out.set(dirOf(lon, lat), k); k += 3; }
  return out;
}
/** how far light can stand from its patch's middle, km: half a patch, the smoothing's reach, half the shell */
const PATCH_KM = 720;

export interface Box { x0: number; y0: number; x1: number; y1: number }
/** The part of the screen (-1..1) that can hold any light; null when none is in view. */
export function litBox(p: GlowPose, patches: Float32Array): Box | null {
  const all: Box = { x0: -1, y0: -1, x1: 1, y1: 1 };
  if (patches.length === 0) return null;
  if (p.flat) return all; // copies of the world side by side: the walk itself skips what is dark
  const e = eyeOf(p), n = cross(p.right, p.up), fn = dot(p.fwd, n), nl = Math.hypot(n[0], n[1], n[2]), rl = Math.hypot(p.right[0], p.right[1], p.right[2]), ul = Math.hypot(p.up[0], p.up[1], p.up[2]);
  const r = EARTH_KM + 200, ee = dot(e, e), hide = (EARTH_KM * 0.88) ** 2, near = (PATCH_KM * nl) / fn;
  let x0 = 2, y0 = 2, x1 = -2, y1 = -2;
  for (let i = 0; i < patches.length; i += 3) {
    const v: V3 = [patches[i] * r - e[0], patches[i + 1] * r - e[1], patches[i + 2] * r - e[2]];
    const depth = dot(v, n) / fn;
    if (depth < -near) continue;
    const b = dot(e, v), a = dot(v, v), q = b * b - a * (ee - hide);
    if (q > 0) { const t = (-b - Math.sqrt(q)) / a; if (t > 0 && t < 1) continue; } // well behind the Earth
    if (depth < near * 1.5) return all; // right beside the camera
    const s: V3 = [v[0] / depth - p.fwd[0], v[1] / depth - p.fwd[1], v[2] / depth - p.fwd[2]], x = dot(s, p.right) / (rl * rl), y = dot(s, p.up) / (ul * ul);
    const k = PATCH_KM / (depth - near), rx = (k / rl) * (1 + Math.abs(x) * rl), ry = (k / ul) * (1 + Math.abs(y) * ul);
    if (x - rx > 1 || x + rx < -1 || y - ry > 1 || y + ry < -1) continue; // beside the screen: two such patches must not span it
    x0 = Math.min(x0, x - rx); x1 = Math.max(x1, x + rx); y0 = Math.min(y0, y - ry); y1 = Math.max(y1, y + ry);
  }
  x0 = Math.max(-1, x0); y0 = Math.max(-1, y0); x1 = Math.min(1, x1); y1 = Math.min(1, y1);
  return x1 > x0 && y1 > y0 ? { x0, y0, x1, y1 } : null;
}

// ── taps ────────────────────────────────────────────────────────────────────

const cellKey = (west: number, south: number): string => `${Math.round(west * 100)}:${Math.round(south * 100)}`;
export function cellIndex(cells: readonly AuroraCell[]): Map<string, number> {
  return new Map(cells.map((c, i) => [cellKey(c.west >= 180 ? c.west - 360 : c.west, c.south), i]));
}

/** Where a look through (nx, ny in -1..1) passes `km` up: [lon, lat], this side first, then beyond the Earth's edge. */
export function crossings(p: GlowPose, nx: number, ny: number, km: number): Array<[number, number]> {
  const d = [0, 1, 2].map((i) => p.fwd[i] + nx * p.right[i] + ny * p.up[i]) as unknown as V3, l = Math.hypot(d[0], d[1], d[2]), v: V3 = [d[0] / l, d[1] / l, d[2] / l];
  if (p.flat) {
    if (v[2] >= -1e-6) return [];
    let t = 0, y = p.at[1];
    for (let i = 0; i < 8; i++) { t = (p.heightKm - (km * p.scale * Math.cosh(Math.PI * (1 - 2 * y))) / (2 * HALF_WORLD_KM)) / -v[2]; y = Math.min(1, Math.max(0, p.at[1] + (v[1] * t) / p.scale)); }
    const raw = p.at[1] + (v[1] * t) / p.scale, x = p.at[0] + (v[0] * t) / p.scale;
    if (!(t > 0) || raw < 0 || raw > 1) return [];
    return [[(((x % 1) + 1) % 1) * 360 - 180, (Math.atan(Math.sinh(Math.PI * (1 - 2 * raw))) * 180) / Math.PI]];
  }
  const e = eyeOf(p), mid = -dot(e, v), m2 = dot(e, e) - mid * mid, r = EARTH_KM + km;
  if (m2 >= r * r) return [];
  const s = Math.sqrt(r * r - m2), out: Array<[number, number]> = [];
  for (const t of m2 < EARTH_KM ** 2 ? [mid - s] : [mid - s, mid + s]) if (t > 0) out.push(lonLatOf([e[0] + v[0] * t, e[1] + v[1] * t, e[2] + v[2] * t]));
  return out;
}

/** The cell a look passes through, low in the glow, in its middle or near its top; the strongest of them. -1 when none. */
export function pickCell(cells: readonly AuroraCell[], index: ReadonlyMap<string, number>, p: GlowPose, nx: number, ny: number): number {
  const deg = cells[0]?.deg ?? 2;
  let best = -1;
  for (const km of [110, 150, 220, 290]) for (const [lon, lat] of crossings(p, nx, ny, km)) {
    const k = index.get(cellKey(Math.floor(lon / deg) * deg, Math.floor(lat / deg) * deg));
    if (k !== undefined && (best < 0 || cells[k].p > cells[best].p)) best = k;
  }
  return best;
}

export const AURORA_HEIGHT_NOTE =
  "drawn at 100–300 km, where auroral emission sits — a modelled height: NOAA publishes a 2D forecast, not a 3D field";

/** for the legend: what in the picture is not the forecast */
export const AURORA_LOOK_NOTE = "colours by height follow real aurora, green low and rose above; the curtains are decoration and add nothing to the amounts";

/** Law V + LOD honesty: what the row says when the camera is below the shell's envelope. */
export function shellStatusNote(camAltKm: number | null): string | null {
  if (camAltKm == null || !Number.isFinite(camAltKm)) return null;
  return camAltKm <= AURORA_LOD.camMinKm ? `aurora shell hidden below ${AURORA_LOD.camMinKm.toLocaleString("en-US")} km camera altitude — zoom out` : null;
}

export interface AuroraCard {
  title: string;
  subtitle: string;
  stats: Array<{ label: string; value: string }>;
  facts: Array<{ label: string; value: string }>;
  body: string;
  sourceTag: string;
  sourceUrl: string;
}

/** The parts of /api/data/spaceweather the card reads (server/spaceWeather.ts); every field may be absent. */
export interface SpaceWeatherPayload {
  scales?: { current?: { r?: string | number | null; s?: string | number | null; g?: string | number | null } | null } | null;
  kp_recent?: Array<{ t?: string; kp?: number }> | null;
  wind?: { speedKms?: number | null; bzNt?: number | null } | null;
  xray_flare?: { label?: string | null } | null;
  xray_latest?: { time_tag?: string; flux?: number | string } | null;
  aurora?: { forecast?: string | null } | null;
}

/** The shared detail card for one cell, from the latest payload. */
export function auroraCard(cell: AuroraCell, d: SpaceWeatherPayload | null | undefined): AuroraCard {
  const cur = d?.scales?.current;
  const kpLast = Array.isArray(d?.kp_recent) && d.kp_recent.length ? d.kp_recent[d.kp_recent.length - 1] : null;
  const w = d?.wind || {};
  const fmtDeg = (x: number, pos: string, neg: string) => `${Math.abs(x)}°${x >= 0 ? pos : neg}`;
  return {
    title: "Aurora forecast — space weather",
    subtitle: `NOAA SWPC · ${cell.p}% viewing probability at this cell`,
    stats: [
      ...(kpLast ? [{ label: "Kp", value: String(kpLast.kp) }] : []),
      ...(cur?.g != null ? [{ label: "G", value: String(cur.g) }] : []),
      ...(w.speedKms != null ? [{ label: "SW KM/S", value: String(w.speedKms) }] : []),
      ...(w.bzNt != null ? [{ label: "Bz", value: `${w.bzNt} nT` }] : []),
      ...(d?.xray_flare?.label ? [{ label: "X-ray flare", value: d.xray_flare.label }] : []),
    ],
    facts: [
      { label: "Cell", value: `${fmtDeg(cell.south, "N", "S")} ${fmtDeg(cell.west, "E", "W")}, ${cell.deg}° square` },
      { label: "Height (modelled)", value: "100–300 km, where auroral emission sits" },
      ...(cur ? [{ label: "Scales now (observed)", value: `R${cur.r ?? "?"} S${cur.s ?? "?"} G${cur.g ?? "?"}` }] : []),
      ...(d?.aurora?.forecast ? [{ label: "Aurora forecast valid", value: String(d.aurora.forecast) }] : []),
      ...(kpLast ? [{ label: "Kp bin (UTC)", value: String(kpLast.t) }] : []),
      ...(d?.xray_latest?.time_tag ? [{ label: "X-ray flux (0.1-0.8nm, observed)", value: `${d.xray_latest.flux} W/m² (${d.xray_flare?.label ?? "?"}) @ ${d.xray_latest.time_tag}` }] : []),
    ],
    body:
      `Aurora oval is the OVATION Prime MODEL FORECAST (probability of visible aurora), not an observation. ` +
      `It is ${AURORA_HEIGHT_NOTE}. ` +
      `Kp, R/S/G scales, solar wind, and GOES X-ray flare class are observed NOAA readings displayed as published ` +
      `(flare class via NOAA's own published A/B/C/M/X formula, not a fit). ` +
      `Preliminary values revise — see swpc.noaa.gov for authoritative guidance.`,
    sourceTag: "NOAA SWPC",
    sourceUrl: "https://www.swpc.noaa.gov/",
  };
}
