// AURORA ON THE IONOSPHERE SHELL — the pure half (Map Master Prompt Part 19.4,
// the second renderKind "volume" consumer after the GPS interference cloud).
//
// What it draws: the NOAA SWPC OVATION Prime aurora FORECAST the spaceweather
// layer already serves (/api/data/spaceweather: 2° cells, each the MAX
// viewing probability of its 1° cells, kept at >= 2%) — no new feed. Each
// cell becomes a translucent slab between AURORA_FLOOR_M and AURORA_CEIL_M,
// the band where auroral emission sits (roughly 100 to 300 km up). That
// height is MODELLED, never measured: NOAA publishes a 2D probability map,
// not a 3D field, so every surface that shows the shell says so.
//
// RAW overlay of an official forecast. No predictive claim of ours, no
// trading use (the grid/utility hypothesis stays validation-gated).

import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { inQuad } from "../gnssCloud/gnssCloudModel.ts";

export const AURORA_REGISTRY_ID = "spaceweather";
export const AURORA_LAYER_ID = "aurora-shell";

/** The registry band (datacore/layers.json spaceweather.band; a test holds them equal). */
export const AURORA_FLOOR_M = 100_000;
export const AURORA_CEIL_M = 300_000;

/** The registry lod envelope (held equal by a test): the shell is read from
 *  space and fades as the camera comes down through it, fully gone by 800 km
 *  (Part 19.2: "the ionosphere shell shows from space and fades as you come
 *  down"). Below that the layer row says so (see shellStatusNote). */
export const AURORA_LOD = { camMinKm: 800, fadeBandKm: 1200 } as const;

/** At most this many cells are drawn; above it the faintest go first (a
 *  2° grid holds 16,200 cells; a strong storm's two ovals reach a few thousand). */
export const maxFeatures = 8000;
/** floats per vertex: mercX, mercY, altM, r, g, b, a (the GPS cloud's format, so its shader is shared) */
export const SHELL_STRIDE = 7;
/** quads per cell at most: top + bottom + 4 outer walls */
const MAX_QUADS_PER_CELL = 6;

export function worstCaseBytes(cells: number = maxFeatures): number {
  const quads = cells * MAX_QUADS_PER_CELL;
  return quads * 4 * SHELL_STRIDE * 4 + quads * 6 * 4;
}
/** 8,000 cells x 6 quads: ~5.4 MB vertices + 1.2 MB indices -> 8 MB budget */
export const vramBudget = 8;

/** [lonW, latS, probability %] as server/spaceWeather.ts parseOvation emits */
export type AuroraCellTuple = [number, number, number];

export interface AuroraCell {
  west: number;
  south: number;
  deg: number;
  p: number;
}

const MAX_MERC_LAT = 85.0511;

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

/** The colour ramp the surface fill used (stops by probability %), so the
 *  legend chips did not change when the oval moved up. */
const STOPS: ReadonlyArray<readonly [number, string]> = [
  [2, "#1f8f4f"], [15, "#37d67a"], [35, "#ffd23f"], [60, "#ff8c42"], [90, "#ff3b3b"],
];
const ALPHA_STOPS: ReadonlyArray<readonly [number, number]> = [[2, 0.1], [15, 0.25], [35, 0.4], [90, 0.55]];

function hexRgb(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
function interp<T extends number | number[]>(stops: ReadonlyArray<readonly [number, T]>, x: number, mix: (a: T, b: T, t: number) => T): T {
  if (x <= stops[0][0]) return stops[0][1];
  for (let i = 1; i < stops.length; i++) {
    if (x <= stops[i][0]) {
      const [x0, v0] = stops[i - 1], [x1, v1] = stops[i];
      return mix(v0, v1, (x - x0) / (x1 - x0));
    }
  }
  return stops[stops.length - 1][1];
}
/** RGBA 0..1 for a probability. The volume is seen through its top AND its
 *  bottom, so each face carries a little over half of the old fill's alpha. */
export function auroraRgba(p: number): [number, number, number, number] {
  const rgb = interp(STOPS.map(([x, h]) => [x, hexRgb(h)] as const), p,
    (a, b, t) => a.map((v, i) => v + (b[i] - v) * t) as [number, number, number]);
  const a = interp(ALPHA_STOPS, p, (u, v, t) => u + (v - u) * t);
  return [rgb[0], rgb[1], rgb[2], a * 0.6];
}

export interface ShellGeometry {
  verts: Float32Array;
  indices: Uint32Array;
}

/**
 * World-space shell geometry, built ONCE per landed payload (Law I): per cell
 * a top face at the ceiling and a bottom face at the floor, and a wall only
 * on an edge with no neighbouring cell — the oval reads as one volume, not as
 * thousands of boxes. A 2° cell is drawn unsubdivided: its chord sags ~1 km
 * at 300 km up, under a pixel at any altitude the shell is drawn from.
 */
export function buildShellGeometry(cells: readonly AuroraCell[]): ShellGeometry {
  const key = (w: number, s: number) => `${Math.round(w * 100)}:${Math.round(s * 100)}`;
  const have = new Set(cells.map((c) => key(c.west, c.south)));
  const wrapW = (w: number) => (w >= 180 ? w - 360 : w < -180 ? w + 360 : w);
  const walls: boolean[][] = cells.map((c) => [
    !have.has(key(c.west, c.south - c.deg)), // south
    !have.has(key(c.west, c.south + c.deg)), // north
    !have.has(key(wrapW(c.west - c.deg), c.south)) && !have.has(key(c.west - c.deg, c.south)), // west
    !have.has(key(wrapW(c.west + c.deg), c.south)) && !have.has(key(c.west + c.deg, c.south)), // east
  ]);
  let quads = 0;
  for (const w of walls) quads += 2 + w.filter(Boolean).length;
  const verts = new Float32Array(quads * 4 * SHELL_STRIDE);
  const indices = new Uint32Array(quads * 6);
  let v = 0, q = 0;
  const put = (lon: number, lat: number, alt: number, c: readonly number[], shade: number) => {
    const m = lonLatToMercator(lon, Math.max(-MAX_MERC_LAT, Math.min(MAX_MERC_LAT, lat)));
    const o = v * SHELL_STRIDE;
    verts[o] = m.x; verts[o + 1] = m.y; verts[o + 2] = alt;
    verts[o + 3] = c[0] * shade; verts[o + 4] = c[1] * shade; verts[o + 5] = c[2] * shade; verts[o + 6] = c[3];
    v++;
  };
  const quad = (p: Array<[number, number, number]>, c: readonly number[], shade: number) => {
    const base = v;
    for (const [lon, lat, alt] of p) put(lon, lat, alt, c, shade);
    const i = q * 6;
    indices[i] = base; indices[i + 1] = base + 1; indices[i + 2] = base + 2;
    indices[i + 3] = base; indices[i + 4] = base + 2; indices[i + 5] = base + 3;
    q++;
  };
  const F = AURORA_FLOOR_M, C = AURORA_CEIL_M;
  cells.forEach((cell, k) => {
    const c = auroraRgba(cell.p);
    const w = cell.west, e = cell.west + cell.deg, s = cell.south, n = Math.min(90, cell.south + cell.deg);
    quad([[w, s, C], [e, s, C], [e, n, C], [w, n, C]], c, 1);
    quad([[w, s, F], [e, s, F], [e, n, F], [w, n, F]], c, 0.8);
    const [ws, wn, ww, we] = walls[k];
    if (ws) quad([[w, s, F], [e, s, F], [e, s, C], [w, s, C]], c, 0.7);
    if (wn) quad([[w, n, F], [e, n, F], [e, n, C], [w, n, C]], c, 0.7);
    if (ww) quad([[w, s, F], [w, n, F], [w, n, C], [w, s, C]], c, 0.6);
    if (we) quad([[e, s, F], [e, n, F], [e, n, C], [e, s, C]], c, 0.6);
  });
  return { verts, indices };
}

type Project = (lon: number, lat: number, altM: number) => { x: number; y: number } | null;

/** The cell under a screen point: its projected top face (or, failing that,
 *  its bottom face) contains the point. The strongest hit wins. -1 when none. */
export function pickCell(cells: readonly AuroraCell[], project: Project, px: number, py: number): number {
  let best = -1;
  for (let k = 0; k < cells.length; k++) {
    const c = cells[k];
    if (best >= 0 && cells[best].p >= c.p) continue;
    const e = c.west + c.deg, n = Math.min(MAX_MERC_LAT, c.south + c.deg), s = Math.max(-MAX_MERC_LAT, c.south);
    for (const alt of [AURORA_CEIL_M, AURORA_FLOOR_M]) {
      const q = [project(c.west, s, alt), project(e, s, alt), project(e, n, alt), project(c.west, n, alt)];
      if (q.some((p) => !p)) continue;
      if (inQuad(px, py, q as Array<{ x: number; y: number }>)) { best = k; break; }
    }
  }
  return best;
}

export const AURORA_HEIGHT_NOTE =
  "drawn at 100–300 km, where auroral emission sits — a modelled height: NOAA publishes a 2D forecast, not a 3D field";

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
