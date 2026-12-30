// air - how warm the air is at each height, from NOAA's forecast model (GFS, 1
// degree, one hour at a time). A satellite measures how cold a cloud's top is;
// this turns that into a height, the way NOAA does it. The model also says how
// much low, middle and high cloud there is under what a satellite can see, and
// how high moist air starts to form a base, for places with no airport report.
//
// Pure except for the fetch that is passed in.

import { decodeGrib2 } from "../weather/grib2.ts";
import { pool, readRange, type FetchLike } from "./bytes.ts";

export const GFS_HOST = "https://noaa-gfs-bdp-pds.s3.amazonaws.com";
const HOUR = 3_600_000;
/** hPa, bottom up */
export const AIR_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70] as const;
const FIELDS = {
  tSkin: ["TMP", "surface"], ground: ["HGT", "surface"], z500: ["HGT", "500 mb"], land: ["LAND", "surface"],
  t2: ["TMP", "2 m above ground"], td2: ["DPT", "2 m above ground"],
  low: ["LCDC", "low cloud layer"], mid: ["MCDC", "middle cloud layer"], high: ["HCDC", "high cloud layer"],
} as const;
export type AirField = keyof typeof FIELDS;
export const NX = 360, NY = 181;

/** All grids are 360 x 181, row 0 = 90 N, column 0 = 0 E. */
export interface Air {
  runMs: number; validMs: number;
  /** K, one grid per level */
  t: Float32Array[];
  /** metres above the sea, one grid per level */
  z: Float32Array[];
  fields: Record<AirField, Float32Array>;
}

const p2 = (n: number): string => String(n).padStart(2, "0");
export function gfsUrl(runMs: number, fhour: number): string {
  const d = new Date(runMs), hh = p2(d.getUTCHours());
  return `${GFS_HOST}/gfs.${d.getUTCFullYear()}${p2(d.getUTCMonth() + 1)}${p2(d.getUTCDate())}/${hh}/atmos/gfs.t${hh}z.pgrb2.1p00.f${String(fhour).padStart(3, "0")}`;
}
/** The newest run that should be up, then older ones, each at the step nearest the moment asked for (hourly to 120 h at 0.25 degrees, every 3 h at 1 degree). */
export function gfsRuns(atMs: number, nowMs = atMs, back = 4): Array<{ runMs: number; fhour: number }> {
  const newest = Math.floor(Math.min(nowMs - 3.7 * HOUR, atMs) / (6 * HOUR)) * 6 * HOUR;
  return Array.from({ length: back }, (_, i) => { const runMs = newest - i * 6 * HOUR; return { runMs, fhour: Math.max(0, Math.round((atMs - runMs) / HOUR / 3) * 3) }; });
}

/** Where a field sits in the file, from the text of its .idx; the first match is the moment itself, averages come after. */
export function idxRange(idx: string, param: string, level: string): [number, number] | null {
  const lines = idx.split("\n");
  for (let i = 0; i < lines.length - 1; i++) {
    const c = lines[i].split(":");
    if (c[3] !== param || c[4] !== level || /ave|acc/.test(c[5] ?? "")) continue;
    const start = Number(c[1]);
    for (let j = i + 1; j < lines.length; j++) { const n = Number(lines[j].split(":")[1]); if (n > start) return [start, n]; }
    return null;
  }
  return null;
}

/** what the model says at the ground and of its own clouds: a third of the bytes, there first */
export type Ground = Pick<Air, "runMs" | "validMs"> & { fields: Omit<Air["fields"], "z500"> };
/** `levels`: the line for the rest, the air's temperature at every height; `ground` is told as soon as it is there */
export interface Early { levels: FetchLike; ground: (g: Ground) => void }

/** null: the newest answer is the one that is already held. */
export async function loadAir(atMs: number, get: FetchLike, nowMs = Date.now(), had?: { runMs: number; validMs: number } | null, soon?: Early): Promise<Air | null> {
  let last: unknown = null;
  for (const { runMs, fhour } of gfsRuns(atMs, nowMs)) {
    if (had && had.runMs === runMs && had.validMs === runMs + fhour * HOUR) return null;
    try { return await readRun(runMs, fhour, get, soon); } catch (e) { last = e; if ((e as Error)?.name === "AbortError") throw e; }
  }
  throw last instanceof Error ? last : new Error("NOAA's forecast model did not answer");
}

async function readRun(runMs: number, fhour: number, get: FetchLike, soon?: Early): Promise<Air> {
  const url = gfsUrl(runMs, fhour), ir = await get(`${url}.idx`);
  if (!ir.ok) throw new Error(`GFS index: HTTP ${ir.status}`);
  const idx = await ir.text(), names = (Object.keys(FIELDS) as AirField[]).filter((n) => n !== "z500"), validMs = runMs + fhour * HOUR;
  const read = (want: ReadonlyArray<readonly [string, string]>, by: FetchLike): Promise<Float32Array[]> => pool(want, 6, async ([param, level]) => {
    const r = idxRange(idx, param, level);
    if (!r) throw new Error(`GFS index has no ${param} at ${level}`);
    const g = decodeGrib2(await readRange(url, r[0], r[1], by));
    if (g.ni !== NX || g.nj !== NY || !g.northFirst) throw new Error("GFS grid is not the one expected");
    return g.values;
  });
  const ground = read(names.map((n) => FIELDS[n]), get).then((g) => { const fields = Object.fromEntries(names.map((n, i) => [n, g[i]])) as Ground["fields"]; soon?.ground({ runMs, validMs, fields }); return fields; });
  const [fields, up] = await Promise.all([ground, read([FIELDS.z500, ...AIR_LEVELS.map((p) => ["TMP", `${p} mb`] as const)], soon?.levels ?? get)]), t = up.slice(1);
  return { runMs, validMs, t, z: heights(t, up[0]), fields: { ...fields, z500: up[0] } };
}

/** The height of the ground alone, m: for a view with no clouds in it. */
export async function loadGround(atMs: number, get: FetchLike, nowMs = Date.now()): Promise<Float32Array> {
  let last: unknown = null;
  for (const { runMs, fhour } of gfsRuns(atMs, nowMs)) try {
    const url = gfsUrl(runMs, fhour), ir = await get(`${url}.idx`);
    if (!ir.ok) throw new Error(`GFS index: HTTP ${ir.status}`);
    const r = idxRange(await ir.text(), ...FIELDS.ground);
    if (r) return decodeGrib2(await readRange(url, r[0], r[1], get)).values;
  } catch (e) { last = e; }
  throw last instanceof Error ? last : new Error("NOAA's forecast model did not answer");
}

/** Height of every pressure level, from the 500 hPa one and the air's own temperature between levels (hydrostatic balance). */
export function heights(t: readonly Float32Array[], z500: Float32Array): Float32Array[] {
  const mid = AIR_LEVELS.indexOf(500), out = AIR_LEVELS.map(() => new Float32Array(z500.length));
  out[mid].set(z500);
  const thick = (a: number, i: number): number => 29.27 * 0.5 * (t[a][i] + t[a + 1][i]) * Math.log(AIR_LEVELS[a] / AIR_LEVELS[a + 1]);
  for (let i = 0; i < z500.length; i++) {
    for (let k = mid; k < AIR_LEVELS.length - 1; k++) out[k + 1][i] = out[k][i] + thick(k, i);
    for (let k = mid - 1; k >= 0; k--) out[k][i] = out[k + 1][i] - thick(k, i);
  }
  return out;
}

export const TK0 = 180, TK_STEP = 2, TK_N = 66;
/**
 * Height (m) at which the air is as cold as a cloud top, for every cell and
 * temperature from 180 K up by 2 K. Going up from the ground, the first place
 * that cold; where the ground itself is colder (a winter night), going down
 * from the tropopause instead.
 */
export function topTable(a: Air): Uint16Array {
  const n = NX * NY, L = AIR_LEVELS.length, out = new Uint16Array(n * TK_N);
  const T = new Float64Array(L + 1), Z = new Float64Array(L + 1);
  for (let i = 0; i < n; i++) {
    const g = Math.max(0, a.fields.ground[i]);
    let m = 0;
    T[m] = a.fields.t2[i]; Z[m++] = g;
    for (let k = 0; k < L; k++) if (a.z[k][i] > g + 50) { T[m] = a.t[k][i]; Z[m++] = a.z[k][i]; }
    let trop = 0;
    for (let k = 1; k < m; k++) if (T[k] < T[trop]) trop = k;
    let warm = T[0]; // the warmest of the lowest 3 km: colder than that is up in the air
    for (let k = 1; k < m && Z[k] < g + 3000; k++) warm = Math.max(warm, T[k]);
    for (let j = 0; j < TK_N; j++) {
      const t = TK0 + j * TK_STEP;
      let z: number;
      if (t <= T[trop]) z = Z[trop] + Math.min(2000, (T[trop] - t) * 110); // colder than any air there: a tower through the tropopause
      else if (t >= warm) z = g;
      else {
        z = g;
        if (T[0] > t) { for (let k = 0; k < trop; k++) if (T[k] > t && T[k + 1] <= t) { z = Z[k] + ((T[k] - t) / (T[k] - T[k + 1])) * (Z[k + 1] - Z[k]); break; } }
        else for (let k = trop; k > 0; k--) if (T[k] < t && T[k - 1] >= t) { z = Z[k] - ((t - T[k]) / (T[k - 1] - T[k])) * (Z[k] - Z[k - 1]); break; }
      }
      out[i * TK_N + j] = Math.min(65535, Math.max(0, z + 0.5));
    }
  }
  return out;
}

/** A grid read between its points, wrapping round the world. */
export function sampleGrid(g: Float32Array, lon: number, lat: number): number {
  const x = ((lon % 360) + 360) % 360, y = Math.min(NY - 1, Math.max(0, 90 - lat));
  const x0 = Math.floor(x), y0 = Math.min(NY - 2, Math.floor(y)), fx = x - x0, fy = y - y0, xa = x0 % NX, xb = (x0 + 1) % NX, r = y0 * NX, s = r + NX;
  return (g[r + xa] * (1 - fx) + g[r + xb] * fx) * (1 - fy) + (g[s + xa] * (1 - fx) + g[s + xb] * fx) * fy;
}
