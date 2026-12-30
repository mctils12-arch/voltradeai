// satellites - the two pictures from space: NOAA's hourly mosaic of the whole
// world, and the 2 km close-up of the Americas from GOES every 10 minutes.
// Both are turned from "what the satellite sees" into "what stands over each
// spot of ground" (a tall cloud seen from the side appears 15 km off).
//
// Pure except for the fetch that is passed in.

import { NX, NY, TK0, TK_N, TK_STEP, sampleGrid, topTable, type Air, type Ground } from "./air.ts";
import { listStore, type FetchLike } from "./bytes.ts";
import { BASE_FROM, M_STEP, TAU_MAX, cloudChance, columnOf, condensesAt, depthFromTemps, hang, kelvinOf, topOf, type Column, type Seen } from "./column.ts";
import type { RainField } from "./radar.ts";
import { EARTH_KM, MOSAIC, RAD, cubeDir, dirOf, frameDir, kmBetween, lonLatOf, mosaicAt, mosaicSpot, nearestSatellite, scanOf, seemsAt, type Frame } from "./geo.ts";
import { chunksIn, openDataset, pagedReader, readChunks, type H5Chunk, type H5Dataset } from "./h5.ts";

const HOUR = 3_600_000;
const p2 = (n: number): string => String(n).padStart(2, "0");
const ymd = (ms: number, sep = ""): string => { const d = new Date(ms); return [d.getUTCFullYear(), p2(d.getUTCMonth() + 1), p2(d.getUTCDate())].join(sep); };

// ── the world, once an hour ─────────────────────────────────────────────────

const MOSAIC_HOST = "https://noaa-gmgsi-pds.s3.amazonaws.com";
/** `step`: every dot the file has (1), or one for each four (2, a phone: 6 MB less than 30) */
export interface Mosaic { atMs: number; ir: Uint8Array; wv: Uint8Array; bytes: number; step?: 1 | 2; key?: string;
  /** still coming in: a dot counts once both pictures have it */
  partly?: boolean }
/** where someone looks, and how far round that spot they can see (degrees of the globe) */
export interface Look { lon: number; lat: number; deg: number }
/** `rest`: the line for the parts out of sight; `near` is told once all in sight is there and something is left */
export interface Nearer { look: Look; rest: FetchLike; near: (m: Mosaic) => void }

/** The newest hour whose infrared and water vapour pictures are both up. */
export async function loadMosaic(atMs: number, get: FetchLike, step: 1 | 2 = 1, had: Mosaic | null = null, nearer?: Nearer): Promise<Mosaic> {
  const first = Math.floor(atMs / HOUR) * HOUR;
  let last: unknown = null;
  for (let i = 0; i < 6; i++) {
    const ms = first - i * HOUR, dir = `${ymd(ms, "/")}/${p2(new Date(ms).getUTCHours())}/`;
    try {
      const [ir, wv] = await Promise.all(["GMGSI_LW", "GMGSI_WV"].map((k) => listStore(MOSAIC_HOST, `${k}/${dir}`, get)));
      if (!ir.length || !wv.length) continue;
      const fa = ir[ir.length - 1], fb = wv[wv.length - 1], key = `${fa.key},${fb.key},${step}`;
      if (had?.key === key) return had; // the hour is not over: nothing to read again
      const [a, b] = await Promise.all([fa, fb].map((f) => openMosaic(`${MOSAIC_HOST}/${f.key}`, f.size, get, step))), m: Mosaic = { atMs: ms, ir: a.dots, wv: b.dots, bytes: 0, step, key, partly: true };
      // a phone unpacks one part of each at a time: they are 4 MB apiece
      const both = async (by: FetchLike, want: (c: H5Chunk) => boolean): Promise<void> => { for (const n of await Promise.all([a, b].map((p) => readParts(p, by, p.chunks.filter(want), step === 2 ? 1 : 2)))) m.bytes += n; };
      const inSight = (c: H5Chunk): boolean => !nearer || touches(c, a.set, nearer.look);
      await both(get, inSight);
      if (nearer && !a.chunks.every(inSight)) { nearer.near(m); await both(nearer.rest, (c) => !inSight(c)); }
      m.partly = false;
      return m;
    } catch (e) { if ((e as Error)?.name === "AbortError") throw e; last = e; }
  }
  throw last instanceof Error ? last : new Error("no world satellite picture in the last six hours");
}

/** Does this part of the mosaic hold any of what can be seen from there? */
export function touches(c: Pick<H5Chunk, "offset">, set: Pick<H5Dataset, "chunk">, look: Look): boolean {
  const eye = dirOf(look.lon, look.lat), far = look.deg * RAD * EARTH_KM, [, ch, cw] = set.chunk, [, y0, x0] = c.offset;
  for (let j = 0; j <= 8; j++) for (let i = 0; i <= 8; i++) if (kmBetween(eye, dirOf(...mosaicSpot(Math.min(MOSAIC.w, x0 + (cw * i) / 8), Math.min(MOSAIC.h, y0 + (ch * j) / 8)))) < far) return true;
  return false;
}

interface Opened { url: string; set: H5Dataset; chunks: H5Chunk[]; dots: Uint8Array; step: 1 | 2 }
async function openMosaic(url: string, size: number, get: FetchLike, step: 1 | 2): Promise<Opened> {
  const read = pagedReader(url, size, get), set = await openDataset(read, "data", undefined, size);
  const { h, w } = MOSAIC, wide = set.dims[2]; // some months hold one column more, the first one again
  if (set.dims[1] !== h || wide < w || wide > w + 2 || set.bytes !== 4 || !set.shuffle) throw new Error("world picture is not the kind expected");
  return { url, set, step, dots: new Uint8Array(Math.ceil(w / step) * (h / step)), chunks: await chunksIn(read, set, [0, 0, 0], set.dims) };
}
/** The whole numbers 0..255 the file keeps as 32-bit floats; 0 = no data. */
function readParts({ url, set, dots, step }: Opened, get: FetchLike, chunks: readonly H5Chunk[], width: number): Promise<number> {
  const { h, w } = MOSAIC, W = Math.ceil(w / step);
  return readChunks(url, set, chunks, get, (c, b, n) => {
    // shuffled: all first bytes, all second ones... only the top two say anything about a whole number under 256
    const hi = b.subarray(n * 3), lo = b.subarray(n * 2, n * 3), [, ch, cw] = set.chunk, [, y0, x0] = c.offset;
    for (let y = (step - (y0 % step)) % step; y < ch && y0 + y < h; y += step) for (let x = (step - (x0 % step)) % step, i = y * cw + x, o = ((y0 + y) / step) * W + (x0 + x) / step; x < cw && x0 + x < w; x += step, i += step, o++) {
      const e = (hi[i] << 1) | (lo[i] >> 7); // sign and exponent; a missing dot is negative
      dots[o] = e >= 256 || e < 127 ? 0 : Math.min(255, (1 + (lo[i] & 127) / 128) * 2 ** (e - 127));
    }
  }, width);
}

const mosaicDot = (g: Uint8Array, lon: number, lat: number, step = 1): number => {
  const W = Math.ceil(MOSAIC.w / step), H = MOSAIC.h / step, p = mosaicAt(lon, lat), x = p[0] / step, y = p[1] / step, x0 = Math.floor(x), y0 = Math.floor(y);
  if (y0 < 0 || y0 >= H - 1) return 0;
  const xa = x0 % W, xb = (x0 + 1) % W, r = y0 * W, s = r + W, a = g[r + xa], b = g[r + xb], c = g[s + xa], d = g[s + xb];
  if (!a || !b || !c || !d) return a || b || c || d;
  const fx = x - x0, fy = y - y0;
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
};

/** Everything the columns are worked out from, held by the worker while the layer is on. */
export class Sky {
  /** null: only the model's ground is there yet, and the usual fall of temperature with height stands in */
  readonly tops: Uint16Array | null;
  /** what is still asked of the model; its levels are given back once the table stands */
  readonly air: Pick<Air, "runMs" | "validMs" | "fields">;
  readonly mosaic: Mosaic;
  /** the model anew, or the one another sky has already worked out */
  constructor(air: Air | Ground | Sky, mosaic: Mosaic) {
    this.mosaic = mosaic;
    if (air instanceof Sky) { this.tops = air.tops; this.air = air.air; return; }
    this.tops = "t" in air ? topTable(air) : null; const { ground, t2, td2, tSkin, land, low, mid, high } = air.fields; this.air = { runMs: air.runMs, validMs: air.validMs, fields: { ground, t2, td2, tSkin, land, low, mid, high } as Air["fields"] };
  }

  /** height (m) where the air over a spot is as cold as this */
  heightOf(lon: number, lat: number, k: number): number {
    if (!this.tops) return Math.max(0, sampleGrid(this.air.fields.ground, lon, lat)) + Math.max(0, sampleGrid(this.air.fields.t2, lon, lat) - k) * 154;
    const x = ((lon % 360) + 360) % 360, y = Math.min(NY - 1, Math.max(0, 90 - lat)), x0 = Math.floor(x), y0 = Math.min(NY - 2, Math.floor(y)), fx = x - x0, fy = y - y0;
    const j = Math.min(TK_N - 1.001, Math.max(0, (k - TK0) / TK_STEP)), j0 = Math.floor(j), fj = j - j0;
    const t = this.tops, r = y0 * NX, a = (r + x0) * TK_N + j0, b = (r + ((x0 + 1) % NX)) * TK_N + j0, d = NX * TK_N; // d: one row south
    const one = (t[a] * (1 - fx) + t[b] * fx) * (1 - fy) + (t[a + d] * (1 - fx) + t[b + d] * fx) * fy;
    return one + fj * ((t[a + 1] * (1 - fx) + t[b + 1] * fx) * (1 - fy) + (t[a + d + 1] * (1 - fx) + t[b + d + 1] * fx) * fy - one);
  }

  /** What the model says about a spot. */
  under(lon: number, lat: number): Under {
    const f = this.air.fields, ground = Math.max(0, sampleGrid(f.ground, lon, lat));
    return {
      skin: sampleGrid(f.tSkin, lon, lat), air2: sampleGrid(f.t2, lon, lat), land: sampleGrid(f.land, lon, lat), ground,
      low: sampleGrid(f.low, lon, lat) / 100, mid: sampleGrid(f.mid, lon, lat) / 100, high: sampleGrid(f.high, lon, lat) / 100,
      base: ground + condensesAt(sampleGrid(f.t2, lon, lat), sampleGrid(f.td2, lon, lat)), // where low cloud would start
    };
  }

  private look(u: Under, atLon: number, atLat: number): Seen & { some: boolean } {
    const ir = mosaicDot(this.mosaic.ir, atLon, atLat, this.mosaic.step), wv = mosaicDot(this.mosaic.wv, atLon, atLat, this.mosaic.step);
    return { ...u, some: ir > 0 && !(this.mosaic.partly && !wv), ir: kelvinOf(ir), wv: wv > 0 ? kelvinOf(wv) : 240 };
  }

  /** The cloud the world mosaic shows over a spot. */
  world(lon: number, lat: number, u: Under = this.under(lon, lat)): { topM: number; depth: number; chance: number; modelled: boolean } {
    if (Math.abs(lat) < MOSAIC.latMax - 0.1 && this.mosaic !== NO_MOSAIC) {
      let s = this.look(u, lon, lat), top = 0;
      if (s.some) {
        // the cloud over this spot is seen beside it: look there, by its own height
        for (let i = 0; i < 2; i++) {
          top = topOf(s, this.heightOf(lon, lat, s.ir), s.wv < 246 ? this.heightOf(lon, lat, s.wv) : 0);
          if (i === 1 || top < 1500) break;
          const [x, y] = seemsAt(nearestSatellite(lon), lon, lat, top);
          if (Math.abs(y) > MOSAIC.latMax - 0.1) break;
          s = this.look(u, x, y);
        }
        return { topM: top, depth: depthFromTemps(s, top), chance: cloudChance(s), modelled: false };
      }
    }
    // no satellite looks at the poles from above the equator: the model's own cloud there
    const top = u.high > 0.4 ? 7500 : u.mid > 0.4 ? 4500 : 1800;
    return { topM: Math.max(u.ground + 800, top), depth: 3 + 8 * u.mid + 4 * u.low, chance: 0.4 + 0.45 * Math.max(u.low, u.mid, u.high * 0.8), modelled: true };
  }
}

export interface Under { skin: number; air2: number; land: number; ground: number; low: number; mid: number; high: number; base: number }
const KEYS = ["skin", "air2", "land", "ground", "low", "mid", "high", "base"] as const;
/** The model over a picture of n x n dots, worked out at every 8th dot and read between them: its own dots are 60 miles apart. */
function lattice(sky: Sky, n: number, at: (u: number, v: number) => [number, number]): (x: number, y: number) => Under {
  const m = Math.ceil(n / 8) + 1, g = KEYS.map(() => new Float32Array(m * m));
  for (let j = 0, o = 0; j < m; j++) for (let i = 0; i < m; i++, o++) { const u = sky.under(...at((i * 8 + 0.5) / n, (j * 8 + 0.5) / n)); KEYS.forEach((k, q) => { g[q][o] = u[k]; }); }
  const out = { skin: 0, air2: 0, land: 0, ground: 0, low: 0, mid: 0, high: 0, base: 0 };
  return (x, y) => {
    const i = x >> 3, j = y >> 3, fx = (x & 7) / 8, fy = (y & 7) / 8, a = j * m + i, b = a + m, wa = (1 - fx) * (1 - fy), wb = fx * (1 - fy), wc = (1 - fx) * fy, wd = fx * fy;
    for (let q = 0; q < 8; q++) { const v = g[q]; out[KEYS[q]] = v[a] * wa + v[a + 1] * wb + v[b] * wc + v[b + 1] * wd; }
    return out;
  };
}

const put = (out: Uint8Array, o: number, topM: number, look: number, baseM: number, under: number): void => {
  out[o] = Math.min(255, Math.round(topM / M_STEP)); out[o + 1] = Math.min(255, Math.round((look / TAU_MAX) * 255));
  out[o + 2] = Math.min(255, Math.round(baseM / M_STEP)); out[o + 3] = Math.min(255, Math.round(under * 255));
};

/**
 * The clear dots beside a cloud take on its top and base (never its density),
 * a few dots deep: read between the two, the cloud thins out at its own height
 * instead of hanging threads down to where low cloud would be.
 */
export function mend(out: Uint8Array, n: number, deep = 4): void {
  const seen = new Uint8Array(n * n);
  let edge: number[] = [];
  const beside = (i: number, f: (j: number) => void): void => { const x = i % n, y = (i / n) | 0; for (let b = Math.max(0, y - 1); b <= Math.min(n - 1, y + 1); b++) for (let a = Math.max(0, x - 1); a <= Math.min(n - 1, x + 1); a++) if (a !== x || b !== y) f(b * n + a); };
  // a low cloud right beside a high one that hangs over it: read between the two they'd be one wall. The low one becomes the layer underneath.
  // Two dots wide: the inner takes the high one's height (below), the outer keeps its own, and between them there is nothing to see.
  const inner = new Map<number, number>(), outer = new Set<number>(), gap = 1500 / M_STEP;
  for (let i = 0; i < n * n; i++) if (out[i * 4 + 1] && out[i * 4] + gap < 220) { let over = 0; beside(i, (j) => { if (out[j * 4 + 1]) over = Math.max(over, out[j * 4 + 2]); }); if (over > out[i * 4] + gap) inner.set(i, over); }
  inner.forEach((over, i) => beside(i, (j) => { if (out[j * 4 + 1] && !inner.has(j) && out[j * 4] + gap < over) outer.add(j); }));
  const under = (i: number): void => { out[i * 4 + 3] = Math.max(out[i * 4 + 3], Math.min(255, out[i * 4 + 1] * 2)); out[i * 4 + 1] = 0; };
  inner.forEach((_, i) => under(i)); outer.forEach((i) => { under(i); seen[i] = 3; });
  for (let i = 0; i < n * n; i++) if (out[i * 4 + 1]) seen[i] = 1;
  for (let i = 0; i < n * n; i++) if (!seen[i]) { let near = false; beside(i, (j) => { if (seen[j] === 1) near = true; }); if (near) edge.push(i); }
  for (let k = 0; k < deep && edge.length; k++) {
    const next: number[] = [], got = edge.map((i) => { let t = 0, b = 0, w = 0; beside(i, (j) => { if (seen[j] === 1) { t += out[j * 4]; b += out[j * 4 + 2]; w++; } }); return [t / w, b / w]; });
    edge.forEach((i, q) => { out[i * 4] = Math.round(got[q][0]); out[i * 4 + 2] = Math.round(got[q][1]); seen[i] = 1; });
    for (const i of edge) beside(i, (j) => { if (!seen[j]) { seen[j] = 2; next.push(j); } });
    edge = next;
  }
}

/** no satellite picture yet */
export const NO_MOSAIC: Mosaic = { atMs: NaN, ir: new Uint8Array(0), wv: new Uint8Array(0), bytes: 0 };

/** One face of the world's cube: top, density, base, low cloud underneath. Clear dots carry the height low cloud would have. */
export function worldFace(sky: Sky, face: number, n: number): Uint8Array {
  const out = new Uint8Array(n * n * 4), at = (u: number, v: number): [number, number] => lonLatOf(cubeDir(face, u * 2 - 1, v * 2 - 1)), model = lattice(sky, n, at);
  for (let y = 0, o = 0; y < n; y++) for (let x = 0; x < n; x++, o += 4) {
    const [lon, lat] = at((x + 0.5) / n, (y + 0.5) / n), u = model(x, y), w = sky.world(lon, lat, u), c = columnOf(w.topM, w.depth, w.chance, u.base, u.ground, u.low, false);
    if (c.look > 0) put(out, o, c.topM, c.look, c.baseM, c.under); else put(out, o, u.base + 500, 0, u.base, 0);
  }
  mend(out, n, 2);
  return out;
}
/** how high the hills around a spot reach, stored: the model's ground is a mean, its peaks stand a fifth higher */
function peaksAt(ground: Float32Array, lon: number, lat: number, here = sampleGrid(ground, lon, lat)): number {
  for (const [a, b] of [[1.2, 0], [-1.2, 0], [0, 1.2], [0, -1.2]]) here = Math.max(here, sampleGrid(ground, lon + a, Math.max(-90, Math.min(90, lat + b))));
  return Math.min(255, Math.max(0, Math.round((here * 1.2) / M_STEP)));
}
/** The small cube of a view without clouds: only the hills count. */
export function hillsFace(ground: Float32Array, face: number, n: number): Uint8Array {
  const out = new Uint8Array(n * n * 4);
  for (let y = 0, o = 0; y < n; y++) for (let x = 0; x < n; x++, o += 4) { const [lon, lat] = lonLatOf(cubeDir(face, ((x + 0.5) / n) * 2 - 1, ((y + 0.5) / n) * 2 - 1)); out[o + 1] = Math.min(255, Math.max(0, Math.round(sampleGrid(ground, lon, lat) / M_STEP))); out[o + 3] = peaksAt(ground, lon, lat); }
  return out;
}
/** One face of the small cube beside it: where low cloud starts, the ground, the height where it freezes, and how high the hills around reach. */
export function lowFace(sky: Sky, face: number, n: number): Uint8Array {
  const out = new Uint8Array(n * n * 4);
  for (let y = 0, o = 0; y < n; y++) for (let x = 0; x < n; x++, o += 4) {
    const [lon, lat] = lonLatOf(cubeDir(face, ((x + 0.5) / n) * 2 - 1, ((y + 0.5) / n) * 2 - 1)), u = sky.under(lon, lat);
    [u.base, u.ground, sky.heightOf(lon, lat, 273.15)].forEach((v, i) => { out[o + i] = Math.min(255, Math.max(0, Math.round(v / M_STEP))); });
    out[o + 3] = peaksAt(sky.air.fields.ground, lon, lat, u.ground);
  }
  return out;
}

// ── the Americas, 2 km, every 10 minutes ────────────────────────────────────

export interface GoesFile { host: string; name: string; subLon: number; key: string; size: number; atMs: number }
export const GOES = [
  { host: "https://noaa-goes19.s3.amazonaws.com", name: "GOES-19", subLon: -75, west: -106, east: -20 },
  { host: "https://noaa-goes18.s3.amazonaws.com", name: "GOES-18", subLon: -137, west: -180, east: -106 },
] as const;
/** the satellite that sees a spot from high enough up, or none */
export const goesFor = (lon: number, lat: number): (typeof GOES)[number] | null => (Math.abs(lat) > 60 ? null : GOES.find((g) => lon >= g.west && lon < g.east) ?? null);

/** start of a scan, from its file name: s + year, day of the year, hour, minute, second, tenth */
export const scanMs = (key: string): number => { const m = /_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})/.exec(key); return m ? Date.UTC(+m[1], 0, 1, +m[3], +m[4], +m[5]) + (+m[2] - 1) * 86_400_000 : NaN; };

/** Newest scan of each product that both have. */
export async function newestGoes(sat: (typeof GOES)[number], atMs: number, get: FetchLike): Promise<{ height: GoesFile; depth: GoesFile } | null> {
  for (const ms of [atMs, atMs - HOUR]) {
    const d = new Date(ms), doy = Math.floor((ms - Date.UTC(d.getUTCFullYear(), 0, 1)) / 86_400_000) + 1, dir = `${d.getUTCFullYear()}/${String(doy).padStart(3, "0")}/${p2(d.getUTCHours())}/`;
    const [h, c] = await Promise.all(["ABI-L2-ACHA2KMF", "ABI-L2-CODF"].map((p) => listStore(sat.host, `${p}/${dir}`, get)));
    for (const f of [...h].reverse()) {
      const t = scanMs(f.key), twin = c.find((x) => scanMs(x.key) === t);
      if (!twin || t > atMs) continue;
      const of = (s: { key: string; size: number }): GoesFile => ({ host: sat.host, name: sat.name, subLon: sat.subLon, key: s.key, size: s.size, atMs: t });
      return { height: of(f), depth: of(twin) };
    }
  }
  return null;
}

/** A window of a satellite's own grid: whole chunks, 65535 = nothing there. */
interface Patch { x0: number; y0: number; w: number; h: number; v: Uint16Array; step: number; bytes: number }
async function readPatch(f: GoesFile, name: string, step: number, box: [number, number, number, number], get: FetchLike): Promise<Patch> {
  const url = `${f.host}/${f.key}`, read = pagedReader(url, f.size, get), set = await openDataset(read, name, undefined, f.size), [H, W] = set.dims, [ch, cw] = set.chunk;
  if (set.bytes !== 2 || !set.shuffle || Math.round(0.303744 / step) !== W) throw new Error(`${name}: not the kind expected`);
  const col = (a: number): number => (a + 0.151872) / step, lo = [Math.max(0, Math.floor(col(-box[3]) / ch) * ch), Math.max(0, Math.floor(col(box[0]) / cw) * cw)];
  const hi = [Math.min(H, Math.ceil(col(-box[2]) / ch) * ch), Math.min(W, Math.ceil(col(box[1]) / cw) * cw)], w = hi[1] - lo[1], h = hi[0] - lo[0];
  if (w <= 0 || h <= 0) return { x0: 0, y0: 0, w: 0, h: 0, v: new Uint16Array(0), step, bytes: 0 };
  const v = new Uint16Array(w * h).fill(65535);
  const bytes = await readChunks(url, set, await chunksIn(read, set, lo, hi), get, (c, b, n) => {
    for (let y = 0; y < ch && c.offset[0] + y < hi[0]; y++) for (let x = 0, i = y * cw, o = (c.offset[0] + y - lo[0]) * w + c.offset[1] - lo[1]; x < cw && c.offset[1] + x < hi[1]; x++, i++, o++) v[o] = b[i] | (b[n + i] << 8);
  });
  return { x0: lo[1], y0: lo[0], w, h, v, step, bytes };
}
const patchAt = (p: Patch, a: readonly [number, number]): number => {
  const x = Math.floor((a[0] + 0.151872) / p.step) - p.x0, y = Math.floor((0.151872 - a[1]) / p.step) - p.y0;
  return x < 0 || y < 0 || x >= p.w || y >= p.h ? 65535 : p.v[y * p.w + x];
};
/** How much of the spot is cloud, 0..1, read between the four dots around it: a lone dot is a small round cloud, not a brick. */
const coverAt = (p: Patch, a: readonly [number, number]): number => {
  const x = (a[0] + 0.151872) / p.step - 0.5 - p.x0, y = (0.151872 - a[1]) / p.step - 0.5 - p.y0, x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
  if (x0 < 0 || y0 < 0 || x0 >= p.w - 1 || y0 >= p.h - 1) return 1;
  const o = y0 * p.w + x0, on = (i: number): number => (p.v[i] === 65535 ? 0 : 1);
  return (on(o) * (1 - fx) + on(o + 1) * fx) * (1 - fy) + (on(o + p.w) * (1 - fx) + on(o + p.w + 1) * fx) * fy;
};
/** metres and optical depth per stored step, as NOAA fixes them for these files */
export const HT_STEP = 0.3052037, COD_STEP = 0.00244163;

export interface CloseUp { frame: Frame; n: number; atMs: number; name: string; bytes: number; height: Patch; depth: Patch; subLon: number }

/** Reads the part of both files that a frame needs. */
export async function loadCloseUp(files: { height: GoesFile; depth: GoesFile }, frame: Frame, n: number, get: FetchLike): Promise<CloseUp> {
  const { subLon, name, atMs } = files.height, box: [number, number, number, number] = [9, -9, 9, -9];
  for (let j = 0; j <= 16; j++) for (let i = 0; i <= 16; i++) {
    const [lon, lat] = lonLatOf(frameDir(frame, i / 16, j / 16));
    for (const h of [0, 18000]) { const s = scanOf(subLon, lon, lat, h); if (s) { box[0] = Math.min(box[0], s[0]); box[1] = Math.max(box[1], s[0]); box[2] = Math.min(box[2], s[1]); box[3] = Math.max(box[3], s[1]); } }
  }
  if (box[0] > box[1]) throw new Error("the satellite does not see this place");
  const [height, depth] = await Promise.all([readPatch(files.height, "HT", 0.000056, box, get), readPatch(files.depth, "COD", 0.000112, box, get)]);
  return { frame, n, atMs, name, bytes: height.bytes + depth.bytes, height, depth, subLon };
}

/** measured cloud bases near a spot: metres above the sea and how much to trust them here, 0..1 */
export type BaseField = (lon: number, lat: number) => { base: number; trust: number } | null;

const depthAt = (p: Patch, a: readonly [number, number]): number => {
  // read between its 4 km dots where all four are there, so the picture has no steps
  const x = (a[0] + 0.151872) / p.step - 0.5 - p.x0, y = (0.151872 - a[1]) / p.step - 0.5 - p.y0, x0 = Math.floor(x), y0 = Math.floor(y);
  if (x0 < 0 || y0 < 0 || x0 >= p.w - 1 || y0 >= p.h - 1) return NaN;
  const o = y0 * p.w + x0, q = p.v[o], b = p.v[o + 1], c = p.v[o + p.w], d = p.v[o + p.w + 1], fx = x - x0, fy = y - y0;
  if (q === 65535 || b === 65535 || c === 65535 || d === 65535) { const v = patchAt(p, a); return v === 65535 ? NaN : v * COD_STEP; }
  return ((q * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy) * COD_STEP;
};

export interface Spot extends Column { depth: number; trust: number; modelled: boolean }
/** The cloud over one spot of a close-up; without a close-up, or where that satellite can't see, the world mosaic's. */
export function closeColumn(sky: Sky, c: CloseUp | null, bases: BaseField | null, lon: number, lat: number, rain: RainField | null = null, u: Under = sky.under(lon, lat)): Spot {
  const m = bases?.(lon, lat) ?? null, low = m ? u.base + (m.base - u.base) * m.trust : u.base, w = sky.world(lon, lat, u);
  let { topM: top, depth, chance, modelled } = w;
  if (c) {
    let raw = 65535, h = 0, at: [number, number] | null = null;
    // from the ground up to where the cloud stands: three looks settle on the dot that really is over this spot
    for (let i = 0; i < 3; i++) { at = scanOf(c.subLon, lon, lat, h); const v = at ? patchAt(c.height, at) : 65535; if (v === 65535) break; raw = v; h = v * HT_STEP; }
    if (at) {
      modelled = false; chance = raw === 65535 ? 0 : 0.3 + 0.8 * coverAt(c.height, at); // half as dense on a dot's edge, its corners cut
      if (raw !== 65535) { const d = depthAt(c.depth, at); top = raw * HT_STEP; if (d > 0) depth = Math.max(0.3, d < depth && top > 7000 ? (d + depth) / 2 : d); }
    }
  }
  return { ...hang(columnOf(top, depth, chance, low, u.ground, u.low, !!m && m.trust > 0.35), u.ground, rain?.(lon, lat) ?? null, u.low), depth, trust: m?.trust ?? 0, modelled };
}

/** The close-up as the picture the graphics chip reads (like worldFace), and beside it how sure each base is. */
export function closePicture(sky: Sky, c: CloseUp | null, bases: BaseField | null, frame: Frame, n: number, rain: RainField | null = null): { dots: Uint8Array; sure: Uint8Array } {
  const dots = new Uint8Array(n * n * 4), sure = new Uint8Array(n * n), at = (u: number, v: number): [number, number] => lonLatOf(frameDir(frame, u, v)), model = lattice(sky, n, at);
  for (let y = 0, i = 0; y < n; y++) for (let x = 0; x < n; x++, i++) {
    const [lon, lat] = at((x + 0.5) / n, (y + 0.5) / n), u = model(x, y), k = closeColumn(sky, c, bases, lon, lat, rain, u);
    if (k.look > 0) put(dots, i * 4, k.topM, k.look, k.baseM, k.under); else put(dots, i * 4, u.base + 500, 0, u.base, 0);
    sure[i] = k.from === BASE_FROM.airport ? 255 * k.trust : 0;
  }
  mend(dots, n);
  return { dots, sure };
}
