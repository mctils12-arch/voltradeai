// radar - NOAA's 3D radar of the United States (MRMS): every weather radar
// joined into one block of air, 0.5 to 19 km up, 1 km apart, every 2 minutes.
//
// One height is a packed picture of 7000 x 3500 dots, 0.1 to 1.5 MB. We unpack
// it a row at a time (never the whole 49 MB at once), keep the strongest of
// each 2 x 2 dots (2 km, what the satellite close-up has), and hold only the
// blocks with rain in them: a quiet day takes 2 MB, a stormy one 25.
//
// Pure except for the fetch and the unpacking the browser does.

import { inflate, listStore, type FetchLike } from "./bytes.ts";
import { frameDir, lonLatOf, type Frame } from "./geo.ts";

export const MRMS_HOST = "https://noaa-mrms-pds.s3.amazonaws.com";
/** first dot's corner and size (degrees) of the kept 2 km grid */
export const GRID = { w: 3500, h: 1750, west: -130, north: 55, step: 0.02 } as const;
const BLOCK = 50, BX = GRID.w / BLOCK, BY = GRID.h / BLOCK;
/** heights in km, in the order they're asked for: a rough storm first, then finer */
export const HEIGHTS = { first: [1, 3, 5, 8], more: [2, 4, 6, 10, 0.5, 7, 12, 1.5, 9, 14, 2.5, 16] } as const;

/** stored echo strength: 0 = none, else dBZ * 3 (5 dBZ to 85) */
export const ECHO = { floor: 5, scale: 3 } as const;

export const heightName = (km: number): string => km.toFixed(2).padStart(5, "0");
const p2 = (n: number): string => String(n).padStart(2, "0");
const day = (ms: number): string => { const d = new Date(ms); return `${d.getUTCFullYear()}${p2(d.getUTCMonth() + 1)}${p2(d.getUTCDate())}`; };
export const stampMs = (s: string): number => Date.UTC(+s.slice(0, 4), +s.slice(4, 6) - 1, +s.slice(6, 8), +s.slice(9, 11), +s.slice(11, 13), +s.slice(13, 15));
export const fileOf = (km: number, stamp: string): string => `${MRMS_HOST}/CONUS/MergedReflectivityQC_${heightName(km)}/${stamp.slice(0, 8)}/MRMS_MergedReflectivityQC_${heightName(km)}_${stamp}.grib2.gz`;

/** The newest scan at or before a moment whose highest level is up too (levels of one scan arrive within seconds of each other). */
export async function newestScan(atMs: number, get: FetchLike): Promise<string> {
  for (const ms of [atMs, atMs - 3_600_000]) {
    const d = new Date(ms), hour = `${day(ms)}-${p2(d.getUTCHours())}`, name = heightName(HEIGHTS.first[3]);
    const files = await listStore(MRMS_HOST, `CONUS/MergedReflectivityQC_${name}/${day(ms)}/MRMS_MergedReflectivityQC_${name}_${hour}`, get);
    const stamps = files.map((f) => /_(\d{8}-\d{6})\.grib2/.exec(f.key)?.[1]).filter((s): s is string => !!s && stampMs(s) <= atMs);
    if (stamps.length) return stamps[stamps.length - 1];
  }
  throw new Error("no radar scan in the last hour");
}

/** one height, 2 km dots, only the blocks with an echo */
export interface Slice { km: number; index: Int32Array; blocks: Uint8Array }
export const sliceAt = (s: Slice, x: number, y: number): number => {
  if (x < 0 || y < 0 || x >= GRID.w || y >= GRID.h) return 0;
  const b = s.index[((y / BLOCK) | 0) * BX + ((x / BLOCK) | 0)];
  return b < 0 ? 0 : s.blocks[b * BLOCK * BLOCK + (y % BLOCK) * BLOCK + (x % BLOCK)];
};

/** The PNG inside a GRIB message: MRMS packs its numbers as a 16-bit grey picture (template 5.41). */
export function packedPicture(g: Uint8Array): { w: number; h: number; ref: number; bin: number; dec: number; idat: Uint8Array[] } {
  const d = new DataView(g.buffer, g.byteOffset, g.byteLength);
  if (String.fromCharCode(g[0], g[1], g[2], g[3]) !== "GRIB") throw new Error("radar: not a GRIB file");
  let at = 16, ref = NaN, bin = 0, dec = 0;
  const signed = (v: number): number => (v & 0x8000 ? -(v & 0x7fff) : v);
  while (at + 5 < g.length) {
    const len = d.getUint32(at), sec = g[at + 4];
    if (sec === 5) {
      if (d.getUint16(at + 9) !== 41) throw new Error(`radar: packing 5.${d.getUint16(at + 9)} is not supported`);
      ref = d.getFloat32(at + 11); bin = signed(d.getUint16(at + 15)); dec = signed(d.getUint16(at + 17));
    } else if (sec === 7) {
      let p = at + 5 + 8, w = 0, h = 0;
      const idat: Uint8Array[] = [];
      while (p + 8 < at + len) {
        const n = d.getUint32(p), type = String.fromCharCode(g[p + 4], g[p + 5], g[p + 6], g[p + 7]);
        if (type === "IHDR") {
          w = d.getUint32(p + 8); h = d.getUint32(p + 12);
          if (g[p + 16] !== 16 || g[p + 17] !== 0 || g[p + 20] !== 0) throw new Error("radar: picture kind is not supported");
        } else if (type === "IDAT") idat.push(g.subarray(p + 8, p + 8 + n));
        else if (type === "IEND") break;
        p += 12 + n;
      }
      return { w, h, ref, bin, dec, idat };
    }
    if (len < 5) break;
    at += len;
  }
  throw new Error("radar: no data in the file");
}

/** Unfilters a 16-bit grey PNG as its bytes stream in, and gives each finished row. */
export async function eachRow(idat: readonly Uint8Array[], w: number, h: number, use: (row: Uint8Array, y: number) => void): Promise<void> {
  const n = w * 2, stream = new Blob(idat as unknown as BlobPart[]).stream().pipeThrough(new DecompressionStream("deflate")).getReader();
  let prev = new Uint8Array(n), cur = new Uint8Array(n), fill = -1, filter = 0, y = 0;
  for (;;) {
    const { done, value } = await stream.read();
    if (done) break;
    let p = 0;
    while (p < value.length && y < h) {
      if (fill < 0) { filter = value[p++]; fill = 0; continue; }
      const take = Math.min(n - fill, value.length - p);
      cur.set(value.subarray(p, p + take), fill); fill += take; p += take;
      if (fill < n) continue;
      if (filter === 1) for (let i = 2; i < n; i++) cur[i] += cur[i - 2];
      else if (filter === 2) for (let i = 0; i < n; i++) cur[i] += prev[i];
      else if (filter === 3) for (let i = 0; i < n; i++) cur[i] += ((i > 1 ? cur[i - 2] : 0) + prev[i]) >> 1;
      else if (filter === 4) for (let i = 0; i < n; i++) {
        const a = i > 1 ? cur[i - 2] : 0, b = prev[i], c = i > 1 ? prev[i - 2] : 0, q = a + b - c, pa = Math.abs(q - a), pb = Math.abs(q - b), pc = Math.abs(q - c);
        cur[i] += pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      } else if (filter !== 0) throw new Error("radar: picture is damaged");
      use(cur, y++);
      const t = prev; prev = cur; cur = t; fill = -1;
    }
  }
  if (y !== h) throw new Error("radar: picture ends early");
}

export async function readSlice(km: number, stamp: string, get: FetchLike): Promise<{ slice: Slice; bytes: number }> {
  const r = await get(fileOf(km, stamp));
  if (!r.ok) throw new Error(`radar ${km} km: HTTP ${r.status}`);
  const packed = new Uint8Array(await r.arrayBuffer());
  return { slice: await unpackSlice(km, await inflate(packed, "gzip")), bytes: packed.length };
}

export async function unpackSlice(km: number, grib: Uint8Array): Promise<Slice> {
  const g = packedPicture(grib);
  if (g.w !== GRID.w * 2 || g.h !== GRID.h * 2) throw new Error("radar: grid is not the one expected");
  // raw number to stored echo, once for every number there is
  const lut = new Uint8Array(65536), k = 2 ** g.bin, q = 10 ** -g.dec;
  for (let v = 0; v < 65536; v++) { const dbz = (g.ref + v * k) * q; lut[v] = dbz < ECHO.floor ? 0 : Math.min(255, Math.round(dbz * ECHO.scale)); }
  const index = new Int32Array(BX * BY).fill(-1), band = new Uint8Array(GRID.w * BLOCK), kept: Uint8Array[] = [];
  let any = false;
  const flush = (by: number): void => {
    if (any) for (let bx = 0; bx < BX; bx++) {
      let on = false;
      const b = new Uint8Array(BLOCK * BLOCK);
      for (let y = 0; y < BLOCK; y++) for (let x = 0, o = y * GRID.w + bx * BLOCK; x < BLOCK; x++) { const v = band[o + x]; if (v) { b[y * BLOCK + x] = v; on = true; } }
      if (on) { index[by * BX + bx] = kept.length; kept.push(b); }
    }
    band.fill(0); any = false;
  };
  await eachRow(g.idat, g.w, g.h, (row, y) => {
    const o = ((y >> 1) % BLOCK) * GRID.w;
    for (let x = 0; x < g.w; x++) { const v = lut[(row[x * 2] << 8) | row[x * 2 + 1]]; if (v) { const i = o + (x >> 1); if (v > band[i]) { band[i] = v; any = true; } } }
    if (y % (BLOCK * 2) === BLOCK * 2 - 1) flush(Math.floor(y / (BLOCK * 2)));
  });
  const blocks = new Uint8Array(kept.length * BLOCK * BLOCK);
  kept.forEach((b, i) => blocks.set(b, i * BLOCK * BLOCK));
  return { km, index, blocks };
}

/** heights of the drawn block: layer 0 at 0.4 km, then every 0.75 km */
export const VOLUME = { z0: 0.4, dz: 0.75, nz: 24 } as const;

/** The scan's heights, laid on a square block of air over a frame: what the graphics chip reads. Null where no slice is loaded. */
export function buildVolume(slices: readonly Slice[], f: Frame, w: number, h: number): Uint8Array {
  const s = [...slices].sort((a, b) => a.km - b.km), out = new Uint8Array(w * h * VOLUME.nz);
  if (!s.length) return out;
  const cols = new Float32Array(s.length);
  // each layer: between which two heights it lies, and how far
  const mix = Array.from({ length: VOLUME.nz }, (_, k) => {
    const z = VOLUME.z0 + k * VOLUME.dz; let i = 0;
    while (i < s.length - 1 && s[i + 1].km <= z) i++;
    const j = Math.min(s.length - 1, i + 1), t = j === i ? 0 : Math.min(1, Math.max(0, (z - s[i].km) / (s[j].km - s[i].km)));
    return { i, j, t, k: z > s[s.length - 1].km + 1 ? 0 : 1 };
  });
  for (let y = 0, o = 0; y < h; y++) for (let x = 0; x < w; x++, o++) {
    const [lon, lat] = lonLatOf(frameDir(f, (x + 0.5) / w, (y + 0.5) / h));
    const gx = (lon - GRID.west) / GRID.step - 0.5, gy = (GRID.north - lat) / GRID.step - 0.5, x0 = Math.floor(gx), y0 = Math.floor(gy), fx = gx - x0, fy = gy - y0;
    if (x0 < 0 || y0 < 0 || x0 >= GRID.w - 1 || y0 >= GRID.h - 1) continue;
    let on = false;
    for (let i = 0; i < s.length; i++) {
      const a = sliceAt(s[i], x0, y0), b = sliceAt(s[i], x0 + 1, y0), c = sliceAt(s[i], x0, y0 + 1), d = sliceAt(s[i], x0 + 1, y0 + 1);
      cols[i] = a | b | c | d ? (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy : 0;
      if (cols[i] > 0) on = true;
    }
    if (on) for (let k = 0; k < VOLUME.nz; k++) { const m = mix[k]; if (m.k) out[k * w * h + o] = cols[m.i] * (1 - m.t) + cols[m.j] * m.t; }
  }
  return out;
}

/** The strongest echo in a column, dBZ, and the height it reaches (18 dBZ, the usual echo top), km: for a tap. */
export function echoAt(slices: readonly Slice[], lon: number, lat: number): { dbz: number; topKm: number } | null {
  const x = Math.floor((lon - GRID.west) / GRID.step), y = Math.floor((GRID.north - lat) / GRID.step);
  if (x < 0 || y < 0 || x >= GRID.w || y >= GRID.h || !slices.length) return null;
  let best = 0, top = 0;
  for (const s of slices) { const v = sliceAt(s, x, y); if (v > best) best = v; if (v >= 18 * ECHO.scale && s.km > top) top = s.km; }
  return best ? { dbz: Math.round(best / ECHO.scale), topKm: top } : null;
}
