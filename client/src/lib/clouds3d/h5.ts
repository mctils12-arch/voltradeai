// h5 - the small part of the HDF5 file format that NOAA's satellite files use.
//
// A satellite picture of half the Earth is up to 28 MB, of which one view needs
// 1 to 2. The files are cut in chunks with an index, so we read the index and
// then only the chunks in view, by byte range.
//
// Supported, and checked against the files themselves: superblock 2, version 2
// object headers, chunked storage with a version 1 B-tree, shuffle + deflate.
// Anything else throws: a file we cannot read is never guessed at.

import { inflate, pool, readRange, type FetchLike } from "./bytes.ts";

export type ReadAt = (start: number, end: number) => Promise<Uint8Array>;

/** Reads a file in 64 KB pages and keeps them: headers and index sit close together. */
export function pagedReader(url: string, size: number, get: FetchLike, page = 65536): ReadAt {
  const pages = new Map<number, Promise<Uint8Array>>();
  const at = (i: number): Promise<Uint8Array> => {
    let p = pages.get(i);
    if (!p) { p = readRange(url, i * page, Math.min(size, (i + 1) * page), get); pages.set(i, p); }
    return p;
  };
  return async (start, end) => {
    const a = Math.floor(start / page), b = Math.floor((Math.min(end, size) - 1) / page);
    if (start < 0 || a > b) throw new Error("HDF5: address outside the file");
    const got = await Promise.all(Array.from({ length: b - a + 1 }, (_, i) => at(a + i)));
    if (got.length === 1) return got[0].subarray(start - a * page, end - a * page);
    const out = new Uint8Array(Math.min(end, size) - start);
    got.forEach((g, i) => {
      const from = (a + i) * page, s = Math.max(0, start - from), e = Math.min(g.length, end - from);
      out.set(g.subarray(s, e), from + s - start);
    });
    return out;
  };
}

export interface H5Chunk { at: number; size: number; offset: number[]; mask: number }
export interface H5Dataset { dims: number[]; chunk: number[]; bytes: number; shuffle: boolean; root: number }

const view = (b: Uint8Array): DataView => new DataView(b.buffer, b.byteOffset, b.byteLength);
const u64 = (d: DataView, o: number): number => { const hi = d.getUint32(o + 4, true); return hi === 0xffffffff ? NaN : hi * 2 ** 32 + d.getUint32(o, true); };
const tag = (b: Uint8Array, o: number): string => String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3]);

/** Finds a dataset at the top of the file by name: its link holds the name's length, the name, then where it is described. */
export async function openDataset(read: ReadAt, name: string, headBytes = 131072, size = 0): Promise<H5Dataset> {
  const head = await read(0, headBytes);
  if (head[0] !== 0x89 || head[1] !== 0x48 || head[2] !== 0x44 || head[3] !== 0x46) throw new Error("HDF5: not an HDF5 file");
  if (head[8] < 2 || head[9] !== 8) throw new Error(`HDF5: superblock ${head[8]} is not supported`);
  // the list of names stands near the start, in files of some months at the very end
  const at = (await named(read, head, name)) ?? (size > headBytes ? await named(read, await read(Math.max(0, size - headBytes), size), name) : null);
  if (at == null) throw new Error(`HDF5: no "${name}" in the file`);
  return describe(read, at);
}

/** Where the dataset of that name is described, read off the list of names in this part of the file. */
async function named(read: ReadAt, head: Uint8Array, name: string): Promise<number | null> {
  const d = view(head), n = Array.from(name, (c) => c.charCodeAt(0));
  for (let i = 1; i + n.length + 8 < head.length; i++) {
    if (head[i] !== n[0] || head[i - 1] !== n.length || !n.every((c, k) => head[i + k] === c)) continue;
    const at = u64(d, i + n.length);
    if (!(at > 0)) continue;
    const h = await read(at, at + 64).catch(() => null);
    if (h && tag(h, 0) === "OHDR") return at;
  }
  return null;
}

async function describe(read: ReadAt, at: number): Promise<H5Dataset> {
  const h = await read(at, at + 40), f = h[5];
  if (h[4] !== 2) throw new Error("HDF5: object header version is not supported");
  let o = 6 + (f & 0x20 ? 16 : 0) + (f & 0x10 ? 4 : 0);
  const w = 1 << (f & 3), dv = view(h);
  const len = w === 1 ? h[o] : w === 2 ? dv.getUint16(o, true) : w === 4 ? dv.getUint32(o, true) : u64(dv, o);
  o += w;
  const out: Partial<H5Dataset> = { shuffle: false };
  const blocks: Array<[number, number]> = [[at + o, at + o + len]];
  while (blocks.length) {
    const [s, e] = blocks.shift()!, b = await read(s, e), d = view(b);
    let p = 0;
    while (p + 4 <= b.length) {
      const type = b[p], size = d.getUint16(p + 1, true), q = p + 4 + (f & 4 ? 2 : 0);
      if (q + size > b.length) break;
      if (type === 0x01) {
        const rank = b[q + 1], from = q + (b[q] === 1 ? 8 : 4);
        out.dims = Array.from({ length: rank }, (_, i) => u64(d, from + i * 8));
      } else if (type === 0x03) out.bytes = d.getUint32(q + 4, true);
      else if (type === 0x08) {
        if (b[q] !== 3 || b[q + 1] !== 2) throw new Error("HDF5: storage layout is not supported");
        const rank = b[q + 2];
        out.root = u64(d, q + 3);
        out.chunk = Array.from({ length: rank - 1 }, (_, i) => d.getUint32(q + 11 + i * 4, true));
      } else if (type === 0x0b) out.shuffle = filters(b, q).includes(2);
      else if (type === 0x10) { const a = u64(d, q); blocks.push([a + 4, a + u64(d, q + 8) - 4]); }
      p = q + size;
    }
  }
  if (!out.dims || !out.chunk || !out.bytes || !(out.root! > 0)) throw new Error("HDF5: dataset has no chunk index");
  return out as H5Dataset;
}

/** ids of the filters a dataset's chunks went through: 1 deflate, 2 shuffle */
function filters(b: Uint8Array, q: number): number[] {
  const d = view(b), ids: number[] = [], v = b[q];
  let p = q + (v === 1 ? 8 : 2);
  for (let i = 0; i < b[q + 1]; i++) {
    const id = d.getUint16(p, true); ids.push(id); p += 2;
    let name = 0;
    if (v === 1 || id >= 256) { name = d.getUint16(p, true); p += 2; }
    p += 2;
    const values = d.getUint16(p, true); p += 2 + name + values * 4 + (v === 1 && values % 2 ? 4 : 0);
  }
  if (ids.some((x) => x !== 1 && x !== 2)) throw new Error(`HDF5: filter ${ids.join()} is not supported`);
  return ids;
}

/** The chunks that touch the box [lo, hi) in the dataset's own indices. */
export async function chunksIn(read: ReadAt, set: H5Dataset, lo: readonly number[], hi: readonly number[]): Promise<H5Chunk[]> {
  const rank = set.dims.length, key = 8 + 8 * (rank + 1), out: H5Chunk[] = [];
  const order = (a: readonly number[], b: readonly number[]): number => { for (let i = 0; i < rank; i++) if (a[i] !== b[i]) return a[i] - b[i]; return 0; };
  const last = hi.map((v) => v - 1);
  const walk = async (at: number): Promise<void> => {
    const h = await read(at, at + 24);
    if (tag(h, 0) !== "TREE" || h[4] !== 1) throw new Error("HDF5: chunk index is not supported");
    const level = h[5], n = view(h).getUint16(6, true), b = await read(at + 24, at + 24 + n * (key + 8) + key), d = view(b);
    const offs = (i: number): number[] => Array.from({ length: rank }, (_, k) => u64(d, i * (key + 8) + 8 + k * 8));
    const down: number[] = [];
    for (let i = 0; i < n; i++) {
      const off = offs(i), child = u64(d, i * (key + 8) + key);
      if (level > 0) { // rows then columns: skip a branch that ends before the box or starts after it
        if (order(offs(i + 1), lo.map((v, k) => Math.floor(v / set.chunk[k]) * set.chunk[k])) > 0 && order(off, last) <= 0) down.push(child);
      } else if (off.every((v, k) => v < hi[k] && v + set.chunk[k] > lo[k])) out.push({ at: child, size: d.getUint32(i * (key + 8), true), mask: d.getUint32(i * (key + 8) + 4, true), offset: off });
    }
    await Promise.all(down.map(walk));
  };
  await walk(set.root);
  return out;
}

/** Reads chunks, neighbours in one request, and hands each over unpacked (bytes still in the file's little-endian order). */
export async function readChunks(url: string, set: H5Dataset, chunks: readonly H5Chunk[], get: FetchLike, use: (c: H5Chunk, planes: Uint8Array, n: number) => void, width = 5): Promise<number> {
  const s = [...chunks].sort((a, b) => a.at - b.at), runs: H5Chunk[][] = [];
  for (const c of s) {
    const r = runs[runs.length - 1], p = r?.[r.length - 1];
    if (p && c.at - (p.at + p.size) < 16384 && c.at + c.size - r[0].at < 1.5e6) r.push(c); else runs.push([c]);
  }
  const n = set.chunk.reduce((a, b) => a * b, 1);
  let total = 0;
  await pool(runs, width, async (r) => {
    const from = r[0].at, end = r[r.length - 1].at + r[r.length - 1].size, b = await readRange(url, from, end, get);
    total += b.length;
    for (const c of r) {
      if (c.mask) throw new Error("HDF5: chunk skipped a filter");
      const raw = await inflate(b.subarray(c.at - from, c.at - from + c.size), "deflate");
      if (raw.length !== n * set.bytes) throw new Error("HDF5: chunk has the wrong size");
      use(c, raw, n);
    }
  });
  return total;
}
