// skyStore.ts: reads the recorded-sky day files (server/skyDay.ts) by byte range.
//
// A day file is looked for on the data disk first (SKY_DAY_DIR, else
// <archive>/sky), then in the archive bucket (sky/YYYY-MM-DD.sky). Only the
// pieces a question needs are read, a few at a time, and nothing bigger than a
// header and a few index slices stays in memory: this process also runs the
// trading loop.
import fs from "fs";
import path from "path";
import zlib from "zlib";
import { archiveBaseDir } from "./datacoreArchive";
import { createR2Client, r2ConfigFromEnv, type R2Client } from "./r2Client";
import { decodeFlights, type HexFlights } from "./pastFlights";
import { cellsInBox, hexBucket, hexKey, parseSkyHeader, SKY_BLOCK_REC, SKY_HEX_REC, type SkyHeader, type SkySection } from "./skyDay";

export interface SkySource { name: string; read(day: string, off: number, len: number): Promise<Buffer | null> }

/** a plane's flight list opens 30 days at once; an open day is its first 32 KB and a few index slices */
export const SKY_KEEP_DAYS = 34;
/** index slices kept across all open days */
export const SKY_KEEP_SLICES = 96;
export const SKY_MISS_MS = 5 * 60_000;
/** neighbouring blocks closer than this are fetched in one read */
export const SKY_JOIN_BYTES = 128 * 1024;
export const SKY_READ_MAX = 8 * 1024 * 1024;
const HEAD_GUESS = 32 * 1024;

export function localSource(dir: () => string = () => process.env.SKY_DAY_DIR || path.join(archiveBaseDir(), "sky")): SkySource {
  return {
    name: "disk",
    async read(day, off, len) {
      let fh: fs.promises.FileHandle;
      try { fh = await fs.promises.open(path.join(dir(), `${day}.sky`), "r"); } catch { return null; }
      try {
        const b = Buffer.alloc(len);
        const { bytesRead } = await fh.read(b, 0, len, off);
        return b.subarray(0, bytesRead);
      } finally { await fh.close(); }
    },
  };
}
export function r2Source(client: R2Client): SkySource {
  return {
    name: "r2",
    async read(day, off, len) {
      if (!client.configured) return null;
      const r = await client.getObject(`sky/${day}.sky`, { range: [off, off + len - 1], maxBytes: len });
      return r.ok && r.body ? r.body : null;
    },
  };
}

interface OpenDay { src: SkySource; h: SkyHeader; dataOff: number; head: Buffer; at: number }
export interface SkyBlockRef { key: number; hour: number; off: number; len: number }

export class SkyStore {
  private slices = new Map<string, Buffer>();
  private days = new Map<string, OpenDay | { missAt: number }>();
  private readonly sources: SkySource[];
  private readonly now: () => number;
  constructor(sources?: SkySource[], now: () => number = () => Date.now()) {
    this.sources = sources ?? [localSource(), r2Source(createR2Client(r2ConfigFromEnv(), { timeoutMs: 10_000, maxRetries: 1 }))];
    this.now = now;
  }

  async open(day: string): Promise<OpenDay | null> {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) return null;
    const hit = this.days.get(day);
    if (hit && "h" in hit) { hit.at = this.now(); return hit; }
    if (hit && this.now() - hit.missAt < SKY_MISS_MS) return null;
    for (const src of this.sources) {
      let head = await src.read(day, 0, HEAD_GUESS);
      if (!head?.length) continue;
      let p = parseSkyHeader(head);
      if (p && "need" in p) { head = await src.read(day, 0, p.need); p = head ? parseSkyHeader(head) : null; }
      if (!p || !("header" in p) || p.header.day !== day) { console.warn(`[sky] ${day} on ${src.name}: not a readable day file`); continue; }
      const d: OpenDay = { src, h: p.header, dataOff: p.dataOff, head: head as Buffer, at: this.now() };
      this.days.set(day, d);
      this.trim();
      return d;
    }
    this.days.set(day, { missAt: this.now() });
    this.trim();
    return null;
  }
  private trim(): void {
    while (this.days.size > SKY_KEEP_DAYS) {
      let old: string | null = null, at = Infinity;
      this.days.forEach((d, k) => { const t = "h" in d ? d.at : d.missAt; if (t < at) { at = t; old = k; } });
      if (old == null) return;
      this.days.delete(old);
    }
  }
  size(): number { return this.days.size; }

  private async bytes(d: OpenDay, off: number, len: number): Promise<Buffer> {
    const at = d.dataOff + off;
    if (at + len <= d.head.length) return d.head.subarray(at, at + len);
    const b = await d.src.read(d.h.day, at, len);
    if (!b || b.length !== len) throw new Error(`recorded sky ${d.h.day}: read ${b?.length ?? 0} of ${len} bytes`);
    return b;
  }
  private async slice(d: OpenDay, name: string, off: number, len: number): Promise<Buffer> {
    const id = `${d.h.day}|${name}`, k = this.slices.get(id);
    if (k) { this.slices.delete(id); this.slices.set(id, k); return k; }
    const b = len ? await this.bytes(d, off, len) : Buffer.alloc(0);
    if (this.slices.size >= SKY_KEEP_SLICES) this.slices.delete(this.slices.keys().next().value as string);
    this.slices.set(id, b);
    return b;
  }

  /** one aircraft's flights that day; null = it was not heard */
  async flights(d: OpenDay, hex: string): Promise<HexFlights | null> {
    const { off, slots, body } = d.h.flights, s = hexKey(hex) % slots;
    const at = await this.bytes(d, off + s * 8, 8), len = at.readUInt32LE(4);
    if (!len) return null;
    return decodeFlights(zlib.gunzipSync(await this.bytes(d, body + at.readUInt32LE(0), len), { maxOutputLength: 4 * 1024 * 1024 }), d.h.t0, hex);
  }

  /** where one aircraft's full trace lies in the source archive, or in the day's second copy */
  async trace(d: OpenDay, hex: string, copy: 1 | 2 = 1): Promise<{ off: number; size: number } | null> {
    const at = copy === 1 ? d.h.hexIndex : d.h.extra?.hexIndex;
    if (!at) return null;
    const key = hexKey(hex), b = hexBucket(key), { off, fan } = at;
    const recs = await this.slice(d, `x${copy}.${b}`, off + fan[b] * SKY_HEX_REC, (fan[b + 1] - fan[b]) * SKY_HEX_REC);
    let lo = 0, hi = recs.length / SKY_HEX_REC - 1;
    while (lo <= hi) {
      const m = (lo + hi) >> 1, k = recs.readUInt32LE(m * SKY_HEX_REC);
      if (k === key) return { off: recs.readUIntLE(m * SKY_HEX_REC + 4, 5), size: recs.readUIntLE(m * SKY_HEX_REC + 9, 3) };
      if (k < key) lo = m + 1; else hi = m - 1;
    }
    return null;
  }

  /** the blocks a box and an hour range touch, in file order */
  async refs(d: OpenDay, level: "fine" | "coarse", box: { w: number; s: number; e: number; n: number }, h0: number, h1: number): Promise<SkyBlockRef[]> {
    const sec: SkySection = d.h[level], cells = new Set(cellsInBox(box, sec.deg)), out: SkyBlockRef[] = [];
    for (let h = Math.max(0, h0); h <= Math.min(23, h1); h++) {
      const a = sec.hours[h], b = sec.hours[h + 1];
      const recs = await this.slice(d, `${level}${h}`, sec.off + a * SKY_BLOCK_REC, (b - a) * SKY_BLOCK_REC);
      for (let o = 0; o < recs.length; o += SKY_BLOCK_REC) {
        const key = recs.readUInt32LE(o);
        if (cells.has(key % 65536)) out.push({ key, hour: h, len: recs.readUInt32LE(o + 4), off: recs.readDoubleLE(o + 8) });
      }
    }
    return out;
  }

  /** each block's bytes, unzipped, one read of the file at a time */
  async *blocks(d: OpenDay, refs: SkyBlockRef[]): AsyncGenerator<{ ref: SkyBlockRef; raw: Buffer }> {
    for (let i = 0; i < refs.length;) {
      let j = i + 1;
      while (j < refs.length && refs[j].off - (refs[j - 1].off + refs[j - 1].len) < SKY_JOIN_BYTES && refs[j].off + refs[j].len - refs[i].off <= SKY_READ_MAX) j++;
      const from = refs[i].off, body = await this.bytes(d, from, refs[j - 1].off + refs[j - 1].len - from);
      for (; i < j; i++) {
        const o = refs[i].off - from;
        const raw = await new Promise<Buffer>((ok, no) => zlib.gunzip(body.subarray(o, o + refs[i].len), { maxOutputLength: 32 * 1024 * 1024 }, (e, b) => (e ? no(e) : ok(b))));
        yield { ref: refs[i], raw };
      }
    }
  }
}
export type { OpenDay };
