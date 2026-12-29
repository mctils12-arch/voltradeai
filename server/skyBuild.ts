// skyBuild.ts: one adsb.lol day -> one .sky file (skyDay.ts has the format and the why).
//
// Streams the day's archive (about 3.5 GB) from adsb.lol's public GitHub releases
// and keeps none of it on disk; worker threads read and thin the traces. A day that
// fades is filled from its second copy first (skyFill.ts). Run by hand
// (scripts/sky_day_build.ts) or by the night step (skyNightJob.ts), always in a
// process of its own: the server that runs the bot never loads this file.
import path from "node:path";
import zlib from "node:zlib";
import fs from "node:fs";
import { Worker } from "node:worker_threads";
import { FLIGHT_SLOTS, encodeFlights, flightSlot } from "./pastFlights.ts";
import { nameEnds } from "./pastAirport";
import { DAY_SLOTS, countSlots, fadedWindows, type HeldTrace } from "./skyFill.ts";
import { ByteWriter, buildSkyFile, parseTraceFile, type SkyExtra, type SkyPart, type TraceAt } from "./skyDay.ts";
import { carryOut, type Answer, type Order, type TraceJob } from "./skyBuildWorker.ts";

export interface TarHead { name: string; size: number; type: string }
/** tar member at the head of `b`, or null when more bytes are needed */
export function tarHead(b: Buffer): TarHead | null {
  if (b.length < 512) return null;
  const str = (o: number, l: number) => { const e = b.indexOf(0, o); return b.toString("latin1", o, e >= 0 && e < o + l ? e : o + l); };
  const prefix = b.toString("latin1", 257, 262) === "ustar" ? str(345, 155) : "";
  const big = b[124] & 0x80;
  const size = big ? Number(b.readBigUInt64BE(128)) : parseInt(str(124, 12).trim() || "0", 8);
  return { name: (prefix ? `${prefix}/` : "") + str(0, 100), size, type: String.fromCharCode(b[156] || 48) };
}
/** the address a trace file is of; null = some other file */
const traceHex = (h: TarHead): string | null => (h.type === "0" || h.type === "\0" ? /(?:^|\/)trace_full_(~?[0-9a-f]{6})\.json$/.exec(h.name)?.[1] ?? null : null);
const padded = (size: number): number => Math.ceil(size / 512) * 512;

export type DayParts = { tag: string; parts: SkyPart[] };
/** the parts of one day as published: .tar.aa, .tar.ab ... or a single .tar; null = not there */
export async function dayParts(day: string, copy: 1 | 2 = 1): Promise<DayParts | null> {
  const d = day.replace(/-/g, "."), y = day.slice(0, 4);
  const names = copy === 1 ? ["prod-0", "prod-0tmp"] : ["staging-0", "staging-0tmp"];
  const size = async (url: string): Promise<number> => {
    const r = await fetch(url, { method: "HEAD", signal: AbortSignal.timeout(30_000) });
    if (r.status === 404) return 0;
    if (!r.ok) throw new Error(`the archive answered ${r.status}`);
    return Number(r.headers.get("content-length"));
  };
  for (const n of names) {
    const tag = `v${d}-planes-readsb-${n}`, base = `https://github.com/adsblol/globe_history_${y}/releases/download/${tag}/${tag}.tar`;
    const parts: SkyPart[] = [];
    for (const s of ["aa", "ab", "ac", "ad", "ae"]) { const b = await size(`${base}.${s}`); if (!b) break; parts.push({ url: `${base}.${s}`, size: b }); }
    if (!parts.length) { const b = await size(base); if (b) parts.push({ url: base, size: b }); }
    if (parts.length) return { tag, parts };
  }
  return null;
}

/** the parts as one byte stream, resuming where a connection broke or went quiet */
async function* stream(parts: SkyPart[]): AsyncGenerator<Buffer> {
  for (const p of parts) {
    let at = 0;
    for (let tries = 0; at < p.size;) {
      const ac = new AbortController();
      let quiet = setTimeout(() => ac.abort(), 60_000);
      try {
        const r = await fetch(p.url, { headers: { range: `bytes=${at}-` }, signal: ac.signal });
        if (r.status !== 206 || !r.body) throw new Error(`HTTP ${r.status}`);
        for await (const c of r.body as unknown as AsyncIterable<Uint8Array>) {
          clearTimeout(quiet);
          at += c.byteLength; tries = 0;
          yield Buffer.from(c.buffer, c.byteOffset, c.byteLength); // the wait for a busy worker is not the network's
          quiet = setTimeout(() => ac.abort(), 60_000);
        }
      } catch (e) {
        if (++tries > 5) throw e;
        console.warn(`[sky] ${path.basename(p.url)} broke at ${at}: ${(e as Error).message}; again`);
        await new Promise((ok) => setTimeout(ok, 2000 * tries));
      } finally { clearTimeout(quiet); }
    }
  }
}
type Member = { hex: string; off: number; size: number; bytes: Uint8Array };
/** every aircraft's trace file of a tar stream, with its place in it; returns the bytes read */
export async function* members(src: AsyncIterable<Buffer>): AsyncGenerator<Member, number> {
  let buf: Buffer[] = [], have = 0, pos = 0, want = 512, file: { size: number; hex: string | null } | null = null;
  const pull = (k: number): Buffer => {
    const b = buf.length === 1 ? buf[0] : Buffer.concat(buf);
    buf = b.length > k ? [b.subarray(k)] : [];
    have -= k; pos += k;
    return b.subarray(0, k);
  };
  for await (const c of src) {
    buf.push(c); have += c.length;
    while (have >= want) {
      if (!file) {
        const h = tarHead(pull(512)) as TarHead;
        want = padded(h.size);
        if (want) file = { size: h.size, hex: traceHex(h) }; else want = 512;
      } else {
        const off = pos, b = pull(want);
        if (file.hex) { const bytes = new Uint8Array(file.size); bytes.set(b.subarray(0, file.size)); yield { hex: file.hex, off, size: file.size, bytes }; }
        file = null; want = 512;
      }
    }
  }
  return pos;
}

export const SAMPLE_BYTES = 16_000_000;
/** aircraft heard per ten minutes in three short stretches of the archive (its order has nothing to do with time or place) */
export async function sampleSlots(parts: SkyPart[], t0: number): Promise<number[]> {
  const n = new Array<number>(DAY_SLOTS).fill(0), total = parts.reduce((s, p) => s + p.size, 0);
  let bad = 0;
  for (const share of [0.2, 0.5, 0.8]) {
    const at = Math.floor((total * share) / 512) * 512;
    let base = 0, k = 0;
    while (at >= base + parts[k].size) base += parts[k++].size;
    const from = at - base, r = await fetch(parts[k].url, { headers: { range: `bytes=${from}-${Math.min(from + SAMPLE_BYTES, parts[k].size) - 1}` }, signal: AbortSignal.timeout(120_000) });
    if (r.status !== 206) { await r.body?.cancel(); throw new Error(`the archive answered ${r.status}`); }
    const b = Buffer.from(await r.arrayBuffer());
    for (let o = 0; o + 512 <= b.length;) {
      const h = b.toString("latin1", o + 257, o + 262) === "ustar" ? tarHead(b.subarray(o, o + 512)) : null;
      if (!h || !Number.isFinite(h.size)) { o += 512; continue; } // inside a file: on to the next head
      if (traceHex(h) && o + 512 + h.size <= b.length) {
        let tr = null;
        try { tr = parseTraceFile(b.subarray(o + 512, o + 512 + h.size)); } catch (e) { if (bad++ === 0) console.warn("[sky] unreadable trace in the sample:", (e as Error).message); }
        if (tr) countSlots(n, tr.fixes.map((f) => f.t), t0);
      }
      o += 512 + padded(h.size);
    }
  }
  return n;
}

/** the bundled worker beside the caller's own bundle; the source file in dev and tests */
export function workerFile(dir: string = typeof __dirname === "string" ? __dirname : ""): string {
  const built = path.join(dir || path.resolve("dist"), "sky-worker.cjs");
  return dir && fs.existsSync(built) ? built : path.resolve("server/skyBuildWorker.ts");
}
/** hands traces to the worker threads, a few at a time each */
class Crew {
  private readonly all: Worker[];
  private readonly busy: number[];
  private wake: (() => void) | null = null;
  private broke: Error | null = null;
  constructor(n: number, private readonly take: (a: Answer) => void) {
    this.busy = new Array<number>(n).fill(0); // none = the caller's own thread (tests)
    this.all = this.busy.map((_, i) => {
      const w = new Worker(workerFile());
      w.on("message", (a: Answer) => { this.busy[i]--; try { this.take(a); } catch (e) { this.broke = e as Error; } this.wake?.(); });
      w.on("error", (e) => { this.broke = e as Error; this.wake?.(); });
      w.on("exit", () => { this.broke = this.broke ?? new Error("a worker ended"); this.wake?.(); });
      return w;
    });
  }
  private async until(ready: () => boolean): Promise<void> {
    for (;;) {
      if (this.broke) throw this.broke;
      if (ready()) return;
      await new Promise<void>((ok) => { this.wake = ok; });
    }
  }
  async give(o: Order): Promise<void> {
    if (!this.all.length) return this.take(carryOut(o));
    await this.until(() => Math.min(...this.busy) < 4);
    const i = this.busy.indexOf(Math.min(...this.busy));
    this.busy[i]++;
    this.all[i].postMessage(o);
  }
  idle(): Promise<void> { return this.until(() => this.busy.every((b) => b === 0)); }
  end(): void { for (const w of this.all) { w.removeAllListeners(); void w.terminate(); } }
}

const BATCH_BYTES = 1_500_000;
const total = (parts: SkyPart[]): number => parts.reduce((s, p) => s + p.size, 0);
/** a copy cut short by the network would look like an empty sky: never use one */
const whole = (what: string, read: number, parts: SkyPart[], craft: number) => { if (read < total(parts) - 1_100_000 || craft < 1000) throw new Error(`${what}: read ${read} of ${total(parts)} bytes, ${craft} aircraft; not used`); };

export interface SkySummary { day: string; aircraft: number; flights: number; unreadable: number; source_fixes: number; filled: string[]; still_thin: string[]; file_mb: number; seconds: number; peak_rss_mb: number }
const clock = ([a, b]: [number, number]): string => [a, b].map((s) => `${String(Math.floor(s / 3600)).padStart(2, "0")}:${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}`).join("-");

/** null = adsb.lol has not published the day */
export async function buildDay(day: string, o: { workers?: number; say?: (line: string) => void } = {}): Promise<{ file: Buffer[]; bytes: number; summary: SkySummary } | null> {
  const t0 = Date.parse(`${day}T00:00:00Z`) / 1000, began = Date.now(), say = o.say ?? (() => undefined);
  const src = await dayParts(day);
  if (!src) return null;
  let win = fadedWindows(await sampleSlots(src.parts, t0));
  const second = win.length ? await dayParts(day, 2) : null;
  if (!second) win = [];

  const index: TraceAt[] = [], index2: TraceAt[] = [], held = new Map<string, HeldTrace>();
  const slots = Array.from({ length: FLIGHT_SLOTS }, () => new ByteWriter(2048)), heard = new Array<number>(DAY_SLOTS).fill(0);
  const blocks: [Map<number, Buffer[]>, Map<number, Buffer[]>] = [new Map(), new Map()];
  let flights = 0, fixes = 0, bad = 0, holding = false;
  const crew = new Crew(o.workers ?? 1, (a) => {
    for (const r of a.index) (holding ? index2 : index).push(r);
    for (const h of a.held) held.set(h.hex, h);
    for (const h of a.flights) {
      for (const x of h.flights) nameEnds(x, t0);
      flights += h.flights.length;
      encodeFlights(slots[flightSlot(h.hex)], h, t0);
    }
    for (const p of a.pieces) { const m = blocks[p.level], l = m.get(p.key), b = Buffer.from(p.bytes); if (l) l.push(b); else m.set(p.key, [b]); }
    a.slots.forEach((n, k) => { heard[k] += n; });
    fixes += a.fixes; bad += a.bad;
  });
  try {
    const pass = async (op: Order["op"], parts: SkyPart[], done: () => number): Promise<number> => {
      let jobs: TraceJob[] = [], size = 0, said = Date.now();
      const it = members(stream(parts));
      for (;;) {
        const n = await it.next();
        if (n.done) {
          // heard only by the second copy
          if (op === "build") for (const h of Array.from(held.values())) jobs.push({ off: 0, size: 0, bytes: null, held: h });
          if (jobs.length) await crew.give({ op, jobs, t0, win }); await crew.idle();
          return n.value;
        }
        const { hex, ...file } = n.value, more = op === "build" ? held.get(hex) : undefined;
        if (more) held.delete(hex);
        jobs.push(more ? { ...file, held: more } : file); size += file.size;
        if (size > BATCH_BYTES) { await crew.give({ op, jobs, t0, win }); jobs = []; size = 0; }
        if (Date.now() - said > 20_000) { said = Date.now(); say(`${day} ${op === "hold" ? "second copy " : ""}${Math.round((n.value.off / total(parts)) * 100)}% ${done()} aircraft`); }
      }
    };
    if (second) {
      say(`${day} fades ${win.map(clock).join(", ")} UTC; reading the second copy`);
      holding = true;
      whole(`${day}, second copy`, await pass("hold", second.parts, () => index2.length), second.parts, index2.length);
      holding = false;
    }
    whole(day, await pass("build", src.parts, () => index.length), src.parts, index.length);
  } finally { crew.end(); }
  const pack = (m: Map<number, Buffer[]>) => { const p = new Map<number, Buffer>(); m.forEach((l, k) => { p.set(k, zlib.gzipSync(Buffer.concat(l), { level: 9 })); m.delete(k); }); return p; };
  const fine = pack(blocks[0]), coarse = pack(blocks[1]);
  const extra: (Omit<SkyExtra, "hexIndex"> & { index: TraceAt[] }) | undefined = second ? { ...second, windows: win, index: index2 } : undefined;
  const file = buildSkyFile({ day, t0, source: { name: "adsb.lol daily archive", ...src }, built_at: new Date().toISOString(), aircraft: index.length, source_fixes: fixes }, index, fine, coarse,
    slots.map((w) => (w.n ? zlib.gzipSync(w.done(), { level: 9 }) : Buffer.alloc(0))), extra);
  const bytes = file.reduce((s, b) => s + b.length, 0);
  return { file, bytes, summary: { day, aircraft: index.length, flights, unreadable: bad, source_fixes: fixes, filled: win.map(clock), still_thin: fadedWindows(heard, 0).map(clock), file_mb: +(bytes / 1e6).toFixed(1), seconds: Math.round((Date.now() - began) / 1000), peak_rss_mb: Math.round(process.resourceUsage().maxRSS / 1024) } };
}
