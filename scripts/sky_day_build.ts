// sky_day_build.ts: one adsb.lol day -> one .sky file (server/skyDay.ts has the format and the why).
//
//   node --import tsx scripts/sky_day_build.ts 2026-12-22 out/dir
//
// Never run by the server. Streams the day's archive (about 3.5 GB) from
// adsb.lol's public GitHub releases, holds none of it on disk, thins each
// aircraft in worker threads and writes <day>.sky. Uses about 1 GB of memory.
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import os from "node:os";
import { fileURLToPath } from "node:url";
import { Worker, isMainThread, parentPort } from "node:worker_threads";
import { FLIGHT_SLOTS, dayFlights, encodeFlights, flightSlot, type HexFlights } from "../server/pastFlights.ts";
import { ByteWriter, SKY_COARSE, SKY_COARSE_DEG, SKY_FINE, SKY_FINE_DEG, buildSkyFile, cutTrack, encodeAircraft, hexKey, markGaps, parseTraceFile, thinTrack, type SkyPart, type SkyTolerance } from "../server/skyDay.ts";

interface Job { off: number; size: number; bytes: Uint8Array }
interface Piece { level: 0 | 1; key: number; bytes: Buffer }
interface Answer { index: Array<{ key: number; off: number; size: number }>; pieces: Piece[]; flights: HexFlights[]; fixes: number; kept: [number, number]; bad: number }

function one(j: Job, t0: number, a: Answer): void {
  const tr = parseTraceFile(Buffer.from(j.bytes.buffer, j.bytes.byteOffset, j.bytes.byteLength));
  if (!tr) { a.bad++; return; }
  a.index.push({ key: hexKey(tr.hex), off: j.off, size: j.size });
  const day = tr.fixes.filter((f) => f.t >= t0 && f.t < t0 + 86_400);
  a.fixes += day.length;
  if (!day.length) return;
  const flown = dayFlights(day);
  if (flown.length) a.flights.push({ hex: tr.hex, flags: tr.flags, flights: flown });
  const callAt = (from: number, to: number): string => { // the callsign most positions of this stretch carried
    const n = new Map<string, number>();
    for (const f of day) if (f.t >= from && f.t <= to && f.c) n.set(f.c, (n.get(f.c) ?? 0) + 1);
    let best = "", most = 0;
    n.forEach((v, k) => { if (v > most) { most = v; best = k; } });
    return best;
  };
  const level = (lv: 0 | 1, tol: SkyTolerance, deg: number) => {
    const src = tol.ground ? day : day.filter((f) => f.alt !== "ground");
    const thin = thinTrack(markGaps(src.map((f) => ({ t: f.t, la: f.la, lo: f.lo, alt: f.alt }))), tol);
    a.kept[lv] += thin.length;
    cutTrack(thin, t0, deg).forEach((pts, key) => {
      const base = t0 + (key >>> 16) * 3600;
      const w = new ByteWriter(256);
      encodeAircraft(w, { hex: tr.hex, flags: tr.flags, rg: tr.rg, ty: tr.ty, c: callAt(pts[0].t, pts[pts.length - 1].t), pts }, base);
      a.pieces.push({ level: lv, key, bytes: w.done() });
    });
  };
  level(0, SKY_FINE, SKY_FINE_DEG);
  level(1, SKY_COARSE, SKY_COARSE_DEG);
}

/** tar member at the head of `b`, or null when more bytes are needed */
export function tarHead(b: Buffer): { name: string; size: number; type: string } | null {
  if (b.length < 512) return null;
  const str = (o: number, l: number) => { const e = b.indexOf(0, o); return b.toString("latin1", o, e >= 0 && e < o + l ? e : o + l); };
  const prefix = b.toString("latin1", 257, 262) === "ustar" ? str(345, 155) : "";
  const big = b[124] & 0x80;
  const size = big ? Number(b.readBigUInt64BE(128)) : parseInt(str(124, 12).trim() || "0", 8);
  return { name: (prefix ? `${prefix}/` : "") + str(0, 100), size, type: String.fromCharCode(b[156] || 48) };
}

/** the parts of one day, as published: .tar.aa, .tar.ab ... or a single .tar */
export async function dayParts(day: string): Promise<{ tag: string; parts: SkyPart[] }> {
  const d = day.replace(/-/g, "."), y = day.slice(0, 4);
  for (const tag of [`v${d}-planes-readsb-prod-0`, `v${d}-planes-readsb-prod-0tmp`]) {
    const base = `https://github.com/adsblol/globe_history_${y}/releases/download/${tag}/${tag}.tar`;
    const parts: SkyPart[] = [];
    for (const s of ["aa", "ab", "ac", "ad", "ae"]) {
      const r = await fetch(`${base}.${s}`, { method: "HEAD" });
      if (!r.ok) break;
      parts.push({ url: `${base}.${s}`, size: Number(r.headers.get("content-length")) });
    }
    if (!parts.length) {
      const r = await fetch(base, { method: "HEAD" });
      if (r.ok) parts.push({ url: base, size: Number(r.headers.get("content-length")) });
    }
    if (parts.length) return { tag, parts };
  }
  throw new Error(`${day}: adsb.lol has not published this day`);
}

/** the parts as one byte stream, resuming where a connection broke */
async function* stream(parts: SkyPart[]): AsyncGenerator<Buffer> {
  for (const p of parts) {
    let at = 0;
    for (let tries = 0; at < p.size;) {
      try {
        const r = await fetch(p.url, { headers: { range: `bytes=${at}-` } });
        if (r.status !== 206 || !r.body) throw new Error(`HTTP ${r.status}`);
        for await (const c of r.body as unknown as AsyncIterable<Uint8Array>) { at += c.byteLength; tries = 0; yield Buffer.from(c.buffer, c.byteOffset, c.byteLength); }
      } catch (e) {
        if (++tries > 5) throw e;
        console.warn(`${path.basename(p.url)} broke at ${at}: ${(e as Error).message}; again`);
        await new Promise((ok) => setTimeout(ok, 2000 * tries));
      }
    }
  }
}

async function main(day: string, outDir: string): Promise<void> {
  const t0 = Date.parse(`${day}T00:00:00Z`) / 1000, began = Date.now();
  const { tag, parts } = await dayParts(day);
  const total = parts.reduce((s, p) => s + p.size, 0);
  const n = Math.max(1, Number(process.env.SKY_WORKERS) || os.cpus().length);
  const self = fileURLToPath(import.meta.url);
  const workers = Array.from({ length: n }, () => new Worker(self, { workerData: null }));
  const busy = new Array<number>(n).fill(0);
  const index: Answer["index"] = [];
  const { nameEnds } = await import("../server/pastAirport.ts"); // reads the site's airport list; the workers never need it
  const slots = Array.from({ length: FLIGHT_SLOTS }, () => new ByteWriter(2048));
  let flightCount = 0;
  const blocks: [Map<number, Buffer[]>, Map<number, Buffer[]>] = [new Map(), new Map()];
  let fixes = 0, bad = 0, wake: (() => void) | null = null;
  const kept: [number, number] = [0, 0];
  workers.forEach((w, i) => {
    w.on("message", (a: Answer) => {
      busy[i]--;
      for (const r of a.index) index.push(r);
      for (const h of a.flights) {
        for (const x of h.flights) nameEnds(x, t0);
        flightCount += h.flights.length;
        encodeFlights(slots[flightSlot(h.hex)], h, t0);
      }
      for (const p of a.pieces) { const m = blocks[p.level], l = m.get(p.key); if (l) l.push(Buffer.from(p.bytes)); else m.set(p.key, [Buffer.from(p.bytes)]); }
      fixes += a.fixes; bad += a.bad; kept[0] += a.kept[0]; kept[1] += a.kept[1];
      wake?.();
    });
    w.on("error", (e) => { console.error(e); process.exit(1); });
  });
  const hand = async (jobs: Job[]) => {
    for (;;) {
      let i = 0;
      for (let k = 1; k < n; k++) if (busy[k] < busy[i]) i = k;
      if (busy[i] < 4) { busy[i]++; workers[i].postMessage({ jobs, t0 }); return; }
      await new Promise<void>((ok) => { wake = ok; });
    }
  };
  let buf: Buffer[] = [], have = 0, pos = 0, want = 512, inFile: { size: number; take: boolean } | null = null, jobs: Job[] = [], jobBytes = 0, said = Date.now();
  const pull = (k: number): Buffer => {
    const b = buf.length === 1 ? buf[0] : Buffer.concat(buf);
    buf = b.length > k ? [b.subarray(k)] : [];
    have -= k; pos += k;
    return b.subarray(0, k);
  };
  for await (const c of stream(parts)) {
    buf.push(c); have += c.length;
    while (have >= want) {
      if (!inFile) {
        const h = tarHead(pull(512));
        if (!h) break;
        inFile = { size: h.size, take: /(^|\/)trace_full_~?[0-9a-f]{6}\.json$/.test(h.name) && (h.type === "0" || h.type === "\0") };
        want = Math.ceil(h.size / 512) * 512;
        if (want === 0) { inFile = null; want = 512; }
      } else {
        const off = pos, b = pull(want);
        if (inFile.take) {
          const bytes = new Uint8Array(inFile.size);
          bytes.set(b.subarray(0, inFile.size));
          jobs.push({ off, size: inFile.size, bytes }); jobBytes += inFile.size;
          if (jobBytes > 1_500_000) { await hand(jobs); jobs = []; jobBytes = 0; }
        }
        inFile = null; want = 512;
      }
    }
    if (Date.now() - said > 20_000) { said = Date.now(); console.log(`${day} ${Math.round((pos / total) * 100)}% ${index.length} aircraft`); }
  }
  if (jobs.length) await hand(jobs);
  while (busy.some((b) => b > 0)) await new Promise<void>((ok) => { wake = ok; });
  workers.forEach((w) => { void w.terminate(); });
  // a day the network cut short would look like an empty sky: never write one
  if (pos < total - 1_100_000 || index.length < 1000) throw new Error(`${day}: read ${pos} of ${total} bytes, ${index.length} aircraft; not written`);
  const pack = (m: Map<number, Buffer[]>) => { const o = new Map<number, Buffer>(); m.forEach((l, k) => o.set(k, zlib.gzipSync(Buffer.concat(l), { level: 9 }))); return o; };
  const fine = pack(blocks[0]), coarse = pack(blocks[1]);
  const size = (m: Map<number, Buffer>) => Array.from(m.values()).reduce((s, b) => s + b.length, 0);
  const file = buildSkyFile({ day, t0, source: { name: "adsb.lol daily archive", tag, parts }, built_at: new Date().toISOString(), aircraft: index.length, source_fixes: fixes }, index, fine, coarse, slots.map((w) => (w.n ? zlib.gzipSync(w.done(), { level: 9 }) : Buffer.alloc(0))));
  fs.mkdirSync(outDir, { recursive: true });
  const out = path.join(outDir, `${day}.sky`), tmp = `${out}.part`;
  const fd = fs.openSync(tmp, "w");
  for (const b of file) fs.writeSync(fd, b);
  fs.closeSync(fd);
  fs.renameSync(tmp, out);
  console.log(JSON.stringify({ day, aircraft: index.length, flights: flightCount, unreadable: bad, source_fixes: fixes, kept_fine: kept[0], kept_coarse: kept[1], fine_mb: +(size(fine) / 1e6).toFixed(1), coarse_mb: +(size(coarse) / 1e6).toFixed(1), file_mb: +(fs.statSync(out).size / 1e6).toFixed(1), seconds: Math.round((Date.now() - began) / 1000), peak_rss_mb: Math.round(process.resourceUsage().maxRSS / 1024) }));
}

if (!isMainThread && parentPort) {
  const port = parentPort;
  port.on("message", (m: { jobs: Job[]; t0: number }) => {
    const a: Answer = { index: [], pieces: [], flights: [], fixes: 0, kept: [0, 0], bad: 0 };
    for (const j of m.jobs) { try { one(j, m.t0, a); } catch (e) { a.bad++; if (a.bad === 1) console.warn("unreadable trace:", (e as Error).message); } }
    port.postMessage(a);
  });
} else if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  const [day, out] = process.argv.slice(2);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day ?? "") || !out) { console.error("usage: sky_day_build.ts YYYY-MM-DD out/dir"); process.exit(2); }
  main(day, out).catch((e) => { console.error((e as Error).message); process.exit(1); });
}
