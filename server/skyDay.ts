// skyDay.ts: one recorded day of the whole sky in one small file (2026-12-28).
//
// WHY. "it should just show me the past flight ... if we have the past data on
// the real planes from the past flight we could add those" (the owner). Our own
// record of the planes AROUND a flight is one position about every 16 minutes:
// nothing can move on that. adsb.lol publishes every aircraft of a UTC day,
// every few seconds, as a free daily archive (ODbL 1.0; about 3.5 GB a day).
//
// THE FILE ("YYYY-MM-DD.sky", server/skyBuild.ts makes it, in a
// process of its own) is read by byte range, so a question about one area and a few hours
// touches only its own pieces:
//   magic "VTSKY1\n\0" | u32 header length | header JSON | sections
//   - hex index: every aircraft of the day -> where its FULL trace lies in the
//     source archive, 12 bytes each, sorted, with a 257-entry fan-out by the
//     address's first byte. One picked aircraft is then one small range read
//     of the original: every position, nothing thinned.
//   - flight list: every aircraft's flights of the day with their airports,
//     gzipped in small slots, so a plane's 30 days are 30 small reads;
//   - fine blocks: 5 degree cell x hour, tracks thinned to the positions that
//     change the drawn path (SKY_FINE);
//   - coarse blocks: 15 degree cell x hour, airborne only (SKY_COARSE), for
//     wide views.
//   A block is gzip over varints (encodeBlock). Each aircraft's piece carries
//   one position past each edge of its cell and hour, so a plane never stops
//   short at a seam; the reader drops the doubles.
//
// THINNING NEVER INVENTS. Every kept position was broadcast. The test is taken
// at each dropped position's own TIME: the straight line between its kept
// neighbours passes within the tolerance of where the aircraft really was then.
// A hole of more than SKY_GAP_SEC in the source stays a hole.

import zlib from "zlib";

export const SKY_MAGIC = Buffer.from("VTSKY1\n\0", "latin1");
export const SKY_GAP_SEC = 600;
/** no two kept positions are further apart than this unless the source has a hole */
export const SKY_MAX_SPAN_SEC = 540;
export const SKY_HEX_REC = 12;
export const SKY_BLOCK_REC = 16;

export interface SkyTolerance { airM: number; groundM: number; altFt: number; ground: boolean }
export const SKY_FINE: SkyTolerance = { airM: 75, groundM: 15, altFt: 125, ground: true };
export const SKY_COARSE: SkyTolerance = { airM: 900, groundM: 0, altFt: 900, ground: false };
export const SKY_FINE_DEG = 5;
export const SKY_COARSE_DEG = 15;

/** flags kept per aircraft; ladd/pia come from the archive's own dbFlags */
export const SKY_FLAG = { nonIcao: 1, ladd: 2, pia: 4, military: 8 } as const;
/** altitude in feet; "ground" = on the ground; null = not broadcast */
export type SkyAlt = number | "ground" | null;
export interface SkyFix { t: number; la: number; lo: number; alt: SkyAlt; gap?: boolean }
export interface SkyAircraft { hex: string; flags: number; rg: string; ty: string; c: string; pts: SkyFix[] }

export interface SkyPart { url: string; size: number }
export interface SkySection { deg: number; off: number; count: number; hours: number[] }
export interface SkyHeader {
  v: 1;
  day: string;
  /** unix seconds of 00:00 UTC */
  t0: number;
  source: { name: string; tag: string; parts: SkyPart[] };
  credit: { text: string; url: string; licence: string };
  built_at: string;
  aircraft: number;
  source_fixes: number;
  /** each aircraft's flights of the day (pastFlights.ts): `slots` pairs of u32 offset and length, at `off` */
  flights: { off: number; slots: number; body: number };
  hexIndex: { off: number; count: number; fan: number[] };
  fine: SkySection;
  coarse: SkySection;
  /** the day's second copy, used only for the hours the first one lost (skyFill.ts) */
  extra?: SkyExtra;
}
/** `windows` = [from, to) seconds after t0; `hexIndex` as above, into this copy's own parts */
export interface SkyExtra { tag: string; parts: SkyPart[]; windows: Array<[number, number]>; hexIndex: { off: number; count: number; fan: number[] } }
export interface TraceAt { key: number; off: number; size: number }

export const SKY_CREDIT = {
  text: "Recorded positions: adsb.lol contributors",
  url: "https://www.adsb.lol/docs/open-data/historical/",
  licence: "ODbL 1.0",
} as const;

// ── addresses ─────────────────────────────────────────────────────────────
/** "~" marks an address that is not an ICAO one; it gets its own bit above the 24 */
export function hexKey(hex: string): number {
  const non = hex.startsWith("~");
  const n = parseInt(non ? hex.slice(1) : hex, 16);
  return (non ? 0x1000000 : 0) + n;
}
export function keyHex(key: number): string {
  const non = key >= 0x1000000;
  return (non ? "~" : "") + (key % 0x1000000).toString(16).padStart(6, "0");
}
/** fan-out bucket: the address's first byte; every non-ICAO address in the last */
export const hexBucket = (key: number): number => (key >= 0x1000000 ? 256 : key >>> 16);

// ── cells ─────────────────────────────────────────────────────────────────
export function cellOf(la: number, lo: number, deg: number): number {
  const cols = 360 / deg, rows = 180 / deg;
  const x = Math.min(cols - 1, Math.max(0, Math.floor((lo + 180) / deg)));
  const y = Math.min(rows - 1, Math.max(0, Math.floor((la + 90) / deg)));
  return y * cols + x;
}
/** every cell a box touches; w > e = across the antimeridian */
export function cellsInBox(b: { w: number; s: number; e: number; n: number }, deg: number): number[] {
  const cols = 360 / deg, rows = 180 / deg;
  const col = (lo: number) => Math.min(cols - 1, Math.max(0, Math.floor((lo + 180) / deg)));
  const row = (la: number) => Math.min(rows - 1, Math.max(0, Math.floor((la + 90) / deg)));
  const x0 = col(b.w), x1 = col(b.e), y0 = row(b.s), y1 = row(b.n);
  const xs: number[] = [];
  if (b.w <= b.e) for (let x = x0; x <= x1; x++) xs.push(x);
  else { for (let x = x0; x < cols; x++) xs.push(x); for (let x = 0; x <= x1; x++) if (!xs.includes(x)) xs.push(x); }
  const out: number[] = [];
  for (let y = y0; y <= y1; y++) for (const x of xs) out.push(y * cols + x);
  return out;
}

// ── thinning ──────────────────────────────────────────────────────────────
const M_PER_DEG = 111_320;

/** Pure: mark the holes: a silence over SKY_GAP_SEC, or a jump across the
 *  antimeridian (a straight line there would cross the whole map). */
export function markGaps(p: SkyFix[]): SkyFix[] {
  for (let k = 1; k < p.length; k++) {
    if (p[k].t - p[k - 1].t > SKY_GAP_SEC || Math.abs(p[k].lo - p[k - 1].lo) > 180) p[k].gap = true;
  }
  return p;
}

/** Pure: time-aware Douglas-Peucker inside each unbroken stretch. */
export function thinTrack(p: SkyFix[], tol: SkyTolerance): SkyFix[] {
  const n = p.length;
  if (n === 0) return [];
  const keep = new Uint8Array(n);
  let a0 = 0;
  const run = (from: number, to: number) => {
    keep[from] = 1; keep[to] = 1;
    const st: number[] = [from, to];
    while (st.length) {
      const b = st.pop() as number, a = st.pop() as number;
      if (b - a < 2) continue;
      const A = p[a], B = p[b];
      const dt = B.t - A.t || 1;
      const mLon = Math.cos((A.la * Math.PI) / 180) * M_PER_DEG;
      const aG = A.alt === "ground", bG = B.alt === "ground";
      const za = typeof A.alt === "number" ? A.alt : null, zb = typeof B.alt === "number" ? B.alt : null;
      let worst = 0, wi = -1;
      for (let k = a + 1; k < b; k++) {
        const q = p[k];
        const f = (q.t - A.t) / dt;
        const dy = (q.la - (A.la + (B.la - A.la) * f)) * M_PER_DEG;
        const dx = (q.lo - (A.lo + (B.lo - A.lo) * f)) * mLon;
        const g = q.alt === "ground";
        let e = Math.sqrt(dx * dx + dy * dy) / (g ? tol.groundM || tol.airM : tol.airM);
        if (typeof q.alt === "number" && za != null && zb != null) e = Math.max(e, Math.abs(q.alt - (za + (zb - za) * f)) / tol.altFt);
        // leaving or touching the ground is an event: the change itself is kept
        else if ((g && !(aG && bG)) || (!g && (aG || bG))) e = Math.max(e, 1.0001);
        if (e > worst) { worst = e; wi = k; }
      }
      if (worst > 1) { keep[wi] = 1; st.push(a, wi, wi, b); }
    }
  };
  for (let k = 1; k <= n; k++) {
    if (k === n || p[k].gap) { run(a0, k - 1); a0 = k; }
  }
  const out: SkyFix[] = [];
  let last = -1;
  for (let k = 0; k < n; k++) {
    if (!keep[k]) {
      // never let two kept positions drift apart further than the reader's own gap rule
      if (last >= 0 && k + 1 < n && !p[k + 1].gap && p[k + 1].t - p[last].t > SKY_MAX_SPAN_SEC) keep[k] = 1;
      else continue;
    }
    out.push(p[k]);
    last = k;
  }
  return out;
}

// ── one aircraft's day -> its pieces ───────────────────────────────────────
/** Pure: cut a thinned track into (hour, cell) pieces, each with one position
 *  past either edge. Key = hour * 65536 + cell. */
export function cutTrack(p: SkyFix[], t0: number, deg: number): Map<number, SkyFix[]> {
  const out = new Map<number, SkyFix[]>();
  const keyOf = (f: SkyFix) => Math.min(23, Math.max(0, Math.floor((f.t - t0) / 3600))) * 65536 + cellOf(f.la, f.lo, deg);
  const add = (key: number, f: SkyFix) => {
    const l = out.get(key);
    if (!l) out.set(key, [{ ...f, gap: undefined }]); // a piece's first position has nothing before it
    else if (l[l.length - 1].t !== f.t) l.push(f);
  };
  for (let k = 0; k < p.length; k++) {
    const key = keyOf(p[k]);
    if (k > 0 && !p[k].gap) {
      const prev = keyOf(p[k - 1]);
      if (prev !== key) {
        add(prev, p[k]);                      // the old piece runs on to here
        const l = out.get(key);
        if (!l || l[l.length - 1].t !== p[k - 1].t) {
          if (!l) add(key, p[k - 1]);         // and the new one starts one back
          else l.push({ ...p[k - 1], gap: true }); // came back into a cell it had left
        }
      }
    }
    const l = out.get(key);
    if (l && k > 0 && p[k].gap && l[l.length - 1].t !== p[k].t) l.push(p[k]);
    else add(key, p[k]);
  }
  return out;
}

// ── varints ───────────────────────────────────────────────────────────────
export class ByteWriter {
  buf: Buffer; n = 0;
  constructor(size = 4096) { this.buf = Buffer.allocUnsafe(size); }
  private room(k: number) {
    if (this.n + k <= this.buf.length) return;
    const b = Buffer.allocUnsafe(Math.max(this.buf.length * 2, this.n + k));
    this.buf.copy(b, 0, 0, this.n);
    this.buf = b;
  }
  u(v: number) {
    this.room(8);
    while (v >= 128) { this.buf[this.n++] = (v % 128) | 128; v = Math.floor(v / 128); }
    this.buf[this.n++] = v;
  }
  z(v: number) { this.u(v < 0 ? -v * 2 - 1 : v * 2); }
  s(v: string) {
    const b = Buffer.from(v, "latin1").subarray(0, 255);
    this.room(b.length + 1);
    this.buf[this.n++] = b.length;
    b.copy(this.buf, this.n);
    this.n += b.length;
  }
  done(): Buffer { return Buffer.from(this.buf.subarray(0, this.n)); }
}
export class ByteReader {
  readonly buf: Buffer; n = 0;
  constructor(buf: Buffer) { this.buf = buf; }
  get more(): boolean { return this.n < this.buf.length; }
  u(): number {
    let v = 0, m = 1;
    for (;;) {
      if (this.n >= this.buf.length) throw new Error("sky block ends early");
      const b = this.buf[this.n++];
      v += (b & 127) * m;
      if (b < 128) return v;
      m *= 128;
    }
  }
  z(): number { const v = this.u(); return v % 2 ? -(v + 1) / 2 : v / 2; }
  s(): string { const l = this.buf[this.n++]; const s = this.buf.toString("latin1", this.n, this.n + l); this.n += l; return s; }
}

const POS = 10_000;         // 0.0001 degree, about 11 m: the site's own archive keeps the same
const ALT_FT = 25;
const altCode = (a: SkyAlt): number => (a === "ground" ? 0 : a == null ? 1 : Math.max(2, Math.round(a / ALT_FT) + 102));
const codeAlt = (c: number): SkyAlt => (c === 0 ? "ground" : c === 1 ? null : (c - 102) * ALT_FT);

/** one aircraft's piece; `base` = the hour's first second */
export function encodeAircraft(w: ByteWriter, a: SkyAircraft, base: number): void {
  w.u(hexKey(a.hex)); w.u(a.flags); w.s(a.rg); w.s(a.ty); w.s(a.c); w.u(a.pts.length);
  let t = base, y = 0, x = 0, z = 0;
  for (const p of a.pts) {
    const pt = Math.round(p.t), py = Math.round(p.la * POS), px = Math.round(p.lo * POS), pz = altCode(p.alt);
    const dt = pt - t;
    w.u((dt < 0 ? -dt * 2 - 1 : dt * 2) * 2 + (p.gap ? 1 : 0));
    w.z(py - y); w.z(px - x); w.z(pz - z);
    t = pt; y = py; x = px; z = pz;
  }
}
/** the part of the sky and the time a question is about; w > e = across the antimeridian */
export interface SkyWindow { w: number; s: number; e: number; n: number; from: number; to: number }
/** does the straight way between two positions touch the window? (a box test: it may say yes to a near miss) */
export function touches(b: SkyWindow, t1: number, la1: number, lo1: number, t2: number, la2: number, lo2: number): boolean {
  if (t2 < b.from || t1 > b.to || Math.max(la1, la2) < b.s || Math.min(la1, la2) > b.n) return false;
  const lo = Math.min(lo1, lo2), hi = Math.max(lo1, lo2);
  return b.w <= b.e ? hi >= b.w && lo <= b.e : hi >= b.w || lo <= b.e;
}
/** one aircraft's part of a block, cut to the window: four whole numbers a position
 *  (seconds after the hour, latitude and longitude x 10000, height code x 2 + gap) */
export interface SkyPiece { key: number; flags: number; rg: string; ty: string; c: string; base: number; pts: Int32Array; t0: number; t1: number; air: boolean }

let scratch = new Int32Array(4096);
/** the aircraft of a block that touch the window (none given = all), each with the
 *  position either side of it. `shown` false = only its address is reported.
 *  Nothing is built for a position outside, so a wide question stays light. */
export function scanBlock(raw: Buffer, base: number, win?: SkyWindow, shown?: (c: string, flags: number) => boolean,
  /** this aircraft is left out as if it were not in the block: not drawn and not counted */
  gone?: (key: number, rg: string, c: string) => boolean): { pieces: SkyPiece[]; held: number[] } {
  const r = new ByteReader(raw), pieces: SkyPiece[] = [], held: number[] = [];
  while (r.more) {
    const key = r.u(), flags = r.u(), rg = r.s(), ty = r.s(), c = r.s(), n = r.u();
    const show = !shown || shown(c, flags);
    if (scratch.length < n * 8) scratch = new Int32Array(n * 8);
    let m = 0, air = false, any = false;
    let t = 0, y = 0, x = 0, z = 0, pt = 0, py = 0, px = 0, pz = 0, took = false;
    for (let k = 0; k < n; k++) {
      const h = r.u(), g = h % 2, d = (h - g) / 2;
      t += d % 2 ? -(d + 1) / 2 : d / 2;
      y += r.z(); x += r.z(); z += r.z();
      const joined = k > 0 && !g;
      const hit = !win || touches(win, base + t, y / POS, x / POS, base + t, y / POS, x / POS)
        || (joined && touches(win, base + pt, py / POS, px / POS, base + t, y / POS, x / POS));
      if (hit) {
        any = true;
        if (show) {
          // the position before, when the way here crossed the edge
          if (joined && !took) { scratch[m++] = pt; scratch[m++] = py; scratch[m++] = px; scratch[m++] = pz * 2 + (m > 4 ? 1 : 0); }
          scratch[m++] = t; scratch[m++] = y; scratch[m++] = x; scratch[m++] = z * 2 + (g && m > 4 ? 1 : 0);
          if (z !== 0) air = true;
        }
      }
      took = hit; pt = t; py = y; px = x; pz = z;
    }
    if (!any || gone?.(key, rg, c)) continue;
    if (!show) { held.push(key); continue; }
    const pts = scratch.slice(0, m);
    pieces.push({ key, flags, rg, ty, c, base, pts, t0: base + pts[0], t1: base + pts[m - 4], air });
  }
  return { pieces, held };
}
export function pieceFixes(p: SkyPiece): SkyFix[] {
  const out: SkyFix[] = [];
  for (let k = 0; k < p.pts.length; k += 4) {
    const z = p.pts[k + 3];
    out.push({ t: p.base + p.pts[k], la: p.pts[k + 1] / POS, lo: p.pts[k + 2] / POS, alt: codeAlt(z >> 1), ...(z & 1 ? { gap: true } : {}) });
  }
  return out;
}

// ── the source's own trace (readsb trace_full JSON) ────────────────────────
export interface SourceTrace { hex: string; rg: string; ty: string; flags: number; fixes: Array<SkyFix & { c: string }> }
/** Pure: a parsed trace_full document -> its positions with the callsign in force at each */
export function readTrace(d: unknown): SourceTrace | null {
  const o = d as { icao?: unknown; r?: unknown; t?: unknown; dbFlags?: unknown; timestamp?: unknown; trace?: unknown } | null;
  if (!o || typeof o.icao !== "string" || typeof o.timestamp !== "number" || !Array.isArray(o.trace)) return null;
  const hex = o.icao.toLowerCase();
  if (!/^~?[0-9a-f]{6}$/.test(hex)) return null;
  const db = typeof o.dbFlags === "number" ? o.dbFlags : 0;
  const flags = (hex[0] === "~" ? SKY_FLAG.nonIcao : 0) | (db & 8 ? SKY_FLAG.ladd : 0) | (db & 4 ? SKY_FLAG.pia : 0) | (db & 1 ? SKY_FLAG.military : 0);
  const fixes: SourceTrace["fixes"] = [];
  let c = "", last = -Infinity;
  for (const row of o.trace as unknown[]) {
    if (!Array.isArray(row)) continue;
    const [dt, la, lo, alt] = row as unknown[];
    const f = (row[8] as { flight?: unknown } | null)?.flight;
    if (typeof f === "string" && f.trim()) c = f.trim();
    if (typeof dt !== "number" || typeof la !== "number" || typeof lo !== "number") continue;
    if (!(Math.abs(la) <= 90 && Math.abs(lo) <= 180)) continue;
    const t = o.timestamp + dt;
    if (!(t > last)) continue;
    last = t;
    fixes.push({ t, la, lo, alt: alt === "ground" ? "ground" : typeof alt === "number" ? alt : null, c });
  }
  return { hex, rg: typeof o.r === "string" ? o.r : "", ty: typeof o.t === "string" ? o.t : "", flags, fixes };
}
export function parseTraceFile(bytes: Buffer): SourceTrace | null {
  const raw = bytes[0] === 0x1f && bytes[1] === 0x8b ? zlib.gunzipSync(bytes, { maxOutputLength: 64 * 1024 * 1024 }) : bytes;
  return readTrace(JSON.parse(raw.toString("utf8")));
}

// ── the header, checked before anything is believed ────────────────────────
const PART_URL = /^https:\/\/github\.com\/adsblol\/globe_history_20\d\d\/releases\/download\/v[\w.-]+\/v[\w.-]+\.tar(\.[a-z]{2})?$/;
export function parseSkyHeader(head: Buffer): { header: SkyHeader; dataOff: number } | { need: number } | null {
  if (head.length < 12 || !head.subarray(0, 8).equals(SKY_MAGIC)) return null;
  const len = head.readUInt32LE(8);
  if (len > 1_000_000) return null;
  if (head.length < 12 + len) return { need: 12 + len };
  let h: SkyHeader;
  try { h = JSON.parse(head.toString("utf8", 12, 12 + len)) as SkyHeader; } catch { return null; }
  if (h?.v !== 1 || !/^\d{4}-\d{2}-\d{2}$/.test(h.day) || Date.parse(`${h.day}T00:00:00Z`) / 1000 !== h.t0) return null;
  if (!Array.isArray(h.source?.parts) || !h.source.parts.every((p) => PART_URL.test(p.url) && p.size > 0)) return null;
  if (!(h.flights?.slots > 0)) return null;
  if (h.extra && (!Array.isArray(h.extra.parts) || !h.extra.parts.every((p) => PART_URL.test(p.url) && p.size > 0) || h.extra.hexIndex?.fan?.length !== 258 || !Array.isArray(h.extra.windows))) return null;
  if (h.hexIndex?.fan?.length !== 258 || h.fine?.hours?.length !== 25 || h.coarse?.hours?.length !== 25) return null;
  return { header: h, dataOff: 12 + len };
}

function hexTable(index: TraceAt[]): { buf: Buffer; fan: number[] } {
  const idx = index.slice().sort((a, b) => hexBucket(a.key) - hexBucket(b.key) || a.key - b.key);
  const buf = Buffer.alloc(idx.length * SKY_HEX_REC);
  const fan = new Array<number>(258).fill(0);
  idx.forEach((r, i) => {
    buf.writeUInt32LE(r.key, i * SKY_HEX_REC);
    buf.writeUIntLE(r.off, i * SKY_HEX_REC + 4, 5);
    buf.writeUIntLE(Math.min(r.size, 0xffffff), i * SKY_HEX_REC + 9, 3);
    fan[hexBucket(r.key) + 1] = i + 1;
  });
  for (let k = 1; k < 258; k++) fan[k] = Math.max(fan[k], fan[k - 1]);
  return { buf, fan };
}

/** assemble the file (the builder and the tests). Blocks come already gzipped. */
export function buildSkyFile(meta: Omit<SkyHeader, "v" | "flights" | "hexIndex" | "fine" | "coarse" | "credit" | "extra">,
  index: TraceAt[], fine: Map<number, Buffer>, coarse: Map<number, Buffer>, flights: Buffer[],
  second?: Omit<SkyExtra, "hexIndex"> & { index: TraceAt[] }): Buffer[] {
  // the slot table comes first, so the read that brings the header brings it too
  const table = Buffer.alloc(flights.length * 8);
  let fo = 0;
  flights.forEach((b, i) => { table.writeUInt32LE(fo, i * 8); table.writeUInt32LE(b.length, i * 8 + 4); fo += b.length; });
  const { buf: hexBuf, fan } = hexTable(index);
  const hexOff = table.length + fo;
  let off = hexOff + hexBuf.length;
  const bodies: Buffer[] = [];
  const section = (deg: number, blocks: Map<number, Buffer>): { sec: SkySection; buf: Buffer } => {
    const keys = Array.from(blocks.keys()).sort((a, b) => a - b);
    const buf = Buffer.alloc(keys.length * SKY_BLOCK_REC);
    const hours = new Array<number>(25).fill(0);
    const at = off;
    off += buf.length;
    keys.forEach((k, i) => {
      const b = blocks.get(k) as Buffer;
      buf.writeUInt32LE(k, i * SKY_BLOCK_REC);
      buf.writeUInt32LE(b.length, i * SKY_BLOCK_REC + 4);
      buf.writeDoubleLE(off, i * SKY_BLOCK_REC + 8);
      off += b.length;
      bodies.push(b);
      hours[(k >>> 16) + 1] = i + 1;
    });
    for (let h = 1; h < 25; h++) hours[h] = Math.max(hours[h], hours[h - 1]);
    return { sec: { deg, off: at, count: keys.length, hours }, buf };
  };
  const f = section(SKY_FINE_DEG, fine), nFine = bodies.length;
  const c = section(SKY_COARSE_DEG, coarse);
  const header: SkyHeader = { v: 1, ...meta, credit: { ...SKY_CREDIT }, flights: { off: 0, slots: flights.length, body: table.length }, hexIndex: { off: hexOff, count: index.length, fan }, fine: f.sec, coarse: c.sec };
  const more = second ? hexTable(second.index) : null;
  if (second && more) header.extra = { tag: second.tag, parts: second.parts, windows: second.windows, hexIndex: { off, count: second.index.length, fan: more.fan } };
  const hj = Buffer.from(JSON.stringify(header), "utf8");
  const len = Buffer.alloc(4);
  len.writeUInt32LE(hj.length);
  return [SKY_MAGIC, len, hj, table, ...flights, hexBuf, f.buf, ...bodies.slice(0, nFine), c.buf, ...bodies.slice(nFine), ...(more ? [more.buf] : [])];
}
