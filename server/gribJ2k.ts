/**
 * One GRIB2 message with JPEG 2000 packing (data template 5.40), as NOAA's Climate Forecast System writes its ocean
 * files: one regular lat/lon field, a bitmap for land, and the sea points as ONE line of a lossless JPEG 2000 picture
 * (one component, one tile, 5/3 wavelet). Only that shape is read; anything else throws, so a field is never guessed at.
 *
 * Written here because neither sharp's prebuilt library nor a browser opens JPEG 2000, and one line of pixels needs a
 * small part of the standard (ITU-T T.800): no vertical neighbours, so no run-length mode and 3 of the 9 zero contexts.
 * Checked value by value against ECMWF's eccodes (gribJ2k.test.ts holds a real message and eccodes' answer).
 */

export interface GribGrid { ni: number; nj: number; lat0: number; lon0: number; dLat: number; dLon: number; refTimeMs: number; forecastHours: number; category: number; parameter: number; depthM: number; values: Float32Array }

// ── MQ arithmetic decoder (Annex C): [Qe, next after MPS, next after LPS, switch] ──
const QE = [0x5601,0x3401,0x1801,0x0ac1,0x0521,0x0221,0x5601,0x5401,0x4801,0x3801,0x3001,0x2401,0x1c01,0x1601,0x5601,0x5401,0x5101,0x4801,0x3801,0x3401,0x3001,0x2801,0x2401,0x2201,0x1c01,0x1801,0x1601,0x1401,0x1201,0x1101,0x0ac1,0x09c1,0x08a1,0x0521,0x0441,0x02a1,0x0221,0x0141,0x0111,0x0085,0x0049,0x0025,0x0015,0x0009,0x0005,0x0001,0x5601];
const NMPS = [1,2,3,4,5,38,7,8,9,10,11,12,13,29,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,45,46];
const NLPS = [1,6,9,12,29,33,6,14,14,14,17,18,20,21,14,14,15,16,17,18,19,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,46];
const SWITCH = new Set([0, 6, 14]);

class Mq {
  private c = 0; private a = 0x8000; private ct = 0; private p = 0;
  private readonly st = new Uint8Array(19); private readonly mps = new Uint8Array(19);
  constructor(private readonly d: Uint8Array) {
    this.st[0] = 4; this.st[17] = 3; this.st[18] = 46;
    this.c = this.at(0) << 16;
    this.byteIn();
    this.c = (this.c << 7) >>> 0; this.ct -= 7;
  }
  private at(i: number): number { return i < this.d.length ? this.d[i] : 0xff; }
  private byteIn(): void {
    if (this.at(this.p) === 0xff) {
      const b1 = this.at(this.p + 1);
      if (b1 > 0x8f) { this.c += 0xff00; this.ct = 8; } else { this.p++; this.c += b1 << 9; this.ct = 7; }
    } else { this.p++; this.c += this.at(this.p) << 8; this.ct = 8; }
    this.c >>>= 0;
  }
  bit(cx: number): number {
    const i = this.st[cx], q = QE[i];
    let out = this.mps[cx];
    this.a -= q;
    const lps = (swap: boolean) => { if (swap) { out = 1 - out; if (SWITCH.has(i)) this.mps[cx] ^= 1; this.st[cx] = NLPS[i]; } else this.st[cx] = NMPS[i]; };
    if ((this.c >>> 16) < q) { lps(this.a >= q); this.a = q; } // the lower interval; conditional exchange when it is the bigger one
    else {
      this.c = (this.c - q * 65536) >>> 0;
      if (this.a & 0x8000) return out;
      lps(this.a < q);
    }
    do { if (this.ct === 0) this.byteIn(); this.a <<= 1; this.c = (this.c << 1) >>> 0; this.ct--; } while (!(this.a & 0x8000));
    return out;
  }
}

interface Block { x: number; w: number; included: boolean; zero: number; lblock: number; passes: number; parts: Uint8Array[] }

/** One code block, one sample high. `side`: the zero context for 1 and 2 significant neighbours in this subband. */
function decodeBlock(b: Block, planes: number, side: readonly [number, number], out: Int32Array, at: number): void {
  if (!b.passes) return;
  const data = new Uint8Array(b.parts.reduce((n, p) => n + p.length, 0));
  let o = 0; for (const p of b.parts) { data.set(p, o); o += p.length; }
  const mq = new Mq(data), w = b.w;
  const mag = new Int32Array(w), neg = new Uint8Array(w), sig = new Uint8Array(w + 2), done = new Uint8Array(w), refined = new Uint8Array(w);
  const near = (i: number) => sig[i] + sig[i + 2]; // sig is shifted by one, so the ends have a quiet neighbour
  const zc = (n: number) => (n === 0 ? 0 : side[n - 1]);
  const sign = (i: number, plane: number) => {
    const h = (sig[i] ? 1 - 2 * neg[i - 1] : 0) + (sig[i + 2] ? 1 - 2 * neg[i + 1] : 0);
    neg[i] = h === 0 ? mq.bit(9) : mq.bit(12) ^ (h < 0 ? 1 : 0);
    sig[i + 1] = 1; mag[i] = 1 << plane;
  };
  let plane = planes - 1 - b.zero;
  for (let pass = 0, kind = 2; pass < b.passes; pass++) {
    if (plane < 0) throw new Error("JPEG 2000: more passes than bit planes");
    for (let i = 0; i < w; i++) {
      if (kind === 0) { if (!sig[i + 1] && near(i)) { done[i] = 1; if (mq.bit(zc(near(i)))) sign(i, plane); } }
      else if (kind === 1) { if (sig[i + 1] && !done[i]) { mag[i] |= mq.bit(refined[i] ? 16 : near(i) ? 15 : 14) << plane; refined[i] = 1; } }
      else if (!sig[i + 1] && !done[i] && mq.bit(zc(near(i)))) sign(i, plane);
    }
    if (kind === 2) { done.fill(0); plane--; }
    kind = (kind + 1) % 3;
  }
  for (let i = 0; i < w; i++) out[at + b.x + i] = neg[i] ? -mag[i] : mag[i];
}

/** Packet-header bits: a byte after 0xFF carries seven. */
class HeadBits {
  private buf = 0; private n = 0;
  constructor(private readonly d: Uint8Array, public p: number) {}
  bit(): number {
    if (this.n === 0) { const prev = this.buf; this.buf = this.d[this.p++]; if (this.buf === undefined) throw new Error("JPEG 2000: packet header ends early"); this.n = prev === 0xff ? 7 : 8; }
    return (this.buf >> --this.n) & 1;
  }
  bits(k: number): number { let v = 0; while (k--) v = v * 2 + this.bit(); return v; }
  end(): number { if (this.buf === 0xff) this.p++; return this.p; }
}

/** Tag tree over a row of `n` leaves (B.10.2). */
class TagTree {
  private readonly lv: Array<{ v: Int32Array; low: Int32Array; known: Uint8Array }> = [];
  constructor(n: number) { for (let k = n; ; k = Math.ceil(k / 2)) { this.lv.push({ v: new Int32Array(k), low: new Int32Array(k), known: new Uint8Array(k) }); if (k <= 1) break; } }
  /** is leaf i's value below t? (reads only what that needs) */
  below(h: HeadBits, i: number, t: number): boolean {
    let low = 0;
    for (let l = this.lv.length - 1; l >= 0; l--) {
      const L = this.lv[l], j = i >> l;
      if (L.low[j] < low) L.low[j] = low;
      while (L.low[j] < t && !L.known[j]) { if (h.bit()) L.known[j] = 1; else L.low[j]++; }
      low = L.low[j];
      if (!L.known[j]) return false;
    }
    return low < t;
  }
  value(h: HeadBits, i: number): number { let t = 1; while (!this.below(h, i, t)) t++; return t - 1; }
}

/** A one-line, one-component, lossless JPEG 2000 codestream -> its samples. */
export function decodeJ2kLine(d: Uint8Array): Int32Array {
  const dv = new DataView(d.buffer, d.byteOffset, d.byteLength), no = (why: string): never => { throw new Error(`JPEG 2000: ${why}`); };
  if (dv.getUint16(0) !== 0xff4f) no("not a codestream");
  let p = 2, W = 0, depth = 0, signed = false, layers = 0, NL = 0, xcb = 0, guard = 0;
  let exps: number[] = [];
  const quant = (q: number, end: number) => { if (d[q] & 0x1f) no("not lossless"); guard = d[q] >> 5; exps = Array.from(d.subarray(q + 1, end), (e) => e >> 3); };
  for (;;) {
    const m = dv.getUint16(p), L = dv.getUint16(p + 2), q = p + 4;
    if (m === 0xff90) break;
    if (m === 0xff51) {
      W = dv.getUint32(q + 2);
      if (dv.getUint32(q + 6) !== 1 || dv.getUint32(q + 10) || dv.getUint32(q + 14)) no("not a single line");
      if (dv.getUint32(q + 18) < W || dv.getUint32(q + 26) || dv.getUint16(q + 34) !== 1 || d[q + 37] !== 1 || d[q + 38] !== 1) no("tiles or components not handled");
      signed = (d[q + 36] & 0x80) !== 0; depth = (d[q + 36] & 0x7f) + 1;
    } else if (m === 0xff52) {
      if (d[q] !== 0 || d[q + 1] !== 0 || d[q + 4] !== 0 || d[q + 8] !== 0 || d[q + 9] !== 1) no("coding style not handled");
      layers = dv.getUint16(q + 2); NL = d[q + 5]; xcb = d[q + 6] + 2;
    } else if (m === 0xff5c) quant(q, q + L - 2);
    else if (m === 0xff5d) quant(q + 1, q + L - 2); // the same for "component 0", the only one
    else if (m === 0xff53 || m === 0xff5e || m === 0xff5f || m === 0xff60 || m === 0xff61) no(`marker ${m.toString(16)} not handled`);
    p += 2 + L;
  }
  // tile parts joined
  const body: number[][] = [];
  while (p + 2 <= d.length && dv.getUint16(p) === 0xff90) {
    const len = dv.getUint32(p + 6), start = p;
    let q = p + 12;
    for (let m = dv.getUint16(q); m !== 0xff93; m = dv.getUint16(q)) { // JasPer repeats the quantization here
      if (m === 0xff5d) quant(q + 5, q + 2 + dv.getUint16(q + 2)); else if (m !== 0xff64) no(`tile marker ${m.toString(16)} not handled`);
      q += 2 + dv.getUint16(q + 2);
    }
    const end = len ? start + len : d.length - 2;
    body.push([q + 2, end]); p = end;
  }
  const t = new Uint8Array(body.reduce((n, [a, b]) => n + b - a, 0));
  let o = 0; for (const [a, b] of body) { t.set(d.subarray(a, b), o); o += b - a; }

  if (!W || W > 1 << 24 || !layers || xcb > 14 || exps.length < 3 * NL + 1) no("header incomplete");

  // resolutions -> precincts -> blocks. One line, so only the LL and HL (across) subbands hold anything.
  const PP = 15;
  const res = Array.from({ length: NL + 1 }, (_, r) => {
    const nb = r ? NL - r + 1 : NL, half = r ? 2 ** (nb - 1) : 0, width = Math.max(0, Math.ceil((W - half) / 2 ** nb));
    const resW = Math.ceil(W / 2 ** (NL - r)), pw = 2 ** (r ? PP - 1 : PP), cw = 2 ** Math.min(xcb, r ? PP - 1 : PP);
    const precincts = Array.from({ length: Math.ceil(resW / 2 ** PP) }, (_u, k) => {
      const x0 = k * pw, x1 = Math.min(width, x0 + pw), blocks: Block[] = [];
      for (let x = x0; x < x1; x += cw) blocks.push({ x, w: Math.min(cw, x1 - x), included: false, zero: 0, lblock: 3, passes: 0, parts: [] });
      return { blocks, incl: new TagTree(Math.max(1, blocks.length)), zeros: new TagTree(Math.max(1, blocks.length)) };
    });
    return { width, precincts, planes: guard + exps[r ? 3 * (r - 1) + 1 : 0] - 1, coef: new Int32Array(width) };
  });

  // packets, layer by layer, resolution by resolution (LRCP)
  let at = 0;
  for (let l = 0; l < layers; l++) for (const r of res) for (const pc of r.precincts) {
    const h = new HeadBits(t, at), take: Array<[Block, number]> = [];
    if (h.bit()) pc.blocks.forEach((b, i) => {
      if (b.included ? !h.bit() : !pc.incl.below(h, i, l + 1)) return;
      if (!b.included) { b.included = true; b.zero = pc.zeros.value(h, i); }
      let n = 1;
      if (h.bit()) { n = 2; if (h.bit()) { const a = h.bits(2); n = 3 + a; if (a === 3) { const c = h.bits(5); n = 6 + c; if (c === 31) n = 37 + h.bits(7); } } }
      while (h.bit()) b.lblock++;
      take.push([b, h.bits(b.lblock + Math.floor(Math.log2(n)))]);
      b.passes += n;
    });
    at = h.end();
    for (const [b, len] of take) { if (at + len > t.length) no("data ends early"); b.parts.push(t.subarray(at, at + len)); at += len; }
  }
  res.forEach((r, i) => { for (const pc of r.precincts) for (const b of pc.blocks) decodeBlock(b, r.planes, i ? [3, 4] : [5, 8], r.coef, 0); });

  // inverse 5/3 wavelet, level by level
  let low = res[0].coef;
  for (let r = 1; r <= NL; r++) {
    const hi = res[r].coef, n = low.length + hi.length, x = new Int32Array(n);
    if (n === 1) { x[0] = low[0]; low = x; continue; }
    const H = (k: number) => hi[k < 0 ? 0 : k >= hi.length ? hi.length - 1 : k]; // mirrored ends
    for (let k = 0; k < low.length; k++) x[2 * k] = low[k] - ((H(k - 1) + H(k) + 2) >> 2);
    for (let k = 0; k < hi.length; k++) x[2 * k + 1] = hi[k] + ((x[2 * k] + (2 * k + 2 < n ? x[2 * k + 2] : x[2 * k])) >> 1);
    low = x;
  }
  if (!signed) { const dc = 2 ** (depth - 1); for (let i = 0; i < low.length; i++) low[i] += dc; }
  return low;
}

const signMag = (v: number, bits: number): number => (v >= 2 ** (bits - 1) ? 2 ** (bits - 1) - v : v);

export function decodeGribJ2k(m: Uint8Array): GribGrid {
  const dv = new DataView(m.buffer, m.byteOffset, m.byteLength);
  const no = (why: string): never => { throw new Error(`GRIB2: ${why}`); };
  if (dv.getUint32(0) !== 0x47524942 || m[7] !== 2 || dv.getUint32(12) !== m.length) no("not one whole message");
  const s: Record<number, number> = {};
  let p = 16;
  while (p + 4 <= m.length && dv.getUint32(p) !== 0x37373737) { const n = m[p + 4]; if (s[n]) no("more than one field"); s[n] = p; const L = dv.getUint32(p); if (L < 5) no("broken section"); p += L; }
  for (const n of [1, 3, 4, 5, 6, 7]) if (!s[n]) no(`section ${n} missing`);
  const g = s[3], ni = dv.getUint32(g + 30), nj = dv.getUint32(g + 34), scan = m[g + 71];
  if (dv.getUint16(g + 12) !== 0) no("grid is not regular lat/lon");
  if (scan !== 0) no(`scan order ${scan} not handled`);
  if (dv.getUint32(s[5] + 5) < 1 || dv.getUint16(s[5] + 9) !== 40) no("packing is not JPEG 2000");
  const R = dv.getFloat32(s[5] + 11), E = signMag(dv.getUint16(s[5] + 15), 16), D = signMag(dv.getUint16(s[5] + 17), 16);
  const mapKind = m[s[6] + 5];
  if (mapKind !== 0 && mapKind !== 255) no("bitmap kind not handled");
  const raw = decodeJ2kLine(m.subarray(s[7] + 5, s[7] + dv.getUint32(s[7])));
  const values = new Float32Array(ni * nj).fill(NaN), scale = 2 ** E, div = 10 ** D;
  let k = 0;
  for (let i = 0; i < ni * nj; i++) if (mapKind === 255 || (m[s[6] + 6 + (i >> 3)] >> (7 - (i & 7))) & 1) { if (k >= raw.length) no("fewer values than points"); values[i] = (R + raw[k++] * scale) / div; }
  if (k !== raw.length) no("more values than points");
  const one = s[1], pd = s[4], y = dv.getUint16(one + 12);
  return {
    ni, nj, values, lat0: signMag(dv.getUint32(g + 46), 32) / 1e6, lon0: signMag(dv.getUint32(g + 50), 32) / 1e6,
    dLat: dv.getUint32(g + 67) / 1e6, dLon: dv.getUint32(g + 63) / 1e6,
    refTimeMs: Date.UTC(y, m[one + 14] - 1, m[one + 15], m[one + 16], m[one + 17], m[one + 18]),
    category: m[pd + 9], parameter: m[pd + 10], forecastHours: m[pd + 17] === 1 ? dv.getUint32(pd + 18) : NaN,
    depthM: m[pd + 22] === 160 ? dv.getUint32(pd + 24) / 10 ** signMag(m[pd + 23], 8) : NaN,
  };
}
