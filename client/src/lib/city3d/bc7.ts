// PICTURES KEPT SMALL IN GRAPHICS MEMORY. A graphics card can draw straight from pictures packed in 4 x 4 blocks (BC7, a
// quarter of the size): the same memory then holds a photo twice as wide and twice as high. This packs one, in the one BC7
// mode that fits photos of buildings well (mode 6: every block a line between two colours, sixteen steps along it).

/** Packs w x h pixels (rgba, both sizes multiples of 4) into `out` from `at`: 16 bytes a block, rows from the top. Alpha is left out: photos are solid. */
export function packBc7(px: Uint8Array | Uint8ClampedArray, w: number, h: number, out: Uint8Array, at = 0): void {
  if (w % 4 || h % 4) throw new Error(`${w} x ${h} does not fall into blocks of 4`);
  const R = new Float64Array(16), G = new Float64Array(16), B = new Float64Array(16), step = new Uint8Array(16);
  for (let by = 0; by < h; by += 4) for (let bx = 0; bx < w; bx += 4, at += 16) {
    let mr = 0, mg = 0, mb = 0;
    for (let i = 0; i < 16; i++) { const p = ((by + (i >> 2)) * w + bx + (i & 3)) * 4; mr += R[i] = px[p]; mg += G[i] = px[p + 1]; mb += B[i] = px[p + 2]; }
    mr /= 16; mg /= 16; mb /= 16;
    let rr = 0, gg = 0, bb = 0, rg = 0, rb = 0, gb = 0;
    for (let i = 0; i < 16; i++) { const r = R[i] - mr, g = G[i] - mg, b = B[i] - mb; rr += r * r; gg += g * g; bb += b * b; rg += r * g; rb += r * b; gb += g * b; }
    // the way the block's colours spread most, found by turning a first guess a few times
    let x = rr >= gg && rr >= bb ? rr : gg >= bb ? rg : rb, y = rr >= gg && rr >= bb ? rg : gg >= bb ? gg : gb, z = rr >= gg && rr >= bb ? rb : gg >= bb ? gb : bb;
    for (let t = 0; t < 3; t++) { const a = rr * x + rg * y + rb * z, b = rg * x + gg * y + gb * z, c = rb * x + gb * y + bb * z, m = Math.max(Math.abs(a), Math.abs(b), Math.abs(c), 1e-6); x = a / m; y = b / m; z = c / m; }
    const len = Math.sqrt(x * x + y * y + z * z); if (len > 1e-6) { x /= len; y /= len; z /= len; } else x = y = z = 0;
    let lo = 0, hi = 0;
    for (let i = 0; i < 16; i++) { const d = (R[i] - mr) * x + (G[i] - mg) * y + (B[i] - mb) * z; if (d < lo) lo = d; if (d > hi) hi = d; }
    // the ends: seven bits a colour and one last bit all three share
    let r0 = clamp(mr + lo * x), g0 = clamp(mg + lo * y), b0 = clamp(mb + lo * z), r1 = clamp(mr + hi * x), g1 = clamp(mg + hi * y), b1 = clamp(mb + hi * z);
    let p0 = (r0 & 1) + (g0 & 1) + (b0 & 1) > 1 ? 1 : 0, p1 = (r1 & 1) + (g1 & 1) + (b1 & 1) > 1 ? 1 : 0;
    r0 = near(r0, p0); g0 = near(g0, p0); b0 = near(b0, p0); r1 = near(r1, p1); g1 = near(g1, p1); b1 = near(b1, p1);
    const dr = r1 * 2 + p1 - r0 * 2 - p0, dg = g1 * 2 + p1 - g0 * 2 - p0, db = b1 * 2 + p1 - b0 * 2 - p0, dd = dr * dr + dg * dg + db * db, k = dd ? 15 / dd : 0, er = r0 * 2 + p0, eg = g0 * 2 + p0, eb = b0 * 2 + p0;
    for (let i = 0; i < 16; i++) { const s = Math.round(((R[i] - er) * dr + (G[i] - eg) * dg + (B[i] - eb) * db) * k); step[i] = s < 0 ? 0 : s > 15 ? 15 : s; }
    if (step[0] > 7) { // the first dot's step is written with three bits: turn the line round
      let t = r0; r0 = r1; r1 = t; t = g0; g0 = g1; g1 = t; t = b0; b0 = b1; b1 = t; t = p0; p0 = p1; p1 = t; for (let i = 0; i < 16; i++) step[i] = 15 - step[i];
    }
    // 7 bits mode, 14 red, 14 green, 14 blue, 14 alpha (all ones), 2 last bits, 3 + 15 x 4 steps; lowest bit first
    const a = (0x40 | (r0 << 7) | (r1 << 14) | (g0 << 21) | (g1 << 28)) >>> 0, b = ((g1 >>> 4) | (b0 << 3) | (b1 << 10) | (127 << 17) | (127 << 24) | (p0 << 31)) >>> 0;
    out[at] = a; out[at + 1] = a >>> 8; out[at + 2] = a >>> 16; out[at + 3] = a >>> 24; out[at + 4] = b; out[at + 5] = b >>> 8; out[at + 6] = b >>> 16; out[at + 7] = b >>> 24;
    out[at + 8] = p1 | (step[0] << 1) | (step[1] << 4); for (let i = 1; i < 8; i++) out[at + 8 + i] = step[i * 2] | (step[i * 2 + 1] << 4);
  }
}
const clamp = (v: number) => (v < 0 ? 0 : v > 255 ? 255 : Math.round(v));
const near = (v: number, last: number) => { const q = Math.round((v - last) / 2); return q < 0 ? 0 : q > 127 ? 127 : q; };

/** sizes of a picture and its smaller copies, each half the last, for as long as they fall into blocks */
export function copies(px: number): number[] { const out: number[] = []; for (let s = px; s >= 4 && s % 4 === 0; s /= 2) out.push(s); return out; }
/** bytes of such a stack */
export function packedBytes(px: number): number { return copies(px).reduce((a, s) => a + s * s, 0); }
