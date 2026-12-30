// noise - the billows: a small repeating block of soft lumps, the same every
// time. It only shifts cloud about inside one dot of the data. Pure.

const NOISE = 48;
export const NOISE_SIZE = NOISE;

const rng = (seed: number): (() => number) => { let a = seed | 0; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32; }; };

/** one point in each of cells³ boxes, distance to the nearest: 1 in the heart of a lump, 0 between lumps */
function lumps(cells: number, seed: number, out: Float32Array, amp: number): void {
  const r = rng(seed), p = new Float32Array(cells ** 3 * 3).map(() => r()), n = NOISE, s = cells / n;
  for (let z = 0, o = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, o++) {
    const px = (x + 0.5) * s, py = (y + 0.5) * s, pz = (z + 0.5) * s, cx = Math.floor(px), cy = Math.floor(py), cz = Math.floor(pz);
    let best = 9;
    for (let k = -1; k <= 1; k++) for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const q = ((((cz + k + cells) % cells) * cells + ((cy + j + cells) % cells)) * cells + ((cx + i + cells) % cells)) * 3;
      const dx = cx + i + p[q] - px, dy = cy + j + p[q + 1] - py, dz = cz + k + p[q + 2] - pz, d = dx * dx + dy * dy + dz * dz;
      if (d < best) best = d;
    }
    out[o] += amp * Math.max(0, 1 - Math.sqrt(best));
  }
}
/** soft random hills */
function hills(cells: number, seed: number, out: Float32Array, amp: number): void {
  const r = rng(seed), g = new Float32Array(cells ** 3).map(() => r()), n = NOISE, lo = new Uint8Array(n), hi = new Uint8Array(n), f = new Float32Array(n);
  for (let i = 0; i < n; i++) { const x = (i * cells) / n, k = Math.floor(x), t = x - k; lo[i] = k; hi[i] = (k + 1) % cells; f[i] = t * t * (3 - 2 * t); }
  for (let z = 0, o = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, o++) {
    const row = (a: number, b: number): number => { const q = (a * cells + b) * cells; return g[q + lo[x]] + (g[q + hi[x]] - g[q + lo[x]]) * f[x]; };
    const near = row(lo[z], lo[y]) + (row(lo[z], hi[y]) - row(lo[z], lo[y])) * f[y], far = row(hi[z], lo[y]) + (row(hi[z], hi[y]) - row(hi[z], lo[y])) * f[y];
    out[o] += amp * (near + (far - near) * f[z]);
  }
}
/** spread to 0..255 around a middle of a half: what the shader counts on */
function level(v: Float32Array): Uint8Array {
  let m = 0, q = 0;
  for (const x of v) m += x; m /= v.length;
  for (const x of v) q += (x - m) ** 2;
  const k = 0.19 / Math.sqrt(q / v.length);
  return Uint8Array.from(v, (x) => Math.min(255, Math.max(0, Math.round((0.5 + (x - m) * k) * 255))));
}

/** four in one: cauliflower lumps, soft hills, fine lumps, other hills */
export function noiseTexels(): Uint8Array {
  const c = [0, 1, 2, 3].map(() => new Float32Array(NOISE ** 3));
  lumps(4, 11, c[0], 0.62); lumps(8, 12, c[0], 0.26); hills(3, 13, c[0], 0.5); lumps(16, 14, c[0], 0.12);
  hills(4, 21, c[1], 0.55); hills(8, 22, c[1], 0.28); hills(16, 23, c[1], 0.14);
  lumps(8, 31, c[2], 0.6); lumps(16, 32, c[2], 0.3);
  hills(3, 41, c[3], 0.6); hills(6, 42, c[3], 0.3); hills(12, 43, c[3], 0.15);
  const l = c.map(level), out = new Uint8Array(NOISE ** 3 * 4);
  for (let i = 0; i < NOISE ** 3; i++) for (let k = 0; k < 4; k++) out[i * 4 + k] = l[k][i];
  return out;
}
