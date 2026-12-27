// moonRelief — the Moon's elevation, turned into what the graphics chip wants. Pure: runs in moonReliefWorker.ts, or
// on the page where workers are missing, or in a test.
//
// Two kinds of grid. The global one (space/moon/height_2k.webp, 5.3 km a pixel) is always there. Around the landing
// sites and the best known craters a square of 11.25 degrees comes at 333 m a pixel (space/moon/relief/<x>_<y>.webp,
// scripts/moon_bake.py): sixteen times finer, 0.4 to 0.75 MB each, loaded only when the camera is near.

export const RELIEF = {
  /** a patch starts on this grid (5.625 degrees, the Trek level 5 tiles), so a drawn tile is inside it or outside. */
  LEVEL: 5,
  CELL_DEG: 5.625,
  SPAN_DEG: 11.25,
  PX: 1024,
  STEP_M: 1,
  BASE_M: -9200,
} as const;

/** Every patch in public/space/moon/relief, as its level 5 tile (west, north corner). */
export const RELIEF_PATCHES: readonly (readonly [number, number, string])[] = [
  [32, 10, "Apollo 15, Hadley Rille and the Apennines"], [36, 11, "Apollo 17, Taurus-Littrow"], [35, 15, "Apollo 11"],
  [34, 17, "Apollo 16, Descartes"], [27, 16, "Apollo 12 and 14"], [29, 23, "Tycho"], [27, 13, "Copernicus"],
  [22, 11, "Aristarchus"], [63, 23, "Chang'e 4, Von Karman"], [35, 17, "SLIM, Theophilus"], [23, 8, "Chang'e 5, Gruithuisen domes"],
  [26, 7, "Chang'e 3, Sinus Iridum"], [32, 6, "the Alps and Vallis Alpes"], [28, 25, "Clavius"], [14, 19, "Mare Orientale"],
  [54, 19, "Tsiolkovskiy"], [42, 12, "Blue Ghost, Mare Crisium"], [37, 27, "Chandrayaan-3"], [4, 22, "Chang'e 6, Apollo basin"],
  [31, 17, "Ptolemaeus and Alphonsus"], [21, 14, "Reiner Gamma"], [42, 19, "Petavius"], [22, 13, "Marius Hills"],
];

export interface ReliefSpec { w: number; h: number; stepM: number; baseM: number; radiusM: number; slopeFrom?: { latTop: number; spanDeg: number } }
export interface ReliefLevel { w: number; h: number; d: Uint16Array }
export interface ReliefData {
  /** metres above the 1737.4 km sphere. */
  grid: Int16Array;
  /** the same in Moon radii, half floats, every smaller level averaged (WebGL2 may refuse to do that for half floats,
   *  and an incomplete texture reads as a perfectly flat Moon with no error anyone would see). */
  levels: ReliefLevel[];
  /** two bytes a pixel, dh/dEast and dh/dSouth, encoded as slope_4k.webp is. */
  slope: Uint8Array | null;
}

/** number to IEEE half: enough for |v| < 1, which is all this module stores. */
export function toHalf(v: number): number {
  const s = v < 0 ? 0x8000 : 0;
  let a = Math.abs(v);
  if (a < 2 ** -24) return s;
  if (a >= 65504) return s | 0x7bff;
  let e = Math.floor(Math.log2(a));
  if (e < -14) return s | Math.round(a * 2 ** 24);        // subnormal
  let m = Math.round((a / 2 ** e - 1) * 1024);
  if (m === 1024) { m = 0; e++; }
  return s | ((e + 15) << 10) | m;
}

const slopeByte = (g: number): number => Math.round(127.5 + 127.5 * Math.sign(g) * Math.sqrt(Math.min(Math.abs(g), 1)));

/** `px` = RGBA bytes; metres = (R * 256 + G) * stepM + baseM. */
export function reliefFromPixels(px: Uint8ClampedArray | Uint8Array, spec: ReliefSpec): ReliefData {
  const { w, h, stepM, baseM, radiusM } = spec;
  const n = w * h;
  const grid = new Int16Array(n);
  let cur = new Float32Array(n);
  for (let i = 0; i < n; i++) cur[i] = grid[i] = (px[i * 4] * 256 + px[i * 4 + 1]) * stepM + baseM;

  let slope: Uint8Array | null = null;
  if (spec.slopeFrom) {
    slope = new Uint8Array(n * 2);
    const { latTop, spanDeg } = spec.slopeFrom;
    const dS = ((spanDeg / h) * Math.PI) / 180 * radiusM;
    for (let y = 0; y < h; y++) {
      const dE = dS * Math.max(0.02, Math.cos(((latTop - ((y + 0.5) * spanDeg) / h) * Math.PI) / 180));
      const up = y > 0 ? -w : 0, down = y < h - 1 ? w : 0, spanY = (down - up) / w;
      for (let x = 0; x < w; x++) {
        const i = y * w + x, l = x > 0 ? -1 : 0, r = x < w - 1 ? 1 : 0;
        slope[i * 2] = slopeByte((grid[i + r] - grid[i + l]) / ((r - l) * dE));
        slope[i * 2 + 1] = slopeByte((grid[i + down] - grid[i + up]) / (spanY * dS));
      }
    }
  }

  // a half float is slow to make one by one, and heights are whole metres: make each once
  const halves = new Map<number, number>();
  const pack = (a: Float32Array): Uint16Array => {
    const d = new Uint16Array(a.length);
    for (let i = 0; i < a.length; i++) {
      const m = Math.round(a[i]);
      let v = halves.get(m);
      if (v === undefined) halves.set(m, (v = toHalf(m / radiusM)));
      d[i] = v;
    }
    return d;
  };
  const levels: ReliefLevel[] = [{ w, h, d: pack(cur) }];
  for (let lw = w, lh = h; lw > 1 || lh > 1;) {
    const nw = Math.max(1, lw >> 1), nh = Math.max(1, lh >> 1), next = new Float32Array(nw * nh);
    const sx = lw > 1 ? 1 : 0, sy = lh > 1 ? lw : 0;
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
      const i = (lh > 1 ? y * 2 : y) * lw + (lw > 1 ? x * 2 : x);
      next[y * nw + x] = (cur[i] + cur[i + sx] + cur[i + sy] + cur[i + sx + sy]) / 4;
    }
    cur = next; lw = nw; lh = nh;
    levels.push({ w: lw, h: lh, d: pack(cur) });
  }
  return { grid, levels, slope };
}

// ── patches ─────────────────────────────────────────────────────────────────

export interface ReliefPatch {
  id: string;
  /** degrees, -180..180 at the west edge; a patch may run past 180. */
  lonMin: number; latMax: number;
  /** map coordinates (0..1 around the Moon, 0..1 north to south) to the patch's own: uv * s + (ox, oy). */
  sx: number; sy: number; ox: number; oy: number;
}

export const RELIEF_LIST: readonly ReliefPatch[] = RELIEF_PATCHES.map(([x, y]) => {
  const lonMin = -180 + x * RELIEF.CELL_DEG, latMax = 90 - y * RELIEF.CELL_DEG;
  const sx = 360 / RELIEF.SPAN_DEG, sy = 180 / RELIEF.SPAN_DEG;
  return { id: `${x}_${y}`, lonMin, latMax, sx, sy, ox: (-(lonMin + 180) / 360) * sx, oy: (-(90 - latMax) / 180) * sy };
});

/** Is this point inside the patch, and where (0..1, x east, y south)? */
export function inReliefPatch(p: ReliefPatch, lonDeg: number, latDeg: number): { x: number; y: number } | null {
  const x = ((((lonDeg - p.lonMin) % 360) + 360) % 360) / RELIEF.SPAN_DEG, y = (p.latMax - latDeg) / RELIEF.SPAN_DEG;
  return x < 1 && y >= 0 && y < 1 ? { x, y } : null;
}

/** Does a tile lie wholly inside the patch? Tiles coarser than the patch grid never do. */
export function tileInRelief(p: ReliefPatch, t: { level: number; x: number; y: number }): boolean {
  if (t.level < RELIEF.LEVEL) return false;
  const d = 180 / 2 ** t.level;
  return inReliefPatch(p, -180 + (t.x + 0.5) * d, 90 - (t.y + 0.5) * d) !== null;
}

/** The patches worth having for a camera over (lon, lat): nearest first, none from far out. */
export function wantedRelief(lonDeg: number, latDeg: number, altKm: number, max: number): ReliefPatch[] {
  if (altKm > 1200) return [];
  const D = Math.PI / 180, R = 1737.4;
  const reach = Math.acos(R / (R + Math.max(0, altKm))) / D + 3;      // the horizon, and a little for the peaks beyond it
  const out: { p: ReliefPatch; d: number }[] = [];
  for (const p of RELIEF_LIST) {
    const la = p.latMax - RELIEF.SPAN_DEG / 2, lo = p.lonMin + RELIEF.SPAN_DEG / 2;
    const c = Math.sin(la * D) * Math.sin(latDeg * D) + Math.cos(la * D) * Math.cos(latDeg * D) * Math.cos((lo - lonDeg) * D);
    const d = Math.acos(Math.max(-1, Math.min(1, c))) / D;
    if (d < Math.min(reach, 28) + RELIEF.SPAN_DEG * 0.6) out.push({ p, d });
  }
  return out.sort((a, b) => a.d - b.d).slice(0, max).map((o) => o.p);
}

/** Bilinear height in a patch, metres; edges clamp. */
export function samplePatchM(grid: Int16Array, x: number, y: number, n: number = RELIEF.PX): number {
  const fx = Math.max(0, Math.min(n - 1, x * n - 0.5)), fy = Math.max(0, Math.min(n - 1, y * n - 0.5));
  const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(n - 1, x0 + 1), y1 = Math.min(n - 1, y0 + 1), a = fx - x0, b = fy - y0;
  return (grid[y0 * n + x0] * (1 - a) + grid[y0 * n + x1] * a) * (1 - b) + (grid[y1 * n + x0] * (1 - a) + grid[y1 * n + x1] * a) * b;
}
