// One tile of trees: a height grid from the laser scan, not a list of leaves. File (gzip): "VTT1" or "VTT2", u16 n, u16
// cells a side, f64 mercator units per metre, n*n i16 ground (0.1 m), then the canopy's height above the ground, south row
// first: VTT1 a byte a cell (0.2 m, 0 = none), VTT2 packed tighter (scripts/city3d/tree_tile.py says how). The page grows
// the soft leaves (Gaussian splats) from it, so a kilometre of forest is about 100 KB. Where a leaf sits inside its 2 m
// cell and its shade of green are made up; where and how tall the trees are is measured.

export interface TreeTile { n: number; cells: number; unitsPerM: number; ground: Int16Array; height: Uint8Array }

export function parseTrees(buf: ArrayBuffer): TreeTile {
  const v = new DataView(buf), kind = buf.byteLength < 16 ? 0 : v.getUint32(0, false);
  if (kind !== 0x56545431 && kind !== 0x56545432) throw new Error("not a tree tile");
  const n = v.getUint16(4, true), cells = v.getUint16(6, true), at = 16 + n * n * 2, cut = () => new Error("tree tile cut short");
  if (n < 2 || cells < 1 || buf.byteLength < at) throw cut();
  const tile = { n, cells, unitsPerM: v.getFloat64(8, true), ground: new Int16Array(buf.slice(16, at)) };
  if (kind === 0x56545431) { if (buf.byteLength !== at + cells * cells) throw cut(); return { ...tile, height: new Uint8Array(buf, at) }; }
  const count = cells * cells, map = 1 + ((count + 7) >> 3), bytes = new Uint8Array(buf, at), step = bytes[0], height = new Uint8Array(count), up = new Uint8Array(count); let p = map;
  if (bytes.length < map || !step) throw cut();
  for (let j = 0, i = 0; j < cells; j++) for (let k = 0; k < cells; k++, i++) {
    if (!((bytes[1 + (i >> 3)] >> (7 - (i & 7))) & 1)) continue;
    const west = k ? up[i - 1] : 0, south = j ? up[i - cells] : 0, d = bytes[p++];
    up[i] = (west && south ? (west + south) >> 1 : west || south || 6) + (d & 1 ? -((d + 1) >> 1) : d >> 1); height[i] = up[i] * step * 5;
  }
  if (p !== bytes.length) throw cut();
  return { ...tile, height };
}

/** the same leaf every time: a small integer hash, 0..1 */
export function rnd(i: number, k: number): number {
  let h = Math.imul(i + 1, 374761393) + Math.imul(k + 1, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 2 ** 32;
}
/** smooth 0..1 noise over cells, so neighbouring trees share a shade and crowns read as crowns */
function drift(x: number, y: number, size: number, k: number): number {
  const gx = x / size, gy = y / size, ix = Math.floor(gx), iy = Math.floor(gy), fx = gx - ix, fy = gy - iy, at = (a: number, b: number) => rnd(a * 7919 + b, k);
  return (at(ix, iy) * (1 - fx) + at(ix + 1, iy) * fx) * (1 - fy) + (at(ix, iy + 1) * (1 - fx) + at(ix + 1, iy + 1) * fx) * fy;
}

/** An SPZ v2 file (not yet gzipped) of the tile's leaves, standing on the terrain at this exaggeration. */
export function growTrees(t: TreeTile, exag: number): Uint8Array {
  const { n, cells, ground, height } = t, edge = 1 / 2 ** 15 / t.unitsPerM, c = edge / cells, half = edge / 2;
  let count = 0;
  for (let i = 0; i < height.length; i++) if (height[i]) count += height[i] > 25 ? 2 : 1;
  const out = new Uint8Array(16 + count * 19), v = new DataView(out.buffer), one = 8;
  v.setUint32(0, 0x5053474e, true); v.setUint32(4, 2, true); v.setUint32(8, count, true); out[13] = 3;
  const P = 16, A = P + count * 9, C = A + count, S = C + count * 3, R = S + count * 3;
  const i24 = (p: number, x: number) => { const k = Math.round(x * one); out[p] = k & 255; out[p + 1] = (k >> 8) & 255; out[p + 2] = (k >> 16) & 255; };
  const size = (m: number) => Math.round((Math.log(m) + 10) * 16), wide = size(c * 0.5), tall = size(c * 0.46), col = (x: number) => Math.min(255, Math.max(0, Math.round((((x / 255 - 0.5) / 0.28209479) * 0.15 + 0.5) * 255)));
  let o = 0;
  const leaf = (x: number, y: number, z: number, r: number, g: number, b: number) => {
    i24(P + o * 9, x); i24(P + o * 9 + 3, y); i24(P + o * 9 + 6, z); out[A + o] = 240;
    out[C + o * 3] = col(r); out[C + o * 3 + 1] = col(g); out[C + o * 3 + 2] = col(b);
    out[S + o * 3] = wide; out[S + o * 3 + 1] = wide; out[S + o * 3 + 2] = tall; out[R + o * 3] = out[R + o * 3 + 1] = out[R + o * 3 + 2] = 128; o++;
  };
  for (let j = 0, i = 0; j < cells; j++) for (let k = 0; k < cells; k++, i++) {
    const h = height[i] / 5;
    if (!h) continue;
    const x = (k + 0.5) * c, y = (j + 0.5) * c, gx = Math.min(n - 1.001, (x / edge) * (n - 1)), gy = Math.min(n - 1.001, (y / edge) * (n - 1)), ix = gx | 0, iy = gy | 0, fx = gx - ix, fy = gy - iy, q = iy * n + ix;
    const up = ((ground[q] * (1 - fx) + ground[q + 1] * fx) * (1 - fy) + (ground[q + n] * (1 - fx) + ground[q + n + 1] * fx) * fy) * 0.1 * exag;
    const jx = (rnd(i, 1) - 0.5) * c * 0.8, jy = (rnd(i, 2) - 0.5) * c * 0.8, shade = 0.72 + 0.34 * rnd(i, 3) + 0.22 * (drift(k, j, 4, 4) - 0.5), warm = drift(k, j, 9, 5);
    const r = (76 + 34 * warm) * shade, g = (92 + 14 * warm) * shade, b = (58 + 8 * warm) * shade;
    leaf(x - half + jx, y - half + jy, up + h - 0.8, r, g, b);
    if (height[i] > 25) leaf(x - half - jx, y - half - jy, up + h - 2.6 - rnd(i, 6), r * 0.66, g * 0.68, b * 0.7);
  }
  return out;
}

export async function gzip(raw: Uint8Array): Promise<Uint8Array> {
  return new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new CompressionStream("gzip"))).arrayBuffer());
}
