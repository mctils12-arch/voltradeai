// One tile of buildings as solid shapes. File (gzip): "VTB2", u16 n, u16 0, f64 mercator units per metre, u32 parts,
// u32 rings, u32 points, n*n i16 ground (0.1 m), then per part z0, z1, ridge, ground (i16, 0.1 m; z above that ground; a ridge above
// z1 means a pitched roof over a four-cornered outline, along its first side), ten
// bytes (wall r g b, glass share, glass r g b, style, seed, rings), ring lengths (u16), all x then all y (i16, 1/32 m
// from the tile's middle; x east, y north). Outer rings run counter-clockwise, holes clockwise.
import earcut from "earcut";

export const STYLE_ROOF = 128;   // vertex belongs to a roof
export const STYLE_PLAIN = 4;    // newer than the roof photo
export interface MeshTile {
  unitsPerM: number; parts: number; position: Float32Array; ground: Float32Array; normal: Int8Array; uv: Float32Array;
  wall: Uint8Array; glass: Uint8Array; index: Uint32Array; radius: number; top: number;
}
const BAY = [3.1, 3.6, 3.0, 6], FLOOR = [3.5, 3.4, 3.9, 6]; // by style: house or old, plain block, modern, big shed without windows

export function buildMesh(buf: ArrayBuffer): MeshTile {
  const v = new DataView(buf);
  if (buf.byteLength < 28 || v.getUint32(0, false) !== 0x56544232) throw new Error("not a building tile");
  const n = v.getUint16(4, true), unitsPerM = v.getFloat64(8, true), parts = v.getUint32(16, true), rings = v.getUint32(20, true), pts = v.getUint32(24, true);
  let at = 28 + n * n * 2;
  if (buf.byteLength !== at + parts * 18 + rings * 2 + pts * 4) throw new Error("building tile cut short");
  const i16 = (k: number) => { const a = new Int16Array(buf.slice(at, at + k * 2)); at += k * 2; return a; };
  const z0 = i16(parts), z1 = i16(parts), zr = i16(parts), gr = i16(parts), u8 = new Uint8Array(buf, at, parts * 10); at += parts * 10;
  const len = new Uint16Array(buf.slice(at, at + rings * 2)); at += rings * 2;
  const X = i16(pts), Y = i16(pts);
  const B = (p: number, k: number) => u8[k * parts + p];
  const V = pts * 5 + parts * 14, position = new Float32Array(V * 3), ground = new Float32Array(V), normal = new Int8Array(V * 4), uv = new Float32Array(V * 2), wall = new Uint8Array(V * 4), glass = new Uint8Array(V * 4);
  const index: number[] = []; let o = 0, ring = 0, pt = 0, radius = 0, top = 0;
  const half = 0.5 / 2 ** 15 / unitsPerM;
  const put = (p: number, x: number, y: number, z: number, nx: number, ny: number, nz: number, s: number, t: number, style: number) => {
    position[o * 3] = x; position[o * 3 + 1] = y; position[o * 3 + 2] = z; ground[o] = gr[p] / 10;
    normal[o * 4] = nx * 127; normal[o * 4 + 1] = ny * 127; normal[o * 4 + 2] = nz * 127; normal[o * 4 + 3] = B(p, 8) >> 1;
    uv[o * 2] = s; uv[o * 2 + 1] = t;
    for (let k = 0; k < 4; k++) wall[o * 4 + k] = B(p, k);
    for (let k = 0; k < 3; k++) glass[o * 4 + k] = B(p, 4 + k);
    glass[o * 4 + 3] = style;
    return o++;
  };
  for (let p = 0; p < parts; p++) {
    const lo = z0[p] / 10, hi = z1[p] / 10, style = B(p, 7), era = style & 3, nr = B(p, 9), flat: number[] = [], holes: number[] = [], first = o;
    top = Math.max(top, hi + gr[p] / 10);
    const roofAt = pt, pitched = zr[p] > z1[p] && nr === 1 && len[ring] === 4;
    for (let r = 0; r < nr; r++) {
      const m = len[ring + r];
      if (r) holes.push(flat.length / 2);
      for (let i = 0; i < m; i++) {
        const x = X[pt + i] / 32, y = Y[pt + i] / 32; flat.push(x, y); radius = Math.max(radius, Math.abs(x), Math.abs(y));
        put(p, x, y, hi, 0, 0, 1, (x + half) / (2 * half), (y + half) / (2 * half), style | STYLE_ROOF);
      }
      pt += m;
    }
    if (pitched) {
      // two slopes and two gable ends; the four flat corners just written become the eaves
      const rz = zr[p] / 10, P = [0, 1, 2, 3].map((i) => [flat[i * 2], flat[i * 2 + 1]]), a = [(P[0][0] + P[3][0]) / 2, (P[0][1] + P[3][1]) / 2], b = [(P[1][0] + P[2][0]) / 2, (P[1][1] + P[2][1]) / 2];
      const uvx = (q: number[]) => [(q[0] + half) / (2 * half), (q[1] + half) / (2 * half)];
      o = first;
      for (const [s, e, r0, r1] of [[P[0], P[1], b, a], [P[2], P[3], a, b]]) {
        const dx = e[0] - s[0], dy = e[1] - s[1], L = Math.hypot(dx, dy) || 1, wx = r0[0] - e[0], wy = r0[1] - e[1], w = Math.hypot(wx, wy) || 1, rise = rz - hi, k = Math.hypot(w, rise), nx = (dy / L) * (rise / k), ny = (-dx / L) * (rise / k), nz = w / k, c = o;
        put(p, s[0], s[1], hi, nx, ny, nz, ...(uvx(s) as [number, number]), style | STYLE_ROOF); put(p, e[0], e[1], hi, nx, ny, nz, ...(uvx(e) as [number, number]), style | STYLE_ROOF);
        put(p, r0[0], r0[1], rz, nx, ny, nz, ...(uvx(r0) as [number, number]), style | STYLE_ROOF); put(p, r1[0], r1[1], rz, nx, ny, nz, ...(uvx(r1) as [number, number]), style | STYLE_ROOF);
        index.push(c, c + 1, c + 2, c, c + 2, c + 3);
      }
      for (const [s, e, r] of [[P[1], P[2], b], [P[3], P[0], a]]) {
        const dx = e[0] - s[0], dy = e[1] - s[1], L = Math.hypot(dx, dy) || 1, c = o;
        put(p, s[0], s[1], hi, dy / L, -dx / L, 0, -1, hi, style); put(p, e[0], e[1], hi, dy / L, -dx / L, 0, -1, hi, style); put(p, r[0], r[1], rz, dy / L, -dx / L, 0, -1, rz, style);
        index.push(c, c + 1, c + 2);
      }
    } else for (const i of earcut(flat, holes)) index.push(first + i);
    let q = roofAt;
    for (let r = 0; r < nr; r++) {
      const m = len[ring + r];
      for (let i = 0; i < m; i++) {
        const a = q + i, b = q + ((i + 1) % m), ax = X[a] / 32, ay = Y[a] / 32, bx = X[b] / 32, by = Y[b] / 32, L = Math.hypot(bx - ax, by - ay);
        if (L < 0.05) continue;
        const nx = (by - ay) / L, ny = -(bx - ax) / L, bays = L < 1.6 || era === 3 ? 0 : Math.max(1, Math.round(L / BAY[era])), f = FLOOR[era];
        // window rows are counted from the ground (lo is 3 m or so below it) so floors line up around a building
        const v0 = (lo + 3) / f - 3 / f, v1 = hi / f, u0 = bays ? 0 : -1, u1 = bays || -1;
        const i0 = put(p, ax, ay, lo, nx, ny, 0, u0, v0, style); put(p, bx, by, lo, nx, ny, 0, u1, v0, style); put(p, bx, by, hi, nx, ny, 0, u1, v1, style); put(p, ax, ay, hi, nx, ny, 0, u0, v1, style);
        index.push(i0, i0 + 1, i0 + 2, i0, i0 + 2, i0 + 3);
      }
      q += m;
    }
    ring += nr;
  }
  return { unitsPerM, parts, position: position.slice(0, o * 3), ground: ground.slice(0, o), normal: normal.slice(0, o * 4), uv: uv.slice(0, o * 2), wall: wall.slice(0, o * 4), glass: glass.slice(0, o * 4), index: Uint32Array.from(index), radius, top };
}

/** gzip -> bytes in the browser's own decompressor */
export async function gunzip(bytes: ArrayBuffer): Promise<ArrayBuffer> {
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}
