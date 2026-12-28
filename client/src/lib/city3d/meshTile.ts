// One tile of buildings as solid shapes. File (gzip): "VTB2", u16 n, u16 0, f64 mercator units per metre, u32 parts,
// u32 rings, u32 points, n*n i16 ground (0.1 m), then per part z0, z1, ridge, ground (i16, 0.1 m; z above that ground; a ridge above
// z1 means a pitched roof over a four-cornered outline, along its first side), ten
// bytes (wall r g b, glass share, glass r g b, style, seed, rings), ring lengths (u16), all x then all y (i16, 1/32 m
// from the tile's middle; x east, y north). Outer rings run counter-clockwise, holes clockwise.
import earcut from "earcut";
import { KITS, kitAt, kitFor, kitOf, Made, type City } from "./kits.ts";
import { COL_M, PLAN_W, ROW_M } from "./photo.ts";
import { rnd } from "./treeTile.ts";

export const STYLE_ROOF = 128;   // vertex belongs to a roof
export const STYLE_PLAIN = 4;    // newer than the roof photo
export const STYLE_THING = 8;    // a plant room, water tank or parapet: no windows, no cornice
/** One quarter of a tile: its triangles are index[from ..]: `tall` buildings first, up to `plain` the low ones, up to `all` what stands on roofs. Middle, radius and top in metres. */
export interface Chunk { from: number; tall: number; plain: number; all: number; x: number; y: number; r: number; top: number }
export const LOW_M = 16;
export const STYLE_KNOWN = 8;            // in the file: the three bytes after the glass share are wall type + 1, material, and 1 when the color is the source's own
export interface MeshTile {
  unitsPerM: number; parts: number;
  /** `index` in pieces of a quarter tile, so what is out of the picture is not drawn */
  chunks: Chunk[]; position: Float32Array; ground: Float32Array; normal: Int8Array; uv: Float32Array;
  /** the ground's height over the tile, n x n, 0.1 m, south row first; `half`: half the tile's edge, metres */
  n: number; grid: Int16Array; half: number;
  /** wall color and glass share; wall type (kits.ts), 0, 0, style bits; `high`: the top of this part, 0.1 m */
  wall: Uint8Array; glass: Uint8Array; high: Int16Array; index: Uint32Array; radius: number; top: number;
  /** for real photos on the walls (photo.ts). mate: the middle of the block a wall belongs to, half the block's width along it, and how wide one piece of the wall is, metres.
   *  plan: this corner's place in the picture of plans, rect: the wall's corner, columns and rows there (none: no plan), planRows: how high that picture is */
  mate?: Float32Array; plan?: Float32Array; rect?: Uint16Array; planRows?: number;
}
const SHELVES = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96];
const PARAPET = 0.9, SHED = kitAt("shed");
/** the same numbers every time for one building part */
function dice(a: number, b: number): () => number { const part = Math.imul(a + 1, 7919) + b; let k = 0; return () => rnd(part, k++); }
function inside(f: number[], n: number, x: number, y: number): boolean { let c = false; for (let i = 0, j = n - 1; i < n; j = i++) { const yi = f[i * 2 + 1], yj = f[j * 2 + 1]; if (yi > y !== yj > y && x < ((f[j * 2] - f[i * 2]) * (y - yi)) / (yj - yi) + f[i * 2]) c = !c; } return c; }

export function buildMesh(buf: ArrayBuffer, city: City = ""): MeshTile {
  const v = new DataView(buf);
  if (buf.byteLength < 28 || v.getUint32(0, false) !== 0x56544232) throw new Error("not a building tile");
  const n = v.getUint16(4, true), unitsPerM = v.getFloat64(8, true), parts = v.getUint32(16, true), rings = v.getUint32(20, true), pts = v.getUint32(24, true);
  const grid = new Int16Array(buf.slice(28, 28 + n * n * 2));
  let at = 28 + n * n * 2;
  if (buf.byteLength !== at + parts * 18 + rings * 2 + pts * 4) throw new Error("building tile cut short");
  const i16 = (k: number) => { const a = new Int16Array(buf.slice(at, at + k * 2)); at += k * 2; return a; };
  const z0 = i16(parts), z1 = i16(parts), zr = i16(parts), gr = i16(parts), u8 = new Uint8Array(buf, at, parts * 10); at += parts * 10;
  const len = new Uint16Array(buf.slice(at, at + rings * 2)); at += rings * 2;
  const X = i16(pts), Y = i16(pts);
  const B = (p: number, k: number) => u8[k * parts + p];
  const V = pts * 9 + parts * 150, position = new Float32Array(V * 3), ground = new Float32Array(V), normal = new Int8Array(V * 4), uv = new Float32Array(V * 2), wall = new Uint8Array(V * 4), glass = new Uint8Array(V * 4), high = new Int16Array(V), mate = new Float32Array(V * 4), plan = new Float32Array(V * 2), rect = new Uint16Array(V * 4), shelves = new Map<number, [number, number]>(); let planRows = 0;
  const piles = Array.from({ length: 12 }, () => [] as number[]), spans = Array.from({ length: 4 }, () => [Infinity, Infinity, -Infinity, -Infinity, 0]); let index = piles[0], detail = piles[2], o = 0, ring = 0, pt = 0, radius = 0, top = 0;
  const half = 0.5 / 2 ** 15 / unitsPerM;
  let kit = 0, strength = 0, panes = 0, roofTop = 0, tone: readonly number[] | null = null;
  const put = (p: number, x: number, y: number, z: number, nx: number, ny: number, nz: number, s: number, t: number, style: number) => {
    position[o * 3] = x; position[o * 3 + 1] = y; position[o * 3 + 2] = z; ground[o] = gr[p] / 10;
    normal[o * 4] = nx * 127; normal[o * 4 + 1] = ny * 127; normal[o * 4 + 2] = nz * 127; normal[o * 4 + 3] = B(p, 8) >> 1;
    uv[o * 2] = s; uv[o * 2 + 1] = t;
    for (let k = 0; k < 4; k++) wall[o * 4 + k] = tone ? tone[k] : B(p, k);
    glass[o * 4] = kit; glass[o * 4 + 1] = strength; glass[o * 4 + 2] = panes; high[o] = roofTop * 10;
    glass[o * 4 + 3] = style;
    return o++;
  };
  /** what stands on a flat roof: stair and lift rooms, air units, and in New York the wooden water tanks */
  const things = (p: number, f: number[], n: number, hole: number[], z: number, style: number) => {
    let area = 0, x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < n; i++) { const j = (i + 1) % n; area += (f[i * 2] * f[j * 2 + 1] - f[j * 2] * f[i * 2 + 1]) / 2; x0 = Math.min(x0, f[i * 2]); x1 = Math.max(x1, f[i * 2]); y0 = Math.min(y0, f[i * 2 + 1]); y1 = Math.max(y1, f[i * 2 + 1]); }
    if (area < 130 || Math.min(x1 - x0, y1 - y0) < 8) return;
    const rnd = dice(p, B(p, 8)), dx = f[2] - f[0], dy = f[3] - f[1], l = Math.hypot(dx, dy) || 1, ux = dx / l, uy = dy / l, free = (x: number, y: number) => inside(f, n, x, y) && !(hole.length && inside(hole, hole.length / 2, x, y));
    const count = Math.min(6, 1 + Math.floor(area / 320)), keep = roofTop, was = kit;
    for (let c = 0, tries = 0; c < count && tries < 24; tries++) {
      const cx = x0 + rnd() * (x1 - x0), cy = y0 + rnd() * (y1 - y0), big = c === 0, a = big ? Math.min(7, Math.sqrt(area) * 0.24) * (0.8 + 0.4 * rnd()) : 1 + rnd() * 1.6, b = big ? a * (0.5 + 0.4 * rnd()) : 0.9 + rnd(), h = big ? 3 + rnd() * 1.6 : 1.2 + rnd() * 1.2;
      const at = (s: number, t: number, k = 1) => [cx + (ux * s * a - uy * t * b) * k, cy + (uy * s * a + ux * t * b) * k], C = [at(-1, -1), at(1, -1), at(1, 1), at(-1, 1)];
      if (![at(-1.3, -1.3), at(1.3, -1.3), at(1.3, 1.3), at(-1.3, 1.3)].every(([x, y]) => free(x, y))) continue;
      c++; kit = SHED;
      const tank = !big && city === "ny" && z > 15 && z < 110 && c === 2 && B(p, 8) % 5 < 2;
      if (tank) {
        const R = 1.6, Z = z + 2.6, T = Z + 3.6; tone = [84, 66, 52, 0]; roofTop = T;
        for (let i = 0; i < 8; i++) { const q0 = (i / 8) * 6.2832, q1 = ((i + 1) / 8) * 6.2832, m = (q0 + q1) / 2, X0 = cx + Math.cos(q0) * R, Y0 = cy + Math.sin(q0) * R, X1 = cx + Math.cos(q1) * R, Y1 = cy + Math.sin(q1) * R, k = o; put(p, X0, Y0, Z, Math.cos(m), Math.sin(m), 0, -1, 0, STYLE_THING); put(p, X1, Y1, Z, Math.cos(m), Math.sin(m), 0, -1, 0, STYLE_THING); put(p, X1, Y1, T, Math.cos(m), Math.sin(m), 0, -1, 0, STYLE_THING); put(p, X0, Y0, T, Math.cos(m), Math.sin(m), 0, -1, 0, STYLE_THING); put(p, cx, cy, T + 1.2, Math.cos(m) * 0.6, Math.sin(m) * 0.6, 0.8, -1, 0, STYLE_THING); detail.push(k, k + 1, k + 2, k, k + 2, k + 3, k + 3, k + 2, k + 4); }
        for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) { const X = cx + sx, Y = cy + sy, k = o; put(p, X - 0.15, Y, z, 0, -1, 0, -1, 0, STYLE_THING); put(p, X + 0.15, Y, z, 0, -1, 0, -1, 0, STYLE_THING); put(p, X + 0.15, Y, Z, 0, -1, 0, -1, 0, STYLE_THING); put(p, X - 0.15, Y, Z, 0, -1, 0, -1, 0, STYLE_THING); detail.push(k, k + 1, k + 2, k, k + 2, k + 3); }
        continue;
      }
      tone = big ? [B(p, 0) * 0.9, B(p, 1) * 0.9, B(p, 2) * 0.9, 0] : [150, 152, 150, 0]; roofTop = z + h;
      for (let i = 0; i < 4; i++) { const [ax, ay] = C[i], [bx, by] = C[(i + 1) % 4], w = Math.hypot(bx - ax, by - ay), nx = (by - ay) / w, ny = -(bx - ax) / w, k = o; put(p, ax, ay, z, nx, ny, 0, -1, 0, STYLE_THING); put(p, bx, by, z, nx, ny, 0, -1, 0, STYLE_THING); put(p, bx, by, z + h, nx, ny, 0, -1, 0, STYLE_THING); put(p, ax, ay, z + h, nx, ny, 0, -1, 0, STYLE_THING); detail.push(k, k + 1, k + 2, k, k + 2, k + 3); }
      const k = o; for (const [x, y] of C) put(p, x, y, z + h, 0, 0, 1, (x + half) / (2 * half), (y + half) / (2 * half), style | STYLE_ROOF | STYLE_THING); detail.push(k, k + 1, k + 2, k, k + 2, k + 3);
    }
    roofTop = keep; kit = was; tone = null;
  };
  for (let p = 0; p < parts; p++) {
    const lo = z0[p] / 10, hi = z1[p] / 10, known = (B(p, 7) & STYLE_KNOWN) !== 0, made = known ? B(p, 5) : 0, style = B(p, 7) & ~STYLE_KNOWN, era = style & 3, nr = B(p, 9), flat: number[] = [], holes: number[] = [], first = o;
    top = Math.max(top, hi + gr[p] / 10);
    const named = known && B(p, 4) ? B(p, 4) - 1 : kitFor(made, hi, B(p, 8), B(p, 0), B(p, 1), B(p, 2));
    kit = named >= 0 && named < KITS.length ? named : kitOf(city, era, B(p, 3) / 255, hi, B(p, 8), B(p, 0), B(p, 1), B(p, 2)); roofTop = named >= 0 && KITS[kit].glass === 0 ? hi + 20 : hi; tone = null;
    // the pile this part goes on: its quarter of the tile, then tall or low
    const quarter = (X[pt] >= 0 ? 1 : 0) + (Y[pt] >= 0 ? 2 : 0), span = spans[quarter]; index = piles[quarter * 3 + (hi >= LOW_M ? 0 : 1)]; detail = piles[quarter * 3 + 2]; span[4] = Math.max(span[4], hi + gr[p] / 10, zr[p] / 10 + gr[p] / 10);
    const K = KITS[kit];
    // how far the wall picture is recolored, and how much of the color goes into the glass
    strength = known && B(p, 6) ? 225 : 165; panes = made === Made.Glass ? 190 : K.glass > 0.24 ? 130 : 40;
    const roofAt = pt, pitched = zr[p] > z1[p] && nr === 1 && len[ring] === 4, deck = pitched || hi - lo < 4 || hi < 14 ? hi : hi - PARAPET;
    for (let r = 0; r < nr; r++) {
      const m = len[ring + r];
      if (r) holes.push(flat.length / 2);
      for (let i = 0; i < m; i++) {
        const x = X[pt + i] / 32, y = Y[pt + i] / 32; flat.push(x, y); radius = Math.max(radius, Math.abs(x), Math.abs(y)); span[0] = Math.min(span[0], x); span[1] = Math.min(span[1], y); span[2] = Math.max(span[2], x); span[3] = Math.max(span[3], y);
        put(p, x, y, pitched ? hi : deck, 0, 0, 1, (x + half) / (2 * half), (y + half) / (2 * half), style | STYLE_ROOF);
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
    } else {
      for (const i of earcut(flat, holes)) index.push(first + i);
      if (deck < hi) things(p, flat, len[ring], holes.length ? flat.slice(holes[0] * 2) : [], deck, style);
    }
    let q = roofAt;
    for (let r = 0; r < nr; r++) {
      const m = len[ring + r];
      for (let i = 0; i < m; i++) {
        const a = q + i, b = q + ((i + 1) % m), ax = X[a] / 32, ay = Y[a] / 32, bx = X[b] / 32, by = Y[b] / 32, L = Math.hypot(bx - ax, by - ay);
        if (L < 0.05) continue;
        const nx = (by - ay) / L, ny = -(bx - ax) / L, bays = L < 1.6 || K.glass === 0 ? 0 : Math.max(1, Math.round(L / K.bay)), f = K.floor;
        // window rows are counted from the ground (lo is 3 m or so below it) so floors line up around a building
        const v0 = (lo + 3) / f - 3 / f, v1 = hi / f, u0 = bays ? 0 : -1, u1 = bays || -1;
        const i0 = put(p, ax, ay, lo, nx, ny, 0, u0, v0, style); put(p, bx, by, lo, nx, ny, 0, u1, v0, style); put(p, bx, by, hi, nx, ny, 0, u1, v1, style); put(p, ax, ay, hi, nx, ny, 0, u0, v1, style);
        if (r === 0) { let s0 = Infinity, s1 = -Infinity, n0 = Infinity, n1 = -Infinity; for (let j = 0; j < m; j++) { const x = X[q + j] / 32, y = Y[q + j] / 32, s = -ny * x + nx * y, t = nx * x + ny * y; s0 = Math.min(s0, s); s1 = Math.max(s1, s); n0 = Math.min(n0, t); n1 = Math.max(n1, t); } const s = (s0 + s1) / 2, t = (n0 + n1) / 2;
          if (L > 1.6 && hi - lo > 2) {
            const cols = Math.min(PLAN_W, Math.max(1, Math.round(L / COL_M))), rows = Math.ceil((hi - lo) / ROW_M), tall = SHELVES.find((h) => h >= rows) ?? rows; let shelf = shelves.get(tall);
            if (!shelf || shelf[0] + cols > PLAN_W) { shelves.set(tall, (shelf = [0, planRows])); planRows += tall; }
            for (let j = 0; j < 4; j++) { const k = i0 + j; mate.set([-ny * s + nx * t, nx * s + ny * t, (s1 - s0) / 2, L / cols], k * 4); rect.set([shelf[0], shelf[1], cols, rows], k * 4); plan.set([shelf[0] + (j === 1 || j === 2 ? cols : 0), shelf[1] + (j < 2 ? (hi - lo) / ROW_M : 0)], k * 2); }
            shelf[0] += cols;
          } }
        index.push(i0, i0 + 1, i0 + 2, i0, i0 + 2, i0 + 3);
        if (deck < hi) { const k = put(p, bx, by, deck, -nx, -ny, 0, -1, 0, style | STYLE_THING); put(p, ax, ay, deck, -nx, -ny, 0, -1, 0, style | STYLE_THING); put(p, ax, ay, hi, -nx, -ny, 0, -1, 0, style | STYLE_THING); put(p, bx, by, hi, -nx, -ny, 0, -1, 0, style | STYLE_THING); detail.push(k, k + 1, k + 2, k, k + 2, k + 3); }
      }
      q += m;
    }
    ring += nr;
  }
  const order = new Uint32Array(piles.reduce((n, a) => n + a.length, 0)), chunks: Chunk[] = []; let k = 0;
  spans.forEach((b, q) => {
    const from = k, end = [0, 1, 2].map((i) => { order.set(piles[q * 3 + i], k); return (k += piles[q * 3 + i].length); });
    if (k > from) chunks.push({ from, tall: end[0], plain: end[1], all: end[2], x: (b[0] + b[2]) / 2, y: (b[1] + b[3]) / 2, r: Math.hypot(b[2] - b[0], b[3] - b[1]) / 2, top: b[4] });
  });
  return { unitsPerM, chunks, parts, n, grid, half, position: position.slice(0, o * 3), ground: ground.slice(0, o), normal: normal.slice(0, o * 4), uv: uv.slice(0, o * 2), wall: wall.slice(0, o * 4), glass: glass.slice(0, o * 4), high: high.slice(0, o), mate: mate.slice(0, o * 4), plan: plan.slice(0, o * 2), rect: rect.slice(0, o * 4), planRows, index: order, radius, top };
}

/** gzip -> bytes in the browser's own decompressor */
export async function gunzip(bytes: ArrayBuffer): Promise<ArrayBuffer> {
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}
