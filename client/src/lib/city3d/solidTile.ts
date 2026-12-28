// One tile of buildings with real roof planes ("VTM1"), for places whose open data models every roof (first: the
// Netherlands, 3DBAG LoD 2.2). The file layout is written down beside its writer, scripts/city3d/solid_tile.py. The output
// is meshTile.ts's MeshTile, so the shader, the roof photo and the layer draw it like any other tile.
import earcut from "earcut";
import { KITS, kitFor, kitOf, Made, type City } from "./kits.ts";
import { buildMesh, STYLE_KNOWN, STYLE_ROOF, type MeshTile } from "./meshTile.ts";

const ROOF = 128, UNDER = 64, HEAD = 36;

/** Either kind of building tile, told apart by its first four bytes. */
export function buildAnyMesh(buf: ArrayBuffer, city: City = ""): MeshTile {
  return buf.byteLength >= 4 && new DataView(buf).getUint32(0, false) === 0x56544d31 ? buildSolidMesh(buf, city) : buildMesh(buf, city);
}

export function buildSolidMesh(buf: ArrayBuffer, city: City = ""): MeshTile {
  const v = new DataView(buf);
  if (buf.byteLength < HEAD || v.getUint32(0, false) !== 0x56544d31) throw new Error("not a solid building tile");
  const n = v.getUint16(4, true), per = v.getUint16(6, true), unitsPerM = v.getFloat64(8, true);
  const [B, F, R, C, P] = [16, 20, 24, 28, 32].map((a) => v.getUint32(a, true));
  const grid = new Int16Array(buf.slice(HEAD, HEAD + n * n * 2));
  let at = HEAD + n * n * 2;
  if (!per || buf.byteLength !== at + B * 13 + F * 3 + R * 2 + C * 2 + P * 6) throw new Error("solid building tile cut short");
  const u8 = new Uint8Array(buf);
  const u16 = (k: number) => { const a = new Uint16Array(k); for (let i = 0; i < k; i++) a[i] = u8[at + i] | (u8[at + k + i] << 8); at += k * 2; return a; };
  const steps = (k: number) => { const a = new Int16Array(u16(k).buffer); for (let i = 1; i < k; i++) a[i] += a[i - 1]; return a; };
  const gr = new Int16Array(u16(B).buffer), faces = u16(B), look = at; at += B * 9;
  const face = at; at += F;
  const ringCount = u16(F), ringLen = u16(R), code = u16(C), X = steps(P), Y = steps(P), Z = steps(P);

  // every corner becomes one vertex: neighbouring faces differ in normal, so nothing is shared
  const position = new Float32Array(C * 3), ground = new Float32Array(C), normal = new Int8Array(C * 4), uv = new Float32Array(C * 2), wall = new Uint8Array(C * 4), glass = new Uint8Array(C * 4), high = new Int16Array(C);
  const index: number[] = [], half = 0.5 / 2 ** 15 / unitsPerM;
  let c = 0, f = 0, r = 0, base = 0, radius = 0, top = 0;
  for (let b = 0; b < B; b++) {
    const g = gr[b] / 10, L = (k: number) => u8[look + k * B + b], share = L(3), known = (L(7) & STYLE_KNOWN) !== 0, made = known ? L(5) : 0, style = L(7) & ~STYLE_KNOWN, era = style & 3, seed = L(8) >> 1;
    const named = known && L(4) ? L(4) - 1 : kitFor(made, 9, L(8), L(0), L(1), L(2)), kit = named >= 0 && named < KITS.length ? named : kitOf(city, era, share / 255, 9, L(8), L(0), L(1), L(2)), K = KITS[kit];
    const strength = known && L(6) ? 225 : 165, panes = made === Made.Glass ? 190 : K.glass > 0.24 ? 130 : 40;
    let used = 0;
    for (const end = f + faces[b]; f < end; f++) {
      const kind = u8[face + f], rings = ringCount[f], first = c, holes: number[] = [];
      let nx = 0, ny = 0, nz = 0;
      for (let q = 0; q < rings; q++) {
        const m = ringLen[r++], from = c;
        if (c + m > C) throw new Error("solid building tile is damaged");
        if (q) holes.push(from - first);
        for (let i = 0; i < m; i++, c++) {
          const p = base + used - code[c];
          if (p < base || p >= P) throw new Error("solid building tile is damaged");
          if (code[c] === 0) used++;
          position[c * 3] = X[p] / per; position[c * 3 + 1] = Y[p] / per; position[c * 3 + 2] = Z[p] / per;
        }
        if (q === 0) for (let i = 0; i < m; i++) { // Newell: right for any flat polygon
          const a = (from + i) * 3, e = (from + ((i + 1) % m)) * 3;
          nx += (position[a + 1] - position[e + 1]) * (position[a + 2] + position[e + 2]);
          ny += (position[a + 2] - position[e + 2]) * (position[a] + position[e]);
          nz += (position[a] - position[e]) * (position[a + 1] + position[e + 1]);
        }
      }
      const len = Math.hypot(nx, ny, nz);
      if (len < 1e-6 || c - first < 3) continue; // a sliver: its vertices stay, nothing is drawn
      nx /= len; ny /= len; nz /= len;
      const roof = (kind & ROOF) !== 0, flat = Math.hypot(nx, ny) || 1, tx = -ny / flat, ty = nx / flat; // t: to the right along the wall
      let s0 = Infinity, s1 = -Infinity, z0 = Infinity, z1 = -Infinity;
      for (let i = first; i < c; i++) {
        const x = position[i * 3], y = position[i * 3 + 1], z = position[i * 3 + 2], s = x * tx + y * ty;
        s0 = Math.min(s0, s); s1 = Math.max(s1, s); z0 = Math.min(z0, z); z1 = Math.max(z1, z);
        radius = Math.max(radius, Math.abs(x), Math.abs(y));
      }
      top = Math.max(top, z1 + g);
      // no windows on undersides, chimneys, dormer cheeks and narrow strips
      const bays = roof || kind & UNDER || !share || K.glass === 0 || s1 - s0 < 1.6 || z1 - Math.max(z0, 0) < 1.9 ? 0 : Math.max(1, Math.round((s1 - s0) / K.bay));
      for (let i = first; i < c; i++) {
        const x = position[i * 3], y = position[i * 3 + 1];
        ground[i] = g;
        normal[i * 4] = nx * 127; normal[i * 4 + 1] = ny * 127; normal[i * 4 + 2] = nz * 127; normal[i * 4 + 3] = seed;
        uv[i * 2] = roof ? (x + half) / (2 * half) : bays ? ((x * tx + y * ty - s0) / (s1 - s0)) * bays : -1;
        uv[i * 2 + 1] = roof ? (y + half) / (2 * half) : position[i * 3 + 2] / K.floor;
        for (let k = 0; k < 4; k++) wall[i * 4 + k] = L(k);
        glass[i * 4] = kit; glass[i * 4 + 1] = strength; glass[i * 4 + 2] = panes; high[i] = (bays || roof ? z1 : z1 + 20) * 10; // no roof-edge band on pieces without windows
        glass[i * 4 + 3] = roof ? style | STYLE_ROOF : style & ~STYLE_ROOF;
      }
      // triangles in the face's own plane: seen along its largest axis, turned so that outside stays outside
      const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz), k = az >= ax && az >= ay ? 2 : ax >= ay ? 0 : 1, i0 = (k + 1) % 3, i1 = (k + 2) % 3, sign = [nx, ny, nz][k] > 0;
      if (c - first === 3) { index.push(first, first + 1, first + 2); continue; }
      const plane: number[] = [];
      for (let i = first; i < c; i++) plane.push(position[i * 3 + i0], position[i * 3 + i1]);
      const t = earcut(plane, holes);
      for (let i = 0; i < t.length; i += 3) {
        const a = first + t[i], d = first + t[i + 1], e = first + t[i + 2];
        const area = (position[d * 3 + i0] - position[a * 3 + i0]) * (position[e * 3 + i1] - position[a * 3 + i1]) - (position[e * 3 + i0] - position[a * 3 + i0]) * (position[d * 3 + i1] - position[a * 3 + i1]);
        if ((area > 0) === sign) index.push(a, d, e); else index.push(a, e, d);
      }
    }
    base += used;
  }
  if (c !== C || r !== R || f !== F || base !== P) throw new Error("solid building tile is damaged");
  return { unitsPerM, chunks: [{ from: 0, tall: index.length, plain: index.length, all: index.length, x: 0, y: 0, r: radius * 1.5, top }], parts: B, n, grid, half, position, ground, normal, uv, wall, glass, high, index: Uint32Array.from(index), radius, top };
}
