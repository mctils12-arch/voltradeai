// .vtm v2 — the compact craft-model asset (planes, ships, satellites).
// Writer + byte layout: scripts/models/meshkit.mjs. The vertex records are
// uploaded to the GPU exactly as stored (16 bytes each, no CPU expansion):
//   0  u16x3 position, normalised inside the bounding box
//   6  u8 paint slot   7 u8 flags (1 decal, 2 landing gear)
//   8  i8x3 normal    11 u8 material
//   12 u8x3 colour    15 u8 baked ambient occlusion
// On disk the same numbers are kept as columns of differences (VTM3), see unpackVtm.
// Index ranges share the vertices: the full model, a light one for craft drawn
// small and, behind an aircraft's file, one for craft of a few dozen pixels.

export const VTM2_VERTEX_BYTES = 16;
const HEADER = 48;
const MAT_FOAM = 12; // meshkit MAT.FOAM

export interface CraftMesh {
  vertexCount: number;
  /** interleaved records, VTM2_VERTEX_BYTES each */
  vertices: Uint8Array;
  indices: Uint16Array;
  /** index ranges in elements (not triangles) */
  hi: { start: number; count: number };
  lo: { start: number; count: number };
  /** simpler still, for aircraft up to FAR_MAX_PX long (scripts/models/far.mjs); `lo` where a file has none */
  far: { start: number; count: number };
  bboxMin: [number, number, number];
  bboxMax: [number, number, number];
  /** the craft itself, without the foam sheets around a ship: what size and
   *  sun-shadow framing go by (same as the bbox for everything else) */
  solidMin: [number, number, number];
  solidMax: [number, number, number];
  /** real length in metres; 0 = not stated */
  lengthM: number;
  /** lift that puts the wheels on the ground, model units */
  groundM: number;
  bytes: number;
  /** where the body and fin are, for painting by position (airPaint) */
  paintBox: PaintBox;
}

export interface PaintBox { /** nose y, body length, centre height, half height */ fus: [number, number, number, number]; /** fin front and back y at its foot, then at its top */ finY: [number, number, number, number]; /** height of the fin's foot and top, of a tailplane carried on it, and how far out the winglets start (1e6: none) */ finZ: [number, number, number, number] }

/** Pure: measure the body (paint slot 1) and fin (slot 2) of a mesh. */
export function measurePaintBox(v: Uint8Array, count: number, mn: readonly number[], mx: readonly number[]): PaintBox {
  const dv = new DataView(v.buffer, v.byteOffset, v.byteLength), at = (i: number, k: number) => mn[k] + (dv.getUint16(i * VTM2_VERTEX_BYTES + k * 2, true) / 65535) * (mx[k] - mn[k]);
  const body: number[] = [], fin: number[] = [];
  for (let i = 0; i < count; i++) { const s = v[i * VTM2_VERTEX_BYTES + 6]; if (s === 1) body.push(i); else if (s === 2 && Math.abs(at(i, 0)) < 0.45) fin.push(i); }
  const out: PaintBox = { fus: [0, 0, 0, 1], finY: [0, 0, 0, 0], finZ: [0, 0, 1e6, 1e6] };
  if (!body.length) return out;
  const span = (q: number[], k: number): [number, number] => { let a = Infinity, b = -Infinity; for (const i of q) { const c = at(i, k); if (c < a) a = c; if (c > b) b = c; } return [a, b]; };
  const [y0, y1] = span(body.filter((i) => Math.abs(at(i, 0)) < 3.6), 1), L = y1 - y0 || 1;
  // the cabin's height: the widest part ahead of the wing and engines
  const mid = body.filter((i) => { const u = (y1 - at(i, 1)) / L; return u > 0.22 && u < 0.5; }), [z0, z1] = span(mid.length ? mid : body, 2);
  out.fus = [y1, L, (z0 + z1) / 2, Math.max(0.1, (z1 - z0) / 2)];
  for (let i = 0; i < count; i++) if (v[i * VTM2_VERTEX_BYTES + 6] === 2 && (y1 - at(i, 1)) / L < 0.84) { const x = Math.abs(at(i, 0)); if (x > 1.5 && x < out.finZ[3]) out.finZ[3] = x; }
  if (fin.length) {
    const [, ft] = span(fin, 2), foot = Math.min(ft - 0.05, z1 * 0.9 + z0 * 0.1), H = ft - foot;
    const lo = fin.filter((i) => { const z = at(i, 2); return z < foot + H * 0.35; }), hi = fin.filter((i) => at(i, 2) > foot + H * 0.8);
    const a = span(lo.length ? lo : fin, 1), b = span(hi.length ? hi : fin, 1);
    out.finY = [a[1], a[0], b[1], b[0]]; 
    // a T-tail: the underside of the tailplane near its root, above two thirds of the fin. Modelled as root and
    // tip alone, only the tip can be told from the fin: the root's underside is a little lower
    let near = 1e6, far = 1e6;
    for (let i = 0; i < count; i++) if (v[i * VTM2_VERTEX_BYTES + 6] === 2 && (y1 - at(i, 1)) / L > 0.84) {
      const x = Math.abs(at(i, 0)), z = at(i, 2);
      if (x > 0.8 && z > foot + H * 0.66) { if (x < 3) near = Math.min(near, z); far = Math.min(far, z); }
    }
    const tee = near < 1e6 ? near - 0.03 : far - 0.25;
    out.finZ = [foot, ft, tee < 1e5 ? tee : 1e6, out.finZ[3]];
  }
  return out;
}

/** Pure: undo the storage form (meshkit packVtm): columns of differences back
 *  to the interleaved layout above. Anything else passes through untouched. */
export function unpackVtm(buf: ArrayBuffer): ArrayBuffer {
  if (buf.byteLength < HEADER || new DataView(buf).getUint32(0, false) !== 0x56544d33) return buf;
  const h = new DataView(buf), V = h.getUint32(4, true), n = (h.getUint32(8, true) + h.getUint32(12, true)) * 3, size = HEADER + V * VTM2_VERTEX_BYTES + n * 2;
  if (V > 65535 || buf.byteLength < size) throw new Error("vtm3: truncated body");
  const a = new Uint8Array(buf), out = new Uint8Array(size), S = VTM2_VERTEX_BYTES;
  out.set(a.subarray(0, HEADER)); out[3] = 0x32;
  let o = HEADER;
  for (let k = 0; k < 3; k++, o += 2 * V) for (let i = 0, p = 0, w = HEADER + k * 2; i < V; i++, w += S) {
    const z = a[o + i] | (a[o + V + i] << 8); p = (p + ((z >>> 1) ^ -(z & 1))) & 65535; out[w] = p & 255; out[w + 1] = p >> 8;
  }
  for (let k = 6; k < S; k++, o += V) for (let i = 0, p = 0, w = HEADER + k; i < V; i++, w += S) out[w] = p = (p + a[o + i]) & 255;
  for (let i = 0, top = 0, w = HEADER + V * S; i < n; i++, w += 2) { const c = a[o + i] | (a[o + n + i] << 8), q = top - c; if (!c) top++; out[w] = q & 255; out[w + 1] = (q >> 8) & 255; }
  return out.buffer;
}

/** Pure: decode an inflated .vtm buffer, stored or v2. Throws on malformed input. */
/** a craft up to this long on the screen (its own pixels, not CSS ones) is drawn with the far shape */
export const FAR_MAX_PX = 60;

/** Pure: the far shape behind a stored model (scripts/models/far.mjs), or null: a ship, a satellite, an older file. */
function readFar(stored: ArrayBuffer, at: number, V: number): Uint16Array | null {
  if (stored.byteLength < at + 8) return null;
  const dv = new DataView(stored), n = dv.getUint32(at + 4, true) * 3;
  if (dv.getUint32(at, false) !== 0x46415231 || !n) return null;
  if (stored.byteLength < at + 8 + n * 2) throw new Error("vtm2: truncated far shape");
  const a = new Uint8Array(stored, at + 8), out = new Uint16Array(n);
  for (let i = 0, p = 0; i < n; i++) { const z = a[i] | (a[n + i] << 8); p = (p + ((z >>> 1) ^ -(z & 1))) & 65535; if (p >= V) throw new Error("vtm2: index out of range"); out[i] = p; }
  return out;
}

export function decodeVtm2(stored: ArrayBuffer): CraftMesh {
  const buf = unpackVtm(stored);
  if (buf.byteLength < HEADER) throw new Error("vtm2: truncated header");
  const dv = new DataView(buf);
  if (dv.getUint32(0, false) !== 0x56544d32) throw new Error("vtm2: bad magic");
  const V = dv.getUint32(4, true), hi = dv.getUint32(8, true), lo = dv.getUint32(12, true);
  if (V === 0 || V > 65535 || hi === 0) throw new Error("vtm2: bad counts");
  const need = HEADER + V * VTM2_VERTEX_BYTES + (hi + lo) * 6;
  if (buf.byteLength < need) throw new Error("vtm2: truncated body");
  const f = (o: number) => dv.getFloat32(o, true);
  const stored16 = new Uint16Array(buf, HEADER + V * VTM2_VERTEX_BYTES, (hi + lo) * 3);
  for (let i = 0; i < stored16.length; i++) if (stored16[i] >= V) throw new Error("vtm2: index out of range");
  const bboxMin: [number, number, number] = [f(16), f(20), f(24)], bboxMax: [number, number, number] = [f(28), f(32), f(36)];
  const lo16 = [65535, 65535, 65535], hi16 = [0, 0, 0];
  for (let i = 0; i < V; i++) {
    const o = HEADER + i * VTM2_VERTEX_BYTES;
    if (dv.getInt8(o + 11) === MAT_FOAM) continue;
    for (let k = 0; k < 3; k++) { const q = dv.getUint16(o + k * 2, true); if (q < lo16[k]) lo16[k] = q; if (q > hi16[k]) hi16[k] = q; }
  }
  const vertices = new Uint8Array(buf, HEADER, V * VTM2_VERTEX_BYTES), loAt = lo ? hi * 3 : 0;
  const far = readFar(stored, need, V), indices = far ? new Uint16Array(stored16.length + far.length) : stored16;
  if (far) { indices.set(stored16); indices.set(far, stored16.length); }
  const un = (q: number[]) => q.map((v, k) => bboxMin[k] + (v / 65535) * (bboxMax[k] - bboxMin[k])) as [number, number, number];
  return {
    vertexCount: V,
    vertices,
    indices,
    hi: { start: 0, count: hi * 3 },
    lo: { start: loAt, count: (lo || hi) * 3 },
    far: far ? { start: stored16.length, count: far.length } : { start: loAt, count: (lo || hi) * 3 },
    bboxMin,
    bboxMax,
    solidMin: un(lo16),
    solidMax: un(hi16),
    lengthM: f(40),
    groundM: f(44),
    bytes: need + (far ? far.length * 2 : 0),
    paintBox: measurePaintBox(vertices, V, bboxMin, bboxMax),
  };
}

/** Inflate when gzipped (the committed assets are), pass through otherwise. */
export async function inflateVtm(raw: ArrayBuffer): Promise<ArrayBuffer> {
  const head = new Uint8Array(raw, 0, Math.min(2, raw.byteLength));
  if (head[0] !== 0x1f || head[1] !== 0x8b) return raw;
  const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
  return await new Response(stream).arrayBuffer();
}

// One in-flight or settled promise per asset; a failure clears its slot so the
// next ask tries the network again.
const cache = new Map<string, Promise<CraftMesh | null>>();
const ready = new Map<string, CraftMesh>();

export function loadCraftMesh(url: string): Promise<CraftMesh | null> {
  let p = cache.get(url);
  if (!p) {
    p = fetch(url)
      .then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.arrayBuffer(); })
      .then(inflateVtm)
      .then(decodeVtm2)
      .then((m) => { ready.set(url, m); return m; })
      .catch(() => { cache.delete(url); return null; });
    cache.set(url, p);
  }
  return p;
}

/** The mesh if it has already loaded, else null (never starts a fetch). */
export function craftMeshNow(url: string): CraftMesh | null {
  return ready.get(url) ?? null;
}
