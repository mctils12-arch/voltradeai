// leanShapes — outlines that never change, held once instead of three times.
//
// WHY (owner 2026-12-29: "a giant load", about 1 GB in a tab). A list of shapes handed to MapLibre as GeoJSON is kept in
// the page, copied to a helper thread, and cut there into tiles that all stay. MEASURED on the test bench (map-speed/
// memory.md): the controlled airspace of the country, 187,000 corners, took 12 MB in the page and 44 in the helper.
//
// WHAT THIS DOES. The corners are kept as whole numbers in one block (8 bytes each, the published decimals to the last
// digit) with one number beside each: how far it stands out, which decides from which zoom on it is drawn. A map tile is
// cut from that block when MapLibre asks for it, over a protocol of its own, as the .pmtiles layers do it.
//
// THE PICTURE IS THE SAME. The rules are those of MapLibre's own helper (@maplibre/geojson-vt with the settings of its
// GeoJSON source): the same projection, the same simplification, the same margin around a tile, the same rounding. The
// test cuts tiles of the real file both ways and compares them corner by corner.
//
// For shapes that are set once. A list that changes every few seconds stays a GeoJSON source.

/** what MapLibre's GeoJSON source uses: dots a tile side, margin and simplification in those dots, last zoom cut anew */
export const EXTENT = 8192, MARGIN = 2048, TOLERANCE = 6, LAST_ZOOM = 18;
/** the layer's name inside a tile: "source-layer" of the style layers that draw it */
export const SHAPES_LAYER = "shapes";
export const SHAPES_SCHEME = "vt-shapes";

export type ShapeProps = Record<string, string | number>;
export interface Shape { props: ShapeProps; /** rings of a polygon or lines, [lon, lat] each */ rings: ReadonlyArray<ReadonlyArray<ReadonlyArray<number>>> }

const projectX = (x: number): number => x / 360 + 0.5;
const projectY = (y: number): number => {
  const sin = Math.sin((y * Math.PI) / 180), y2 = 0.5 - (0.25 * Math.log((1 + sin) / (1 - sin))) / Math.PI;
  return y2 < 0 ? 0 : y2 > 1 ? 1 : y2;
};

/** squared distance of (px, py) from the segment a-b */
function away(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  let x = ax, y = ay, dx = bx - ax, dy = by - ay;
  if (dx !== 0 || dy !== 0) {
    const t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy);
    if (t > 1) { x = bx; y = by; } else if (t > 0) { x += dx * t; y += dy * t; }
  }
  dx = px - x; dy = py - y;
  return dx * dx + dy * dy;
}

/** Douglas-Peucker, the weights kept: p is x, y, weight per corner (geojson-vt simplify.ts) */
function weigh(p: Float64Array, first: number, last: number, least: number): void {
  let most = least, near = last - first, index = -1;
  const mid = first + ((last - first) >> 1), ax = p[first], ay = p[first + 1], bx = p[last], by = p[last + 1];
  for (let i = first + 3; i < last; i += 3) {
    const d = away(p[i], p[i + 1], ax, ay, bx, by);
    if (d > most) { index = i; most = d; } else if (d === most) {
      const off = Math.abs(i - mid);
      if (off < near) { index = i; near = off; }
    }
  }
  if (most <= least || index < 0) return;
  if (index - first > 3) weigh(p, first, index, least);
  p[index + 2] = most;
  if (last - index > 3) weigh(p, index, last, least);
}

/** the finest of these steps that holds every number to the last digit; 1 = kept as they are */
const STEPS = [1e5, 1e6, 1e7];

/** Bytes that grow. */
class Bytes {
  buf = new Uint8Array(64); at = 0;
  room(n: number): void { if (this.at + n > this.buf.length) { const b = new Uint8Array(Math.max(this.buf.length * 2, this.at + n)); b.set(this.buf.subarray(0, this.at)); this.buf = b; } }
  int(v: number): void { this.room(5); while (v > 127) { this.buf[this.at++] = (v & 127) | 128; v >>>= 7; } this.buf[this.at++] = v; }
  zig(v: number): void { this.int(((v << 1) ^ (v >> 31)) >>> 0); }
  raw(b: Uint8Array): void { this.room(b.length); this.buf.set(b, this.at); this.at += b.length; }
  /** field `tag` holding these bytes */
  part(tag: number, b: Uint8Array): void { this.int((tag << 3) | 2); this.int(b.length); this.raw(b); }
  done(): Uint8Array { return this.buf.subarray(0, this.at); }
}
const TEXT = new TextEncoder();

function valueBytes(v: string | number): Uint8Array {
  const b = new Bytes();
  if (typeof v === "string") b.part(1, TEXT.encode(v));
  else if (Number.isInteger(v) && v >= 0 && v < 2 ** 31) { b.int(5 << 3); b.int(v); }
  else { b.int((3 << 3) | 1); b.raw(new Uint8Array(new Float64Array([v]).buffer)); }
  return b.done();
}

export class LeanShapes {
  /** corners as lon, lat in `step`ths of a degree (or degrees when step is 1) */
  readonly corners: Int32Array | Float64Array;
  readonly step: number;
  /** per corner: the squared distance it stands out by, 1 at the ends of a ring, 0 where no zoom needs it */
  private readonly weight: Float32Array;
  /** first corner of each ring, and the end of the last; first ring of each shape, and the end of the last */
  private readonly ringAt: Uint32Array;
  private readonly shapeAt: Uint32Array;
  /** per ring its area (or a line's length), per shape its box, in shares of the world */
  private readonly size: Float64Array;
  private readonly box: Float64Array;
  /** tags of each shape: name and value by number, `tagAt` like `shapeAt`; and those names and values, ready for a tile */
  private readonly tags: Uint32Array;
  private readonly tagAt: Uint32Array;
  private readonly names: Uint8Array[] = [];
  private readonly values: (string | number)[];
  readonly count: number;

  constructor(shapes: readonly Shape[], readonly closed = true) {
    let rings = 0, n = 0;
    for (const s of shapes) for (const r of s.rings) { rings++; n += r.length; }
    this.step = STEPS.find((k) => shapes.every((s) => s.rings.every((r) => r.every((p) => Math.round(p[0] * k) / k === p[0] && Math.round(p[1] * k) / k === p[1] && Math.abs(p[0] * k) < 2 ** 31)))) ?? 1;
    this.count = shapes.length;
    this.corners = this.step === 1 ? new Float64Array(n * 2) : new Int32Array(n * 2);
    this.weight = new Float32Array(n);
    this.ringAt = new Uint32Array(rings + 1);
    this.shapeAt = new Uint32Array(shapes.length + 1);
    this.size = new Float64Array(rings);
    this.box = new Float64Array(shapes.length * 4);
    this.tagAt = new Uint32Array(shapes.length + 1);
    const names = new Map<string, number>(), values = new Map<string | number, number>(), tags: number[] = [];
    const least = (TOLERANCE / (2 ** LAST_ZOOM * EXTENT)) ** 2;
    let at = 0, ring = 0;
    shapes.forEach((s, i) => {
      this.shapeAt[i] = ring;
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      s.rings.forEach((r, k) => {
        const p = new Float64Array(r.length * 3);
        let size = 0;
        for (let j = 0; j < r.length; j++) {
          const x = projectX(r[j][0]), y = projectY(r[j][1]);
          p[j * 3] = x; p[j * 3 + 1] = y;
          if (j > 0) size += closed ? (p[j * 3 - 3] * y - x * p[j * 3 - 2]) / 2 : Math.sqrt((x - p[j * 3 - 3]) ** 2 + (y - p[j * 3 - 2]) ** 2);
          this.corners[(at + j) * 2] = this.step === 1 ? r[j][0] : Math.round(r[j][0] * this.step);
          this.corners[(at + j) * 2 + 1] = this.step === 1 ? r[j][1] : Math.round(r[j][1] * this.step);
          if (closed && k > 0) continue; // a polygon's first ring holds the others
          if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        }
        if (r.length) { p[2] = 1; weigh(p, 0, p.length - 3, least); p[p.length - 1] = 1; }
        for (let j = 0; j < r.length; j++) this.weight[at + j] = p[j * 3 + 2];
        this.size[ring] = Math.abs(size);
        this.ringAt[ring++] = at;
        at += r.length;
      });
      this.box.set([x0, y0, x1, y1], i * 4);
      this.tagAt[i] = tags.length;
      for (const [name, value] of Object.entries(s.props)) {
        if (!names.has(name)) names.set(name, names.size);
        if (!values.has(value)) values.set(value, values.size);
        tags.push(names.get(name)!, values.get(value)!);
      }
    });
    this.shapeAt[shapes.length] = ring; this.ringAt[ring] = at; this.tagAt[shapes.length] = tags.length;
    this.tags = Uint32Array.from(tags);
    for (const name of names.keys()) this.names.push(TEXT.encode(name));
    this.values = [...values.keys()];
  }

  /** bytes it holds */
  get bytes(): number { return this.corners.byteLength + this.weight.byteLength + this.ringAt.byteLength + this.shapeAt.byteLength + this.size.byteLength + this.box.byteLength + this.tags.byteLength + this.tagAt.byteLength; }

  /** A map tile (Mapbox vector tile, one layer), empty where nothing is. */
  tile(z: number, x: number, y: number): Uint8Array {
    const z2 = 2 ** z, m = MARGIN / EXTENT, tol = z === LAST_ZOOM ? 0 : TOLERANCE / (z2 * EXTENT), weight = z === LAST_ZOOM ? -1 : tol * tol;
    const lo = [(x - m) / z2, (y - m) / z2], hi = [(x + 1 + m) / z2, (y + 1 + m) / z2], B = this.box, { step } = this;
    const out = new Bytes(), shape = new Bytes(), geo = new Bytes(), told = new Bytes(), names = new Map<number, number>(), values = new Map<number, number>();
    // a shape across the 180° line shows on both sides: the world's copies, in MapLibre's order
    for (const shift of [1, 0, -1]) for (let i = 0; i < this.count; i++) {
      const b = i * 4, x0 = B[b] + shift, x1 = B[b + 2] + shift;
      if (x1 < lo[0] || x0 >= hi[0] || B[b + 3] < lo[1] || B[b + 1] >= hi[1]) continue;
      const cutX = !(x0 >= lo[0] && x1 < hi[0]), cutY = !(B[b + 1] >= lo[1] && B[b + 3] < hi[1]);
      geo.at = 0;
      let px = 0, py = 0;
      for (let r = this.shapeAt[i]; r < this.shapeAt[i + 1]; r++) {
        if (tol > 0 && this.size[r] < (this.closed ? tol * tol : tol)) continue;
        let p: number[] = [];
        for (let c = this.ringAt[r]; c < this.ringAt[r + 1]; c++) {
          const w = this.weight[c];
          if (cutX || cutY || w > weight) p.push(projectX(this.corners[c * 2] / step) + shift, projectY(this.corners[c * 2 + 1] / step), w);
        }
        let parts = [p];
        if (cutX) parts = parts.flatMap((q) => cut(q, lo[0], hi[0], 0, this.closed));
        if (cutY) parts = parts.flatMap((q) => cut(q, lo[1], hi[1], 1, this.closed));
        for (p of parts) {
          const dots: number[] = [];
          for (let k = 0; k < p.length; k += 3) if (p[k + 2] > weight) dots.push(p[k], p[k + 1]);
          if (this.closed) wind(dots, r === this.shapeAt[i]);
          const n = dots.length / 2 - (this.closed ? 1 : 0); // a ring's last corner is its first: the tile says "close"
          if (n < (this.closed ? 1 : 2)) continue; // a ring too small to see stays: a tap still finds it, as before
          for (let k = 0; k < n; k++) {
            const X = Math.round(EXTENT * (dots[k * 2] * z2 - x)), Y = Math.round(EXTENT * (dots[k * 2 + 1] * z2 - y));
            if (k === 0) geo.int((1 << 3) | 1); else if (k === 1) geo.int(((n - 1) << 3) | 2);
            geo.zig(X - px); geo.zig(Y - py); px = X; py = Y;
          }
          if (this.closed) geo.int((1 << 3) | 7);
        }
      }
      if (!geo.at) continue;
      shape.at = told.at = 0;
      for (let t = this.tagAt[i]; t < this.tagAt[i + 1]; t += 2) {
        const name = this.tags[t], value = this.tags[t + 1];
        if (!names.has(name)) names.set(name, names.size);
        if (!values.has(value)) values.set(value, values.size);
        told.int(names.get(name)!); told.int(values.get(value)!);
      }
      shape.part(2, told.done()); shape.int(3 << 3); shape.int(this.closed ? 3 : 2); shape.part(4, geo.done());
      out.part(2, shape.done());
    }
    if (!out.at) return new Uint8Array(0);
    const layer = new Bytes(), all = new Bytes();
    layer.int(15 << 3); layer.int(2); layer.part(1, TEXT.encode(SHAPES_LAYER)); layer.raw(out.done());
    for (const name of names.keys()) layer.part(3, this.names[name]);
    for (const value of values.keys()) layer.part(4, valueBytes(this.values[value]));
    layer.int(5 << 3); layer.int(EXTENT);
    all.part(3, layer.done());
    return all.done().slice();
  }
}

/** what lies between lo and hi on one axis (geojson-vt clip.ts): a ring stays one, a line may fall into several */
function cut(p: readonly number[], lo: number, hi: number, axis: 0 | 1, closed: boolean): number[][] {
  const out: number[][] = [];
  let now: number[] = [];
  const cross = (i: number, at: number): void => {
    const t = (at - p[i + axis]) / (p[i + 3 + axis] - p[i + axis]), o = p[i + 1 - axis] + (p[i + 4 - axis] - p[i + 1 - axis]) * t;
    if (axis === 0) now.push(at, o, 1); else now.push(o, at, 1);
  };
  const end = p.length - 3;
  for (let i = 0; i < end; i += 3) {
    const a = p[i + axis], b = p[i + 3 + axis];
    let left = false;
    if (a < lo) { if (b > lo) cross(i, lo); } else if (a > hi) { if (b < hi) cross(i, hi); } else now.push(p[i], p[i + 1], p[i + 2]);
    if (b < lo && a >= lo) { cross(i, lo); left = true; }
    if (b > hi && a <= hi) { cross(i, hi); left = true; }
    if (!closed && left) { out.push(now); now = []; }
  }
  if (end >= 0 && p[end + axis] >= lo && p[end + axis] <= hi) now.push(p[end], p[end + 1], p[end + 2]);
  const last = now.length - 3;
  if (closed && last >= 3 && (now[last] !== now[0] || now[last + 1] !== now[1])) now.push(now[0], now[1], now[2]);
  if (now.length) out.push(now);
  return out;
}

/** the outer ring runs one way round, holes the other (geojson-vt tile.ts): it decides where a dash begins */
function wind(p: number[], outer: boolean): void {
  let area = 0;
  for (let i = 0, j = p.length - 2; i < p.length; j = i, i += 2) area += (p[i] - p[j]) * (p[i + 1] + p[j + 1]);
  if (area > 0 !== outer) return;
  for (let i = 0, j = p.length - 2; i < j; i += 2, j -= 2) {
    const x = p[i], y = p[i + 1];
    p[i] = p[j]; p[i + 1] = p[j + 1]; p[j] = x; p[j + 1] = y;
  }
}

interface ProtocolHost { addProtocol(name: string, load: (p: { url: string }) => Promise<{ data: Uint8Array }>): void }
const held = new Map<string, LeanShapes>(), hosts = new WeakSet<object>();
let edition = 0;

/** A map source that draws these shapes. `name` says whose they are; the shapes are let go of with dropShapes(name). */
export function shapesSource(maplibre: ProtocolHost, name: string, shapes: LeanShapes): { type: "vector"; tiles: string[]; minzoom: number; maxzoom: number } {
  if (!hosts.has(maplibre)) {
    hosts.add(maplibre);
    maplibre.addProtocol(SHAPES_SCHEME, async ({ url }) => {
      const m = /^vt-shapes:\/\/([^/]+)\/\d+\/(\d+)\/(\d+)\/(\d+)$/.exec(url), s = m && held.get(m[1]);
      return { data: s ? s.tile(+m[2], +m[3], +m[4]) : new Uint8Array(0) };
    });
  }
  held.set(name, shapes);
  return { type: "vector", tiles: [`${SHAPES_SCHEME}://${name}/${++edition}/{z}/{x}/{y}`], minzoom: 0, maxzoom: LAST_ZOOM };
}
export function dropShapes(name: string): void { held.delete(name); }
