// leanShapes — outlines that never change, held once instead of three times.
//
// WHY (owner 2026-12-29: "a giant load", about 1 GB in a tab). A list of shapes handed to MapLibre as GeoJSON is kept in
// the page, copied to a helper thread, and cut there into tiles that all stay. MEASURED on the test bench (map-speed/
// memory.md): the controlled airspace of the country, 187,000 corners, took 12 MB in the page and 44 in the helper.
//
// WHAT THIS DOES. The corners are kept in one block, on the map's own flat square and in steps of the finest dot of the
// last zoom (8 bytes each, 2 cm on the ground), with one number beside each: how far it stands out, which decides from
// which zoom on it is drawn. A map tile is cut from that block when MapLibre asks for it, over a protocol of its own, as
// the .pmtiles layers do it, and in a helper of its own (shapesWorker.ts), so a fast zoom never waits for the cutting.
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

export type ShapeProps = Record<string, unknown>;
export interface Shape { props: ShapeProps; /** rings of a polygon or lines, [lon, lat] each */ rings: ReadonlyArray<ReadonlyArray<ReadonlyArray<number>>> }

/** GeoJSON lines as shapes (the rest of a file's features is left out) */
export function lineShapes(features: ReadonlyArray<{ properties?: unknown; geometry?: unknown }>): Shape[] {
  const out: Shape[] = [];
  for (const f of features) {
    const g = f.geometry as { type?: string; coordinates?: unknown } | null | undefined, props = (f.properties ?? {}) as ShapeProps;
    if (g?.type === "LineString") out.push({ props, rings: [g.coordinates as Shape["rings"][number]] });
    else if (g?.type === "MultiLineString") out.push({ props, rings: g.coordinates as Shape["rings"] });
  }
  return out;
}

export const projectX = (x: number): number => x / 360 + 0.5;
export const projectY = (y: number): number => {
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

/** steps across the world: a dot of a tile at the last zoom */
const FINEST = EXTENT * 2 ** LAST_ZOOM;

/** Bytes that grow. */
export class Bytes {
  buf = new Uint8Array(64); at = 0;
  room(n: number): void { if (this.at + n > this.buf.length) { const b = new Uint8Array(Math.max(this.buf.length * 2, this.at + n)); b.set(this.buf.subarray(0, this.at)); this.buf = b; } }
  int(v: number): void { if (this.at + 5 > this.buf.length) this.room(5); while (v > 127) { this.buf[this.at++] = (v & 127) | 128; v >>>= 7; } this.buf[this.at++] = v; }
  zig(v: number): void { this.int(((v << 1) ^ (v >> 31)) >>> 0); }
  raw(b: Uint8Array): void { this.room(b.length); this.buf.set(b, this.at); this.at += b.length; }
  /** field `tag` holding these bytes */
  part(tag: number, b: Uint8Array): void { this.int((tag << 3) | 2); this.int(b.length); this.raw(b); }
  /** the same for bytes still being written: thousands of short ones a tile, so by hand and without a view of each */
  hold(tag: number, b: Bytes): void {
    const n = b.at, from = b.buf;
    this.int((tag << 3) | 2); this.int(n); this.room(n);
    if (n > 2000) this.buf.set(b.done(), this.at); else for (let i = 0, to = this.buf, at = this.at; i < n; i++) to[at + i] = from[i];
    this.at += n;
  }
  done(): Uint8Array { return this.buf.subarray(0, this.at); }
}
const TEXT = new TextEncoder();

/** a tag as a tile holds it; a list or an object as its JSON, as MapLibre writes it into the tiles of a GeoJSON source */
export type Value = string | number | boolean;
const asValue = (v: unknown): Value => (typeof v === "string" || typeof v === "number" || typeof v === "boolean" ? v : JSON.stringify(v));

function valueBytes(v: Value): Uint8Array {
  const b = new Bytes();
  if (typeof v === "string") b.part(1, TEXT.encode(v));
  else if (typeof v === "boolean") { b.int(7 << 3); b.int(v ? 1 : 0); }
  else if (Number.isInteger(v) && v >= 0 && v < 2 ** 31) { b.int(5 << 3); b.int(v); }
  else { b.int((3 << 3) | 1); b.raw(new Uint8Array(new Float64Array([v]).buffer)); }
  return b.done();
}

/** Names and values by number while a list is read, and the tags of its shapes as pairs of those numbers. */
export class TagList {
  private readonly nameNo = new Map<string, number>(); private readonly valueNo = new Map<Value, number>(); private readonly pairs: number[] = [];
  /** the tags of the next shape; where they start */
  add(props: ShapeProps): number {
    const at = this.pairs.length;
    for (const [name, v] of Object.entries(props)) {
      if (v == null) continue;
      const value = asValue(v);
      if (!this.nameNo.has(name)) this.nameNo.set(name, this.nameNo.size);
      if (!this.valueNo.has(value)) this.valueNo.set(value, this.valueNo.size);
      this.pairs.push(this.nameNo.get(name)!, this.valueNo.get(value)!);
    }
    return at;
  }
  get length(): number { return this.pairs.length; }
  get tags(): Uint32Array { return Uint32Array.from(this.pairs); }
  get names(): Uint8Array[] { return [...this.nameNo.keys()].map((n) => TEXT.encode(n)); }
  get values(): Value[] { return [...this.valueNo.keys()]; }
}

/** One layer of a map tile as it is written: its shapes, and the names and values they use, each once. */
export class TileLayer {
  private readonly out = new Bytes(); private readonly shape = new Bytes(); private readonly told = new Bytes();
  private readonly used: number[] = []; private readonly usedValues: number[] = []; private readonly nameNo: Int32Array; private readonly valueNo: Int32Array;
  constructor(private readonly names: Uint8Array[], private readonly values: Value[]) { this.nameNo = new Int32Array(names.length).fill(-1); this.valueNo = new Int32Array(values.length).fill(-1); }
  /** a shape: its tags from `at` to `to`, what it is (1 point, 2 line, 3 polygon) and its corners */
  add(tags: Uint32Array, at: number, to: number, kind: 1 | 2 | 3, geo: Bytes): void {
    const { told, shape, nameNo, valueNo } = this;
    shape.at = told.at = 0;
    for (let t = at; t < to; t += 2) {
      const name = tags[t], value = tags[t + 1];
      if (nameNo[name] < 0) nameNo[name] = this.used.push(name) - 1;
      if (valueNo[value] < 0) valueNo[value] = this.usedValues.push(value) - 1;
      told.int(nameNo[name]); told.int(valueNo[value]);
    }
    shape.hold(2, told); shape.int(3 << 3); shape.int(kind); shape.hold(4, geo);
    this.out.hold(2, shape);
  }
  /** the tile, empty when nothing was added */
  done(): Uint8Array {
    if (!this.out.at) return new Uint8Array(0);
    const layer = new Bytes(), all = new Bytes();
    layer.int(15 << 3); layer.int(2); layer.part(1, TEXT.encode(SHAPES_LAYER)); layer.raw(this.out.done());
    for (const name of this.used) layer.part(3, this.names[name]);
    for (const value of this.usedValues) layer.part(4, valueBytes(this.values[value]));
    layer.int(5 << 3); layer.int(EXTENT);
    all.part(3, layer.done());
    return all.done().slice();
  }
}

/** all that LeanShapes holds, to move it to the helper without a copy */
export interface LeanParts { corners: Int32Array; weight: Float32Array; ringAt: Uint32Array; shapeAt: Uint32Array; size: Float64Array; box: Float64Array; tags: Uint32Array; tagAt: Uint32Array; names: Uint8Array[]; values: Value[]; count: number; closed: boolean }
/** what cuts map tiles, here or in the helper: LeanShapes, or something that makes its shapes as it goes (cameraCones.ts) */
export interface TileCutter<P extends object = object> { tile(z: number, x: number, y: number): Uint8Array; parts(): P }
const buffersOf = (p: object): ArrayBuffer[] => Object.values(p).filter((v) => ArrayBuffer.isView(v)).map((v: ArrayBufferView) => v.buffer as ArrayBuffer);

export class LeanShapes {
  /** corners as x, y from the middle of the flat world, in FINEST steps */
  private readonly corners: Int32Array;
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
  private readonly names: Uint8Array[];
  private readonly values: Value[];
  readonly count: number;

  constructor(shapes: readonly Shape[], readonly closed = true) {
    let rings = 0, n = 0;
    for (const s of shapes) for (const r of s.rings) { rings++; n += r.length; }
    this.count = shapes.length;
    this.corners = new Int32Array(n * 2);
    this.weight = new Float32Array(n);
    this.ringAt = new Uint32Array(rings + 1);
    this.shapeAt = new Uint32Array(shapes.length + 1);
    this.size = new Float64Array(rings);
    this.box = new Float64Array(shapes.length * 4);
    this.tagAt = new Uint32Array(shapes.length + 1);
    const list = new TagList();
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
          this.corners[(at + j) * 2] = Math.round((x - 0.5) * FINEST); this.corners[(at + j) * 2 + 1] = Math.round((y - 0.5) * FINEST);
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
      this.tagAt[i] = list.add(s.props);
    });
    this.shapeAt[shapes.length] = ring; this.ringAt[ring] = at; this.tagAt[shapes.length] = list.length;
    this.tags = list.tags; this.names = list.names; this.values = list.values;
  }

  parts(): LeanParts {
    const { corners, weight, ringAt, shapeAt, size, box, tags, tagAt, names, values, count, closed } = this;
    return { corners, weight, ringAt, shapeAt, size, box, tags, tagAt, names, values, count, closed };
  }
  static from(p: LeanParts): LeanShapes { return Object.assign(Object.create(LeanShapes.prototype) as LeanShapes, p); }

  /** bytes it holds */
  get bytes(): number { return this.corners.byteLength + this.weight.byteLength + this.ringAt.byteLength + this.shapeAt.byteLength + this.size.byteLength + this.box.byteLength + this.tags.byteLength + this.tagAt.byteLength; }

  /** A map tile (Mapbox vector tile, one layer), empty where nothing is. */
  tile(z: number, x: number, y: number): Uint8Array {
    const z2 = 2 ** z, m = MARGIN / EXTENT, tol = z === LAST_ZOOM ? 0 : TOLERANCE / (z2 * EXTENT), weight = z === LAST_ZOOM ? -1 : tol * tol;
    const lo = [(x - m) / z2, (y - m) / z2], hi = [(x + 1 + m) / z2, (y + 1 + m) / z2], B = this.box, { corners, weight: weights, closed } = this;
    const layer = new TileLayer(this.names, this.values), geo = new Bytes(), pen: Pen = { x: 0, y: 0 };
    // a shape across the 180° line shows on both sides: the world's copies, in MapLibre's order
    for (const shift of [1, 0, -1]) for (let i = 0; i < this.count; i++) {
      const b = i * 4, x0 = B[b] + shift, x1 = B[b + 2] + shift;
      if (x1 < lo[0] || x0 >= hi[0] || B[b + 3] < lo[1] || B[b + 1] >= hi[1]) continue;
      const cutX = !(x0 >= lo[0] && x1 < hi[0]), cutY = !(B[b + 1] >= lo[1] && B[b + 3] < hi[1]);
      geo.at = 0;
      pen.x = pen.y = 0;
      for (let r = this.shapeAt[i]; r < this.shapeAt[i + 1]; r++) {
        if (tol > 0 && this.size[r] < (this.closed ? tol * tol : tol)) continue;
        const from = this.ringAt[r], to = this.ringAt[r + 1], outer = r === this.shapeAt[i];
        if (!cutX && !cutY) { // most shapes, on most tiles
          if (dots.length < (to - from) * 2) dots = new Float64Array((to - from) * 2);
          let n = 0;
          for (let c = from; c < to; c++) if (weights[c] > weight) { dots[n++] = corners[c * 2] / FINEST + 0.5 + shift; dots[n++] = corners[c * 2 + 1] / FINEST + 0.5; }
          draw(geo, pen, n, closed, outer, z2, x, y);
          continue;
        }
        const p: number[] = [];
        for (let c = from; c < to; c++) p.push(corners[c * 2] / FINEST + 0.5 + shift, corners[c * 2 + 1] / FINEST + 0.5, weights[c]);
        let parts = [p];
        if (cutX) parts = parts.flatMap((q) => cut(q, lo[0], hi[0], 0, closed));
        if (cutY) parts = parts.flatMap((q) => cut(q, lo[1], hi[1], 1, closed));
        for (const q of parts) {
          if (dots.length < q.length) dots = new Float64Array(q.length);
          let n = 0;
          for (let k = 0; k < q.length; k += 3) if (q[k + 2] > weight) { dots[n++] = q[k]; dots[n++] = q[k + 1]; }
          draw(geo, pen, n, closed, outer, z2, x, y);
        }
      }
      if (geo.at) layer.add(this.tags, this.tagAt[i], this.tagAt[i + 1], closed ? 3 : 2, geo);
    }
    return layer.done();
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

/** where the last dot stood: a tile gives each as steps from the one before */
interface Pen { x: number; y: number }
/** the ring or line in hand, x and y by turns */
let dots = new Float64Array(1024);

/** Writes the first `len` numbers of `dots` as one ring or line of tile z/x/y (z2 tiles a side). */
function draw(geo: Bytes, pen: Pen, len: number, closed: boolean, outer: boolean, z2: number, x: number, y: number): void {
  const n = len / 2 - (closed ? 1 : 0), d = dots; // a ring's last corner is its first: the tile says "close"
  if (n < (closed ? 1 : 2)) return; // a ring too small to see stays: a tap still finds it, as before
  // the outer ring runs one way round, holes the other (geojson-vt tile.ts): it decides where a dash begins
  let area = 0;
  if (closed) for (let i = 0, j = len - 2; i < len; j = i, i += 2) area += (d[i] - d[j]) * (d[i + 1] + d[j + 1]);
  const back = closed && area > 0 === outer;
  for (let k = 0; k < n; k++) {
    const at = back ? len - 2 - k * 2 : k * 2, X = Math.round(EXTENT * (d[at] * z2 - x)), Y = Math.round(EXTENT * (d[at + 1] * z2 - y));
    if (k === 0) geo.int((1 << 3) | 1); else if (k === 1) geo.int(((n - 1) << 3) | 2);
    geo.zig(X - pen.x); geo.zig(Y - pen.y); pen.x = X; pen.y = Y;
  }
  if (closed) geo.int((1 << 3) | 7);
}

interface ProtocolHost { addProtocol(name: string, load: (p: { url: string }, stop?: AbortController) => Promise<{ data: Uint8Array | ArrayBuffer }>): void }
/** what the page and the helper (shapesWorker.ts) say to each other */
export type ToHelper = { take: string; parts: object } | { drop: string } | { cut: string; id: number; z: number; x: number; y: number };
export type FromHelper = { ready: true } | { id: number; data: ArrayBuffer };

const held = new Map<string, TileCutter | "helper">(), hosts = new WeakSet<object>(), waiting = new Map<number, (d: ArrayBuffer) => void>();
let edition = 0, asked = 0, helper: Worker | null = null, ready = false;

/** The helper cuts the tiles away from the page. Until it says it is there the page cuts them, and goes on if it never comes. */
function callHelper(start: () => Worker): void {
  if (helper) return;
  try { helper = start(); } catch { return; }
  helper.onmessage = ({ data }: MessageEvent<FromHelper>) => {
    if ("ready" in data) { ready = true; for (const [name, s] of held) if (s !== "helper") handOver(name, s); return; }
    waiting.get(data.id)?.(data.data);
    waiting.delete(data.id);
  };
}
function handOver(name: string, s: TileCutter): void {
  const parts = s.parts();
  helper!.postMessage({ take: name, parts } satisfies ToHelper, buffersOf(parts));
  held.set(name, "helper");
}

/** Teaches a map library the address of these tiles, once. */
export function serveShapes(maplibre: ProtocolHost): void {
  if (hosts.has(maplibre)) return;
  hosts.add(maplibre);
  maplibre.addProtocol(SHAPES_SCHEME, async ({ url }) => {
    const m = /^vt-shapes:\/\/([^/]+)\/\d+\/(\d+)\/(\d+)\/(\d+)$/.exec(url), s = m && held.get(m[1]);
    if (!s) return { data: new Uint8Array(0) };
    if (s !== "helper") return { data: s.tile(+m[2], +m[3], +m[4]) };
    const id = ++asked;
    return { data: await new Promise<ArrayBuffer>((done) => { waiting.set(id, done); helper!.postMessage({ cut: m[1], id, z: +m[2], x: +m[3], y: +m[4] } satisfies ToHelper); }) };
  });
}

/** A map source that draws these shapes (once serveShapes was called). `name` says whose they are; dropShapes(name) lets go of them. */
export function shapesSource(name: string, shapes: TileCutter,
  start = (): Worker => new Worker(new URL("./shapesWorker.ts", import.meta.url), { type: "module" })): { type: "vector"; tiles: string[]; minzoom: number; maxzoom: number } {
  callHelper(start);
  if (ready) handOver(name, shapes); else held.set(name, shapes);
  return { type: "vector", tiles: [`${SHAPES_SCHEME}://${name}/${++edition}/{z}/{x}/{y}`], minzoom: 0, maxzoom: LAST_ZOOM };
}
export function dropShapes(name: string): void {
  if (held.get(name) === "helper") helper!.postMessage({ drop: name } satisfies ToHelper);
  held.delete(name);
}

/** The helper's side: what it does with a message, and what it answers. */
export function helperSide(answer: (m: FromHelper, move: ArrayBuffer[]) => void, from = (parts: object): TileCutter => LeanShapes.from(parts as LeanParts)): (m: ToHelper) => void {
  const mine = new Map<string, TileCutter>();
  answer({ ready: true }, []);
  return (m) => {
    if ("take" in m) mine.set(m.take, from(m.parts));
    else if ("drop" in m) mine.delete(m.drop);
    else {
      let data = new ArrayBuffer(0);
      try { data = (mine.get(m.cut)?.tile(m.z, m.x, m.y).buffer as ArrayBuffer | undefined) ?? data; } catch { /* an empty tile, rather than one the map waits for for ever */ }
      answer({ id: m.id, data }, [data]);
    }
  };
}
