// labelMatch — when new tiles arrive, their labels and icons find the ones already on the map without stopping it.
//
// WHY (2026-12-28: single frames of half a second and more on a fast zoom out with
// 70 layers on). Every label and icon of a new tile is compared with those of the
// tiles already there, above and below it, so that one place keeps one number: it
// decides what fades and what stays. MapLibre makes an object per symbol per
// compared tile, looks at every symbol even where the other tile covers a small
// corner, and sorts what it finds as text. A zoom out brings the widest tiles, with
// the most symbols, and they meet the most tiles: 20,000 power plants took 88 ms on
// the test bench for one layer and one zoom level, in one piece, inside a frame.
//
// WHAT THIS DOES. The same comparison on plain numbers. A symbol outside the other
// tile's square is passed over at once, and many symbols of one name are kept by
// square, so only neighbors are looked at.
//
// A NUMBER IS USED AGAIN. MapLibre only counts up. After a while in the map the
// numbers run into the hundreds of thousands with few in use, and the browser then
// keeps every list that goes by number as a slow look-up table: the end of a round
// of label placement, one piece of work, took 100 ms for 50,000 labels, and 28 with
// numbers that stay small. So a number goes to a new symbol once no tile holds it
// and the label placement has nothing left of it (no fade under way).
//
// THE SAME PAIRS. Two symbols share a number exactly where MapLibre would let them,
// also where several fit (its order between them is kept, odd as it is: above 128 of
// a name the order of their positions written as text). labelMatch.test.ts runs both
// side by side. It reads MapLibre internals, pinned there; if one is missing the map
// behaves as stock.

type Restore = () => void;
const none: Restore = () => undefined;

/** MapLibre: positions to a grid of about 4 px, 256 squares a tile side; above MANY of one name it searches an index */
const EXTENT = 8192, ROUND = 512 / EXTENT / 2, SIDE = EXTENT * ROUND, MANY = 128;
/** our own squares: 8 of those grid steps wide, 32 a side */
const BITS = 3, SQUARES = SIDE >> BITS;
/** more than any asText */
const TEXTS = 2 ** 27;
/** The symbols of one name by the grid point they stand on: the points, where each one's symbols start in `list`
 *  (places in the group, in the order of their text), and in this round of matching the first that may be free. */
interface Points { at: Int32Array; from: Int32Array; list: Int32Array; next: Int32Array; round: number }
let rounds = 0;

/** A number whose order is that of `i` written as text: "1" < "10" < "100" < "11" < "2". For i below 10 million. */
export function asText(i: number): number {
  return i < 10 ? i * 8e6 : i < 100 ? i * 8e5 + 1 : i < 1000 ? i * 8e4 + 2 : i < 10_000 ? i * 8000 + 3 : i < 100_000 ? i * 800 + 4 : i < 1_000_000 ? i * 80 + 5 : i * 8 + 6;
}

interface TileId { overscaledZ: number; key: string; canonical: { x: number; y: number; z: number }; isChildOf(o: TileId): boolean; scaledTo(z: number): TileId }
/** one symbol each `bytesPerElement` bytes: anchor at +0 and +2, name at +16, its number at +48 (array_types.g.ts) */
export interface Symbols { length: number; bytesPerElement: number; int16: Int16Array; uint16: Uint16Array; uint32: Uint32Array }
interface Bucket { symbolInstances: Symbols; bucketInstanceId: number }
interface Numbers { generate(): number }
interface LayerIndex {
  indexes: Record<string, Record<string, TileSymbols>>;
  usedCrossTileIDs: Record<string, unknown>;
  addBucket(id: TileId, bucket: Bucket, numbers: Numbers): boolean;
  removeBucketCrossTileIDs(zoom: string | number, removed: TileSymbols): void;
}
interface Index { layerIndexes?: Record<string, LayerIndex>; addLayer?(layer: { id: string }, tiles: unknown[], lng: number): boolean; pruneUnusedLayers?(used: string[]): void }
/** what a round of label placement keeps by number */
type Round = Partial<Record<"placements" | "opacities" | "variableOffsets" | "placedOrientations", Record<number, unknown>>>;
interface Style { crossTileSymbolIndex?: Index; placement?: Round; pauseablePlacement?: { placement?: Round } }

/** The symbols of one tile, by name, then by square. */
export class TileSymbols {
  /** the group of a name */
  private groups = new Map<number, number>();
  /** where each group starts; one more at the end */
  private from: Int32Array;
  private x: Uint8Array; private y: Uint8Array;
  readonly numbers: Uint32Array;
  /** for a group of many: where each square's symbols start in `bySquare`, and their places in the group */
  private squares: (Int32Array | undefined)[] = [];
  private bySquare: (Int32Array | undefined)[] = [];
  /** for a group of many: its symbols by grid point */
  private points: (Points | undefined)[] = [];
  tileID: TileId; bucketInstanceId: number;

  constructor(tileID: TileId, s: Symbols, bucketInstanceId: number) {
    this.tileID = tileID; this.bucketInstanceId = bucketInstanceId;
    const n = s.length, step2 = s.bytesPerElement >> 1, step4 = s.bytesPerElement >> 2, group = new Int32Array(n), count: number[] = [];
    let name = -1, g = 0;
    for (let i = 0, p = 8; i < n; i++, p += step2) {
      const k = s.uint16[p];
      if (k !== name) { name = k; const known = this.groups.get(k); if (known === undefined) { g = count.length; this.groups.set(k, g); count.push(0); } else g = known; }
      group[i] = g; count[g]++;
    }
    this.from = new Int32Array(count.length + 1);
    for (let i = 0; i < count.length; i++) this.from[i + 1] = this.from[i] + count[i];
    const at = this.from.slice();
    this.x = new Uint8Array(n); this.y = new Uint8Array(n); this.numbers = new Uint32Array(n);
    for (let i = 0, p = 0, q = 12; i < n; i++, p += step2, q += step4) {
      const o = at[group[i]]++;
      this.x[o] = Math.floor(s.int16[p] * ROUND); this.y[o] = Math.floor(s.int16[p + 1] * ROUND); this.numbers[o] = s.uint32[q];
    }
  }

  private bySquares(g: number): Int32Array {
    const known = this.squares[g];
    if (known) return known;
    const a = this.from[g], n = this.from[g + 1] - a, start = new Int32Array(SQUARES * SQUARES + 1), list = new Int32Array(n);
    for (let i = 0; i < n; i++) start[(this.y[a + i] >> BITS) * SQUARES + (this.x[a + i] >> BITS) + 1]++;
    for (let i = 0; i < SQUARES * SQUARES; i++) start[i + 1] += start[i];
    const at = start.slice();
    for (let i = 0; i < n; i++) list[at[(this.y[a + i] >> BITS) * SQUARES + (this.x[a + i] >> BITS)]++] = i;
    this.bySquare[g] = list;
    return this.squares[g] = start;
  }

  private byPoints(g: number): Points {
    const a = this.from[g], n = this.from[g + 1] - a, sorted = new Float64Array(n), at: number[] = [], from: number[] = [], list = new Int32Array(n);
    for (let i = 0; i < n; i++) sorted[i] = (this.y[a + i] * SIDE + this.x[a + i]) * TEXTS + asText(i);
    sorted.sort();
    for (let i = 0, last = -1; i < n; i++) {
      const point = Math.floor(sorted[i] / TEXTS), t = sorted[i] - point * TEXTS, digits = t % 8;
      if (point !== last) { at.push(point); from.push(i); last = point; }
      list[i] = (t - digits) / 8 / 10 ** (6 - digits);
    }
    from.push(n);
    return this.points[g] = { at: Int32Array.from(at), from: Int32Array.from(from), list, next: new Int32Array(at.length), round: -1 };
  }

  /** Give the symbols of a new tile that have no number yet the number of the symbol here at the same place. */
  match(s: Symbols, id: TileId, used: Set<number>): void {
    const here = this.tileID.canonical, there = id.canonical, scale = ROUND / Math.pow(2, there.z - here.z);
    const near = here.z < there.z ? 1 : Math.pow(2, here.z - there.z), dx = there.x * EXTENT * scale - here.x * SIDE, dy = there.y * EXTENT * scale - here.y * SIDE;
    const step2 = s.bytesPerElement >> 1, step4 = s.bytesPerElement >> 2, { int16, uint16, uint32 } = s, { x: xs, y: ys, numbers } = this, most = SIDE - 1 + near;
    const round = ++rounds;
    let name = -1, g: number | undefined;
    for (let i = 0, p = 0, q = 12; i < s.length; i++, p += step2, q += step4) {
      if (uint32[q]) continue;
      const x = Math.floor(int16[p] * scale + dx), y = Math.floor(int16[p + 1] * scale + dy);
      if (x < -near || y < -near || x > most || y > most) continue; // outside this tile
      const k = uint16[p + 8];
      if (k !== name) { name = k; g = this.groups.get(k); }
      if (g === undefined) continue;
      const a = this.from[g], b = this.from[g + 1];
      let found = -1;
      if (b - a <= MANY) {
        for (let o = a; o < b; o++) if (Math.abs(xs[o] - x) <= near && Math.abs(ys[o] - y) <= near && !used.has(numbers[o])) { found = o; break; }
      } else if (there.z - here.z > 2 && b - a > 512) {
        // A wide tile holds the whole country's symbols on a few hundred grid points. Squares 8 points wide were still hundreds
        // of candidates for each symbol, most of them taken (14,000 power plants: 50 ms for one new tile). By point, in the
        // order of their text, only the first that is free counts; a number is only taken in here, never given back, so
        // where that search stood is where it goes on.
        const pts = this.points[g] ?? this.byPoints(g), { at, from, list, next } = pts, x0 = Math.max(0, x - near), x1 = Math.min(SIDE - 1, x + near), y1 = Math.min(SIDE - 1, y + near);
        if (pts.round !== round) { pts.round = round; next.set(from.subarray(0, next.length)); }
        let best = Infinity;
        for (let row = Math.max(0, y - near); row <= y1; row++) {
          const first = row * SIDE + x0, last = row * SIDE + x1;
          let lo = 0, hi = at.length;
          while (lo < hi) { const mid = (lo + hi) >> 1; if (at[mid] < first) lo = mid + 1; else hi = mid; }
          for (; lo < at.length && at[lo] <= last; lo++) {
            const end = from[lo + 1];
            let c = next[lo];
            while (c < end && used.has(numbers[a + list[c]])) c++;
            next[lo] = c;
            if (c === end) continue;
            const t = asText(list[c]);
            if (t < best) { best = t; found = a + list[c]; }
          }
        }
      } else {
        let best = Infinity;
        const start = this.bySquares(g), list = this.bySquare[g]!;
        const x0 = Math.max(0, x - near) >> BITS, x1 = Math.min(SIDE - 1, x + near) >> BITS, y1 = Math.min(SIDE - 1, y + near) >> BITS;
        for (let row = Math.max(0, y - near) >> BITS; row <= y1; row++) for (let c = start[row * SQUARES + x0], end = start[row * SQUARES + x1 + 1]; c < end; c++) {
          const o = a + list[c];
          if (Math.abs(xs[o] - x) > near || Math.abs(ys[o] - y) > near || used.has(numbers[o])) continue;
          const t = asText(o - a);
          if (t < best) { best = t; found = o; }
        }
      }
      if (found >= 0) { used.add(numbers[found]); uint32[q] = numbers[found]; }
    }
  }
}

/** The numbers of one map: how many tiles hold each, and those that can be given again. */
export class NumberPool {
  private held = new Uint16Array(1024);
  /** held by no tile: since the round that is being placed, before it, and looked at since the last round ended */
  private fresh: number[] = []; private rest: number[] = []; private tried: number[] = [];
  private ended: unknown = null; private placing: unknown = null;
  private style: () => Style | undefined;
  constructor(style: () => Style | undefined) { this.style = style; }
  hold(numbers: Uint32Array): void {
    for (let i = 0; i < numbers.length; i++) {
      const n = numbers[i];
      if (n >= this.held.length) { const more = new Uint16Array(Math.max(n + 1, this.held.length * 2)); more.set(this.held); this.held = more; }
      this.held[n]++;
    }
  }
  letGo(numbers: Uint32Array): void { this.look(); for (let i = 0; i < numbers.length; i++) if (--this.held[numbers[i]] === 0) this.fresh.push(numbers[i]); }
  /** Has a round ended (fades may have too), or a new one begun (nothing of an older tile is left to be placed)? */
  private look(): Style | undefined {
    const st = this.style(), next = st?.pauseablePlacement?.placement;
    if (st?.placement !== this.ended) { this.ended = st?.placement; this.rest = this.tried.concat(this.rest); this.tried = []; }
    if (next !== this.placing) { this.placing = next; this.rest = this.rest.concat(this.fresh); this.fresh = []; }
    return st;
  }
  /** A number nobody has, or a new one. */
  take(fresh: Numbers): number {
    const st = this.look(), now = st?.placement, next = st?.pauseablePlacement?.placement;
    if (now) while (this.rest.length) {
      const n = this.rest.pop()!;
      if (this.held[n]) continue; // held again since; it comes back when that tile goes
      if (keeps(now, n) || (next && next !== now && keeps(next, n))) this.tried.push(n); else return n;
    }
    return fresh.generate();
  }
}
const keeps = (r: Round, n: number): boolean => !!(r.opacities?.[n] || r.placements?.[n] || r.variableOffsets?.[n] || r.placedOrientations?.[n]);

const pools = new WeakMap<LayerIndex, NumberPool>();

function usedAt(index: LayerIndex, zoom: string | number): Set<number> {
  const u = index.usedCrossTileIDs[zoom];
  return u instanceof Set ? u as Set<number> : index.usedCrossTileIDs[zoom] = new Set<number>();
}

const unused = (index: LayerIndex, zoom: string | number, n: Uint32Array) => { const used = usedAt(index, zoom); for (let i = 0; i < n.length; i++) used.delete(n[i]); };
const remove: LayerIndex["removeBucketCrossTileIDs"] = function (this: LayerIndex, zoom, removed) { unused(this, zoom, removed.numbers); pools.get(this)?.letGo(removed.numbers); };

/** MapLibre's addBucket, step for step. */
const adding = (pool: NumberPool): LayerIndex["addBucket"] => function (this: LayerIndex, id, bucket, gen) {
  if (!pools.has(this)) pools.set(this, pool);
  const z = id.overscaledZ, was = this.indexes[z]?.[id.key], s = bucket.symbolInstances;
  if (was) {
    if (was.bucketInstanceId === bucket.bucketInstanceId) return false;
    unused(this, z, was.numbers);
  }
  const step = s.bytesPerElement >> 2, end = s.length * step;
  for (let q = 12; q < end; q += step) s.uint32[q] = 0;
  const used = usedAt(this, z);
  for (const zoom in this.indexes) {
    const tiles = this.indexes[zoom];
    if (Number(zoom) > z) { for (const key in tiles) if (tiles[key].tileID.isChildOf(id)) tiles[key].match(s, id, used); }
    else tiles[id.scaledTo(Number(zoom)).key]?.match(s, id, used);
  }
  for (let q = 12; q < end; q += step) if (!s.uint32[q]) { const n = pool.take(gen); s.uint32[q] = n; used.add(n); }
  const tile = (this.indexes[z] ??= {})[id.key] = new TileSymbols(id, s, bucket.bucketInstanceId);
  pool.hold(tile.numbers);
  if (was) pool.letGo(was.numbers);
  return true;
};

/** Call before the map has labels; with labels there already, they get new numbers once. Returns undo. */
export function installLabelMatch(map: unknown): Restore {
  const m = map as { style?: Style } | null, index = m?.style?.crossTileSymbolIndex;
  if (!index || typeof index.addLayer !== "function" || !index.layerIndexes) return none;
  // MapLibre's class for one layer, from a layer without tiles
  const probe = "vt-label-match";
  index.addLayer({ id: probe }, [], 0);
  const one = index.layerIndexes[probe], proto = one && Object.getPrototypeOf(one) as LayerIndex;
  delete index.layerIndexes[probe];
  if (!one || !one.indexes || !one.usedCrossTileIDs || typeof proto.addBucket !== "function" || typeof proto.removeBucketCrossTileIDs !== "function") return none;
  const { addBucket, removeBucketCrossTileIDs } = proto, prune = index.pruneUnusedLayers;
  const forget = () => { for (const l of Object.values(index.layerIndexes!)) { l.indexes = {}; l.usedCrossTileIDs = {}; } };
  forget();
  const pool = new NumberPool(() => (m?.style?.crossTileSymbolIndex === index ? m.style : undefined)), add = adding(pool); // another style counts for itself: only new numbers
  proto.addBucket = add; proto.removeBucketCrossTileIDs = remove;
  const known = new Map<string, LayerIndex>();
  const pruning = function (this: Index, used: string[]): void { // a layer taken off the map
    for (const id in this.layerIndexes) if (!known.has(id)) known.set(id, this.layerIndexes[id]);
    prune!.call(this, used);
    for (const [id, l] of known) if (this.layerIndexes?.[id] !== l) { known.delete(id); for (const z in l.indexes) for (const key in l.indexes[z]) if (pools.has(l)) pool.letGo(l.indexes[z][key].numbers); }
  };
  if (typeof prune === "function") index.pruneUnusedLayers = pruning;
  return () => {
    if (index.pruneUnusedLayers === pruning) index.pruneUnusedLayers = prune;
    if (proto.addBucket === add) { proto.addBucket = addBucket; proto.removeBucketCrossTileIDs = removeBucketCrossTileIDs; forget(); }
  };
}
