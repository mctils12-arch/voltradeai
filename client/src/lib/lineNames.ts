// lineNames — names along roads, rails and rivers, in the same places, for a fraction of the work.
//
// WHY (owner on a call, 2026-12-28: "if they're static and they don't move, then
// why redraw them?"). Road names were the dearest layer on the map: 27 ms of one
// frame on the owner's laptop on a slow moment, rail names 18. A name along a line is
// flat on the ground, but MapLibre works out the place of every letter again on
// every frame: several objects a letter, and with 3D terrain the height of the
// ground at each bend, which it then throws away, because a letter's place in the
// ground's own plane has no height.
//
// WHAT THIS DOES. The same arithmetic in the same order, on plain numbers in one
// loop, without the heights that are thrown away. What does depend on the camera
// (is the name in view, how far, which way up) is still asked of MapLibre: three
// points a name. The numbers it hands to the graphics chip are MapLibre's own to the
// last bit; lineNames.test.ts compares them.
//
// While the camera stands still and the same names show, nothing is worked out or
// sent again: planes moving over a still map cost the names nothing.
//
// Names set off beside their line, or that can be written top to bottom, go the
// ordinary way. It reads MapLibre internals, pinned by the test; if one is missing
// the map behaves as stock.

type Restore = () => void;
const none: Restore = () => undefined;
const EXTENT = 8192;

interface Numbers { length: number; clear(): void; resize(n: number): void; float32: Float32Array }
interface Placed { length: number; int16: Int16Array; uint16: Uint16Array; uint32: Uint32Array; float32: Float32Array; uint8: Uint8Array }
interface SizeData { kind: "constant" | "source" | "camera" | "composite" }
interface Buffers { placedSymbolArray: Placed; dynamicLayoutVertexArray: Numbers; dynamicLayoutVertexBuffer: { updateData(a: Numbers): void }; segments: { get(): unknown[] }; hasVisibleVertices: boolean }
export interface LineBucket { text?: Buffers; icon?: Buffers; textSizeData: SizeData; iconSizeData: SizeData; lineVertexArray: { int16: Int16Array }; glyphOffsetArray: { float32: Float32Array } }
interface Projected { point: { x: number; y: number }; signedDistanceFromCamera: number }
type Height = ((x: number, y: number) => number) | null;
export interface TransformLike {
  zoom: number; width: number; height: number; cameraToCenterDistance: number;
  projectTileCoordinates(x: number, y: number, id: unknown, height: Height): Projected;
  getPitchedTextCorrection(x: number, y: number, id: unknown): number;
}
interface CoordLike { overscaledZ: number; toUnwrapped(): unknown }
interface TileLike { tileID: CoordLike; tileSize: number; getBucket(layer: LayerLike): LineBucket | undefined }
interface Values { get(name: string): unknown }
interface LayerLike { id: string; layout: Values; paint: Values }
interface PainterLike {
  width: number; height: number; renderPass?: string; transform: TransformLike;
  style: { map: { terrain?: { getElevation(c: CoordLike, x: number, y: number): number } | null } };
  drawFunctions?: { symbol?(p: PainterLike, tm: { getTile(c: CoordLike): TileLike }, layer: LayerLike, coords: CoordLike[], ...rest: unknown[]): void };
}

/** The size of a name's letters at this zoom, by MapLibre's rules (symbol_size.ts). */
export interface ZoomSize { uSize: number; uSizeT: number }
const PACK = 128;

const HIDDEN = -Infinity;
/** One way along a line, from the middle of a name: where each piece starts, how far on, how long, which way. */
interface Way { n: number; x: Float64Array; y: Float64Array; dx: Float64Array; dy: Float64Array; gone: Float64Array; len: Float64Array; turn: Float64Array }
const way = (n = 256): Way => ({ n: 0, x: new Float64Array(n), y: new Float64Array(n), dx: new Float64Array(n), dy: new Float64Array(n), gone: new Float64Array(n), len: new Float64Array(n), turn: new Float64Array(n) });
let ahead = way(), behind = way();

const plain = new WeakMap<Placed, boolean>();
/** No name in it is set off beside its line or can be written top to bottom. Settled once: the worker made it. */
function straightOnly(p: Placed): boolean {
  let ok = plain.get(p);
  if (ok === undefined) {
    ok = true;
    for (let i = 0; i < p.length && ok; i++) { const mode = p.uint8[i * 48 + 36]; ok = p.float32[i * 12 + 8] === 0 && mode !== 1 && mode !== 2; }
    plain.set(p, ok);
  }
  return ok;
}

export interface LineView { transform: TransformLike; id: unknown; scale: number; size: ZoomSize; clipX: number; clipY: number; keepUpright: boolean; height: Height }

/** MapLibre's updateLineLabels() for names flat on the ground. False: this one goes the ordinary way. */
export function placeLineNames(bucket: LineBucket, isText: boolean, v: LineView): boolean {
  const buffers = isText ? bucket.text : bucket.icon;
  if (!buffers || !straightOnly(buffers.placedSymbolArray)) return false;
  const { placedSymbolArray: sy, dynamicLayoutVertexArray: arr } = buffers, { transform: tr, id, size } = v;
  const kind = (isText ? bucket.textSizeData : bucket.iconSizeData).kind;
  const line = bucket.lineVertexArray.int16, off = bucket.glyphOffsetArray.float32, aspect = tr.width / tr.height;
  // the label plane's matrix and its inverse, rounded as MapLibre's are
  const k = Math.fround(v.scale), back = Math.fround(k * (1 / (k * k)));
  let total = 0;
  for (let s = 0; s < sy.length; s++) total += sy.uint16[s * 24 + 3];
  arr.clear(); arr.resize(total * 4);
  const out = arr.float32;
  let o = 0;

  // where the letter stands and which way it looks, set by letter()
  let px = 0, py = 0, pa = 0;
  let ax = 0, ay = 0, from = 0, to = 0, segment = 0, shiftX = 0;
  /** One letter along the line, `offset` from the middle of its name. False when the line is too short. */
  const letter = (offset: number, flip: boolean): boolean => {
    const at = flip ? offset - shiftX : offset + shiftX, onward = at > 0 !== flip, want = Math.abs(at), w = onward ? ahead : behind;
    let p = 0;
    for (; ; p++) {
      if (p === w.n) { // a piece no letter has reached yet
        const i = onward ? from + segment + 1 + p : from + segment - p;
        if (i < from || i >= to) return false;
        const x0 = p ? w.x[p - 1] : ax, y0 = p ? w.y[p - 1] : ay, x1 = k * line[i * 3], y1 = k * line[i * 3 + 1], dx = x1 - x0, dy = y1 - y0;
        w.x[p] = x1; w.y[p] = y1; w.dx[p] = dx; w.dy[p] = dy; w.gone[p] = p ? w.gone[p - 1] + w.len[p - 1] : 0; w.len[p] = Math.sqrt(dx * dx + dy * dy); w.turn[p] = Math.atan2(dy, dx); w.n++;
      }
      if (w.gone[p] + w.len[p] > want) break;
    }
    const t = (want - w.gone[p]) / w.len[p];
    px = w.dx[p] * t + (p ? w.x[p - 1] : ax); py = w.dy[p] * t + (p ? w.y[p - 1] : ay);
    pa = (flip ? Math.PI : 0) + (onward ? 0 : Math.PI) + w.turn[p];
    return true;
  };
  const put = (x: number, y: number, a: number) => {
    out[o] = out[o + 3] = out[o + 6] = out[o + 9] = x; out[o + 1] = out[o + 4] = out[o + 7] = out[o + 10] = y; out[o + 2] = out[o + 5] = out[o + 8] = out[o + 11] = a;
    o += 12;
  };
  const hide = (n: number) => { for (let c = n * 4; c > 0; c--) { out[o++] = HIDDEN; out[o++] = HIDDEN; out[o++] = 0; } };

  /** 0 placed, 1 the other way round, 2 no room */
  const place = (s: number, fontScale: number, flip: boolean): 0 | 1 | 2 => {
    const w = s * 24, first = sy.uint16[w + 2], n = sy.uint16[w + 3];
    if (n > 1) {
      if (!letter(fontScale * off[first], flip)) return 2;
      const x0 = px, y0 = py, a0 = pa;
      if (!letter(fontScale * off[first + n - 1], flip)) return 2;
      const x1 = px, y1 = py, a1 = pa;
      if (v.keepUpright && !flip && tr.projectTileCoordinates(back * x0, back * y0, id, v.height).point.x > tr.projectTileCoordinates(back * x1, back * y1, id, v.height).point.x) return 1;
      const start = o;
      put(x0, y0, a0);
      for (let g = first + 1; g < first + n - 1; g++) {
        if (!letter(fontScale * off[g], flip)) { o = start; return 2; }
        put(px, py, pa);
      }
      put(x1, y1, a1);
      return 0;
    }
    if (v.keepUpright && !flip) {
      const i = from + segment + 1, bx = k * line[i * 3], by = k * line[i * 3 + 1];
      if (tr.projectTileCoordinates(back * ax, back * ay, id, v.height).point.x > tr.projectTileCoordinates(back * bx, back * by, id, v.height).point.x) return 1;
    }
    if (!letter(fontScale * off[first], flip)) return 2;
    put(px, py, pa);
    return 0;
  };

  for (let s = 0; s < sy.length; s++) {
    const w = s * 24, q = s * 12, n = sy.uint16[w + 3];
    if (sy.uint8[s * 48 + 38]) { hide(n); continue; }
    const x = sy.int16[w], y = sy.int16[w + 1], anchor = tr.projectTileCoordinates(x, y, id, v.height);
    const { x: sx, y: sY } = anchor.point;
    if (!(sx >= -v.clipX && sx <= v.clipX && sY >= -v.clipY && sY <= v.clipY)) { hide(n); continue; }
    const near = 0.5 + 0.5 * (tr.cameraToCenterDistance / anchor.signedDistanceFromCamera);
    const lower = sy.uint16[w + 11] / PACK;
    const font = kind === "source" ? lower : kind === "composite" ? lower + size.uSizeT * (sy.uint16[w + 12] / PACK - lower) : size.uSize;
    const fontScale = font * tr.getPitchedTextCorrection(x, y, id) / near / 24;
    ax = k * x; ay = k * y; segment = sy.uint16[w + 10]; from = sy.uint32[q + 3]; to = from + sy.uint32[q + 4]; shiftX = sy.float32[q + 7] * fontScale;
    if (to - from > ahead.x.length) { ahead = way(2 * (to - from)); behind = way(2 * (to - from)); }
    ahead.n = behind.n = 0;
    const r = place(s, fontScale, false);
    if (r === 2 || (r === 1 && place(s, fontScale, true) === 2)) hide(n);
  }
  buffers.dynamicLayoutVertexBuffer.updateData(arr);
  return true;
}

/** What a tile's names were last placed for: the camera and which of them show. */
interface Last { view: string; shown: Uint8Array; at: number }
const last = new WeakMap<object, Last>();
/** The ground's height can still arrive under a camera that stands still. */
const AGAIN_MS = 1000;
/** True when nothing the places depend on has changed since the last time this was asked. */
export function asBefore(b: { placedSymbolArray: Placed; dynamicLayoutVertexBuffer: object }, view: string, now: number): boolean {
  const { uint8, length } = b.placedSymbolArray, was = last.get(b.dynamicLayoutVertexBuffer);
  let same = !!was && was.view === view && now - was.at < AGAIN_MS && was.shown.length === length;
  for (let i = 0; i < length && same; i++) same = was!.shown[i] === uint8[i * 48 + 38];
  if (same) return true;
  const shown = was?.shown.length === length ? was.shown : new Uint8Array(length);
  for (let i = 0; i < length; i++) shown[i] = uint8[i * 48 + 38];
  last.set(b.dynamicLayoutVertexBuffer, { view, shown, at: now });
  return false;
}
interface CameraLike { center?: { lng: number; lat: number }; pitch?: number; bearing?: number; roll?: number; elevation?: number; fov?: number; centerOffset?: { x: number; y: number }; isGlobeRendering?: boolean }
const viewOf = (t: TransformLike & CameraLike, p: PainterLike, c: CoordLike, terrain: boolean): string =>
  `${t.center?.lng},${t.center?.lat},${t.zoom},${t.pitch},${t.bearing},${t.roll},${t.elevation},${t.fov},${t.centerOffset?.x},${t.centerOffset?.y},${t.width},${t.height},${p.width},${t.cameraToCenterDistance},${t.isGlobeRendering},${terrain},${(c as { wrap?: number }).wrap}`;

const NOTHING: Placed = { length: 0, int16: new Int16Array(0), uint16: new Uint16Array(0), uint32: new Uint32Array(0), float32: new Float32Array(0), uint8: new Uint8Array(0) };
const DONE = { length: 0, clear: () => undefined, resize: () => undefined, float32: new Float32Array(0) } satisfies Numbers;

/** While MapLibre draws the layer it finds these names placed and sent already. */
function asPlaced(b: Buffers): Restore {
  const { placedSymbolArray, dynamicLayoutVertexArray, dynamicLayoutVertexBuffer: vb } = b, own = Object.getOwnPropertyDescriptor(vb, "updateData");
  b.placedSymbolArray = NOTHING; b.dynamicLayoutVertexArray = DONE; vb.updateData = () => undefined;
  return () => {
    b.placedSymbolArray = placedSymbolArray; b.dynamicLayoutVertexArray = dynamicLayoutVertexArray;
    if (own) Object.defineProperty(vb, "updateData", own); else delete (vb as { updateData?: unknown }).updateData;
  };
}

/** MapLibre's evaluateSizeForZoom(), asked for on its own data: two stops and the way between them. */
export function sizeAt(d: SizeData, zoom: number): ZoomSize | null {
  const c = d as { layoutSize?: number; minZoom?: number; maxZoom?: number; minSize?: number; maxSize?: number; interpolationType?: { name: string; base?: number } };
  if (d.kind === "constant") return { uSize: c.layoutSize!, uSizeT: 0 };
  if (d.kind === "source") return { uSize: 0, uSizeT: 0 };
  const i = c.interpolationType, lo = c.minZoom!, hi = c.maxZoom!;
  let t = 0;
  if (i) {
    const base = i.name === "linear" ? 1 : i.name === "exponential" ? i.base! : NaN;
    if (Number.isNaN(base)) return null;
    const span = hi - lo, at = zoom - lo;
    t = Math.min(1, Math.max(0, span === 0 ? 0 : base === 1 ? at / span : (Math.pow(base, at) - 1) / (Math.pow(base, span) - 1)));
  }
  return d.kind === "camera" ? { uSize: c.minSize! + t * (c.maxSize! - c.minSize!), uSizeT: 0 } : { uSize: 0, uSizeT: t };
}

const still = (o: unknown): boolean => Array.isArray(o) && o[0] === 0 && o[1] === 0;

/** Place the names of such layers before MapLibre draws them. */
export function installLineNames(map: unknown, now: () => number = () => performance.now()): Restore {
  const painter = (map as { painter?: PainterLike } | null)?.painter, fns = painter?.drawFunctions, stock = fns?.symbol;
  if (!painter || !fns || typeof stock !== "function") return none;
  const symbol: typeof stock = (p, tm, layer, coords, ...rest) => {
    const undo: Restore[] = [];
    if (p.renderPass === "translucent" && layer.layout.get("symbol-placement") !== "point") for (const isText of [true, false]) {
      const w = isText ? "text" : "icon";
      if (layer.layout.get(`${w}-rotation-alignment`) !== "map" || layer.layout.get(`${w}-pitch-alignment`) !== "map" || !still(layer.paint.get(`${w}-translate`))) continue;
      // MapLibre turns the letters of a line's icons only when its text turns too
      if (layer.layout.get("text-rotation-alignment") !== "map") continue;
      const tr = p.transform, terrain = p.style.map.terrain;
      for (const c of coords) {
        const tile = tm.getTile(c), bucket = tile.getBucket(layer), b = isText ? bucket?.text : bucket?.icon;
        if (!bucket || !b?.segments.get().length || !b.hasVisibleVertices) continue;
        if (straightOnly(b.placedSymbolArray) && asBefore(b, viewOf(tr, p, c, !!terrain), now())) { undo.push(asPlaced(b)); continue; }
        const size = sizeAt(isText ? bucket.textSizeData : bucket.iconSizeData, tr.zoom);
        if (!size) { last.delete(b.dynamicLayoutVertexBuffer); continue; }
        const pixel = EXTENT / (tile.tileSize * Math.pow(2, tr.zoom - tile.tileID.overscaledZ));
        const done = placeLineNames(bucket, isText, {
          transform: tr, id: c.toUnwrapped(), scale: 1 / pixel, size, clipX: 256 / p.width * 2 + 1, clipY: 256 / p.height * 2 + 1,
          keepUpright: layer.layout.get(`${w}-keep-upright`) === true, height: terrain ? (x, y) => terrain.getElevation(c, x, y) : null,
        });
        if (done) undo.push(asPlaced(b));
      }
    }
    try { stock(p, tm, layer, coords, ...rest); } finally { for (const f of undo) f(); }
  };
  painter.drawFunctions = { ...fns, symbol };
  const mine = painter.drawFunctions;
  return () => { if (painter.drawFunctions === mine) painter.drawFunctions = fns; };
}
