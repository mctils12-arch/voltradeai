// THE LOADED MAP, EVERY LAYER ON: what one frame still costs once everything
// has arrived (2026-12-27, second part of lib/manyLayers.ts; the owner's goal
// is all layers on without a slowdown).
//
// MEASURED on the live site with all 291 live layers on (276 sources, 1,339
// style layers, terrain on), Chrome, Intel Iris Xe laptop, full sharpness.
// Numbers and method: research/loaded_map_speed_2026-12-27.md. In one view only
// 100-200 of the 1,339 layers have anything to draw; most of the rest of the
// frame was bookkeeping for the others. What each function takes out:
//
//  A. terrainTileMatches(): with terrain on, MapLibre compares every map tile
//     of every source with every terrain tile, and copies the tile id and
//     builds a matrix BEFORE it looks whether the two have anything to do with
//     each other. Now only the pairs that touch are worked out, and a pair is
//     worked out once for as long as the terrain tiles stay the same.
//  B. drawActiveLayersOnly(): the painter visits every layer several times a
//     frame. It is given the layers that have a tile in view.
//  C. styleActiveLayersOnly(): every zoom step evaluated the paint and layout
//     of every layer. A layer with no tile in view is evaluated when it gets
//     one, before anything reads it. And at a zoom it was evaluated at, with
//     nothing of its own changed and nothing fading, a layer is left as it is:
//     one layer's new colour made all of them be worked out again.
//  D. uploadHeightsOnce(): the seafloor relief sent the same height picture to
//     the graphics chip on every draw. It is sent when it has changed.
//  E. rememberTileOrder(): five times a frame each source listed and sorted
//     its tiles again (about 1,900 tiles in 109 sources). The sorted list is
//     kept for as long as the same tiles are in view.
//  F. rememberLabelTiles(): label placement walked all tiles of all 235 label
//     layers each frame to see whether one had changed. Now a layer whose
//     tiles are the ones of the last frame is left alone.
//  H. terrainDataOnce(): the terrain under a tile was looked up again for each
//     layer. Once per tile and frame now.
//  I. reuseTileMasks(): the outline of a source's tiles was drawn as a mask
//     before each source, also when the mask that stood had the same tiles.
//  J. drapeDrapedOnly(): the tiles of label and icon sources were sorted into
//     the ground tiles too, though they are never drawn into the ground. And a
//     source whose tiles stand where they stood isn't sorted again.
//  G. writeChangedLabels(): after each round of placement (about three a
//     second) the visibility of every label of every layer was written and
//     uploaded again. Now a tile's labels are, when one of them changed.
//     installLabelStage() (./labelStage.ts) does the same and makes it ready
//     over a few frames; G stands in where that can't be installed.
//  L. installGroundPictures() (./groundPictures.ts): the ground pictures still
//     in view are kept, however many a tilted view needs.
//  M. installIconsTogether() (./iconsTogether.ts): icons with a draw order are
//     drawn a tile at a time, not one by one.
//  N. depthsAtHalfSize() (./groundDepth.ts): the 3D ground's unseen depth
//     picture at half size.
//  O. skipEmptyLayers() (./emptyLayers.ts): a layer whose source has a tile
//     here but nothing of that layer in it is passed over, its mask too.
//  P. quietTiles() (./quietTiles.ts): only tiles with something new are walked
//     through before a frame.
//
// NOTHING VISIBLE CHANGES: the same layers are drawn from the same data in the
// same order. These read MapLibre internals; each does nothing when a piece is
// missing, and loadedMap.test.ts pins the pieces against the installed source.

import { installLabelStage } from "./labelStage.ts";
import { installLabelWrite } from "./labelWrite.ts";
import { depthsAtHalfSize } from "./groundDepth.ts";
import { fewerSpareTextures, installGroundPictures } from "./groundPictures.ts";
import { BEFORE_BATCHER } from "./terrainBakeBatcher.ts";
import { installIconsTogether } from "./iconsTogether.ts";
import { skipEmptyLayers } from "./emptyLayers.ts";
import { quietTiles } from "./quietTiles.ts";
import { joins, leaves, newsOf, type News } from "./tileNews.ts";

type Restore = () => void;
const none: Restore = () => undefined;

// ── which layers have something to draw ─────────────────────────────────────

interface TileLike { isRenderable?(symbolLayer?: boolean): boolean }
interface InView { _tiles?: object; getAllIds(): string[]; getTileById(id: string): TileLike | undefined }
interface ManagerLike {
  _inViewTiles?: InView;
  getVisibleCoordinates?(symbolLayer?: boolean): unknown[];
}
interface LayerLike { id: string; type: string; source?: string; recalculate?(...args: unknown[]): void; hasTransition?(): boolean; isHidden?(zoom?: number): boolean }
interface StyleLike {
  _order?: string[];
  _layers?: Record<string, LayerLike>;
  tileManagers?: Record<string, ManagerLike>;
  _updatedPaintProps?: Record<string, unknown>;
  _updatedLayers?: Record<string, unknown>; _updatedSources?: Record<string, unknown>; _changed?: boolean; _globalState?: object; _availableImages?: unknown;
  update?(...args: unknown[]): unknown;
  _updateSources?(...args: unknown[]): unknown;
}
interface PainterLike { render?(...args: unknown[]): unknown; transform?: { zoom: number } }
interface MapLike { style?: StyleLike; painter?: PainterLike; terrain?: { tileManager?: object } | null }

/** Sources with at least one tile in view, renderable or not. */
function sourcesInView(style: StyleLike): Set<string> {
  const out = new Set<string>();
  for (const id in style.tileManagers) {
    const view = style.tileManagers[id]._inViewTiles;
    if (!view?._tiles) { out.add(id); continue; } // unknown shape counts as in view
    for (const _ in view._tiles) { out.add(id); break; }
  }
  return out;
}
/** A layer without a source (background, custom) is always active. */
const isActive = (l: LayerLike, inView: Set<string>) => !l.source || l.type === "custom" || inView.has(l.source);

// ── A. terrain bookkeeping ──────────────────────────────────────────────────

interface Canonical { x: number; y: number; z: number }
interface TileId { key: string; canonical: Canonical }
interface TerrainTiles {
  getTerrainCoords?(tileID: TileId, ranges: null): Record<string, { key: string }>;
  _renderableTilesKeys?: string[];
  _tiles?: Record<string, { tileID: TileId }>;
  _getTerrainCoordsForRegularTile?(tileID: TileId): Record<string, unknown>;
}
/** same tile, or one contains the other */
export function tilesTouch(a: Canonical, b: Canonical): boolean {
  const d = a.z - b.z;
  return d >= 0 ? (a.x >> d) === b.x && (a.y >> d) === b.y : (b.x >> -d) === a.x && (b.y >> -d) === a.y;
}

/** Patch the terrain tile manager's class. `terrain` is made and dropped as the
 *  terrain layer goes on and off, so this is called whenever one is seen. */
export function terrainTileMatches(manager: object | null | undefined): Restore {
  if (!manager) return none;
  const proto = Object.getPrototypeOf(manager) as TerrainTiles & { __vtMatches?: true };
  const stock = proto._getTerrainCoordsForRegularTile;
  if (typeof stock !== "function" || proto.__vtMatches) return none;
  // In a large window that turns, some piece of the ground comes or goes on most frames. What a tile
  // touches is then brought up to date for those pieces, not worked out again for all of them.
  interface Memo { keys: string[]; signature: string; turn: number; gone: string[]; come: string[]; byTile: Map<string, { turn: number; r: Record<string, unknown> }> }
  const memo = new WeakMap<object, Memo>();
  proto._getTerrainCoordsForRegularTile = function (this: TerrainTiles, tileID: TileId) {
    const keys = this._renderableTilesKeys, tiles = this._tiles;
    if (!keys || !tiles) return stock.call(this, tileID);
    let m = memo.get(this);
    if (!m) memo.set(this, m = { keys, signature: keys.join(), turn: 0, gone: [], come: [], byTile: new Map() });
    else if (m.keys !== keys) {
      const signature = keys.join();
      if (m.signature !== signature) {
        const was = new Set(m.signature.split(",")), is = new Set(keys);
        m.gone = [...was].filter((k) => !is.has(k)); m.come = keys.filter((k) => !was.has(k));
        m.signature = signature; m.turn++;
        if (m.byTile.size > 4000) m.byTile.clear(); // far more than any view has
      }
      m.keys = keys;
    }
    const on = (some: string[]) => stock.call({ _renderableTilesKeys: some.filter((k) => tilesTouch(tiles[k].tileID.canonical, tileID.canonical)), _tiles: tiles } as TerrainTiles, tileID);
    const e = m.byTile.get(tileID.key);
    if (e?.turn === m.turn) return e.r;
    if (e && e.turn === m.turn - 1) {
      for (const k of m.gone) delete e.r[k];
      if (m.come.length) Object.assign(e.r, on(m.come));
      e.turn = m.turn;
      return e.r;
    }
    const r = on(keys);
    m.byTile.set(tileID.key, { turn: m.turn, r });
    return r;
  };
  proto.__vtMatches = true;
  return () => { proto._getTerrainCoordsForRegularTile = stock; delete proto.__vtMatches; };
}

/** drawn into the picture of the ground when terrain is on (LAYERS_TO_TEXTURES) */
const DRAPED = new Set(["background", "fill", "line", "raster", "hillshade", "color-relief"]);

// ── B. draw the layers that have a tile in view ─────────────────────────────

/**
 * The layers to hand to the painter. With terrain on, MapLibre draws each
 * unbroken run of draped layers into a ground picture of its own and keeps the
 * pictures by number from frame to frame, so the number of runs must not depend
 * on what is in view: a run with nothing in view keeps one (empty) layer. After
 * the last draped layer that no longer matters, and with the page's layer order
 * (all draped layers below all others) nothing extra is kept.
 */
export function layersToDraw(order: string[], layers: Record<string, LayerLike>, active: (l: LayerLike) => boolean, zoom?: number): string[] {
  let last = order.length - 1;
  while (last >= 0 && !DRAPED.has(layers[order[last]]?.type)) last--;
  const out: string[] = [];
  let run: boolean | null = null, kept = true, first = "";
  const close = () => { if (!kept) out.push(first); };
  order.forEach((id, i) => {
    const l = layers[id];
    if (!l) return;
    const a = active(l);
    if (i <= last && !l.isHidden?.(zoom)) {
      const draped = DRAPED.has(l.type);
      if (draped !== run) { close(); run = draped; kept = false; first = id; }
      kept ||= a;
    } else if (i > last && run !== null) { close(); run = null; kept = true; }
    if (a) out.push(id);
  });
  close();
  return out;
}

export function drawActiveLayersOnly(map: unknown): Restore {
  const painter = (map as MapLike | null)?.painter;
  const stock = painter?.render;
  if (!painter || typeof stock !== "function") return none;
  const wrapped = function (this: PainterLike, ...args: unknown[]): unknown {
    const style = args[0] as StyleLike | undefined;
    const order = style?._order, layers = style?._layers;
    if (!style || !order || !layers) return stock.apply(this, args);
    const inView = sourcesInView(style);
    const active = layersToDraw(order, layers, (l) => isActive(l, inView), this.transform?.zoom);
    if (active.length === order.length) return stock.apply(this, args);
    const handed = active.slice();
    style._order = active;
    try {
      return stock.apply(this, args);
    } finally {
      // a custom layer's draw may add or remove a layer: keep that, on the full list
      if (style._order === active && active.length === handed.length) style._order = order;
      else {
        const now = new Set(style._order), before = new Set(order), given = new Set(handed);
        style._order = [...order.filter((id) => now.has(id) || !given.has(id)), ...[...now].filter((id) => !before.has(id))];
      }
    }
  };
  painter.render = wrapped;
  return () => { if (painter.render === wrapped) painter.render = stock; };
}

// ── C. evaluate the styling of the layers that have a tile in view ──────────

interface Params { zoom: number; fadeDuration?: number; zoomHistory?: { lastIntegerZoom?: number }; crossFadingFactor?(): number }

export function styleActiveLayersOnly(map: unknown): Restore {
  const style = (map as MapLike | null)?.style;
  const stockUpdate = style?.update, stockSources = style?._updateSources;
  if (!style || typeof stockUpdate !== "function" || typeof stockSources !== "function") return none;
  let last: unknown[] | null = null; // recalculate's arguments of the last style update
  const behind = new Set<string>();
  // a paint change fades in over a moment and MapLibre keeps drawing until every
  // fade has been evaluated to its end, in view or not
  const fading = new Set<string>();
  // while style.update runs, a layer without a tile only notes that it is behind
  const later = function (this: LayerLike, ...args: unknown[]): void { last = args; behind.add(this.id); };
  // What a layer's styling was last worked out from. The zoom, the crossfade of patterns
  // after a whole zoom level, the images there are and the map's own variables are all
  // it goes by; a fade of its own goes by the clock and is worked out to its end.
  interface From { layer: LayerLike; key: string; images: unknown }
  const done = new Map<string, From>();
  const nothing = (): void => undefined;
  const basis = (s: StyleLike, p: Params): string | null => {
    if (typeof p?.crossFadingFactor !== "function" || !p.zoomHistory) return null;
    const f = p.crossFadingFactor();
    return f === 1 ? `${p.zoom} ${p.zoomHistory.lastIntegerZoom} ${p.fadeDuration} ${s._globalState ? JSON.stringify(s._globalState) : ""}` : null;
  };
  const note = (s: StyleLike, l: LayerLike, key: string | null) => {
    if (key === null || l.hasTransition?.()) done.delete(l.id); else done.set(l.id, { layer: l, key, images: s._availableImages });
  };
  /** whatever changed in the style says which layers it is about */
  const named = (s: StyleLike) => { const any = (o?: object) => { for (const _ in o) return true; return false; };
    return !s._changed || ((any(s._updatedPaintProps) || any(s._updatedLayers)) && !any(s._updatedSources)); };
  const catchUp = (s: StyleLike) => {
    if (!behind.size || !last) return;
    const inView = sourcesInView(s);
    for (const id of behind) {
      const l = s._layers?.[id];
      if (l && !isActive(l, inView)) continue;
      behind.delete(id);
      if (l) { (l.recalculate as (...a: unknown[]) => void)(...last); note(s, l, basis(s, last[0] as Params)); }
    }
  };
  const update = function (this: StyleLike, ...args: unknown[]): unknown {
    const layers = this._layers ?? {};
    const inView = sourcesInView(this);
    const skipped: LayerLike[] = [];
    for (const id in this._updatedPaintProps) fading.add(id);
    const key = basis(this, args[0] as Params), some = key !== null && named(this), worked: LayerLike[] = [];
    for (const id in layers) {
      const l = layers[id] as LayerLike & { paint?: unknown };
      // never evaluated yet (no paint): evaluate it once, other code may read it
      if (isActive(l, inView) || fading.has(id) || l.paint === undefined || typeof l.recalculate !== "function") {
        const from = some && !behind.has(id) && !fading.has(id) && !this._updatedLayers?.[id] && !l.hasTransition?.() ? done.get(id) : undefined;
        if (from && from.layer === l && from.key === key && from.images === this._availableImages && l.paint !== undefined && typeof l.recalculate === "function") { l.recalculate = nothing; skipped.push(l); }
        else { behind.delete(id); worked.push(l); }
        continue;
      }
      l.recalculate = later;
      skipped.push(l);
    }
    let whole = false;
    try {
      const r = stockUpdate.apply(this, args);
      whole = true;
      return r;
    } finally {
      for (const l of skipped) delete l.recalculate; // back to the class's own
      if (whole) { for (const l of worked) if (layers[l.id] === l) note(this, l, key); } else done.clear();
      for (const id of fading) if (!layers[id]?.hasTransition?.()) fading.delete(id);
    }
  };
  const sources = function (this: StyleLike, ...args: unknown[]): unknown {
    const r = stockSources.apply(this, args); // tiles come into view here
    catchUp(this);
    return r;
  };
  style.update = update;
  style._updateSources = sources;
  return () => {
    if (style.update === update) style.update = stockUpdate;
    if (style._updateSources === sources) style._updateSources = stockSources;
    if (last) for (const id of behind) (style._layers?.[id]?.recalculate as ((...a: unknown[]) => void) | undefined)?.(...last);
    behind.clear();
  };
}

// ── D. one upload per height picture ────────────────────────────────────────

interface DemLike { getPixels?(): object; backfillBorder?(...args: unknown[]): unknown }
interface TextureLike { update?(image: unknown, options?: unknown, position?: unknown): unknown; texture?: unknown }
interface HeightTile { dem?: DemLike | null; demTexture?: TextureLike | null }

/**
 * Drawing the seafloor relief calls tile.demTexture.update(tile.dem.getPixels())
 * every time, a full upload of the tile's heights. Given one tile that has
 * both, patch the two classes: a texture that already holds this height data
 * is left as it is. A neighbour tile landing rewrites the border of the data in
 * place (DEMData.backfillBorder); that counts as new data.
 */
export function uploadHeightsOnce(tile: HeightTile | null | undefined): Restore {
  const dem = tile?.dem && (Object.getPrototypeOf(tile.dem) as DemLike);
  const tex = tile?.demTexture && (Object.getPrototypeOf(tile.demTexture) as TextureLike & { __vtHeights?: true });
  if (!dem || !tex || tex.__vtHeights) return none;
  const { getPixels, backfillBorder } = dem;
  const stock = tex.update;
  if (typeof getPixels !== "function" || typeof backfillBorder !== "function" || typeof stock !== "function") return none;
  const version = new WeakMap<object, number>(); // of the height data
  const from = new WeakMap<object, object>(); // picture -> the height data it shows
  const holds = new WeakMap<object, { dem: object; version: number; texture: unknown }>();
  dem.getPixels = function (this: DemLike) {
    const image = getPixels.call(this);
    from.set(image, this);
    return image;
  };
  dem.backfillBorder = function (this: DemLike, ...args: unknown[]) {
    version.set(this, (version.get(this) ?? 0) + 1);
    return backfillBorder.apply(this, args);
  };
  tex.update = function (this: TextureLike, image: unknown, options?: unknown, position?: unknown) {
    const d = image && typeof image === "object" && !position ? from.get(image) : undefined;
    if (!d) { holds.delete(this); return stock.call(this, image, options, position); }
    const v = version.get(d) ?? 0, h = holds.get(this);
    if (h && h.dem === d && h.version === v && h.texture === this.texture) return undefined;
    const r = stock.call(this, image, options, position);
    holds.set(this, { dem: d, version: v, texture: this.texture });
    return r;
  };
  tex.__vtHeights = true;
  return () => { dem.getPixels = getPixels; dem.backfillBorder = backfillBorder; tex.update = stock; delete tex.__vtHeights; };
}

// ── E. the sorted tile list of a source ─────────────────────────────────────

interface OrderedTile { tileID: { key: string; overscaledZ?: number; canonical?: { x: number; y: number } }; isRenderable(symbolLayer?: boolean): boolean }
interface OrderedView {
  _tiles?: Record<string, OrderedTile>;
  getRenderableIds?(bearing?: number, symbolLayer?: boolean): string[];
  setTile?(...a: unknown[]): unknown;
  deleteTileById?(...a: unknown[]): unknown;
  handleWrapJump?(...a: unknown[]): unknown;
  getAllTiles?(): OrderedTile[];
}
/** The tiles that show and, in MapLibre's order, their names, places and where each lies: zoom, x and y in a row (null for a made-up place). */
interface OrderMemo { names?: LabelList; coords: OrderedTile["tileID"][]; tiles: OrderedTile[]; ids: OrderedTile["tileID"][]; bearing: number; keys: string[]; lie: Float64Array | null }
/** `fresh`: the list hasn't been asked yet; `saw`: the news when it was */
interface Look { news: News; saw: number; list: OrderedTile[] | null; fresh: boolean; shows: number[]; ids: OrderedTile["tileID"][]; frame: number; slots: [OrderMemo?, OrderMemo?] }
/** What MapLibre's placement does with a source's label tiles: .map(to the tile).sort(near ones first) */
interface LabelList { map(f: unknown): { sort(f: Nearer): OrderedTile[] } }
type Nearer = (a: OrderedTile, b: OrderedTile) => number;
interface OrderedManager {
  transform?: { bearingInRadians?: number };
  _inViewTiles?: OrderedView;
  getRenderableIds?(symbolLayer?: boolean): string[];
  getVisibleCoordinates?(symbolLayer?: boolean): object[];
}

export interface TileOrder {
  restore: Restore;
  /** From here to release() no tile changes state (label placement and drawing
   *  run in one go): an answer is not even checked again. */
  hold(): void;
  release(): void;
  /** Run a round of label placement. It asks every source for its label tiles in
   *  one order of its own, whatever the camera; the list is made once per set of tiles. */
  placing<T>(round: () => T): T;
}
const noOrder: TileOrder = { restore: none, hold: none, release: none, placing: (round) => round() };

/** Labels go from the top of the screen down, so a turn of the map made every
 *  source sort its tiles again on every frame. A small turn rarely changes the
 *  order: MapLibre's own comparison, of neighbours only, tells. */
function turnedSame(lie: Float64Array | null, bearing: number): boolean {
  if (!lie) return false;
  const cos = Math.cos(-bearing), sin = Math.sin(-bearing);
  let z = 0, x = 0, y = 0;
  for (let i = 0; i < lie.length; i += 3) {
    const cz = lie[i], X = cos * lie[i + 1] - sin * lie[i + 2], Y = sin * lie[i + 1] + cos * lie[i + 2];
    if (i && (z - cz || Y - y || X - x) > 0) return false;
    z = cz; x = X; y = Y;
  }
  return true;
}
/** That order made anew: MapLibre's sort of label tiles, on numbers instead of two points a comparison. */
function turned(lie: Float64Array, bearing: number): number[] {
  const cos = Math.cos(-bearing), sin = Math.sin(-bearing), n = lie.length / 3, X = new Float64Array(n), Y = new Float64Array(n), out = Array.from({ length: n }, (_, i) => i);
  for (let i = 0; i < n; i++) { X[i] = cos * lie[i * 3 + 1] - sin * lie[i * 3 + 2]; Y[i] = sin * lie[i * 3 + 1] + cos * lie[i * 3 + 2]; }
  return out.sort((a, b) => lie[a * 3] - lie[b * 3] || Y[b] - Y[a] || X[b] - X[a]);
}
function lieOf(places: OrderedTile["tileID"][]): Float64Array | null {
  const lie = new Float64Array(places.length * 3);
  for (let i = 0; i < places.length; i++) {
    const { canonical: c, overscaledZ } = places[i];
    if (!c || overscaledZ === undefined) return null;
    lie[i * 3] = overscaledZ; lie[i * 3 + 1] = c.x; lie[i * 3 + 2] = c.y;
  }
  return lie;
}

/** Patch the tile manager's class and the class of its list of tiles in view.
 *  The order depends on which tiles are renderable, their ids and, for labels,
 *  the bearing; with those unchanged the last answer is returned (a copy). */
export function rememberTileOrder(manager: object | null | undefined): TileOrder {
  const view = (manager as OrderedManager | null | undefined)?._inViewTiles;
  if (!manager || !view) return noOrder;
  const mgr = Object.getPrototypeOf(manager) as OrderedManager;
  const proto = Object.getPrototypeOf(view) as OrderedView & { __vtOrder?: true };
  const { getRenderableIds: stock, setTile, deleteTileById, handleWrapJump, getAllTiles } = proto;
  const stockCoords = mgr.getVisibleCoordinates, stockIds = mgr.getRenderableIds;
  if (proto.__vtOrder || typeof stock !== "function" || typeof stockCoords !== "function" || typeof setTile !== "function"
    || typeof deleteTileById !== "function" || typeof handleWrapJump !== "function") return noOrder;
  // Each source's tiles as an array, until one is added or removed: walking the object itself was most of the
  // cost. When something about them changed (tileNews.ts), each is asked whether it shows (3), shows its labels only (1) or not (0).
  const looks = new WeakMap<object, Look>();
  let frame = 0, held = false, round = false;
  const lookOf = (v: OrderedView): Look => {
    let l = looks.get(v);
    if (!l) {
      looks.set(v, l = { news: { shows: 0, parts: 0, sure: true }, saw: -1, list: null, fresh: true, shows: [], ids: [], frame: -1, slots: [] });
      for (const key in v._tiles) joins(v._tiles[key], l.news);
    }
    return l;
  };
  const changed = (v: OrderedView): News => { const l = lookOf(v); l.list = null; l.fresh = true; l.frame = -1; return l.news; };
  proto.setTile = function (this: OrderedView, key: unknown, tile: unknown) {
    const news = changed(this), was = this._tiles?.[key as string];
    if (was !== tile) leaves(was, news);
    joins(tile as object, news);
    return setTile.call(this, key, tile);
  };
  proto.deleteTileById = function (this: OrderedView, key: unknown) { leaves(this._tiles?.[key as string], changed(this)); return deleteTileById.call(this, key); };
  proto.handleWrapJump = function (this: OrderedView, ...a) { changed(this); return handleWrapJump.apply(this, a); };
  const listOf = (v: OrderedView, l: Look): OrderedTile[] => {
    if (!l.list) newsOf.set(l.list = Object.values(v._tiles ?? {}), l.news);
    return l.list;
  };
  /** drop the answers that no longer hold */
  const look = (v: OrderedView, l: Look): void => {
    if ((held && l.frame === frame) || (l.news.sure && !l.fresh && l.saw === l.news.shows)) return;
    l.saw = l.news.shows;
    const list = listOf(v, l), { fresh, shows, ids } = l;
    let differs = 0; // which of the two answers: 1 labels, 2 the rest
    for (let i = 0; i < list.length; i++) {
      const t = list[i], s = t.isRenderable() ? 3 : t.isRenderable(true) ? 1 : 0;
      if (fresh || shows[i] !== s || ids[i] !== t.tileID) { if (!fresh) differs |= ids[i] !== t.tileID ? 3 : shows[i] ^ s; shows[i] = s; ids[i] = t.tileID; }
    }
    if (fresh) { shows.length = ids.length = list.length; differs = 3; l.fresh = false; }
    // a tile that came and doesn't show yet changes nothing
    for (let slot = 0; slot < 2; slot++) {
      const m = l.slots[slot], bit = slot ? 1 : 2;
      if (!m || !(differs & bit)) continue;
      let n = 0, same = true;
      for (let i = 0; i < list.length && same; i++) if (shows[i] & bit) { same = m.tiles[n] === list[i] && m.ids[n] === ids[i]; n++; }
      if (!same || n !== m.tiles.length) l.slots[slot] = undefined;
    }
    l.frame = held ? frame : -1;
  };
  /** `bearing` null: any order will do */
  const order = (v: OrderedView, bearing: number | null, symbolLayer: boolean | undefined): OrderMemo => {
    const l = lookOf(v), slot = symbolLayer ? 1 : 0, bit = slot ? 1 : 2;
    look(v, l);
    const m = l.slots[slot];
    if (m) {
      if (!slot || bearing === null || m.bearing === bearing) return m;
      if (turnedSame(m.lie, bearing)) { m.bearing = bearing; return m; }
    }
    const tiles = m?.tiles ?? listOf(v, l).filter((_, i) => l.shows[i] & bit), at = bearing ?? 0;
    const ids = m?.ids ?? tiles.map((t) => t.tileID), lie = slot ? lieOf(ids) : null;
    let coords: OrderedTile["tileID"][];
    if (lie) coords = turned(lie, at).map((i) => ids[i]);
    else { // MapLibre's own sort, given the tiles that show
      const byKey = new Map(ids.map((id) => [id.key, id]));
      coords = !tiles.length ? [] : stock.call({ getAllIds: () => tiles.map((_, i) => i), isIdRenderable: () => true, getTileById: (i: number) => tiles[i] } as unknown as OrderedView, at, symbolLayer).map((k) => byKey.get(k) as OrderedTile["tileID"]);
    }
    // the same tiles in another order: what doesn't go by the order stays
    return l.slots[slot] = { tiles, ids, bearing: at, keys: coords.map((c) => c.key), coords, lie: slot ? lieOf(coords) : null, names: m?.names };
  };
  if (typeof getAllTiles === "function") proto.getAllTiles = function (this: OrderedView) { return listOf(this, lookOf(this)); };
  proto.getRenderableIds = function (this: OrderedView, bearing = 0, symbolLayer?: boolean): string[] {
    return order(this, bearing, symbolLayer).keys.slice();
  };
  // The stock version also works out every tile's matrix ahead of time (once
  // per source and call); whoever needs one works it out and keeps it.
  mgr.getVisibleCoordinates = function (this: OrderedManager, symbolLayer?: boolean): object[] {
    const v = this._inViewTiles, tiles = v?._tiles;
    if (!tiles || typeof this.getRenderableIds !== "function") return stockCoords.call(this, symbolLayer);
    if (this.getRenderableIds !== ids && this.getRenderableIds !== stockIds) return this.getRenderableIds(symbolLayer).map((id) => tiles[id].tileID);
    // asked four times a frame for every source; the list handed out is the caller's own to turn round
    return order(v, this.transform?.bearingInRadians ?? 0, symbolLayer).coords.slice();
  };
  /** style._updatePlacement: getRenderableIds(true).map(id => its tile).sort(nearest zoom first, then by name).
   *  No two tiles are level in that order, so which way the list came in doesn't matter. */
  const named = (m: OrderMemo, news: News): LabelList => {
    let sorted: OrderedTile[] | null = null;
    return { map: () => ({ sort: (nearer) => { if (!sorted) newsOf.set(sorted = m.tiles.slice().sort(nearer), news); return sorted; } }) };
  };
  const ids = function (this: OrderedManager, symbolLayer?: boolean): string[] {
    const v = this._inViewTiles;
    if (!round || symbolLayer !== true || !v?._tiles) return stockIds!.call(this, symbolLayer);
    const m = order(v, null, true);
    return (m.names ??= named(m, lookOf(v).news)) as unknown as string[];
  };
  if (typeof stockIds === "function") mgr.getRenderableIds = ids;
  proto.__vtOrder = true;
  return {
    placing: (go) => { round = true; try { return go(); } finally { round = false; } },
    hold: () => { frame++; held = true; },
    release: () => { held = false; },
    restore: () => {
      Object.assign(proto, { getRenderableIds: stock, setTile, deleteTileById, handleWrapJump }, getAllTiles && { getAllTiles });
      mgr.getVisibleCoordinates = stockCoords;
      if (mgr.getRenderableIds === ids) mgr.getRenderableIds = stockIds;
      delete proto.__vtOrder;
    },
  };
}

// ── H and I. one look-up and one mask per tile, not per layer ───────────────

interface TerrainLike { getTerrainData?(tileID: { key: string }): unknown; _fboDepthTexture?: unknown }

/** H: every layer asks, for each of its tiles, for the terrain under that tile
 *  (3,300 times a frame for 80 different tiles). Within one draw of the map the
 *  answer is the same. `drawing` runs a draw with the answers kept. */
export function terrainDataOnce(terrain: object | null | undefined): { restore: Restore; drawing<T>(draw: () => T): T } {
  const plain = { restore: none, drawing: <T,>(draw: () => T) => draw() };
  if (!terrain) return plain;
  const proto = Object.getPrototypeOf(terrain) as TerrainLike;
  const stock = proto.getTerrainData;
  if (typeof stock !== "function") return plain;
  let kept: Map<string, unknown> | null = null, owner: object | null = null, depth: unknown;
  const once = function (this: TerrainLike, tileID: { key: string }): unknown {
    if (!kept) return stock.call(this, tileID);
    // the depth picture is made during the draw, and is part of the answer
    if (owner !== this || depth !== this._fboDepthTexture) { kept.clear(); owner = this; depth = this._fboDepthTexture; }
    let r = kept.get(tileID.key);
    if (!r) {
      r = stock.call(this, tileID);
      if (depth !== this._fboDepthTexture) return r;
      kept.set(tileID.key, r);
    }
    return r;
  };
  proto.getTerrainData = once;
  return {
    restore: () => { if (proto.getTerrainData === once) proto.getTerrainData = stock; },
    drawing: (draw) => {
      const outer = kept;
      kept = new Map(); owner = null;
      try { return draw(); } finally { kept = outer; owner = null; }
    },
  };
}

interface MaskPainter {
  currentStencilSource?: string;
  _tileClippingMaskIDs?: Record<string, number>;
  _renderTileClippingMasks?(layer: MaskLayer, tileIDs: { key: string }[] | undefined, toTexture: boolean): void;
}
interface MaskLayer { source: string; isTileClipped(): boolean }

/** I: before a source is drawn its tiles are drawn as a mask (165 mask draws a
 *  frame). When the mask that stands has the very same tiles, it is used. The
 *  painter forgets the mask (currentStencilSource) whenever anything else is
 *  written there or the target changes, and then it is drawn as before. */
export function reuseTileMasks(painter: unknown): Restore {
  const p = painter as MaskPainter | null;
  const stock = p?._renderTileClippingMasks;
  if (!p || typeof stock !== "function") return none;
  const masks = function (this: MaskPainter, layer: MaskLayer, tileIDs: { key: string }[] | undefined, toTexture: boolean): void {
    const held = this._tileClippingMaskIDs;
    if (this.currentStencilSource !== undefined && this.currentStencilSource !== layer.source && held && tileIDs?.length
      && layer.isTileClipped() && Object.keys(held).length === tileIDs.length && tileIDs.every((t) => t.key in held)) {
      this.currentStencilSource = layer.source;
      return;
    }
    stock.call(this, layer, tileIDs, toTexture);
  };
  p._renderTileClippingMasks = masks;
  return () => { if (p._renderTileClippingMasks === masks) p._renderTileClippingMasks = stock; };
}

// ── J. the ground picture is prepared from the sources it is made of ────────

type Coords = Record<string, { key: string }[]>;
interface DrapeLike {
  prepareForRender?(style: StyleLike, zoom: number): void;
  terrain?: { tileManager?: TerrainTiles }; _coordsAscending?: Record<string, Coords>; _rttFingerprints?: Record<string, Record<string, string>>;
  _renderableTiles?: { tileID: { key: string }; rtt: unknown[]; rttFingerprint: Record<string, string | undefined> }[];
}
interface DrapedManager extends ManagerLike { getSource?(): { terrainTileRanges?: unknown } | undefined; getState?(): { revision?: unknown } }
/** what a source had in view last time, and what MapLibre made of it */
interface Draped { manager: ManagerLike; ids: TileId[]; revision: unknown; coords: Coords; prints: Record<string, string>; at: number }
/** the ground tiles a frame has, by name, and which came and went since the frame before */
interface Ground { signature: string; keys: string[]; by: Map<string, Draped>; come: string[]; gone: string[]; turn: number }

/** J: with terrain on, fills, lines and pictures are drawn into a picture of the
 *  ground. Each frame MapLibre sorts every tile of every source into the ground
 *  tiles for that, also those of the 80 sources that only have labels, icons
 *  or circles, which are never part of it. */
export function drapeDrapedOnly(renderToTexture: object | null | undefined): Restore {
  if (!renderToTexture) return none;
  const proto = Object.getPrototypeOf(renderToTexture) as DrapeLike;
  // inside the batcher that decides which pictures wait (terrainBakeBatcher.ts), if it was first
  const place = (proto.prepareForRender as { [BEFORE_BATCHER]?: { stock: DrapeLike["prepareForRender"] } } | undefined)?.[BEFORE_BATCHER];
  const stock = place ? place.stock : proto.prepareForRender;
  if (typeof stock !== "function") return none;
  // Which ground tile a source's tiles lie on, and the text that says whether that changed, were made again for every
  // source on every frame: 2.7 ms for 130 sources on the test bench. They are kept while the same tiles stand on the same
  // ground. MEASURED 2026-12-29 (owner's PC, 2560x1440, every layer on, turning): still 7.1 ms a frame, since with 22
  // pieces of ground in view one comes or goes on most frames. Then only that piece is worked out, and for a source whose
  // own tiles changed only the pieces those lie on.
  const kept = new WeakMap<object, Ground>();
  const prepare = function (this: DrapeLike, style: StyleLike, zoom: number): void {
    const { _order: order, _layers: layers, tileManagers: all } = style, tiles = this.terrain?.tileManager, keys = tiles?._renderableTilesKeys, pieces = tiles?._tiles;
    if (!order || !layers || !all) return stock.call(this, style, zoom);
    const signature = keys?.join();
    let k = tiles && kept.get(tiles);
    if (tiles && pieces && keys && signature !== undefined && k?.signature !== signature) {
      const was = new Set(k?.keys), is = new Set(keys);
      kept.set(tiles, (k = { signature, keys: [...keys], by: k?.by ?? new Map(), come: keys.filter((g) => !was.has(g)), gone: [...was].filter((g) => !is.has(g)), turn: (k?.turn ?? 0) + 1 }));
      for (const [src, d] of k.by) if (k.turn - d.at > 1) k.by.delete(src); // gone from the map, or away
    }
    // which of a source's tiles lie on one piece, in the source's order, and how that is written down
    const lay = (d: Draped, piece: string, ids: readonly TileId[], revision: unknown) => {
      const g = pieces![piece].tileID.canonical, on: Coords[string] = [];
      for (const id of ids) if (tilesTouch(g, id.canonical)) { const c = tiles!.getTerrainCoords!(id, null)[piece]; if (c) on.push(c); }
      if (!on.length) { delete d.coords[piece]; delete d.prints[piece]; return; }
      const old = d.coords[piece];
      if (old && d.revision === revision && old.length === on.length && on.every((c, i) => c === old[i])) return;
      d.coords[piece] = on; d.prints[piece] = `${on.map((c) => c.key).sort().join()}#${revision}`;
    };
    const fresh: Record<string, ManagerLike> = {}, mine: Record<string, Draped> = {};
    for (const id of order) {
      const l = layers[id], src = l?.source;
      if (!src || !DRAPED.has(l.type) || !all[src] || fresh[src] || mine[src]) continue;
      const manager = all[src] as DrapedManager;
      // a picture laid over the ground lies on tiles of its own
      if (!k || !pieces || !tiles?.getTerrainCoords || !manager.getVisibleCoordinates || !manager.getState || !manager.getSource || manager.getSource()?.terrainTileRanges) { fresh[src] = manager; k?.by.delete(src); continue; }
      const ids = manager.getVisibleCoordinates() as TileId[], revision = manager.getState().revision ?? 0;
      let d = k.by.get(src);
      const behind = d?.manager === manager ? k.turn - d.at : 2; // a layer that was away may have missed some
      if (!d || behind > 1) k.by.set(src, (d = { manager, ids: [], revision: undefined, coords: {}, prints: {}, at: 0 }));
      const same = behind < 2 && d.revision === revision && d.ids.length === ids.length && ids.every((c, i) => c === d!.ids[i]);
      if (behind === 1) for (const g of k.gone) { delete d.coords[g]; delete d.prints[g]; }
      if (!same || behind) for (const g of same ? k.come : k.keys) lay(d, g, ids, revision);
      d.ids = ids; d.revision = revision; d.at = k.turn;
      mine[src] = d;
    }
    stock.call(this, Object.create(style, { tileManagers: { value: fresh } }) as StyleLike, zoom);
    const { _coordsAscending: coords, _rttFingerprints: prints } = this;
    if (!coords || !prints) return;
    const drawn = (this._renderableTiles ?? []).filter((t) => t.rtt.length);
    for (const src in mine) {
      const d = mine[src];
      coords[src] = d.coords; prints[src] = d.prints;
      for (const t of drawn) { const p = d.prints[t.tileID.key]; if (p && t.rttFingerprint[src] !== p) t.rtt = []; }
    }
  };
  if (place) { place.stock = prepare; return () => { if (place.stock === prepare) place.stock = stock; }; }
  proto.prepareForRender = prepare;
  return () => { if (proto.prepareForRender === prepare) proto.prepareForRender = stock; };
}

// ── F and G. labels ─────────────────────────────────────────────────────────

interface OpacityState { opacity: number; placed: boolean }
interface JointOpacity { text: OpacityState; icon: OpacityState }
interface SymbolBucketLike {
  bucketInstanceId?: number;
  layerIds: string[];
  layers: { _unevaluatedLayout: { hasValue(name: string): boolean } }[];
  allowVerticalPlacement?: boolean;
  symbolInstances: { length: number; get(i: number): { crossTileID: number } };
  hasIconCollisionBoxData(): boolean;
  hasTextCollisionBoxData(): boolean;
  sortFeatures(angle: number): void;
  featureSortOrder?: unknown;
}
interface LabelTile { tileID: object; buckets?: object }
interface PlacementLike {
  opacities: Record<number, JointOpacity | undefined>;
  transform: { bearingInRadians: number };
  retainedQueryData: Record<number, { featureSortOrder?: unknown } | undefined>;
  updateBucketOpacities?: WriteBucket;
  updateLayerOpacities?: (this: PlacementLike, layer: { id: string }, tiles: unknown[]) => void;
}
type WriteBucket = (this: PlacementLike, bucket: SymbolBucketLike, tileID: object, seen: Record<number, boolean>, boxes: unknown) => void;
interface LayerIndexLike { lng: number; handleWrapJump?(lng: number): void; addBucket?(tileID: object, bucket: SymbolBucketLike, ids: unknown): boolean }
type AddLayer = (layer: { id: string }, tiles: LabelTile[], lng: number) => boolean;
interface LabelStyle {
  placement?: PlacementLike;
  crossTileSymbolIndex?: { layerIndexes?: Record<string, LayerIndexLike>; addLayer?: AddLayer; pruneUnusedLayers?(used: string[]): void };
}

/** F: skip the label index of a layer whose tiles, and their contents, are the
 *  same objects as in the last frame. The stock call finds nothing to do then
 *  and answers false. */
export function rememberLabelTiles(map: unknown): Restore {
  const index = (map as { style?: LabelStyle } | null)?.style?.crossTileSymbolIndex;
  const stock = index?.addLayer;
  if (!index?.layerIndexes || typeof stock !== "function") return none;
  const seen = new WeakMap<LayerIndexLike, { tiles: LabelTile[]; shows: number; parts: number; ids: object[]; buckets: (object | undefined)[] }>();
  // each frame every layer of the map was also written down by name, to find indexes of layers that are gone
  const prune = index.pruneUnusedLayers;
  let had: string[] = [];
  const pruneOnce: typeof prune = typeof prune !== "function" ? prune : function (this: NonNullable<typeof index>, used) {
    if (used.length === had.length && used.every((id, i) => id === had[i])) return;
    had = used.slice();
    prune.call(this, used);
  };
  const add: AddLayer = function (this: NonNullable<typeof index>, layer, tiles, lng) {
    const li = this.layerIndexes?.[layer.id], m = li && seen.get(li), news = newsOf.get(tiles);
    if (li && m && m.tiles.length === tiles.length && Math.round((lng - li.lng) / 360) === 0
      && ((m.tiles === tiles && news?.sure && m.shows === news.shows && m.parts === news.parts) || tiles.every((t, i) => t === m.tiles[i] && t.tileID === m.ids[i] && t.buckets === m.buckets[i]))) {
      li.lng = lng; // as handleWrapJump leaves it
      return false;
    }
    const r = stock.call(this, layer, tiles, lng);
    const now = this.layerIndexes?.[layer.id];
    if (now) seen.set(now, { tiles, shows: news?.shows ?? -1, parts: news?.parts ?? -1, ids: tiles.map((t) => t.tileID), buckets: tiles.map((t) => t.buckets) });
    return r;
  };
  index.addLayer = add;
  if (pruneOnce) index.pruneUnusedLayers = pruneOnce;
  return () => {
    if (index.addLayer === add) index.addLayer = stock;
    if (prune && index.pruneUnusedLayers === pruneOnce) index.pruneUnusedLayers = prune;
  };
}

const sameState = (a: OpacityState, b: OpacityState) => a.opacity === b.opacity && a.placed === b.placed;

/**
 * G: a round of placement ends in a new Placement object, and MapLibre then
 * writes the opacity of every label of every tile from it. Most labels stand as
 * they stood. A tile is left alone when every label in it has the state it was
 * written with one round ago. Written as before: tiles new to the round, layers
 * whose labels can change side or direction (that is more than an opacity),
 * labels the round has no state for, and a layer whose set of tiles changed
 * while it shows tiles of several zooms (a label can be in two of those, and
 * the first one wins).
 */
export function writeChangedLabels(style: unknown): Restore {
  const st = style as LabelStyle | null | undefined;
  const placement = st?.placement;
  if (!placement) return none;
  const proto = Object.getPrototypeOf(placement) as PlacementLike & { __vtLabels?: true };
  const stockLayer = proto.updateLayerOpacities, stockBucket = proto.updateBucketOpacities;
  if (proto.__vtLabels || typeof stockLayer !== "function" || typeof stockBucket !== "function") return none;
  let on = true;
  let round = 0, current: PlacementLike | null = null, previous: PlacementLike | null = null;
  const written = new WeakMap<SymbolBucketLike, { round: number; ids: Uint32Array }>();
  const shown = new Map<string, { buckets: SymbolBucketLike[]; oneZoom: boolean }>();
  // the layer being written: whether its tiles may be left alone, and the
  // labels of the tiles left alone so far (a later tile must see them as taken)
  let may = false, taken: Uint32Array[] = [];

  const ids = (b: SymbolBucketLike) => {
    const a = new Uint32Array(b.symbolInstances.length);
    for (let i = 0; i < a.length; i++) a[i] = b.symbolInstances.get(i).crossTileID;
    return a;
  };
  const unchanged = (p: PlacementLike, b: SymbolBucketLike): boolean => {
    const w = written.get(b);
    if (w?.round === round) return true; // written from this very round
    if (!w || w.round !== round - 1 || !previous) return false;
    if (b.allowVerticalPlacement || b.hasIconCollisionBoxData() || b.hasTextCollisionBoxData()) return false;
    const layout = b.layers[0]._unevaluatedLayout;
    if (layout.hasValue("text-variable-anchor") || layout.hasValue("text-variable-anchor-offset")) return false;
    const now = p.opacities, before = previous.opacities;
    for (const id of w.ids) {
      const a = now[id], z = before[id];
      if (!a || !z || !sameState(a.text, z.text) || !sameState(a.icon, z.icon)) return false;
    }
    return true;
  };
  const bucketWriter: WriteBucket = function (bucket, tileID, seen, boxes) {
    if (!on) return stockBucket.call(this, bucket, tileID, seen, boxes);
    const w = written.get(bucket);
    if (may && unchanged(this, bucket)) {
      w!.round = round;
      taken.push(w!.ids);
      bucket.sortFeatures(-this.transform.bearingInRadians);
      const q = this.retainedQueryData[bucket.bucketInstanceId as number];
      if (q) q.featureSortOrder = bucket.featureSortOrder;
      return undefined;
    }
    for (const a of taken) for (const id of a) seen[id] = true;
    taken = [];
    stockBucket.call(this, bucket, tileID, seen, boxes);
    written.set(bucket, { round, ids: w ? w.ids : ids(bucket) });
    return undefined;
  };
  proto.updateBucketOpacities = bucketWriter;
  const layerWriter = function (this: PlacementLike, layer: { id: string }, tiles: unknown[]): void {
    if (!on) return stockLayer.call(this, layer, tiles);
    if (this !== current) { previous = current; current = this; round++; }
    const buckets: SymbolBucketLike[] = [], zooms = new Set<number>();
    for (const t of tiles as { tileID: { overscaledZ: number }; getBucket(l: unknown): SymbolBucketLike | undefined }[]) {
      const b = t.getBucket(layer);
      if (b && b.layerIds[0] === layer.id) { buckets.push(b); zooms.add(t.tileID.overscaledZ); }
    }
    const was = shown.get(layer.id), oneZoom = zooms.size < 2;
    may = !!was && ((oneZoom && was.oneZoom) || (was.buckets.length === buckets.length && was.buckets.every((b, i) => b === buckets[i])));
    taken = [];
    shown.set(layer.id, { buckets, oneZoom });
    try { stockLayer.call(this, layer, tiles); } finally { may = false; taken = []; }
  };
  proto.updateLayerOpacities = layerWriter;
  // the label index gives a tile's labels their ids; new ids, nothing known
  let restoreIndex: Restore = none;
  const li = Object.values(st?.crossTileSymbolIndex?.layerIndexes ?? {})[0];
  const indexProto = li && (Object.getPrototypeOf(li) as LayerIndexLike);
  const stockAdd = indexProto?.addBucket;
  if (indexProto && typeof stockAdd === "function") {
    const add: LayerIndexLike["addBucket"] = function (this: LayerIndexLike, tileID, bucket, gen) {
      const r = stockAdd.call(this, tileID, bucket, gen);
      if (r) written.delete(bucket);
      return r;
    };
    indexProto.addBucket = add;
    restoreIndex = () => { if (indexProto.addBucket === add) indexProto.addBucket = stockAdd; };
  } else on = false;
  proto.__vtLabels = true;
  return () => {
    on = false; // manyLayers.ts may have wrapped updateLayerOpacities since
    current = previous = null;
    shown.clear();
    if (proto.updateLayerOpacities === layerWriter && proto.updateBucketOpacities === bucketWriter) {
      proto.updateLayerOpacities = stockLayer;
      proto.updateBucketOpacities = stockBucket;
      delete proto.__vtLabels;
    }
    restoreIndex();
  };
}

// ── K. a panel over a busy map ──────────────────────────────────────────────

/** Leave the next screen refresh to the page, then go on drawing the map. A tap
 *  that opens a panel over a moving map had its panel built in under 0.1 s and
 *  shown only after the map's next frame or two: 0.2 to 13 s with 47 layers on
 *  (2026-12-27, phone size). MapLibre asks for no frame while
 *  `_frameRequest` is set, so holding one of our own there is the pause; a resize or
 *  a removal of the map clears it like any other. */
export function letPagePaintFirst(map: unknown, frame: (f: () => void) => unknown = (f) => requestAnimationFrame(f)): void {
  const m = map as { _frameRequest?: AbortController | null; triggerRepaint?(): void } | null;
  if (!m || !("_frameRequest" in m) || typeof m.triggerRepaint !== "function") return;
  m._frameRequest?.abort();
  const held = m._frameRequest = new AbortController();
  // the first callback runs before the panel is painted, the second after it
  frame(() => frame(() => {
    if (m._frameRequest !== held) return;
    m._frameRequest = null;
    m.triggerRepaint!();
  }));
}

// ── all of them, on one map ─────────────────────────────────────────────────

interface HeightView { getAllTiles?(): HeightTile[] }

/** Install A-J and L-N. The terrain, the height tiles and the first labels come later
 *  than the map, so A, D, E, G, H and J look for them before each frame until they
 *  have been seen once. */
export function installLoadedMap(map: unknown): Restore {
  const m = map as MapLike | null;
  if (!m?.style || !m.painter) return none;
  const undo: Restore[] = [styleActiveLayersOnly(map), drawActiveLayersOnly(map), rememberLabelTiles(map), reuseTileMasks(m.painter), skipEmptyLayers(m.painter)];
  let ground: ReturnType<typeof terrainDataOnce> | null = null;
  let terrain = false, heights = false, labels = false, icons = false, order: TileOrder | null = null;
  const painter = m.painter, stock = painter.render;
  if (typeof stock !== "function") return () => undo.forEach((f) => f());
  const wrapped = function (this: PainterLike, ...args: unknown[]): unknown {
    if (!terrain && m.terrain?.tileManager && (m.painter as { renderToTexture?: object }).renderToTexture) { terrain = true; undo.push(terrainTileMatches(m.terrain.tileManager)); ground = terrainDataOnce(m.terrain); undo.push(ground.restore, drapeDrapedOnly((m.painter as { renderToTexture?: object }).renderToTexture), installGroundPictures((m.painter as { renderToTexture?: object }).renderToTexture), depthsAtHalfSize(m.painter as never), fewerSpareTextures(m.painter)); }
    if (!order) for (const id in m.style?.tileManagers) {
      if (m.style!.tileManagers![id]._inViewTiles) { order = rememberTileOrder(m.style!.tileManagers![id]); undo.push(order.restore, quietTiles(m.style!.tileManagers![id])); break; }
    }
    if (!labels) {
      const st = m.style as LabelStyle | undefined;
      if (st?.placement && Object.keys(st.crossTileSymbolIndex?.layerIndexes ?? {}).length) {
        labels = true;
        undo.push(installLabelWrite(st.placement));
        const stage = installLabelStage(st); // it compares each tile's lists itself, so G is not needed beside it
        undo.push(stage.on ? stage.undo : writeChangedLabels(st));
      }
    }
    if (!heights) for (const id in m.style?.tileManagers) {
      const tm = m.style!.tileManagers![id] as ManagerLike & { _source?: { type?: string } };
      if (tm._source?.type !== "raster-dem") continue;
      const tile = (tm._inViewTiles as HeightView | undefined)?.getAllTiles?.().find((t) => t.dem && t.demTexture);
      if (tile) { heights = true; undo.push(uploadHeightsOnce(tile)); break; }
    }
    if (!icons) for (const id in m.style?.tileManagers) {
      const tile = (m.style!.tileManagers![id]._inViewTiles as HeightView | undefined)?.getAllTiles?.()[0];
      if (tile) { icons = true; undo.push(installIconsTogether(m.painter, tile)); break; }
    }
    try {
      return ground ? ground.drawing(() => stock.apply(this, args)) : stock.apply(this, args);
    } finally { order?.release(); }
  };
  // label placement comes right before drawing, in the same go; labels over 3D
  // ground ask for the terrain under them too
  const st = m.style as StyleLike & { _updatePlacement?(...a: unknown[]): unknown };
  const place = st._updatePlacement;
  if (typeof place === "function") {
    const placing = function (this: unknown, ...args: unknown[]): unknown {
      order?.hold();
      const round = () => order ? order.placing(() => place.apply(this, args)) : place.apply(this, args);
      try { return ground ? ground.drawing(round) : round(); } catch (e) { order?.release(); throw e; }
    };
    st._updatePlacement = placing;
    undo.push(() => { if (st._updatePlacement === placing) st._updatePlacement = place; });
  }
  painter.render = wrapped;
  return () => { if (painter.render === wrapped) painter.render = stock; undo.reverse().forEach((f) => f()); };
}
