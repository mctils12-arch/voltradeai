// MANY LAYERS AT ONCE: the per-frame costs that grow with the number of layers
// switched on, and what the page does about each (2026-12-27; owner: "I should
// be able to have all the layer on as well and have speed").
//
// MEASURED on the live site (v1.0.1792) in Chrome on an Intel Iris Xe laptop,
// 4 threads, 8 GB: a real GPU, not SwiftShader. Method and numbers are in
// research/many_layers_speed_2026-12-27.md. With all 279 live layers on, one
// frame took about 0.6-0.7 s. Most of that was not drawing:
//
//  1. LABEL PLACEMENT IN FULL ON EVERY FRAME. MapLibre keeps
//     `map._idleTriggered` false until the map's first 'idle' event, and while
//     it is false the symbol fade is treated as 0, which makes
//     style._updatePlacement re-place every symbol of every layer, unpausably,
//     on every frame. 'idle' needs a frame with nothing moving and nothing
//     loading. A visitor whose saved view restores dozens of layers and who
//     moves the map while they load does not reach one: measured 36 s without
//     it, with 130-740 ms of placement per frame. Same page, flag set: US view
//     347 -> 76 ms per frame, Gulf coast 192-249 -> 114-119 ms.
//     endFirstPaintPlacement() ends that mode once the first paint is over.
//
//  2. ONE BACKGROUND WORKER FOR EVERY LAYER. MapLibre's default is one worker
//     outside Safari. 75 sources queue behind each other in it. With three,
//     the time from a jump until every layer is sharp fell from about 3.1 s to
//     2.1 s. mapWorkerCount() picks the number.
//
//  3. EVERY SOURCE WORKS OUT THE VISIBLE TILES AGAIN ON EVERY FRAME.
//     style._updateSources walks the tile tree once per source: 12-22 ms a
//     frame with 75-264 sources in a tilted view, and it grows with each layer
//     added. While the camera moves, installSourceUpdateBudget() spends a fixed
//     time per frame on it and carries on where it stopped; the base imagery
//     and the terrain are never made to wait. installFastTileZoom() removes repeated arithmetic
//     from each walk without changing any result.
//
//  4. EVERY LAYER ADDED WAS CHECKED AGAINST A FULL COPY OF THE MAP STYLE.
//     addLayer, addSource and setFilter validate their input, and MapLibre
//     hands the validator a fresh deep copy of the whole style each time. With
//     n layers on, adding them costs n copies of up to n layers: opening the
//     map with all 279 on froze the page for 14.1-16.6 s in one piece, 14.6 s
//     of it in 1,560 of these checks (3.4-9.1 s on a quieter machine).
//     installFastValidation() gives the
//     validator the same style without copying it: 0.13-0.4 s for the same
//     1,560 checks, longest freeze 1.3-2.6 s. Every check still runs.
//
//  5. ONE CHANGED LABEL TILE REWROTE THE LABELS OF EVERY LAYER. When a tile
//     with symbols lands or leaves, MapLibre rewrites the per-symbol
//     visibility of all symbol layers, although only the layer that changed
//     has anything new. With dozens of layers loading that is most frames.
//     installLabelUpdateFilter() rewrites the changed layers only.
//
//  6. LABELS WERE PLACED IN 2 ms SLICES, ONE PER FRAME, HOWEVER LONG THE FRAME.
//     Fine at 60 frames a second with a few layers. With 279 layers on a busy
//     laptop a frame took 200-300 ms, and not one round of placement finished
//     in 8 s: labels stayed behind and the map never came to rest.
//     installPlacementPace() lets placement use half a frame once the camera is
//     at rest: 11-16 rounds in 12 s, and the map goes idle again. While the
//     camera moves the 2 ms stay (a quarter and a tenth of the frame were
//     tried: placement then took 40-110 ms of each frame).
//
//  7. RIDING WITH A PLANE, EVERY SOURCE LOOKED FOR ITS TILES ON EVERY FRAME,
//     though the picture moves half a pixel to a pixel between two. They look
//     again after three pixels, or a quarter of a second, or at once when
//     anything else asks (see SMALL STEPS at installSourceUpdateBudget).
//
// NOTHING IS THINNED: every layer, feature and label is still there. What
// changes is when work happens. A label can appear a few frames later than
// before while the map moves, and a layer asks for a newly visible tile a few
// frames later.
//
// These read MapLibre internals. Each function checks for what it needs and
// does nothing when it is missing, and manyLayers.test.ts pins the internals
// against the installed maplibre-gl source, so an upgrade that moves them
// fails the build.

// ── 1. first-paint label placement ──────────────────────────────────────────

/** Leave MapLibre's first-paint mode (full label placement on every frame).
 *  Returns true when the mode was ended by this call. */
export function endFirstPaintPlacement(map: unknown): boolean {
  const m = map as { _idleTriggered?: boolean } | null;
  if (!m || m._idleTriggered !== false) return false;
  m._idleTriggered = true;
  return true;
}

// ── 2. background workers ───────────────────────────────────────────────────

/** Workers for preparing map tiles. One core is left to the page and one to
 *  the browser's own graphics work; more than three was not measured, and each
 *  costs memory. `current` is MapLibre's own choice (Safari's is higher than one). */
export function mapWorkerCount(cores: number | undefined, memoryGB: number | undefined, current = 1): number {
  const c = Number.isFinite(cores) ? (cores as number) : 0;
  const lowMemory = memoryGB != null && memoryGB <= 2;
  const want = lowMemory || c < 3 ? 1 : c < 4 ? 2 : 3;
  return Math.max(1, current, want);
}

// ── 3a. tile zoom arithmetic ────────────────────────────────────────────────

/** MapLibre's CalculateTileZoomFunction */
export type TileZoomFn = (requestedCenterZoom: number, distanceToTile2D: number, distanceToTileZ: number,
  distanceToCenter3D: number, cameraVerticalFOV: number) => number;

const rad = (d: number) => (d * Math.PI) / 180;
const scaleZoom = (s: number) => Math.log(s) / Math.LN2;
const HORIZON_DEG = 89.25; // maplibre's maxMercatorHorizonAngle
const MAX_ZOOM_LEVELS_ON_SCREEN = 9.314; // maplibre's defaults for a source
const TILE_COUNT_MAX_MIN_RATIO = 3.0;

function integralOfCosXByP(p: number, x1: number, x2: number): number {
  const numPoints = 10;
  let sum = 0;
  const dx = (x2 - x1) / numPoints;
  for (let i = 0; i < numPoints; i++) {
    const x = x1 + (i + 0.5) / numPoints * (x2 - x1);
    sum += dx * Math.pow(Math.cos(x), p);
  }
  return sum;
}

/**
 * The same function as MapLibre's default, bit for bit. MapLibre evaluates two
 * ten-point integrals for every tile it looks at, but their inputs are the
 * camera's, the same for every tile of every source in a frame; here they are
 * worked out once per camera.
 */
export function createFastTileZoom(): TileZoomFn {
  let keyZ = NaN, keyC = NaN, keyF = NaN;
  let behavior = 0, penalty = 0, minCos = 1;
  return (requestedCenterZoom, distanceToTile2D, distanceToTileZ, distanceToCenter3D, fov) => {
    if (distanceToTileZ !== keyZ || distanceToCenter3D !== keyC || fov !== keyF) {
      keyZ = distanceToTileZ; keyC = distanceToCenter3D; keyF = fov;
      behavior = 2 * ((MAX_ZOOM_LEVELS_ON_SCREEN - 1) /
        scaleZoom(Math.cos(rad(HORIZON_DEG - fov)) / Math.cos(rad(HORIZON_DEG))) - 1);
      const centerPitch = Math.acos(distanceToTileZ / distanceToCenter3D);
      const tileCountPitch0 = 2 * integralOfCosXByP(behavior - 1, 0, rad(fov / 2));
      const highestPitch = Math.min(rad(HORIZON_DEG), centerPitch + rad(fov / 2));
      const lowestPitch = Math.min(highestPitch, centerPitch - rad(fov / 2));
      const tileCount = integralOfCosXByP(behavior - 1, lowestPitch, highestPitch);
      penalty = scaleZoom(Math.max(1, tileCount / tileCountPitch0 / TILE_COUNT_MAX_MIN_RATIO)) / 2;
      minCos = Math.max(0.5, Math.cos(rad(fov / 2)));
    }
    const thisTilePitch = Math.atan(distanceToTile2D / distanceToTileZ);
    const distanceToTile3D = Math.hypot(distanceToTile2D, distanceToTileZ);
    let z = requestedCenterZoom;
    z = z + scaleZoom(distanceToCenter3D / distanceToTile3D / minCos);
    z += behavior * scaleZoom(Math.cos(thisTilePitch)) / 2;
    z -= penalty;
    return z;
  };
}

interface SourceLike { calculateTileZoom?: TileZoomFn }
interface SourceMapLike {
  addSource(id: string, spec: never): unknown;
  getSource(id: string): unknown;
  style?: { tileManagers?: Record<string, TileManagerLike | undefined> };
  on?(event: string, f: () => void): unknown;
  off?(event: string, f: () => void): unknown;
}

/** Give every source, present and future, the fast tile zoom function. A
 *  source with its own function keeps it. Returns the undo. */
export function installFastTileZoom(map: SourceMapLike, fast: TileZoomFn = createFastTileZoom()): () => void {
  const give = (src: unknown) => {
    const s = src as SourceLike | null | undefined;
    if (s && typeof s === "object" && s.calculateTileZoom === undefined) s.calculateTileZoom = fast;
  };
  const orig = map.addSource;
  const wrapped = function (this: unknown, id: string, spec: never): unknown {
    const r = orig.call((this ?? map) as SourceMapLike, id, spec);
    give(map.getSource(id));
    return r;
  };
  map.addSource = wrapped;
  // The sources of the map's own style (the photo) are made a moment after the map is. Without this they were the only
  // ones left with the slow function, and the photo has the most tiles of all.
  const all = () => { for (const id of Object.keys(map.style?.tileManagers ?? {})) give(map.getSource(id)); };
  all();
  map.on?.("style.load", all);
  return () => { map.off?.("style.load", all); if (map.addSource === wrapped) map.addSource = orig; };
}

// ── 3b. a fixed time per frame for source updates ───────────────────────────

/** time per frame for working out which tiles are visible */
export const SOURCE_UPDATE_BUDGET_MS = 4;
/** at least this many sources are updated per frame, however slow the machine */
export const SOURCE_UPDATE_MIN = 6;

interface TileManagerLike { update(transform: unknown, terrain?: unknown): void; usedForTerrain?: boolean }
interface BudgetStyle {
  tileManagers?: Record<string, TileManagerLike>;
  _updateSources?: (transform: unknown) => void;
}
interface BudgetMap {
  style?: BudgetStyle;
  terrain?: { tileManager?: GroundTiles } | null;
  on?(type: string, f: () => void): unknown;
  off?(type: string, f: () => void): unknown;
  _sourcesDirty?: boolean;
  _update?: (updateStyle?: boolean) => unknown;
}
export interface SourceUpdateBudget {
  /** whole passes finished, frames that stopped early, sources still owed, camera steps too small to look again */
  stats(): { passes: number; partial: number; owed: number; steps: number };
  dispose(): void;
}

interface CameraLike {
  center?: { lng: number; lat: number };
  zoom?: number; pitch?: number; bearing?: number; roll?: number; elevation?: number; width?: number; height?: number;
}
const cameraKey = (t: unknown): string => {
  const c = (t ?? {}) as CameraLike;
  return `${c.center?.lng},${c.center?.lat},${c.zoom},${c.pitch},${c.bearing},${c.roll},${c.elevation},${c.width},${c.height}`;
};

/** A camera that has moved less than this since the sources were last gone through is where it was, in pixels ... */
export const SMALL_STEP_PX = 3;
/** ... and for this long. */
export const SMALL_STEP_MS = 250;

/** How far the picture moved between two cameras, in pixels at most, near the middle of the view. */
export function stepPx(a: CameraLike | null, b: CameraLike): number {
  if (!a?.center || !b.center || a.zoom === undefined || b.zoom === undefined || a.width !== b.width || a.height !== b.height) return Infinity;
  const perDeg = (512 / 360) * 2 ** b.zoom, reach = Math.hypot(b.width ?? 0, b.height ?? 0) / 2, r = Math.PI / 180;
  const lng = (b.center.lng - a.center.lng) * perDeg, lat = ((b.center.lat - a.center.lat) * perDeg) / Math.max(0.05, Math.cos(b.center.lat * r));
  const up = ((b.elevation ?? 0) - (a.elevation ?? 0)) * (perDeg * 360) / (40075017 * Math.max(0.05, Math.cos(b.center.lat * r)));
  const turn = ((b.bearing ?? 0) - (a.bearing ?? 0)) * r, tilt = ((b.pitch ?? 0) - (a.pitch ?? 0)) * r, roll = ((b.roll ?? 0) - (a.roll ?? 0)) * r;
  return Math.hypot(lng, lat) + Math.abs(up) + reach * (Math.abs(turn) + Math.abs(tilt) + Math.abs(roll) + Math.abs(b.zoom - a.zoom) * Math.LN2);
}
const cameraOf = (t: unknown): CameraLike => {
  const c = (t ?? {}) as CameraLike;
  return { center: c.center && { lng: c.center.lng, lat: c.center.lat }, zoom: c.zoom, pitch: c.pitch, bearing: c.bearing, roll: c.roll, elevation: c.elevation, width: c.width, height: c.height };
};
interface GroundTiles { _renderableTilesKeys?: string[]; update?(transform: unknown, terrain: unknown): void }

/**
 * Replace style._updateSources with one that stops after `budgetMs` and goes on
 * from there on the next frame.
 *
 *  · `first` (the base imagery), the terrain's own source and any source that
 *    has never been updated are done on every call, before the budget starts.
 *  · Anything that asks MapLibre for an update (a camera move, a landed tile,
 *    new data) goes through map._update, and makes every source owed again;
 *    the walk resumes after the last one served, so none is starved.
 *  · The budget holds only while the camera moves. On the first frame with the
 *    same camera as the last one everything owed is done at once, so a map at
 *    rest draws no extra frames and goes idle when it always did (the first
 *    version kept the budget at rest: live layers asked again before the walk
 *    was over, and the map never reached idle).
 *  · With few layers the budget is never reached and nothing changes.
 *  · SMALL STEPS (2026-12-29). A camera riding with a plane moves half a pixel to
 *    a pixel a frame, and on every frame all sources worked out their tiles anew,
 *    with the same answer. When nothing but the camera asked, and it has moved
 *    less than SMALL_STEP_PX since they last did, for at most SMALL_STEP_MS, they
 *    don't. Anything else (a tile that lands, new data, a layer, a zoom) and a new
 *    piece of 3D ground has them all look in that same frame, and so does a camera
 *    that stops.
 */
export function installSourceUpdateBudget(map: unknown, opts: {
  /** a function when the time follows the frame (framePace.ts); `spent` hears what was used */
  first?: readonly string[]; budgetMs?: number | (() => number); min?: number; now?: () => number; spent?: (ms: number) => void;
} = {}): SourceUpdateBudget {
  const m = map as BudgetMap;
  const style = m.style;
  const none: SourceUpdateBudget = { stats: () => ({ passes: 0, partial: 0, owed: 0, steps: 0 }), dispose: () => undefined };
  if (!style || typeof style._updateSources !== "function" || typeof m._update !== "function") return none;

  const first = new Set(opts.first ?? []);
  const given = opts.budgetMs ?? SOURCE_UPDATE_BUDGET_MS;
  const min = opts.min ?? SOURCE_UPDATE_MIN;
  const now = opts.now ?? (() => performance.now());
  const seen = new WeakSet<object>();
  const owed = new Set<string>();
  let asked = true; // something outside asked for an update since the last call
  let after = ""; // the last source served
  let camera = "";
  let passes = 0, partial = 0, steps = 0;
  let asks = 0, moves = 0; // how often an update was asked for, and how often only because the camera moved
  let from: CameraLike | null = null, since = -Infinity; // the camera all sources were last asked to look from
  let small = false, rest: ReturnType<typeof setTimeout> | null = null;

  const stockUpdate = m._update;
  const stockSources = style._updateSources;
  const askUpdate = function (this: unknown, updateStyle?: boolean): unknown {
    asked = true; asks++;
    return stockUpdate.call(this ?? m, updateStyle);
  };
  // MapLibre's own listener, first in the row, has asked by now
  const onMove = () => { moves++; };
  // new ground gets its layers in the same frame, also between two looks
  const ground = new WeakSet<object>(), undoGround: (() => void)[] = [];
  const watchGround = (g: GroundTiles | undefined) => {
    if (!g || ground.has(g) || typeof g.update !== "function") return;
    ground.add(g);
    const stock = g.update, own = Object.prototype.hasOwnProperty.call(g, "update");
    let keys = g._renderableTilesKeys?.join();
    const update = function (this: GroundTiles, transform: unknown, terrain: unknown): void {
      stock.call(this, transform, terrain);
      const is = this._renderableTilesKeys?.join();
      if (is !== keys && small) { from = null; asked = true; camera = ""; style._updateSources!(transform); }
      keys = is;
    };
    g.update = update;
    undoGround.push(() => { if (g.update === update) { if (own) g.update = stock; else delete g.update; } });
  };
  const updateSources = function (this: BudgetStyle, transform: unknown): void {
    const tms = this.tileManagers ?? {};
    const ids = Object.keys(tms);
    small = asked && moves > 0 && asks === moves && now() - since < SMALL_STEP_MS && stepPx(from, transform as CameraLike) < SMALL_STEP_PX;
    asks = moves = 0;
    if (small) {
      steps++;
      asked = false;
      watchGround(m.terrain?.tileManager);
      // the camera may stop here: then they look once more
      if (rest) clearTimeout(rest);
      rest = setTimeout(() => { rest = null; from = null; askUpdate.call(m); }, SMALL_STEP_MS);
    } else if (asked) {
      asked = false; from = cameraOf(transform); since = now();
      if (rest) { clearTimeout(rest); rest = null; }
      for (const id of ids) owed.add(id);
    }
    for (const id of ids) {
      const tm = tms[id];
      if (small ? seen.has(tm) : !first.has(id) && !tm.usedForTerrain && seen.has(tm)) continue;
      tm.update(transform, m.terrain);
      seen.add(tm);
      owed.delete(id);
    }
    const cam = cameraKey(transform);
    const moving = cam !== camera;
    camera = cam;
    const t0 = now(), budget = typeof given === "function" ? given() : given;
    const at = ids.indexOf(after); // -1 (gone or never set) starts at the beginning
    let served = 0;
    for (let i = 1; i <= ids.length && owed.size; i++) {
      const id = ids[(at + i) % ids.length];
      if (!owed.has(id)) continue;
      if (moving && served >= min && now() - t0 >= budget) break;
      tms[id].update(transform, m.terrain);
      owed.delete(id);
      after = id;
      served++;
    }
    opts.spent?.(now() - t0);
    for (const id of owed) if (!(id in tms)) owed.delete(id); // removed meanwhile
    if (owed.size) { partial++; m._sourcesDirty = true; } else passes++;
  };
  m._update = askUpdate;
  style._updateSources = updateSources;
  m.on?.("move", onMove);
  return {
    stats: () => ({ passes, partial, owed: owed.size, steps }),
    dispose: () => {
      m.off?.("move", onMove);
      if (rest) clearTimeout(rest);
      for (const undo of undoGround) undo();
      if (m._update === askUpdate) m._update = stockUpdate;
      if (style._updateSources === updateSources) style._updateSources = stockSources;
    },
  };
}

// ── 4. checking a new layer without copying the whole style ─────────────────

interface ValidatingStyle {
  _validate?: (...args: unknown[]) => unknown;
  serialize?: () => unknown;
  stylesheet?: Record<string, unknown>;
  tileManagers?: Record<string, { serialize(): unknown } | undefined>;
}

/**
 * While MapLibre validates one new layer, source or filter, let it read the
 * style through a view instead of a deep copy. The validator looks at two
 * things: the source the layer names, which is copied when it is read, and
 * the list of layers, which only a layer with a `ref` needs and which still
 * comes from MapLibre's own serialize(). Outside validation serialize() is
 * untouched. Returns the undo.
 */
export function installFastValidation(map: unknown): () => void {
  const style = (map as { style?: ValidatingStyle } | null)?.style;
  if (!style || typeof style._validate !== "function" || typeof style.serialize !== "function") return () => undefined;
  const stockValidate = style._validate;
  const view = (s: ValidatingStyle, full: () => unknown) => {
    let all: { layers?: unknown } | undefined;
    return {
      ...s.stylesheet,
      sources: new Proxy({}, { get: (_t, id) => (typeof id === "string" ? s.tileManagers?.[id]?.serialize() : undefined) }),
      get layers() { return (all ??= full.call(s) as { layers?: unknown })?.layers; },
    };
  };
  const wrapped = function (this: ValidatingStyle, ...args: unknown[]): unknown {
    const own = Object.prototype.hasOwnProperty.call(this, "serialize");
    const full = this.serialize as () => unknown;
    this.serialize = () => view(this, full);
    try {
      return stockValidate.apply(this, args);
    } finally {
      if (own) this.serialize = full; else delete this.serialize;
    }
  };
  style._validate = wrapped;
  return () => { if (style._validate === wrapped) style._validate = stockValidate; };
}

// ── 5. label visibility: only the layers that changed ───────────────────────

type OpacityUpdater = (this: object, layer: { id: string }, tiles: unknown) => void;
interface PlacingStyle {
  _updatePlacement?: (...args: unknown[]) => unknown;
  placement?: object;
  crossTileSymbolIndex?: { addLayer?: (layer: { id: string }, ...rest: unknown[]) => boolean };
}

/**
 * style._updatePlacement ends with updateLayerOpacities for every symbol layer
 * when a new placement was committed OR any layer's symbol tiles changed. In
 * the second case the placement is the one of the last frame, and a layer
 * whose tiles did not change would get the values it already holds. This skips
 * exactly those calls. Returns the undo and a count of calls made and skipped.
 */
export function installLabelUpdateFilter(map: unknown): { stats(): { done: number; skipped: number }; dispose(): void } {
  const style = (map as { style?: PlacingStyle } | null)?.style;
  const index = style?.crossTileSymbolIndex;
  let done = 0, skipped = 0;
  const stats = () => ({ done, skipped });
  if (!style || typeof style._updatePlacement !== "function" || typeof index?.addLayer !== "function") return { stats, dispose: () => undefined };

  let inside = false;
  let held: object | undefined; // the placement every bucket was last written from
  const changed = new Set<string>();
  const stockAdd = index.addLayer;
  const add = function (this: object, layer: { id: string }, ...rest: unknown[]): boolean {
    const c = stockAdd.call(this as never, layer, ...rest);
    if (c) changed.add(layer.id);
    return c;
  };
  index.addLayer = add;

  // `placement` is replaced on every commit, so its method is filtered on the class
  type Proto = { updateLayerOpacities?: OpacityUpdater };
  const filtered: { on: Proto | null } = { on: null };
  let stockOpacities: OpacityUpdater | undefined;
  const opacities: OpacityUpdater = function (this, layer, tiles) {
    if (inside && this === held && !changed.has(layer.id)) { skipped++; return; }
    done++;
    (stockOpacities as OpacityUpdater).call(this, layer, tiles);
  };
  const stockPlace = style._updatePlacement;
  const place = function (this: PlacingStyle, ...args: unknown[]): unknown {
    changed.clear();
    if (!filtered.on && this.placement) {
      const p = Object.getPrototypeOf(this.placement) as Proto;
      if (typeof p.updateLayerOpacities === "function") { filtered.on = p; stockOpacities = p.updateLayerOpacities; p.updateLayerOpacities = opacities; }
    }
    inside = true;
    try {
      return stockPlace.apply(this, args);
    } finally {
      inside = false;
      held = this.placement;
    }
  };
  style._updatePlacement = place;
  return {
    stats,
    dispose: () => {
      if (style._updatePlacement === place) style._updatePlacement = stockPlace;
      if (index.addLayer === add) index.addLayer = stockAdd;
      if (filtered.on?.updateLayerOpacities === opacities) filtered.on.updateLayerOpacities = stockOpacities;
      filtered.on = null;
    },
  };
}

// ── 6. label placement: catch up when the camera rests ──────────────────────

/** share of a frame that label placement may take with the camera at rest. It was
 *  half of a smoothed frame that had placement itself in it: in the second after a
 *  fast zoom out labels took 70 to 110 ms of each frame with 30 to 45 for all the
 *  rest (owner's PC, 43 layers, 2026-12-28) */
export const PLACEMENT_SHARE_STILL = 0.4;
/** and never longer than this at once, ms */
export const PLACEMENT_SLICE_MAX_MS = 120;
/** rounds that are hurried after the camera stops or a tile's labels change */
const CATCH_UP_ROUNDS = 2;
const FRAME_CAP_MS = 400; // a hidden tab's pause is not a frame

/** time for placement in one frame whose other work takes `restMs`; 0 = MapLibre's own 2 ms and no more */
export function placementSliceMs(restMs: number, moving: boolean): number {
  if (moving) return 0;
  return Math.min(PLACEMENT_SLICE_MAX_MS, Math.min(FRAME_CAP_MS, Math.max(0, restMs)) * PLACEMENT_SHARE_STILL / (1 - PLACEMENT_SHARE_STILL));
}

interface Pauseable { isDone(): boolean; continuePlacement(...args: unknown[]): void; _inProgressLayer?: object; _forceFullPlacement?: boolean }
interface LayerRound { continuePlacement(tiles: unknown, placement: unknown, boxes: unknown, layer: unknown, pause: () => boolean): boolean }

/**
 * MapLibre pauses a round of placement after 2 ms and resumes it on the next
 * frame. With the camera at rest it is resumed at once, within the same frame,
 * until placementSliceMs() is used up. Returns the undo.
 *
 * Only until the labels have caught up: two rounds after the camera stops or a
 * tile's labels change (one may be under way with the old view). After that a
 * still map that is drawn for moving satellites or planes keeps MapLibre's 2 ms,
 * or every one of those frames would be half as long again for nothing.
 */
export function installPlacementPace(map: unknown, now: () => number = () => performance.now(), spread: {
  /** what placement may take of a frame while the map moves, at most MapLibre's own 2 ms */
  movingMs?: () => number; spent?: (ms: number) => void;
} = {}): () => void {
  type AddLayer = (...args: unknown[]) => boolean;
  const style = (map as { style?: { _updatePlacement?: (...args: unknown[]) => unknown; pauseablePlacement?: Pauseable; crossTileSymbolIndex?: { addLayer?: AddLayer } } } | null)?.style;
  if (!style || typeof style._updatePlacement !== "function") return () => undefined;
  let camera = "", moving = true, owed = CATCH_UP_ROUNDS;
  let restMs = 16; // smoothed time between two frames in a row, without placement's own
  let spent = 0; // placement's own in the last one
  let lastAt = 0, wantsMore = false;
  const paced: { on: Pauseable | null } = { on: null };
  let stockContinue: Pauseable["continuePlacement"] | undefined;
  // MapLibre asks after each tile and each part of a layer whether its 2 ms are over. Here is where less is answered.
  let endAt = Infinity;
  const layers: { on: LayerRound | null; stock?: LayerRound["continuePlacement"] } = { on: null };
  const layerRound: LayerRound["continuePlacement"] = function (this: LayerRound, tiles, placement, boxes, layer, pause) {
    return (layers.stock as LayerRound["continuePlacement"]).call(this, tiles, placement, boxes, layer, endAt === Infinity ? pause : () => now() >= endAt || pause());
  };
  const cont = function (this: Pauseable, ...args: unknown[]): void {
    const t0 = now();
    const run = stockContinue as Pauseable["continuePlacement"];
    endAt = moving && spread.movingMs && !this._forceFullPlacement ? t0 + spread.movingMs() : Infinity;
    try { run.apply(this, args); } finally { endAt = Infinity; }
    if (!layers.on && spread.movingMs && this._inProgressLayer) { // a class of its own, seen first when a round pauses
      const c = Object.getPrototypeOf(this._inProgressLayer) as LayerRound;
      if (typeof c.continuePlacement === "function") { layers.on = c; layers.stock = c.continuePlacement; c.continuePlacement = layerRound; }
    }
    const slice = owed ? placementSliceMs(restMs, moving) : 0;
    while (!this.isDone() && now() - t0 < slice) run.apply(this, args);
    spent = now() - t0;
    if (moving) spread.spent?.(spent);
    if (owed && !moving && this.isDone()) owed--;
  };
  const index = style.crossTileSymbolIndex, stockAdd = index?.addLayer;
  const add: AddLayer = function (this: unknown, ...args) {
    const changed = (stockAdd as AddLayer).apply(this, args);
    if (changed) owed = CATCH_UP_ROUNDS;
    return changed;
  };
  if (index && typeof stockAdd === "function") index.addLayer = add;
  const stockPlace = style._updatePlacement;
  const place = function (this: typeof style, ...args: unknown[]): unknown {
    const at = now();
    // only when the last call asked for this frame: otherwise the gap is rest, not work
    if (wantsMore) restMs += (Math.min(FRAME_CAP_MS, Math.max(0, at - lastAt - spent)) - restMs) * 0.4;
    lastAt = at; spent = 0;
    const cam = cameraKey(args[0]);
    moving = cam !== camera;
    camera = cam;
    if (moving) owed = CATCH_UP_ROUNDS;
    if (!paced.on && this.pauseablePlacement) {
      const p = Object.getPrototypeOf(this.pauseablePlacement) as Pauseable;
      if (typeof p.continuePlacement === "function" && typeof p.isDone === "function") {
        paced.on = p; stockContinue = p.continuePlacement; p.continuePlacement = cont;
      }
    }
    const more = stockPlace.apply(this, args);
    wantsMore = more === true;
    return more;
  };
  style._updatePlacement = place;
  return () => {
    if (style._updatePlacement === place) style._updatePlacement = stockPlace;
    if (index && index.addLayer === add) index.addLayer = stockAdd;
    if (paced.on && stockContinue && paced.on.continuePlacement === cont) paced.on.continuePlacement = stockContinue;
    if (layers.on && layers.stock && layers.on.continuePlacement === layerRound) layers.on.continuePlacement = layers.stock;
    layers.on = null;
    paced.on = null;
  };
}
