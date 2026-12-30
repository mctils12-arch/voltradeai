// DRAPE-ORDER GUARD — keeps every terrain-draped style layer in ONE
// contiguous run at the bottom of the style, permanently.
//
// WHY (probe-proven 2026-07-20, scratchpad/perf_audit/mechanism.mjs): with
// 3D terrain on, MapLibre renders draped layer types (background/fill/
// line/raster/hillshade/color-relief — LAYERS_TO_TEXTURES, maplibre
// render_to_texture.ts) into per-tile textures. CONSECUTIVE draped layers
// share one texture "stack"; a custom layer sandwiched between draped
// layers SPLITS the stack, and a split defeats the cross-frame texture
// cache entirely — every visible tile re-rasterizes every frame. Measured:
// aircraft-3d buried under aircraft-veclines = 588ms/frame with 12 texture
// allocations per frame; the same layer moved to the top = 180ms/frame
// with 0 (the full "terrain very laggy" report). A no-op render at the
// buried position still cost 585ms — position is everything.
//
// THE RULE IS WIDER THAN CUSTOM LAYERS (root cause of the 2026-12-07
// recurrence, owner: "the system is slow in general with many layer on").
// MapLibre opens a new stack at ANY layer that is not draped — symbol,
// circle, heatmap, fill-extrusion and custom alike (render_to_texture.ts
// renderLayer: `if (!this._prevType || !LAYERS_TO_TEXTURES[this._prevType])
// this._stacks.push([])`). And two stacks are already fatal to the cache:
// each stack ends with `pool.freeAllObjects()`, and the next stack's
// `getOrCreateFreeObject()` hands back those same textures and re-stamps
// them, so the first stack's stamp never matches on the next frame. The
// first-visit set happens to make one stack; almost any layer with a fill
// or a line, switched on after a layer with an icon, makes two or more.
// Measured on production v1.0.1608, 25 layers on, software GL, same page
// and same layers, ONLY the order changed: 3 stacks = ~1,490 ms/frame with
// 421 draw calls into terrain textures EVERY frame; 1 stack = ~112 ms with
// 0. So the invariant is: no draped layer above a non-draped one.
//
// The burial is an add-ORDER accident (layers mount in async order all
// over datamap.tsx, later layers append on top), so the guard repairs the
// order on every styledata event, in two idempotent passes:
//   1. buried CUSTOM layers float to the top (unchanged since 2026-07-20:
//      the 3D craft / track / orbit renderers draw above ground overlays);
//   2. every draped layer still above a non-draped one SINKS to just
//      beneath the first non-draped layer. Relative order is kept inside
//      the draped run and inside the rest, so only "does this fill or line
//      draw over that icon or label" changes — and the answer becomes the
//      cartographic one: areas and lines under points and labels.
// Once the order is clean neither pass moves anything, so the styledata
// their own moveLayer fires terminates the loop. A layer added tomorrow
// needs no knowledge of any of this: the cost of a draped layer at rest is
// one bake, however many there are.

export const DRAPED_TYPES: ReadonlySet<string> = new Set([
  "background", "fill", "line", "raster", "hillshade", "color-relief",
]);

export interface OrderedLayer { id: string; type: string }

/** Pure core: ids of custom layers that have at least one DRAPED layer
 *  above them (those are the stack-splitters; a custom layer under only
 *  symbols/circles splits nothing). Order = bottom → top. */
export function buriedCustomIds(layers: OrderedLayer[]): string[] {
  const out: string[] = [];
  for (let i = 0; i < layers.length; i++) {
    if (layers[i].type !== "custom") continue;
    for (let j = i + 1; j < layers.length; j++) {
      if (DRAPED_TYPES.has(layers[j].type)) { out.push(layers[i].id); break; }
    }
  }
  return out;
}

/** How many terrain texture stacks this order makes MapLibre build: one
 *  per maximal run of consecutive draped layers (bottom → top). 0 or 1 is
 *  the only count at which the terrain bake survives from one frame to the
 *  next; 2+ re-bakes every draped layer into every terrain tile each frame.
 *  Counts every layer, visible or not — a hidden layer splits nothing today
 *  but will the moment it is shown, and the guard's invariant is on order. */
export function drapeStackCount(layers: OrderedLayer[]): number {
  let stacks = 0;
  let prevDraped = false;
  for (const l of layers) {
    const draped = DRAPED_TYPES.has(l.type);
    if (draped && !prevDraped) stacks++;
    prevDraped = draped;
  }
  return stacks;
}

export interface DrapeSinkPlan {
  /** draped layers that sit above a non-draped one, bottom → top */
  ids: string[];
  /** the first non-draped layer: each id is moved to just beneath it, in
   *  order, which lands them on top of the existing draped run with their
   *  relative order intact */
  beforeId: string;
}

/** Pure core of pass 2: which draped layers must sink, and beneath what.
 *  null when the order is already one draped run under everything else. */
export function drapeSinkPlan(layers: OrderedLayer[]): DrapeSinkPlan | null {
  const first = layers.findIndex((l) => !DRAPED_TYPES.has(l.type));
  if (first < 0) return null;
  const ids: string[] = [];
  for (let i = first + 1; i < layers.length; i++) {
    if (DRAPED_TYPES.has(layers[i].type)) ids.push(layers[i].id);
  }
  return ids.length ? { ids, beforeId: layers[first].id } : null;
}

/** Minimal structural view of a MapLibre map for the guard (style._order /
 *  _layers are stable public-ish internals; getStyle() omits custom layers
 *  so it cannot be used here). */
interface MapLike {
  style?: { _order?: string[]; _layers?: Record<string, { id: string; type: string } | undefined> };
  moveLayer(id: string, beforeId?: string): void;
  on(ev: string, fn: () => void): unknown;
  off(ev: string, fn: () => void): unknown;
}

/** Read the FULL layer order (custom layers included) off the style
 *  internals. Empty when the style isn't ready — the guard just no-ops. */
export function fullLayerOrder(map: MapLike): OrderedLayer[] {
  try {
    const order = map.style?._order;
    const layers = map.style?._layers;
    if (!order || !layers) return [];
    const out: OrderedLayer[] = [];
    for (const id of order) {
      const l = layers[id];
      if (l) out.push({ id: l.id, type: l.type });
    }
    return out;
  } catch {
    return [];
  }
}

/** The layer a new non-draped layer goes beneath to sit on top of the terrain drape but under every icon, label and
 *  aircraft; undefined (the top) when nothing non-draped is on the map yet. */
export function firstUndrapedId(map: MapLike): string | undefined {
  return fullLayerOrder(map).find((l) => !DRAPED_TYPES.has(l.type))?.id;
}

/** Layers that also belong right over the ground, and that see-through airspace is laid over: the clouds and the drawn city. */
export const UNDER_AIRSPACE: ReadonlySet<string> = new Set(["clouds-3d-view", "vt-city3d"]);

/** The layer see-through airspace goes beneath: under every icon, label and craft, over the ground, the city and the clouds. */
export function airspaceBeforeId(map: MapLike): string | undefined {
  return fullLayerOrder(map).find((l) => !DRAPED_TYPES.has(l.type) && !UNDER_AIRSPACE.has(l.id) && !AIRSPACE_GAS.has(l.id))?.id;
}
const AIRSPACE_GAS: ReadonlySet<string> = new Set(["class-airspace-columns", "flight-restrictions-columns"]);

/** Puts an airspace layer back there: whatever is switched on later lands above it, and pass 1 may have floated it to the top. True
 *  when it moved; once it lies right it never moves again, so this can listen to styledata beside the guard. No-throw. */
export function settleAirspace(map: MapLike, id: string): boolean {
  try {
    const order = fullLayerOrder(map), at = order.findIndex((l) => l.id === id);
    if (at < 0) return false;
    const before = airspaceBeforeId(map), first = before === undefined ? order.length : order.findIndex((l) => l.id === before);
    // right already: under the first of them, with nothing but airspace between, and over the clouds and the city
    if (at < first && order.slice(at + 1).every((l) => !UNDER_AIRSPACE.has(l.id))) return false;
    map.moveLayer(id, before);
    return true;
  } catch { return false; /* style torn down */ }
}

/** Puts a layer that belongs over the ground but under every icon, label and craft (a cloud) back there: whatever is
 *  switched on later lands above it, and pass 1 may have floated it to the top. True when it moved. No-throw. */
export function settleOnDrape(map: MapLike, id: string): boolean {
  try {
    const order = fullLayerOrder(map), first = order.find((l) => !DRAPED_TYPES.has(l.type));
    if (!first || first.id === id || !order.some((l) => l.id === id)) return false;
    map.moveLayer(id, first.id);
    return true;
  } catch { return false; /* style torn down */ }
}

/** Float every buried custom layer to the top (relative order preserved —
 *  they are moved bottom-most first). Returns how many moved. No-throw. */
export function floatBuriedCustomLayers(map: MapLike): number {
  let moved = 0;
  try {
    for (const id of buriedCustomIds(fullLayerOrder(map))) {
      try { map.moveLayer(id); moved++; } catch { /* layer vanished mid-pass */ }
    }
  } catch { /* style torn down */ }
  return moved;
}

/** Sink every draped layer that sits above a non-draped one to just
 *  beneath the first non-draped layer (relative order preserved on both
 *  sides). Returns how many moved. No-throw. */
export function sinkDrapedLayers(map: MapLike): number {
  const plan = drapeSinkPlan(fullLayerOrder(map));
  if (!plan) return 0;
  let moved = 0;
  for (const id of plan.ids) if (moveBeneath(map, id, plan.beforeId)) moved++;
  return moved;
}

/** One guarded move: false when the layer (or its anchor) vanished between
 *  reading the order and moving, or the style was torn down mid-pass. */
function moveBeneath(map: MapLike, id: string, beforeId: string): boolean {
  try {
    map.moveLayer(id, beforeId);
    return true;
  } catch {
    return false;
  }
}

/** Install the guard: repair the order on every styledata (layer adds/
 *  removes fire it) — customs float, then stray draped layers sink.
 *  Reentrancy-safe — a pass only mutates when the order is broken, so the
 *  styledata its own moveLayer fires finds a clean order and stops.
 *  Returns the uninstaller. */
export function installDrapeOrderGuard(map: MapLike): () => void {
  let inPass = false;
  const pass = () => {
    if (inPass) return;
    inPass = true;
    try { floatBuriedCustomLayers(map); sinkDrapedLayers(map); } finally { inPass = false; }
  };
  map.on("styledata", pass);
  pass(); // current state may already be buried
  return () => { try { map.off("styledata", pass); } catch {} };
}
