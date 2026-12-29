// groundLookups — asking the 3D terrain how high the ground is, and what is
// under the mouse, without working out the whole view again for every question.
//
// WHY (owner, 2026-12-28, following a plane over tilted terrain: "everything is
// very laggy"). Two questions the page asks often were each answered from
// scratch, thousands of times in a row:
//
//  A. HOW HIGH IS THE GROUND HERE? MapLibre first finds which ground tiles are
//     in view (coveringTiles, the whole tile tree) only to learn their deepest
//     zoom, then reads one number. 0.1 to 0.35 ms a question on a fast server.
//     The followed plane's track asks up to 6,000 times each time a new position
//     is added (every 5 s or more), its planned route up to 1,536 times every
//     2 s while terrain loads, and the moving ends a dozen times a frame. That
//     is 0.4 to 2 seconds of standstill at a time, more on a laptop.
//  B. WHAT IS UNDER THE MOUSE? Each clickable layer asks twice on every mouse
//     move (is it entered, is it left) and once on every click or tap, and with
//     terrain on each question reads the graphics chip back, which waits for the
//     drawing to end.
//
// WHAT THIS DOES. A: the deepest zoom in view is kept until the camera, the
// terrain or its tiles change, and a quarter of a second while it rides with a
// plane. B: all layers are asked in one question per mouse
// move or tap, and one spot's ground is read once. The answers are MapLibre's own.
// Which ground is under a pixel is worked out in groundRay.ts, without the chip.
//
// Numbers: research/followed_plane_2026-12-28.md. It reads MapLibre internals,
// pinned by groundLookups.test.ts; if one is missing the map behaves as stock.

import { groundWithoutTheChip } from "./groundRay.ts";

type Restore = () => void;
const none: Restore = () => undefined;

// ── A. the height of the ground ─────────────────────────────────────────────

interface TransformLike {
  center: { lng: number; lat: number }; zoom: number; pitch: number; bearing: number; roll?: number;
  elevation: number; width: number; height: number; fov?: number; centerOffset?: { x: number; y: number }; isGlobeRendering?: boolean;
}
interface TerrainLike {
  exaggeration?: number;
  tileManager?: { minzoom: number; maxzoom: number };
  getElevationForLngLat?(p: unknown, tr: TransformLike): number;
  getElevationForLngLatZoom?(p: unknown, zoom: number): number;
  pointCoordinate?(p: { x: number; y: number }): unknown;
}

/** What the tiles in view depend on, as numbers (compared, never joined into text: this runs thousands of times). */
const VIEW: ((t: TransformLike) => number)[] = [
  (t) => t.center.lng, (t) => t.center.lat, (t) => t.zoom, (t) => t.pitch, (t) => t.bearing, (t) => t.roll ?? 0,
  (t) => t.elevation, (t) => t.width, (t) => t.height, (t) => t.fov ?? 0, (t) => t.centerOffset?.x ?? 0, (t) => t.centerOffset?.y ?? 0,
  (t) => (t.isGlobeRendering ? 1 : 0),
];

/** While a plane is followed the camera moves every frame, by a pixel or so, and
 *  the walk came back once a frame. How deep the view reaches does not change with
 *  that: the zoom found stands for this long and this far, center only. */
export const RIDE_MS = 250, RIDE_PX = 64;
const ZOOM = 2; // in VIEW; the center is before it

/**
 * Patch the terrain's class. `forget()` is called when ground tiles arrive: a
 * tile's height decides whether it is in view.
 */
export function heightsWithoutTheWalk(terrain: unknown, now: () => number = () => performance.now()): { forget: Restore; restore: Restore } {
  const nothing = { forget: none, restore: none };
  const proto = terrain ? (Object.getPrototypeOf(terrain) as TerrainLike) : null;
  const stock = proto?.getElevationForLngLat;
  if (!proto || typeof stock !== "function" || typeof proto.getElevationForLngLatZoom !== "function") return nothing;
  let owner: TerrainLike | null = null, seen: TransformLike | null = null, exaggeration: number | undefined, zoom = -1, walked = 0;
  const at: number[] = [];
  const same = (terr: TerrainLike, t: TransformLike): boolean => {
    if (zoom < 0 || owner !== terr || seen !== t || exaggeration !== terr.exaggeration) return false;
    for (let i = ZOOM; i < VIEW.length; i++) if (at[i] !== VIEW[i](t)) return false;
    const lng = VIEW[0](t), lat = VIEW[1](t);
    if (at[0] === lng && at[1] === lat) return true;
    const px = (512 / 360) * Math.pow(2, at[ZOOM]);
    return Math.abs(lng - at[0]) * px < RIDE_PX && Math.abs(lat - at[1]) * px < RIDE_PX * Math.cos((lat * Math.PI) / 180) && now() - walked < RIDE_MS;
  };
  const height = function (this: TerrainLike, p: unknown, t: TransformLike): number {
    if (same(this, t)) return this.getElevationForLngLatZoom!(p, zoom);
    // MapLibre's own answer, and the zoom it found on the way
    const byZoom = this.getElevationForLngLatZoom, own = Object.prototype.hasOwnProperty.call(this, "getElevationForLngLatZoom");
    let found = -1;
    this.getElevationForLngLatZoom = function (this: TerrainLike, q: unknown, z: number) { found = z; return byZoom!.call(this, q, z); };
    try { return stock.call(this, p, t); } finally {
      if (own) this.getElevationForLngLatZoom = byZoom; else delete this.getElevationForLngLatZoom;
      owner = this; seen = t; exaggeration = this.exaggeration; zoom = found; walked = now();
      for (let i = 0; i < VIEW.length; i++) at[i] = VIEW[i](t);
    }
  };
  proto.getElevationForLngLat = height;
  return {
    forget: () => { zoom = -1; },
    restore: () => { if (proto.getElevationForLngLat === height) proto.getElevationForLngLat = stock; },
  };
}

// ── B. what is under the mouse or the finger ────────────────────────────────

interface Feature { layer: { id: string } }
interface Delegated { layers?: string[]; delegates?: Record<string, unknown> }
interface HoverMap {
  fire?(event: unknown, ...rest: unknown[]): unknown;
  queryRenderedFeatures?(where?: unknown, options?: { layers?: unknown }): Feature[];
  getLayer?(id: string): unknown;
  terrain?: TerrainLike | null;
  transform?: TransformLike;
  _delegatedListeners?: Record<string, Delegated[]>;
}

/** every layer that some listener asks about on a mouse move (or a click), once each */
export function hoveredLayers(map: HoverMap, move = "mousemove"): string[] {
  const ids = new Set<string>();
  for (const type in map._delegatedListeners) for (const l of map._delegatedListeners[type]) {
    if (l.delegates?.[move]) for (const id of l.layers ?? []) if (map.getLayer!(id)) ids.add(id);
  }
  return [...ids];
}

/**
 * While a mouse move or a click is told to its listeners, a question about some
 * of the listening layers at that spot is answered from one question about all
 * of them. Any other question goes to MapLibre as before. A click's listener
 * does something (opens a card, moves the map), so on a click the answer is
 * asked for again after each layer that was hit, and when the view has moved.
 */
export function askOncePerMouseMove(map: unknown): Restore {
  const m = map as HoverMap | null;
  const { fire, queryRenderedFeatures: ask } = m ?? {};
  if (!m || typeof fire !== "function" || typeof ask !== "function" || typeof m.getLayer !== "function") return none;
  const ownFire = Object.prototype.hasOwnProperty.call(m, "fire");
  let inside = false;
  const told = function (this: HoverMap, event: unknown, ...rest: unknown[]): unknown {
    const e = event as { type?: string; point?: { x: number; y: number } } | null;
    const type = e?.type, click = type === "click";
    if (inside || !(click || type === "mousemove") || !e!.point || !m._delegatedListeners) return fire.call(this, event, ...rest);
    const point = e!.point;
    let all: Set<string> | null = null, seen: number[] = [];
    const found = new Map<string, Feature[]>();
    const spots = new Map<string, unknown>();
    const forget = () => { all = null; found.clear(); spots.clear(); };
    /** on a click: is this still the view the answers were given for? */
    const look = () => {
      if (!click || !m.transform) return;
      const now = VIEW.map((f) => f(m.transform!));
      if (now.some((n, i) => n !== seen[i])) { forget(); seen = now; }
    };
    const answer = (where?: unknown, options?: { layers?: unknown }): Feature[] => {
      const ids = options?.layers;
      if (where !== point || !Array.isArray(ids) || !ids.length || Object.keys(options!).length !== 1) return ask.call(m, where, options);
      look();
      if (!all) {
        const layers = hoveredLayers(m, type);
        for (const f of ask.call(m, point, { layers })) {
          const list = found.get(f.layer.id);
          if (list) list.push(f); else found.set(f.layer.id, [f]);
        }
        all = new Set(layers);
      }
      if (!ids.every((id) => all!.has(id))) return ask.call(m, where, options);
      const hit = ids.filter((id) => found.has(id));
      if (!hit.length) return [];
      // several layers hit in one question: their common order is MapLibre's to say
      const list = hit.length === 1 ? found.get(hit[0])! : ask.call(m, where, options);
      if (click) forget();
      return list;
    };
    // one spot of the ground is read back from the graphics chip once
    const ground = m.terrain, read = ground?.pointCoordinate;
    const readOnce = function (this: TerrainLike, p: { x: number; y: number }): unknown {
      look();
      const key = `${p.x},${p.y}`;
      if (!spots.has(key)) spots.set(key, read!.call(this, p));
      return spots.get(key);
    };
    inside = true;
    m.queryRenderedFeatures = answer;
    if (ground && typeof read === "function" && !Object.prototype.hasOwnProperty.call(ground, "pointCoordinate")) ground.pointCoordinate = readOnce;
    try { return fire.call(this, event, ...rest); } finally {
      inside = false;
      if (m.queryRenderedFeatures === answer) delete m.queryRenderedFeatures;
      if (ground && ground.pointCoordinate === readOnce) delete ground.pointCoordinate;
    }
  };
  if (Object.prototype.hasOwnProperty.call(m, "queryRenderedFeatures")) return none; // someone else answers
  m.fire = told;
  return () => { if (m.fire === told) { if (ownFire) m.fire = fire; else delete m.fire; } };
}

// ── both, on one map ────────────────────────────────────────────────────────

interface MapLike {
  on?(type: string, f: (e: never) => void): unknown;
  off?(type: string, f: (e: never) => void): unknown;
  terrain?: object | null;
  setTerrain?: unknown;
}

/** Install A and B. The terrain comes later than the map, so A waits for the first one. */
export function installGroundLookups(map: unknown): Restore {
  const m = map as MapLike | null;
  if (!m || typeof m.on !== "function" || typeof m.off !== "function") return none;
  const undoHover = askOncePerMouseMove(map);
  let heights: ReturnType<typeof heightsWithoutTheWalk> | null = null, undoSpots = none;
  const onTerrain = () => {
    if (!heights && m.terrain) { heights = heightsWithoutTheWalk(m.terrain); undoSpots = groundWithoutTheChip(m.terrain); }
    heights?.forget();
  };
  // tiles of any source: cheap to forget, and the terrain's own are among them
  const onData = (e: { tile?: unknown }) => { if (e.tile) heights?.forget(); };
  m.on("terrain", onTerrain);
  m.on("data", onData as (e: never) => void);
  onTerrain();
  return () => {
    m.off!("terrain", onTerrain);
    m.off!("data", onData as (e: never) => void);
    undoSpots();
    heights?.restore();
    undoHover();
  };
}
