// seaFloor - how deep the sea is under the cables in view, from the same open
// Terrain Tiles the 3D sea floor is drawn from, at a level that fits the view.
//
// WHY ITS OWN (2026-12-28, found in a test of the whole build): the cables read
// lib/elevation.ts, always at level 9 and into 64 places. West of Ireland on a
// 1440 px window that is 127 tiles under the cables: they pushed each other
// out, so half the cables never got a floor, and the planes' ground heights went
// with them.
// Here a view is at most ACROSS tiles wide whatever its size or zoom, so what
// it needs always fits (cableDepth.test.ts counts it), and the store is separate.

import { ELEV_CACHE_CAP, ELEV_ERROR_RETRY_MS, ELEV_TILE_Z, bilinearSample, evictionOrder, planElevationTiles, tileCoord, type TileReq } from "../elevation.ts";

/** tiles kept: 64 of 128 KB */
export const FLOOR_CACHE_CAP = ELEV_CACHE_CAP;
/** a view is at most this many tiles across */
export const FLOOR_ACROSS = 9;
const MIN_LEVEL = 2;
const AT_ONCE = 8;

/** The finest level at which a round view of this radius is no more than FLOOR_ACROSS tiles wide. */
export function floorLevel(lat: number, radiusKm: number): number {
  const wide = (FLOOR_ACROSS * 40075 * Math.max(0.1, Math.cos((lat * Math.PI) / 180))) / (2 * Math.max(1, radiusKm));
  return Math.max(MIN_LEVEL, Math.min(ELEV_TILE_Z, Math.floor(Math.log2(wide))));
}

interface Tile { state: "pending" | "ready" | "error"; at: number; grid?: Int16Array; size?: number }
export type FloorAnswer = { key: string; size?: number; grid?: Int16Array; error?: string };
/** gets one tile and answers later; the page's is a worker of its own (elevationWorker.ts) */
export interface FloorLoader { ask(key: string, url: string): void; dispose(): void }

function workerLoader(answer: (a: FloorAnswer) => void): FloorLoader {
  const w = new Worker(new URL("../elevationWorker.ts", import.meta.url), { type: "module" }), out = new Set<string>();
  w.onmessage = (e: MessageEvent<FloorAnswer>) => { out.delete(e.data.key); answer(e.data); };
  w.onerror = () => { for (const key of [...out]) { out.delete(key); answer({ key, error: "worker" }); } };
  return { ask: (key, url) => { out.add(key); w.postMessage({ key, url }); }, dispose: () => w.terminate() };
}

export class SeaFloor {
  /** goes up with every tile that lands */
  landed = 0;
  private readonly tiles = new Map<string, Tile>();
  private queue: TileReq[] = [];
  private busy = 0;
  private clock = 0;
  private loader: FloorLoader | null = null;
  private readonly make: (answer: (a: FloorAnswer) => void) => FloorLoader;
  constructor(make: (answer: (a: FloorAnswer) => void) => FloorLoader = workerLoader) { this.make = make; }

  private known = (key: string): "ready" | "pending" | "error-fresh" | "absent" => {
    const t = this.tiles.get(key);
    if (!t) return "absent";
    return t.state !== "error" ? t.state : Date.now() - t.at < ELEV_ERROR_RETRY_MS ? "error-fresh" : "absent";
  };

  /** ask for the floor under these points; takes the place of what was still waiting for an earlier view */
  want(points: ReadonlyArray<{ lon: number; lat: number }>, center: { lon: number; lat: number }, level: number): void {
    this.queue = planElevationTiles(points, this.known, { center, z: level, max: FLOOR_CACHE_CAP });
    this.pump();
  }

  private pump(): void {
    while (this.busy < AT_ONCE && this.queue.length) {
      const t = this.queue.shift()!;
      if (this.known(t.key) !== "absent") continue;
      this.busy++;
      this.tiles.set(t.key, { state: "pending", at: Date.now() });
      this.loader ??= this.make((a) => this.take(a));
      this.loader.ask(t.key, `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/${t.key}.png`);
    }
  }

  private take(a: FloorAnswer): void {
    this.busy--;
    if (a.grid && a.size) { this.tiles.set(a.key, { state: "ready", at: ++this.clock, grid: a.grid, size: a.size }); this.landed++; }
    else this.tiles.set(a.key, { state: "error", at: Date.now() });
    // least lately read first; the ones that failed hold no picture and are not counted
    const held = [...this.tiles].filter(([, t]) => t.state !== "error");
    for (const k of evictionOrder(held, FLOOR_CACHE_CAP)) this.tiles.delete(k);
    this.pump();
  }

  /** The floor at a point, metres. `wait`: its own tile is still to come; until then the next coarser or finer one held answers. */
  at(lon: number, lat: number, level: number): { m: number | null; wait: boolean } {
    let wait = false;
    for (const z of [level, level - 1, level + 1, level - 2, level - 3]) {
      const c = tileCoord(lon, lat, z), x = Math.floor(c.x), y = Math.floor(c.y), key = `${z}/${x}/${y}`, t = this.tiles.get(key);
      if (z === level) { const k = this.known(key); wait = k === "pending" || k === "absent"; }
      if (t?.state !== "ready" || !t.grid || !t.size) continue;
      t.at = ++this.clock;
      return { m: bilinearSample(t.grid, t.size, (c.x - x) * t.size, (c.y - y) * t.size), wait };
    }
    return { m: null, wait };
  }

  dispose(): void { this.loader?.dispose(); this.loader = null; this.tiles.clear(); this.queue = []; this.busy = 0; }
}
