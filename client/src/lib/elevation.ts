// GROUND ELEVATION WITHOUT THE 3D MESH (human 2026-07-20: "can we take
// the msl and if we know the ground point and have the whole world mapped
// can we calculate the agl") — yes: the same global terrarium DEM the
// map's mesh uses is a plain public tile set, so AGL never needs the
// Terrain toggle. This module fetches and decodes terrarium tiles
// directly (AWS Open Data Terrain Tiles — the exact bucket the seafloor
// mesh already consumes, so the licensing/attribution posture is already
// established) and answers point queries from a small decoded-tile cache.
//
// HONESTY: this is the same measured DEM the 3D terrain renders — SRTM/
// ETOPO-class ground truth, not an estimate. Queries return null while a
// tile is in flight (callers show "—" and re-read on their next tick,
// never 0-as-ground).
//
// Pure math (tile addressing, terrarium decode, bilinear sampling) is
// exported for unit tests; only fetch/decode touches the DOM.

/** sampling zoom: ~150 m/px at mid-latitudes — right for an AGL readout
 *  and a track ground profile; one tile spans ~80 km so a long track
 *  needs only a handful. */
import { decodeTerrariumRGBA, terrariumDecode } from "./elevationDecode";

export const ELEV_TILE_Z = 9;
/** four times as sharp (~20 to 40 m/px), one tile ~10 to 20 km: whether a ship's track crosses land (lib/shipTrack) */
export const ELEV_FINE_Z = 11;
/** decoded-tile LRU cap (each ≈ 128 KB as Int16 meters → ≤ 8 MB, Law IV).
 *  40 → 64 (A3, 2026-12-05): a z8 viewport at 1440 px spans ~77 z9 tiles,
 *  so 40 evicted tiles the next poll asked for again. */
export const ELEV_CACHE_CAP = 64;
/** At most this many tiles download/decode at once (Law II.6). */
export const ELEV_MAX_IN_FLIGHT = 8;
/** At most this many tiles one prefetch call may queue, nearest the view
 *  centre first; the next call re-plans from the then-current view. */
export const ELEV_PREFETCH_MAX = 24;
/** A failed tile is not asked for again for this long. */
export const ELEV_ERROR_RETRY_MS = 5 * 60_000;

const TILE_URL = (z: number, x: number, y: number) =>
  `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/${z}/${x}/${y}.png`;

/** lon/lat → tile x/y (float — integer part is the tile, fraction the
 *  in-tile position). Standard web-mercator tiling. Pure. */
export function tileCoord(lon: number, lat: number, z: number): { x: number; y: number } {
  const n = Math.pow(2, z);
  let x = ((lon + 180) / 360) * n;
  x = ((x % n) + n) % n; // antimeridian wrap
  const latR = (Math.max(-85.051129, Math.min(85.051129, lat)) * Math.PI) / 180;
  let y = ((1 - Math.log(Math.tan(latR) + 1 / Math.cos(latR)) / Math.PI) / 2) * n;
  y = Math.max(0, Math.min(n - 1e-9, y)); // float epsilon at the poles
  return { x, y };
}

/** terrarium RGB → meters. Pure. */
export { terrariumDecode, decodeTerrariumRGBA };

/** bilinear sample of a decoded Int16 meter grid (size×size). fx/fy in
 *  pixel coordinates (0..size-1 range, clamped). Pure. */
export function bilinearSample(grid: Int16Array, size: number, fx: number, fy: number): number {
  const cx = Math.max(0, Math.min(size - 1, fx));
  const cy = Math.max(0, Math.min(size - 1, fy));
  const x0 = Math.floor(cx), y0 = Math.floor(cy);
  // clamp the far neighbors INSIDE the grid: at the exact edge (and on a
  // 1×1 grid) the +1 read would be out of bounds — undefined × weight 0
  // is NaN, not 0
  const x1 = Math.min(x0 + 1, size - 1), y1 = Math.min(y0 + 1, size - 1);
  const dx = cx - x0, dy = cy - y0;
  const g = (x: number, y: number) => grid[y * size + x];
  return (
    g(x0, y0) * (1 - dx) * (1 - dy) +
    g(x1, y0) * dx * (1 - dy) +
    g(x0, y1) * (1 - dx) * dy +
    g(x1, y1) * dx * dy
  );
}

interface TileEntry {
  state: "pending" | "ready" | "error";
  grid?: Int16Array;
  size?: number;
  at: number;
}

const cache = new Map<string, TileEntry>();

/** Pure: which cache keys to drop to get back under `cap` — the least
 *  recently used ready/error entries; in-flight ones are never dropped. */
export function evictionOrder(entries: ReadonlyArray<[string, { state: string; at: number }]>, cap: number): string[] {
  const over = entries.length - cap;
  if (over <= 0) return [];
  return entries
    .filter(([, e]) => e.state !== "pending")
    .sort((a, b) => a[1].at - b[1].at)
    .slice(0, over)
    .map(([k]) => k);
}

const evictIfNeeded = () => {
  for (const k of evictionOrder(Array.from(cache.entries()), ELEV_CACHE_CAP)) cache.delete(k);
};

export interface TileReq { key: string; z: number; x: number; y: number }

/**
 * Pure: the tiles a prefetch should ask for. Deduplicated, nothing already
 * cached or in flight (a recent error counts as cached until it expires),
 * nearest the view centre first, at most `max`. A viewport of thousands of
 * low aircraft used to request every tile under them at once — 1,164 z9
 * tiles in one orbit-to-street zoom (A2 baseline, 2026-12-05) against a
 * 40-tile cache, so most were evicted before they were read.
 */
export function planElevationTiles(
  points: ReadonlyArray<{ lon: number; lat: number }>,
  known: (key: string) => "ready" | "pending" | "error-fresh" | "absent",
  opts: { center?: { lon: number; lat: number }; max?: number; z?: number } = {},
): TileReq[] {
  const z = opts.z ?? ELEV_TILE_Z;
  const max = opts.max ?? ELEV_PREFETCH_MAX;
  const c = opts.center ? tileCoord(opts.center.lon, opts.center.lat, z) : null;
  const seen = new Map<string, TileReq & { d: number }>();
  for (const p of points) {
    if (!p || !Number.isFinite(p.lon) || !Number.isFinite(p.lat)) continue;
    const t = tileCoord(p.lon, p.lat, z);
    const x = Math.floor(t.x), y = Math.floor(t.y);
    const key = `${z}/${x}/${y}`;
    if (seen.has(key) || known(key) !== "absent") continue;
    const d = c ? Math.hypot(x + 0.5 - c.x, y + 0.5 - c.y) : 0;
    seen.set(key, { key, z, x, y, d });
  }
  return Array.from(seen.values()).sort((a, b) => a.d - b.d).slice(0, max).map(({ key, z: tz, x, y }) => ({ key, z: tz, x, y }));
}

// ── fetch + decode, OFF the main thread where the browser allows ──
// lib/elevationWorker.ts fetches, decodes the PNG (createImageBitmap) and
// reads the pixels on an OffscreenCanvas, then transfers the Int16 grid
// back. Browsers without module workers or OffscreenCanvas fall back to the
// old main-thread Image + canvas path — slower, never broken.
let worker: Worker | null = null;
let workerBroken = false;
let inFlight = 0;
/** Point queries and track profiles: served first, bounded. */
const priority: TileReq[] = [];
/** The aircraft fleet's plan: replaced by every poll's plan. */
const fleet: TileReq[] = [];
/** Bound on the priority lane (oldest dropped; a re-read asks again). */
export const ELEV_PRIORITY_MAX = 64;
/** Counters for the ?perf=1 HUD and the harness (requests made, decoded off-thread). */
export const elevationStats = { requested: 0, decodedOffThread: 0, decodedMainThread: 0, errors: 0 };
// probe hook for measurements (same pattern as __vtDeviceTier)
if (typeof window !== "undefined") (window as unknown as { __vtElevation?: typeof elevationStats }).__vtElevation = elevationStats;

const settle = (key: string, grid: Int16Array | null, size: number) => {
  inFlight = Math.max(0, inFlight - 1);
  if (grid) { cache.set(key, { state: "ready", grid, size, at: Date.now() }); evictIfNeeded(); }
  else { cache.set(key, { state: "error", at: Date.now() }); elevationStats.errors++; }
  pump();
};

const getWorker = (): Worker | null => {
  if (worker || workerBroken) return worker;
  try {
    if (typeof Worker === "undefined" || typeof OffscreenCanvas === "undefined") { workerBroken = true; return null; }
    worker = new Worker(new URL("./elevationWorker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (ev: MessageEvent<{ key: string; size?: number; grid?: Int16Array; error?: string }>) => {
      const m = ev.data;
      if (m.grid && m.size) elevationStats.decodedOffThread++;
      settle(m.key, m.grid && m.size ? m.grid : null, m.size ?? 0);
    };
    worker.onerror = () => {
      // the worker itself died: every tile it held is failed; later tiles
      // take the main-thread path
      workerBroken = true;
      try { worker?.terminate(); } catch { workerBroken = true; }
      worker = null;
      for (const [k, e] of Array.from(cache.entries())) if (e.state === "pending") settle(k, null, 0);
    };
  } catch {
    workerBroken = true;
    worker = null;
  }
  return worker;
};

const fetchOnMainThread = (t: TileReq) => {
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.onload = () => {
    try {
      const size = img.naturalWidth || 256;
      const cv = document.createElement("canvas");
      cv.width = size;
      cv.height = size;
      const ctx = cv.getContext("2d", { willReadFrequently: true });
      if (!ctx) throw new Error("no 2d ctx");
      ctx.drawImage(img, 0, 0);
      elevationStats.decodedMainThread++;
      settle(t.key, decodeTerrariumRGBA(ctx.getImageData(0, 0, size, size).data, size), size);
    } catch {
      settle(t.key, null, 0);
    }
  };
  img.onerror = () => settle(t.key, null, 0);
  img.src = TILE_URL(t.z, t.x, t.y);
};

const start = (t: TileReq) => {
  inFlight++;
  elevationStats.requested++;
  cache.set(t.key, { state: "pending", at: Date.now() });
  const w = getWorker();
  if (w) w.postMessage({ key: t.key, url: TILE_URL(t.z, t.x, t.y) });
  else fetchOnMainThread(t);
};

function pump(): void {
  while (inFlight < ELEV_MAX_IN_FLIGHT && (priority.length || fleet.length)) {
    const t = (priority.length ? priority.shift() : fleet.shift())!;
    if (stateOf(t.key) === "absent") start(t);
  }
}

const enqueuePriority = (reqs: readonly TileReq[]) => {
  for (const t of reqs) {
    const i = priority.findIndex((q) => q.key === t.key);
    if (i >= 0) priority.splice(i, 1);
    priority.push(t);
  }
  if (priority.length > ELEV_PRIORITY_MAX) priority.splice(0, priority.length - ELEV_PRIORITY_MAX);
};

function stateOf(key: string): "ready" | "pending" | "error-fresh" | "absent" {
  const e = cache.get(key);
  if (!e) return "absent";
  if (e.state === "error") return Date.now() - e.at < ELEV_ERROR_RETRY_MS ? "error-fresh" : "absent";
  return e.state;
}

/** Ask for one tile now (a point query), ahead of any queued prefetch. */
const fetchTile = (z: number, tx: number, ty: number, key: string) => {
  if (stateOf(key) !== "absent") return;
  const i = priority.findIndex((q) => q.key === key);
  if (i >= 0) priority.splice(i, 1);
  priority.unshift({ key, z, x: tx, y: ty });
  if (priority.length > ELEV_PRIORITY_MAX) priority.length = ELEV_PRIORITY_MAX;
  pump();
};

/**
 * Ground elevation (meters MSL) at a point, or null while the covering
 * tile is loading / failed (a miss triggers the fetch — callers simply
 * re-read on their next tick). Synchronous by design: the flight-card
 * tick and the track painter both run at a cadence where "answer next
 * tick" is invisible.
 */
export function groundElevationSync(lon: number, lat: number): number | null { return groundAt(lon, lat, ELEV_TILE_Z); }
/** the same from the sharper tiles */
export function groundElevationFine(lon: number, lat: number): number | null { return groundAt(lon, lat, ELEV_FINE_Z); }

function groundAt(lon: number, lat: number, z: number): number | null {
  if (typeof document === "undefined") return null;
  if (!Number.isFinite(lon) || !Number.isFinite(lat)) return null;
  const { x, y } = tileCoord(lon, lat, z);
  const tx = Math.floor(x), ty = Math.floor(y);
  const key = `${z}/${tx}/${ty}`;
  const e = cache.get(key);
  if (!e) { fetchTile(z, tx, ty, key); return null; }
  if (e.state !== "ready" || !e.grid || !e.size) return null;
  e.at = Date.now();
  return bilinearSample(e.grid, e.size, (x - tx) * e.size, (y - ty) * e.size);
}

/** Queue the tiles under these points (fire-and-forget — the next repaint
 *  after tiles land picks the values up), nearest `center` first.
 *  lane "track" (default; a flight's ground profile): added to the
 *  priority lane, up to ELEV_PRIORITY_MAX tiles.
 *  lane "fleet" (the aircraft feed): REPLACES the previous fleet plan and is
 *  capped at ELEV_PREFETCH_MAX, so a stale view never keeps downloading;
 *  tiles already in flight finish. */
export function prefetchElevation(
  points: ReadonlyArray<{ lon: number; lat: number }>,
  opts: { center?: { lon: number; lat: number }; max?: number; lane?: "track" | "fleet" } = {},
): void {
  if (typeof document === "undefined") return;
  if (opts.lane === "fleet") {
    fleet.length = 0;
    fleet.push(...planElevationTiles(points, stateOf, opts));
  } else {
    enqueuePriority(planElevationTiles(points, stateOf, { ...opts, max: opts.max ?? ELEV_PRIORITY_MAX }));
  }
  pump();
}

/** The cached ground at a point, WITHOUT asking for a missing tile — for
 *  per-aircraft datums over a whole fleet, whose tiles come from the
 *  bounded fleet plan instead of one request per aircraft. */
export function groundElevationPeek(lon: number, lat: number): number | null {
  if (!Number.isFinite(lon) || !Number.isFinite(lat)) return null;
  const { x, y } = tileCoord(lon, lat, ELEV_TILE_Z);
  const tx = Math.floor(x), ty = Math.floor(y);
  const e = cache.get(`${ELEV_TILE_Z}/${tx}/${ty}`);
  if (!e || e.state !== "ready" || !e.grid || !e.size) return null;
  e.at = Date.now();
  return bilinearSample(e.grid, e.size, (x - tx) * e.size, (y - ty) * e.size);
}
