// tilePrefetch — fetch the base imagery for where the camera is GOING
// (Rendering & Motion Law II.4), into a bounded byte cache the imagery source
// reads through MapLibre's public addProtocol hook.
//
// II.4: "select tiles from the spring's destination plus one level further in
// the direction of travel, plus a one-tile ring for pan." II.6: every request
// abortable, aborted when superseded, at most 8 in flight. II.5: no
// main-thread decode — the cache holds the encoded bytes and MapLibre decodes
// them with createImageBitmap. IV: a hard byte cap chosen from the device
// tier, LRU, released on eviction and on teardown; nothing prefetched on
// Save-Data or low-memory devices.
//
// Pure planning + a small fetcher with injectable fetch; tsx --test drives it.

export const PREFETCH = {
  MAX_IN_FLIGHT: 8,
  /** a plan never asks for more than this many tiles */
  MAX_TILES: 48,
  /** extra tiles around the destination view, per side (pan) */
  RING: 1,
  /** how often the frame loop re-plans, ms */
  PLAN_EVERY_MS: 120,
} as const;

export interface TileKey { z: number; x: number; y: number }
export const keyOf = (t: TileKey) => `${t.z}/${t.x}/${t.y}`;

/** MapLibre's coveringZoomLevel for a 256 px source: floor(zoom + 1). */
export function tileZoomFor(mapZoom: number, maxzoom = 19): number {
  return Math.max(0, Math.min(maxzoom, Math.floor(mapZoom + 1)));
}

/**
 * Pure: the tiles for a destination view. `viewport` is CSS px. MapLibre's
 * world is 512 * 2^Z CSS px wide at map zoom Z, so a tile of zoom tz spans
 * 512 * 2^(Z - tz) px. The destination level gets a one-tile ring (pan); one
 * level further in the direction of travel covers the inner half of the view
 * (the level the camera reaches last). Centre-out, so a capped plan keeps the
 * middle of the view.
 */
export function planPrefetch(
  target: { lng: number; lat: number; zoom: number },
  currentZoom: number,
  viewport: { w: number; h: number },
  opts: { maxzoom?: number; max?: number } = {},
): TileKey[] {
  const maxzoom = opts.maxzoom ?? 19;
  const max = opts.max ?? PREFETCH.MAX_TILES;
  const out: TileKey[] = [];
  const seen = new Set<string>();
  const levels: Array<{ tz: number; ring: number; frac: number }> = [];
  const tz = tileZoomFor(target.zoom, maxzoom);
  levels.push({ tz, ring: PREFETCH.RING, frac: 1 });
  const dir = target.zoom > currentZoom ? 1 : target.zoom < currentZoom ? -1 : 0;
  const further = tz + dir;
  if (dir !== 0 && further >= 0 && further <= maxzoom) levels.push({ tz: further, ring: 0, frac: 0.5 });
  for (const { tz: z, ring, frac } of levels) {
    const n = 2 ** z;
    const tilePx = 512 * 2 ** (target.zoom - z);
    const halfW = Math.ceil((viewport.w * frac) / 2 / tilePx) + ring;
    const halfH = Math.ceil((viewport.h * frac) / 2 / tilePx) + ring;
    const la = Math.max(-85.0511, Math.min(85.0511, target.lat)) * Math.PI / 180;
    const cx = Math.floor(((target.lng + 180) / 360) * n);
    const cy = Math.floor(((1 - Math.log(Math.tan(la) + 1 / Math.cos(la)) / Math.PI) / 2) * n);
    const cells: Array<{ x: number; y: number; d: number }> = [];
    for (let dy = -halfH; dy <= halfH; dy++) for (let dx = -halfW; dx <= halfW; dx++) {
      const y = cy + dy;
      if (y < 0 || y >= n) continue;
      const x = ((cx + dx) % n + n) % n;
      cells.push({ x, y, d: Math.max(Math.abs(dx), Math.abs(dy)) * 1000 + Math.hypot(dx, dy) });
    }
    cells.sort((a, b) => a.d - b.d);
    for (const c of cells) {
      const k = `${z}/${c.x}/${c.y}`;
      if (seen.has(k)) continue;
      seen.add(k);
      out.push({ z, x: c.x, y: c.y });
      if (out.length >= max) return out;
    }
  }
  return out;
}

/** Law IV: the byte budget from the device tier (never user-agent sniffing).
 *  The cache holds DECODED tiles (256 x 256 RGBA = 256 KB each), so 32 MB is
 *  128 tiles, 16 MB 64, 8 MB 32 — well inside Law IV's 256 MB mobile /
 *  768 MB desktop totals. A plan is capped to what its cache can hold
 *  (tilesForBudget), so it never evicts its own centre. */
export function prefetchBudgetBytes(tier: "full" | "reduced" | "minimal"): number {
  return tier === "full" ? 32 * 1024 * 1024 : tier === "reduced" ? 16 * 1024 * 1024 : 8 * 1024 * 1024;
}
export const DECODED_TILE_BYTES = 256 * 256 * 4;
export function tilesForBudget(capBytes: number): number {
  return Math.max(0, Math.min(PREFETCH.MAX_TILES, Math.floor(capBytes / DECODED_TILE_BYTES)));
}

/** Save-Data or <= 2 GB device memory: no prefetch at all. */
export function prefetchAllowed(nav: { connection?: { saveData?: boolean }; deviceMemory?: number } | undefined): boolean {
  if (!nav) return true;
  if (nav.connection?.saveData) return false;
  if (typeof nav.deviceMemory === "number" && nav.deviceMemory <= 2) return false;
  return true;
}

/** LRU of tiles under a hard byte cap; `sizeOf` says what each costs. */
export class TileCache<T> {
  private map = new Map<string, T>();
  bytes = 0;
  constructor(public capBytes: number, private readonly sizeOf: (v: T) => number) {}
  get(k: string): T | undefined {
    const v = this.map.get(k);
    if (v !== undefined) { this.map.delete(k); this.map.set(k, v); }
    return v;
  }
  has(k: string): boolean { return this.map.has(k); }
  set(k: string, v: T): void {
    const sz = this.sizeOf(v);
    if (this.capBytes <= 0 || sz > this.capBytes) return;
    const old = this.map.get(k);
    if (old !== undefined) { this.bytes -= this.sizeOf(old); this.map.delete(k); }
    this.map.set(k, v);
    this.bytes += sz;
    for (const [ek, ev] of this.map) {
      if (this.bytes <= this.capBytes) break;
      this.map.delete(ek);
      this.bytes -= this.sizeOf(ev);
    }
  }
  get size(): number { return this.map.size; }
  clear(): void { this.map.clear(); this.bytes = 0; }
}

/** Load one tile; resolve null on failure; honour the abort signal. */
export type TileLoader<T> = (url: string, signal: AbortSignal) => Promise<T | null>;

/**
 * Keeps at most MAX_IN_FLIGHT loads for the CURRENT plan; a new plan aborts
 * every in-flight load it no longer contains (II.6). The protocol handler can
 * join an in-flight load instead of starting a second one.
 */
export class Prefetcher<T> {
  private inflight = new Map<string, { ctrl: AbortController; done: Promise<T | null> }>();
  private queue: TileKey[] = [];
  private planKey = "";
  stats = { requested: 0, completed: 0, aborted: 0, failed: 0, joined: 0 };
  constructor(
    private readonly cache: TileCache<T>,
    private readonly urlOf: (t: TileKey) => string,
    private readonly load: TileLoader<T>,
    private readonly maxInFlight: () => number = () => PREFETCH.MAX_IN_FLIGHT,
  ) {}

  update(plan: readonly TileKey[]): void {
    const keys = plan.map(keyOf);
    const pk = keys.join(",");
    if (pk === this.planKey) { this.pump(); return; }
    this.planKey = pk;
    const want = new Set(keys);
    for (const [k, f] of this.inflight) if (!want.has(k)) { f.ctrl.abort(); this.inflight.delete(k); this.stats.aborted++; }
    this.queue = plan.filter((t) => !this.cache.has(keyOf(t)) && !this.inflight.has(keyOf(t)));
    this.pump();
  }

  /** Stop everything (target gone, imagery off, teardown). */
  cancel(): void {
    for (const f of this.inflight.values()) { f.ctrl.abort(); this.stats.aborted++; }
    this.inflight.clear();
    this.queue = [];
    this.planKey = "";
  }

  /** An in-flight load of this tile, if the prefetcher has one. */
  join(k: string): Promise<T | null> | null {
    const f = this.inflight.get(k);
    if (f) this.stats.joined++;
    return f ? f.done : null;
  }

  get inFlight(): number { return this.inflight.size; }

  /** Re-check capacity (e.g. after the page's own tile loads finished). */
  pump(): void {
    while (this.inflight.size < this.maxInFlight() && this.queue.length) {
      const t = this.queue.shift()!;
      const k = keyOf(t);
      if (this.cache.has(k) || this.inflight.has(k)) continue;
      const ctrl = new AbortController();
      this.stats.requested++;
      const done = this.load(this.urlOf(t), ctrl.signal)
        .then((v) => {
          if (v == null) { if (!ctrl.signal.aborted) this.stats.failed++; return null; }
          this.cache.set(k, v);
          this.stats.completed++;
          return v;
        })
        .catch(() => { if (!ctrl.signal.aborted) this.stats.failed++; return null; })
        .finally(() => { if (this.inflight.get(k)?.ctrl === ctrl) this.inflight.delete(k); this.pump(); });
      this.inflight.set(k, { ctrl, done });
    }
  }
}
