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

/** Law IV: the byte budget from the device tier (never user-agent sniffing). */
export function prefetchBudgetBytes(tier: "full" | "reduced" | "minimal"): number {
  // encoded imagery tiles run ~15-40 KB: 24 MB ≈ 600-1,600 tiles, 4 MB ≈ 100-270
  return tier === "full" ? 24 * 1024 * 1024 : tier === "reduced" ? 8 * 1024 * 1024 : 4 * 1024 * 1024;
}

/** Save-Data or <= 2 GB device memory: no prefetch at all. */
export function prefetchAllowed(nav: { connection?: { saveData?: boolean }; deviceMemory?: number } | undefined): boolean {
  if (!nav) return true;
  if (nav.connection?.saveData) return false;
  if (typeof nav.deviceMemory === "number" && nav.deviceMemory <= 2) return false;
  return true;
}

/** LRU of encoded tile bytes under a hard byte cap. */
export class TileByteCache {
  private map = new Map<string, ArrayBuffer>();
  bytes = 0;
  constructor(public capBytes: number) {}
  get(k: string): ArrayBuffer | undefined {
    const v = this.map.get(k);
    if (v) { this.map.delete(k); this.map.set(k, v); }
    return v;
  }
  has(k: string): boolean { return this.map.has(k); }
  set(k: string, v: ArrayBuffer): void {
    if (this.capBytes <= 0 || v.byteLength > this.capBytes) return;
    const old = this.map.get(k);
    if (old) { this.bytes -= old.byteLength; this.map.delete(k); }
    this.map.set(k, v);
    this.bytes += v.byteLength;
    for (const [ek, ev] of this.map) {
      if (this.bytes <= this.capBytes) break;
      this.map.delete(ek);
      this.bytes -= ev.byteLength;
    }
  }
  get size(): number { return this.map.size; }
  clear(): void { this.map.clear(); this.bytes = 0; }
}

type FetchFn = (url: string, init: { signal: AbortSignal }) => Promise<{ ok: boolean; arrayBuffer(): Promise<ArrayBuffer> }>;

/**
 * Keeps at most MAX_IN_FLIGHT downloads for the CURRENT plan; a new plan
 * aborts every in-flight download it no longer contains (II.6). The protocol
 * handler can join an in-flight download instead of starting a second one.
 */
export class Prefetcher {
  private inflight = new Map<string, { ctrl: AbortController; done: Promise<ArrayBuffer | null> }>();
  private queue: TileKey[] = [];
  private planKey = "";
  stats = { requested: 0, completed: 0, aborted: 0, failed: 0, servedFromCache: 0, joined: 0 };
  constructor(
    private readonly cache: TileByteCache,
    private readonly urlOf: (t: TileKey) => string,
    private readonly fetchFn: FetchFn,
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

  /** An in-flight download of this tile, if the prefetcher has one. */
  join(k: string): Promise<ArrayBuffer | null> | null {
    const f = this.inflight.get(k);
    if (f) this.stats.joined++;
    return f ? f.done : null;
  }

  get inFlight(): number { return this.inflight.size; }

  private pump(): void {
    while (this.inflight.size < PREFETCH.MAX_IN_FLIGHT && this.queue.length) {
      const t = this.queue.shift()!;
      const k = keyOf(t);
      if (this.cache.has(k) || this.inflight.has(k)) continue;
      const ctrl = new AbortController();
      this.stats.requested++;
      const done = this.fetchFn(this.urlOf(t), { signal: ctrl.signal })
        .then(async (r) => {
          if (!r.ok) throw new Error("bad status");
          const buf = await r.arrayBuffer();
          this.cache.set(k, buf);
          this.stats.completed++;
          return buf;
        })
        .catch(() => { if (!ctrl.signal.aborted) this.stats.failed++; return null; })
        .finally(() => { if (this.inflight.get(k)?.ctrl === ctrl) this.inflight.delete(k); this.pump(); });
      this.inflight.set(k, { ctrl, done });
    }
  }
}
