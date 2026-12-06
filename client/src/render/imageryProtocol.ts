// imageryProtocol — the base imagery source's tile requests go through
// MapLibre's public addProtocol hook so a tile PREFETCHED from the camera's
// destination (render/tilePrefetch.ts) is handed over from our cache instead
// of the network.
//
// MEASURED (A3 slice 4, harness `zoomblank`): a first version fetched every
// tile as bytes (fetch + arrayBuffer, MapLibre then createImageBitmap). With
// prefetch switched OFF that path alone doubled time-to-sharp (~0.8 s →
// 1.5-2.0 s) and cut the mid-zoom sharp share from ~0.66 to ~0.2 versus
// MapLibre's own loader. So this handler loads tiles EXACTLY as MapLibre's own
// HTMLImageElement path does (an <img>, the browser decodes it off the main
// thread, Law II.5) and returns the element — MapLibre accepts an
// HTMLImageElement from addProtocol. A tile in flight for MapLibre is
// fetchPriority "high" (as MapLibre sets it); a PREFETCH is "low", so the
// browser serves the view the camera is in before the view it is going to.
//
// Pure apart from the injected loader; tsx --test drives it.

import { CameraTargetTracker } from "./cameraTarget.ts";
import { keyOf, prefetchBudgetBytes, Prefetcher, TileCache, type TileKey, type TileLoader } from "./tilePrefetch.ts";

export const IMAGERY_PROTOCOL = "vtimg";
/** The imagery source's tile template (z/y/x, the Esri order). */
export const IMAGERY_PROTOCOL_TILES = `${IMAGERY_PROTOCOL}://{z}/{y}/{x}`;

export function parseImageryUrl(url: string): TileKey | null {
  const m = /^vtimg:\/\/(\d+)\/(\d+)\/(\d+)$/.exec(url);
  if (!m) return null;
  const z = Number(m[1]), y = Number(m[2]), x = Number(m[3]);
  if (z > 24) return null;
  const n = 2 ** z;
  if (x >= n || y >= n) return null;
  return { z, x, y };
}

/** Where each tile request was answered from (probe + tests). */
export const imageryProtocolStats = { fromCache: 0, joined: 0, network: 0, failed: 0 };

/** Decoded RGBA cost of a tile, for the Law IV byte cap. */
export function imageBytes(img: { naturalWidth?: number; naturalHeight?: number; width?: number; height?: number }): number {
  const w = img.naturalWidth || img.width || 256, h = img.naturalHeight || img.height || 256;
  return w * h * 4;
}

export interface ImageryProtocolDeps<T> {
  cache: TileCache<T>;
  prefetcher: Prefetcher<T>;
  urlOf: (t: TileKey) => string;
  /** the same load MapLibre would do (fetchPriority high) */
  load: (url: string, signal: AbortSignal, priority: "high" | "low") => Promise<T | null>;
}

/** The addProtocol handler. A failed load throws, exactly as a failed tile
 *  request did before (MapLibre marks the tile errored). */
export function makeImageryProtocol<T>(deps: ImageryProtocolDeps<T>) {
  return async (params: { url: string }, abortController: AbortController): Promise<{ data: T }> => {
    const t = parseImageryUrl(params.url);
    if (!t) throw new Error(`imagery protocol: bad tile url ${params.url}`);
    const k = keyOf(t);
    const hit = deps.cache.get(k);
    if (hit !== undefined) { imageryProtocolStats.fromCache++; return { data: hit }; }
    const pending = deps.prefetcher.join(k);
    if (pending) {
      const v = await pending;
      if (v != null) { imageryProtocolStats.joined++; return { data: v }; }
    }
    imageryProtocolStats.network++;
    const v = await deps.load(deps.urlOf(t), abortController.signal, "high");
    if (v == null) { imageryProtocolStats.failed++; throw new Error(`imagery tile ${k}: load failed`); }
    return { data: v };
  };
}

/** Browser loader: an <img>, the way MapLibre's own raster path loads it. */
export function loadImageElement(url: string, signal: AbortSignal, priority: "high" | "low"): Promise<HTMLImageElement | null> {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    (img as HTMLImageElement & { fetchPriority?: string }).fetchPriority = priority;
    const onAbort = () => { img.onload = img.onerror = null; img.src = ""; resolve(null); };
    if (signal.aborted) { resolve(null); return; }
    signal.addEventListener("abort", onAbort, { once: true });
    img.onload = () => { signal.removeEventListener("abort", onAbort); img.onload = img.onerror = null; resolve(img); };
    img.onerror = () => { signal.removeEventListener("abort", onAbort); img.onload = img.onerror = null; resolve(null); };
    img.src = url;
  });
}

export interface ImageryPipeline<T> {
  cache: TileCache<T>;
  prefetcher: Prefetcher<T>;
  tracker: CameraTargetTracker;
  handler: ReturnType<typeof makeImageryProtocol<T>>;
}

/** The page's one pipeline (a module singleton there: the protocol is
 *  registered once, before the style that names it). The byte cap starts at
 *  the "reduced" budget until the device tier is read (Law IV: never sized
 *  from the user agent). */
export function createImageryPipeline<T>(
  urlOf: (t: TileKey) => string,
  load: (url: string, signal: AbortSignal, priority: "high" | "low") => Promise<T | null>,
  sizeOf: (v: T) => number,
): ImageryPipeline<T> {
  const cache = new TileCache<T>(prefetchBudgetBytes("reduced"), sizeOf);
  const prefetchLoad: TileLoader<T> = (url, signal) => load(url, signal, "low");
  const prefetcher = new Prefetcher<T>(cache, urlOf, prefetchLoad);
  return { cache, prefetcher, tracker: new CameraTargetTracker(), handler: makeImageryProtocol<T>({ cache, prefetcher, urlOf, load }) };
}
