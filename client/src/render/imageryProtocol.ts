// imageryProtocol — the base imagery source's tile requests go through
// MapLibre's public addProtocol hook so a tile PREFETCHED from the camera's
// destination (render/tilePrefetch.ts) is served from our byte cache instead
// of the network. A tile we have not prefetched is fetched as before, with
// MapLibre's own AbortController, and handed back as bytes: MapLibre decodes
// them with createImageBitmap (off the main thread, Law II.5) — no decode here.
//
// Pure apart from the injected fetch; tsx --test drives it.

import { CameraTargetTracker } from "./cameraTarget.ts";
import { keyOf, prefetchBudgetBytes, Prefetcher, TileByteCache, type TileKey } from "./tilePrefetch.ts";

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

type FetchFn = (url: string, init: { signal: AbortSignal }) => Promise<{ ok: boolean; status: number; arrayBuffer(): Promise<ArrayBuffer> }>;

export interface ImageryProtocolDeps {
  cache: TileByteCache;
  prefetcher: Prefetcher;
  urlOf: (t: TileKey) => string;
  fetchFn: FetchFn;
}

/** Where each tile request was answered from (probe + tests). */
export const imageryProtocolStats = { fromCache: 0, joined: 0, network: 0, failed: 0 };

/** The addProtocol handler. Throws on a bad URL or a failed fetch, exactly as
 *  a failed tile request did before (MapLibre marks the tile errored). */
export function makeImageryProtocol(deps: ImageryProtocolDeps) {
  return async (params: { url: string }, abortController: AbortController): Promise<{ data: ArrayBuffer }> => {
    const t = parseImageryUrl(params.url);
    if (!t) throw new Error(`imagery protocol: bad tile url ${params.url}`);
    const k = keyOf(t);
    // a copy: MapLibre may transfer the buffer to its worker, the cache keeps its own
    const hit = deps.cache.get(k);
    if (hit) { imageryProtocolStats.fromCache++; return { data: hit.slice(0) }; }
    const pending = deps.prefetcher.join(k);
    if (pending) {
      const buf = await pending;
      if (buf) { imageryProtocolStats.joined++; return { data: buf.slice(0) }; }
    }
    imageryProtocolStats.network++;
    const r = await deps.fetchFn(deps.urlOf(t), { signal: abortController.signal });
    if (!r.ok) { imageryProtocolStats.failed++; throw new Error(`imagery tile ${k}: HTTP ${r.status}`); }
    return { data: await r.arrayBuffer() };
  };
}

export interface ImageryPipeline {
  cache: TileByteCache;
  prefetcher: Prefetcher;
  tracker: CameraTargetTracker;
  handler: ReturnType<typeof makeImageryProtocol>;
}

/** The page's one pipeline (a module singleton there: the protocol is
 *  registered once, before the style that names it). The byte cap starts at
 *  the "reduced" budget until the device tier is read (Law IV: never sized
 *  from the user agent). */
export function createImageryPipeline(urlOf: (t: TileKey) => string, fetchFn: FetchFn): ImageryPipeline {
  const cache = new TileByteCache(prefetchBudgetBytes("reduced"));
  const prefetcher = new Prefetcher(cache, urlOf, fetchFn);
  return { cache, prefetcher, tracker: new CameraTargetTracker(), handler: makeImageryProtocol({ cache, prefetcher, urlOf, fetchFn }) };
}
