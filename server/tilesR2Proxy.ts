// tilesR2Proxy.ts — the /tiles-r2/:name handler (server/routes.ts registers it):
// streams PMTiles range reads from the public R2 bucket through our own origin,
// and keeps a small in-process cache of the ranges every viewer of an archive
// reads first.
//
// WHY THE CACHE (measured 2026-12-08, research/wishlist.md): a range read from
// the bucket waits ~80 ms for its first byte against ~20 ms for a repo file, and
// that is the bucket's own latency (reading r2.dev directly waits the same).
// Every layer toggle starts with the same two reads per archive: the first
// 16 KB (PMTiles header + root directory) and the metadata section the header
// points to. Those are identical for every viewer, small, and, for a
// CONTENT-NAMED archive (server/tileCacheControl.ts), can never change under
// that name. So they are cached here; nothing else is:
//   - only content-named archives (a fixed name can be re-uploaded),
//   - only a single explicit range inside the first 16 KB, or inside the
//     metadata range the cached header names (never a tile range, never a
//     leaf directory),
//   - only a complete 200/206 answer from the bucket (a failure is never kept),
//   - never a conditional request (If-None-Match goes upstream as before),
//   - LRU by bytes, capped at TILE_RANGE_CACHE_MAX_BYTES (8 MB).
// A cached answer is sent with the same status, the same headers and the same
// bytes as the read it was taken from (tested byte for byte). Counters (hits,
// misses, bytes, entries, evictions) are on GET /api/data/pipeline-health-dashboard.
import type { Request, Response } from "express";
import { bucketAnswerIsVersion, CC_KEEP, fileVersions, type FileVersions } from "./fileVersions";
import { pipeWebBody } from "./streamSafety";
import { isContentNamedArchive, passThroughTileStatus, tileCacheControl, upstreamTileHeaders } from "./tileCacheControl";

export const TILE_RANGE_CACHE_MAX_BYTES = 8 * 1024 * 1024;
/** the PMTiles clients' first read: header (127 B) + root directory */
export const TILE_HEAD_SPAN = 16_384;
/** one cached answer may be at most this large (a metadata section is normally a few KB) */
export const TILE_RANGE_ENTRY_MAX_BYTES = 1024 * 1024;
export const PASSED_HEADERS = ["content-type", "content-length", "content-range", "accept-ranges", "etag"] as const;
export const TILE_NAME_RE = /^[a-z0-9_]+\.pmtiles$/;

interface Entry { status: number; headers: Record<string, string>; body: Buffer }

/** "bytes=a-b" with an explicit end, one range only; anything else is not cacheable */
export function parseSingleRange(h: string | string[] | undefined): [number, number] | null {
  const m = /^bytes=(\d+)-(\d+)$/.exec(String(h ?? "").trim());
  if (!m) return null;
  const a = Number(m[1]), b = Number(m[2]);
  return Number.isSafeInteger(a) && Number.isSafeInteger(b) && b >= a ? [a, b] : null;
}

/** metadata [offset, length] from a PMTiles v3 header, or null */
export function pmtilesMetadataRange(head: Buffer): [number, number] | null {
  if (head.length < 127 || head.toString("latin1", 0, 7) !== "PMTiles" || head[7] !== 3) return null;
  const off = Number(head.readBigUInt64LE(24)), len = Number(head.readBigUInt64LE(32));
  return len > 0 ? [off, len] : null;
}

export class TileRangeCache {
  private entries = new Map<string, Entry>();
  private metaRange = new Map<string, [number, number]>();
  bytes = 0; hits = 0; misses = 0; stored = 0; evictions = 0;
  constructor(readonly maxBytes = TILE_RANGE_CACHE_MAX_BYTES) {}

  /** the cache key when this request may be served from / stored in the cache, else null */
  keyFor(name: string, reqHeaders: { range?: string | string[]; "if-none-match"?: string | string[] }): string | null {
    if (!isContentNamedArchive(name) || reqHeaders["if-none-match"]) return null;
    const r = parseSingleRange(reqHeaders.range);
    if (!r) return null;
    const [a, b] = r;
    const inHead = b < TILE_HEAD_SPAN;
    const mr = this.metaRange.get(name);
    const inMeta = !!mr && a >= mr[0] && b <= mr[0] + mr[1] - 1;
    return inHead || inMeta ? `${name}|${a}-${b}` : null;
  }

  get(key: string): Entry | null {
    const e = this.entries.get(key);
    if (!e) { this.misses++; return null; }
    this.entries.delete(key); this.entries.set(key, e); // most recently used last
    this.hits++;
    return e;
  }

  put(key: string, name: string, e: Entry): void {
    if (e.body.length > TILE_RANGE_ENTRY_MAX_BYTES || e.body.length > this.maxBytes) return;
    if (e.status !== 200 && e.status !== 206) return;
    const old = this.entries.get(key);
    if (old) { this.bytes -= old.body.length; this.entries.delete(key); }
    this.entries.set(key, e);
    this.bytes += e.body.length;
    this.stored++;
    if (key.startsWith(`${name}|0-`)) { const mr = pmtilesMetadataRange(e.body); if (mr) this.metaRange.set(name, mr); }
    while (this.bytes > this.maxBytes) {
      const [k, v] = this.entries.entries().next().value as [string, Entry];
      this.entries.delete(k); this.bytes -= v.body.length; this.evictions++;
    }
  }

  stats() {
    return { entries: this.entries.size, bytes: this.bytes, max_bytes: this.maxBytes, hits: this.hits, misses: this.misses,
      stored: this.stored, evictions: this.evictions, archives_with_metadata_range: this.metaRange.size,
      rule: "content-named archives only; the first 16 KB and the metadata range; never a tile range or a failed read" };
  }
}

/** the process-wide cache the route uses */
export const tileRangeCache = new TileRangeCache();

export function tilesR2Handler(deps: { base: string; fetchImpl?: typeof fetch; cache?: TileRangeCache | null; versions?: FileVersions }) {
  const doFetch = deps.fetchImpl ?? fetch;
  const cache = deps.cache === undefined ? tileRangeCache : deps.cache;
  return async (req: Request, res: Response): Promise<void> => {
    const name = String(req.params.name || "");
    if (!TILE_NAME_RE.test(name)) { res.status(400).json({ error: "bad tile name" }); return; }
    const key = cache ? cache.keyFor(name, req.headers) : null;
    const hit = key && cache ? cache.get(key) : null;
    if (hit) {
      res.status(hit.status);
      for (const [h, v] of Object.entries(hit.headers)) res.setHeader(h, v);
      res.setHeader("cache-control", tileCacheControl(name));
      res.end(hit.body);
      return;
    }
    try {
      const up = await doFetch(`${deps.base}/tiles/${name}`, { headers: upstreamTileHeaders(req.headers) });
      if (!passThroughTileStatus(up.status)) { res.status(up.status === 404 ? 404 : 502).end(); return; }
      res.status(up.status);
      const kept: Record<string, string> = {};
      for (const h of PASSED_HEADERS) {
        const v = up.headers.get(h);
        if (v) { res.setHeader(h, v); kept[h] = v; }
      }
      // by name class (server/tileCacheControl.ts): content-named = a year, immutable; a fixed name = an hour + ETag
      // a fixed name asked for by its version (?v=) and answered with exactly that version is kept for a year too
      const exact = bucketAnswerIsVersion(name, req.query?.v, up.headers.get("etag"), deps.versions ?? fileVersions());
      res.setHeader("cache-control", exact ? `${CC_KEEP}, no-transform` : tileCacheControl(name));
      if (!up.body || up.status === 304) { res.end(); return; }
      const declared = Number(up.headers.get("content-length") ?? NaN);
      if (key && cache && Number.isFinite(declared) && declared <= TILE_RANGE_ENTRY_MAX_BYTES) {
        // a small, cacheable answer: read it whole, keep it only when it arrived complete
        const body = Buffer.from(await up.arrayBuffer());
        if (body.length === declared) cache.put(key, name, { status: up.status, headers: kept, body });
        res.end(body);
        return;
      }
      // 2026-11-05 REPAIR: pipeWebBody (stream.pipeline), never a bare .pipe()
      // of the fetch body — .pipe() leaves the upstream body with no error
      // listener, so a connection dying mid-tile (undici's TypeError:
      // terminated) was an uncaught exception that restarted the container;
      // a visitor leaving mid-tile now cancels the upstream fetch too.
      pipeWebBody(up.body as any, res);
    } catch {
      if (!res.headersSent) res.status(502).end(); else res.destroy();
    }
  };
}
