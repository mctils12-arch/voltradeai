// cityTiles.ts: GET /tiles-r2/city3d/:place/:name, one 3D city file (buildings, roof photo, trees, or a piece of the tile
// list) from the public tiles bucket, streamed through our own origin. Written by scripts/city3d/run_country.sh.
// Only names that script writes are passed on, so this cannot read arbitrary keys. A name with a hash in it never
// changes and is kept for a year; index_parts.json is rewritten by a rebuild and is asked for again after five minutes.
import type { Request, Response } from "express";
import { pipeWebBody } from "./streamSafety";
import { CC_CONTENT_NAMED, passThroughTileStatus, upstreamTileHeaders } from "./tileCacheControl";

const PLACE = /^[a-z]{2}$/;
const HASHED = /^(\d{1,5}_\d{1,5}_([bot]-[0-9a-f]{10}\.bin|r-[0-9a-f]{10}\.webp)|index_\d{1,3}_\d{1,3}-[0-9a-f]{10}\.json)$/;
const LIST = "index_parts.json";
const TYPE: Record<string, string> = { bin: "application/octet-stream", webp: "image/webp", json: "application/json" };

export function cityFileCache(place: string, name: string): string | null {
  if (!PLACE.test(place)) return null;
  return HASHED.test(name) ? CC_CONTENT_NAMED : name === LIST ? "public, max-age=300" : null;
}

export function cityTilesHandler(deps: { base: string; fetchImpl?: typeof fetch }) {
  const get = deps.fetchImpl ?? fetch;
  return async (req: Request, res: Response): Promise<void> => {
    const place = String(req.params.place || ""), name = String(req.params.name || ""), cache = cityFileCache(place, name);
    if (!cache) { res.status(400).json({ error: "bad tile name" }); return; }
    try {
      const up = await get(`${deps.base}/city3d/${place}/${name}`, { headers: upstreamTileHeaders({ "if-none-match": req.headers["if-none-match"] }) });
      if (!passThroughTileStatus(up.status)) { up.body?.cancel().catch(() => undefined /* already closed */); res.status(up.status === 404 ? 404 : 502).end(); return; }
      res.status(up.status);
      for (const h of ["content-length", "etag"]) { const v = up.headers.get(h); if (v && !(h === "content-length" && up.headers.get("content-encoding"))) res.setHeader(h, v); }
      res.setHeader("content-type", TYPE[name.slice(name.lastIndexOf(".") + 1)]);
      res.setHeader("cache-control", cache);
      if (!up.body || up.status === 304) { res.end(); return; }
      pipeWebBody(up.body as Parameters<typeof pipeWebBody>[0], res);
    } catch {
      if (!res.headersSent) res.status(502).end(); else res.destroy();
    }
  };
}
