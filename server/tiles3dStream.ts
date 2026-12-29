// One Google 3D tile, handed on as it arrives (2026-12-29). The proxy used to wait for the whole answer,
// unpack it and send it uncompressed: the index files of one opening are 5 MB of its first 9 MB. This asks
// Google for gzip when the browser takes it and passes the same bytes on, so nothing is changed on the way
// (Google marks tiles no-transform) and no tile is ever held whole: a slow reader slows Google down (pipeline).
// Google's Cache-Control and ETag travel unchanged; nothing is stored here.
//
// An answer that breaks off half-way must not look like a whole one: the browser's connection is broken too,
// so its fetch fails, nothing lands in its cache, and the page asks again (client/src/lib/google3d.ts).
import https from "node:https";
import type { IncomingMessage, ClientRequest, RequestOptions } from "node:http";
import { pipeline } from "node:stream";
import type { Request, Response } from "express";

export type TileGet = (url: string, options: RequestOptions, onAnswer: (up: IncomingMessage) => void) => ClientRequest;

/** Connections stay open between the rounds of an opening: a new one costs 50 to 100 ms. */
const agent = new https.Agent({ keepAlive: true, maxSockets: 64, maxFreeSockets: 32 });
const TIMEOUT_MS = 20_000;
const PASSED_ON = ["content-type", "content-encoding", "content-length", "etag"];

/** Send the tile at `url` (already checked, with its key) to `res`. Resolves when it is over, well or not. */
export function streamTile(url: string, req: Request, res: Response, get: TileGet = https.get, timeoutMs = TIMEOUT_MS): Promise<void> {
  return new Promise((done) => {
    const fail = () => { if (!res.headersSent) res.status(502).end(); else res.destroy(); done(); };
    const gzip = /\bgzip\b/.test(String(req.headers["accept-encoding"] ?? ""));
    const ask = get(url, { agent: get === https.get ? agent : undefined, headers: { "accept-encoding": gzip ? "gzip" : "identity" } }, (up) => {
      if (up.statusCode !== 200) { up.resume(); return fail(); }
      for (const h of PASSED_ON) { const v = up.headers[h]; if (v) res.setHeader(h, v); }
      if (!up.headers["content-type"]) res.setHeader("content-type", "application/octet-stream");
      res.setHeader("cache-control", up.headers["cache-control"] || "private, no-store");
      res.setHeader("vary", "Accept-Encoding");
      pipeline(up, res, () => done()); // breaks both ends when either breaks
    });
    ask.setTimeout(timeoutMs, () => ask.destroy(new Error("timeout")));
    ask.on("error", fail);
    res.on("close", () => { if (!res.writableFinished) ask.destroy(); }); // the page moved on: stop asking
  });
}
