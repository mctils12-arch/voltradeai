// What an /api address answers when no route took the request (2026-12-28).
// Until now such a request fell through to the page fallback and came back as
// the website's own HTML with a success status, so a mistyped address looked
// like it worked. Mounted in index.ts after every route and before the page
// fallback, in production (static.ts) and in development (vite.ts) alike.
import type { NextFunction, Request, Response } from "express";
import { apiMeta } from "./apiProduct";

const DOCS = "/developers";

/** Every /api/v1 address that exists, as path patterns ("/api/v1/tracks/:kind/:id"). */
export function v1Addresses(): string[] {
  const meta = apiMeta();
  return [...meta.endpoints.map((e) => e.path), meta.agent_tools, meta.openapi_spec];
}

const parts = (p: string): string[] => p.replace(/\/+$/, "").toLowerCase().split("/");

/** Does this path name an address of the v1 API? Case and a closing slash don't matter, as in the router. */
export function isV1Address(pathname: string, addresses: readonly string[] = v1Addresses()): boolean {
  const got = parts(pathname);
  return addresses.some((a) => {
    const want = parts(a);
    return want.length === got.length && want.every((w, i) => (w.startsWith(":") ? got[i] !== "" : w === got[i]));
  });
}

export interface ApiMiss { status: 404 | 405; body: { error: string; docs: string } }

/** The answer for a request that no route took. Every v1 address reads with GET. */
export function apiMiss(method: string, pathname: string): ApiMiss {
  if (method !== "GET" && method !== "HEAD" && isV1Address(pathname)) {
    return { status: 405, body: { error: "this address only answers GET", docs: DOCS } };
  }
  return { status: 404, body: { error: "no such API address", docs: DOCS } };
}

export function apiNotFound(req: Request, res: Response): void {
  const miss = apiMiss(req.method, `${req.baseUrl}${req.path}`);
  if (miss.status === 405) res.setHeader("Allow", "GET, HEAD");
  res.setHeader("Cache-Control", "no-store");
  res.status(miss.status).json(miss.body);
}

/** A path whose percent signs don't decode ("/api/v1/tracks/aircraft/%zz") answers in the API's own error shape. */
export function apiBadPath(err: unknown, _req: Request, res: Response, next: NextFunction): void {
  if (!(err instanceof URIError) || res.headersSent) return next(err);
  res.setHeader("Cache-Control", "no-store");
  res.status(400).json({ error: "the address has a % sign that can't be read; write a % as %25", docs: DOCS });
}
