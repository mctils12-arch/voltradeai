// ACCOUNT GUARDS (2026-12-27): small request guards mounted by index.ts in front
// of auth.ts, which is a frozen file.
import type { Request, Response, NextFunction } from "express";
import { hashIp } from "./requestLog";

/** The one address an account e-mail may link to. Read per call so a test can set it. */
export function siteOrigin(env: Record<string, string | undefined> = process.env): string {
  return (env.APP_URL || "https://voltradeai.com").replace(/\/+$/, "");
}

/** Account e-mails always link to this site, whatever headers the request carried. */
export function ownSiteLinks(env: Record<string, string | undefined> = process.env) {
  return function ownSiteLinksMw(req: Request, _res: Response, next: NextFunction) {
    req.headers.origin = siteOrigin(env);
    next();
  };
}

export interface CountLimit { max: number; windowMs: number }

/** Plain sliding counter: every request counts and nothing clears it early. */
export function countLimiter(limit: CountLimit, keyOf: (req: Request) => string | null, now: () => number = Date.now) {
  const hits = new Map<string, number[]>();
  return function countLimiterMw(req: Request, res: Response, next: NextFunction) {
    const key = keyOf(req);
    if (key === null) return next();
    const t = now();
    const recent = (hits.get(key) || []).filter((h) => t - h < limit.windowMs);
    if (recent.length >= limit.max) {
      hits.set(key, recent);
      return tooMany(res, limit.windowMs - (t - recent[0]));
    }
    recent.push(t);
    remember(hits, key, recent, t, limit.windowMs);
    next();
  };
}

/** Wrong passwords per visitor AND account. A sign-in to another account does not clear it,
 *  and one visitor's mistakes never lock the account for anybody else. */
export function failedSignInLimiter(limit: CountLimit, now: () => number = Date.now) {
  const hits = new Map<string, number[]>();
  return function failedSignInMw(req: Request, res: Response, next: NextFunction) {
    const email = emailOf(req);
    if (!email) return next();
    const key = `${ipOf(req)}|${email}`;
    const t = now();
    const recent = (hits.get(key) || []).filter((h) => t - h < limit.windowMs);
    if (recent.length >= limit.max) return tooMany(res, limit.windowMs - (t - recent[0]));
    res.on("finish", () => {
      const done = now();
      if (res.statusCode === 401) remember(hits, key, [...(hits.get(key) || []).filter((h) => done - h < limit.windowMs), done], done, limit.windowMs);
      else if (res.statusCode >= 200 && res.statusCode < 300) hits.delete(key);
    });
    next();
  };
}

export const ipOf = (req: Request) => hashIp(req.ip || req.socket?.remoteAddress || undefined);
export function emailOf(req: Request): string | null {
  const e = (req.body as { email?: unknown } | undefined)?.email;
  return typeof e === "string" && e.trim() ? e.trim().toLowerCase().slice(0, 200) : null;
}

const KEY_CAP = 20_000;
function remember(m: Map<string, number[]>, key: string, v: number[], t: number, windowMs: number) {
  m.delete(key); // re-insert, so the oldest-touched key is first
  m.set(key, v);
  if (m.size <= KEY_CAP) return;
  m.forEach((arr, k) => { if (!arr.length || t - arr[arr.length - 1] >= windowMs) m.delete(k); });
  while (m.size > KEY_CAP) m.delete(m.keys().next().value as string);
}
function tooMany(res: Response, waitMs: number) {
  res.setHeader("Retry-After", String(Math.max(1, Math.ceil(waitMs / 1000))));
  return res.status(429).json({ error: "Too many attempts. Please try again later." });
}

/** Request-log lines carry an answer's text only when it is an error, and never for account data. */
const PRIVATE_LOG = /^\/api\/(auth|account|admin|_admin|bot|diag|billing|waitlist|positions|orders|trades|shorts|watchlist|ticker-dossier|forecast)(\/|$)/;
export function mayLogAnswer(path: string, status: number): boolean {
  return status >= 400 && !PRIVATE_LOG.test(path);
}
