// ACCOUNT GATE (owner, 2026-12-28: "you have to make an account to access
// anything"). The site's data needs a signed-in account; the front page and the
// information pages stay open.
//
// The check is HERE, on the server, and it denies by default: every /api path and
// every map-data file needs an account unless it is on the short open lists below.
// A new data route is therefore locked the day it is written. The sign-in page in
// the client is only the polite front of this.
//
// Mounted by routes.ts right after the session cookie is read and before any data
// route; express.static (static.ts) is mounted later still, so files are covered.
import path from "path";
import type { Request, Response, NextFunction } from "express";

/** Open /api paths: exact. Everything a visitor needs to see the front page, sign up or sign in. */
export const OPEN_API: ReadonlySet<string> = new Set([
  "/api/health",                // Railway's health check, and this server's own sampler
  "/api/waitlist",              // the early-access form
  "/api/public/globe",          // the front page's moving Earth (publicGlobe.ts)
  "/api/data/boundaries",       // its land outline (Natural Earth, public domain)
  "/api/data/platform/stats",   // its counters
]);

/** Open /api branches: each one has its own check, or is documentation or legal text. */
export const OPEN_API_BRANCHES: readonly string[] = [
  "/api/auth",        // sign up, sign in, sign out, reset (auth.ts + accountGuards.ts)
  "/api/v1",          // API customers: every data call there checks an x-api-key
  "/api/legal",       // terms
  "/api/newsletter",  // public writing
  "/api/diag",        // operator token of its own
  "/api/_admin",      // operator token of its own
  "/api/_internal",   // trap addresses (antiScraping.ts)
];

/** Folders of client/public that ARE the map's data. */
export const LOCKED_FILES: ReadonlySet<string> = new Set([
  "tiles", "tiles-r2", "city3d", "space", "cables", "airspace", "models", "datacenters",
  "city3d-photo", "platforms", "imagery", "tz", "minerals", "ocean", "refineries", "infra", "moon.html",
]);

/** Everything else in client/public: pictures and code the open pages use. */
export const OPEN_FILES: ReadonlySet<string> = new Set([
  "assets", "landing", "facility", "newsletter", "draco", "vendor", "manifest.webmanifest",
  "favicon.ico", "favicon-32.png", "favicon-256.png", "icon-192.png", "icon-512.png", "icon-maskable-512.png",
  "newsletter-hero.png", "newsletter-logo.png", "newsletter-mockup.png",
  "share.jpg", // the picture a shared link shows
]);

/** The plane page and its lists (/planeapp/) ask for an account. Its icons and manifest stay open:
 *  a phone reads those without cookies when the page is added to the home screen. */
const OPEN_PLANE_FILES = /^\/planeapp\/(manifest\.json|icon-[a-z0-9-]+\.png)$/;

/** One spelling per address, the way the router (case-insensitive) and the file
 *  server (decodes, joins "." and "//") will read it. null = not decodable. */
export function canonicalPath(raw: string): string | null {
  let p: string;
  try { p = decodeURIComponent(raw); } catch { return null; }
  if (p.includes("\0")) return null;
  p = path.posix.normalize(`/${p}`).toLowerCase();
  return p.length > 1 ? p.replace(/\/+$/, "") : p;
}

/** Every way an address can be read: as it was sent (the router), and decoded and joined (the
 *  file server), once and once more. null = not decodable. */
function readings(raw: string): string[] | null {
  const sent = raw.toLowerCase(), once = canonicalPath(raw);
  if (once === null) return null;
  const again = canonicalPath(once) ?? once; // a name with a real "%" in it stays as it is
  return [sent.length > 1 ? sent.replace(/\/$/, "") : sent, once, again, canonicalPath(again.replace(/\\/g, "/")) ?? again];
}

const under = (p: string, branch: string) => p === branch || p.startsWith(`${branch}/`);

/** Does this address need an account? It is open only when each way of reading it is open. */
export function needsAccount(rawPath: string): boolean {
  const all = readings(rawPath);
  return all === null || all.some(locked);
}

function locked(p: string): boolean {
  if (under(p, "/api")) return !OPEN_API.has(p) && !OPEN_API_BRANCHES.some((b) => under(p, b));
  if (under(p, "/planeapp")) return !OPEN_PLANE_FILES.test(p);
  return LOCKED_FILES.has(p.split("/")[1] ?? "");
}

export interface AccountGateDeps {
  signedIn: (req: Request) => boolean;
  /** the operator's own read-only checks (x-diag-token, diag.ts) */
  operator: (req: Request) => boolean;
  /** the Plane Tracker app's key: reading the plane feeds and nothing else (planeKey.ts) */
  planeKey?: (req: Request) => "none" | "ok" | "refused" | "busy";
  /** release checks read the running version from an answer; a refusal still says it */
  version: string;
}

/** A page being opened, not data being read. Older browsers (a wall tablet) don't say so
 *  in Sec-Fetch-Dest; what they ask for does. */
const opensAPage = (req: Request): boolean => {
  const dest = req.headers["sec-fetch-dest"];
  return dest === undefined ? /\btext\/html\b/.test(req.headers.accept ?? "") : dest === "document";
};

/** An answer meant for one account must not be kept by a shared cache on the way. */
function keepPrivate(res: Response): void {
  const writeHead = res.writeHead.bind(res) as (...a: unknown[]) => Response;
  res.writeHead = ((...args: unknown[]) => {
    const cc = res.getHeader("Cache-Control");
    if (typeof cc === "string" && /\bpublic\b/.test(cc)) res.setHeader("Cache-Control", cc.replace(/\bpublic\b/, "private"));
    return writeHead(...args);
  }) as typeof res.writeHead;
}

export function accountGate(deps: AccountGateDeps) {
  return function accountGateMw(req: Request, res: Response, next: NextFunction) {
    if (!needsAccount(req.path)) return next();
    const reading = req.method === "GET" || req.method === "HEAD";
    if (deps.signedIn(req) || (reading && deps.operator(req))) {
      keepPrivate(res);
      return next();
    }
    const key = deps.planeKey?.(req) ?? "none";
    if (key === "ok") { keepPrivate(res); return next(); }
    res.setHeader("Cache-Control", "no-store");
    if (key === "busy") return res.setHeader("Retry-After", "60").status(429).json({ error: "Too many requests with this key" });
    if (key === "refused") return res.status(401).json({ error: "This key doesn't work", code: "plane_key_refused", server_version: deps.version });
    // a page opened from its address goes to the sign-in page and comes back
    if (reading && !/^\/+api(\/|$)/i.test(req.path) && opensAPage(req)) {
      return res.redirect(302, `/login?next=${encodeURIComponent(canonicalPath(req.path) ?? "/app")}`);
    }
    return res.status(401).json({ error: "Authentication required", sign_up: "/login?new=1", server_version: deps.version });
  };
}
