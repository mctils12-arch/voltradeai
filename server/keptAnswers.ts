/**
 * keptAnswers.ts: a data page shows the last saved answer, with its age,
 * while the server reads the data for the first time after a restart.
 *
 * WHY (2026-12-27): about forty data pages answer from memory only. After
 * every restart they said "warming up" until their first read finished:
 * seconds for a small feed, about 8 minutes for the company aircraft page.
 * derivedSnapshot.ts already solved this for two pages (portdwell and
 * shadowstats); this gives the same to the rest from one list, with no
 * change to any feed.
 *
 * HOW: installKeptAnswers(app) runs before the routes are registered and
 * wraps the handlers listed in KEPT_ROUTES. A good answer is saved on the
 * data volume, at most once an hour a page: when a visitor asks for it, and
 * by an hourly round that asks each handler directly, so a page nobody
 * opened is kept too. When the handler answers `warming_up`, the saved
 * answer goes out instead, with `kept_at` saying when it was saved.
 *
 * HONESTY: `kept_at` is never re-stamped, a saved answer is never saved
 * again, it is never cached by a browser, and one older than 7 days
 * (SNAPSHOT_MAX_AGE_MS) is not served at all.
 *
 * LEFT OUT on purpose: warnings and what is true right now (weather alerts,
 * fires near facilities, airport and border status, plants under alerts),
 * where an old answer could mislead; the pages that report on the server
 * itself; and air quality, whose provider does not allow keeping readings.
 * The /api/v1 twins are unchanged: they still answer 503 until fresh.
 */
import type { Express, Request, Response, NextFunction } from "express";
import { loadSnapshot, saveSnapshot, snapshotDir } from "./derivedSnapshot";

export const KEPT_ROUTES: readonly string[] = [
  "appstore-rankings", "ats-summary", "attention", "bank-failures", "clinical-trials", "contracts", "cot",
  "crop-conditions", "drought", "dtcc-swaps", "dts", "eu-day-ahead-prices", "eu-generation-mix", "eu-load",
  "eu-macro", "facility-events", "fda-events", "fleet-utilization", "fmcsa-oos", "ftd", "github-activity",
  "gnss-integrity-signal", "grid-demand", "grid-generation", "grid-stress", "imports", "macro",
  "methane-plumes/asset-stats", "microstructure", "nrc-reactor-status", "occ-volume", "plant-operations",
  "short-interest", "short-volume", "tff", "treasury-auctions", "vehicle-complaints", "vix-term-structure",
].map((p) => `/api/data/${p}`);

/** One save an hour a page: the feeds behind these pages move hourly or slower. */
export const KEEP_EVERY_MS = 60 * 60_000;
/** The first round starts after the slowest first read (company aircraft, about 8 min). */
export const KEEP_FIRST_ROUND_MS = 15 * 60_000;
/** Pause between two pages in a round, so a round never holds the server. */
export const KEEP_SPACING_MS = 2_000;
/** A larger answer is not kept: it would hold the server while it is written. */
export const KEEP_MAX_CHARS = 4_000_000;
/** How long a round waits for one handler. */
const ASK_TIMEOUT_MS = 20_000;

type Handler = (req: Request, res: Response, next: NextFunction) => unknown;
type Body = Record<string, unknown>;

export const keptName = (route: string): string => `kept_${route.replace(/^\/api\/data\//, "").replace(/[^a-z0-9]+/gi, "_")}`;

const isBody = (b: unknown): b is Body => !!b && typeof b === "object" && !Array.isArray(b);
export const isWarming = (status: number, body: unknown): boolean =>
  (status === 200 || status === 503) && isBody(body) && body.warming_up === true;
/** Worth keeping: a real answer. Not an error, a warm-up, a feed that is
 *  switched off or waits for its key, or an answer that was itself kept. */
export const isKeepable = (status: number, body: unknown): boolean =>
  status === 200 && isBody(body) && !body.warming_up && !body.error && !body.kept_at
  && body.enabled !== false && !body.awaiting_key && !body.awaiting_enable;

export interface KeptAnswers {
  /** One round: asks every kept page whose saved copy is older than an hour. */
  round: () => Promise<number>;
  /** The listed routes that were registered, for the test that none is misspelled. */
  routes: () => string[];
}

export interface KeptOpts {
  dir?: string; now?: () => number; spacingMs?: number;
  /** null: no timers (tests) */
  firstRoundMs?: number | null;
}

/** Call once, before the routes are registered. */
export function installKeptAnswers(app: Pick<Express, "get">, opts: KeptOpts = {}): KeptAnswers {
  const now = opts.now ?? Date.now;
  const dir = () => opts.dir ?? snapshotDir();
  const wanted = new Set(KEPT_ROUTES);
  const handlers = new Map<string, Handler>();
  const savedAt = new Map<string, number>();

  const keep = (route: string, status: number, body: unknown): boolean => {
    if (!isKeepable(status, body) || now() - (savedAt.get(route) ?? -Infinity) < KEEP_EVERY_MS) return false;
    savedAt.set(route, now()); // also on a failed or refused save: tried again in an hour, not on every request
    try {
      if (JSON.stringify(body).length > KEEP_MAX_CHARS) return false;
      return saveSnapshot(keptName(route), { at: now(), data: body }, dir());
    } catch { return false; }
  };

  const wrap = (route: string, handler: Handler): Handler => (req, res, next) => {
    // Only the page's own plain request: a query string asks for something else.
    if (Object.keys(req.query ?? {}).length > 0) return handler(req, res, next);
    const json = res.json.bind(res);
    res.json = ((body?: unknown) => {
      if (isWarming(res.statusCode, body)) {
        const kept = loadSnapshot(keptName(route), dir(), now());
        if (kept) {
          res.status(200);
          res.removeHeader("Retry-After");
          res.set("Cache-Control", "no-store");
          return json({ ...(kept.data as Body), kept_at: new Date(kept.at).toISOString() });
        }
      } else {
        keep(route, res.statusCode, body);
      }
      return json(body);
    }) as Response["json"];
    return handler(req, res, next);
  };

  const get = app.get.bind(app) as (...a: unknown[]) => unknown;
  (app as { get: unknown }).get = (path: unknown, ...rest: unknown[]) => {
    if (typeof path === "string" && wanted.has(path) && rest.length === 1 && typeof rest[0] === "function") {
      handlers.set(path, rest[0] as Handler);
      return get(path, wrap(path, rest[0] as Handler));
    }
    return get(path, ...rest);
  };

  let running = false;
  const round = async (): Promise<number> => {
    if (running) return 0;
    running = true;
    let kept = 0;
    try {
      for (const [route, handler] of Array.from(handlers)) {
        if (now() - (savedAt.get(route) ?? -Infinity) < KEEP_EVERY_MS) continue;
        const a = await askHandler(handler, route);
        if (a && keep(route, a.status, a.body)) kept += 1;
        await new Promise((r) => { const t = setTimeout(r, opts.spacingMs ?? KEEP_SPACING_MS); t.unref?.(); });
      }
    } finally { running = false; }
    return kept;
  };
  const first = opts.firstRoundMs === undefined ? KEEP_FIRST_ROUND_MS : opts.firstRoundMs;
  if (first !== null) {
    setTimeout(() => {
      void round();
      setInterval(() => { void round(); }, KEEP_EVERY_MS).unref?.();
    }, first).unref?.();
  }
  return { round, routes: () => Array.from(handlers.keys()) };
}

/** Ask a route's handler for its plain answer without a web request, so a
 *  round counts as no visitor and meets no request limit. null: no answer. */
export function askHandler(handler: Handler, route: string, timeoutMs = ASK_TIMEOUT_MS): Promise<{ status: number; body: unknown } | null> {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(null), timeoutMs);
    timer.unref?.();
    const done = (v: { status: number; body: unknown } | null) => { clearTimeout(timer); resolve(v); };
    const res: Record<string, unknown> = { statusCode: 200, headersSent: false, locals: {} };
    const self = () => res;
    Object.assign(res, {
      status: (n: number) => { res.statusCode = n; return res; },
      set: self, header: self, setHeader: self, removeHeader: self, type: self, vary: self,
      getHeader: () => undefined, get: () => undefined, on: self, once: self,
      json: (body: unknown) => { done({ status: res.statusCode as number, body }); return res; },
      send: () => { done(null); return res; }, end: () => { done(null); return res; },
    });
    const req = { method: "GET", path: route, url: route, originalUrl: route, query: {}, params: {}, headers: {}, cookies: {}, get: () => undefined, header: () => undefined, on: () => req };
    try {
      Promise.resolve(handler(req as unknown as Request, res as unknown as Response, (() => done(null)) as NextFunction)).catch(() => done(null));
    } catch { done(null); }
  });
}
