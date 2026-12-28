// skyRoutes.ts: the server's side of a past flight (pastSky.ts has the answers and
// the rules). It checks the question, says who is asking, and passes the helper
// process's answer on as it came, already compressed.
import zlib from "zlib";
import type { Express, Request, Response } from "express";
import { isOwnerSession } from "./ownerAccess";
import { registerHeapGauge } from "./heapDiag";
import { SkyHelper, SkyBusy } from "./skyHelper";
import type { PastAsk } from "./pastSky";

const DAY = 86_400;
export const PAST_SKY_MAX_SPAN = 20 * 3600;
export const PAST_SKY_MAX_DEFAULT = 600;
export const PAST_SKY_MAX_LIMIT = 2_000;
export const PAST_FLIGHTS_MAX_DAYS = 31;
const AGO_MAX = 400 * DAY;

type Asked = { ok: true; from: number; to: number } | { ok: false; error: string };
export function parseSpan(q: Record<string, unknown>, nowSec: number): Asked {
  const from = Number(q.from), to = Number(q.to);
  if (!Number.isInteger(from) || !Number.isInteger(to) || to <= from) return { ok: false, error: "from/to (unix seconds, to > from) required" };
  if (to - from > PAST_SKY_MAX_SPAN) return { ok: false, error: `span too long (max ${PAST_SKY_MAX_SPAN / 3600} hours)` };
  if (from < nowSec - AGO_MAX || from > nowSec) return { ok: false, error: "from is outside what is recorded" };
  return { ok: true, from, to: Math.min(to, nowSec) };
}
const cap = (v: unknown, dflt: number, max: number): number | null => {
  if (v === undefined) return dflt;
  const n = Number(v);
  return Number.isInteger(n) && n >= 1 && n <= max ? n : null;
};
const HEX = /^~?[0-9a-f]{6}$/;

/** answers a question with gzipped JSON */
export type AskPast = (q: PastAsk) => Promise<Buffer>;

export function registerPastSkyRoutes(app: Express, deps: { ask?: AskPast; now?: () => number; isOwner?: (req: Request) => boolean } = {}): void {
  let ask = deps.ask;
  if (!ask) {
    const helper = new SkyHelper();
    ask = (q) => helper.ask(q);
    registerHeapGauge("skyHelper", () => ({ entries: helper.waiting(), running: helper.running() }));
  }
  const now = deps.now ?? (() => Math.floor(Date.now() / 1000));
  const isOwner = deps.isOwner ?? ((req: Request) => isOwnerSession(req));
  const send = async (req: Request, res: Response, q: PastAsk) => {
    try {
      const gz = await (ask as AskPast)(q);
      res.type("application/json").vary("Accept-Encoding");
      if (req.acceptsEncodings("gzip")) res.setHeader("Content-Encoding", "gzip").end(gz);
      else res.end(zlib.gunzipSync(gz));
    } catch (e) {
      if (e instanceof SkyBusy) return void res.status(503).setHeader("Retry-After", "5").json({ error: "Too many past flights are being opened at once; try again in a moment." });
      console.warn("[past-sky]", (e as Error)?.message);
      res.status(502).json({ error: "The recorded sky could not be read just now." });
    }
  };
  app.get("/api/data/aircraft/past-track", async (req, res) => {
    res.setHeader("Cache-Control", "no-store");
    const hex = String(req.query.hex ?? "").toLowerCase(), span = parseSpan(req.query as Record<string, unknown>, now()), max = cap(req.query.max, 2_000, 10_000);
    if (!HEX.test(hex)) return res.status(400).json({ error: "hex required" });
    if (!span.ok) return res.status(400).json({ error: span.error });
    if (max == null) return res.status(400).json({ error: "max must be 1..10000" });
    await send(req, res, { op: "track", hex, from: span.from, to: span.to, max, owner: isOwner(req) });
  });
  app.get("/api/data/aircraft/past-flights", async (req, res) => {
    res.setHeader("Cache-Control", "no-store");
    const hex = String(req.query.hex ?? "").toLowerCase(), days = cap(req.query.days, 30, PAST_FLIGHTS_MAX_DAYS);
    if (!HEX.test(hex)) return res.status(400).json({ error: "hex required" });
    if (days == null) return res.status(400).json({ error: `days must be 1..${PAST_FLIGHTS_MAX_DAYS}` });
    await send(req, res, { op: "flights", hex, days, nowSec: now(), owner: isOwner(req) });
  });
  app.get("/api/data/aircraft/past-sky", async (req, res) => {
    res.setHeader("Cache-Control", "no-store");
    const p = String(req.query.bbox ?? "").split(",").map(Number), span = parseSpan(req.query as Record<string, unknown>, now());
    const max = cap(req.query.max, PAST_SKY_MAX_DEFAULT, PAST_SKY_MAX_LIMIT), ex = String(req.query.exclude ?? "").toLowerCase();
    if (p.length !== 4 || p.some((x) => !Number.isFinite(x)) || Math.abs(p[0]) > 180 || Math.abs(p[2]) > 180 || p[1] >= p[3]) return res.status(400).json({ error: "bbox=w,s,e,n required" });
    if (!span.ok) return res.status(400).json({ error: span.error });
    if (max == null) return res.status(400).json({ error: `max must be 1..${PAST_SKY_MAX_LIMIT}` });
    await send(req, res, { op: "sky", box: { w: p[0], s: Math.max(-90, p[1]), e: p[2], n: Math.min(90, p[3]) }, from: span.from, to: span.to,
      zoom: Math.max(0, Math.min(22, Number(req.query.zoom) || 6)), max, exclude: HEX.test(ex) ? ex : null, owner: isOwner(req), nowSec: now() });
  });
}
