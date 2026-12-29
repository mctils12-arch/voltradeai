// GET /api/data/3dtiles/{status,root,proxy} — Google Photorealistic 3D Tiles
// (worldview-globe G3). MOVED here from server/routes.ts on 2026-12-09 ([REPAIR]
// 3d-1) so the three handlers can be mounted in an Express app in a test with a
// fake fetch, a fake ledger and a fake owner check (server/tiles3dRoutes.test.ts).
//
// What changed in the move (3d-1, research/open_questions.md):
//   - /root and /proxy answer only to the owner's session or the diag token
//     (x-diag-token). No client calls them; before this, any visitor's GET
//     could start a billable session. The check runs BEFORE the budget ledger
//     is read and before any call to Google. /status stays public and spends
//     nothing.
//   - A failed root returns Google's own error status / reason / message, cut
//     to 300 characters, with the key removed (the key itself, any Google
//     key-shaped string, then the shared scrubber). Production 2026-12-09
//     answered 502 "google 3dtiles root 404" and the reason was thrown away.
//   - /status tells the truth: the last root attempt (time, result, Google's
//     reason), and `available` only after a root has succeeded. The existing
//     fields (enabled, awaiting_key, note, budget) keep their names; `enabled`
//     still means "a key is set".
//   - /proxy forwards Google's Cache-Control and ETag unchanged (Map Tiles
//     policy: respect them; no shared caching of Google content). With none
//     from Google it sends "private, no-store". It used to send
//     "public, max-age=3600".
//
// The seams a test uses, all absent in production: `fetchImpl`, `env`,
// `ledgerFile`, `stateFile`, `now`, `audit`, `log`. `ownerGate` is always
// passed in (routes.ts passes auth.ts's requireOwner): this module does not
// import auth.ts, which opens the user database when it loads.

import fs from "node:fs";
import path from "node:path";
import type { Express, Request, Response, NextFunction, RequestHandler } from "express";
import { checkDiagToken } from "./diag";
import { scrubString, REDACTED } from "./sentryScrub";
import { is3dTilesUrl, withKey, ROOT_URL } from "./tiles3dProxy";
import { streamTile, type TileGet } from "./tiles3dStream";
import {
  authorizeRoot, budgetStatus, loadLedger, recordRoot, tiles3dStateDir, LEDGER,
} from "./tiles3dBudget";

export const GOOGLE_TEXT_CAP = 300;
/** Google API keys: "AIza" + 35 characters. Any string of that shape is removed. */
const GOOGLE_KEY_SHAPE_RE = /AIza[0-9A-Za-z_-]{20,}/g;

/** One string from Google with the key removed and cut to GOOGLE_TEXT_CAP. Pure. */
export function scrubGoogleText(s: unknown, key: string): string {
  let t = typeof s === "string" ? s : s == null ? "" : String(s);
  if (key) t = t.split(key).join(REDACTED);
  t = t.replace(GOOGLE_KEY_SHAPE_RE, REDACTED);
  t = scrubString(t);
  return t.length > GOOGLE_TEXT_CAP ? t.slice(0, GOOGLE_TEXT_CAP) : t;
}

export interface GoogleError {
  http: number;
  status: string | null;
  reason: string | null;
  message: string | null;
}

interface GoogleEnvelope { status?: unknown; message?: unknown; details?: unknown[] }

/** The `error` object of a JSON body, or null for a body that is not JSON or
 *  has none. Pure. */
function googleEnvelope(bodyText: string): GoogleEnvelope | null {
  let j: unknown;
  try {
    j = JSON.parse(bodyText);
  } catch {
    return null; // not JSON: the caller keeps the raw text as the message
  }
  const e = j && typeof j === "object" ? (j as { error?: unknown }).error : null;
  return e && typeof e === "object" ? (e as GoogleEnvelope) : null;
}

/** Google's error envelope ({error:{code,status,message,details:[{reason}]}})
 *  read from a response body, every string scrubbed. A body that is not that
 *  shape gives its first 300 scrubbed characters as the message. Pure. */
export function parseGoogleError(http: number, bodyText: string, key: string): GoogleError {
  let status: string | null = null;
  let reason: string | null = null;
  let message: string | null = null;
  const e = googleEnvelope(bodyText);
  if (e) {
    if (e.status != null) status = scrubGoogleText(e.status, key);
    if (e.message != null) message = scrubGoogleText(e.message, key);
    const details = Array.isArray(e.details) ? e.details : [];
    const withReason = details.find((d): d is { reason: string } =>
      !!d && typeof d === "object" && typeof (d as { reason?: unknown }).reason === "string");
    if (withReason) reason = scrubGoogleText(withReason.reason, key);
  }
  if (status === null && reason === null && message === null && bodyText) {
    message = scrubGoogleText(bodyText, key) || null;
  }
  return { http, status, reason, message };
}

export interface RootAttempt {
  at: string;
  ok: boolean;
  http: number | null;
  google_status: string | null;
  reason: string | null;
  message: string | null;
}

// DURABLE: beside the root ledger, in tiles3dStateDir() (DATA_DIR, else
// /data/voltrade on the Railway volume, /tmp only locally), so the last
// attempt survives a redeploy.
export const ROOT_STATE_FILE = path.join(tiles3dStateDir(), "tiles3d_root_last.json");

export function loadLastAttempt(file = ROOT_STATE_FILE): RootAttempt | null {
  try {
    if (!fs.existsSync(file)) return null;
    const j = JSON.parse(fs.readFileSync(file, "utf8"));
    return j && typeof j === "object" && typeof j.at === "string" ? (j as RootAttempt) : null;
  } catch { return null; }
}

export function saveLastAttempt(a: RootAttempt, file = ROOT_STATE_FILE): void {
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, JSON.stringify(a));
  } catch (e: unknown) {
    // best-effort, like the ledger: never block the response on disk
    console.warn("[tiles3d] last-attempt state not written:", (e as Error)?.message || e);
  }
}

/** /status's `root` block and its one-line note. Pure. */
export function rootStatus(keyed: boolean, last: RootAttempt | null): {
  available: boolean; root: Record<string, unknown>; note: string;
} {
  if (!keyed) {
    return { available: false, root: { result: "no_key" }, note: "GOOGLE_MAPS_API_KEY not set — 3D Tiles inactive" };
  }
  if (!last) {
    return {
      available: false,
      root: { result: "not_tried" },
      note: "key set; no root request tried yet, so 3D Tiles are unverified (root and proxy answer to the owner only)",
    };
  }
  const root = {
    result: last.ok ? "ok" : "error",
    last_attempt_at: last.at,
    http: last.http,
    google_status: last.google_status,
    reason: last.reason,
    message: last.message,
  };
  if (last.ok) {
    return { available: true, root, note: `3D Tiles available (last root succeeded ${last.at}); root requests capped in the free tier` };
  }
  const why = [last.http != null ? `HTTP ${last.http}` : null, last.google_status, last.reason, last.message]
    .filter(Boolean).join(" · ");
  return { available: false, root, note: `3D Tiles unavailable: the last root request (${last.at}) failed — ${why || "no reason given"}` };
}

/** Owner session OR the diag token. The token is checked first (it needs no
 *  database); otherwise the owner check answers, 401/403 on failure. */
export function ownerOrDiag(ownerGate: RequestHandler, env: () => NodeJS.ProcessEnv): RequestHandler {
  return (req: Request, res: Response, next: NextFunction) => {
    const provided = String(req.headers["x-diag-token"] || "");
    if (provided && checkDiagToken(env(), provided)) return next();
    return ownerGate(req, res, next);
  };
}

export interface Tiles3dDeps {
  ownerGate: RequestHandler;
  env?: NodeJS.ProcessEnv;
  fetchImpl?: typeof fetch;
  /** How a tile is asked for when it is handed on as it arrives; https in production. */
  tileGet?: TileGet;
  ledgerFile?: string;
  stateFile?: string;
  now?: () => number;
  audit?: (type: string, message: string) => void;
  log?: (line: string) => void;
}

export function registerTiles3dRoutes(app: Express, deps: Tiles3dDeps): void {
  const env = () => deps.env ?? process.env;
  const doFetch = (u: string, init: RequestInit) => (deps.fetchImpl ?? fetch)(u, init);
  const ledgerFile = deps.ledgerFile ?? LEDGER;
  const stateFile = deps.stateFile ?? ROOT_STATE_FILE;
  const now = deps.now ?? Date.now;
  const audit = deps.audit ?? (() => {});
  const log = deps.log ?? ((line: string) => console.warn(line));
  const keyOf = () => (env().GOOGLE_MAPS_API_KEY || "").trim();
  const gate = ownerOrDiag(deps.ownerGate, env);

  // Public, NO-SPEND: the key's presence, the last root attempt and the budget.
  app.get("/api/data/3dtiles/status", (_req, res) => {
    try {
      const keyed = !!keyOf();
      const s = rootStatus(keyed, keyed ? loadLastAttempt(stateFile) : null);
      res.json({
        enabled: keyed,
        awaiting_key: !keyed,
        available: s.available,
        note: s.note,
        root: s.root,
        budget: budgetStatus(loadLedger(ledgerFile), now()),
      });
    } catch (e: unknown) { res.status(500).json({ error: (e as Error)?.message }); }
  });

  // ROOT — the one BILLABLE request (starts a session). Owner/diag-gated, then
  // key-gated, then budget-gated (authorizeRoot), ledgered on success.
  app.get("/api/data/3dtiles/root", gate, async (_req, res) => {
    const key = keyOf();
    if (!key) return res.status(503).json({ enabled: false, awaiting_key: true, error: "GOOGLE_MAPS_API_KEY not set" });
    const decision = authorizeRoot(loadLedger(ledgerFile), now());
    if (!decision.authorized) return res.status(429).json({ error: decision.detail, reason: decision.reason, budget: decision });
    const at = new Date(now()).toISOString();
    try {
      const r = await doFetch(withKey(ROOT_URL, key), { signal: AbortSignal.timeout(15000) });
      if (!r.ok) {
        const text = await r.text().catch(() => ""); // body unreadable: the status alone
        const g = parseGoogleError(r.status, text, key);
        saveLastAttempt({ at, ok: false, http: g.http, google_status: g.status, reason: g.reason, message: g.message }, stateFile);
        const line = `google 3dtiles root ${g.http}${g.status ? ` ${g.status}` : ""}${g.reason ? ` (${g.reason})` : ""}${g.message ? `: ${g.message}` : ""}`;
        log(`[tiles3d] ${line}`);
        audit("TILES3D-ROOT-ERROR", line);
        return res.status(502).json({ error: `google 3dtiles root ${g.http}`, google: g });
      }
      const json = await r.json();
      recordRoot(now(), "root", ledgerFile); // ledger only on a real, successful spend
      saveLastAttempt({ at, ok: true, http: r.status, google_status: null, reason: null, message: null }, stateFile);
      res.json(json);
    } catch (e: unknown) {
      const msg = scrubGoogleText((e as Error)?.message || "root fetch failed", key);
      saveLastAttempt({ at, ok: false, http: null, google_status: null, reason: null, message: msg }, stateFile);
      log(`[tiles3d] google 3dtiles root fetch failed: ${msg}`);
      audit("TILES3D-ROOT-ERROR", `google 3dtiles root fetch failed: ${msg}`);
      res.status(502).json({ error: msg });
    }
  });

  // CHILD PROXY — free within the session. Owner/diag-gated; tight allowlist
  // (is3dTilesUrl) so this can never become an open proxy / SSRF vector.
  app.get("/api/data/3dtiles/proxy", gate, async (req, res) => {
    const key = keyOf();
    if (!key) return res.status(503).end();
    const u = String(req.query.u || "");
    if (!is3dTilesUrl(u)) return res.status(400).json({ error: "url not allowed" });
    // TILES3D_STREAM=off goes back to the whole tile at a time, below, without a release
    if (env().TILES3D_STREAM !== "off" && (deps.tileGet || !deps.fetchImpl)) return streamTile(withKey(u, key), req, res, deps.tileGet);
    try {
      const r = await doFetch(withKey(u, key), { signal: AbortSignal.timeout(20000) });
      if (!r.ok) return res.status(502).end();
      res.setHeader("content-type", r.headers.get("content-type") || "application/octet-stream");
      const cc = r.headers.get("cache-control");
      const etag = r.headers.get("etag");
      res.setHeader("cache-control", cc || "private, no-store");
      if (etag) res.setHeader("etag", etag);
      res.end(Buffer.from(await r.arrayBuffer()));
    } catch { res.status(502).end(); }
  });
}
