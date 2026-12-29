// PLANE PASS (2026-12-28, asked for by the owner: one sign-in for the Flight
// Department app and the plane page). The Flight Department site knows who is
// signed in there. When its owner opens the plane page from it, that site's server
// signs a short note ("handover") and this server swaps the note for a pass on that
// phone. The pass reads the owner's saved planes and their flights on the plane
// page. It is not a sign-in: everything else treats it as signed out.
//
//   - a note works once, for at most a minute, and is made only by a server that
//     holds the key both sites keep in their settings (PLANE_HANDOVER_KEY);
//   - without that key every part of this is off;
//   - only a hash of a pass is stored, and a pass ends with the key it was made under;
//   - auth.ts and its sessions are not used and not changed.
import crypto from "crypto";
import type { Database as DatabaseType } from "better-sqlite3";
import type { Express, NextFunction, Request, Response } from "express";
import { hashIp } from "./requestLog";

export const PASS_COOKIE = "vt_fleet";
export const PASS_MS = 30 * 24 * 3600_000;
export const HANDOVER_MAX_SEC = 60;
const CLOCK_SEC = 5, USED_KEPT_MS = 10 * 60_000, TRIES_PER_MIN = 20, MAX_CHARS = 2048;

/** the key as bytes, or null when it isn't set or isn't 64 hex characters */
export function handoverKey(hex: string | undefined): Buffer | null {
  return hex && /^[0-9a-f]{64}$/i.test(hex.trim()) ? Buffer.from(hex.trim(), "hex") : null;
}

export type Handover = { ok: true; jti: string } | { ok: false; why: "expired" | "refused" };
/** Checks a note, the signature first: nothing in it is read before that holds. */
export function readHandover(note: unknown, key: Buffer, nowMs: number): Handover {
  const no = { ok: false, why: "refused" } as const;
  const m = typeof note === "string" && note.length <= MAX_CHARS ? /^(v1\.([A-Za-z0-9_-]+))\.([A-Za-z0-9_-]{43})$/.exec(note) : null;
  if (!m) return no;
  const want = crypto.createHmac("sha256", key).update(m[1]).digest(), got = Buffer.from(m[3], "base64url");
  if (got.length !== want.length || !crypto.timingSafeEqual(got, want)) return no;
  let p: Record<string, unknown>;
  try { p = JSON.parse(Buffer.from(m[2], "base64url").toString("utf8")) as Record<string, unknown>; } catch { return no; }
  if (!p || p.iss !== "flight-department" || p.aud !== "voltradeai-planeapp" || p.sub !== "owner") return no;
  const { iat, exp, jti } = p, now = nowMs / 1000;
  if (!Number.isInteger(iat) || !Number.isInteger(exp) || typeof jti !== "string" || !/^[A-Za-z0-9_-]{22,64}$/.test(jti)) return no;
  if ((exp as number) - (iat as number) > HANDOVER_MAX_SEC || (exp as number) <= (iat as number) || (iat as number) > now + CLOCK_SEC) return no;
  return (exp as number) <= now ? { ok: false, why: "expired" } : { ok: true, jti };
}

const sha = (s: string | Buffer) => crypto.createHash("sha256").update(s).digest("hex");
const holders = new WeakSet<object>();
let saved: () => readonly { reg: string; hex?: string | null }[] = () => [];

/** Does this request carry a good pass? Only ever true for reading. */
export const hasPlanePass = (req: object): boolean => holders.has(req);
/** the owner's saved planes, from the server's own list */
export const passReadsOf = (planes: typeof saved): void => { saved = planes; };
/** ...and is it about one of the owner's saved planes? */
export const passReads = (req: object, plane: { reg?: string | null; hex?: string | null }): boolean =>
  holders.has(req) && saved().some((p) => (!!plane.reg && p.reg === plane.reg.toUpperCase()) || (!!plane.hex && !!p.hex && p.hex.toLowerCase() === plane.hex.toLowerCase()));

/** the addresses the plane page reads, for the account check: a pass opens these and nothing else */
const OPENS = new Set(["/planeapp", "/planeapp/index.html", "/tz/timezone_lines.json", "/api/data/boundaries", "/api/data/boundaries_admin1", ...["", "/global", "/tracked", "/fleet"].map((p) => `/api/data/aircraft${p}`)]);
const OPENS_ONE = /^\/api\/data\/aircraft\/(live|track|daytrace|trips|plan|filed|entity)\/[a-z0-9-]{2,10}$/, OPENS_FILES = /^\/(?:(?:planeapp|models)\/[a-z0-9_./-]+|tiles\/(?:places|roads)[a-z0-9_]*\.(?:pmtiles|json))$/;
/** path: decoded, lower case and without "." parts, as the account check reads it */
export const passOpens = (path: string): boolean => !path.includes("..") && (OPENS.has(path) || OPENS_ONE.test(path) || OPENS_FILES.test(path));

const COOKIE = new RegExp(`(?:^|;)\\s*${PASS_COOKIE}=([0-9a-f]{64})\\s*(?:;|$)`);
const cookieOf = (req: Request) => COOKIE.exec(req.headers.cookie ?? "")?.[1] ?? null;

export interface PlanePassDeps { db: DatabaseType; key?: () => string | undefined; now?: () => number; secure?: boolean }
export function createPlanePass({ db, key = () => process.env.PLANE_HANDOVER_KEY, now = Date.now, secure = process.env.NODE_ENV === "production" }: PlanePassDeps) {
  db.prepare("CREATE TABLE IF NOT EXISTS plane_handovers_used (jti TEXT PRIMARY KEY, used_at INTEGER NOT NULL)").run();
  db.prepare("CREATE TABLE IF NOT EXISTS plane_passes (token_hash TEXT PRIMARY KEY, key_mark TEXT NOT NULL, created_at INTEGER NOT NULL)").run();
  const find = db.prepare("SELECT created_at, key_mark FROM plane_passes WHERE token_hash = ?"), drop = db.prepare("DELETE FROM plane_passes WHERE token_hash = ?");
  /** changes with the key, so a new key or none ends every pass */
  const mark = (k: Buffer) => sha(Buffer.concat([Buffer.from("plane-pass:"), k])).slice(0, 32);
  const cookie = { httpOnly: true, secure, sameSite: "lax" as const, path: "/" };

  const good = (token: string | null): boolean => {
    const k = handoverKey(key()); if (!token || !k) return false;
    const row = find.get(sha(token)) as { created_at: number; key_mark: string } | undefined;
    return !!row && row.key_mark === mark(k) && now() - row.created_at < PASS_MS;
  };

  /** remembers a good pass beside the request; never answers it, never for a write or a sign-in address */
  function recognise(req: Request, _res: Response, next: NextFunction): void {
    if ((req.method === "GET" || req.method === "HEAD") && !req.path.toLowerCase().startsWith("/api/auth")) {
      try { if (good(cookieOf(req))) holders.add(req); } catch (e) { console.warn("[plane-pass] look-up failed:", (e as Error)?.message); }
    }
    next();
  }

  /** the note is used up and the pass made in one step: a second use fails on the primary key */
  const swap = db.transaction((jti: string, token: string, old: string | null, k: Buffer): boolean => {
    const t = now();
    db.prepare("DELETE FROM plane_handovers_used WHERE used_at < ?").run(t - USED_KEPT_MS);
    db.prepare("DELETE FROM plane_passes WHERE created_at < ?").run(t - PASS_MS);
    if (!db.prepare("INSERT OR IGNORE INTO plane_handovers_used (jti, used_at) VALUES (?, ?)").run(jti, t).changes) return false;
    if (old) drop.run(sha(old));
    db.prepare("INSERT INTO plane_passes (token_hash, key_mark, created_at) VALUES (?, ?, ?)").run(sha(token), mark(k), t);
    return true;
  });

  const tries = new Map<string, { n: number; at: number }>();
  const tooMany = (ip: string | undefined): boolean => {
    const id = hashIp(ip), t = now(), e = tries.get(id);
    if (!e || t - e.at > 60_000) { if (tries.size > 2_000) tries.clear(); tries.set(id, { n: 1, at: t }); return false; }
    return ++e.n > TRIES_PER_MIN;
  };
  /** a browser sends Origin with every POST: only this site's own pages may call these */
  const ownPage = (req: Request): boolean => { try { return new URL(String(req.headers.origin)).host === req.headers.host; } catch { return false; } };

  function register(app: Express): void {
    app.get("/planeapp/enter", (_req, res) => { res.set({ "Cache-Control": "no-store", "Referrer-Policy": "no-referrer", "X-Robots-Tag": "noindex" }).type("html").send(ENTER_PAGE); });
    app.post("/api/planeapp/handover", (req, res) => {
      res.set("Cache-Control", "no-store");
      const k = handoverKey(key()), old = cookieOf(req);
      if (!k) return res.status(503).json({ error: "off" });
      if (!ownPage(req) || !req.is("application/json")) return res.status(403).json({ error: "refused" });
      if (tooMany(req.ip)) return res.status(429).json({ error: "refused" });
      const h = readHandover((req.body as { h?: unknown } | undefined)?.h, k, now()), token = crypto.randomBytes(32).toString("hex");
      if (!h.ok) return res.status(401).json({ error: h.why, open: good(old) });
      if (!swap(h.jti, token, old, k)) return res.status(401).json({ error: "refused", open: good(old) });
      res.cookie(PASS_COOKIE, token, { ...cookie, maxAge: PASS_MS });
      return res.status(204).end();
    });
    app.post("/api/planeapp/leave", (req, res) => {
      res.set("Cache-Control", "no-store");
      if (!ownPage(req)) return res.status(403).json({ error: "refused" });
      const t = cookieOf(req); if (t) drop.run(sha(t));
      res.clearCookie(PASS_COOKIE, cookie);
      return res.status(204).end();
    });
  }
  return { recognise, register };
}

/** Takes the note out of the address, swaps it and goes on to the page. It loads nothing from anywhere. */
export const ENTER_PAGE = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex"><title>Plane Tracker</title>
<style>html,body{height:100%;margin:0;background:#050a13;color:#eef3fb;font:16px/1.5 system-ui,sans-serif}main{min-height:100%;display:grid;place-content:center;justify-items:center;gap:20px;padding:24px;text-align:center;box-sizing:border-box}p{margin:0;max-width:300px}button{border:0;border-radius:14px;padding:14px 22px;background:#4c9bff;color:#050a13;font:600 16px system-ui,sans-serif}[hidden]{display:none}</style></head>
<body><main><p id="t" role="status">Opening Plane Tracker</p><button id="b" hidden>Go back</button></main>
<script>
(function () {
  var m = /^#h=([A-Za-z0-9_.-]{1,2048})$/.exec(location.hash), go = function () { location.replace("/planeapp/"); };
  history.replaceState(null, "", location.pathname);
  if (!m) return go();
  fetch("/api/planeapp/handover", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ h: m[1] }), credentials: "same-origin" })
    .then(function (r) { return r.status === 401 ? r.json() : null; })
    .then(function (a) {
      if (!a || a.error !== "expired" || a.open) return go();
      document.getElementById("t").textContent = "That link timed out. Open Plane Tracker again from the Flight Department app.";
      var b = document.getElementById("b"); b.hidden = false; b.onclick = function () { history.back(); };
    }).catch(go);
})();
</script></body></html>`;
