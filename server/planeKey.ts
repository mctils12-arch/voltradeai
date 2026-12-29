// PLANE KEY (owner, 2026-12-29: "Could u just assign it an api"). The Plane Tracker
// app on the owner's phone has no sign-in screen, so once everything needs an account
// (accountGate.ts) it would show no planes. The owner makes it a key here, signed in.
//
// The key opens READING of what the app draws and nothing else: the plane feeds and
// the map files under them (PLANE_API, PLANE_FILES). It is not a session: the server
// treats its requests as a visitor's, so the saved planes, the owner's filed routes,
// the bot and the account stay shut. The raw key is shown once and only its hash is
// kept. One key at a time: a new one turns the old one off.
import crypto from "crypto";
import type { Database as DatabaseType } from "better-sqlite3";
import type { Express, NextFunction, Request, Response } from "express";

export const PLANE_KEY_HEADER = "x-api-key";
/** 43 characters after the prefix: 32 random bytes */
const SHAPE = /^vtp_[A-Za-z0-9_-]{43}$/;
/** An open plane asks about every 2 s, the map every few: far below this. The map
 *  files count too, and a fast pan reads a few dozen pieces. */
export const PLANE_KEY_LIMITS = { perMinute: 600, perDay: 60_000 } as const;

/** exact addresses under /api */
export const PLANE_API: ReadonlySet<string> = new Set([
  "/api/data/aircraft", "/api/data/aircraft/global", "/api/data/aircraft/find", "/api/data/aircraft/tracked",
  "/api/data/aircraft/key", "/api/data/boundaries_admin1",
]);
/** addresses about one plane: its live row, track, whole day, flights and filed route */
const ONE_PLANE = /^\/api\/data\/aircraft\/(live|track|daytrace|trips|plan)\/[a-z0-9~]{1,12}$/;
/** the map under the planes: place names, water names, roads, time zones */
export const PLANE_FILES: ReadonlySet<string> = new Set([
  "/tiles/places.pmtiles", "/tiles/places_water.json", "/tiles/roads_us.pmtiles", "/tz/timezone_lines.json",
]);

/** May a plane key be used for this request at all? Reading, and only the lists above, in the
 *  one spelling the app uses: the address is matched as it was sent, never decoded or joined. */
export function planeKeyOpens(method: string, rawPath: string): boolean {
  if (method !== "GET" && method !== "HEAD") return false;
  return PLANE_API.has(rawPath) || PLANE_FILES.has(rawPath) || ONE_PLANE.test(rawPath);
}

export type PlaneKeyVerdict = "none" | "ok" | "refused" | "busy";
export interface PlaneKeyRow { createdAt: number; lastUsedAt: number | null }
const hashOf = (raw: string) => crypto.createHash("sha256").update(raw).digest("hex");

export function createPlaneKeys(db: DatabaseType, now: () => number = Date.now) {
  db.prepare(`CREATE TABLE IF NOT EXISTS plane_app_keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, key_hash TEXT NOT NULL UNIQUE,
    created_at INTEGER NOT NULL, last_used_at INTEGER, revoked_at INTEGER)`).run();
  // the account is asked for each time: the feeds are licensed for the owner alone, so a key
  // whose account is gone, or is not the owner's, opens nothing
  const find = () => db.prepare("SELECT k.id, k.last_used_at FROM plane_app_keys k JOIN users u ON u.id = k.user_id WHERE k.key_hash = ? AND k.revoked_at IS NULL AND u.role = 'owner'");
  const used = new Map<number, { minute: number; m: number; day: number; d: number }>();
  const accepted = new WeakSet<object>();

  const within = (id: number, t: number): boolean => {
    const minute = Math.floor(t / 60_000), day = Math.floor(t / 86_400_000), u = used.get(id) ?? { minute, m: 0, day, d: 0 };
    if (u.minute !== minute) { u.minute = minute; u.m = 0; }
    if (u.day !== day) { u.day = day; u.d = 0; }
    used.set(id, u);
    if (u.m >= PLANE_KEY_LIMITS.perMinute || u.d >= PLANE_KEY_LIMITS.perDay) return false;
    u.m++; u.d++;
    return true;
  };

  return {
    /** the one key of this account; what was there before stops working */
    issue(userId: number): string {
      const raw = `vtp_${crypto.randomBytes(32).toString("base64url")}`;
      db.transaction(() => {
        db.prepare("UPDATE plane_app_keys SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL").run(now(), userId);
        db.prepare("INSERT INTO plane_app_keys (user_id, key_hash, created_at) VALUES (?, ?, ?)").run(userId, hashOf(raw), now());
      })();
      return raw;
    },
    active(userId: number): PlaneKeyRow | null {
      const r = db.prepare("SELECT created_at, last_used_at FROM plane_app_keys WHERE user_id = ? AND revoked_at IS NULL").get(userId) as { created_at: number; last_used_at: number | null } | undefined;
      return r ? { createdAt: r.created_at, lastUsedAt: r.last_used_at } : null;
    },
    turnOff(userId: number): boolean {
      return db.prepare("UPDATE plane_app_keys SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL").run(now(), userId).changes > 0;
    },
    /** none: no plane key on this request, or an address it doesn't open. Only the header
     *  counts, never the address, where a key would end up in logs. */
    check(req: Request): PlaneKeyVerdict {
      const raw = req.headers[PLANE_KEY_HEADER];
      if (typeof raw !== "string" || !raw.startsWith("vtp_") || !planeKeyOpens(req.method, req.path)) return "none";
      const row = SHAPE.test(raw) ? (find().get(hashOf(raw)) as { id: number; last_used_at: number | null } | undefined) : undefined;
      if (!row) return "refused";
      const t = now();
      if (!within(row.id, t)) return "busy";
      if (t - (row.last_used_at ?? 0) > 60_000) db.prepare("UPDATE plane_app_keys SET last_used_at = ? WHERE id = ?").run(t, row.id);
      accepted.add(req);
      return "ok";
    },
    accepted: (req: object): boolean => accepted.has(req),
  };
}
export type PlaneKeys = ReturnType<typeof createPlaneKeys>;

type Guard = (req: Request, res: Response, next: NextFunction) => unknown;
/** The owner's own three requests, and the app's question whether its key works. */
export function registerPlaneKeyRoutes(app: Express, keys: PlaneKeys, requireOwner: Guard, ownerId: (req: Request) => number | null): void {
  const mine = (run: (id: number, res: Response) => unknown) => (req: Request, res: Response) => {
    res.set("Cache-Control", "no-store");
    const id = ownerId(req);
    return id === null ? res.status(401).json({ error: "Not authenticated" }) : run(id, res);
  };
  const state = (id: number) => ({ key: keys.active(id) });
  app.get("/api/account/plane-key", requireOwner, mine((id, res) => res.json(state(id))));
  app.post("/api/account/plane-key", requireOwner, mine((id, res) => { const raw = keys.issue(id); return res.json({ ...state(id), raw }); }));
  app.delete("/api/account/plane-key", requireOwner, mine((id, res) => { keys.turnOff(id); return res.json(state(id)); }));
  app.get("/api/data/aircraft/key", (req, res) => { res.set("Cache-Control", "no-store"); res.json({ key: keys.accepted(req) ? "ok" : "none" }); });
}
