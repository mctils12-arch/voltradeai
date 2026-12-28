// ACCOUNT PROFILE (owner, 2026-12-28: "and a user profile"). One person's own page:
// name, password, signed-in devices, saved map settings, deleting the account.
// API keys keep their own routes (apiKeyAccounts.ts).
//
// The database is passed in, never imported from auth.ts, whose load has side
// effects (see apiKeyAccounts.ts). Every route answers only about the account that
// is signed in; none takes an account id or e-mail from the request.
import type { Database as DatabaseType } from "better-sqlite3";
import type { Express, Request, Response, NextFunction } from "express";
import bcrypt from "bcryptjs";
import { countLimiter } from "./accountGuards";
import type { Account, AccountSessions } from "./accountSession";

export const NAME_MAX = 60;
export const PASSWORD_MIN = 8;   // new passwords only; an older, shorter one still signs in
export const PASSWORD_MAX = 72;  // bcrypt reads no further
export const MAP_SETTINGS_MAX_BYTES = 20_000;

/** The map's own settings on a device (client localStorage). Nothing else is accepted. */
export const MAP_SETTING_KEYS: ReadonlySet<string> = new Set([
  "vt-units", "vt-time-display", "vt-map-view", "vt-map-preset", "vt-map-globe", "vt-terrain-exag",
  "vt-panel-layout-v1", "vt-line-color-by", "vt-region-picker-v1", "vt-3d-city", "vt-plane-watchlist",
]);

/** A display name as stored: one line, trimmed; "" clears it; null = not usable. */
export function cleanName(v: unknown): string | null {
  if (typeof v !== "string") return null;
  const s = v.replace(/[\u0000-\u001f\u007f<>]/g, " ").replace(/\s+/g, " ").trim();
  return s.length <= NAME_MAX ? s : null;
}
export function passwordProblem(v: unknown): string | null {
  if (typeof v !== "string" || v.length < PASSWORD_MIN) return `Password must be at least ${PASSWORD_MIN} characters`;
  if (Buffer.byteLength(v) > PASSWORD_MAX) return `Password must be ${PASSWORD_MAX} characters or fewer`;
  return null;
}
export function cleanMapSettings(v: unknown): Record<string, string> | null {
  if (!v || typeof v !== "object" || Array.isArray(v)) return null;
  const out: Record<string, string> = {};
  for (const [k, s] of Object.entries(v)) {
    if (!MAP_SETTING_KEYS.has(k) || typeof s !== "string") return null;
    out[k] = s;
  }
  return JSON.stringify(out).length <= MAP_SETTINGS_MAX_BYTES ? out : null;
}

interface UserRow {
  id: number; email: string; role: string | null; password_hash: string; created_at: string;
  tier: string | null; stripe_subscription_id: string | null; subscription_status: string | null;
}
interface ProfileRow { name: string | null; map_settings: string | null; map_saved_at: number | null }

export function createAccountProfile(db: DatabaseType, sessions: AccountSessions, now: () => number = Date.now) {
  db.prepare(`CREATE TABLE IF NOT EXISTS user_profiles (
    user_id INTEGER PRIMARY KEY, name TEXT, map_settings TEXT, map_saved_at INTEGER, updated_at INTEGER NOT NULL)`).run();
  // sqlite never hands out a deleted id again (AUTOINCREMENT), so a new account can't meet an old row

  const user = (id: number) => db.prepare(
    "SELECT id, email, role, password_hash, created_at, tier, stripe_subscription_id, subscription_status FROM users WHERE id = ?").get(id) as UserRow | undefined;
  const profile = (id: number) => (db.prepare("SELECT name, map_settings, map_saved_at FROM user_profiles WHERE user_id = ?").get(id) as ProfileRow | undefined)
    ?? { name: null, map_settings: null, map_saved_at: null };
  const has = (table: string) => !!db.prepare("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?").get(table);
  const count = (sql: string, ...a: unknown[]) => (db.prepare(sql).get(...a) as { n: number }).n;

  function setName(id: number, name: string): void {
    db.prepare(`INSERT INTO user_profiles (user_id, name, updated_at) VALUES (?, ?, ?)
      ON CONFLICT(user_id) DO UPDATE SET name = excluded.name, updated_at = excluded.updated_at`).run(id, name || null, now());
  }

  function view(id: number) {
    const u = user(id);
    if (!u) return null;
    const p = profile(id), owner = u.role === "owner";
    return {
      email: u.email, name: p.name, joinedAt: u.created_at,
      plan: owner ? "owner" : (u.tier || "free"), subscriptionStatus: u.subscription_status,
      activeApiKeys: has("api_keys") ? count("SELECT COUNT(*) AS n FROM api_keys WHERE user_id = ? AND revoked_at IS NULL", id) : 0,
      keptDevices: count("SELECT COUNT(*) AS n FROM signed_in_devices WHERE user_id = ?", id),
      mapSavedAt: p.map_saved_at, canDelete: !owner,
    };
  }

  /** Sign-up: the name is optional, a new password has at least 8 characters. auth.ts makes the account. */
  function signUpGuard(req: Request, res: Response, next: NextFunction) {
    const body = (req.body ?? {}) as { email?: unknown; password?: unknown; name?: unknown };
    const bad = passwordProblem(body.password);
    if (bad) return res.status(400).json({ error: bad });
    const name = body.name === undefined ? "" : cleanName(body.name);
    if (name === null) return res.status(400).json({ error: `Name must be ${NAME_MAX} characters or fewer` });
    const email = typeof body.email === "string" ? body.email.toLowerCase() : "";
    const send = res.json.bind(res);
    res.json = (answer: unknown) => {
      if (name && res.statusCode === 200 && (answer as { ok?: unknown } | null)?.ok === true) {
        const u = db.prepare("SELECT id FROM users WHERE email = ?").get(email) as { id: number } | undefined;
        if (u) setName(u.id, name);
      }
      return send(answer);
    };
    next();
  }
  function resetGuard(req: Request, res: Response, next: NextFunction) {
    const bad = passwordProblem((req.body as { newPassword?: unknown } | undefined)?.newPassword);
    if (bad) return res.status(400).json({ error: bad });
    next();
  }

  async function passwordIs(id: number, given: unknown): Promise<boolean> {
    const u = user(id);
    return !!u && typeof given === "string" && given.length > 0 && bcrypt.compare(given, u.password_hash);
  }

  /** Everything stored under this account, in one step. */
  const erase = db.transaction((u: UserRow) => {
    if (has("api_keys")) db.prepare("DELETE FROM api_keys WHERE user_id = ?").run(u.id);
    if (has("watchlists")) db.prepare("DELETE FROM watchlists WHERE user_email = ?").run(u.email);
    db.prepare("DELETE FROM password_resets WHERE email = ?").run(u.email);
    db.prepare("DELETE FROM user_profiles WHERE user_id = ?").run(u.id);
    db.prepare("DELETE FROM signed_in_devices WHERE user_id = ?").run(u.id);
    db.prepare("DELETE FROM sessions WHERE user_id = ?").run(u.id);
    db.prepare("DELETE FROM users WHERE id = ?").run(u.id);
  });

  function register(app: Express) {
    const me = (req: Request) => sessions.accountOf(req);
    const signedIn = (handler: (req: Request, res: Response, who: Account) => unknown) => async (req: Request, res: Response) => {
      res.set("Cache-Control", "no-store");
      const who = me(req);
      if (!who) return res.status(401).json({ error: "Authentication required" });
      return handler(req, res, who);
    };
    // password checks are counted per account, so an open session can't be used to guess the password
    const guesses = countLimiter({ max: 10, windowMs: 15 * 60_000 }, (req) => { const w = me(req); return w ? `pw|${w.id}` : null; });

    app.get("/api/account/profile", signedIn((_req, res, who) => res.json(view(who.id))));

    app.patch("/api/account/profile", signedIn((req, res, who) => {
      const name = cleanName((req.body as { name?: unknown } | undefined)?.name);
      if (name === null) return res.status(400).json({ error: `Name must be ${NAME_MAX} characters or fewer` });
      setName(who.id, name);
      return res.json(view(who.id));
    }));

    app.post("/api/account/password", guesses, signedIn(async (req, res, who) => {
      const { currentPassword, newPassword } = (req.body ?? {}) as { currentPassword?: unknown; newPassword?: unknown };
      const bad = passwordProblem(newPassword);
      if (bad) return res.status(400).json({ error: bad });
      if (!(await passwordIs(who.id, currentPassword))) return res.status(400).json({ error: "Current password is not right" });
      const hash = await bcrypt.hash(newPassword as string, 10);
      db.prepare("UPDATE users SET password_hash = ? WHERE id = ?").run(hash, who.id);
      db.prepare("DELETE FROM password_resets WHERE email = ?").run(who.email);
      sessions.rekeyDevice(who.id, hash, req);
      return res.json({ ok: true, ended: sessions.endOthers(who.id, req) });
    }));

    app.post("/api/account/sign-out-others", signedIn((req, res, who) => res.json({ ok: true, ended: sessions.endOthers(who.id, req) })));

    app.get("/api/account/map-settings", signedIn((_req, res, who) => {
      const p = profile(who.id);
      return res.json({ settings: p.map_settings ? JSON.parse(p.map_settings) : null, savedAt: p.map_saved_at });
    }));
    app.put("/api/account/map-settings", signedIn((req, res, who) => {
      const settings = cleanMapSettings((req.body as { settings?: unknown } | undefined)?.settings);
      if (!settings) return res.status(400).json({ error: "These map settings can't be saved" });
      const t = now();
      db.prepare(`INSERT INTO user_profiles (user_id, map_settings, map_saved_at, updated_at) VALUES (?, ?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET map_settings = excluded.map_settings, map_saved_at = excluded.map_saved_at, updated_at = excluded.updated_at`)
        .run(who.id, JSON.stringify(settings), t, t);
      return res.json({ ok: true, savedAt: t });
    }));

    app.delete("/api/account", guesses, signedIn(async (req, res, who) => {
      const u = user(who.id);
      if (!u) return res.status(401).json({ error: "Authentication required" });
      if (u.role === "owner") return res.status(403).json({ error: "The site owner's account can't be deleted here" });
      if (u.stripe_subscription_id && !["canceled", "incomplete_expired"].includes(u.subscription_status ?? "")) {
        return res.status(409).json({ error: "Cancel your subscription first, then delete the account" });
      }
      if (!(await passwordIs(who.id, (req.body as { password?: unknown } | undefined)?.password))) {
        return res.status(400).json({ error: "Password is not right" });
      }
      erase(u);
      sessions.endAll(u.id, res);
      return res.json({ ok: true });
    }));
  }

  return { register, signUpGuard, resetGuard, view, setName };
}
