// ACCOUNT SESSIONS (2026-12-28): who is signed in, and "keep me signed in".
//
// auth.ts (frozen) gives every sign-in a 24-hour session. That was fine while the
// map was open to all; now that everything needs an account it would mean typing a
// password every day. So a visitor who ticks "Keep me signed in" also gets a
// long-lived device cookie, and when the day's session has run out this module
// opens a new one from it. auth.ts and its session table are used as they are.
//
//   - only a hash of the device cookie is stored, so the table is useless if read;
//   - each one is tied to the account's current password: changing or resetting the
//     password, by any route, ends every device at once;
//   - signing out removes the device it was pressed on.
import crypto from "crypto";
import type { Database as DatabaseType } from "better-sqlite3";
import type { Request, Response, NextFunction } from "express";

export const SESSION_COOKIE = "session";
export const DEVICE_COOKIE = "vt_device";
export const SESSION_MS = 24 * 3600_000;       // auth.ts's own limit
export const DEVICE_MS = 30 * 24 * 3600_000;
const REOPEN_SHARE_MS = 60_000;

export interface Account { id: number; email: string; role: string }
type Jar = Record<string, string | undefined>;

const sha = (s: string) => crypto.createHash("sha256").update(s).digest("hex");
/** Changes whenever the stored password does. */
export const passwordMark = (passwordHash: string) => sha(`mark:${passwordHash}`).slice(0, 32);

function jar(req: Request): Jar {
  const holder = req as Request & { cookies?: Jar };
  return (holder.cookies ??= {});
}
const cookieOptions = (maxAge: number) => ({
  httpOnly: true, secure: process.env.NODE_ENV === "production", sameSite: "lax" as const, maxAge,
});

export function createAccountSessions(db: DatabaseType, now: () => number = Date.now) {
  db.prepare(`CREATE TABLE IF NOT EXISTS signed_in_devices (
    token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL, password_mark TEXT NOT NULL,
    created_at INTEGER NOT NULL, last_used_at INTEGER NOT NULL)`).run();

  const bySession = db.prepare(
    "SELECT u.id, u.email, u.role FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token = ? AND s.created_at > ?");
  const byDevice = db.prepare(
    "SELECT d.created_at, d.password_mark, u.id, u.email, u.role, u.password_hash FROM signed_in_devices d JOIN users u ON u.id = d.user_id WHERE d.token_hash = ?");
  // one page load sends many requests at once: they share the session opened for the first
  const reopened = new Map<string, { token: string; at: number }>();

  /** The signed-in account, or null. Read per request; never cached, so signing out is immediate. */
  function accountOf(req: Request): Account | null {
    const token = jar(req)[SESSION_COOKIE];
    if (typeof token !== "string" || !token) return null;
    return (bySession.get(token, now() - SESSION_MS) as Account | undefined) ?? null;
  }

  /** Opens a new day's session for a kept device whose session has run out. */
  function reopen(req: Request, res: Response, next: NextFunction) {
    const device = jar(req)[DEVICE_COOKIE];
    if (typeof device !== "string" || !device || accountOf(req)) return next();
    const t = now(), hash = sha(device);
    const row = byDevice.get(hash) as (Account & { created_at: number; password_mark: string; password_hash: string }) | undefined;
    if (!row || t - row.created_at > DEVICE_MS || row.password_mark !== passwordMark(row.password_hash)) {
      if (row) db.prepare("DELETE FROM signed_in_devices WHERE token_hash = ?").run(hash);
      res.clearCookie(DEVICE_COOKIE);
      return next();
    }
    let open = reopened.get(hash);
    if (!open || t - open.at > REOPEN_SHARE_MS || !bySession.get(open.token, t - SESSION_MS)) {
      open = { token: crypto.randomBytes(32).toString("hex"), at: t };
      db.prepare("INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)").run(open.token, row.id, t);
      db.prepare("UPDATE signed_in_devices SET last_used_at = ? WHERE token_hash = ?").run(t, hash);
      if (reopened.size > 5_000) reopened.clear();
      reopened.set(hash, open);
    }
    jar(req)[SESSION_COOKIE] = open.token;
    res.cookie(SESSION_COOKIE, open.token, cookieOptions(SESSION_MS));
    next();
  }

  /** After a successful sign-in that asked to be kept: give this device its cookie. */
  function keepOnSignIn(req: Request, res: Response, next: NextFunction) {
    const body = (req.body ?? {}) as { email?: unknown; keep?: unknown };
    if (body.keep !== true || typeof body.email !== "string") return next();
    const email = body.email.toLowerCase();
    const send = res.json.bind(res);
    res.json = (answer: unknown) => {
      if (res.statusCode === 200 && (answer as { ok?: unknown } | null)?.ok === true) keep(email, res);
      return send(answer);
    };
    next();
  }
  function keep(email: string, res: Response): void {
    const u = db.prepare("SELECT id, password_hash FROM users WHERE email = ?").get(email) as { id: number; password_hash: string } | undefined;
    if (!u) return;
    const t = now(), device = crypto.randomBytes(32).toString("hex");
    db.prepare("DELETE FROM signed_in_devices WHERE created_at < ?").run(t - DEVICE_MS);
    db.prepare("INSERT INTO signed_in_devices (token_hash, user_id, password_mark, created_at, last_used_at) VALUES (?, ?, ?, ?, ?)")
      .run(sha(device), u.id, passwordMark(u.password_hash), t, t);
    res.cookie(DEVICE_COOKIE, device, cookieOptions(DEVICE_MS));
  }

  /** Signing out also forgets the device it was pressed on. */
  function forgetOnSignOut(req: Request, res: Response, next: NextFunction) {
    const device = jar(req)[DEVICE_COOKIE];
    if (typeof device === "string" && device) {
      db.prepare("DELETE FROM signed_in_devices WHERE token_hash = ?").run(sha(device));
      reopened.delete(sha(device));
      res.clearCookie(DEVICE_COOKIE);
    }
    next();
  }

  /** Ends every sign-in of an account except the one that asked. Returns how many ended. */
  function endOthers(userId: number, req: Request): number {
    const token = jar(req)[SESSION_COOKIE] ?? "", device = jar(req)[DEVICE_COOKIE];
    const s = db.prepare("DELETE FROM sessions WHERE user_id = ? AND token <> ?").run(userId, token).changes;
    const d = db.prepare("DELETE FROM signed_in_devices WHERE user_id = ? AND token_hash <> ?").run(userId, device ? sha(device) : "").changes;
    return s + d;
  }
  /** Re-ties this device to a password that was just changed from it. */
  function rekeyDevice(userId: number, passwordHash: string, req: Request): void {
    const device = jar(req)[DEVICE_COOKIE];
    if (device) db.prepare("UPDATE signed_in_devices SET password_mark = ? WHERE user_id = ? AND token_hash = ?").run(passwordMark(passwordHash), userId, sha(device));
  }
  function endAll(userId: number, res: Response): void {
    db.prepare("DELETE FROM sessions WHERE user_id = ?").run(userId);
    db.prepare("DELETE FROM signed_in_devices WHERE user_id = ?").run(userId);
    res.clearCookie(SESSION_COOKIE);
    res.clearCookie(DEVICE_COOKIE);
  }

  return { accountOf, reopen, keepOnSignIn, forgetOnSignOut, endOthers, rekeyDevice, endAll };
}
export type AccountSessions = ReturnType<typeof createAccountSessions>;
