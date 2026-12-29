// Accounts end to end on a throwaway database: sign up, kept sign-in, profile, password,
// map settings, deletion. auth.ts itself can't be imported in a test (it opens the real
// database), so a stand-in with the same tables and answers plays its part here.
// Run: npx tsx --test server/accountProfile.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import type { AddressInfo } from "node:net";
import Database from "better-sqlite3";
import bcrypt from "bcryptjs";
import express from "express";
import cookieParser from "cookie-parser";
import { createAccountSessions, DEVICE_MS, SESSION_MS } from "./accountSession";
import { createAccountProfile, cleanMapSettings, cleanName, MAP_SETTINGS_MAX_BYTES, passwordProblem } from "./accountProfile";
import { createApiKeyStore } from "./apiKeyAccounts";
import { accountGate } from "./accountGate";

async function site() {
  const db = new Database(":memory:");
  db.exec(`CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, role TEXT DEFAULT 'user',
      created_at TEXT NOT NULL, tier TEXT DEFAULT 'free', stripe_customer_id TEXT, stripe_subscription_id TEXT, subscription_status TEXT, subscription_period_end INTEGER);
    CREATE TABLE sessions (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created_at INTEGER NOT NULL);
    CREATE TABLE password_resets (email TEXT, token TEXT, expires TEXT);
    CREATE TABLE watchlists (user_email TEXT, ticker TEXT, added_at TEXT, PRIMARY KEY (user_email, ticker));`);
  const clock = { t: Date.now() };
  const now = () => clock.t;
  const keys = createApiKeyStore(db);
  const accounts = createAccountSessions(db, now), profiles = createAccountProfile(db, accounts, now);
  const app = express();
  app.use(express.json(), cookieParser(), accounts.reopen);
  app.use("/api/auth/login", accounts.keepOnSignIn);
  app.use("/api/auth/logout", accounts.forgetOnSignOut);
  app.use("/api/auth/register", profiles.signUpGuard);
  app.use("/api/auth/reset-confirm", profiles.resetGuard);
  app.post("/api/auth/register", (req, res) => {
    db.prepare("INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)").run(req.body.email.toLowerCase(), bcrypt.hashSync(req.body.password, 4), new Date(now()).toISOString());
    res.json({ ok: true });
  });
  app.post("/api/auth/login", (req, res) => {
    const u = db.prepare("SELECT * FROM users WHERE email = ?").get(req.body.email.toLowerCase()) as { id: number; password_hash: string } | undefined;
    if (!u || !bcrypt.compareSync(req.body.password, u.password_hash)) return void res.status(401).json({ error: "Invalid credentials" });
    const token = crypto.randomBytes(8).toString("hex");
    db.prepare("INSERT INTO sessions VALUES (?, ?, ?)").run(token, u.id, now());
    res.cookie("session", token).json({ ok: true });
  });
  app.post("/api/auth/logout", (req, res) => { db.prepare("DELETE FROM sessions WHERE token = ?").run(req.cookies.session ?? ""); res.clearCookie("session").json({ ok: true }); });
  app.use(accountGate({ signedIn: (r) => accounts.accountOf(r) !== null, operator: () => false, version: "1" }));
  profiles.register(app);
  app.get("/api/data/x", (_q, r) => void r.json({ x: 1 }));
  const srv = app.listen(0, "127.0.0.1");
  await new Promise((r) => srv.once("listening", r));
  const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
  /** a browser: keeps its cookies */
  const browser = () => {
    const jar = new Map<string, string>();
    const send = async (method: string, p: string, body?: unknown) => {
      const r = await fetch(base + p, { method, headers: { "content-type": "application/json", cookie: [...jar].map(([k, v]) => `${k}=${v}`).join("; ") }, body: body === undefined ? undefined : JSON.stringify(body) });
      for (const c of r.headers.getSetCookie()) {
        const [k, v] = c.split(";")[0].split("=");
        if (!v || /expires=Thu, 01 Jan 1970/i.test(c)) jar.delete(k); else jar.set(k, v);
      }
      return { status: r.status, body: await r.json() as Record<string, unknown> };
    };
    return { jar, send };
  };
  const rows = (t: string) => (db.prepare(`SELECT COUNT(*) AS n FROM ${t}`).get() as { n: number }).n;
  return { db, clock, keys, browser, rows, close: () => { srv.closeAllConnections(); srv.close(); db.close(); } };
}
const ADA = { email: "Ada@Example.com", password: "correct horse", name: "  Ada\n Lovelace " };

test("sign up with a name, sign in, see the profile; signed out sees nothing", async () => {
  const s = await site(), b = s.browser();
  assert.equal((await b.send("GET", "/api/data/x")).status, 401);
  assert.equal((await b.send("GET", "/api/account/profile")).status, 401);
  assert.equal((await b.send("POST", "/api/auth/register", ADA)).status, 200);
  assert.equal((await b.send("POST", "/api/auth/login", ADA)).status, 200);
  assert.equal((await b.send("GET", "/api/data/x")).status, 200);
  const p = (await b.send("GET", "/api/account/profile")).body;
  assert.equal(p.email, "ada@example.com");
  assert.equal(p.name, "Ada Lovelace");
  assert.equal(p.plan, "free");
  assert.ok(!JSON.stringify(p).includes("hash"));
  assert.equal((await b.send("PATCH", "/api/account/profile", { name: "Countess" })).body.name, "Countess");
  assert.equal((await b.send("PATCH", "/api/account/profile", { name: "x".repeat(61) })).status, 400);
  assert.equal((await b.send("PATCH", "/api/account/profile", { name: "" })).body.name, null);
  s.close();
});

test("sign-up refuses a short password and an over-long name, and makes no account", async () => {
  const s = await site(), b = s.browser();
  assert.equal((await b.send("POST", "/api/auth/register", { ...ADA, password: "1234567" })).status, 400);
  assert.equal((await b.send("POST", "/api/auth/register", { ...ADA, name: "x".repeat(61) })).status, 400);
  assert.equal((await b.send("POST", "/api/auth/register", { email: ADA.email })).status, 400);
  assert.equal((await b.send("POST", "/api/auth/reset-confirm", { token: "t", newPassword: "short" })).status, 400);
  assert.equal(s.rows("users"), 0);
  s.close();
});

test("a kept device stays signed in past the day, for 30 days; an unkept one does not", async () => {
  const s = await site(), kept = s.browser(), plain = s.browser();
  await kept.send("POST", "/api/auth/register", ADA);
  await kept.send("POST", "/api/auth/login", { ...ADA, keep: true });
  await plain.send("POST", "/api/auth/login", ADA);
  s.clock.t += SESSION_MS + 1;
  assert.equal((await plain.send("GET", "/api/data/x")).status, 401);
  const before = s.rows("sessions");
  const page = await Promise.all([1, 2, 3, 4].map(() => kept.send("GET", "/api/data/x")));
  assert.deepEqual(page.map((r) => r.status), [200, 200, 200, 200]);
  assert.equal(s.rows("sessions"), before + 1, "one page load opens one session");
  s.clock.t += DEVICE_MS;
  assert.equal((await kept.send("GET", "/api/data/x")).status, 401);
  assert.equal(s.rows("signed_in_devices"), 0);
  s.close();
});

test("a wrong password or a failed sign-in never earns a kept device, and only a hash is stored", async () => {
  const s = await site(), b = s.browser();
  await b.send("POST", "/api/auth/register", ADA);
  assert.equal((await b.send("POST", "/api/auth/login", { ...ADA, password: "nope nope", keep: true })).status, 401);
  assert.equal(b.jar.has("vt_device"), false);
  await b.send("POST", "/api/auth/login", { ...ADA, keep: true });
  const stored = s.db.prepare("SELECT token_hash FROM signed_in_devices").get() as { token_hash: string };
  assert.notEqual(stored.token_hash, b.jar.get("vt_device"));
  await b.send("POST", "/api/auth/logout");
  assert.equal(s.rows("signed_in_devices"), 0);
  assert.equal((await b.send("GET", "/api/data/x")).status, 401);
  s.close();
});

test("changing the password ends every other sign-in and keeps this one", async () => {
  const s = await site(), here = s.browser(), there = s.browser();
  await here.send("POST", "/api/auth/register", ADA);
  await here.send("POST", "/api/auth/login", { ...ADA, keep: true });
  await there.send("POST", "/api/auth/login", { ...ADA, keep: true });
  assert.equal((await here.send("POST", "/api/account/password", { currentPassword: "wrong one", newPassword: "battery staple" })).status, 400);
  assert.equal((await here.send("POST", "/api/account/password", { currentPassword: ADA.password, newPassword: "short" })).status, 400);
  assert.equal((await here.send("POST", "/api/account/password", { currentPassword: ADA.password, newPassword: "battery staple" })).status, 200);
  assert.equal((await there.send("GET", "/api/data/x")).status, 401);
  assert.equal((await here.send("GET", "/api/data/x")).status, 200);
  s.clock.t += SESSION_MS + 1;
  assert.equal((await here.send("GET", "/api/data/x")).status, 200, "this device is still kept");
  assert.equal((await there.send("POST", "/api/auth/login", ADA)).status, 401);
  s.close();
});

test("a password changed by any other route (the reset e-mail) ends kept devices", async () => {
  const s = await site(), b = s.browser();
  await b.send("POST", "/api/auth/register", ADA);
  await b.send("POST", "/api/auth/login", { ...ADA, keep: true });
  s.db.prepare("UPDATE users SET password_hash = ?").run(bcrypt.hashSync("another one", 4));
  s.db.prepare("DELETE FROM sessions").run();
  assert.equal((await b.send("GET", "/api/data/x")).status, 401);
  s.close();
});

test("signing out the other devices leaves this one", async () => {
  const s = await site(), here = s.browser(), there = s.browser();
  await here.send("POST", "/api/auth/register", ADA);
  await here.send("POST", "/api/auth/login", ADA);
  await there.send("POST", "/api/auth/login", { ...ADA, keep: true });
  assert.equal((await here.send("POST", "/api/account/sign-out-others")).body.ended, 2);
  assert.equal((await there.send("GET", "/api/data/x")).status, 401);
  assert.equal((await here.send("GET", "/api/data/x")).status, 200);
  s.close();
});

test("map settings are saved per account, and nothing but map settings is accepted", async () => {
  const s = await site(), a = s.browser(), b = s.browser();
  await a.send("POST", "/api/auth/register", ADA);
  await a.send("POST", "/api/auth/login", ADA);
  await b.send("POST", "/api/auth/register", { email: "b@example.com", password: "12345678" });
  await b.send("POST", "/api/auth/login", { email: "b@example.com", password: "12345678" });
  assert.equal((await a.send("PUT", "/api/account/map-settings", { settings: { "vt-units": "metric" } })).status, 200);
  assert.deepEqual((await a.send("GET", "/api/account/map-settings")).body.settings, { "vt-units": "metric" });
  assert.equal((await b.send("GET", "/api/account/map-settings")).body.settings, null);
  assert.equal(cleanMapSettings({ session: "x" }), null);
  assert.equal(cleanMapSettings({ "vt-units": 3 }), null);
  assert.equal(cleanMapSettings([]), null);
  assert.equal(cleanMapSettings({ "vt-units": "x".repeat(MAP_SETTINGS_MAX_BYTES) }), null);
  assert.equal((await a.send("PUT", "/api/account/map-settings", { settings: { other: "x" } })).status, 400);
  s.close();
});

test("deleting an account needs the password and leaves nothing of it behind, and nobody else's is touched", async () => {
  const s = await site(), a = s.browser(), b = s.browser();
  for (const [w, email] of [[a, "a@example.com"], [b, "b@example.com"]] as const) {
    await w.send("POST", "/api/auth/register", { email, password: "12345678", name: "N" });
    await w.send("POST", "/api/auth/login", { email, password: "12345678", keep: true });
    const id = (s.db.prepare("SELECT id FROM users WHERE email = ?").get(email) as { id: number }).id;
    s.keys.createApiKey(id, "k");
    s.db.prepare("INSERT INTO watchlists VALUES (?, 'SPY', '')").run(email);
    s.db.prepare("INSERT INTO password_resets VALUES (?, 't', '')").run(email);
  }
  assert.equal((await a.send("DELETE", "/api/account", { password: "wrong wrong" })).status, 400);
  assert.equal(s.rows("users"), 2);
  assert.equal((await a.send("DELETE", "/api/account", { password: "12345678" })).status, 200);
  for (const t of ["users", "sessions", "signed_in_devices", "user_profiles", "api_keys", "watchlists", "password_resets"]) assert.equal(s.rows(t), 1, t);
  assert.equal((await a.send("GET", "/api/data/x")).status, 401);
  assert.equal((await b.send("GET", "/api/data/x")).status, 200);
  s.close();
});

test("the owner's account and one with a running subscription can't be deleted here", async () => {
  const s = await site(), b = s.browser();
  await b.send("POST", "/api/auth/register", ADA);
  await b.send("POST", "/api/auth/login", ADA);
  s.db.prepare("UPDATE users SET stripe_subscription_id = 'sub', subscription_status = 'active'").run();
  assert.equal((await b.send("DELETE", "/api/account", { password: ADA.password })).status, 409);
  s.db.prepare("UPDATE users SET stripe_subscription_id = NULL, role = 'owner'").run();
  assert.equal((await b.send("DELETE", "/api/account", { password: ADA.password })).status, 403);
  assert.equal((await b.send("GET", "/api/account/profile")).body.canDelete, false);
  s.close();
});

test("an open session can't be used to guess the password", async () => {
  const s = await site(), b = s.browser();
  await b.send("POST", "/api/auth/register", ADA);
  await b.send("POST", "/api/auth/login", ADA);
  const answers: number[] = [];
  for (let i = 0; i < 12; i++) answers.push((await b.send("DELETE", "/api/account", { password: `guess ${i}` })).status);
  assert.deepEqual(answers.slice(-2), [429, 429]);
  s.close();
});

test("names and passwords", () => {
  assert.equal(cleanName(" <b>Jo</b> "), "b Jo /b");
  assert.equal(cleanName(4), null);
  assert.equal(passwordProblem("12345678"), null);
  assert.match(passwordProblem("é".repeat(40)) ?? "", /72/);
  assert.match(passwordProblem(undefined) ?? "", /8/);
});
