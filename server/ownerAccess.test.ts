// The signed-in owner is not limited; nobody else gains anything (ownerAccess.ts).
// Real auth.ts, a real session table and the real limiters in index.ts's order.
import { test, before, after, beforeEach } from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { AddressInfo } from "node:net";
import type { Server } from "node:http";
import { fileURLToPath } from "node:url";
import express from "express";
import { ownerAccess } from "./ownerAccess";
import { antiScraping, _resetAntiScraping } from "./antiScraping";
import { globalRateLimit, _resetRateLimit } from "./rateLimit";

const here = path.dirname(fileURLToPath(import.meta.url));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "vt-owner-access-"));
const OWNER = "owner@corp.example";
process.env.DB_PATH = path.join(tmp, "auth.db");
process.env.OWNER_EMAIL = OWNER;
process.env.OWNER_DEFAULT_PASSWORD = "synthetic-password-for-tests";

type Db = { prepare(sql: string): { run(...a: unknown[]): { lastInsertRowid: number | bigint }; get(...a: unknown[]): unknown } };
let db: Db, server: Server, base = "";
const DAY = 24 * 3600 * 1000;

function signIn(email: string, age = 0): string {
  let u = db.prepare("SELECT id FROM users WHERE email = ?").get(email) as { id: number } | undefined;
  // role "owner" on purpose: the account decides, not the role column
  if (!u) u = { id: Number(db.prepare("INSERT INTO users (email, password_hash, role, created_at) VALUES (?, 'x', 'owner', ?)").run(email, new Date().toISOString()).lastInsertRowid) };
  const token = crypto.randomBytes(32).toString("hex");
  db.prepare("INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)").run(token, u.id, Date.now() - age);
  return `session=${token}`;
}

/** 400 different data addresses in a burst: a sweep, far over both limits. */
async function sweep(headers: Record<string, string> = {}, prefix = "/api/data/thing/"): Promise<number[]> {
  const seen = new Set<number>();
  for (let i = 0; i < 400; i += 20) {
    const some = await Promise.all(Array.from({ length: 20 }, (_, k) => fetch(`${base}${prefix}${i + k}`, { headers: { "user-agent": "Mozilla/5.0 Chrome/142.0.0.0", ...headers } })));
    for (const r of some) { seen.add(r.status); await r.arrayBuffer(); }
  }
  return [...seen].sort();
}

before(async () => {
  const real = globalThis.setInterval; // auth.ts starts an hourly clean-up on import; let this file end
  globalThis.setInterval = ((...a: Parameters<typeof setInterval>) => { const t = real(...a); t.unref(); return t; }) as typeof setInterval;
  const auth = await import("./auth");
  globalThis.setInterval = real;
  db = auth.db as unknown as Db;
  const app = express();
  app.use(ownerAccess(auth.requireOwner));
  app.use(globalRateLimit(Date.now, { api: { windowMs: 60_000, max: 300 }, auth: { windowMs: 60_000, max: 30 }, default: { windowMs: 60_000, max: 300 } }));
  app.use(antiScraping());
  app.use((_q, r) => { r.json({ ok: true }); });
  server = app.listen(0, "127.0.0.1");
  await new Promise<void>((resolve) => server.once("listening", () => resolve()));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
after(async () => {
  await new Promise<void>((resolve) => server.close(() => resolve()));
  fs.rmSync(tmp, { recursive: true, force: true });
});
beforeEach(() => { _resetAntiScraping(); _resetRateLimit(); });

test("the signed-in owner is never limited", async () => {
  assert.deepEqual(await sweep({ cookie: `theme=dark; ${signIn(OWNER)}` }), [200]);
});

test("the owner gets through from an address that is already blocked, and does not unblock it for others", async () => {
  assert.ok((await sweep()).includes(403));
  assert.deepEqual(await sweep({ cookie: signIn(OWNER) }), [200]);
  assert.notEqual((await fetch(`${base}/api/data/thing/1`)).status, 200);
});

test("a signed-out visitor and a normal account are limited as before", async () => {
  assert.ok((await sweep()).includes(403), "signed out");
  _resetAntiScraping(); _resetRateLimit();
  assert.ok((await sweep({ cookie: signIn("someone@else.example") })).includes(403), "normal account");
});

test("nothing a visitor can write makes them the owner", async () => {
  const fakes: Record<string, string>[] = [
    { cookie: `session=${crypto.randomBytes(32).toString("hex")}` },
    { cookie: `session=${OWNER}` },
    { cookie: "session=' OR 1=1 --" },
    { cookie: "isOwner=true; role=owner" },
    { "x-owner": "1", "x-user-email": OWNER, "x-forwarded-for": "127.0.0.1", authorization: `Bearer ${OWNER}` },
    { cookie: signIn(OWNER, DAY + 60_000) }, // a real one, a minute too old
  ];
  for (const f of fakes) {
    _resetAntiScraping(); _resetRateLimit();
    assert.ok((await sweep(f)).includes(403), JSON.stringify(f).slice(0, 60));
  }
});

test("signing out brings the limits back", async () => {
  const cookie = signIn(OWNER);
  assert.deepEqual(await sweep({ cookie }), [200]);
  db.prepare("DELETE FROM sessions WHERE token = ?").run(cookie.slice("session=".length));
  assert.ok((await sweep({ cookie })).includes(403));
});

test("sign-in keeps its own limit, for the owner too, however the address is written", async () => {
  assert.deepEqual(await sweep({ cookie: signIn(OWNER) }, "/api/auth/login?try="), [200, 429]);
  assert.ok((await sweep({ cookie: signIn(OWNER) }, "/API/AUTH/login?try=")).includes(429));
});

test("a failing look-up leaves the limits on and the request alive", () => {
  const said: unknown[] = [], warn = console.warn;
  console.warn = (...a) => { said.push(a); };
  let went = 0;
  try { ownerAccess(() => { throw new Error("database is locked"); })({ path: "/api/x", headers: { cookie: signIn(OWNER) } } as never, {} as never, () => { went++; }); }
  finally { console.warn = warn; }
  assert.equal(went, 1);
  assert.equal(said.length, 1);
});

test("index.ts asks auth.ts's requireOwner, before both limiters", () => {
  const src = fs.readFileSync(path.join(here, "index.ts"), "utf8");
  const at = src.indexOf("app.use(ownerAccess(requireOwner))");
  assert.ok(at > 0 && at < src.indexOf("app.use(globalRateLimit())") && at < src.indexOf("app.use(antiScraping())"));
  assert.match(src, /import \{ requireOwner \} from "\.\/auth";/);
});
