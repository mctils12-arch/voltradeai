// Billing's signed-in routes work in the order server/index.ts really mounts
// them (REPAIR 2026-12-06).
//
// index.ts registers billing BEFORE express.json() and before registerRoutes(),
// which is where cookieParser() is mounted. That order is required: the Stripe
// webhook verifies a signature over the raw request body, so no JSON parser may
// run ahead of it. But the same call also registers checkout, portal, status
// and the owner's tier override, and Express runs handlers in registration
// order. Those four ran with no `req.cookies` and no parsed `req.body`: every
// signed-in user got 401, and `{ plan: "annual" }` was never read.
//
// The fix (billing.ts): the four signed-in routes carry their own cookie and
// JSON parsers. The webhook keeps its raw body.
//
// This file mounts the app in index.ts's order, and the first test reads
// index.ts and routes.ts to hold that order in place, so a reorder there fails
// here instead of silently breaking the webhook or the session routes.
//
// No network: every path returns before a Stripe API call, and an outbound
// HTTPS request fails the run. Keys and secrets are synthetic strings.
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import https from "node:https";
import type { AddressInfo } from "node:net";
import type { Server } from "node:http";
import { fileURLToPath } from "node:url";
import express from "express";
import cookieParser from "cookie-parser";
import Stripe from "stripe";

const here = path.dirname(fileURLToPath(import.meta.url));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "vt-billing-order-"));
const OWNER = "owner@corp.example";
const WEBHOOK_SECRET = "whsec_synthetic_not_a_real_secret";

process.env.DB_PATH = path.join(tmp, "auth.db");
process.env.OWNER_EMAIL = OWNER;
process.env.OWNER_DEFAULT_PASSWORD = "synthetic-password-for-tests";
process.env.STRIPE_SECRET_KEY = "sk_test_synthetic_not_a_real_key";
process.env.STRIPE_WEBHOOK_SECRET = WEBHOOK_SECRET;
// ONLY the annual price is configured. A checkout whose JSON body is read asks
// for "annual" and gets past the price check; one whose body is dropped falls
// back to "monthly" and stops at "STRIPE_PRICE_ID_MONTHLY not configured".
process.env.STRIPE_PRICE_ID_ANNUAL = "price_synthetic_annual";
delete process.env.STRIPE_PRICE_ID_MONTHLY;
process.chdir(tmp);

type Db = { prepare(sql: string): { run(...a: unknown[]): { lastInsertRowid: number | bigint }; get(...a: unknown[]): unknown } };

let db: Db;
let server: Server;
let base = "";
const outbound: string[] = [];
const realRequest = https.request;

function addUser(email: string, tier = "free", status: string | null = null, customer: string | null = null): { id: number; cookie: string } {
  const r = db.prepare(
    "INSERT INTO users (email, password_hash, role, created_at, tier, subscription_status, stripe_customer_id) VALUES (?, 'x', 'user', ?, ?, ?, ?)",
  ).run(email, new Date().toISOString(), tier, status, customer);
  const id = Number(r.lastInsertRowid);
  db.prepare("INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)").run(`session-${id}`, id, Date.now());
  return { id, cookie: `session=session-${id}` };
}

async function call(method: string, url: string, cookie?: string, body?: unknown): Promise<{ status: number; json: Record<string, unknown> }> {
  const res = await fetch(base + url, {
    method,
    headers: { ...(cookie ? { Cookie: cookie } : {}), ...(body !== undefined ? { "Content-Type": "application/json" } : {}) },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let json: Record<string, unknown> = {};
  try { json = JSON.parse(text) as Record<string, unknown>; } catch (e) { json = { unparsed: text.slice(0, 200), why: (e as Error).message }; }
  return { status: res.status, json };
}

before(async () => {
  const realSetInterval = globalThis.setInterval;
  const unrefd = (...a: Parameters<typeof setInterval>) => { const t = realSetInterval(...a); t.unref(); return t; };
  globalThis.setInterval = unrefd as typeof setInterval;
  const auth = await import("./auth");
  const billing = await import("./billing");
  globalThis.setInterval = realSetInterval;
  db = auth.db as unknown as Db;

  https.request = ((...a: Parameters<typeof https.request>) => {
    outbound.push(String(typeof a[0] === "object" && a[0] !== null && "host" in a[0] ? a[0].host : a[0]));
    throw new Error("outbound HTTPS request during a billing test");
  }) as typeof https.request;

  // ── the order server/index.ts and server/routes.ts mount things in ──
  const app = express();
  billing.registerBillingRoutes(app);                // index.ts: before any body parser, for the webhook
  app.use(express.json({ limit: "1mb" }));           // index.ts, directly after
  app.use(express.urlencoded({ extended: false }));  // index.ts
  app.use(cookieParser());                           // routes.ts, first line of registerRoutes()
  app.get("/after-the-parsers", (req, res) => { res.json({ session: (req as express.Request & { cookies?: Record<string, string> }).cookies?.session ?? null }); });
  server = app.listen(0, "127.0.0.1");
  await new Promise<void>((resolve) => server.once("listening", () => resolve()));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

after(async () => {
  https.request = realRequest;
  await new Promise<void>((resolve) => server.close(() => resolve()));
});

test("the order this file mounts is the order index.ts and routes.ts really use", () => {
  const index = fs.readFileSync(path.join(here, "index.ts"), "utf8");
  const billingAt = index.indexOf("registerBillingRoutes(app);");
  const jsonAt = index.indexOf("express.json({");  // the call, not the comment above it
  const routesAt = index.indexOf("await registerRoutes(");
  assert.ok(billingAt > -1 && jsonAt > -1 && routesAt > -1);
  assert.ok(billingAt < jsonAt,
    "index.ts must register billing BEFORE express.json(): the Stripe webhook verifies its signature over the raw body. " +
    "The signed-in billing routes carry their own parsers (billing.ts) for exactly this reason; do not move billing below the parsers");
  assert.ok(jsonAt < routesAt);
  assert.ok(!index.includes("cookieParser"), "index.ts mounts no cookie parser of its own; if it gains one, mount this file's app the same way");
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  const registerAt = routes.indexOf("export async function registerRoutes(");
  const cookieAt = routes.indexOf("app.use(cookieParser());");
  assert.ok(registerAt > -1 && cookieAt > registerAt, "cookieParser() is mounted inside registerRoutes(), i.e. after billing");
});

test("status: a signed-in user is recognised although the app's cookie parser is mounted later", async () => {
  const u = addUser("member@test.example");
  const r = await call("GET", "/api/billing/status", u.cookie);
  assert.equal(r.status, 200, JSON.stringify(r.json));
  assert.deepEqual([r.json.email, r.json.tier], ["member@test.example", "free"]);
  assert.equal((await call("GET", "/api/billing/status")).status, 401, "no cookie is still no session");
  assert.equal((await call("GET", "/api/billing/status", "session=not-a-real-token")).status, 401, "a made-up token is still no session");
});

test("checkout: the session is seen AND the JSON body is read", async () => {
  const pro = addUser("already-pro@test.example", "pro", "active", "cus_test_pro");
  // body read -> plan "annual" -> its price is configured -> the user lookup runs -> an existing Pro is told so
  const annual = await call("POST", "/api/billing/checkout", pro.cookie, { plan: "annual" });
  assert.equal(annual.status, 400, JSON.stringify(annual.json));
  assert.equal(annual.json.error, "Already Pro");
  // control: with no body the plan is "monthly", whose price this file leaves unset
  const none = await call("POST", "/api/billing/checkout", pro.cookie);
  assert.equal(none.status, 500);
  assert.equal(none.json.error, "STRIPE_PRICE_ID_MONTHLY not configured");
  assert.equal((await call("POST", "/api/billing/checkout", undefined, { plan: "annual" })).status, 401);
});

test("portal: the session is seen", async () => {
  const u = addUser("no-customer@test.example");
  const r = await call("POST", "/api/billing/portal", u.cookie, {});
  assert.equal(r.status, 400, JSON.stringify(r.json));
  assert.equal(r.json.error, "No subscription");
});

test("manual grant: the owner's session and the JSON body both arrive", async () => {
  const friend = addUser("friend@test.example");
  const ownerId = Number((db.prepare("SELECT id FROM users WHERE email = ?").get(OWNER) as { id: number }).id);
  db.prepare("INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)").run("session-owner", ownerId, Date.now());
  const r = await call("POST", "/api/admin/users/friend@test.example/tier", "session=session-owner", { tier: "pro" });
  assert.equal(r.status, 200, JSON.stringify(r.json));
  assert.deepEqual(db.prepare("SELECT tier, subscription_status FROM users WHERE id = ?").get(friend.id), { tier: "pro", subscription_status: "manual_grant" });
  assert.equal((await call("POST", "/api/admin/users/friend@test.example/tier", friend.cookie, { tier: "free" })).status, 403, "not the owner");
});

test("the webhook still receives the raw body: a signed event verifies and flips the tier", async () => {
  const u = addUser("subscriber@test.example", "free", null, "cus_test_sub");
  const payload = JSON.stringify({
    id: "evt_test_order", object: "event", type: "customer.subscription.updated",
    data: { object: { id: "sub_test_order", object: "subscription", customer: "cus_test_sub", status: "active", current_period_end: 1_800_000_000 } },
  });
  const signature = new Stripe("sk_test_synthetic_not_a_real_key").webhooks.generateTestHeaderString({ payload, secret: WEBHOOK_SECRET });
  // a session cookie on the request changes nothing: the webhook is authenticated by signature alone
  const res = await fetch(`${base}/api/billing/webhook`, { method: "POST", headers: { "Content-Type": "application/json", "stripe-signature": signature, Cookie: u.cookie }, body: payload });
  assert.equal(res.status, 200, await res.clone().text());
  assert.deepEqual(db.prepare("SELECT tier, subscription_status FROM users WHERE id = ?").get(u.id), { tier: "pro", subscription_status: "active" });
  const unsigned = await fetch(`${base}/api/billing/webhook`, { method: "POST", headers: { "Content-Type": "application/json" }, body: payload });
  assert.equal(unsigned.status, 400);
});

test("the parsers are billing's own and bounded; routes mounted later are untouched; Stripe was never called", async () => {
  // a body far larger than any billing request is refused before a handler sees it
  const pro = addUser("big-body@test.example", "pro", "active", "cus_test_big");
  const big = await call("POST", "/api/billing/checkout", pro.cookie, { plan: "annual", pad: "x".repeat(64 * 1024) });
  assert.equal(big.status, 413);
  // and nothing is parsed at all for a caller with no session: the refusal comes first
  const anon = await call("POST", "/api/billing/checkout", undefined, { plan: "annual", pad: "x".repeat(64 * 1024) });
  assert.equal(anon.status, 401);
  // a route mounted after the app's own parsers behaves as before
  const later = await call("GET", "/after-the-parsers", pro.cookie);
  assert.deepEqual(later.json, { session: `session-${pro.id}` });
  assert.deepEqual(outbound, [], "no Stripe API call was attempted");
});
