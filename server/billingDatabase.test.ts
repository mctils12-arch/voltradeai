// billing.ts reads and writes the SAME database auth.ts owns (REPAIR
// 2026-12-06; the defect was filed 2026-07-05 in research/wishlist.md).
//
// Before: billing.ts opened its own file, `voltradeai.db` in the working
// directory. The users and sessions tables live in auth's database
// (voltrade.db on the Railway volume), so every billing query met a file with no
// such tables: checkout, portal and status answered 500, and a Stripe webhook
// could never flip a user's tier. The file was also inside the container
// image, wiped on every deploy.
//
// What these tests prove: with a real auth schema and a real express server,
// the four session routes and the webhook run their queries, a signed
// `customer.subscription.updated` flips the row to Pro (as auth's own
// requirePro gate then reads it) and a cancellation flips it back.
//
// What they do NOT prove: the harness mounts cookie and JSON parsing BEFORE
// the billing routes. Whether server/index.ts does so is a separate question
// with its own test; it is not asserted here.
//
// No network: Stripe is never called (every path tested returns before a
// Stripe API call, and an outbound HTTPS request fails the run). The key and
// the signing secret are synthetic strings.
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
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "vt-billing-db-"));
const OWNER = "owner@corp.example";
const WEBHOOK_SECRET = "whsec_synthetic_not_a_real_secret";

// auth.ts and billing.ts read these when they are imported
process.env.DB_PATH = path.join(tmp, "auth.db");
process.env.OWNER_EMAIL = OWNER;
process.env.OWNER_DEFAULT_PASSWORD = "synthetic-password-for-tests";
process.env.STRIPE_SECRET_KEY = "sk_test_synthetic_not_a_real_key";
process.env.STRIPE_WEBHOOK_SECRET = WEBHOOK_SECRET;
process.env.STRIPE_PRICE_ID_MONTHLY = "price_synthetic_monthly";
process.env.APP_URL = "https://app.example";
// a database opened by working directory, should that ever return, lands here and is seen
process.chdir(tmp);

type Db = { prepare(sql: string): { run(...a: unknown[]): { lastInsertRowid: number | bigint }; get(...a: unknown[]): unknown } };
interface UserRow { tier: string | null; subscription_status: string | null; stripe_subscription_id: string | null; subscription_period_end: number | null }

let db: Db;
let server: Server;
let base = "";
const outbound: string[] = [];
const realRequest = https.request;

function addUser(email: string, opts: { tier?: string; status?: string | null; customer?: string | null } = {}): { id: number; cookie: string } {
  const r = db.prepare(
    "INSERT INTO users (email, password_hash, role, created_at, tier, subscription_status, stripe_customer_id) VALUES (?, 'x', 'user', ?, ?, ?, ?)",
  ).run(email, new Date().toISOString(), opts.tier ?? "free", opts.status ?? null, opts.customer ?? null);
  const id = Number(r.lastInsertRowid);
  const token = `session-${id}`;
  db.prepare("INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)").run(token, id, Date.now());
  return { id, cookie: `session=${token}` };
}

const row = (id: number): UserRow => db.prepare(
  "SELECT tier, subscription_status, stripe_subscription_id, subscription_period_end FROM users WHERE id = ?",
).get(id) as UserRow;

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

/** A Stripe event as the webhook receives it, signed with the endpoint's secret. */
async function sendEvent(type: string, object: Record<string, unknown>, secret = WEBHOOK_SECRET): Promise<{ status: number; json: Record<string, unknown> }> {
  const payload = JSON.stringify({ id: `evt_test_${type}`, object: "event", type, data: { object } });
  const signature = new Stripe("sk_test_synthetic_not_a_real_key").webhooks.generateTestHeaderString({ payload, secret });
  const res = await fetch(`${base}/api/billing/webhook`, { method: "POST", headers: { "Content-Type": "application/json", "stripe-signature": signature }, body: payload });
  return { status: res.status, json: (await res.json()) as Record<string, unknown> };
}

before(async () => {
  // auth.ts starts an hourly cleanup interval when imported; unref it so this file can end
  const realSetInterval = globalThis.setInterval;
  const unrefd = (...a: Parameters<typeof setInterval>) => { const t = realSetInterval(...a); t.unref(); return t; };
  globalThis.setInterval = unrefd as typeof setInterval;
  const auth = await import("./auth");
  const billing = await import("./billing");
  globalThis.setInterval = realSetInterval;
  db = auth.db as unknown as Db;

  // any HTTPS request from here on is a Stripe call these tests must never make
  https.request = ((...a: Parameters<typeof https.request>) => {
    outbound.push(String(typeof a[0] === "object" && a[0] !== null && "host" in a[0] ? a[0].host : a[0]));
    throw new Error("outbound HTTPS request during a billing test");
  }) as typeof https.request;

  const app = express();
  app.use(cookieParser());
  const json = express.json();
  // the webhook needs the raw body for its signature check, as in the real app
  app.use((req, res, next) => (req.path === "/api/billing/webhook" ? next() : json(req, res, next)));
  billing.registerBillingRoutes(app);
  app.get("/pro-only", auth.requirePro, (_req, res) => { res.json({ ok: true }); });
  server = app.listen(0, "127.0.0.1");
  await new Promise<void>((resolve) => server.once("listening", () => resolve()));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

after(async () => {
  https.request = realRequest;
  await new Promise<void>((resolve) => server.close(() => resolve()));
});

test("status: a signed-in user's tier is read from auth's users table", async () => {
  const u = addUser("free-user@test.example");
  const r = await call("GET", "/api/billing/status", u.cookie);
  assert.equal(r.status, 200, JSON.stringify(r.json));
  assert.deepEqual(r.json, {
    email: "free-user@test.example", tier: "free", subscriptionStatus: null, subscriptionPeriodEnd: null,
    hasStripeCustomer: false, stripeConfigured: true,
  });
  assert.equal((await call("GET", "/api/billing/status")).status, 401, "no session, no answer");
});

test("checkout: the session and user lookups run against auth's schema (an existing Pro is told so, not 500)", async () => {
  const pro = addUser("already-pro@test.example", { tier: "pro", status: "active", customer: "cus_test_pro" });
  const r = await call("POST", "/api/billing/checkout", pro.cookie, { plan: "monthly" });
  assert.equal(r.status, 400, JSON.stringify(r.json));
  assert.equal(r.json.error, "Already Pro");
});

test("portal: a user with no Stripe customer is told so, from the same table", async () => {
  const u = addUser("no-customer@test.example");
  const r = await call("POST", "/api/billing/portal", u.cookie, {});
  assert.equal(r.status, 400, JSON.stringify(r.json));
  assert.equal(r.json.error, "No subscription");
});

test("webhook: a signed customer.subscription.updated flips the user to Pro, and a cancellation flips it back", async () => {
  const u = addUser("subscriber@test.example", { customer: "cus_test_sub" });
  assert.equal((await call("GET", "/pro-only", u.cookie)).status, 402, "not Pro before the event");

  const on = await sendEvent("customer.subscription.updated", {
    id: "sub_test_1", object: "subscription", customer: "cus_test_sub", status: "active", current_period_end: 1_800_000_000,
  });
  assert.equal(on.status, 200, JSON.stringify(on.json));
  assert.deepEqual(on.json, { received: true });
  assert.deepEqual({ ...row(u.id) }, { tier: "pro", subscription_status: "active", stripe_subscription_id: "sub_test_1", subscription_period_end: 1_800_000_000 });
  // the row auth's own gate reads is the row the webhook wrote
  assert.equal((await call("GET", "/pro-only", u.cookie)).status, 200);
  const status = await call("GET", "/api/billing/status", u.cookie);
  assert.deepEqual([status.json.tier, status.json.subscriptionStatus, status.json.subscriptionPeriodEnd, status.json.hasStripeCustomer], ["pro", "active", 1_800_000_000, true]);

  const off = await sendEvent("customer.subscription.deleted", {
    id: "sub_test_1", object: "subscription", customer: "cus_test_sub", status: "canceled", current_period_end: 1_800_000_000,
  });
  assert.equal(off.status, 200, JSON.stringify(off.json));
  assert.deepEqual([row(u.id).tier, row(u.id).subscription_status], ["free", "canceled"]);
  assert.equal((await call("GET", "/pro-only", u.cookie)).status, 402, "not Pro after the cancellation");
});

test("webhook: a past-due subscription is not Pro; a trialing one is", async () => {
  const u = addUser("trial@test.example", { customer: "cus_test_trial" });
  await sendEvent("customer.subscription.created", { id: "sub_test_2", object: "subscription", customer: "cus_test_trial", status: "trialing", current_period_end: 1_800_000_100 });
  assert.deepEqual([row(u.id).tier, row(u.id).subscription_status], ["pro", "trialing"]);
  await sendEvent("customer.subscription.updated", { id: "sub_test_2", object: "subscription", customer: "cus_test_trial", status: "past_due", current_period_end: 1_800_000_100 });
  assert.deepEqual([row(u.id).tier, row(u.id).subscription_status], ["free", "past_due"]);
});

test("webhook: a wrong signature changes nothing; an unknown customer is acknowledged and changes nothing", async () => {
  const u = addUser("untouched@test.example", { customer: "cus_test_untouched" });
  const forged = await sendEvent("customer.subscription.updated",
    { id: "sub_forged", object: "subscription", customer: "cus_test_untouched", status: "active", current_period_end: 1 }, "whsec_some_other_secret");
  assert.equal(forged.status, 400);
  const unknown = await sendEvent("customer.subscription.updated",
    { id: "sub_unknown", object: "subscription", customer: "cus_nobody_here", status: "active", current_period_end: 1 });
  assert.equal(unknown.status, 200);
  assert.deepEqual({ ...row(u.id) }, { tier: "free", subscription_status: null, stripe_subscription_id: null, subscription_period_end: null });
});

test("manual grant: the owner's override writes the same users table; anyone else is refused", async () => {
  const target = addUser("friend@test.example");
  const stranger = addUser("stranger@test.example");
  const ownerId = Number((db.prepare("SELECT id FROM users WHERE email = ?").get(OWNER) as { id: number }).id);
  db.prepare("INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)").run("session-owner", ownerId, Date.now());

  const refused = await call("POST", "/api/admin/users/friend@test.example/tier", stranger.cookie, { tier: "pro" });
  assert.equal(refused.status, 403);
  assert.equal(row(target.id).tier, "free");

  const granted = await call("POST", "/api/admin/users/friend@test.example/tier", "session=session-owner", { tier: "pro" });
  assert.equal(granted.status, 200, JSON.stringify(granted.json));
  assert.deepEqual([row(target.id).tier, row(target.id).subscription_status], ["pro", "manual_grant"]);
});

test("one database: billing opens no file of its own, and none of this called Stripe", () => {
  assert.deepEqual(fs.readdirSync(tmp).filter((f) => !f.startsWith("auth.db")), [],
    "the only database in play is auth's (DB_PATH); nothing was created by working directory");
  assert.deepEqual(outbound, [], "no Stripe API call was attempted");
  const src = fs.readFileSync(path.join(here, "billing.ts"), "utf8");
  assert.ok(!/new Database\s*\(/.test(src), "billing.ts opens no database connection");
  assert.ok(!src.includes("process.cwd()"), "and resolves no path from the working directory");
  assert.match(src, /import \{[^}]*\bdb\b[^}]*\} from "\.\/auth"/, "it uses the connection auth.ts exports");
});
