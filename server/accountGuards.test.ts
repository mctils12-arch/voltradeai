import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import express from "express";
import { countLimiter, emailOf, failedSignInLimiter, ipOf, mayLogAnswer, ownSiteLinks } from "./accountGuards";
import { PublicPythonBusy, PublicPythonGate } from "./publicPython";

async function serve(configure: (app: express.Express) => void) {
  const app = express();
  app.set("trust proxy", true);
  app.use(express.json());
  configure(app);
  const srv = app.listen(0);
  await new Promise((r) => srv.once("listening", r));
  const base = `http://127.0.0.1:${(srv.address() as { port: number }).port}`;
  const post = (path: string, body: unknown, headers: Record<string, string> = {}) =>
    fetch(base + path, { method: "POST", headers: { "Content-Type": "application/json", ...headers }, body: JSON.stringify(body) });
  return { post, close: () => new Promise((r) => srv.close(() => r(null))) };
}

test("an account e-mail links to this site whatever Origin the request carries", async () => {
  const s = await serve((app) => {
    app.use("/api/auth/reset", ownSiteLinks({ APP_URL: "https://voltradeai.com/" }));
    app.post("/api/auth/reset", (req, res) => res.json({ link: `${req.headers.origin}/reset` }));
  });
  try {
    const r = await s.post("/api/auth/reset", { email: "a@b.co" }, { Origin: "https://elsewhere.example" });
    assert.deepEqual(await r.json(), { link: "https://voltradeai.com/reset" });
  } finally { await s.close(); }
});

test("the counter refuses after its limit, per key, and opens again after the window", async () => {
  let t = 0;
  const s = await serve((app) => {
    app.use("/r", countLimiter({ max: 2, windowMs: 1000 }, emailOf, () => t));
    app.post("/r", (_q, res) => res.json({ ok: true }));
  });
  try {
    const go = async (email: string) => (await s.post("/r", { email })).status;
    assert.deepEqual([await go("a@b.co"), await go("A@B.co "), await go("a@b.co"), await go("c@d.co")], [200, 200, 429, 200]);
    t = 1001;
    assert.equal(await go("a@b.co"), 200);
  } finally { await s.close(); }
});

test("signing in to another account does not clear wrong passwords on this one, and other visitors are not locked out", async () => {
  const s = await serve((app) => {
    app.use("/login", failedSignInLimiter({ max: 3, windowMs: 60_000 }));
    app.post("/login", (q, res) => res.status(q.body.password === "right" ? 200 : 401).json({}));
  });
  try {
    const go = async (email: string, password: string, ip = "1.1.1.1") => (await s.post("/login", { email, password }, { "X-Forwarded-For": ip })).status;
    for (let i = 0; i < 3; i++) {
      assert.equal(await go("target@b.co", "no"), 401);
      assert.equal(await go("mine@b.co", "right"), 200);
    }
    assert.equal(await go("target@b.co", "no"), 429);
    assert.equal(await go("target@b.co", "right", "2.2.2.2"), 200);
  } finally { await s.close(); }
});

test("account answers never reach the request log; other routes only when they fail", () => {
  for (const p of ["/api/auth/me", "/api/account/api-keys", "/api/bot/account", "/api/positions", "/api/orders/open", "/api/admin/site-report"]) {
    assert.equal(mayLogAnswer(p, 200), false, p);
    assert.equal(mayLogAnswer(p, 500), false, p);
  }
  assert.equal(mayLogAnswer("/api/data/layers", 200), false);
  assert.equal(mayLogAnswer("/api/data/layers", 502), true);
});

test("index.ts mounts the guards after the body parser and before the routes", () => {
  const src = fs.readFileSync(new URL("./index.ts", import.meta.url), "utf8");
  const at = (x: string) => { const i = src.indexOf(x); assert.ok(i > 0, x); return i; };
  const parser = at("express.json({ limit");
  const routes = at("await registerRoutes(");
  for (const m of ['app.use("/api/auth/reset", ownSiteLinks())', 'app.use("/api/auth/login", failedSignInLimiter(', 'app.use("/api/waitlist", countLimiter(']) {
    assert.ok(at(m) > parser && at(m) < routes, m);
  }
  assert.ok(typeof ipOf === "function");
});

test("every route that shows or changes the owner's book is owner only", () => {
  const src = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  for (const r of ["/api/positions", "/api/orders/open", "/api/trades/today", "/api/trades/history", "/api/shorts/dashboard", "/api/ml/status", "/api/ml/toggle", "/api/ml/retrain", "/api/bot/system-status"]) {
    assert.match(src, new RegExp(`app\\.(get|post)\\("${r}", requireOwner,`), r);
  }
});

test("the link in the password e-mail has a page", () => {
  const app = fs.readFileSync(new URL("../client/src/App.tsx", import.meta.url), "utf8");
  assert.match(app, /<Route path="\/reset" component=\{LoginRoute\} \/>/);
});

// ── the look-up gate ────────────────────────────────────────────────────────
const later = () => { let done!: (v: string) => void; const p = new Promise<string>((r) => { done = r; }); return { p, done }; };
const tick = () => new Promise((r) => setTimeout(r, 0));

test("at most N look-ups run, the next waits, and one past the line is told so", async () => {
  const g = new PublicPythonGate({ maxRunning: 1, maxQueued: 1 });
  const a = later(), b = later();
  let bStarted = false;
  const ra = g.run("a", () => a.p);
  const rb = g.run("b", () => { bStarted = true; return b.p; });
  await assert.rejects(g.run("c", async () => "c"), PublicPythonBusy);
  await tick();
  assert.equal(bStarted, false);
  a.done("A");
  assert.equal(await ra, "A");
  await tick();
  assert.equal(bStarted, true);
  b.done("B");
  assert.equal(await rb, "B");
  assert.deepEqual(g.stats(), { running: 0, queued: 0, cached: 0 });
});

test("the same symbol shares one run and is reused until it is old; a failure is not kept", async () => {
  let t = 0, runs = 0;
  const g = new PublicPythonGate({ now: () => t });
  const job = async () => { runs++; return "x"; };
  assert.deepEqual(await Promise.all([g.run("s", job, 100), g.run("s", job, 100)]), ["x", "x"]);
  await g.run("s", job, 100);
  assert.equal(runs, 1);
  t = 100;
  await g.run("s", job, 100);
  assert.equal(runs, 2);
  await assert.rejects(g.run("f", async () => { throw new Error("no"); }, 100));
  assert.equal(await g.run("f", async () => "ok", 100), "ok");
});

test("a posted form is never shared", async () => {
  const g = new PublicPythonGate();
  assert.deepEqual(await Promise.all([g.run(null, async () => 1), g.run(null, async () => 2)]), [1, 2]);
});

test("a wait past the limit ends and the slot is not lost", async () => {
  const g = new PublicPythonGate({ maxRunning: 1, maxWaitMs: 5 });
  const a = later();
  const ra = g.run("a", () => a.p);
  await assert.rejects(g.run("b", async () => "b"), PublicPythonBusy);
  a.done("A");
  await ra;
  assert.equal(await g.run("b", async () => "b"), "b");
});
