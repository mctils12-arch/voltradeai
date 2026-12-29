// Everything needs an account except the front page, the information pages and the
// sign-up itself (owner, 2026-12-28). Run: npx tsx --test server/accountGate.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import express from "express";
import { accountGate, canonicalPath, needsAccount, LOCKED_FILES, OPEN_FILES, OPEN_API } from "./accountGate";

const here = path.dirname(fileURLToPath(import.meta.url));
const read = (f: string) => fs.readFileSync(path.join(here, f), "utf8");

test("data is locked by default, a new route included", () => {
  for (const p of ["/api/data/aircraft", "/api/data/vessels", "/api/data/layers", "/api/data/never-written-yet", "/api/analyze",
    "/api/watchlist", "/api/bot/status", "/api/account/profile", "/api", "/tiles/x.pmtiles", "/tiles-r2/x.pmtiles", "/tiles/aero/sec/1/2/3",
    "/city3d/a.bin", "/moon.html", "/models/a.glb", "/api/datax", "/api/healthz", "/api/authx/login", "/api/v10/x"]) {
    assert.equal(needsAccount(p), true, p);
  }
});

test("the front page, the information pages, sign-up and the machine routes stay open", () => {
  for (const p of ["/", "/login", "/reset", "/terms", "/credits", "/contact", "/developers", "/about", "/app", "/profile", "/assets/index-abc.js",
    "/landing/ships.webp", "/facility/cushing-sar.png", "/manifest.webmanifest", "/sw.js", "/robots.txt",
    "/api/health", "/api/auth/login", "/api/auth/register", "/api/auth/reset-confirm", "/api/waitlist", "/api/legal/terms",
    "/api/v1/meta", "/api/v1/tracks/aircraft/a1b2c3", "/api/diag/x", "/api/public/globe", "/api/data/platform/stats", "/api/data/boundaries"]) {
    assert.equal(needsAccount(p), false, p);
  }
});

test("other spellings of a locked address are locked too", () => {
  for (const p of ["/API/data/aircraft", "/Api/Data/Vessels", "/%74iles/x.pmtiles", "//tiles/x.pmtiles", "/./tiles/x.pmtiles", "/assets/../tiles/x.pmtiles",
    "/assets/%2e%2e/tiles/x.pmtiles", "/moon.html/", "/MOON.html", "/api/auth/../data/aircraft", "/api//data/aircraft", "/%", "/api/data/aircraft/"]) {
    assert.equal(needsAccount(p), true, p);
  }
  assert.equal(canonicalPath("/A//b/../C/"), "/a/c");
});

test("an address is open only when every way of reading it is open", () => {
  // each registered address with a variable part, with each odd value in that part
  const routes = new Set<string>();
  for (const f of fs.readdirSync(here).filter((n) => n.endsWith(".ts") && !n.endsWith(".test.ts")))
    for (const m of read(f).matchAll(/\bapp\.(?:get|post|put|patch|delete)\(\s*["'`](\/api\/[^"'`$]+)["'`]/g)) routes.add(m[1]);
  const locked = [...routes].filter((r) => needsAccount(r.replace(/:\w+/g, "x")));
  assert.ok(locked.length > 250, `only ${locked.length} routes read`);
  const odd: string[] = ["%", "%zz", "%00"];
  for (const up of ["..", "%2e%2e", "%252e%252e", ".%2e"]) for (const sep of ["/", "%2f", "%2F", "%5c", "%255c", "%252f", "//"])
    for (const n of [1, 2, 3, 4, 5, 6]) for (const to of ["", "api/health", "api/v1/meta", "api/auth/me", "assets/x.js", "planeapp/manifest.json"])
      odd.push(`x${sep}${`${up}${sep}`.repeat(n)}${to.split("/").join(sep)}`);
  for (const r of locked) {
    for (const p of [r, `${r}/`, r.toUpperCase()]) assert.equal(needsAccount(p.replace(/:\w+/gi, "x")), true, p);
    if (r.includes(":")) for (const v of odd) { const p = r.replace(/:\w+/g, () => v); assert.equal(needsAccount(p), true, p); }
  }
  for (const p of ["/api/v1/tracks/ship/A%20B", "/api/newsletter/a%20b", "/newsletter/a%20b", "/assets/x%20y.png", "/api/health/"]) assert.equal(needsAccount(p), false, p);
});

test("the plane app's page needs an account, the files a phone reads to install it don't", () => {
  for (const p of ["/planeapp", "/planeapp/", "/PlaneApp/index.html", "/planeapp//", "/planeapp/fleet", "/planeapp/airports.json", "/planeapp/fields.json", "/planeapp/craft/a10.webp", "/city3d-photo/x.webp"]) assert.equal(needsAccount(p), true, p);
  for (const p of ["/planeapp/manifest.json", "/planeapp/icon-192.png", "/planeapp/icon-mask-512.png"]) assert.equal(needsAccount(p), false, p);
});

test("every file and folder the site ships is on exactly one list", () => {
  for (const name of fs.readdirSync(path.join(here, "../client/public"))) {
    const n = name.toLowerCase();
    assert.notEqual(LOCKED_FILES.has(n), OPEN_FILES.has(n), `${name}: put it in LOCKED_FILES (map data) or OPEN_FILES (open pages use it) in server/accountGate.ts`);
  }
});

async function serve(opts: { signedIn?: boolean; operator?: boolean }) {
  const app = express();
  app.use(accountGate({ signedIn: () => !!opts.signedIn, operator: () => !!opts.operator, version: "9.9.9" }));
  app.use((_req, res) => { res.set("Cache-Control", "public, max-age=60").json({ data: 1 }); });
  const srv = app.listen(0, "127.0.0.1");
  await new Promise((r) => srv.once("listening", r));
  const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
  return { get: (p: string, init?: RequestInit) => fetch(base + p, { redirect: "manual", ...init }), close: () => { srv.closeAllConnections(); srv.close(); } };
}

test("signed out: 401 with no data, never cached, and the running version for release checks", async () => {
  const s = await serve({});
  const r = await s.get("/api/data/aircraft");
  assert.equal(r.status, 401);
  assert.equal(r.headers.get("cache-control"), "no-store");
  assert.deepEqual(await r.json(), { error: "Authentication required", sign_up: "/login?new=1", server_version: "9.9.9" });
  assert.equal((await s.get("/api/watchlist/add", { method: "POST" })).status, 401);
  assert.equal((await s.get("/api/health")).status, 200);
  s.close();
});

test("a map page opened from its address goes to sign-in and comes back", async () => {
  const s = await serve({});
  const r = await s.get("/moon.html", { headers: { "sec-fetch-dest": "document" } });
  assert.equal(r.status, 302);
  assert.equal(r.headers.get("location"), "/login?next=%2Fmoon.html");
  assert.equal((await s.get("//evil.example/..//tiles/x", { headers: { "sec-fetch-dest": "document" } })).headers.get("location"), "/login?next=%2Ftiles%2Fx");
  const old = await s.get("/planeapp/", { headers: { accept: "text/html,application/xhtml+xml,*/*;q=0.8" } });
  assert.deepEqual([old.status, old.headers.get("location")], [302, "/login?next=%2Fplaneapp"], "a browser too old to say what it opens");
  assert.equal((await s.get("/planeapp/airports.json", { headers: { accept: "*/*" } })).status, 401);
  assert.equal((await s.get("/api/data/aircraft", { headers: { accept: "text/html" } })).status, 401);
  s.close();
});

test("signed in: served, and marked private for caches on the way; open answers keep their own mark", async () => {
  const s = await serve({ signedIn: true });
  const r = await s.get("/api/data/aircraft");
  assert.equal(r.status, 200);
  assert.equal(r.headers.get("cache-control"), "private, max-age=60");
  assert.equal((await s.get("/api/public/globe")).headers.get("cache-control"), "public, max-age=60");
  s.close();
});

test("the operator's own checks may read, never write", async () => {
  const s = await serve({ operator: true });
  assert.equal((await s.get("/api/data/layers")).status, 200);
  assert.equal((await s.get("/api/watchlist/add", { method: "POST" })).status, 401);
  s.close();
});

test("routes.ts mounts the gate after sign-in and before every data route", () => {
  const src = read("routes.ts");
  const at = (s: string) => { const i = src.indexOf(s); assert.ok(i > 0, s); return i; };
  const gate = at("app.use(accountGate(");
  assert.ok(at("app.use(cookieParser())") < at("app.use(accounts.reopen)"));
  assert.ok(at("app.use(accounts.reopen)") < at("registerAuthRoutes(app);"));
  assert.ok(at("registerAuthRoutes(app);") < gate);
  assert.ok(gate < at("registerBotRoutes(app);"));
  const first = src.slice(src.indexOf("export async function registerRoutes")).search(/app\.(get|post|put|delete|patch)\(/);
  assert.ok(src.indexOf("export async function registerRoutes") + first > gate, "a route is registered before the gate");
});

test("nothing index.ts registers before routes.ts serves map or market data", () => {
  const src = read("index.ts");
  assert.ok(!/\/api\/data/.test(src.replace(/\/\/.*$/gm, "")));
  for (const p of OPEN_API) assert.ok(p.startsWith("/api/"));
});
