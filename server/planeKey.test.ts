// The Plane Tracker app's key: what it opens, what it doesn't, and how it ends.
// Run: npx tsx --test server/planeKey.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import Database from "better-sqlite3";
import express, { type NextFunction, type Request, type Response } from "express";
import { accountGate } from "./accountGate";
import { createApiKeyStore } from "./apiKeyAccounts";
import { createPlaneKeys, planeKeyOpens, registerPlaneKeyRoutes, PLANE_FILES, PLANE_KEY_LIMITS } from "./planeKey";

function rig() {
  const db = new Database(":memory:");
  db.exec("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT, role TEXT); INSERT INTO users VALUES (1, 'owner@example.com', 'owner'), (2, 'other@example.com', 'user')");
  let t = 1_800_000_000_000;
  return { db, keys: createPlaneKeys(db, () => t), pass: (ms: number) => { t += ms; } };
}
const req = (key?: string, p = "/api/data/aircraft", method = "GET") => ({ method, path: p, headers: key ? { "x-api-key": key } : {} }) as unknown as Request;

test("the key reads the plane feeds and the map under them", () => {
  for (const p of ["/api/data/aircraft", "/api/data/aircraft/global", "/api/data/aircraft/find", "/api/data/aircraft/tracked", "/api/data/aircraft/key", "/api/data/aircraft/live/a1b2c3",
    "/api/data/aircraft/track/a1b2c3", "/api/data/aircraft/daytrace/a1b2c3", "/api/data/aircraft/trips/a1b2c3", "/api/data/aircraft/plan/a1b2c3", "/api/data/boundaries_admin1", ...PLANE_FILES]) {
    assert.equal(planeKeyOpens("GET", p), true, p);
    for (const m of ["POST", "PUT", "DELETE", "PATCH", "OPTIONS"]) assert.equal(planeKeyOpens(m, p), false, `${m} ${p}`);
  }
});

test("and nothing else", () => {
  for (const p of ["/api/data/aircraft/tracked/n1test", "/api/data/aircraft/fleet", "/api/data/aircraft/history", "/api/data/vessels", "/api/data/layers", "/api/account/plane-key", "/api/account/profile",
    "/api/bot/status", "/api/positions", "/api/watchlist", "/api/v1/tracks/aircraft/a1b2c3", "/tiles/pipelines.pmtiles", "/tiles-r2/power.pmtiles", "/models/a.vtm", "/planeapp/", "/api/data/aircraft/live",
    "/api/data/aircraft/live/a1b2c3/x", "/tiles/places.pmtiles/../pipelines.pmtiles", "/api/data/aircraft/../../bot/status", "/%", "/"]) assert.equal(planeKeyOpens("GET", p), false, p);
});

test("the raw key is given once and never stored; a new one ends the old one; turning it off ends it at once", () => {
  const { db, keys } = rig();
  const a = keys.issue(1);
  assert.match(a, /^vtp_[A-Za-z0-9_-]{43}$/);
  assert.ok(!JSON.stringify(db.prepare("SELECT * FROM plane_app_keys").all()).includes(a.slice(4)));
  assert.equal(keys.check(req(a)), "ok");
  const b = keys.issue(1);
  assert.equal(keys.check(req(a)), "refused");
  assert.equal(keys.check(req(b)), "ok");
  assert.equal(keys.active(2), null);
  assert.equal(keys.turnOff(2), false);
  assert.equal(keys.turnOff(1), true);
  assert.equal(keys.check(req(b)), "refused");
  assert.equal(keys.active(1), null);
});

test("no key, a made-up key, a key in the address and a deleted account open nothing", () => {
  const { db, keys } = rig(), k = keys.issue(1);
  assert.equal(keys.check(req()), "none");
  assert.equal(keys.check(req("vtp_made-up")), "refused");
  assert.equal(keys.check(req(`vtp_${"x".repeat(43)}`)), "refused");
  assert.equal(keys.check({ ...req(), query: { api_key: k } } as unknown as Request), "none");
  assert.equal(keys.check(req(k, "/api/bot/status")), "none");
  db.exec("DELETE FROM users WHERE id = 1");
  assert.equal(keys.check(req(k)), "refused");
});

test("only the owner's key works, whoever holds one", () => {
  const { db, keys } = rig(), other = keys.issue(2), mine = keys.issue(1);
  assert.equal(keys.check(req(other)), "refused");
  assert.equal(keys.check(req(mine)), "ok");
  db.exec("UPDATE users SET role = 'user' WHERE id = 1");
  assert.equal(keys.check(req(mine)), "refused");
});

test("a request with a key is read like any other: only the app's own spelling of an address opens", async () => {
  const s = await serve({ on: false, key: true });
  const shut = ["/API/data/aircraft", "/api/data/aircraft/", "/api//data/aircraft", "/api/data/%61ircraft", "/tiles/%70laces.pmtiles", "/tiles//places.pmtiles", "/api/data/aircraft/live/A1B2C3/", "/api/data/aircraft/live/%2e%2e"];
  for (const from of ["/api/data/vessels", "/api/data/aircraft/fleet", "/api/data/aircraft/history", "/api/account", "/api/bot", "/tiles", "/city3d"])
    for (const up of ["..", "%2e%2e", "%252e%252e"]) for (const sep of ["/", "%2f", "%252f", "%5c"]) for (const n of [1, 2, 3, 4])
      for (const to of ["api/data/aircraft", "data/aircraft", "aircraft", "aircraft/live/a1b2c3", "tiles/places.pmtiles", "places.pmtiles", "api/health"])
        shut.push(`${from}/x${sep}${`${up}${sep}`.repeat(n)}${to.split("/").join(sep)}`);
  for (const p of shut) assert.equal(planeKeyOpens("GET", p), false, p);
  // over a bare connection, because fetch() tidies an address before it sends it
  for (const key of [s.raw, `vtp_${"x".repeat(43)}`, undefined]) for (const p of shut.filter((_p, i) => i < 8 || i % 23 === 0)) assert.equal(await s.sent(p, key), 401, `${key?.slice(0, 5)} ${p}`);
  assert.equal(await s.sent("/api/data/aircraft", s.raw), 200);
  assert.equal(await s.sent("/api/data/aircraft", `vtp_${"x".repeat(43)}`), 401);
  s.close();
});

test("the two kinds of key don't open each other's doors", () => {
  const { db, keys } = rig(), store = createApiKeyStore(db);
  assert.equal(store.resolveApiKeyForAuth(keys.issue(1)), null);
  assert.equal(keys.check(req(store.createApiKey(1, "x").rawKey)), "none");
});

test("a limit per minute and per day", () => {
  const { keys, pass } = rig(), k = keys.issue(1), many = (n: number) => { let ok = 0; for (let i = 0; i < n; i++) if (keys.check(req(k)) === "ok") ok++; return ok; };
  assert.equal(many(PLANE_KEY_LIMITS.perMinute + 5), PLANE_KEY_LIMITS.perMinute);
  assert.equal(keys.check(req(k)), "busy");
  let day = PLANE_KEY_LIMITS.perMinute;
  for (let i = 0; i < 200; i++) { pass(60_000); day += many(PLANE_KEY_LIMITS.perMinute); }
  assert.equal(day, PLANE_KEY_LIMITS.perDay);
  pass(86_400_000);
  assert.equal(keys.check(req(k)), "ok");
});

async function serve(owner: { on: boolean; key?: boolean }) {
  const { keys } = rig(), app = express(), raw = owner.key ? keys.issue(1) : "";
  app.use(accountGate({ signedIn: () => owner.on, operator: () => false, planeKey: keys.check, version: "9.9.9" }));
  const guard = (_q: Request, res: Response, next: NextFunction) => (owner.on ? next() : res.status(401).json({}));
  registerPlaneKeyRoutes(app, keys, guard, () => (owner.on ? 1 : null));
  app.use((_q, res) => { res.set("Cache-Control", "public, max-age=60").json({ data: 1 }); });
  const srv = app.listen(0, "127.0.0.1");
  await new Promise((r) => srv.once("listening", r));
  const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
  const sent = (p: string, key?: string) => new Promise<number>((ok, no) => {
    http.get({ host: "127.0.0.1", port: (srv.address() as AddressInfo).port, path: p, agent: false, headers: key ? { "x-api-key": key } : {} }, (r) => { r.resume(); ok(r.statusCode ?? 0); }).on("error", no);
  });
  return { raw, sent, get: (p: string, key?: string, method = "GET") => fetch(base + p, { method, headers: key ? { "x-api-key": key } : {} }), close: () => { srv.closeAllConnections(); srv.close(); } };
}

test("through the gate: made signed in, used signed out, turned off", async () => {
  const owner = { on: true }, s = await serve(owner);
  const raw = ((await (await s.get("/api/account/plane-key", undefined, "POST")).json()) as { raw: string }).raw;
  assert.ok(!JSON.stringify(await (await s.get("/api/account/plane-key")).json()).includes(raw));
  owner.on = false;
  assert.equal((await s.get("/api/data/aircraft")).status, 401);
  const ok = await s.get("/api/data/aircraft?lamin=1", raw);
  assert.equal(ok.status, 200);
  assert.equal(ok.headers.get("cache-control"), "private, max-age=60");
  assert.deepEqual(await (await s.get("/api/data/aircraft/key", raw)).json(), { key: "ok" });
  for (const [p, m] of [["/api/data/vessels", "GET"], ["/api/bot/status", "GET"], ["/api/data/aircraft", "POST"], ["/api/account/plane-key", "GET"], ["/api/account/plane-key", "DELETE"]]) assert.equal((await s.get(p, raw, m)).status, 401, `${m} ${p}`);
  const bad = await s.get("/api/data/aircraft", `vtp_${"x".repeat(43)}`);
  assert.equal(bad.status, 401);
  assert.equal(((await bad.json()) as { code: string }).code, "plane_key_refused");
  assert.equal(bad.headers.get("cache-control"), "no-store");
  owner.on = true;
  await s.get("/api/account/plane-key", undefined, "DELETE");
  owner.on = false;
  assert.equal((await s.get("/api/data/aircraft", raw)).status, 401);
  s.close();
});

test("only the owner makes a key, and it never makes a request the owner's", () => {
  const here = path.dirname(fileURLToPath(import.meta.url)), routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8"), me = fs.readFileSync(path.join(here, "planeKey.ts"), "utf8");
  assert.match(routes, /registerPlaneKeyRoutes\(app, planeKeys, requireOwner, /);
  assert.equal(me.match(/"\/api\/account\/plane-key", requireOwner/g)?.length, 3);
  assert.doesNotMatch(me, /ownerAccess|isOwnerSession|cookie/i);
});
