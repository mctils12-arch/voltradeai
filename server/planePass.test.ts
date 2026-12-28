// One sign-in with the Flight Department app: a note works once, for a minute, and buys reading only (planePass.ts).
import { test } from "node:test";
import assert from "node:assert/strict";
import { createHmac, randomBytes } from "node:crypto";
import type { AddressInfo } from "node:net";
import Database from "better-sqlite3";
import express from "express";
import { ownerAccess } from "./ownerAccess";
import { trackedForVisitors, trackedOwnerOnly } from "./trackedAccess";
import { ENTER_PAGE, HANDOVER_MAX_SEC, PASS_MS, createPlanePass, handoverKey, passOpens, passReads, passReadsOf, readHandover } from "./planePass";

const KEY = "0f".repeat(32), OTHER = "1e".repeat(32), T0 = 1_800_000_000_000, TAIL = "N1TEST";
const b64 = (x: string | Buffer) => Buffer.from(x).toString("base64url");
type Fields = Partial<{ iss: string; aud: string; sub: string; iat: number; exp: number; jti: unknown }>;
/** what the other site's server makes (handover-plan, section 2) */
const note = (over: Fields = {}, key = KEY, at = T0) => { const iat = Math.floor(at / 1000), body = `v1.${b64(JSON.stringify({ iss: "flight-department", aud: "voltradeai-planeapp", sub: "owner", iat, exp: iat + 60, jti: b64(randomBytes(16)), ...over }))}`; return `${body}.${createHmac("sha256", Buffer.from(key, "hex")).update(body).digest("base64url")}`; };
const read = (h: unknown, at = T0) => { const r = readHandover(h, handoverKey(KEY)!, at); return r.ok ? "ok" : r.why; };

test("a note is taken only as made: signed with the key, for this page, for the owner, within its minute", () => {
  const iat = T0 / 1000, good = note();
  assert.equal(read(good), "ok"); assert.equal(read(good, T0 + 59_000), "ok"); assert.equal(read(good, T0 + 60_000), "expired");
  assert.equal(read(note({}, OTHER)), "refused"); assert.equal(read(note({}, OTHER), T0 + 90_000), "refused", "a late one with a wrong signature says nothing about its time");
  for (const bad of [{ iss: "x" }, { aud: "x" }, { sub: "viewer" }, { exp: iat + HANDOVER_MAX_SEC + 1 }, { exp: iat }, { iat: iat + 30, exp: iat + 60 }, { jti: "short" }, { jti: 5 }, { iat: iat + 0.5 }]) assert.equal(read(note(bad)), "refused", JSON.stringify(bad));
  assert.equal(read(note({ iat: iat + 4, exp: iat + 60 })), "ok", "clocks may differ by a few seconds");
  const [v, p, s] = good.split("."), swapped = b64(JSON.stringify({ ...JSON.parse(Buffer.from(p, "base64url").toString()), exp: iat + 61 }));
  for (const bad of [`${v}.${swapped}.${s}`, `v2.${p}.${s}`, `${v}.${p}`, `${v}.${p}.${s}x`, `${good}.a`, "", null, 7, { a: 1 }, "v1." + "a".repeat(5000) + "." + s]) assert.equal(read(bad), "refused");
  assert.equal(handoverKey(undefined), null); assert.equal(handoverKey("abc"), null); assert.equal(handoverKey("z".repeat(64)), null); assert.equal(handoverKey(` ${KEY}\n`)!.length, 32);
});

test("a note buys one pass, the pass reads the saved planes and changes nothing, and it ends", async () => {
  let key: string | undefined = KEY, now = T0; const db = new Database(":memory:"), planes = [{ reg: TAIL, hex: "a00001" }];
  const app = express(), pass = createPlanePass({ db, key: () => key, now: () => now, secure: true }); app.set("trust proxy", true);
  app.use(ownerAccess((_q, res) => res.status(403).json({}))); app.use(pass.recognise); app.use(express.json()); pass.register(app); passReadsOf(() => planes);
  app.get("/t", trackedForVisitors, (_q, r) => { r.json({ planes }); });
  app.post("/t/:reg", trackedOwnerOnly, (_q, r) => { r.json({ planes }); });
  app.get("/reads/:reg", (q, r) => { r.json(passReads(q, { reg: q.params.reg })); });
  const srv = app.listen(0), url = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`; let ip = 1;
  const send = (h: unknown, cookie = "", origin = url, path = "/api/planeapp/handover") => fetch(url + path, { method: "POST", headers: { "content-type": "application/json", origin, "x-forwarded-for": `10.0.0.${ip++}`, ...(cookie ? { cookie } : {}) }, body: JSON.stringify({ h }) });
  const sees = async (cookie: string) => (await (await fetch(`${url}/t`, { headers: { cookie } })).text()).includes(TAIL);
  try {
    const h = note(), got = await send(h), set = got.headers.get("set-cookie") ?? "", cookie = set.split(";")[0];
    assert.equal(got.status, 204); assert.match(set, /^vt_fleet=[0-9a-f]{64};/); for (const f of [/HttpOnly/, /Secure/, /SameSite=Lax/, /Path=\//]) assert.match(set, f); assert.doesNotMatch(set, /Domain/);
    assert.ok(!JSON.stringify(db.prepare("SELECT * FROM plane_passes").all()).includes(cookie.split("=")[1]), "only a hash is stored");
    assert.equal(await sees(cookie), true); assert.equal(await sees(""), false); assert.equal(await sees(`vt_fleet=${"0".repeat(64)}`), false);
    assert.equal((await fetch(`${url}/t/${TAIL}`, { method: "POST", headers: { cookie } })).status, 403, "reading only");
    assert.equal(await (await fetch(`${url}/reads/${TAIL}`, { headers: { cookie } })).json(), true); assert.equal(await (await fetch(`${url}/reads/N9`, { headers: { cookie } })).json(), false); assert.equal(await (await fetch(`${url}/reads/${TAIL}`)).json(), false);
    // the same note again, twice at once, and from someone else's page
    const again = await send(h); assert.equal(again.status, 401); assert.deepEqual(await again.json(), { error: "refused", open: false }); assert.equal(again.headers.get("set-cookie"), null);
    const two = note(), both = await Promise.all([send(two), send(two)]); assert.deepEqual(both.map((r) => r.status).sort(), [204, 401]);
    assert.equal((await send(note(), "", "https://example.org")).status, 403); assert.equal((await fetch(`${url}/api/planeapp/handover`, { method: "POST", body: "h=1" })).status, 403);
    const late = await send(note({}, KEY, T0 - 61_000), cookie); assert.deepEqual(await late.json(), { error: "expired", open: true });
    // a new pass ends the one the phone had; signing out here ends that one
    const next = (await send(note(), cookie)).headers.get("set-cookie")!.split(";")[0]; assert.equal(await sees(cookie), false); assert.equal(await sees(next), true);
    assert.equal((await send(null, next, url, "/api/planeapp/leave")).status, 204); assert.equal(await sees(next), false);
    // thirty days, or another key, or none
    const last = (await send(note())).headers.get("set-cookie")!.split(";")[0]; now = T0 + PASS_MS - 1; assert.equal(await sees(last), true); now = T0 + PASS_MS; assert.equal(await sees(last), false); now = T0;
    key = OTHER; assert.equal(await sees(last), false); key = undefined; assert.equal(await sees(last), false); assert.equal((await send(note())).status, 503); key = KEY; assert.equal(await sees(last), true);
    const page = await fetch(`${url}/planeapp/enter`); assert.equal(page.headers.get("cache-control"), "no-store"); assert.equal(page.headers.get("referrer-policy"), "no-referrer"); assert.equal(await page.text(), ENTER_PAGE);
    ip = 200; const same = () => fetch(`${url}/api/planeapp/handover`, { method: "POST", headers: { "content-type": "application/json", origin: url, "x-forwarded-for": "10.9.9.9" }, body: "{}" });
    const codes = []; for (let i = 0; i < 22; i++) codes.push((await same()).status); assert.equal(codes[0], 401); assert.equal(codes[21], 429);
  } finally { srv.close(); }
});

test("a pass opens what the plane page reads and nothing else", () => {
  for (const p of ["/planeapp", "/planeapp/airports.json", "/planeapp/craft/fa7x.webp", "/models/fa7x.vtm", "/tiles/places.pmtiles", "/tiles/places_water.json", "/tiles/roads_us.pmtiles", "/tz/timezone_lines.json", "/api/data/boundaries", "/api/data/aircraft", "/api/data/aircraft/global", "/api/data/aircraft/tracked", "/api/data/aircraft/fleet", "/api/data/aircraft/plan/a00001", "/api/data/aircraft/filed/n1test"]) assert.equal(passOpens(p), true, p);
  for (const p of ["/api/data/aircraft/tracked/n1test", "/api/data/vessels", "/tiles/pipelines.pmtiles", "/api/data/aircraft/find", "/api/auth/me", "/api/bot/status", "/api/data/aircraft/plan/a00001/x", "/tiles/../api/bot/status", "/", "/app", "/api/planeapp"]) assert.equal(passOpens(p), false, p);
});

test("the page takes the note out of its address before it is sent, and loads nothing", () => {
  assert.ok(ENTER_PAGE.indexOf("history.replaceState") < ENTER_PAGE.indexOf("fetch(")); assert.doesNotMatch(ENTER_PAGE, /https?:|<link|<img|src=/);
});
