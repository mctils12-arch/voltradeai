// The map's fleet tool, server side, on a throwaway database. Every tail number here is made up.
// Run: npx tsx --test server/accountFleet.test.ts
import { test, type TestContext } from "node:test";
import assert from "node:assert/strict";
import type { AddressInfo } from "node:net";
import Database from "better-sqlite3";
import express from "express";
import { FLEET_CAP, registerAccountFleetRoutes, type FleetPlane } from "./accountFleet";
import type { AircraftLiveLookup } from "./globalAircraft";
import { addTracked, removeTracked, type TrackedPlane } from "./trackedPlanes";

const T = 1_800_000_000_000;
type Row = NonNullable<ReturnType<AircraftLiveLookup["byHex"]>>;
const flying = (hex: string, reg: string): Row => ({ row: { hex, reg, callsign: reg, type: "C172", lat: 35.2, lon: -80.9, altFt: 4000, gnd: false, gsKt: 110, trk: 90, src: "test", seenAt: T - 5000 } } as unknown as Row);

async function site(t: TestContext, o: { live?: boolean } = {}) {
  const db = new Database(":memory:");
  let ownerList: TrackedPlane[] = [{ reg: "N901FLT", hex: "a00001", added_at: 1, last_seen: T - 60_000, last_pos: { la: 40, lo: -75, t: T - 60_000 } } as unknown as TrackedPlane];
  const HEX: Record<string, string> = { N902FLT: "a00002", N903FLT: "a00003" };
  const app = express();
  registerAccountFleetRoutes(app, {
    db, now: () => T,
    accountOf: (r) => { const id = Number(r.headers["x-user"]); return id ? { id, email: `u${id}@example.com`, role: id === 1 ? "owner" : "user" } : null; },
    isOwner: (r) => r.headers["x-user"] === "1",
    tracked: {
      list: () => ownerList,
      add: (reg) => { const n = addTracked({ planes: ownerList } as never, reg); if (!n) return false; ownerList = n.planes; return true; },
      remove: (reg) => { const n = removeTracked({ planes: ownerList } as never, reg); if (n) ownerList = n.planes; },
    },
    live: () => (o.live === false ? null : { byHex: (h: string) => (h === "a00002" ? flying(h, "N902FLT") : null), byReg: () => null } as unknown as AircraftLiveLookup),
    hexOf: (reg) => HEX[reg] ?? null,
  });
  const srv = app.listen(0, "127.0.0.1");
  await new Promise((r) => srv.once("listening", r));
  const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}/api/account/fleet`;
  const ask = async (who: number | null, method = "GET", tail = "") => {
    const r = await fetch(base + (tail && `/${tail}`), { method, headers: who ? { "x-user": String(who) } : {} });
    return { status: r.status, cache: r.headers.get("cache-control"), body: await r.json() as { planes: FleetPlane[]; count: number; cap: number; tracked_all_day: boolean; error?: string } };
  };
  t.after(() => { srv.closeAllConnections(); srv.close(); db.close(); });
  return { ask, owner: () => ownerList.map((p) => p.reg) };
}
const tails = (r: { body: { planes: FleetPlane[] } }) => r.body.planes.map((p) => p.reg);

test("signed out gets nothing, and no answer is kept by a cache", async (t) => {
  const s = await site(t);
  for (const m of ["GET", "POST", "DELETE"]) assert.equal((await s.ask(null, m, m === "GET" ? "" : "N902FLT")).status, 401);
  assert.equal((await s.ask(2)).cache, "no-store");
});

test("each account has its own list, and adding twice keeps one", async (t) => {
  const s = await site(t);
  assert.deepEqual(tails(await s.ask(2)), []);
  assert.deepEqual(tails(await s.ask(2, "POST", "n902flt")), ["N902FLT"]);
  assert.deepEqual(tails(await s.ask(2, "POST", "N902FLT")), ["N902FLT"]);
  assert.deepEqual(tails(await s.ask(3)), []);
  assert.deepEqual(tails(await s.ask(3, "DELETE", "N902FLT")), []);
  assert.deepEqual(tails(await s.ask(2)), ["N902FLT"], "another account's delete changes nothing here");
  assert.deepEqual(tails(await s.ask(2, "DELETE", "N902FLT")), []);
});

test("the owner's fleet is the list tracked all day: one list, and others can't see or change it", async (t) => {
  const s = await site(t);
  const mine = await s.ask(1, "POST", "N902FLT");
  assert.deepEqual(tails(mine), ["N901FLT", "N902FLT"]);
  assert.equal(mine.body.tracked_all_day, true);
  assert.deepEqual(s.owner(), ["N901FLT", "N902FLT"]);
  assert.equal(mine.body.planes[0].last_seen, T - 60_000);
  assert.deepEqual(mine.body.planes[0].last_pos, { la: 40, lo: -75 });
  await s.ask(2, "DELETE", "N901FLT");
  assert.deepEqual(tails(await s.ask(2)), []);
  assert.deepEqual(s.owner(), ["N901FLT", "N902FLT"]);
});

test("a plane heard now has its place; one not heard says so, and so does every plane when the feed is down", async (t) => {
  const s = await site(t);
  await s.ask(2, "POST", "N902FLT"); await s.ask(2, "POST", "N903FLT"); await s.ask(2, "POST", "N904FLT");
  const [up, quiet, unknown] = (await s.ask(2)).body.planes;
  assert.equal(up.live?.lat, 35.2); assert.equal(up.type, "C172"); assert.equal(up.live?.on_ground, false);
  assert.equal(quiet.live, null); assert.equal(quiet.hex, "a00003");
  assert.equal(unknown.hex, null); assert.equal(unknown.live, null);
  const down = await site(t, { live: false });
  await down.ask(2, "POST", "N902FLT");
  assert.equal((await down.ask(2)).body.planes[0].live, null);
});

test("a full fleet and something that isn't a tail number are refused in plain words", async (t) => {
  const s = await site(t);
  for (let i = 0; i < FLEET_CAP; i++) assert.equal((await s.ask(2, "POST", `N9${10 + i}FLT`)).status, 200);
  const over = await s.ask(2, "POST", "N999FLT");
  assert.equal(over.status, 409); assert.match(over.body.error ?? "", /full/);
  assert.equal((await s.ask(2, "POST", "N910FLT")).status, 200, "one already there is not a new one");
  assert.equal((await s.ask(2)).body.count, FLEET_CAP);
  assert.equal((await s.ask(2, "POST", "!!")).status, 400);
});
