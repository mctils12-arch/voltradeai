// "Only for my account" (owner, 2026-12-27): the signed-in owner sees a private
// flight's filed plan, a visitor never does, and nothing kept for one reaches the
// other. Real routes and the real ownerAccess middleware; who the owner is, is
// auth.ts's check, tested in ownerAccess.test.ts, and a stand-in here.
// Run: npx tsx --test server/filedPlanOwner.test.ts
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { AddressInfo } from "node:net";
import type { Server } from "node:http";
import express from "express";
import { ownerAccess } from "./ownerAccess";
import { registerAircraftFindRoute, type FindDeps } from "./aircraftFind";
import { filedPlanFromSwim } from "./aircraftFindFiled";
import { registerFiledRoute } from "./filedRoute";
import { registerFlightPlanRoutes, ownerPlanContext, DeviationTracker, HistoryIndex, RouteDbClient, type PlanContext } from "./flightPlans";
import { registerFlightPlanHistoryRoutes } from "./flightPlanHistory";
import { PlanVersionStore } from "./flightPlanVersionStore";
import { registerProcedureRoutes } from "./procedures";
import { GlobalSnapshot } from "./globalSnapshot";
import { UpstreamGovernor } from "./adsbGovernor";
import { planHold } from "./filedPlanPrivacy";
import { SwimPlanStore, type SwimFlightMessage } from "./swimSfdps";

const here = path.dirname(fileURLToPath(import.meta.url));
const T0 = Date.UTC(2026, 11, 27, 18, 0), MIN = 60_000;
const TOKEN = "a".repeat(64), OWNER = { cookie: `session=${TOKEN}` };
const LISTED = "N843S";
const hold = planHold(() => false);
const isLadd = (_h: string | null, c: string | null) => c === LISTED;
const msg = (o: Partial<SwimFlightMessage>): SwimFlightMessage => ({
  gufi: `g-${o.callsign}`, callsign: "N12345", departure: "KCLT", arrival: "KTEB", cruiseAltFt: 41000,
  routeText: "KCLT.KILNS3.AUDII..GVE.J75.MXE..KTEB", routePoints: [], messageType: "FH",
  isAmendment: false, isCancellation: false, isCompleted: false, timestamp: T0 - MIN,
  departureTime: T0 - 30 * MIN, arrivalTime: T0 + 60 * MIN, arrivalTimeActual: false, position: null, flightStatus: "ACTIVE", ...o,
});

let server: Server, base = "", ctx: PlanContext;
before(async () => {
  const versions = new PlanVersionStore({});
  const swim = new SwimPlanStore({ onPlanContent: (p, m, now) => { versions.record(p, m, now); } });
  for (const callsign of ["N12345", LISTED, "AAL123"]) swim.upsert(msg({ callsign }), T0 - MIN);
  ctx = {
    routeDb: new RouteDbClient({ now: () => T0, batchWindowMs: 1, fetchImpl: (async () => new Response("nf", { status: 404 })) as unknown as typeof fetch }),
    history: new HistoryIndex({ now: () => T0, scan: async () => new Map() }),
    swim, versions, tracker: new DeviationTracker(), now: () => T0, recentFixes: async () => [], historyBudgetMs: 200,
    isLadd: (h, c) => isLadd(h, c), holdPlan: hold,
  };
  const find: FindDeps = {
    snapshot: new GlobalSnapshot({ now: () => T0 }), tracked: () => [], publish: () => {}, lastArchived: async () => null, now: () => T0,
    governor: new UpstreamGovernor({ now: () => T0 }),
    fetchImpl: (async () => new Response(JSON.stringify({ ac: [] }), { status: 200, headers: { "content-type": "application/json" } })) as unknown as typeof fetch,
    filedPlan: filedPlanFromSwim(() => swim, isLadd, () => T0, hold),
  } as unknown as FindDeps;
  const app = express();
  app.use(ownerAccess((req, res, next) => ((req as unknown as { cookies: { session: string } }).cookies.session === TOKEN ? next() : res.status(401).json({}))));
  registerAircraftFindRoute(app, find);
  registerFiledRoute(app, { store: () => swim, isLadd, hold, now: () => T0 });
  registerFlightPlanRoutes(app, ctx);
  registerFlightPlanHistoryRoutes(app, ctx);
  server = app.listen(0, "127.0.0.1");
  await new Promise<void>((r) => server.once("listening", () => r()));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
after(() => { server.closeAllConnections?.(); server.close(); });

const get = async (url: string, headers: Record<string, string> = {}) => {
  const r = await fetch(base + url, { headers });
  assert.equal(r.status, 200, url);
  return { cache: r.headers.get("cache-control"), text: await r.text() };
};
const urls = (cs: string) => [
  `/api/data/aircraft/find?q=${cs}`, `/api/data/aircraft/filed/${cs}`,
  `/api/data/aircraft/plan/a1b2c3?callsign=${cs}&lat=37&lon=-78&alt=41000&trk=30`, `/api/data/aircraft/plan-history/a1b2c3?callsign=${cs}`,
];
const PLAN = /KTEB|Teterboro|AUDII|MXE/;

test("the owner sees a private flight's plan, a visitor does not, whoever asks first and at the same moment", async () => {
  for (const url of urls("N12345")) {
    for (const order of [["owner", "visitor", "owner", "visitor"], ["visitor", "owner", "visitor"]]) {
      for (const who of order) {
        const a = await get(url, who === "owner" ? OWNER : {});
        if (who === "owner") assert.match(a.text, PLAN, `owner ${url}`); else assert.doesNotMatch(a.text, PLAN, `visitor ${url}`);
        assert.equal(a.cache, "no-store", url);
      }
    }
    const both = await Promise.all(Array.from({ length: 12 }, (_, i) => get(url, i % 2 ? OWNER : {})));
    both.forEach((a, i) => (i % 2 ? assert.match(a.text, PLAN) : assert.doesNotMatch(a.text, PLAN, `visitor beside the owner ${url}`)));
  }
});

test("a listed aircraft stays hidden for the owner too, and an airline flight is open to all", async () => {
  for (const url of urls(LISTED)) assert.doesNotMatch((await get(url, OWNER)).text, PLAN, url);
  for (const url of urls("AAL123")) { assert.match((await get(url)).text, PLAN, url); assert.match((await get(url, OWNER)).text, PLAN, url); }
});

test("a session that is not the owner's is a visitor's", async () => {
  for (const cookie of [`session=${"b".repeat(64)}`, "session=owner", "owner=true"]) {
    for (const url of urls("N12345")) assert.doesNotMatch((await get(url, { cookie })).text, PLAN, url);
  }
});

test("what the tracker remembers for the owner never reaches a visitor's answer", async () => {
  const url = urls("N12345")[2];
  await get(url, OWNER);
  const t = ownerPlanContext(ctx).tracker.forCallsign("N12345");
  assert.equal(t.length, 1, "the owner's own tracker follows the plan");
  ownerPlanContext(ctx).tracker.addEvent(t[0], "PLAN_AMENDED", "destination KTEB→KHPN", T0);
  assert.match((await get(url, OWNER)).text, /KHPN/);
  assert.doesNotMatch((await get(url)).text, /KHPN|KTEB/);
  assert.equal(ownerPlanContext(ctx), ownerPlanContext(ctx), "one owner context, not one a request");
});

test("procedures: the plan reader is given the request, and answers are not kept", async () => {
  const src = fs.readFileSync(path.join(here, "procedures.ts"), "utf8");
  assert.match(src, /ctx\(\)\.filedPlan\(cs, req\);\n\s+res\.set\("Cache-Control", "no-store"\)/);
  assert.equal(typeof registerProcedureRoutes, "function");
  // index.ts recognises the owner before any route is registered
  const index = fs.readFileSync(path.join(here, "index.ts"), "utf8");
  assert.ok(index.indexOf("app.use(ownerAccess(requireOwner))") > 0 && index.indexOf("app.use(ownerAccess(requireOwner))") < index.indexOf("registerRoutes("));
});
