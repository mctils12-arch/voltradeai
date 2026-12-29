// The 24/7 tracked list goes to the signed-in owner and to nobody else (trackedAccess.ts).
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import type { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import express from "express";
import { ownerAccess } from "./ownerAccess";
import { trackedForVisitors, trackedOwnerOnly } from "./trackedAccess";
import { registerAircraftTrackDataRoutes } from "./aircraftTrackData";

const here = path.dirname(fileURLToPath(import.meta.url));
const OWNER = "a".repeat(64), OTHER = "b".repeat(64), TAIL = "N1TEST";

test("a visitor and another signed-in account get an empty list that says why, and can change nothing", async () => {
  let planes = [{ reg: TAIL, added_at: 0 }];
  const app = express();
  // the same rule as index.ts, with auth.ts's answer stood in for: only this session is the owner's
  app.use(ownerAccess((req, res, next) => { if ((req as unknown as { cookies: { session: string } }).cookies.session === OWNER) next(); else res.status(403).json({}); }));
  app.get("/t", trackedForVisitors, (_q, r) => { r.json({ planes }); });
  app.post("/t/:reg", trackedOwnerOnly, (q, r) => { planes = [...planes, { reg: String(q.params.reg), added_at: 1 }]; r.json({ planes }); });
  app.delete("/t/:reg", trackedOwnerOnly, (_q, r) => { planes = []; r.json({ planes }); });
  registerAircraftTrackDataRoutes(app, { baseDir: fs.mkdtempSync("/tmp/vt-tracked-access-"), live: () => null, tracked: () => planes as never, faaByReg: () => null });
  const srv = app.listen(0), url = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
  const ask = async (p: string, method = "GET", session?: string) => {
    const r = await fetch(url + p, { method, headers: session ? { cookie: `session=${session}` } : {} });
    return { status: r.status, cache: r.headers.get("cache-control"), text: await r.text() };
  };
  try {
    for (const who of [undefined, OTHER]) {
      const got = await ask("/t", "GET", who);
      assert.equal(got.status, 200); assert.equal(got.cache, "no-store"); assert.ok(!got.text.includes(TAIL));
      const body = JSON.parse(got.text) as { planes: unknown[]; owner_only: boolean };
      assert.deepEqual(body.planes, []); assert.equal(body.owner_only, true);
      for (const method of ["POST", "DELETE"]) { const no = await ask(`/t/${TAIL}`, method, who); assert.equal(no.status, 403); assert.ok(!no.text.includes(TAIL)); }
      assert.equal(planes.length, 1, "nothing was added or removed");
      const fleet = await ask("/api/data/aircraft/fleet", "GET", who);
      assert.equal(fleet.status, 200); assert.equal(fleet.cache, "no-store"); assert.ok(!fleet.text.includes(TAIL));
      assert.equal((JSON.parse(fleet.text) as { count: number }).count, 0);
      const named = await ask(`/api/data/aircraft/fleet?tails=${TAIL}`, "GET", who);
      assert.equal((JSON.parse(named.text) as { aircraft: { tracked: unknown }[] }).aircraft[0].tracked, null, "not even by name");
    }
    assert.ok((await ask("/t", "GET", OWNER)).text.includes(TAIL));
    assert.ok((await ask("/api/data/aircraft/fleet", "GET", OWNER)).text.includes(TAIL));
    assert.ok((await ask("/t/N2TEST", "POST", OWNER)).text.includes("N2TEST"));
    assert.equal((await ask("/t/N2TEST", "DELETE", OWNER)).status, 200);
  } finally { srv.close(); }
});

test("wiring: every tracked route in routes.ts asks who it is, and the poller and its log do not", () => {
  const src = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.ok(src.includes('app.get("/api/data/aircraft/tracked", trackedForVisitors,'));
  assert.ok(src.includes('app.post("/api/data/aircraft/tracked/:reg", trackedOwnerOnly,'));
  assert.ok(src.includes('app.delete("/api/data/aircraft/tracked/:reg", trackedOwnerOnly,'));
  assert.ok(src.includes("startTrackedPlaneLog({ tracked: () => trackedPoller.getRegistry().planes })"), "tracking reads the registry itself");
  assert.match(fs.readFileSync(path.join(here, "aircraftFind.ts"), "utf8"), /owner \? out : \{ \.\.\.out, tracked: null \}/);
});
