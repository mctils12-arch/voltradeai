import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {
  mapBarentsWatch, norwayKeys, startNorwayAis, BARENTSWATCH_ATTRIBUTION, BARENTSWATCH_LATEST_URL,
  BARENTSWATCH_TOKEN_URL, NORWAY_FIRST_WINDOW_MS, NORWAY_OVERLAP_MS, NORWAY_POLL_MS,
} from "./aisNorway";
import type { AisFix } from "./aisFeed";

const T0 = Date.UTC(2026, 11, 27, 22, 0, 0);
const iso = (ms: number): string => new Date(ms).toISOString();
/** the documented field names of /v1/latest/combined */
const row = (over: Record<string, unknown> = {}) => ({
  mmsi: 257123456, name: "NORDLYS ", latitude: 63.25, longitude: 10.5, speedOverGround: 12.3, courseOverGround: 45.5,
  trueHeading: 44, rateOfTurn: 0, navigationalStatus: 0, shipType: 60, destination: "BERGEN", msgtime: iso(T0 - 30_000), ...over,
});

test("a row becomes a fix, with its own broadcast time", () => {
  assert.deepEqual(mapBarentsWatch([row()], T0), [{
    mmsi: "257123456", lat: 63.25, lon: 10.5, sog: 12.3, cog: 45.5, name: "NORDLYS", shiptype: 60,
    destination: "BERGEN", navStatus: 0, at: T0 / 1000 - 30,
  }]);
});

test("a time with a +00:00 offset reads the same", () => {
  assert.equal(mapBarentsWatch([row({ msgtime: "2026-12-27T21:59:00+00:00" })], T0)[0].at, T0 / 1000 - 60);
});

test("what is not available is null; what has no usable position or time is dropped", () => {
  const [f] = mapBarentsWatch([row({ name: null, speedOverGround: null, courseOverGround: 360, navigationalStatus: 15, shipType: 0, destination: "" })], T0);
  assert.deepEqual([f.name, f.sog, f.cog, f.navStatus, f.shiptype, f.destination], [null, null, null, null, null, null]);
  assert.equal(mapBarentsWatch([row({ speedOverGround: 102.3 })], T0)[0].sog, null);
  for (const bad of [{ latitude: null }, { latitude: 91, longitude: 181 }, { msgtime: "soon" }, { msgtime: undefined },
    { msgtime: iso(T0 + 3_600_000) }, { mmsi: 2573345 }, { mmsi: 992576001 }, { mmsi: 111257001 }, { mmsi: "x" }]) {
    assert.deepEqual(mapBarentsWatch([row(bad)], T0), [], JSON.stringify(bad));
  }
  assert.throws(() => mapBarentsWatch({ message: "x" }, T0), /not a list/);
});

test("both keys are needed, and without them nothing is requested", async () => {
  assert.equal(norwayKeys({}), null);
  assert.equal(norwayKeys({ BARENTSWATCH_CLIENT_ID: "a" }), null);
  assert.deepEqual(norwayKeys({ BARENTSWATCH_CLIENT_ID: " a ", BARENTSWATCH_CLIENT_SECRET: "b" }), { id: "a", secret: "b" });
  let calls = 0;
  const f = startNorwayAis({ keys: null, onFixes: () => {}, fetchImpl: (async () => { calls++; return new Response("[]"); }) as typeof fetch });
  await f.poll();
  assert.equal(calls, 0);
  assert.equal(f.status().status, "awaiting_key");
});

function rig(answer: (url: string, init: RequestInit) => Response) {
  const calls: { url: string; init: RequestInit }[] = [], got: AisFix[][] = [], logs: string[] = [];
  const clock = { ms: T0 };
  const feed = startNorwayAis({
    keys: { id: "me@example.com:site", secret: "s3cret&x" }, onFixes: (f) => got.push(f), now: () => clock.ms, log: (m) => logs.push(m),
    fetchImpl: (async (u: string, init: RequestInit) => { calls.push({ url: String(u), init }); return answer(String(u), init); }) as unknown as typeof fetch,
  });
  return { feed, calls, got, logs, clock, settle: () => new Promise((r) => setImmediate(r)) };
}
const json = (v: unknown, status = 200) => new Response(JSON.stringify(v), { status });

test("signs in once, then asks only for ships heard since the last answer", async () => {
  const r = rig((u) => (u === BARENTSWATCH_TOKEN_URL ? json({ access_token: "tok", expires_in: 3600 }) : json([row()])));
  await r.settle(); await r.settle(); await r.settle();
  r.feed.stop();
  assert.equal(r.calls.length, 2);
  const form = new URLSearchParams(String(r.calls[0].init.body));
  assert.deepEqual(Object.fromEntries(form), { grant_type: "client_credentials", scope: "ais", client_id: "me@example.com:site", client_secret: "s3cret&x" });
  const first = new URL(r.calls[1].url);
  assert.equal(first.origin + first.pathname, BARENTSWATCH_LATEST_URL);
  assert.equal(first.searchParams.get("since"), iso(T0 - NORWAY_FIRST_WINDOW_MS));
  assert.equal(first.searchParams.get("modelType"), "Full");
  assert.equal((r.calls[1].init.headers as Record<string, string>).Authorization, "Bearer tok");
  assert.equal(r.got[0].length, 1);
  assert.deepEqual([r.feed.status().status, r.feed.status().count], ["ok", 1]);

  r.clock.ms += NORWAY_POLL_MS;
  await r.feed.poll();
  assert.equal(r.calls.length, 3, "the token is used again");
  assert.equal(new URL(r.calls[2].url).searchParams.get("since"), iso(T0 - 30_000 - NORWAY_OVERLAP_MS));
  r.clock.ms += 3_600_000;
  await r.feed.poll();
  assert.equal(r.calls[3].url, BARENTSWATCH_TOKEN_URL, "an expired token is replaced");
});

test("a refusal is an error that names the step, never the secret, and recovers", async () => {
  let mode: "bad-key" | "denied" | "ok" | "empty" = "bad-key";
  const r = rig((u) => {
    if (u === BARENTSWATCH_TOKEN_URL) return mode === "bad-key" ? json({ error: "invalid_client s3cret&x" }, 400) : json({ access_token: "tok", expires_in: 3600 });
    return mode === "denied" ? json({}, 401) : json(mode === "empty" ? [] : [row({ msgtime: iso(r.clock.ms - 1000) })]);
  });
  await r.settle(); await r.settle(); await r.settle();
  r.feed.stop();
  assert.equal(r.feed.status().status, "error");
  assert.match(r.feed.status().error!, /sign-in 400: check BARENTSWATCH_CLIENT_ID/);
  mode = "denied"; await r.feed.poll();
  assert.match(r.feed.status().error!, /ships 401/);
  const before = r.calls.length;
  mode = "ok"; await r.feed.poll();
  assert.equal(r.calls[before].url, BARENTSWATCH_TOKEN_URL, "a denied token is not used again");
  assert.equal(r.feed.status().status, "ok");
  assert.equal(r.feed.status().error, undefined);
  assert.equal(r.logs.length, 2, "one line for the outage, one for the recovery");
  assert.doesNotMatch(JSON.stringify([r.logs, r.feed.status()]), /s3cret|example\.com/);
  // answering with no ships is not "ok"
  mode = "empty"; r.clock.ms += NORWAY_FIRST_WINDOW_MS + 60_000; await r.feed.poll();
  assert.equal(r.feed.status().status, "error");
  assert.match(r.feed.status().error!, /no ships/);
});

test("wired: polled by the server alone, guarded, bounded and credited", () => {
  const root = path.join(import.meta.dirname, "..");
  const routes = fs.readFileSync(path.join(root, "server/routes.ts"), "utf8");
  assert.equal(routes.match(/startNorwayAis\(/g)?.length, 1, "one connection however many visitors");
  assert.match(routes, /const norwayAis = startNorwayAis\(\{\s*keys: norwayKeys\(\)/);
  const body = routes.slice(routes.indexOf("const norwayAis = startNorwayAis("), routes.indexOf("const regionalVesselSources"));
  assert.match(body, /newerVesselFix\(vesselPositions\.get\(f\.mmsi\)\?\.at, f\.at \* 1000\)/);
  assert.match(body, /boundVesselMaps\(\)/);
  assert.match(routes, /key: "barentswatch-ais"/);
  assert.doesNotMatch(routes, /norwayAis\.poll/);
  const credits = JSON.parse(fs.readFileSync(path.join(root, "datacore/attributions.json"), "utf8"));
  const c = credits.sources.find((s: { id: string }) => s.id === "barentswatch-ais");
  assert.equal(c?.credit, BARENTSWATCH_ATTRIBUTION);
  assert.equal(c?.commercial_ok, true);
});
