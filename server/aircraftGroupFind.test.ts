// GET /api/data/aircraft/group ("Take me there" on an airline, 2026-12-10):
// a callsign prefix over the worldwide snapshot the server already holds.
// Fixtures only; no network.
import { test } from "node:test";
import assert from "node:assert/strict";
import express from "express";
import type { AddressInfo } from "node:net";
import { GlobalSnapshot, type SnapRow } from "./globalSnapshot";
import {
  GROUP_MAX_POSITION_AGE_MS, GROUP_ROW_CAP, findGroup, parseGroupPrefix, registerAircraftGroupRoute, type GroupAnswer,
} from "./aircraftGroupFind";
import { registerGlobalAircraftRoutes } from "./globalAircraft";
import { publishFixes } from "./aircraftFixBus";

const NOW = Date.parse("2026-12-10T22:00:00Z");
const row = (hex: string, callsign: string | null, lat: number, lon: number, ageS = 10, src = "adsblol"): SnapRow => ({
  hex, lat, lon, altFt: 35000, gsKt: 450, trk: 90, callsign, type: "B738", cat: "A3", gnd: false, reg: null,
  src, via: "sweep-type", seenAt: NOW - ageS * 1000,
});
const info = (n: number) => ({ rows: n, lastIngestAt: NOW - 3000 });

test("prefix validation: 2-4 letters or digits, upper-cased", () => {
  assert.equal(parseGroupPrefix("aal"), "AAL");
  assert.equal(parseGroupPrefix(" UPS "), "UPS");
  for (const bad of ["", "A", "AALXX", "AA L", "A*", "../", "ÅAL", null, undefined]) assert.equal(parseGroupPrefix(bad), null, String(bad));
});

test("match: fresh rows of the prefix come back with honest counts; stale ones are left out and counted", () => {
  const rows = [
    row("a1", "AAL100", 40.7, -74.0), row("a2", "AAL200 ", 51.47, -0.45, 30, "adsbfi"), row("a3", "aal300", 35.5, 139.8),
    row("a4", "AAL400", 33.9, -118.4, GROUP_MAX_POSITION_AGE_MS / 1000 + 1), // older than the limit
    row("u1", "UAL1", 41.9, -87.6), row("n1", null, 0, 0),
  ];
  const a = findGroup(rows, "AAL", NOW, info(rows.length));
  assert.equal(a.matched, 4);
  assert.equal(a.left_out_stale, 1);
  assert.equal(a.matched_fresh, 3);
  assert.equal(a.returned, 3);
  assert.equal(a.sampled, false);
  assert.deepEqual(a.sources, { adsblol: 2, adsbfi: 1 });
  assert.deepEqual(a.fields, ["lon", "lat", "callsign", "age_s"]);
  assert.deepEqual(a.rows[1], [-0.45, 51.47, "AAL200", 30]);
  assert.equal(a.snapshot.state, "live");
  assert.equal(a.snapshot.rows, 6);
  assert.equal(a.snapshot.age_s, 3);
  assert.equal(a.max_position_age_s, 120);
});

test("no match: zero rows, the snapshot's size and age still stated", () => {
  const a = findGroup([row("u1", "UAL1", 41.9, -87.6)], "BAW", NOW, info(1));
  assert.deepEqual([a.matched, a.matched_fresh, a.returned, a.rows.length], [0, 0, 0, 0]);
  assert.equal(a.snapshot.rows, 1);
  assert.equal(a.snapshot.state, "live");
});

test("empty and old snapshot: said so with the age, nothing fetched", () => {
  const e = findGroup([], "AAL", NOW, { rows: 0, lastIngestAt: 0 });
  assert.equal(e.snapshot.state, "empty");
  assert.equal(e.snapshot.age_s, null);
  assert.match(e.snapshot.note ?? "", /no worldwide aircraft snapshot.*Nothing was fetched/);
  const o = findGroup([row("a1", "AAL1", 40, -74, 100)], "AAL", NOW, { rows: 1, lastIngestAt: NOW - 20 * 60_000 });
  assert.equal(o.snapshot.state, "old");
  assert.equal(o.snapshot.age_s, 1200);
  assert.match(o.snapshot.note ?? "", /not changed for 20 min/);
});

test("cap: a larger match is an EVEN sample of the cap, and says so", () => {
  const rows: SnapRow[] = [];
  // 2,000 over the US, 1,000 over Europe: the sample keeps the 2:1 split
  for (let i = 0; i < 3000; i++) {
    const us = i % 3 !== 2;
    rows.push(row(`h${String(i).padStart(5, "0")}`, `AAL${i}`, us ? 38 + (i % 7) : 50 + (i % 5), us ? -95 + (i % 11) : 5 + (i % 9)));
  }
  const a = findGroup(rows, "AAL", NOW, info(rows.length));
  assert.equal(a.matched_fresh, 3000);
  assert.equal(a.returned, GROUP_ROW_CAP);
  assert.equal(a.cap, GROUP_ROW_CAP);
  assert.equal(a.sampled, true);
  const us = a.rows.filter((r) => r[0] < -50).length;
  assert.ok(Math.abs(us / a.returned - 2 / 3) < 0.02, `even sample keeps the split (${us}/${a.returned})`);
});

async function serve(snapshot: GlobalSnapshot, fn: (base: string) => Promise<void>) {
  const app = express();
  registerAircraftGroupRoute(app, { snapshot, now: () => NOW });
  const srv = app.listen(0);
  try { await fn(`http://127.0.0.1:${(srv.address() as AddressInfo).port}`); } finally { srv.close(); }
}

test("every request runs the provider compliance check the worldwide route runs, a refused one included", async () => {
  const snap = new GlobalSnapshot();
  let ticks = 0;
  const app = express();
  registerAircraftGroupRoute(app, { snapshot: snap, now: () => NOW, onRequest: () => { ticks++; } });
  const srv = app.listen(0);
  try {
    const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
    assert.equal((await fetch(`${base}/api/data/aircraft/group?prefix=AAL`)).status, 200);
    assert.equal(ticks, 1);
    assert.equal((await fetch(`${base}/api/data/aircraft/group?prefix=*`)).status, 400);
    assert.equal(ticks, 2);
  } finally { srv.close(); }
});

test("route: 400 on a bad prefix; Cache-Control; one body per prefix and snapshot version", async () => {
  const snap = new GlobalSnapshot();
  snap.ingest({ provider: "adsblol", origin: "sweep-type", fetchedAt: NOW, upstreamNowMs: NOW, aircraft: [
    { icao24: "abc123", callsign: "AAL1", lat: 40, lon: -74, altitude_m: 10000, on_ground: false, velocity_ms: 200, heading: 1, seen_pos: 1 } as never,
  ] }, NOW);
  await serve(snap, async (base) => {
    assert.equal((await fetch(`${base}/api/data/aircraft/group?prefix=A*`)).status, 400);
    assert.equal((await fetch(`${base}/api/data/aircraft/group`)).status, 400);
    const r = await fetch(`${base}/api/data/aircraft/group?prefix=aal`);
    assert.equal(r.status, 200);
    assert.match(r.headers.get("cache-control") || "", /max-age=10/);
    const d = (await r.json()) as GroupAnswer;
    assert.equal(d.prefix, "AAL");
    assert.equal(d.matched_fresh, 1);
    assert.deepEqual(d.rows[0].slice(0, 3), [-74, 40, "AAL1"]);
  });
});

test("wired into the worldwide routes: answers from the snapshot with ZERO upstream requests", async () => {
  let calls = 0;
  const app = express();
  const h = registerGlobalAircraftRoutes(app, {
    env: { GLOBAL_SWEEP_ENABLED: "0" } as NodeJS.ProcessEnv,
    fetchImpl: (async () => { calls++; throw new Error("no network in tests"); }) as unknown as typeof fetch,
    sites: [], readFree: () => 50 * 1_073_741_824,
  });
  const srv = app.listen(0);
  try {
    const now = Date.now();
    publishFixes({ provider: "adsblol", origin: "sweep-type", fetchedAt: now, upstreamNowMs: now, aircraft: [
      { icao24: "ab0001", callsign: "DLH400", lat: 50.03, lon: 8.57, altitude_m: 11000, on_ground: false, velocity_ms: 230, heading: 270, seen_pos: 1 } as never,
    ] });
    const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
    const d = (await (await fetch(`${base}/api/data/aircraft/group?prefix=DLH`)).json()) as GroupAnswer;
    assert.equal(d.matched_fresh, 1);
    assert.equal(d.snapshot.state, "live");
    // the failover sweep's demand mark is set only by /global — never by this route
    assert.equal((h.sweepFailover.status(now) as { last_demand_at?: unknown }).last_demand_at ?? null, null);
  } finally {
    h.stop();
    srv.close();
  }
  assert.equal(calls, 0);
});

test("cost on a snapshot the size of the real one (25,000 rows): one pass, measured", () => {
  const rows: SnapRow[] = [];
  const prefixes = ["AAL", "UAL", "DAL", "SWA", "BAW", "DLH", "UAE", "FDX", "UPS", "RYR", "EZY", "CES"];
  for (let i = 0; i < 25_000; i++) {
    rows.push(row(`r${i}`, `${prefixes[i % prefixes.length]}${i}`, -60 + (i % 120), -180 + (i % 360), i % 200));
  }
  const t0 = performance.now();
  let n = 0;
  for (let k = 0; k < 20; k++) n += findGroup(rows, "AAL", NOW, info(rows.length)).returned;
  const perCall = (performance.now() - t0) / 20;
  const body = JSON.stringify(findGroup(rows, "AAL", NOW, info(rows.length)));
  console.log(`[group-find cost] 25,000-row snapshot: ${perCall.toFixed(2)} ms/call, ${n / 20} rows returned, ${body.length} bytes`);
  assert.ok(perCall < 100, `${perCall} ms`);
});
