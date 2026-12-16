// GET /api/data/vessels/find (the map search's ship kind, 2026-12-11): a ship
// by name or MMSI from the positions the server already holds. Fixtures only.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";
import type { AddressInfo } from "node:net";
import { VESSEL_FRESH_MS } from "./liveDelta";
import {
  VESSEL_FIND_CAP, VESSEL_RECENT_MS, findVessels, parseVesselQuery, vesselFindHandler,
  type FindPos, type FindStatic, type VesselFindAnswer,
} from "./vesselFind";

const here = path.dirname(fileURLToPath(import.meta.url));
const NOW = Date.parse("2026-12-11T02:00:00Z");
const pos = (lat: number, lon: number, ageS: number, name = ""): FindPos => ({ lat, lon, name, at: NOW - ageS * 1000 });
const st = (name: string | null, shiptype: number | null = 70): FindStatic => ({ name, shiptype });

function maps() {
  const positions = new Map<string, FindPos>([
    ["366999001", pos(29.7, -94.9, 30, "MAERSK OHIO")],
    ["366999002", pos(29.6, -94.8, VESSEL_RECENT_MS / 1000 + 60, "OHIO RIVER")],   // at anchor: an old position, kept
    ["538001234", pos(51.9, 4.1, 10)],                                                // name only in the statics
    ["230111222", pos(60.1, 24.9, 20, "VIKING GRACE")],
    ["366999003", pos(30.0, -95.0, VESSEL_FRESH_MS / 1000 + 120, "OHIO STAR")],      // older than the layer's window
  ]);
  const statics = new Map<string, FindStatic>([["538001234", st("STENA OHIO", 80)], ["366999001", st(null, 71)]]);
  return { positions, statics };
}

test("query rule: a 3-40 character name fragment, a 9-digit MMSI, or its first 5-8 digits", () => {
  assert.deepEqual(parseVesselQuery("maersk"), { kind: "name", text: "MAERSK" });
  assert.deepEqual(parseVesselQuery("366999001"), { kind: "mmsi", mmsi: "366999001" });
  assert.deepEqual(parseVesselQuery("36699"), { kind: "mmsi_prefix", prefix: "36699" });
  for (const bad of ["", "ab", "1234", "1234567890", "<script>", "A".repeat(41), "%%%", null]) assert.equal(parseVesselQuery(bad), null, String(bad));
});

test("name: matches the broadcast or static name, best first; old positions are kept with their age; older than the window is counted, not returned", () => {
  const { positions, statics } = maps();
  const a = findVessels(positions, statics, parseVesselQuery("OHIO")!, "OHIO", NOW);
  assert.equal(a.matched, 4);
  assert.equal(a.left_out_older_than_window, 1);
  // a name that starts with the text first, then word matches, freshest first
  assert.deepEqual(a.rows.map((r) => r[1]), ["OHIO RIVER", "STENA OHIO", "MAERSK OHIO"]);
  const river = a.rows.find((r) => r[1] === "OHIO RIVER")!;
  assert.ok(river[5] > a.recent_s, "the anchored ship comes back with its age over the recent limit");
  assert.deepEqual(a.rows.find((r) => r[1] === "STENA OHIO"), ["538001234", "STENA OHIO", 4.1, 51.9, 80, 10]);
  assert.deepEqual(a.fields, ["mmsi", "name", "lon", "lat", "shiptype", "age_s"]);
  assert.equal(a.snapshot.held, 5);
  assert.equal(a.snapshot.fresh, 4);
  assert.equal(a.snapshot.age_s, 10);
  assert.match(a.note, /Nothing is fetched for this request\.$/);
});

test("MMSI: exact and by leading digits; no match is an empty answer with the snapshot still stated", () => {
  const { positions, statics } = maps();
  assert.deepEqual(findVessels(positions, statics, parseVesselQuery("230111222")!, "230111222", NOW).rows.map((r) => r[1]), ["VIKING GRACE"]);
  assert.equal(findVessels(positions, statics, parseVesselQuery("36699")!, "36699", NOW).returned, 2);
  const none = findVessels(positions, statics, parseVesselQuery("QUEEN MARY")!, "QUEEN MARY", NOW);
  assert.deepEqual([none.matched, none.returned, none.rows.length, none.snapshot.held], [0, 0, 0, 5]);
});

test("cap: at most VESSEL_FIND_CAP rows, freshest first among equal matches", () => {
  const positions = new Map<string, FindPos>();
  for (let i = 0; i < 300; i++) positions.set(String(366000000 + i), pos(29, -94, i, `BARGE ${i}`));
  const a = findVessels(positions, new Map(), parseVesselQuery("BARGE")!, "BARGE", NOW);
  assert.equal(a.matched, 300);
  assert.equal(a.returned, VESSEL_FIND_CAP);
  assert.equal(a.rows[0][5], 0);
});

test("the route: 400 on bad input, feed off said so, Cache-Control, no upstream request", async () => {
  const realFetch = globalThis.fetch;
  let fetches = 0;
  globalThis.fetch = (async () => { fetches += 1; throw new Error("no upstream"); }) as typeof fetch;
  const app = express();
  const { positions, statics } = maps();
  let on = true;
  app.get("/api/data/vessels/find", vesselFindHandler({ enabled: () => on, positions, statics, now: () => NOW }));
  const srv = app.listen(0);
  try {
    const base = `http://127.0.0.1:${(srv.address() as AddressInfo).port}`;
    const get = (q: string) => realFetch(`${base}/api/data/vessels/find?q=${encodeURIComponent(q)}`);
    assert.equal((await get("ab")).status, 400);
    assert.equal((await get("1234")).status, 400);
    const r = await get("viking");
    assert.equal(r.status, 200);
    assert.match(r.headers.get("cache-control") || "", /max-age=10/);
    const d = (await r.json()) as VesselFindAnswer;
    assert.equal(d.rows[0][1], "VIKING GRACE");
    on = false;
    const off = (await (await get("viking2")).json()) as { enabled: boolean };
    assert.equal(off.enabled, false);
  } finally {
    srv.close();
    globalThis.fetch = realFetch;
  }
  assert.equal(fetches, 0);
});

test("the real wiring: registered on the existing vessel maps, beside cable_ships, with no socket redial", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.match(routes, /app\.get\("\/api\/data\/vessels\/find", vesselFindHandler\(\{ enabled: vesselStreamEnabled, positions: vesselPositions, statics: vesselStatics \}\)\)/);
  // the handler is given the maps only: it cannot reach ensureVesselStream or any provider
  const src = fs.readFileSync(path.join(here, "vesselFind.ts"), "utf8");
  assert.doesNotMatch(src, /ensureVesselStream\(|fetch\(|WebSocket|aisstream\.io\/v/);
});

test("cost on a full held map (20,000 positions, the feed's hard cap in routes.ts)", () => {
  const positions = new Map<string, FindPos>();
  const statics = new Map<string, FindStatic>();
  for (let i = 0; i < 20_000; i++) {
    const mmsi = String(200000000 + i * 37);
    positions.set(mmsi, pos(-60 + (i % 120), -180 + (i % 360), i % 1500, `VESSEL ${i}`));
    if (i % 3 === 0) statics.set(mmsi, st(`MV OCEAN ${i}`, 70 + (i % 20)));
  }
  const q = parseVesselQuery("OCEAN 1")!;
  const t0 = performance.now();
  for (let k = 0; k < 20; k++) findVessels(positions, statics, q, "OCEAN 1", NOW);
  const per = (performance.now() - t0) / 20;
  const body = JSON.stringify(findVessels(positions, statics, q, "OCEAN 1", NOW));
  console.log(`[vessel-find cost] 20,000 held positions: ${per.toFixed(2)} ms/call, ${body.length} bytes`);
  assert.ok(per < 150, `${per} ms`);
});
