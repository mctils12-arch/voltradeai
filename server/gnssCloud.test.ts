// GPS interference cloud (Map Master Prompt Part 19.3): the altitude-banded
// split of replayGnss.ts's cells. Real hour files in a temp archive: the band
// edges are the gate-2 root's, a fix without an altitude is in no band, one
// aircraft is counted once per (cell, band), the cap is reported, `at`
// defaults to now, and the route is served.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import {
  buildGnssBandsAt, gnssBandsAnswer, registerReplayGnssRoute, _clearGnssCaches, _clearGnssBandCache,
  GNSS_CLOUD_MAX_SLABS, GNSS_BAND_EDGES_M, GNSS_DEFAULT_SPAN_SEC, type GnssAtQuery,
} from "./replayGnss";
import { LOW_ALT_MAX_M, MID_ALT_MAX_M } from "./gnssIntegrityQuery";

const NOW_MS = Date.UTC(2026, 11, 5, 12, 30);
const NOW = NOW_MS / 1000;
const H = 3600;
const hourName = (sec: number) => new Date(sec * 1000).toISOString().slice(0, 13).replace("T", "-");
const tmpBase = () => fs.mkdtempSync(path.join(os.tmpdir(), "gnsscloud-"));
type Row = Record<string, unknown>;
function writeHour(base: string, hourSec: number, rows: Row[]): void {
  fs.mkdirSync(path.join(base, "aircraft"), { recursive: true });
  fs.writeFileSync(path.join(base, "aircraft", `${hourName(hourSec)}.jsonl`), rows.map((r) => JSON.stringify(r)).join("\n") + "\n");
}
const row = (over: Row): Row => ({ t: 0, i: "aaaaaa", la: 54.6, lo: 20.2, al: 10000, ni: 8, pt: "adsb_icao", ...over });
const WORLD = { minLon: -180, minLat: -90, maxLon: 180, maxLat: 90 };
const at = NOW - 2 * H + 1800;
function q(over: Partial<GnssAtQuery> = {}): GnssAtQuery {
  return { atSec: at, spanSec: GNSS_DEFAULT_SPAN_SEC, bbox: WORLD, zoom: 5, cellDeg: 0.5, ...over };
}
const deps = (base: string) => ({ baseDir: base, nowMs: NOW_MS, coldSource: null });
const reset = () => { _clearGnssCaches(); _clearGnssBandCache(); };

test("band edges are the gate-2 root's split, drawn up to FL450", () => {
  assert.deepEqual(GNSS_BAND_EDGES_M.map((e) => e[1]).slice(0, 2), [LOW_ALT_MAX_M, MID_ALT_MAX_M]);
  assert.equal(GNSS_BAND_EDGES_M[0][0], 0);
  assert.equal(GNSS_BAND_EDGES_M[2][1], 13700);
});

test("fixes split into low / mid / cruise slabs in the same cell; no altitude means no band", async () => {
  reset();
  const base = tmpBase();
  writeHour(base, Math.floor(at / H) * H, [
    row({ t: at - 60, i: "a1", al: 1000, ni: 0 }),
    row({ t: at - 50, i: "a2", al: 1000, ni: 8 }),
    row({ t: at - 40, i: "a3", al: 5000, ni: 0 }),
    row({ t: at - 30, i: "a4", al: 11000, ni: 8 }),
    row({ t: at - 20, i: "a4", al: 11000, ni: 8 }),   // same aircraft, same slab: counted once
    row({ t: at - 10, i: "a5", al: undefined, ni: 0 }), // no altitude: in no band, but counted as a fix
    row({ t: at - 10, i: "a6", al: 9000, ni: 0, g: true }), // on the ground: excluded by the row rules
    row({ t: at - 5000, i: "a7", al: 1000, ni: 0 }),   // before the span
  ]);
  const a = await buildGnssBandsAt(q(), deps(base));
  assert.equal(a.layer, "gnss_cloud");
  assert.equal(a.kind, "raw");
  assert.equal(a.status, "ok");
  const byBand = new Map(a.cells.map((c) => [c[2], c]));
  assert.deepEqual(byBand.get(0)!.slice(3), [2, 1, 2, 1], "low: 2 fixes, 1 NIC 0, 2 aircraft, 1 NIC 0 aircraft");
  assert.deepEqual(byBand.get(1)!.slice(3), [1, 1, 1, 1]);
  assert.deepEqual(byBand.get(2)!.slice(3), [2, 0, 1, 0]);
  assert.equal(a.cells.length, 3);
  assert.equal(a.fixes, 6);
  assert.equal(a.fixes_without_altitude, 1);
  assert.match(a.note, /1 fixes carried no altitude/);
  assert.equal(a.cells[0][2], 0, "sorted by NIC 0 aircraft first");
});

test("a missing hour is 'missing', never an empty clean sky", async () => {
  reset();
  const a = await buildGnssBandsAt(q(), deps(tmpBase()));
  assert.equal(a.status, "missing");
  assert.equal(a.cells.length, 0);
});

test("slabs are capped and the cut is reported", async () => {
  reset();
  const base = tmpBase();
  const rows: Row[] = [];
  for (let k = 0; k < GNSS_CLOUD_MAX_SLABS + 10; k++) {
    rows.push(row({ t: at - 30, i: `x${k}`, la: -80 + (k % 300) * 0.5, lo: -170 + Math.floor(k / 300) * 0.5, al: 1000 }));
  }
  writeHour(base, Math.floor(at / H) * H, rows);
  const a = await buildGnssBandsAt(q(), deps(base));
  assert.equal(a.capped, true);
  assert.equal(a.cells.length, GNSS_CLOUD_MAX_SLABS);
  assert.equal(a.cells_total, GNSS_CLOUD_MAX_SLABS + 10);
  assert.match(a.note, /showing the 3000 slabs/);
});

test("`at` defaults to now; bad input is a 400 message", async () => {
  reset();
  const base = tmpBase();
  writeHour(base, Math.floor(NOW / H) * H, [row({ t: NOW - 30, al: 1000, ni: 0 })]);
  const ok = await gnssBandsAnswer({ bbox: "-180,-90,180,90", zoom: "6" }, deps(base));
  assert.equal(ok.status, 200);
  if (ok.status === 200) {
    assert.equal(ok.body.at, Math.floor(NOW / 60) * 60);
    assert.equal(ok.body.cells.length, 1);
  }
  const bad = await gnssBandsAnswer({ bbox: "nope" }, deps(base));
  assert.equal(bad.status, 400);
});

test("route: /api/data/gnss_cloud serves the banded answer", async () => {
  reset();
  const base = tmpBase();
  // a fix 90 s back: always inside the span and at or before the minute the
  // server buckets "now" to (30 s back was after it half of every minute)
  const t = Math.floor(Date.now() / 1000) - 90;
  writeHour(base, Math.floor(t / H) * H, [row({ t, al: 5000, ni: 0 })]);
  const app = express();
  registerReplayGnssRoute(app, { baseDir: base, coldSource: null });
  const srv = app.listen(0);
  try {
    const port = (srv.address() as { port: number }).port;
    const r = await fetch(`http://127.0.0.1:${port}/api/data/gnss_cloud?bbox=-180,-90,180,90&zoom=6`);
    assert.equal(r.status, 200);
    const body = await r.json() as { layer: string; cells: number[][]; cell_fields: string[] };
    assert.equal(body.layer, "gnss_cloud");
    assert.deepEqual(body.cell_fields, ["south", "west", "band", "fixes", "fixes_nic0", "aircraft", "aircraft_nic0"]);
    assert.equal(body.cells.length, 1);
    assert.equal(body.cells[0][2], 1, "5,000 m is the mid band");
  } finally {
    srv.close();
  }
});
