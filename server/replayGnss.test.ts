// GPS integrity cells "as of T" battery (World Replay Part B step 2, layer 1).
// Real aircraft hour files in a temp archive and a fake R2 cold source: the
// row rules, the "only what the archive held at T" rule, hour states, caps,
// the antimeridian, bad input and the route.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import {
  parseGnssAtQuery, buildGnssAt, gnssAtAnswer, registerReplayGnssRoute, _clearGnssCaches, gnssCellDegForZoom,
  GNSS_MAX_CELLS, GNSS_DEFAULT_SPAN_SEC, type GnssAtQuery,
} from "./replayGnss";
import type { ColdHourSource } from "./aircraftWindow";

const NOW_MS = Date.UTC(2026, 11, 5, 12, 30);
const NOW = NOW_MS / 1000;
const H = 3600;
const hourName = (sec: number) => new Date(sec * 1000).toISOString().slice(0, 13).replace("T", "-");
const tmpBase = () => fs.mkdtempSync(path.join(os.tmpdir(), "replaygnss-"));
type Row = Record<string, unknown>;
function writeHour(base: string, hourSec: number, rows: Row[], dir = "aircraft"): string {
  fs.mkdirSync(path.join(base, dir), { recursive: true });
  const fp = path.join(base, dir, `${hourName(hourSec)}.jsonl`);
  fs.writeFileSync(fp, rows.map((r) => JSON.stringify(r)).join("\n") + "\n");
  return fp;
}
const row = (over: Row): Row => ({ t: 0, i: "aaaaaa", la: 54.6, lo: 20.2, al: 10000, ni: 8, pt: "adsb_icao", ...over });
const WORLD = { minLon: -180, minLat: -90, maxLon: 180, maxLat: 90 };
function q(over: Partial<GnssAtQuery> = {}): GnssAtQuery {
  return { atSec: NOW - 2 * H, spanSec: GNSS_DEFAULT_SPAN_SEC, bbox: WORLD, zoom: 5, cellDeg: 0.5, ...over };
}
function noCold(): null { return null; }

// ── input ────────────────────────────────────────────────────────────────────
test("parse: unix or ISO at, bucketed to the minute; zoom picks the cell; span from the list", () => {
  const a = parseGnssAtQuery({ at: String(NOW - 3599), bbox: "-10,40,10,60", zoom: "2" }, NOW_MS);
  assert.ok(a.ok);
  if (!a.ok) return;
  assert.equal(a.query.atSec, Math.floor((NOW - 3599) / 60) * 60, "bucketed down to the minute, never forward");
  assert.equal(a.query.cellDeg, 2);
  assert.equal(a.query.spanSec, GNSS_DEFAULT_SPAN_SEC);
  const b = parseGnssAtQuery({ at: "2026-12-05T10:15:42.000Z", bbox: "-10,40,10,60", span: "3600" }, NOW_MS);
  assert.ok(b.ok);
  if (b.ok) { assert.equal(b.query.atSec, Date.UTC(2026, 11, 5, 10, 15) / 1000); assert.equal(b.query.spanSec, 3600); assert.equal(b.query.cellDeg, 0.5); }
  assert.deepEqual([gnssCellDegForZoom(0), gnssCellDegForZoom(4), gnssCellDegForZoom(9)], [2, 1, 0.5]);
});

test("parse: every bad input is a 400 message, never a throw", () => {
  const bad: Row[] = [
    {}, { at: "" }, { at: "yesterday" }, { at: "12" }, { at: "2025-06-01T00:00:00Z", bbox: "0,0,1,1" },
    { at: String(NOW + 3600), bbox: "0,0,1,1" }, { at: String(NOW - H) }, { at: String(NOW - H), bbox: "0,0,1" },
    { at: String(NOW - H), bbox: "0,10,1,5" }, { at: String(NOW - H), bbox: "0,0,1,1", zoom: "40" },
    { at: String(NOW - H), bbox: "0,0,1,1", zoom: "x" }, { at: String(NOW - H), bbox: "0,0,1,1", span: "7200" },
    { at: String(NOW - H), bbox: "0,0,1,1", span: "60" },
  ];
  for (const b of bad) {
    const r = parseGnssAtQuery(b, NOW_MS);
    assert.equal(r.ok, false, JSON.stringify(b));
  }
});

// ── the row rules ────────────────────────────────────────────────────────────
test("cells count only airborne broadcast fixes with an integrity reading, inside the span before T", async () => {
  _clearGnssCaches();
  const base = tmpBase();
  const at = Math.floor((NOW - 2 * H) / H) * H + 1800; // half past an hour
  const h = Math.floor(at / H) * H;
  writeHour(base, h, [
    row({ t: at - 60, i: "aaa001", ni: 0 }),                              // counted, NIC 0
    row({ t: at - 120, i: "aaa002", ni: 8 }),                             // counted, healthy
    row({ t: at - 30, i: "aaa003", ni: 0, pt: "mlat" }),                  // a ground station's solution: out
    row({ t: at - 30, i: "aaa004", ni: 0, g: true }),                     // on the ground: out
    row({ t: at - 30, i: "aaa005", ni: undefined }),                      // no reading: reported, not counted
    row({ t: at + 30, i: "aaa006", ni: 0 }),                              // after T: never shown
    row({ t: at - GNSS_DEFAULT_SPAN_SEC - 5, i: "aaa007", ni: 0 }),       // before the span
    row({ t: at - 60, i: "aaa008", ni: 0, la: -33.9, lo: 151.2 }),        // outside the view
    { t: at - 60, i: "aaa009", la: 54.6, lo: 20.2, ni: 0 },               // no pos_type: unknown origin, out
    "not json" as unknown as Row,
  ]);
  const view = { minLon: 10, minLat: 50, maxLon: 30, maxLat: 60 };
  const a = await buildGnssAt(q({ atSec: at, bbox: view }), { baseDir: base, nowMs: NOW_MS, coldSource: noCold() });
  assert.equal(a.kind, "raw");
  assert.equal(a.status, "ok");
  assert.deepEqual(a.cells, [[54.5, 20, 2, 1, 2, 1]]);
  assert.equal(a.fixes, 2);
  assert.equal(a.fixes_without_integrity, 1);
  assert.equal(a.newest_fix, at - 60);
  assert.equal(a.age_sec, 60, "Law V: the newest counted fix is a minute old at the playhead");
  assert.deepEqual(a.hours, [{ hour: h, state: "local" }]);
  assert.match(a.note, /1 airborne broadcast fixes/);
  assert.match(a.basis, /not a jamming verdict/);
});

test("one aircraft seen in two hours of the span counts once in its cell", async () => {
  _clearGnssCaches();
  const base = tmpBase();
  const h = Math.floor((NOW - 3 * H) / H) * H;
  const at = h + H + 600;
  writeHour(base, h, [row({ t: h + H - 60, i: "bbb001", ni: 0 })]);
  writeHour(base, h + H, [row({ t: h + H + 60, i: "bbb001", ni: 0 }), row({ t: h + H + 120, i: "bbb002", ni: 7 })]);
  const a = await buildGnssAt(q({ atSec: at, spanSec: 3600 }), { baseDir: base, nowMs: NOW_MS, coldSource: noCold() });
  assert.deepEqual(a.cells, [[54.5, 20, 3, 2, 2, 1]]);
  assert.deepEqual(a.hours.map((x) => x.hour), [h, h + H], "an hour after T is never opened");
});

// ── hour states: only what the archive held at T ─────────────────────────────
function fakeCold(opts: { available?: Record<number, string>; expiredBefore?: number }): ColdHourSource & { fetched: number[] } {
  const src = {
    fetched: [] as number[],
    locate(_k: "aircraft" | "vessels", h: number) {
      if (opts.expiredBefore && h < opts.expiredBefore) return "expired" as const;
      return opts.available && opts.available[h] ? "available" as const : "absent" as const;
    },
    async fetch(_k: "aircraft" | "vessels", h: number) {
      src.fetched.push(h);
      const fp = opts.available?.[h];
      return fp ? { fp, gz: false } : null;
    },
    maxHoursPerRequest: 4,
  };
  return src;
}

test("a missing hour says the archive recorded nothing; an expired one says retention; never back-filled", async () => {
  _clearGnssCaches();
  const base = tmpBase();
  writeHour(base, Math.floor(NOW / H) * H, [row({ t: NOW - 10, ni: 0 })]); // data NOW exists…
  const at = NOW - 5 * H;
  const miss = await buildGnssAt(q({ atSec: at }), { baseDir: base, nowMs: NOW_MS, coldSource: noCold() });
  assert.equal(miss.status, "missing");
  assert.deepEqual(miss.cells, [], "…and is never shown for a time the archive did not record");
  assert.equal(miss.age_sec, null);
  assert.match(miss.note, /recorded nothing/);
  const exp = await buildGnssAt(q({ atSec: at - 60 }), { baseDir: base, nowMs: NOW_MS, coldSource: fakeCold({ expiredBefore: NOW }) });
  assert.equal(exp.status, "expired");
  assert.match(exp.note, /retention/);
});

test("an hour that left the disk is read from R2 and counted the same", async () => {
  _clearGnssCaches();
  const base = tmpBase();
  const elsewhere = tmpBase();
  const h = Math.floor((NOW - 10 * H) / H) * H;
  const fp = writeHour(elsewhere, h, [row({ t: h + 1000, ni: 0 })], "cache");
  const cold = fakeCold({ available: { [h]: fp } });
  const a = await buildGnssAt(q({ atSec: h + 1200 }), { baseDir: base, nowMs: NOW_MS, coldSource: cold });
  assert.deepEqual(a.hours, [{ hour: h, state: "r2" }]);
  assert.deepEqual(a.cells, [[54.5, 20, 1, 1, 1, 1]]);
  assert.deepEqual(cold.fetched, [h]);
  // a second playhead in the same closed hour re-filters memory, no second fetch
  await buildGnssAt(q({ atSec: h + 1500 }), { baseDir: base, nowMs: NOW_MS, coldSource: cold });
  assert.deepEqual(cold.fetched, [h]);
});

test("held hours with nothing qualifying in view read 'none', and pre-2026-08-11 times say the fields were not recorded", async () => {
  _clearGnssCaches();
  const base = tmpBase();
  const at = Date.UTC(2026, 7, 10, 12, 0) / 1000;
  writeHour(base, Math.floor(at / H) * H, [row({ t: at - 60, ni: undefined })]);
  const a = await buildGnssAt(q({ atSec: at }), { baseDir: base, nowMs: NOW_MS, coldSource: noCold() });
  assert.equal(a.status, "none");
  assert.match(a.note, /since 2026-08-11/);
});

// ── caps and geometry ────────────────────────────────────────────────────────
test("cells are capped, the cut is reported, and the NIC 0 cells are the ones kept", async () => {
  _clearGnssCaches();
  const base = tmpBase();
  const at = Math.floor((NOW - 2 * H) / H) * H + 1800;
  const rows: Row[] = [];
  for (let k = 0; k < GNSS_MAX_CELLS + 50; k++) {
    rows.push(row({ t: at - 60, i: `c${k}`, la: -60 + Math.floor(k / 300) * 0.5 + 0.1, lo: -150 + (k % 300) * 0.5 + 0.1, ni: 8 }));
  }
  rows.push(row({ t: at - 60, i: "zzz001", la: 70.1, lo: 170.1, ni: 0 }));
  writeHour(base, Math.floor(at / H) * H, rows);
  const a = await buildGnssAt(q({ atSec: at }), { baseDir: base, nowMs: NOW_MS, coldSource: noCold() });
  assert.equal(a.capped, true);
  assert.equal(a.cells.length, GNSS_MAX_CELLS);
  assert.equal(a.cells_total, GNSS_MAX_CELLS + 51);
  assert.deepEqual(a.cells[0], [70, 170, 1, 1, 1, 1]);
  assert.match(a.note, /cells with the most NIC 0/);
});

test("a view across the antimeridian keeps both sides", async () => {
  _clearGnssCaches();
  const base = tmpBase();
  const at = Math.floor((NOW - 2 * H) / H) * H + 1800;
  writeHour(base, Math.floor(at / H) * H, [
    row({ t: at - 60, i: "e1", la: 1.2, lo: 179.8, ni: 0 }),
    row({ t: at - 60, i: "w1", la: 1.2, lo: -179.8, ni: 0 }),
    row({ t: at - 60, i: "x1", la: 1.2, lo: 0, ni: 0 }),
  ]);
  const a = await buildGnssAt(q({ atSec: at, bbox: { minLon: 170, minLat: -10, maxLon: -170, maxLat: 10 } }), { baseDir: base, nowMs: NOW_MS, coldSource: noCold() });
  assert.deepEqual(a.cells.map((c) => c[1]).sort((x, y) => x - y), [-180, 179.5]);
});

// ── route ────────────────────────────────────────────────────────────────────
test("route: 200 with cells, 400 with a message, wired once in routes.ts", async () => {
  _clearGnssCaches();
  const base = tmpBase();
  const at = Math.floor((Date.now() / 1000 - 2 * H) / H) * H + 1800;
  writeHour(base, Math.floor(at / H) * H, [row({ t: at - 60, ni: 0 })]);
  const app = express();
  registerReplayGnssRoute(app, { baseDir: base, coldSource: null });
  const srv = app.listen(0);
  try {
    const port = (srv.address() as { port: number }).port;
    const ok = await fetch(`http://127.0.0.1:${port}/api/data/replay/gnss?at=${at}&bbox=-180,-90,180,90&zoom=6`);
    assert.equal(ok.status, 200);
    const body = await ok.json() as { cells: number[][]; layer: string };
    assert.equal(body.layer, "gnss");
    assert.equal(body.cells.length, 1);
    const bad = await fetch(`http://127.0.0.1:${port}/api/data/replay/gnss?bbox=-180,-90,180,90`);
    assert.equal(bad.status, 400);
    assert.match(((await bad.json()) as { error: string }).error, /at required/);
  } finally {
    srv.close();
  }
  const answer = await gnssAtAnswer({ at: "nope" });
  assert.equal(answer.status, 400);
  const routes = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  assert.equal(routes.split("registerReplayGnssRoute(app)").length - 1, 1);
});

test("datacore boundary: the module imports no trading code", () => {
  const src = fs.readFileSync(new URL("./replayGnss.ts", import.meta.url), "utf8");
  const local = Array.from(src.matchAll(/from "\.\/([^"]+)"/g)).map((m) => m[1]).sort();
  // gnssIntegrityQuery (the gate-2 root's band split) joined 2026-12-16 for the
  // banded cloud; it is datacore too, and pinned below to import only the archive
  assert.deepEqual(local, ["aircraftWindow", "datacoreArchive", "gnssIntegrityQuery", "viewport"]);
  const q2 = fs.readFileSync(new URL("./gnssIntegrityQuery.ts", import.meta.url), "utf8");
  assert.deepEqual(Array.from(q2.matchAll(/from "\.\/([^"]+)"/g)).map((m) => m[1]), ["datacoreArchive"]);
});
