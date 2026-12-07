// Strait crossings "as of T" battery (World Replay; chokepoints PR 2).
// A record directory written in chokepointTransits.ts's own line format: the
// hour T falls in and never a later one, the 24 h sum and its floor, coverage
// classes and the thin-strait rule, duplicates through the one reader, the
// attribution, bad input, the route, the manifest row.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import { buildStraitsAt, straitsAtAnswer, parseStraitsAtQuery, registerReplayChokepointsRoute, _clearStraitsCache } from "./replayChokepoints";
import { chokepointDir, GATE_SOURCE, GATES } from "./chokepointTransits";
import { buildReplayManifest, _clearReplayWindowCache } from "./replayWindow";

const H = 3600;
const NOW_MS = Date.UTC(2026, 11, 6, 12, 0);
const T0 = Date.UTC(2026, 11, 5, 14, 0) / 1000;
const tmpBase = () => fs.mkdtempSync(path.join(os.tmpdir(), "straits-"));
type Line = Record<string, unknown>;
const ok = (gate: string, t: number, crossings: number, box: number, over: Line = {}): Line => ({
  gate, hour: new Date(t * 1000).toISOString().slice(0, 13), t, state: "ok", src: "local", carry: true, crossings,
  dir: { A: crossings, B: 0 }, class: { cargo: crossings, tanker: 0, passenger: 0, other: 0 }, box_vessels: box, box_fixes: box * 5, box_sides: { A: box, B: box }, ...over,
});
function write(base: string, lines: Line[]) {
  const dir = chokepointDir(base);
  fs.mkdirSync(dir, { recursive: true });
  const byDay = new Map<string, Line[]>();
  for (const l of lines) {
    const d = new Date((l.t as number) * 1000).toISOString().slice(0, 10);
    byDay.set(d, [...(byDay.get(d) ?? []), l]);
  }
  for (const [d, ls] of byDay) fs.appendFileSync(path.join(dir, `${d}.jsonl`), ls.map((l) => JSON.stringify(l)).join("\n") + "\n");
}
/** 7 days of hours for a gate: busy (covered) or quiet (thin) */
function week(gate: string, box: number, crossings: number, upTo: number): Line[] {
  const out: Line[] = [];
  for (let h = upTo - 167 * H; h <= upTo; h += H) out.push(ok(gate, h, crossings, box));
  return out;
}

test("parse: unix or ISO; before 2026, in the future or garbage is a 400", () => {
  assert.deepEqual(parseStraitsAtQuery({ at: String(T0 + 10) }, NOW_MS), { ok: true, atSec: T0 + 10 });
  assert.ok(parseStraitsAtQuery({ at: "2026-12-05T14:20:00Z" }, NOW_MS).ok);
  for (const b of [{}, { at: "x" }, { at: "2025-01-01T00:00:00Z" }, { at: String(NOW_MS / 1000 + 3600) }]) {
    assert.equal(parseStraitsAtQuery(b as Record<string, unknown>, NOW_MS).ok, false);
  }
});

test("as of T: the hour T falls in, the 24 h to it, never a later hour; covered gates read as traffic", () => {
  _clearStraitsCache();
  const base = tmpBase();
  write(base, [...week("gibraltar", 30, 10, T0), ok("gibraltar", T0 + H, 999, 30)]);
  const a = buildStraitsAt(T0 + 1200, { baseDir: base, nowMs: NOW_MS });
  const g = a.gates.find((x) => x.id === "gibraltar")!;
  assert.equal(g.status, "ok");
  assert.equal(g.hour!.crossings, 10, "the hour T falls in");
  assert.equal(g.last24h.crossings, 240, "24 hours x 10, the later hour's 999 never read");
  assert.equal(g.last24h.floor, false);
  assert.deepEqual([g.coverage.cls, g.coverage.share], ["covered", 1]);
  assert.equal(g.traffic_reading, true);
  assert.equal(g.age_sec, 1200);
  assert.deepEqual(g.line[0], [-5.34444, 36.1106], "GeoJSON order");
  assert.equal(a.source, GATE_SOURCE, "the CC BY attribution rides on every answer");
  assert.match(a.basis, /not a signal/);
  assert.equal(a.left_out.length, 3);
});

test("a thin strait is not a traffic reading; a missing or no-data hour says so; a floor is a floor", () => {
  _clearStraitsCache();
  const base = tmpBase();
  write(base, [
    ...week("hormuz", 1, 0, T0),
    ok("bosporus", T0 - H, 3, 4, { carry: false }), ok("bosporus", T0, 2, 4),
    { gate: "dover", hour: "x", t: T0, state: "no_vessel_data", why: "fetch_failed", attempts: 12 },
  ]);
  const a = buildStraitsAt(T0 + 60, { baseDir: base, nowMs: NOW_MS });
  const h = a.gates.find((x) => x.id === "hormuz")!;
  assert.deepEqual([h.coverage.cls, h.traffic_reading, h.hour!.vessels_seen], ["thin", false, 1]);
  const b = a.gates.find((x) => x.id === "bosporus")!;
  assert.equal(b.last24h.crossings, 5);
  assert.equal(b.last24h.floor, true, "a carry-false hour and 22 hours with no line make the 24 h a floor");
  assert.equal(b.last24h.hours_not_recorded, 22);
  const d = a.gates.find((x) => x.id === "dover")!;
  assert.deepEqual([d.status, d.why_no_data, d.hour, d.age_sec], ["no_vessel_data", "fetch_failed", null, null]);
  const s = a.gates.find((x) => x.id === "singapore")!;
  assert.deepEqual([s.status, s.coverage.cls, s.traffic_reading], ["not_recorded", "unknown", false]);
  assert.equal(s.under_review, null, "no gate is under review since two-sided coverage");
  assert.equal(h.under_review, null);
});

test("two-sided coverage: a busy box seen on one side only reads thin (Singapore's case), never traffic", () => {
  _clearStraitsCache();
  const base = tmpBase();
  write(base, week("singapore", 90, 3, T0).map((l) => ({ ...l, box_sides: { "Malacca Strait": 0, "Singapore Strait": 90 } })));
  const g = buildStraitsAt(T0, { baseDir: base, nowMs: NOW_MS }).gates.find((x) => x.id === "singapore")!;
  assert.deepEqual([g.coverage.cls, g.traffic_reading, g.under_review], ["thin", false, null]);
  _clearStraitsCache();
  const base2 = tmpBase();
  write(base2, week("dover", 30, 4, T0).map((l) => { const { box_sides: _s, ...rest } = l; return rest; }));
  assert.equal(buildStraitsAt(T0, { baseDir: base2, nowMs: NOW_MS }).gates.find((x) => x.id === "dover")!.coverage.cls, "unknown", "lines written before the change carry no sides: not counted");
});

test("a gate under review is never a traffic reading, even when covered on both sides (the mechanism stays)", () => {
  _clearStraitsCache();
  const base = tmpBase();
  write(base, week("dover", 30, 4, T0));
  const table = GATES.map((g) => (g.id === "dover" ? { ...g, under_review: { since: "2026-12-07", why: "a test gate under review" } } : g));
  const g = buildStraitsAt(T0, { baseDir: base, nowMs: NOW_MS, gates: table }).gates.find((x) => x.id === "dover")!;
  assert.deepEqual([g.coverage.cls, g.traffic_reading, g.under_review], ["covered", false, "a test gate under review"]);
});

test("duplicates go through the one reader: the last line for a gate-hour wins", () => {
  _clearStraitsCache();
  const base = tmpBase();
  write(base, [ok("dover", T0, 5, 20), ok("dover", T0, 7, 20)]);
  assert.equal(buildStraitsAt(T0, { baseDir: base, nowMs: NOW_MS }).gates.find((x) => x.id === "dover")!.hour!.crossings, 7);
});

test("route: 200 / 400, wired once; the manifest row points at it", async () => {
  _clearStraitsCache();
  const base = tmpBase();
  write(base, week("dover", 20, 4, T0));
  const app = express();
  registerReplayChokepointsRoute(app, { baseDir: base });
  const srv = app.listen(0);
  try {
    const port = (srv.address() as { port: number }).port;
    const r = await fetch(`http://127.0.0.1:${port}/api/data/replay/chokepoints?at=${T0}`);
    assert.equal(r.status, 200);
    const body = await r.json() as { layer: string; gates: unknown[] };
    assert.deepEqual([body.layer, body.gates.length], ["chokepoints", 6]);
    assert.equal((await fetch(`http://127.0.0.1:${port}/api/data/replay/chokepoints`)).status, 400);
  } finally {
    srv.close();
  }
  assert.equal(straitsAtAnswer({ at: "nope" }).status, 400);
  const routes = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  assert.equal(routes.split("registerReplayChokepointsRoute(app)").length - 1, 1);
  _clearReplayWindowCache();
  const m = await buildReplayManifest({ fromSec: T0 - 2 * 86400, toSec: T0, defaulted: false, bbox: { minLon: -180, minLat: -90, maxLon: 180, maxLat: 90 }, zoom: 3, stepSec: null, layers: ["chokepoints"] },
    { baseDir: base, nowMs: NOW_MS, coldSource: null, cacheMs: 0 });
  assert.equal(m.layers[0].label, "Strait crossings");
  assert.equal(m.layers[0].source.endpoint, "/api/data/replay/chokepoints?at={at}");
  assert.match(m.layers[0].source.provenance, /CC BY 3\.0/);
});

test("datacore boundary: no trading imports", () => {
  const src = fs.readFileSync(new URL("./replayChokepoints.ts", import.meta.url), "utf8");
  assert.deepEqual(Array.from(src.matchAll(/from "\.\/([^"]+)"/g)).map((m) => m[1]), ["chokepointTransits"]);
});
