// Replay window manifest battery (World Replay Part B step 1, 2026-12-05).
// One request says, per layer, where its data lives and what a window holds,
// from archive metadata only: these tests build real archive directories in
// a temp dir and a fake R2 cold source, and pin coverage, gaps, edge cases,
// bad input and the route.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import express from "express";
import {
  parseReplayWindowQuery, buildReplayManifest, foldUnits, unitStartsFromNames, registerReplayWindowRoute,
  replayWindowAnswer, _clearReplayWindowCache, REPLAY_MAX_SPAN_SEC, REPLAY_MAX_GAPS_LISTED, REPLAY_LAYERS,
  type ReplayWindowQuery,
} from "./replayWindow";
import type { ColdHourSource } from "./aircraftWindow";

const NOW_MS = Date.UTC(2026, 11, 5, 12, 30); // 2026-12-05 12:30Z
const NOW = NOW_MS / 1000;
const H = 3600;
const hourName = (sec: number) => new Date(sec * 1000).toISOString().slice(0, 13).replace("T", "-");
const dayName = (sec: number) => new Date(sec * 1000).toISOString().slice(0, 10);
const tmpBase = () => fs.mkdtempSync(path.join(os.tmpdir(), "replaywin-"));
function touch(base: string, dir: string, name: string) {
  fs.mkdirSync(path.join(base, dir), { recursive: true });
  fs.writeFileSync(path.join(base, dir, name), "");
}
const WORLD = "-180,-90,180,90";
function q(over: Partial<ReplayWindowQuery> = {}): ReplayWindowQuery {
  return {
    fromSec: NOW - 24 * H, toSec: NOW, defaulted: false,
    bbox: { minLon: -180, minLat: -90, maxLon: 180, maxLat: 90 }, zoom: 5, stepSec: null,
    layers: ["aircraft"], ...over,
  };
}
/** a cold source that holds `hours` and calls anything older than `expiredBefore` expired */
function fakeCold(hours: number[], expiredBefore: number): ColdHourSource & { calls: number } {
  const set = new Set(hours);
  const src = {
    calls: 0,
    locate(_k: "aircraft" | "vessels", h: number) {
      src.calls++;
      if (h < expiredBefore) return "expired" as const;
      return set.has(h) ? "available" as const : "absent" as const;
    },
    async fetch() { throw new Error("the manifest must never fetch an hour"); },
    maxHoursPerRequest: 24,
  };
  return src;
}

// ── input validation ────────────────────────────────────────────────────────
test("parse: a valid query is accepted and normalized", () => {
  const r = parseReplayWindowQuery({ from: String(NOW - 3600), to: String(NOW), bbox: "-10,40,10,50", zoom: "6.5", step: "300", layers: "vessels,aircraft,vessels" }, NOW_MS);
  assert.equal(r.ok, true);
  if (!r.ok) return;
  assert.deepEqual(r.query.layers, ["vessels", "aircraft"], "deduped, order kept");
  assert.equal(r.query.zoom, 6.5);
  assert.equal(r.query.stepSec, 300);
  assert.equal(r.query.defaulted, false);
});

test("parse: from and to omitted together default to the trailing 24 h, and say so", () => {
  const r = parseReplayWindowQuery({ bbox: WORLD, layers: "aircraft" }, NOW_MS);
  assert.equal(r.ok, true);
  if (!r.ok) return;
  assert.equal(r.query.toSec - r.query.fromSec, 24 * H);
  assert.equal(r.query.defaulted, true);
});

test("parse: every bad input is a stated rejection", () => {
  const ok = { from: String(NOW - H), to: String(NOW), bbox: WORLD, layers: "aircraft" };
  const bad: Array<[Record<string, unknown>, RegExp]> = [
    [{ ...ok, to: undefined }, /together/],
    [{ ...ok, from: "abc" }, /unix seconds/],
    [{ ...ok, from: "1.5" }, /unix seconds/],
    [{ ...ok, from: String(NOW), to: String(NOW) }, /after from/],
    [{ ...ok, from: String(NOW), to: String(NOW - H) }, /after from/],
    [{ ...ok, from: String(NOW - REPLAY_MAX_SPAN_SEC - 1) }, /too large/],
    [{ ...ok, from: "100", to: "200" }, /before the archive began/],
    [{ ...ok, from: String(NOW), to: String(NOW + 2 * H) }, /future/],
    [{ ...ok, bbox: undefined }, /bbox/],
    [{ ...ok, bbox: "1,2,3" }, /bbox/],
    [{ ...ok, bbox: "-10,50,10,40" }, /bbox/],
    [{ ...ok, bbox: "-200,-10,10,10" }, /bbox/],
    [{ ...ok, zoom: "99" }, /zoom/],
    [{ ...ok, zoom: "x" }, /zoom/],
    [{ ...ok, step: "120" }, /step/],
    [{ ...ok, layers: undefined }, /layers required/],
    [{ ...ok, layers: "aircraft,../etc" }, /unknown layer/],
    [{ ...ok, layers: "nuclear" }, /unknown layer/],
    [{ ...ok, layers: Array(20).fill("aircraft").join(",") }, /too many/],
    [{ ...ok, layers: ["aircraft"] }, /layers required/],
  ];
  for (const [input, re] of bad) {
    const r = parseReplayWindowQuery(input, NOW_MS);
    assert.equal(r.ok, false, `accepted ${JSON.stringify(input)}`);
    if (!r.ok) assert.match(r.error, re, JSON.stringify(input));
  }
  const exact = parseReplayWindowQuery({ ...ok, from: String(NOW - REPLAY_MAX_SPAN_SEC), to: String(NOW) }, NOW_MS);
  assert.equal(exact.ok, true, "a window exactly at the cap is allowed");
});

// ── pure folding ────────────────────────────────────────────────────────────
test("unit names: hour and day files in both flavors; sentinels and other names ignored", () => {
  const hours = unitStartsFromNames(["2026-12-05-03.jsonl", "2026-12-05-04.jsonl.gz", "backfill_done.json", "2026-12-05.jsonl", "_x.jsonl"], "hour");
  assert.deepEqual([...hours].sort(), [Date.UTC(2026, 11, 5, 3) / 1000, Date.UTC(2026, 11, 5, 4) / 1000]);
  const days = unitStartsFromNames(["2026-12-04.jsonl.gz", "2026-12-05.jsonl", "2026-12-05-04.jsonl"], "day");
  assert.deepEqual([...days].sort(), [Date.UTC(2026, 11, 4) / 1000, Date.UTC(2026, 11, 5) / 1000]);
});

test("fold: gaps merge by reason, holds span held units, the window clips the ends", () => {
  const t0 = 1_000_000 * H;
  const f = foldUnits([
    { start: t0, state: "expired" }, { start: t0 + H, state: "expired" },
    { start: t0 + 2 * H, state: "r2" }, { start: t0 + 3 * H, state: "missing" },
    { start: t0 + 4 * H, state: "missing" }, { start: t0 + 5 * H, state: "local" },
    { start: t0 + 6 * H, state: "future" },
  ], H, t0 + 1800, t0 + 6 * H + 60);
  assert.deepEqual(f.gaps, [
    { from: t0 + 1800, to: t0 + 2 * H, reason: "expired" },
    { from: t0 + 3 * H, to: t0 + 5 * H, reason: "missing" },
  ]);
  assert.deepEqual(f.holds, { from: t0 + 2 * H, to: t0 + 6 * H });
  assert.deepEqual(f.units, { past: 6, held: 2, local: 1, r2: 1, missing: 2, expired: 2, future: 1 });
  assert.equal(f.gaps_total, 2);
});

test("fold: the gap list is capped and the total still counts every gap", () => {
  const units = Array.from({ length: 10 }, (_, i) => ({ start: i * H, state: (i % 2 ? "local" : "missing") as "local" | "missing" }));
  const f = foldUnits(units, H, 0, 10 * H, 3);
  assert.equal(f.gaps.length, 3);
  assert.equal(f.gaps_total, 5);
  assert.equal(REPLAY_MAX_GAPS_LISTED, 200);
});

// ── the manifest over real archive directories ──────────────────────────────
test("aircraft: local + R2 + missing + future hours, each where it lives", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  const h0 = Math.floor((NOW - 6 * H) / H) * H; // window: 6 h back to now + 1 h of future
  touch(base, "aircraft", `${hourName(h0 + 4 * H)}.jsonl.gz`);
  touch(base, "aircraft", `${hourName(h0 + 5 * H)}.jsonl.gz`);
  touch(base, "aircraft", `${hourName(h0 + 6 * H)}.jsonl`); // the current hour, still plain
  const cold = fakeCold([h0, h0 + H], 0);
  const m = await buildReplayManifest(q({ fromSec: h0, toSec: h0 + 8 * H, layers: ["aircraft"] }), { baseDir: base, nowMs: NOW_MS, coldSource: cold, cacheMs: 0 });
  const a = m.layers[0];
  assert.equal(a.coverage, "known");
  assert.equal(a.status, "partial");
  assert.deepEqual(a.units, { past: 7, held: 5, local: 3, r2: 2, missing: 2, expired: 0, future: 1 });
  assert.deepEqual(a.gaps, [{ from: h0 + 2 * H, to: h0 + 4 * H, reason: "missing" }]);
  assert.deepEqual(a.holds, { from: h0, to: h0 + 7 * H });
  assert.deepEqual(a.source.tiers_read, ["local", "r2"]);
  assert.equal(a.source.reads, "window");
  assert.ok(a.source.endpoint.startsWith("/api/data/aircraft/window?kind=aircraft&"));
  assert.ok(a.source.endpoint.includes(`from=${h0}&to=${h0 + 8 * H}`), a.source.endpoint);
  assert.equal(cold.calls, 4, "R2 is consulted only for hours absent locally and in the past");
});

test("vessels with nothing recorded say so plainly (the dark-AIS case), never an empty ocean", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  touch(base, "aircraft", `${hourName(NOW - H)}.jsonl.gz`);
  const m = await buildReplayManifest(q({ fromSec: NOW - 3 * H, toSec: NOW, layers: ["aircraft", "vessels"] }), { baseDir: base, nowMs: NOW_MS, coldSource: fakeCold([], 0), cacheMs: 0 });
  const v = m.layers.find((l) => l.layer === "vessels")!;
  assert.equal(v.status, "none");
  assert.equal(v.coverage, "known", "an absent directory is a KNOWN empty, not unknown");
  assert.equal(v.holds, null);
  assert.match(v.note || "", /no ships recorded in this window/);
  assert.equal(v.gaps.length, 1);
  assert.equal(v.gaps[0].reason, "missing");
  assert.equal(v.gaps[0].to, NOW, "the gap ends at the window's end, not past it");
});

test("expired hours are a different gap from missing ones", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  const h0 = Math.floor((NOW - 10 * H) / H) * H;
  const m = await buildReplayManifest(q({ fromSec: h0, toSec: h0 + 4 * H, layers: ["vessels"] }), { baseDir: base, nowMs: NOW_MS, coldSource: fakeCold([h0 + 3 * H], h0 + 2 * H), cacheMs: 0 });
  assert.deepEqual(m.layers[0].gaps, [{ from: h0, to: h0 + 2 * H, reason: "expired" }, { from: h0 + 2 * H, to: h0 + 3 * H, reason: "missing" }]);
});

test("without a cold tier: R2-only hours cannot be claimed, old hours are expired by the local retention, and the note says so", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  const from = NOW - 30 * 86400;
  const m = await buildReplayManifest(q({ fromSec: from, toSec: NOW, layers: ["aircraft"] }), { baseDir: base, nowMs: NOW_MS, coldSource: null, cacheMs: 0 });
  const a = m.layers[0];
  assert.deepEqual(a.source.tiers_read, ["local"]);
  assert.match(a.note || "", /cold tier is not wired/);
  assert.equal(a.units.r2, 0);
  assert.equal(a.units.held, 0);
  assert.ok(a.units.missing > 0);
  assert.equal(a.units.past, a.units.missing + a.units.expired);
});

test("snapshot layers: day grain, local only, an {at} placeholder, and days outside the read's 30-day window are expired even when still on disk", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  const today = Math.floor(NOW / 86400) * 86400;
  touch(base, "fires", `${dayName(today - 31 * 86400)}.jsonl.gz`); // fires keep 31 local days
  touch(base, "fires", `${dayName(today - 2 * 86400)}.jsonl.gz`);
  touch(base, "fires", `${dayName(today)}.jsonl`);
  const m = await buildReplayManifest(q({ fromSec: today - 31 * 86400, toSec: NOW, layers: ["fires"] }), { baseDir: base, nowMs: NOW_MS, coldSource: fakeCold([], 0), cacheMs: 0 });
  const f = m.layers[0];
  assert.equal(f.grain, "day");
  assert.deepEqual(f.source.tiers_read, ["local"], "the snapshot read never reaches R2");
  assert.equal(f.source.reads, "instant");
  assert.ok(f.source.endpoint.startsWith("/api/data/snapshot?layer=fires&bbox=") && f.source.endpoint.endsWith("&at={at}"), f.source.endpoint);
  assert.equal(f.units.local, 2);
  assert.equal(f.units.expired, 1, "the 31-day-old file is on disk but the read refuses it");
  assert.equal(f.gaps[0].reason, "expired");
  assert.match(f.source.provenance, /FIRMS/);
});

test("an unlistable archive directory reports coverage unknown, not a guess", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  fs.writeFileSync(path.join(base, "trains"), "not a directory"); // readdir -> ENOTDIR
  const m = await buildReplayManifest(q({ layers: ["trains", "aircraft"] }), { baseDir: base, nowMs: NOW_MS, coldSource: null, cacheMs: 0 });
  const t = m.layers.find((l) => l.layer === "trains")!;
  assert.equal(t.coverage, "unknown");
  assert.equal(t.status, "unknown");
  assert.equal(t.holds, null);
  assert.match(t.note || "", /unknown/);
  assert.equal(m.layers.find((l) => l.layer === "aircraft")!.coverage, "known", "one layer's failure does not spread");
});

test("a full window: every past unit held, no gaps", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  const h0 = Math.floor((NOW - 3 * H) / H) * H;
  for (let i = 0; i <= 3; i++) touch(base, "trains", `${hourName(h0 + i * H)}.jsonl.gz`);
  const m = await buildReplayManifest(q({ fromSec: h0, toSec: h0 + 3 * H, layers: ["trains"] }), { baseDir: base, nowMs: NOW_MS, coldSource: null, cacheMs: 0 });
  assert.equal(m.layers[0].status, "full");
  assert.deepEqual(m.layers[0].gaps, []);
  assert.equal(m.layers[0].units.held, 3, "the hour at `to` is outside a half-open window");
});

test("the manifest echoes the window and view and carries the reading note", async () => {
  _clearReplayWindowCache();
  const m = await buildReplayManifest(q({ layers: [...REPLAY_LAYERS], stepSec: 900, zoom: 7.25 }), { baseDir: tmpBase(), nowMs: NOW_MS, coldSource: null, cacheMs: 0 });
  assert.equal(m.kind, "raw");
  assert.deepEqual(m.bbox, [-180, -90, 180, 90]);
  assert.equal(m.layers.length, REPLAY_LAYERS.length);
  assert.ok(m.layers[0].source.endpoint.includes("&zoom=7.25&step=900"));
  assert.match(m.how_to_read, /not that something passed through this view/);
  assert.equal(m.generated_at, new Date(NOW_MS).toISOString());
});

test("listings are cached: a file written after the first read is seen only once the cache lapses", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  const h = Math.floor((NOW - H) / H) * H;
  const run = (nowMs: number) => buildReplayManifest(q({ fromSec: h, toSec: h + H, layers: ["trains"] }), { baseDir: base, nowMs, coldSource: null, cacheMs: 60_000 });
  assert.equal((await run(NOW_MS)).layers[0].units.held, 0);
  touch(base, "trains", `${hourName(h)}.jsonl`);
  assert.equal((await run(NOW_MS + 1000)).layers[0].units.held, 0, "cached listing reused");
  assert.equal((await run(NOW_MS + 61_000)).layers[0].units.held, 1, "fresh listing after the TTL");
});

// ── the route ───────────────────────────────────────────────────────────────
test("route: 200 with the manifest, 400 with a reason on bad input, no-store", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  touch(base, "aircraft", `${hourName(Math.floor((NOW - H) / H) * H)}.jsonl.gz`);
  const app = express();
  registerReplayWindowRoute(app, { baseDir: base, nowMs: NOW_MS, coldSource: null, cacheMs: 0 });
  const srv = app.listen(0);
  try {
    const port = (srv.address() as { port: number }).port;
    const ok = await fetch(`http://127.0.0.1:${port}/api/data/replay/window?from=${NOW - 2 * H}&to=${NOW}&bbox=${WORLD}&zoom=5&layers=aircraft,vessels`);
    assert.equal(ok.status, 200);
    assert.equal(ok.headers.get("cache-control"), "no-store");
    const body = await ok.json() as { layers: Array<{ layer: string; status: string }> };
    assert.deepEqual(body.layers.map((l) => [l.layer, l.status]), [["aircraft", "partial"], ["vessels", "none"]]);
    const bad = await fetch(`http://127.0.0.1:${port}/api/data/replay/window?from=${NOW}&to=${NOW - H}&bbox=${WORLD}&layers=aircraft`);
    assert.equal(bad.status, 400);
    assert.match((await bad.json() as { error: string }).error, /after from/);
    const unknown = await fetch(`http://127.0.0.1:${port}/api/data/replay/window?bbox=${WORLD}&layers=secret`);
    assert.equal(unknown.status, 400);
  } finally {
    srv.close();
  }
});

test("answer: the same function serves both routes and never throws on bad input", async () => {
  const r = await replayWindowAnswer({ layers: "aircraft" }, { nowMs: NOW_MS, baseDir: tmpBase(), coldSource: null });
  assert.equal(r.status, 400);
});

test("wiring: the public route is registered at boot and the keyed v1 mirror calls the same answer", () => {
  const routes = fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "routes.ts"), "utf8");
  assert.ok(routes.includes("registerReplayWindowRoute(app)"), "public route registered");
  const block = routes.slice(routes.indexOf('app.get("/api/v1/replay/window"'));
  assert.ok(block.length > 0 && routes.includes('app.get("/api/v1/replay/window"'), "v1 mirror registered");
  const handler = block.slice(0, block.indexOf("\n  });"));
  assert.ok(handler.includes("requireApiKey(req, res)"), "key-guarded");
  assert.ok(handler.includes("replayWindowAnswer("), "same answer as the public route");
  assert.ok(handler.includes('v1Envelope("replay/window"'), "enveloped with its license mark");
  assert.ok((handler.match(/meterUsage\(/g) || []).length >= 2, "metered");
});

test("spinout-ready: the module imports no trading code", () => {
  const src = fs.readFileSync(path.join(path.dirname(new URL(import.meta.url).pathname), "replayWindow.ts"), "utf8");
  const imports = [...src.matchAll(/from "\.\/([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(imports.sort(), ["aircraftWindow", "datacoreArchive", "queryEngine", "viewport"]);
});

test("gnss row: counted from the aircraft archive's hours (local + R2), read by the as-of-T endpoint", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  const h0 = Math.floor((NOW - 4 * H) / H) * H;
  touch(base, "aircraft", `${hourName(h0 + 2 * H)}.jsonl.gz`);
  touch(base, "aircraft", `${hourName(h0 + 3 * H)}.jsonl.gz`);
  const located: string[] = [];
  const cold = fakeCold([h0], 0);
  const locate = cold.locate.bind(cold);
  cold.locate = (k, h) => { located.push(k); return locate(k, h); };
  const m = await buildReplayManifest(q({ fromSec: h0, toSec: h0 + 4 * H, layers: ["gnss"] }), { baseDir: base, nowMs: NOW_MS, coldSource: cold, cacheMs: 0 });
  const g = m.layers[0];
  assert.equal(g.layer, "gnss");
  assert.equal(g.label, "GPS integrity");
  assert.deepEqual(g.units, { past: 4, held: 3, local: 2, r2: 1, missing: 1, expired: 0, future: 0 });
  assert.deepEqual(g.gaps, [{ from: h0 + H, to: h0 + 2 * H, reason: "missing" }]);
  assert.ok(g.source.endpoint.startsWith("/api/data/replay/gnss?bbox="), g.source.endpoint);
  assert.ok(g.source.endpoint.endsWith("&at={at}"));
  assert.deepEqual(g.source.tiers_read, ["local", "r2"]);
  assert.match(g.source.provenance, /aircraft archive/);
  assert.match(g.note ?? "", /since 2026-08-11/);
  assert.ok(located.length > 0 && located.every((k) => k === "aircraft"), "R2 is asked about aircraft hours");
  assert.ok((REPLAY_LAYERS as readonly string[]).includes("gnss"));
});

test("tfr row: the flight restriction record's day files; kept forever, so an old day without a file is missing, never expired", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  const today = Math.floor(NOW / 86400) * 86400;
  touch(base, "flightrestrictions", `${dayName(today - 2 * 86400)}.jsonl.gz`);
  touch(base, "flightrestrictions", `${dayName(today)}.jsonl`);
  touch(base, "flightrestrictions", "_open.json");
  const m = await buildReplayManifest(q({ fromSec: today - 40 * 86400, toSec: NOW, layers: ["tfr"] }), { baseDir: base, nowMs: NOW_MS, coldSource: fakeCold([], 0), cacheMs: 0 });
  const t = m.layers[0];
  assert.equal(t.label, "Flight restrictions");
  assert.equal(t.grain, "day");
  assert.equal(t.units.held, 2);
  assert.equal(t.units.expired, 0, "the record has no retention window");
  assert.equal(t.units.missing, 39);
  assert.ok(t.source.endpoint.startsWith("/api/data/replay/tfr?bbox="));
  assert.ok(t.source.endpoint.endsWith("&at={at}"));
  assert.deepEqual(t.source.tiers_read, ["local"]);
  assert.match(t.note ?? "", /began 2026-11-22/);
});

test("grid row: the griddemand day files, kept forever, read as of T; said to be descriptive and not drawn", async () => {
  _clearReplayWindowCache();
  const base = tmpBase();
  const today = Math.floor(NOW / 86400) * 86400;
  touch(base, "griddemand", `${dayName(today - 400 * 86400)}.jsonl.gz`);
  touch(base, "griddemand", `${dayName(today - 86400)}.jsonl.gz`);
  touch(base, "griddemand", `${dayName(today)}.jsonl`);
  const m = await buildReplayManifest(q({ fromSec: today - 3 * 86400, toSec: NOW, layers: ["grid"] }), { baseDir: base, nowMs: NOW_MS, coldSource: fakeCold([], 0), cacheMs: 0 });
  const g = m.layers[0];
  assert.equal(g.label, "Grid demand");
  assert.deepEqual(g.units, { past: 4, held: 2, local: 2, r2: 0, missing: 2, expired: 0, future: 0 });
  assert.equal(g.source.endpoint, "/api/data/replay/grid?at={at}");
  assert.match(g.note ?? "", /descriptive only/);
});
