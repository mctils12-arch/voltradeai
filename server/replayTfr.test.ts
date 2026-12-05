// Flight restrictions "as of T" battery (World Replay Part B step 2, layer 2).
// A real record directory in a temp archive, written in faaTfrArchive.ts's
// own line format: the replay up to T, never past it; before the record, an
// unrecorded day and a gap; outline axis order; lookback and view; the route.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import express from "express";
import {
  parseTfrAtQuery, parseTfrLine, buildTfrAt, tfrAtAnswer, registerReplayTfrRoute, _clearTfrCaches,
  TFR_LOOKBACK_DAYS, type TfrAtQuery,
} from "./replayTfr";

const iso = (s: number) => new Date(s * 1000).toISOString();
const D0 = Date.UTC(2026, 10, 22, 0, 0) / 1000; // the record's first day
const NOW_MS = Date.UTC(2026, 11, 5, 18, 0);
const H = 3600;
const tmpBase = () => fs.mkdtempSync(path.join(os.tmpdir(), "replaytfr-"));
type Line = Record<string, unknown>;
function writeDay(base: string, daySec: number, lines: Line[], gz = false) {
  const dir = path.join(base, "flightrestrictions");
  fs.mkdirSync(dir, { recursive: true });
  const name = `${iso(daySec).slice(0, 10)}.jsonl`;
  const body = lines.map((l) => JSON.stringify(l)).join("\n") + "\n";
  if (gz) fs.writeFileSync(path.join(dir, `${name}.gz`), zlib.gzipSync(body));
  else fs.writeFileSync(path.join(dir, name), body);
}
/** a ring as the record stores it: [lat, lon] */
const ringLatLon = (lat: number, lon: number): Array<[number, number]> => [[lat, lon], [lat, lon + 1], [lat + 1, lon + 1], [lat + 1, lon], [lat, lon]];
const row = (start: number, end: number | null, lat = 38, lon = -77) => ({ start: start * 1000, end: end === null ? null : end * 1000, geometry: { kind: "polygon", rings: [ringLatLon(lat, lon)], from: "faa_list" }, faa: { rule: "99.7" } });
const list = (desc: string) => ({ type: "SECURITY", facility: "ZDC", state: "DC", description: desc });
const listed = (notice: string, seen: number, prev: number | null, extra: Line = {}): Line =>
  ({ kind: "listed", seen: iso(seen), prev_read: prev === null ? null : iso(prev), backfill: false, notice, citation: `FDC ${notice}`, list: list(notice), row: row(seen - 600, seen + 86400), ...extra });
const left = (notice: string, seen: number, last: number): Line =>
  ({ kind: "left", seen: iso(seen), last_listed: iso(last), notice, citation: `FDC ${notice}`, first_seen: iso(D0), backfill: false, detail: true, list: list(notice), published_start: null, published_end: null });
const run = (seen: number): Line => ({ kind: "run", seen: iso(seen), listed: 3, with_outline: 3, without_outline: 0, detail_pending: 0 });
const WORLD = { minLon: -180, minLat: -90, maxLon: 180, maxLat: 90 };
const q = (atSec: number, bbox = WORLD): TfrAtQuery => ({ atSec, bbox });
const deps = (base: string) => ({ baseDir: base, nowMs: NOW_MS, recordStartedMs: (D0 + 1200) * 1000, lastRecordedMs: NOW_MS - 600_000 });

/** day 0: the record starts with 6/0001 already listed; 6/0002 appears at 10:00; 6/0001 leaves at 14:00 */
function standardRecord(base: string) {
  const t0 = D0 + 1200;
  writeDay(base, D0, [
    run(t0),
    listed("6/0001", t0, null, { backfill: true }),
    listed("6/0002", D0 + 10 * H, D0 + 10 * H - 1800),
    left("6/0001", D0 + 14 * H, D0 + 14 * H - 1800),
  ]);
  writeDay(base, D0 + 86400, [run(D0 + 86400 + 1200)]);
}

// ── input ────────────────────────────────────────────────────────────────────
test("parse: unix or ISO at, bucketed down to the minute; every bad input is a 400 message", () => {
  const ok = parseTfrAtQuery({ at: String(D0 + 3659), bbox: "-130,20,-60,55" }, NOW_MS);
  assert.ok(ok.ok);
  if (ok.ok) assert.equal(ok.query.atSec, D0 + 3600, "bucketed down to the minute");
  const iso2 = parseTfrAtQuery({ at: "2026-11-22T10:30:45Z", bbox: "-130,20,-60,55" }, NOW_MS);
  assert.ok(iso2.ok && iso2.query.atSec === D0 + 10 * H + 1800);
  for (const b of [{}, { at: "x" }, { at: "1" }, { at: "2025-01-01T00:00:00Z", bbox: "0,0,1,1" }, { at: String(NOW_MS / 1000 + 3600), bbox: "0,0,1,1" }, { at: String(D0) }, { at: String(D0), bbox: "0,5,1,1" }]) {
    assert.equal(parseTfrAtQuery(b, NOW_MS).ok, false, JSON.stringify(b));
  }
});

test("line parsing keeps only what the replay needs and refuses what is not a record line", () => {
  assert.equal(parseTfrLine("not json"), null);
  assert.equal(parseTfrLine(JSON.stringify({ kind: "listed", seen: "nope", notice: "6/0001" })), null);
  assert.equal(parseTfrLine(JSON.stringify({ kind: "listed", seen: iso(D0), notice: "bad" })), null);
  const l = parseTfrLine(JSON.stringify(listed("6/0002", D0 + 100, D0 - 1700)));
  assert.equal(l?.kind, "listed");
  if (l?.kind === "listed") { assert.equal(l.prev, D0 - 1700); assert.equal(l.row?.rings?.[0][0][0], 38, "rings stay [lat, lon] until the answer"); }
});

// ── the replay: only reads at or before T ───────────────────────────────────
test("as of T: what the list held at our last read before T, nothing read after it", async () => {
  _clearTfrCaches();
  const base = tmpBase();
  standardRecord(base);
  const at9 = await buildTfrAt(q(D0 + 9 * H), deps(base));
  assert.equal(at9.status, "ok");
  assert.deepEqual(at9.restrictions.map((r) => r.notice), ["6/0001"], "6/0002 is not listed yet at 09:00");
  assert.equal(at9.restrictions[0].already_listed_at_record_start, true);
  const at12 = await buildTfrAt(q(D0 + 12 * H), deps(base));
  assert.deepEqual(at12.restrictions.map((r) => r.notice).sort(), ["6/0001", "6/0002"]);
  const r2 = at12.restrictions.find((r) => r.notice === "6/0002")!;
  assert.equal(r2.listed_seen, D0 + 10 * H);
  assert.equal(r2.listed_after, D0 + 10 * H - 1800, "it appeared between these two reads");
  assert.deepEqual(r2.rings![0][0], [-77, 38], "GeoJSON order: [lon, lat]");
  assert.equal(r2.rule, "99.7", "the rule the FAA detail file names");
  assert.equal(at12.last_read, D0 + 10 * H);
  assert.equal(at12.age_sec, 2 * H);
  assert.equal(at12.age_max_sec, 1800);
  const at15 = await buildTfrAt(q(D0 + 15 * H), deps(base));
  assert.deepEqual(at15.restrictions.map((r) => r.notice), ["6/0002"], "6/0001 left at 14:00");
  assert.equal(at15.listed_total, 1);
  assert.equal(at15.with_outline, 1);
});

test("before the record began there is nothing, and it says when the record began", async () => {
  _clearTfrCaches();
  const base = tmpBase();
  standardRecord(base);
  const a = await buildTfrAt(q(D0 - 5 * H), deps(base));
  assert.equal(a.status, "before_record");
  assert.deepEqual(a.restrictions, []);
  assert.match(a.note, /began 2026-11-22 00:20 UTC/);
  const none = await buildTfrAt(q(D0), { ...deps(tmpBase()), recordStartedMs: null });
  assert.equal(none.status, "before_record");
  assert.match(none.note, /no record/);
});

test("a day with no file is not recorded; a long silence between two reads is a gap; neither shows anything", async () => {
  _clearTfrCaches();
  const base = tmpBase();
  standardRecord(base);
  // day 3: recorded again, its first change says the read before it was day 1 (an outage)
  writeDay(base, D0 + 3 * 86400, [run(D0 + 3 * 86400 + 5 * H), listed("6/0003", D0 + 3 * 86400 + 5 * H, D0 + 86400 + 1200)]);
  const unrec = await buildTfrAt(q(D0 + 2 * 86400 + 6 * H), deps(base));
  assert.equal(unrec.status, "gap", "the day-3 line proves no read happened between day 1 and day 3");
  assert.deepEqual(unrec.restrictions, []);
  assert.equal(unrec.gap?.from, D0 + 86400 + 1200);
  assert.equal(unrec.gap?.to, D0 + 3 * 86400 + 5 * H);
  // with no later line to prove it, an unrecorded day is "not_recorded"
  _clearTfrCaches();
  const base2 = tmpBase();
  standardRecord(base2);
  const nr = await buildTfrAt(q(D0 + 2 * 86400 + 6 * H), { ...deps(base2), lastRecordedMs: null });
  assert.equal(nr.status, "not_recorded");
  assert.match(nr.note, /no record of the FAA's list for 2026-11-24/);
  // the recording stopped: after its last read is a gap, never "now"
  const stopped = await buildTfrAt(q(D0 + 86400 + 6 * H), { ...deps(base2), lastRecordedMs: (D0 + 86400 + 1200) * 1000 });
  assert.equal(stopped.status, "gap");
  assert.equal(stopped.gap?.to, null);
});

test("just after midnight UTC, before the day's first read, the state is still the last read's", async () => {
  _clearTfrCaches();
  const base = tmpBase();
  standardRecord(base);
  // day 1's file exists (run at 00:20); at 00:10 on day 2 there is no day-2 file yet
  const a = await buildTfrAt(q(D0 + 2 * 86400 + 600), { ...deps(base), lastRecordedMs: (D0 + 2 * 86400 - 300) * 1000 });
  assert.equal(a.status, "not_recorded", "the record shows no read within 45 minutes before T");
  writeDay(base, D0 + 86400, [run(D0 + 86400 + 1200), listed("6/0009", D0 + 2 * 86400 - 1200, D0 + 2 * 86400 - 3000)]);
  _clearTfrCaches();
  const b = await buildTfrAt(q(D0 + 2 * 86400 + 600), { ...deps(base), lastRecordedMs: (D0 + 2 * 86400 - 300) * 1000 });
  assert.equal(b.status, "ok");
  assert.ok(b.restrictions.some((r) => r.notice === "6/0009"));
});

test("the view filters what is returned, never what is counted; notices without an outline are named", async () => {
  _clearTfrCaches();
  const base = tmpBase();
  writeDay(base, D0, [
    run(D0 + 1200),
    listed("6/0001", D0 + 1200, null, { backfill: true }),
    listed("6/0002", D0 + 2 * H, D0 + 2 * H - 1800, { row: row(D0, null, 25, -81) }),
    listed("6/0003", D0 + 2 * H, D0 + 2 * H - 1800, { row: null }),
  ]);
  const dc = { minLon: -80, minLat: 35, maxLon: -70, maxLat: 42 };
  const a = await buildTfrAt(q(D0 + 3 * H, dc), deps(base));
  assert.deepEqual(a.restrictions.map((r) => r.notice).sort(), ["6/0001", "6/0003"]);
  assert.equal(a.listed_total, 3);
  assert.equal(a.outside_view, 1);
  assert.equal(a.without_outline, 1);
  assert.equal(a.restrictions.find((r) => r.notice === "6/0003")!.rings, null);
  assert.match(a.note, /1 listed notices have no published outline/);
});

test("a detail line completes an outline; a compressed day reads the same", async () => {
  _clearTfrCaches();
  const base = tmpBase();
  writeDay(base, D0, [
    run(D0 + 1200),
    listed("6/0004", D0 + 1200, null, { row: null, backfill: true }),
    { kind: "detail", seen: iso(D0 + 2400), notice: "6/0004", citation: "FDC 6/0004", first_seen: iso(D0 + 1200), row: row(D0, null, 40, -100) },
  ], true);
  const a = await buildTfrAt(q(D0 + H), deps(base));
  assert.deepEqual(a.restrictions[0].rings![0][0], [-100, 40]);
});

test("the replay looks back a bounded number of days, and says so when the record is older", async () => {
  _clearTfrCaches();
  const base = tmpBase();
  const longAgo = D0 - (TFR_LOOKBACK_DAYS + 10) * 86400;
  writeDay(base, longAgo, [run(longAgo + 600), listed("6/0100", longAgo + 600, null, { backfill: true })]);
  writeDay(base, D0, [run(D0 + 1200)]);
  const dir = path.join(base, "flightrestrictions");
  fs.writeFileSync(path.join(dir, "_open.json"), JSON.stringify({
    v: 1, started_at: (longAgo + 600) * 1000, last_read_at: NOW_MS - 600_000, last_run_day: "2026-12-05", refused_at: null,
    open: { "6/0100": { first_seen: (longAgo + 600) * 1000, backfill: true, detail: true, entry: { notice: "6/0100", type: "SECURITY", facility: "ZDC", state: "DC", description: "long" }, start: null, end: null } },
  }));
  const a = await buildTfrAt(q(D0 + H), { ...deps(base), recordStartedMs: (longAgo + 600) * 1000 });
  assert.equal(a.complete, false);
  assert.equal(a.from_day, iso(D0 - (TFR_LOOKBACK_DAYS - 1) * 86400).slice(0, 10));
  assert.deepEqual(a.restrictions.map((r) => r.notice), ["6/0100"], "still listed now, so listed then");
  assert.equal(a.restrictions[0].rings, null);
  assert.equal(a.restrictions[0].listed_seen, null);
  assert.match(a.note, /62-day lookback/);
});

// ── route ────────────────────────────────────────────────────────────────────
test("route: 200 with restrictions, 400 with a message, wired once in routes.ts", async () => {
  _clearTfrCaches();
  const base = tmpBase();
  standardRecord(base);
  const app = express();
  registerReplayTfrRoute(app, { baseDir: base, recordStartedMs: (D0 + 1200) * 1000, lastRecordedMs: null });
  const srv = app.listen(0);
  try {
    const port = (srv.address() as { port: number }).port;
    const ok = await fetch(`http://127.0.0.1:${port}/api/data/replay/tfr?at=${D0 + 12 * H}&bbox=-180,-90,180,90`);
    assert.equal(ok.status, 200);
    const body = await ok.json() as { layer: string; restrictions: unknown[] };
    assert.equal(body.layer, "tfr");
    assert.equal(body.restrictions.length, 2);
    const bad = await fetch(`http://127.0.0.1:${port}/api/data/replay/tfr?bbox=-180,-90,180,90`);
    assert.equal(bad.status, 400);
  } finally {
    srv.close();
  }
  assert.equal((await tfrAtAnswer({ at: "nope" })).status, 400);
  const routes = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  assert.equal(routes.split("registerReplayTfrRoute(app)").length - 1, 1);
});

test("datacore boundary: the module imports no trading code", () => {
  const src = fs.readFileSync(new URL("./replayTfr.ts", import.meta.url), "utf8");
  const local = Array.from(src.matchAll(/from "\.\/([^"]+)"/g)).map((m) => m[1]).sort();
  assert.deepEqual(local, ["faaTfrArchive", "viewport"]);
});
