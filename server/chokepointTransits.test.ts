// Strait gate-line crossing record battery (World Replay Part B, chokepoints).
// The S-23 gates, the crossing geometry, one hour's count with its carry, the
// regex pre-filter over a real hour file, the pass over a temp archive (local,
// R2, missing, progress, gzip), the coverage classes, and the boundary.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import {
  GATES, GATES_LEFT_OUT, GATE_SOURCE, coverageValue, crossesGate, seaOf, gateBox, shipClass, countHour, readGateFixes,
  runChokepointPass, coverageClass, chokepointDir, _resetChokepointsForTests, readChokepointRecords, inUsSession,
  COVERAGE_MIN_VESSELS, MAX_FIX_GAP_SEC, CHOKEPOINT_MAX_ATTEMPTS, CHOKEPOINT_READ_MAX_DAYS, CHOKEPOINT_HOURS_PER_PASS_IN_SESSION,
  type Fix, type GateHourOk, type GateHourNoData,
} from "./chokepointTransits";
import type { ColdHourSource } from "./aircraftWindow";

const H = 3600;
const hourName = (sec: number) => new Date(sec * 1000).toISOString().slice(0, 13).replace("T", "-");
const tmpBase = () => fs.mkdtempSync(path.join(os.tmpdir(), "choke-"));
const hormuz = GATES.find((g) => g.id === "hormuz")!;
const gib = GATES.find((g) => g.id === "gibraltar")!;
// two points a few km either side of the Hormuz line's middle, and one far outside its extent
const GULF: [number, number] = [26.0, 56.8];
const OMAN: [number, number] = [25.7, 56.95];

test("gates: six S-23 limit lines, each with its wording, two seas on opposite sides, the source cited; three left out with reasons", () => {
  assert.deepEqual(GATES.map((g) => g.id), ["hormuz", "bab_el_mandeb", "gibraltar", "dover", "bosporus", "singapore"]);
  for (const g of GATES) {
    assert.match(g.s23, /limit/, `${g.id} keeps its S-23 limit`);
    assert.ok(g.s23.includes("°"), `${g.id} keeps S-23's degree values`);
    const s0 = seaOf(g, g.seas[0].ref[0], g.seas[0].ref[1]);
    const s1 = seaOf(g, g.seas[1].ref[0], g.seas[1].ref[1]);
    assert.equal(s0, g.seas[0].name, `${g.id}: ${g.seas[0].name} ref is on its own side`);
    assert.equal(s1, g.seas[1].name, `${g.id}: the two seas lie on opposite sides of the line`);
  }
  assert.equal(GATE_SOURCE, "IHO S-23 (1953); digitized by Sieger 2012, doi:10.1594/PANGAEA.777975, CC BY 3.0");
  assert.deepEqual(GATES_LEFT_OUT.map((x) => x.name), ["Panama Canal", "Suez Canal", "Malacca Strait (north)"]);
  for (const x of GATES_LEFT_OUT) assert.ok(x.why.length > 20);
});

test("geometry: a move across the segment crosses; along it, or across the line beyond its ends, does not", () => {
  assert.equal(crossesGate(hormuz, GULF, OMAN), true);
  assert.equal(crossesGate(hormuz, OMAN, GULF), true);
  assert.equal(crossesGate(hormuz, GULF, [26.05, 56.9]), false, "staying on one side");
  assert.equal(crossesGate(hormuz, [24.0, 60.0], [24.5, 60.4]), false, "far away");
  // the infinite line extended east of Ras al Kuh, beyond the segment's end
  assert.equal(crossesGate(hormuz, [25.7, 58.2], [25.5, 58.2]), false, "across the line but outside the gate");
  assert.equal(seaOf(hormuz, ...GULF), "Persian Gulf");
  assert.equal(seaOf(hormuz, ...OMAN), "Gulf of Oman");
  const b = gateBox(hormuz);
  assert.ok(b.s < 25.8 && b.n > 25.95 && b.w < 56.46 && b.e > 57.3);
  assert.deepEqual(["cargo", "tanker", "passenger", "other", "other"], [shipClass(71), shipClass(84), shipClass(60), shipClass(52), shipClass(undefined)]);
});

const fix = (t: number, i: string, p: [number, number], cls: Fix["cls"] = "cargo"): Fix => ({ t, i, la: p[0], lo: p[1], cls });

test("one hour: distinct crossing vessels by sea and class, box coverage, a back-and-forth counted once, a stale join refused", () => {
  const h = Date.UTC(2026, 11, 4, 10) / 1000;
  const fixes = [
    fix(h + 60, "A", GULF, "tanker"), fix(h + 600, "A", OMAN, "tanker"),           // A: into the Gulf of Oman
    fix(h + 100, "B", GULF), fix(h + 700, "B", [26.02, 56.85]),                    // B: seen, never crosses
    fix(h + 200, "C", OMAN, "passenger"), fix(h + 800, "C", GULF, "passenger"),    // C: across and back
    fix(h + 1400, "C", OMAN, "passenger"),
  ];
  const { records, carry } = countHour(h, fixes, new Map(), "local");
  const r = records.find((x) => x.gate === "hormuz")!;
  assert.equal(r.state, "ok");
  assert.equal(r.hour, "2026-12-04T10");
  assert.equal(r.crossings, 2, "A and C, C once");
  assert.deepEqual(r.dir, { "Persian Gulf": 0, "Gulf of Oman": 2 }, "C's last crossing was into the Gulf of Oman");
  assert.deepEqual(r.class, { cargo: 0, tanker: 1, passenger: 1, other: 0 });
  assert.equal(r.box_vessels, 3);
  assert.equal(r.box_fixes, 7);
  assert.deepEqual(r.box_sides, { "Persian Gulf": 3, "Gulf of Oman": 2 }, "per side of the line: A and C were on both, B only in the Gulf");
  assert.equal(coverageValue(r), 2, "two-sided coverage is the smaller side");
  assert.deepEqual(records.find((x) => x.gate === "dover")!.box_sides, { "English Channel": 0, "North Sea": 0 });
  assert.equal(records.find((x) => x.gate === "dover")!.crossings, 0);
  assert.equal(records.find((x) => x.gate === "dover")!.box_vessels, 0);
  // the next hour joins B's last fix to its first fix across the line
  const next = countHour(h + H, [fix(h + H + 120, "B", OMAN)], carry, "r2").records.find((x) => x.gate === "hormuz")!;
  assert.equal(next.crossings, 1, "a crossing straddling the hour boundary counts in the hour of the first fix past the line");
  assert.equal(next.src, "r2");
  // a join older than the gap limit is not a crossing
  const stale = new Map([["D", fix(h, "D", GULF)]]);
  const late = countHour(h + 3 * H, [fix(h + MAX_FIX_GAP_SEC + 60, "D", OMAN)], stale, "local").records.find((x) => x.gate === "hormuz")!;
  assert.equal(late.crossings, 0);
});

test("the pre-filter keeps only fixes inside a gate box and reads ship types", async () => {
  const dir = tmpBase();
  const fp = path.join(dir, "h.jsonl.gz");
  const rows = [
    { t: 1, i: "211", c: "X", la: 26.0, lo: 56.8, v: 12, h: 90, st: 80 },
    { t: 2, i: "212", la: 50.0, lo: -30.0, st: 70 },            // mid-Atlantic: dropped before parse
    { t: 3, i: "213", c: "Y", la: 36.0, lo: -5.31, st: 60 },     // Gibraltar box
    "garbage",
  ];
  fs.writeFileSync(fp, zlib.gzipSync(rows.map((r) => typeof r === "string" ? r : JSON.stringify(r)).join("\n") + "\n"));
  const got = await readGateFixes(fp, true);
  assert.deepEqual(got!.map((f) => [f.i, f.cls]), [["211", "tanker"], ["213", "passenger"]]);
  assert.equal(await readGateFixes(path.join(dir, "nope.jsonl"), false), null);
  assert.ok(gib);
});

function writeVesselHour(base: string, h: number, rows: object[], gz = false) {
  const dir = path.join(base, "vessels");
  fs.mkdirSync(dir, { recursive: true });
  const body = rows.map((r) => JSON.stringify(r)).join("\n") + "\n";
  fs.writeFileSync(path.join(dir, `${hourName(h)}.jsonl${gz ? ".gz" : ""}`), gz ? zlib.gzipSync(body) : body);
}
const readRecord = (base: string, day: string) => {
  const dir = chokepointDir(base);
  const plain = path.join(dir, `${day}.jsonl`);
  const text = fs.existsSync(plain) ? fs.readFileSync(plain, "utf8") : zlib.gunzipSync(fs.readFileSync(`${plain}.gz`)).toString("utf8");
  return text.split("\n").filter(Boolean).map((l) => JSON.parse(l));
};

test("a pass: oldest hours first, local and R2 read, a missing hour written as no data (never zeros), progress kept, nothing twice", async () => {
  _resetChokepointsForTests();
  const base = tmpBase();
  const nowMs = Date.UTC(2026, 11, 5, 12, 30);
  const first = Math.floor((nowMs / 1000 - 30 * 86400) / H) * H;
  writeVesselHour(base, first, [{ t: first + 60, i: "A", la: GULF[0], lo: GULF[1], st: 80 }, { t: first + 600, i: "A", la: OMAN[0], lo: OMAN[1], st: 80 }]);
  // hour 2 only in R2
  const r2dir = tmpBase();
  const r2fp = path.join(r2dir, "h2.jsonl");
  fs.writeFileSync(r2fp, JSON.stringify({ t: first + H + 30, i: "Z", la: 36.0, lo: -5.31, st: 70 }) + "\n");
  const cold: ColdHourSource & { fetched: number[] } = {
    fetched: [],
    locate: (_k, h) => (h === first + H ? "available" : "absent"),
    async fetch(_k, h) { cold.fetched.push(h); return h === first + H ? { fp: r2fp, gz: false } : null; },
    maxHoursPerRequest: 24,
  };
  const r = await runChokepointPass({ baseDir: base, nowMs, coldSource: cold, hoursPerPass: 3, yieldFn: async () => {} });
  assert.deepEqual([r.processed, r.ok, r.noData, r.crossings], [3, 2, 1, 1]);
  assert.ok(r.pending > 600, "the rest of the 30 days is still to do");
  const day = new Date(first * 1000).toISOString().slice(0, 10);
  const lines = readRecord(base, day);
  const h1 = lines.filter((l) => l.t === first);
  assert.equal(h1.length, 6, "one line per gate");
  assert.equal(h1.find((l) => l.gate === "hormuz").crossings, 1);
  assert.equal(lines.find((l) => l.t === first + H && l.gate === "gibraltar").src, "r2");
  const h3 = lines.filter((l) => l.t === first + 2 * H);
  assert.ok(h3.every((l) => l.state === "no_vessel_data" && l.why === "missing" && !("crossings" in l)), "a missing hour is not zeros");
  assert.deepEqual(cold.fetched, [first + H]);
  // the next pass starts after them
  const r2 = await runChokepointPass({ baseDir: base, nowMs, coldSource: cold, hoursPerPass: 1, yieldFn: async () => {} });
  assert.equal(r2.processed, 1);
  assert.equal(readRecord(base, day).filter((l) => l.t === first).length, 6, "an hour is never written twice");
  const progress = JSON.parse(fs.readFileSync(path.join(chokepointDir(base), "_progress.json"), "utf8"));
  assert.deepEqual(progress.done.slice(0, 4), [first, first + H, first + 2 * H, first + 3 * H]);
});

test("a pass never counts the hour still being written, and gzips day files older than 3 days", async () => {
  _resetChokepointsForTests();
  const base = tmpBase();
  const nowMs = Date.UTC(2026, 11, 5, 12, 10); // 12:10: hour 12 open, hour 11 not settled (15 min)
  const dir = chokepointDir(base);
  fs.mkdirSync(dir, { recursive: true });
  // mark everything done but the last three hours
  const first = Math.floor((nowMs / 1000 - 30 * 86400) / H) * H;
  const done: number[] = [];
  for (let h = first; h <= Date.UTC(2026, 11, 5, 8) / 1000; h += H) done.push(h);
  fs.writeFileSync(path.join(dir, "_progress.json"), JSON.stringify({ v: 1, done }));
  fs.writeFileSync(path.join(dir, "2026-11-20.jsonl"), JSON.stringify({ gate: "hormuz", hour: "2026-11-20T00", t: 1, state: "ok" }) + "\n");
  const r = await runChokepointPass({ baseDir: base, nowMs, coldSource: null, yieldFn: async () => {} });
  assert.equal(r.processed, 2, "hours 09 and 10 only: 11 is settling, 12 is open");
  assert.equal(r.pending, 0);
  assert.ok(fs.existsSync(path.join(dir, "2026-11-20.jsonl.gz")) && !fs.existsSync(path.join(dir, "2026-11-20.jsonl")));
});

test("coverage classes: share of hours with at least two vessels in the box; thin, partial, covered, unknown", () => {
  assert.equal(COVERAGE_MIN_VESSELS, 2);
  const many = Array.from({ length: 168 }, () => 40);
  assert.equal(coverageClass(many).cls, "covered");
  const hormuzLike = Array.from({ length: 168 }, (_, k) => (k % 12 === 0 ? 2 : k % 5 === 0 ? 1 : 0));
  assert.equal(coverageClass(hormuzLike).cls, "thin");
  const bosporusLike = Array.from({ length: 168 }, (_, k) => (k % 2 === 0 ? 3 : 1));
  const b = coverageClass(bosporusLike);
  assert.deepEqual([b.cls, b.share, b.hours], ["partial", 0.5, 168]);
  assert.equal(coverageClass([null, null]).cls, "unknown", "hours without vessel data say nothing about coverage");
  assert.equal(coverageClass([2, 2, 2, 2, 2, 2, 2, 2, 2, 1]).cls, "covered", "90% is covered");
});

// ── durability (the lead's review of #1965, 2026-12-06) ──────────────────────
const NOW_MS = Date.UTC(2026, 11, 5, 3, 30); // a Saturday-night pass, outside the US session
const FIRST = Math.floor((NOW_MS / 1000 - 30 * 86400) / H) * H;
const markDone = (base: string, upTo: number) => {
  const dir = chokepointDir(base);
  fs.mkdirSync(dir, { recursive: true });
  const done: number[] = [];
  for (let h = FIRST; h < upTo; h += H) done.push(h);
  fs.writeFileSync(path.join(dir, "_progress.json"), JSON.stringify({ v: 2, done, attempts: {} }));
};
const quiet = { yieldFn: async () => {} };

test("restart: the carry is rebuilt from the previous hour's own file, so a crossing straddling the boundary still counts", async () => {
  _resetChokepointsForTests();
  const base = tmpBase();
  const h = FIRST + 10 * H;
  markDone(base, h); // every hour before h already counted by an earlier process
  writeVesselHour(base, h - H, [{ t: h - 120, i: "S", la: GULF[0], lo: GULF[1], st: 70 }]);
  writeVesselHour(base, h, [{ t: h + 60, i: "S", la: OMAN[0], lo: OMAN[1], st: 70 }]);
  const r = await runChokepointPass({ baseDir: base, nowMs: NOW_MS, coldSource: null, hoursPerPass: 1, ...quiet });
  assert.deepEqual([r.ok, r.carryRebuilt, r.carryLost, r.crossings], [1, 1, 0, 1]);
  const rec = readChokepointRecords(h, h + H, { baseDir: base }).records.find((x) => x.gate === "hormuz") as GateHourOk;
  assert.equal(rec.crossings, 1);
  assert.equal(rec.carry, true);
});

test("two-sided coverage: hours counted before the change are recounted newest first while their raw hours exist; an unreadable one keeps its old line", async () => {
  _resetChokepointsForTests();
  const base = tmpBase();
  const h = FIRST + 10 * H;
  markDone(base, h + 2 * H);
  const dir = chokepointDir(base);
  // two hours counted the old way (no box_sides); only h+1 still has its raw hour
  const old = (t: number) => GATES.map((g) => JSON.stringify({ gate: g.id, hour: "x", t, state: "ok", src: "local", carry: true, crossings: 0, dir: {}, class: { cargo: 0, tanker: 0, passenger: 0, other: 0 }, box_vessels: 0, box_fixes: 0 })).join("\n") + "\n";
  fs.appendFileSync(path.join(dir, `${new Date(h * 1000).toISOString().slice(0, 10)}.jsonl`), old(h) + old(h + H));
  writeVesselHour(base, h + H, [{ t: h + H + 60, i: "S", la: GULF[0], lo: GULF[1], st: 70 }, { t: h + H + 90, i: "T", la: GULF[0], lo: GULF[1] + 0.01, st: 70 }]);
  const r = await runChokepointPass({ baseDir: base, nowMs: NOW_MS, coldSource: null, hoursPerPass: 1, ...quiet });
  assert.equal(r.recounted, 1, "the readable hour, ahead of the backfill");
  const recs = readChokepointRecords(h, h + 2 * H - 1, { baseDir: base }).records.filter((x) => x.gate === "hormuz") as GateHourOk[];
  const byT = new Map(recs.map((x) => [x.t, x]));
  assert.deepEqual(byT.get(h + H)!.box_sides, { "Persian Gulf": 2, "Gulf of Oman": 0 });
  assert.equal(byT.get(h)!.box_sides, undefined, "no raw hour: never recounted, never overwritten with no data");
  assert.equal(byT.get(h)!.state, "ok");
  assert.equal(coverageValue(byT.get(h)), null, "a line without sides is not counted toward coverage");
});

test("restart with no readable previous hour: the hour says carry false, its count is a floor", async () => {
  _resetChokepointsForTests();
  const base = tmpBase();
  const h = FIRST + 10 * H;
  markDone(base, h);
  writeVesselHour(base, h, [{ t: h + 60, i: "S", la: OMAN[0], lo: OMAN[1], st: 70 }]);
  const r = await runChokepointPass({ baseDir: base, nowMs: NOW_MS, coldSource: null, hoursPerPass: 1, ...quiet });
  assert.deepEqual([r.carryRebuilt, r.carryLost], [0, 1]);
  const recs = readChokepointRecords(h, h + H, { baseDir: base }).records as GateHourOk[];
  assert.equal(recs.length, 6);
  assert.ok(recs.every((x) => x.carry === false));
});

test("a crash between appending an hour and saving progress re-appends it; the one reader keeps the LAST line per gate-hour", async () => {
  _resetChokepointsForTests();
  const base = tmpBase();
  const h = FIRST + 10 * H;
  markDone(base, h);
  writeVesselHour(base, h, [{ t: h + 60, i: "S", la: GULF[0], lo: GULF[1], st: 70 }]);
  await runChokepointPass({ baseDir: base, nowMs: NOW_MS, coldSource: null, hoursPerPass: 1, ...quiet });
  markDone(base, h); // the progress save "never happened"
  _resetChokepointsForTests();
  await runChokepointPass({ baseDir: base, nowMs: NOW_MS, coldSource: null, hoursPerPass: 1, ...quiet });
  const day = new Date(h * 1000).toISOString().slice(0, 10);
  assert.equal(readRecord(base, day).filter((l) => l.t === h).length, 12, "the hour is in the file twice");
  // a later line for one gate-hour replaces the earlier one
  fs.appendFileSync(path.join(chokepointDir(base), `${day}.jsonl`),
    JSON.stringify({ gate: "hormuz", hour: "x", t: h, state: "ok", src: "local", carry: true, crossings: 99, dir: {}, class: { cargo: 0, tanker: 0, passenger: 0, other: 0 }, box_vessels: 5, box_fixes: 5 }) + "\nnot json\n");
  const read = readChokepointRecords(h, h + H, { baseDir: base });
  assert.equal(read.records.length, 6, "one record per gate-hour");
  assert.equal(read.superseded, 7);
  assert.equal(read.unreadable, 1);
  assert.equal((read.records.find((x) => x.gate === "hormuz") as GateHourOk).crossings, 99, "last line wins");
});

test("the reader reads a compressed day before its late plain lines, filters gates, and is bounded in days", () => {
  const base = tmpBase();
  const dir = chokepointDir(base);
  fs.mkdirSync(dir, { recursive: true });
  const t = Date.UTC(2026, 10, 20, 5) / 1000;
  const line = (n: number) => JSON.stringify({ gate: "dover", hour: "2026-11-20T05", t, state: "ok", src: "local", carry: true, crossings: n, dir: {}, class: { cargo: 0, tanker: 0, passenger: 0, other: 0 }, box_vessels: 1, box_fixes: 1 });
  fs.writeFileSync(path.join(dir, "2026-11-20.jsonl.gz"), zlib.gzipSync(line(1) + "\n"));
  fs.writeFileSync(path.join(dir, "2026-11-20.jsonl"), line(2) + "\n");
  const r = readChokepointRecords(t, t + H, { baseDir: base });
  assert.equal((r.records[0] as GateHourOk).crossings, 2);
  assert.equal(readChokepointRecords(t, t + H, { baseDir: base, gates: ["hormuz"] }).records.length, 0);
  assert.equal(readChokepointRecords(t - 90 * 86400, t + H, { baseDir: base }).days_read.length, CHOKEPOINT_READ_MAX_DAYS);
});

test("a failed R2 fetch is retried, not written: no line and not done until the attempts run out, then no_vessel_data with the count", async () => {
  _resetChokepointsForTests();
  const base = tmpBase();
  const h = FIRST + 10 * H;
  markDone(base, h);
  let fail = true;
  const r2dir = tmpBase();
  const r2fp = path.join(r2dir, "ok.jsonl");
  fs.writeFileSync(r2fp, JSON.stringify({ t: h + 60, i: "S", la: GULF[0], lo: GULF[1], st: 70 }) + "\n");
  const cold: ColdHourSource = {
    locate: (_k, x) => (x === h || x === h + H ? "available" : "absent"),
    async fetch(_k, x) { return fail || x !== h ? null : { fp: r2fp, gz: false }; },
    maxHoursPerRequest: 24,
  };
  const day = new Date(h * 1000).toISOString().slice(0, 10);
  const p1 = await runChokepointPass({ baseDir: base, nowMs: NOW_MS, coldSource: cold, hoursPerPass: 1, ...quiet });
  assert.deepEqual([p1.retrying, p1.processed], [1, 0]);
  assert.equal(fs.existsSync(path.join(chokepointDir(base), `${day}.jsonl`)), false, "nothing appended for a transient failure");
  const prog = JSON.parse(fs.readFileSync(path.join(chokepointDir(base), "_progress.json"), "utf8"));
  assert.equal(prog.attempts[String(h)], 1);
  assert.ok(!prog.done.includes(h));
  // R2 answers on the next pass: the hour is counted normally and its attempts cleared
  fail = false;
  const p2 = await runChokepointPass({ baseDir: base, nowMs: NOW_MS, coldSource: cold, hoursPerPass: 1, ...quiet });
  assert.deepEqual([p2.ok, p2.retrying], [1, 0]);
  const prog2 = JSON.parse(fs.readFileSync(path.join(chokepointDir(base), "_progress.json"), "utf8"));
  assert.equal(prog2.attempts[String(h)], undefined);
  // the next hour never fetches: retried up to the bound, then written with its attempt count
  let last;
  for (let k = 0; k < CHOKEPOINT_MAX_ATTEMPTS; k++) last = await runChokepointPass({ baseDir: base, nowMs: NOW_MS, coldSource: cold, hoursPerPass: 1, ...quiet });
  assert.equal(last!.noData, 1);
  const lines = readChokepointRecords(h + H, h + 2 * H, { baseDir: base }).records as GateHourNoData[];
  assert.ok(lines.length === 6 && lines.every((x) => x.state === "no_vessel_data" && x.why === "fetch_failed" && x.attempts === CHOKEPOINT_MAX_ATTEMPTS));
});

test("missing with no cold tier wired: final for a young hour, retried for one old enough to have moved to R2", async () => {
  _resetChokepointsForTests();
  const base = tmpBase();
  const old = FIRST + 2 * H; // 30 days old
  markDone(base, old);
  const p = await runChokepointPass({ baseDir: base, nowMs: NOW_MS, coldSource: null, hoursPerPass: 1, ...quiet });
  assert.deepEqual([p.retrying, p.noData], [1, 0], "an old hour may be in R2: not final without the cold tier");
  _resetChokepointsForTests();
  const base2 = tmpBase();
  const young = Math.floor((NOW_MS / 1000 - 2 * 86400) / H) * H;
  markDone(base2, young);
  const q = await runChokepointPass({ baseDir: base2, nowMs: NOW_MS, coldSource: null, hoursPerPass: 1, ...quiet });
  assert.deepEqual([q.retrying, q.noData], [0, 1], "a young hour is always local: missing is final");
});

test("during the US session a pass does one hour; outside it, the backfill batch", () => {
  assert.equal(inUsSession(Date.UTC(2026, 11, 7, 15, 0)), true, "Monday 10:00 ET");
  assert.equal(inUsSession(Date.UTC(2026, 11, 7, 21, 30)), false, "Monday 16:30 ET");
  assert.equal(inUsSession(Date.UTC(2026, 11, 5, 15, 0)), false, "Saturday");
  assert.equal(CHOKEPOINT_HOURS_PER_PASS_IN_SESSION, 1);
});

test("the job is booted once from routes.ts and registered in the heartbeat registry", () => {
  const routes = fs.readFileSync(new URL("./routes.ts", import.meta.url), "utf8");
  assert.equal(routes.split("bootChokepointTransits()").length - 1, 1);
  const hb = fs.readFileSync(new URL("./jobHeartbeat.ts", import.meta.url), "utf8");
  assert.match(hb, /id: "chokepoint_transits"[\s\S]{0,200}source: "server\/chokepointTransits\.ts"/);
});

test("datacore boundary: no trading imports", () => {
  const src = fs.readFileSync(new URL("./chokepointTransits.ts", import.meta.url), "utf8");
  const local = Array.from(src.matchAll(/from "\.\/([^"]+)"/g)).map((m) => m[1]).sort();
  assert.deepEqual(local, ["aircraftWindow", "datacoreArchive", "gzipDayFile", "jobHeartbeat"]);
});
