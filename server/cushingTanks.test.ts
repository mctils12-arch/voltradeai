// cushingTanks: what the oil tank layer is sent, which copy is served, and the daily run.
// npx tsx --test server/cushingTanks.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  COUNT_CHANGE_SHARE, CUSHING_TANKS_ROW, combinedTotal, cushingTanksFreshRow, cushingTanksRowNow, type FreshFacts,
  CUSHING_TANKS_ACCURACY, CUSHING_TANKS_JOB, CUSHING_TANKS_TIMEOUT_MS, CUSHING_TANKS_WINDOW_END_MIN, CUSHING_TANKS_WINDOW_START_MIN, LEVEL_MAX_AGE_DAYS, READ_MIN_R_M,
  checkReadings, cushingTanksEnabled, cushingTanksPayload, cushingTanksRoot, decideCushingTanks, inCushingTanksWindow, loadCushingTanks,
  parseCushingTanksSummary, pickReadings, runCushingTanks, tankHistory, type TankReadings, type TankRow,
} from "./cushingTanks";
import { buildFreshnessTable } from "./freshnessTable";
import { JOB_REGISTRY } from "./jobHeartbeat";
import type { WalkforwardExec } from "./walkforward";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const read = (p: string) => fs.readFileSync(path.join(root, p), "utf8");
const pic = (date: string) => ({ date, name: `S2A_${date}`, sun: 30, mbbl: 20 });
const doc = (dates: string[], tanks: TankReadings["tanks"], method = 1): TankReadings =>
  ({ method, checked: "2026-12-30T00:00:00+00:00", pictures: dates.map(pic), tanks, hub: dates.map((date) => ({ date, mbbl: 27, pictures: 3 })), eia: [["2026-12-18", 25.452]] });
const tank = (id: string, more: Partial<TankRow> = {}): TankRow => ({ id, lon: -96.75, lat: 35.94, r: 40, wall: 15, roof: "floating", ...more });

test("a tank's level is its newest reading with that picture's date; what can't be read has no number and says why", () => {
  const r = doc(["2026-10-01", "2026-12-19", "2026-12-24"], { a: [10, 50, 62], b: [10, 44, null], old: [70, null, null], small: [1, 2, 3], shut: [5, 5, 5] });
  const out = cushingTanksPayload(r, [tank("a"), tank("b"), tank("old"), tank("small", { r: READ_MIN_R_M - 1 }), tank("shut", { roof: "fixed" }), tank("gone", { roof: "none" }), tank("never")]);
  const by = Object.fromEntries(out.tanks.map((t) => [t.id, t]));
  assert.deepEqual([by.a.k, by.a.pct, by.a.date], ["r", 62, "2026-12-24"]);
  assert.deepEqual([by.b.k, by.b.pct, by.b.date], ["r", 44, "2026-12-19"], "the older picture's own date");
  assert.deepEqual([by.old.k, by.old.pct], ["n", undefined], `${LEVEL_MAX_AGE_DAYS} days is the oldest level shown`);
  assert.equal(by.small.k, "s"); assert.equal(by.shut.k, "f"); assert.equal(by.never.k, "n");
  for (const k of ["old", "small", "shut", "never"]) assert.ok(!("pct" in by[k]), `${k} must carry no number`);
  assert.ok(!by.gone, "a tank that is no longer there is not drawn");
  assert.deepEqual(out.counts, { r: 2, n: 2, f: 1, s: 1 });
  assert.equal(out.picture, "2026-12-24");
  assert.deepEqual(tankHistory(r, [tank("b")], "b"), { id: "b", levels: [["2026-10-01", 10], ["2026-12-19", 44]] });
  assert.equal(tankHistory(r, [tank("shut", { roof: "fixed" })], "shut"), null);
  assert.equal(tankHistory(r, [tank("a")], "nope"), null);
});

test("the volume's copy is served while it is whole, of the same method and as far along; else the shipped one", () => {
  const b = doc(["2026-12-24"], { a: [1] }), ahead = doc(["2026-12-24", "2027-01-03"], { a: [1, 2] });
  assert.equal(pickReadings(b, ahead), ahead);
  assert.equal(pickReadings(b, doc(["2026-12-01"], { a: [1] })), b);
  assert.equal(pickReadings(b, doc(["2027-02-01"], { a: [1] }, 2)), b);
  assert.equal(pickReadings(null, ahead), ahead);
  assert.equal(checkReadings({ ...b, tanks: { a: [1, 2] } }), null, "a row that doesn't match the pictures");
  assert.equal(checkReadings({ ...b, pictures: [] }), null);
  assert.equal(checkReadings("x"), null);
});

test("the shipped file: whole, the size it should be, and off the volume a new copy is picked up", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "tanks-"));
  try {
    const env = { DATA_DIR: dir };
    const a = loadCushingTanks(env);
    assert.ok(a.readings && a.readings.pictures.length >= 280 && a.tanks.length >= 320);
    const p = cushingTanksPayload(a.readings!, a.tanks);
    assert.ok(p.counts.r >= 150, `${p.counts.r} tanks with a level`);
    assert.ok(p.tanks.every((t) => t.k === "r" ? t.pct! >= 0 && t.pct! <= 100 && !!t.date : t.pct === undefined));
    assert.ok(JSON.stringify(p).length < 90_000, "what the browser is sent stays small");
    const first = loadCushingTanks(env);
    assert.equal(first.readings, a.readings, "read once, not at every request");
    fs.mkdirSync(cushingTanksRoot(env), { recursive: true });
    const more = { ...a.readings!, pictures: [...a.readings!.pictures, pic("2027-01-03")], hub: [...a.readings!.hub, { date: "2027-01-03", mbbl: 26, pictures: 3 }],
      tanks: Object.fromEntries(Object.entries(a.readings!.tanks).map(([k, v]) => [k, [...v, 50]])) };
    fs.writeFileSync(path.join(cushingTanksRoot(env), "readings.json"), JSON.stringify(more));
    assert.equal(cushingTanksPayload(loadCushingTanks(env).readings!, a.tanks).picture, "2027-01-03");
    assert.equal(loadCushingTanks({ ...env, VOLTRADE_CUSHING_TANKS: "0" }).readings!.pictures.length, a.readings!.pictures.length, "switched off: the shipped file");
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});

test("once a day, 05:00 to 07:30 ET, never in market hours; not again after a restart", () => {
  const at = Date.parse("2026-12-30T10:30:00Z"); // 05:30 EST
  const s = { enabled: true, lastFinishedAt: null as string | null, lastAttemptDay: "" };
  assert.equal(inCushingTanksWindow(at), true);
  assert.equal(inCushingTanksWindow(Date.parse("2026-12-30T12:30:00Z")), false);
  assert.equal(inCushingTanksWindow(Date.parse("2026-07-15T09:10:00Z")), true, "summer time");
  assert.deepEqual(decideCushingTanks(at, s), { action: "run", day: "2026-12-30", reason: "no run yet" });
  assert.equal(decideCushingTanks(at, { ...s, enabled: false }).action, "idle");
  assert.equal(decideCushingTanks(at, { ...s, lastAttemptDay: "2026-12-30" }).action, "idle");
  assert.equal(decideCushingTanks(at, { ...s, lastFinishedAt: "2026-12-30T10:05:00Z" }).action, "idle");
  assert.equal(decideCushingTanks(at, { ...s, lastFinishedAt: "2026-12-29T10:05:00Z" }).action, "run");
  const job = JOB_REGISTRY.find((j) => j.id === CUSHING_TANKS_JOB);
  assert.ok(job && job.kind === "daily" && job.source === "server/cushingTanks.ts");
  if (job?.kind === "daily") {
    assert.equal(job.dueMin, CUSHING_TANKS_WINDOW_START_MIN);
    assert.ok(job.graceMs >= (CUSHING_TANKS_WINDOW_END_MIN - CUSHING_TANKS_WINDOW_START_MIN) * 60_000 + CUSHING_TANKS_TIMEOUT_MS);
    assert.ok(CUSHING_TANKS_WINDOW_END_MIN * 60_000 + CUSHING_TANKS_TIMEOUT_MS < 9.25 * 3600_000, "over before the market's quiet time starts");
    for (const v of [undefined, "1", "0", "off"]) assert.equal(job.enabledWhen!(v === undefined ? {} : { VOLTRADE_CUSHING_TANKS: v }), cushingTanksEnabled(v === undefined ? {} : { VOLTRADE_CUSHING_TANKS: v }));
  }
});

test("the run: one low-priority process with a limit; its summary, a failure and a kill each read as what they are", async () => {
  let cmd = "", opts: Record<string, unknown> = {};
  const line = JSON.stringify({ status: "ok", new: 1, left: 0, last_picture: "2027-01-03", last_eia: "2027-01-01", detail: "2027-01-03 read" });
  const ok: WalkforwardExec = async (c, o) => { cmd = c; opts = o as Record<string, unknown>; return { stdout: `noise\n${line}\n`, stderr: "" }; };
  assert.deepEqual(await runCushingTanks({ DATA_DIR: "/x" }, ok), { status: "ok", detail: "newest picture 2027-01-03, EIA to 2027-01-01; 2027-01-03 read" });
  assert.equal(cmd, 'nice -n 19 python3 cushing_tanks.py --run --out "/x/cushing_tanks"');
  assert.equal(opts.timeout, CUSHING_TANKS_TIMEOUT_MS);
  assert.equal((opts.env as Record<string, string>).OPENBLAS_NUM_THREADS, "1");
  const fail: WalkforwardExec = async () => { throw Object.assign(new Error("exit 1"), { code: 1, stdout: JSON.stringify({ status: "error", detail: "URLError: no answer" }) }); };
  assert.deepEqual(await runCushingTanks({}, fail), { status: "error", detail: "URLError: no answer" });
  const killed: WalkforwardExec = async () => { throw Object.assign(new Error("killed"), { killed: true }); };
  assert.match((await runCushingTanks({}, killed)).detail, /10-minute budget/);
  assert.equal(parseCushingTanksSummary("Traceback"), null);
});

test("wired: the route and the job start with the server, and the build ships what they read", () => {
  const routes = read("server/routes.ts");
  assert.match(routes, /registerCushingTanks\(app\);/); assert.match(routes, /bootCushingTanks\(\);/);
  assert.match(read("script/build.ts"), /cp\("datacore\/cushing_tanks", "dist\/datacore\/cushing_tanks"/);
  assert.match(read("cushing_tanks.py"), new RegExp(`READ_MIN_R_M = ${READ_MIN_R_M}\\.0`), "one smallest tank in both files");
  // the bot's own code never reads it
  for (const f of ["bot_engine.py", "server/bot.ts"]) if (fs.existsSync(path.join(root, f))) assert.doesNotMatch(read(f), /cushing_tanks|cushingTanks/);
  assert.ok(CUSHING_TANKS_ACCURACY.hub.averageMbbl > 1 && CUSHING_TANKS_ACCURACY.tank.over20Share > 0, "the error is stated");
});

test("freshness: waiting on clouds reads apart from a feed that broke", () => {
  const at = Date.parse("2026-12-30T15:00:00Z");
  const f: FreshFacts = { checked: "2026-12-30T10:12:00+00:00", picture: "2026-12-24", after: [{ date: "2026-12-29", why: "cloud" }], usualDays: 9, longestDays: 30 };
  const now = cushingTanksFreshRow(f, true, at);
  assert.equal(now.status, "fresh");
  assert.equal(now.newest, "2026-12-24T00:00:00.000Z");
  assert.equal(now.note, "Last looked Dec 30, 2026, 10:12 UTC. The one pass since the newest clear picture, on Dec 29, 2026, was too cloudy or unclear. Over the past year a clear picture came every 9 days on average, and the longest wait was 30 days.");
  const wait = cushingTanksFreshRow({ ...f, picture: "2026-12-12", after: [{ date: "2026-12-19", why: "cloud" }, { date: "2026-12-29", why: "cloud" }] }, true, at);
  assert.equal(wait.status, "event");
  assert.equal(wait.status_text, "waiting on clouds");
  assert.match(wait.note!, /Both passes since the newest clear picture were too cloudy or unclear, the last on Dec 29, 2026/);
  const notLooking = cushingTanksFreshRow({ ...f, checked: "2026-12-27T10:12:00+00:00" }, true, at);
  assert.equal(notLooking.status, "late");
  assert.equal(notLooking.status_text, "not looking");
  assert.equal(cushingTanksFreshRow({ ...f, checked: "2026-12-20T10:12:00+00:00" }, true, at).status, "stale");
  const none = cushingTanksFreshRow({ ...f, picture: "2026-12-10", after: [{ date: "2026-12-15", why: "cloud" }] }, true, at);
  assert.equal(none.status, "late");
  assert.equal(none.status_text, "no pictures arriving");
  assert.equal(cushingTanksFreshRow(f, false, at).status, "off");
  assert.equal(cushingTanksFreshRow(null, true, at).status, "dead");
});

test("freshness: the dates come from the shipped file, and the table carries the row", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "tanks-fresh-"));
  const row = cushingTanksRowNow({ DATA_DIR: dir }, Date.parse("2026-12-30T01:00:00Z"));
  assert.equal(row.id, CUSHING_TANKS_ROW);
  assert.equal(row.explain, true);
  assert.ok(row.cadence_h! >= 5 * 24 && row.cadence_h! <= 15 * 24, `usual gap ${row.cadence_h! / 24} days`);
  const t = buildFreshnessTable({ streams: null, faa: { cifp: null, dtpp: null, nasr: null, aero: null }, jobs: null, own: [row] }, Date.now());
  assert.ok(t.rows.some((r) => r.id === CUSHING_TANKS_ROW));
});

test("the combined total carries the government's last count forward by our own change, and is absent without a newer picture", () => {
  const r = doc(["2026-12-14", "2026-12-24"], {});
  r.hub = [{ date: "2026-12-14", mbbl: 26, pictures: 3 }, { date: "2026-12-24", mbbl: 31, pictures: 3 }];
  r.eia = [["2026-12-18", 25]];
  assert.deepEqual(combinedTotal(r), { mbbl: Math.round((25 + COUNT_CHANGE_SHARE * 3) * 10) / 10, date: "2026-12-24", week: "2026-12-18", count: 25 }); // ours stood at 28 that week
  r.eia = [["2026-12-25", 25]];
  assert.equal(combinedTotal(r), null);
});
