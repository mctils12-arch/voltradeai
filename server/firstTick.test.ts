// firstTick — the scheduled jobs look at their window about two minutes after a
// restart, not one interval later (open_questions.md jw-1; 2026-12-29).
// Run: npx tsx --test server/firstTick.test.ts
import { test, mock } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FIRST_TICK_S, scheduleFirstTick, type FirstTickJob } from "./firstTick";
import { EVENT_STUDY_FIRST_TICK_MS } from "./eventStudy";
import { FINISHED_WEEK_MS, bootWalkforward, finishedWeek, isoWeekKey } from "./walkforward";
import { bootEdgeP2, edgeP2Root } from "./edgeP2";
import { EARNINGS_QOQ_WINDOW_END_MIN } from "./earningsQoq";
import { bootForm4Completeness, form4NightDone, _resetForm4CompletenessForTests, writeCompletenessState, writeRefillState, type CompletenessRun, type RefillRun } from "./edgarForm4Completeness";
import { boot13FCompleteness, filings13fNightDone, _reset13FCompletenessForTests, type Completeness13FRun } from "./edgar13fCompleteness";
import { settleOpenAttempt } from "./xbrlFrames";
import { DTCC_TRS_GATE2_WAITS_FOR } from "./dtccTrsGate2";
import { JOB_REGISTRY, heartbeatStore } from "./jobHeartbeat";

const here = path.dirname(fileURLToPath(import.meta.url));
// a heartbeat store of this run's own, set before anything asks for one
const HB_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "ft-hb-"));
process.env.DATA_DIR = HB_DIR;
process.on("exit", () => fs.rmSync(HB_DIR, { recursive: true, force: true }));
const runs = (id: string) => (heartbeatStore().snapshot().jobs[id] ?? []).length;
const JOBS = Object.keys(FIRST_TICK_S) as FirstTickJob[];
const SAT_07_ET = Date.parse("2026-11-07T12:00:00Z");
const SUN_11_ET = Date.parse("2026-11-08T16:00:00Z");
const NIGHT_03_ET = Date.parse("2026-11-10T08:00:00Z"); // Tuesday 03:00 ET
const MORNING_07_ET = Date.parse("2026-11-10T12:00:00Z");
const MIN = 60_000;
/** server/skyNight.ts looks three minutes after a start */
const SKY_FIRST_LOOK_S = 180;

test("every job looks 1.5 to 5 minutes after boot, no two together, in the order the jobs need", () => {
  const at = Object.values(FIRST_TICK_S);
  assert.ok(at.every((s) => s >= 90 && s <= 300), at.join(","));
  assert.equal(new Set(at).size, at.length);
  assert.ok(!at.some((s) => s * 1000 === EVENT_STUDY_FIRST_TICK_MS));
  assert.ok(FIRST_TICK_S.walkforward_weekly * 1000 < EVENT_STUDY_FIRST_TICK_MS, "the study waits for the walk-forward, not the other way round");
  for (const id of ["price_panel_build", "dtcc_trs_panel_daily", "nasr_refresh_nightly", "snapshot_refresh_nightly", "form4_completeness_nightly", "xbrl_frames_nightly"] as const) {
    assert.ok(FIRST_TICK_S[id] < SKY_FIRST_LOOK_S, `${id} runs between midnight and 03:00 ET and looks before the sky night, which waits for it`);
  }
  for (const id of DTCC_TRS_GATE2_WAITS_FOR) {
    if (id in FIRST_TICK_S) assert.ok(FIRST_TICK_S[id as FirstTickJob] < FIRST_TICK_S.dtcc_trs_gate2_weekly, `${id} looks before the job that waits for it`);
  }
});

test("each job's own module asks for its first look and keeps its interval", () => {
  for (const id of JOBS) {
    const spec = JOB_REGISTRY.find((j) => j.id === id);
    assert.ok(spec, `${id} is in the registry`);
    const src = fs.readFileSync(path.join(here, "..", spec.source.split(" ")[0]), "utf8");
    assert.ok(src.includes(`scheduleFirstTick("${id}", `), `${spec.source} asks for ${id}`);
    assert.ok(src.includes("setInterval("), `${spec.source} keeps its interval`);
  }
});

test("a job cut at 18:35 on a Sunday gets another look inside its hour: 30 minutes after boot was too late", () => {
  const cutAt = 18 * 60 + 35;
  assert.ok(cutAt + FIRST_TICK_S.earnings_qoq_weekly / 60 < EARNINGS_QOQ_WINDOW_END_MIN);
  assert.ok(cutAt + 30 >= EARNINGS_QOQ_WINDOW_END_MIN);
});

test("one look at its time, and none after a crash", () => {
  mock.timers.enable({ apis: ["setTimeout"] });
  const quiet = mock.method(console, "error", () => {});
  try {
    const seen: string[] = [];
    scheduleFirstTick("walkforward_weekly", () => { seen.push("after a release"); }, () => false);
    scheduleFirstTick("walkforward_weekly", () => { seen.push("after a crash"); }, () => true);
    mock.timers.tick(FIRST_TICK_S.walkforward_weekly * 1000 - 1);
    assert.deepEqual(seen, []);
    mock.timers.tick(1);
    assert.deepEqual(seen, ["after a release"]);
    assert.match(String(quiet.mock.calls[0]?.arguments[0]), /walkforward_weekly: the previous process crashed/);
    mock.timers.tick(60 * MIN);
    assert.equal(seen.length, 1);
  } finally { quiet.mock.restore(); mock.timers.reset(); }
});

test("walk-forward: a server that lives two minutes looks at its week", () => {
  // Observed without Python: with no price panel in DATA_DIR the look is a "skipped" run.
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "ft-wf-"));
  mock.timers.enable({ apis: ["setTimeout", "setInterval", "Date"], now: SAT_07_ET });
  try {
    bootWalkforward({ DATA_DIR: tmp, PATH: "/usr/bin" });
    assert.equal(runs("walkforward_weekly"), 0, "nothing runs at boot itself");
    mock.timers.tick(FIRST_TICK_S.walkforward_weekly * 1000);
    assert.equal(runs("walkforward_weekly"), 1);
    mock.timers.tick(2 * 60 * MIN);
    assert.equal(runs("walkforward_weekly"), 1, "the week is attempted once");
  } finally { mock.timers.reset(); fs.rmSync(tmp, { recursive: true, force: true }); }
});

test("edge P2: a result from this morning, written by an older version, is not run again after a release", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "ft-p2-"));
  const env = { DATA_DIR: tmp, PATH: "/usr/bin" };
  const root = edgeP2Root(env);
  fs.mkdirSync(root, { recursive: true });
  fs.writeFileSync(path.join(root, "latest.json"), JSON.stringify({ code_version: "0.0.1", generated_at: "2026-11-08T15:30:00Z", panel: { build_id: "b1" } }));
  mock.timers.enable({ apis: ["setTimeout", "setInterval", "Date"], now: SUN_11_ET });
  try {
    bootEdgeP2(env);
    mock.timers.tick(4 * 60 * MIN);
    assert.equal(runs("edge_p2_weekly"), 0, "neither a run nor a skip over the finished one");
  } finally { mock.timers.reset(); fs.rmSync(tmp, { recursive: true, force: true }); }
});

test("finishedWeek: this weekend's result settles the week; last week's, a Monday catch-up's and a damaged one do not", () => {
  const sun = Date.parse("2026-11-08T20:59:00Z");
  const W = isoWeekKey("2026-11-08");
  assert.equal(finishedWeek("2026-11-07T11:20:00Z", sun), W, "Saturday 06:20 ET, read Sunday 15:59 ET");
  assert.equal(finishedWeek("2026-11-08T15:00:00+00:00", sun), W);
  assert.equal(finishedWeek("2026-11-02T00:30:00Z", sun), "", "last Sunday");
  assert.equal(finishedWeek("2026-11-03T00:30:00Z", sun), "", "Monday evening is in the same ISO week, and is last Sunday's catch-up");
  assert.equal(finishedWeek(new Date(sun - FINISHED_WEEK_MS).toISOString(), sun), "");
  assert.equal(finishedWeek("2027-01-01T00:00:00Z", sun), "", "a time to come");
  for (const bad of [null, undefined, "", "soon"]) assert.equal(finishedWeek(bad, sun), "");
  // 00:30 UTC on Monday is Sunday evening in New York
  assert.equal(finishedWeek("2026-11-09T00:30:00Z", Date.parse("2026-11-09T01:00:00Z")), W);
});

const form4 = (finished_at: string, refused = false) => ({ finished_at, refused, status: "ok", detail: "", days: [] }) as unknown as CompletenessRun;
const refill = (finished_at: string) => ({ finished_at, status: "ok", detail: "" }) as unknown as RefillRun;

test("Form 4: the night is over when both halves were written tonight; a pass cut between them starts again", () => {
  const now = NIGHT_03_ET;
  const tonight = "2026-11-10T07:20:00Z", last = "2026-11-09T07:20:00Z";
  assert.equal(form4NightDone(now, null, null, true), false);
  assert.equal(form4NightDone(now, form4(last), refill(last), true), false);
  assert.equal(form4NightDone(now, form4(tonight), refill(last), true), false, "cut before the older days");
  assert.equal(form4NightDone(now, form4(tonight), refill(tonight), true), true);
  assert.equal(form4NightDone(now, form4(tonight), null, false), true, "older days switched off");
  assert.equal(form4NightDone(now, form4(tonight, true), refill(last), true), true, "SEC refused: not asked again tonight");
  assert.equal(form4NightDone(now, form4("nonsense"), null, false), false);
});

test("Form 4 and 13F after a restart: a finished pass asks SEC nothing, a missing one starts", async () => {
  const realFetch = globalThis.fetch;
  let asked = 0;
  globalThis.fetch = (async () => { asked++; return new Response("", { status: 403 }); }) as typeof fetch;
  const start = async (boot: () => void, id: FirstTickJob, now: number) => {
    const before = runs(id);
    mock.timers.enable({ apis: ["setTimeout", "setInterval", "Date"], now });
    try {
      boot();
      mock.timers.tick(FIRST_TICK_S[id] * 1000);
      return runs(id) - before;
    } finally { mock.timers.reset(); }
  };
  const env = { DATA_DIR: HB_DIR };
  const state13f = (at: string) => JSON.stringify({ finished_at: at, status: "ok", detail: "" });
  const written = () => fs.readdirSync(HB_DIR).filter((f) => /13f/i.test(f));
  try {
    writeCompletenessState(form4("2026-11-10T07:20:00Z"));
    writeRefillState(refill("2026-11-10T07:25:00Z"));
    assert.equal(await start(() => bootForm4Completeness(env), "form4_completeness_nightly", NIGHT_03_ET), 0);
    assert.equal(asked, 0);
    _resetForm4CompletenessForTests();
    assert.deepEqual(written(), []);
    writeCompletenessState(form4("2026-11-09T07:20:00Z"));
    assert.equal(await start(() => bootForm4Completeness(env), "form4_completeness_nightly", NIGHT_03_ET), 1);
    _resetForm4CompletenessForTests();
    assert.equal(await start(() => boot13FCompleteness(env), "filings13f_completeness_nightly", MORNING_07_ET), 1);
    _reset13FCompletenessForTests();
  } finally { globalThis.fetch = realFetch; }
  const run = JSON.parse(state13f("2026-11-10T11:30:00Z")) as Completeness13FRun;
  assert.equal(filings13fNightDone(MORNING_07_ET, run), true);
  assert.equal(filings13fNightDone(MORNING_07_ET + 24 * 60 * MIN, run), false);
  assert.equal(filings13fNightDone(MORNING_07_ET, null), false);
});

test("XBRL: a read cut by a release is not one of the night's two tries, a read that crashed the server is", () => {
  const cut = { attempts: 2, attempt_open: true, attempt_day: "2026-11-10" };
  assert.deepEqual(settleOpenAttempt(cut, false), { attempts: 1, attempt_open: false, attempt_day: "2026-11-10" });
  assert.deepEqual(settleOpenAttempt(cut, true), { attempts: 2, attempt_open: false, attempt_day: "2026-11-10" });
  assert.equal(settleOpenAttempt({ attempts: 0, attempt_open: true }, false).attempts, 0);
  const ended = { attempts: 1, attempt_open: false };
  assert.equal(settleOpenAttempt(ended, false), ended, "a read that ended is left as it is");
  const older = { attempts: 1 };
  assert.equal(settleOpenAttempt(older, false), older, "a file from before this release");
});
