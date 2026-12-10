// [REPAIR] 2026-12-10 (open_questions.md jw-1): job:earnings_qoq_weekly read
// errored "interrupted" from Sunday 2026-12-06 23:57Z for a week — a merge
// restarted the server inside its 18:00-19:00 ET window and the new process's
// first tick (30 min after boot) landed outside it.

import { test } from "node:test";
import assert from "node:assert/strict";
import { closeInterruptedRuns, type HeartbeatFile, type JobRun } from "./jobHeartbeat";
import {
  RERUN_MAX_DAYS_LATER,
  RERUN_NOT_OPTED,
  RERUN_OPT_IN,
  interruptedSince,
  rerunCoverage,
  rerunDecision,
  rerunDetailPrefix,
} from "./jobRerun";
import { decideEarningsQoq, inEarningsQoqWindow } from "./earningsQoq";

const T = (iso: string) => Date.parse(iso);
const CUT = T("2026-12-06T23:57:19Z"); // Sunday 18:57 ET
const BOOT = T("2026-12-07T00:05:00Z"); // the deploy's new process
const file = (runs: JobRun[]): HeartbeatFile => ({ version: 1, jobs: { earnings_qoq_weekly: runs } });
const WINDOW = RERUN_OPT_IN.earnings_qoq_weekly.window;

test("interruptedSince: only the last run, started before boot and never finished", () => {
  const okRun: JobRun = { startedAt: CUT - 7 * 86_400_000, finishedAt: CUT - 7 * 86_400_000 + 60_000, status: "ok" };
  assert.equal(interruptedSince(file([okRun]), "earnings_qoq_weekly", BOOT), null, "finished ok");
  const ownError: JobRun = { startedAt: CUT, finishedAt: CUT + 5_000, status: "error", detail: "error: code=1 signal=none: boom" };
  assert.equal(interruptedSince(file([ownError]), "earnings_qoq_weekly", BOOT), null, "errored on its own");
  const skipped: JobRun = { startedAt: CUT, finishedAt: CUT, status: "skipped", detail: "fresh" };
  assert.equal(interruptedSince(file([skipped]), "earnings_qoq_weekly", BOOT), null, "skipped");

  const open: JobRun = { startedAt: CUT };
  assert.deepEqual(interruptedSince(file([okRun, open]), "earnings_qoq_weekly", BOOT), open, "as stored: open before boot");
  // as the store loads it: closed as interrupted
  const loaded = closeInterruptedRuns(file([okRun, { startedAt: CUT, notedError: "x" }]));
  const got = interruptedSince(loaded, "earnings_qoq_weekly", BOOT);
  assert.equal(got?.startedAt, CUT);
  assert.match(got?.detail ?? "", /^interrupted: the process exited before this run finished \(x\)$/);

  const runningNow: JobRun = { startedAt: BOOT + 60_000 };
  assert.equal(interruptedSince(file([okRun, runningNow]), "earnings_qoq_weekly", BOOT), null, "started after boot = still running");
  // an older interrupted run followed by an ok run is history, not a cut
  assert.equal(interruptedSince(file([open, okRun]), "earnings_qoq_weekly", BOOT), null);
  assert.equal(interruptedSince({ version: 1, jobs: {} }, "earnings_qoq_weekly", BOOT), null);
});

test("REGRESSION 2026-12-06: the cut Sunday run reruns in Monday's 18:00-19:00 ET window, once per process", () => {
  const f = closeInterruptedRuns(file([{ startedAt: CUT }]));
  const base = { file: f, jobId: "earnings_qoq_weekly", bootMs: BOOT, window: WINDOW, rerunThisProcess: false };
  // the new process's first tick, 19:27 ET Sunday: the window has closed
  assert.equal(rerunDecision(T("2026-12-07T00:27:00Z"), base).due, false);
  // Monday 12:00 ET: outside the clock window
  assert.equal(rerunDecision(T("2026-12-07T17:00:00Z"), base).due, false);
  // Monday 18:00 ET
  const mon = rerunDecision(T("2026-12-07T23:00:00Z"), base);
  assert.equal(mon.due, true);
  assert.equal(mon.due && mon.detailPrefix, "rerun after an interrupted run at 2026-12-06 23:57 UTC");
  // one rerun per process
  assert.equal(rerunDecision(T("2026-12-07T23:30:00Z"), { ...base, rerunThisProcess: true }).due, false);
  // a process that misses Monday still may on Saturday (6 days later), never on the next Sunday
  assert.equal(rerunDecision(T("2026-12-12T23:30:00Z"), base).due, true);
  assert.equal(rerunDecision(T("2026-12-13T23:30:00Z"), base).due, false);
  assert.equal(RERUN_MAX_DAYS_LATER, 6);
  // the same Sunday, a restart early in the window: due right away
  const early = closeInterruptedRuns(file([{ startedAt: T("2026-12-06T23:05:00Z") }]));
  const d = rerunDecision(T("2026-12-06T23:35:00Z"), { ...base, file: early, bootMs: T("2026-12-06T23:10:00Z") });
  assert.equal(d.due && d.detailPrefix, "rerun after an interrupted run at 23:05 UTC");
});

test("a rerun that is itself cut may rerun in the next process, but never past six days from the first cut", () => {
  const rerunCut = T("2026-12-11T23:20:00Z"); // Friday 18:20 ET, cut again
  const f = closeInterruptedRuns(file([{ startedAt: CUT }, { startedAt: rerunCut }]));
  const base = { file: f, jobId: "earnings_qoq_weekly", bootMs: T("2026-12-11T23:30:00Z"), window: WINDOW, rerunThisProcess: false };
  const sat = rerunDecision(T("2026-12-12T23:00:00Z"), base);
  assert.equal(sat.due && sat.detailPrefix, "rerun after an interrupted run at 2026-12-11 23:20 UTC");
  assert.equal(rerunDecision(T("2026-12-13T23:00:00Z"), base).due, false);
  // a rerun that finished (ok or its own error) ends it
  const done = file([{ startedAt: CUT, finishedAt: CUT, status: "error", detail: "interrupted: the process exited before this run finished" }, { startedAt: rerunCut, finishedAt: rerunCut + 1000, status: "ok" }]);
  assert.equal(rerunDecision(T("2026-12-12T23:00:00Z"), { ...base, file: done }).due, false);
});

test("earnings decide: the rerun lifts the Sunday gate only; the fresh-result and disk checks stay", () => {
  const mon = T("2026-12-07T23:30:00Z");
  const s = { enabled: true, latest: { code_version: "1.0.1690", generated_at: "2026-11-29T23:40:00Z" }, lastAttemptWeek: "", codeVersion: "1.0.1690", freeBytes: 5e9 };
  assert.equal(decideEarningsQoq(mon, s).action, "idle");
  assert.equal(decideEarningsQoq(mon, { ...s, rerunDue: true }).action, "run");
  // the cut run had written its result before the process died: fresh, skip
  assert.equal(decideEarningsQoq(mon, { ...s, rerunDue: true, latest: { code_version: "1.0.1690", generated_at: "2026-12-07T00:01:00Z" } }).action, "skip");
  assert.equal(decideEarningsQoq(mon, { ...s, rerunDue: true, freeBytes: 1e6 }).action, "skip");
  assert.equal(decideEarningsQoq(mon, { ...s, rerunDue: true, enabled: false }).action, "idle");
});

test("CONTROL: main's scheduler leaves the cut weekly job errored until the next Sunday", () => {
  // every 30-min tick from the new process's first one to Saturday night: none runs
  const s = { enabled: true, latest: { code_version: "1.0.1690", generated_at: "2026-11-29T23:40:00Z" }, lastAttemptWeek: "", codeVersion: "1.0.1690", freeBytes: 5e9 };
  let runs = 0;
  for (let t = T("2026-12-07T00:35:00Z"); t < T("2026-12-13T05:00:00Z"); t += 30 * 60_000) {
    if (decideEarningsQoq(t, s).action !== "idle") runs++;
  }
  assert.equal(runs, 0);
  // the next chance is Sunday 2026-12-13 18:00 ET, seven days after the cut
  assert.equal(inEarningsQoqWindow(T("2026-12-13T23:00:00Z")), true);
});

test("rerunDetailPrefix names the cut run's time", () => {
  assert.equal(rerunDetailPrefix(CUT, T("2026-12-06T23:59:00Z")), "rerun after an interrupted run at 23:57 UTC");
  assert.equal(rerunDetailPrefix(CUT, T("2026-12-07T23:00:00Z")), "rerun after an interrupted run at 2026-12-06 23:57 UTC");
});

test("RATCHET: every registered job is listed once; only jobs with a cited safe write path opt in", () => {
  const { registry, optedIn, notOpted } = rerunCoverage();
  assert.deepEqual([...optedIn, ...notOpted].sort(), [...registry].sort(), "every job is in exactly one list");
  assert.equal(new Set([...optedIn, ...notOpted]).size, optedIn.length + notOpted.length, "no job in both lists");
  // Adding a job here needs its own read of what a second run writes and
  // spends, cited in RERUN_OPT_IN[id].safe_because.
  assert.deepEqual(optedIn, ["earnings_qoq_weekly"]);
  for (const id of optedIn) assert.ok(RERUN_OPT_IN[id].safe_because.length > 80, id);
  for (const id of notOpted) assert.ok(RERUN_NOT_OPTED[id].length > 10, id);
});
