// scripts/job_windows.ts (jw-1 option (b), 2026-12-10): which job windows a
// deploy would cut, against the REAL registry and the modules' own window
// predicates.

import { test } from "node:test";
import assert from "node:assert/strict";
import { JOB_REGISTRY } from "./jobHeartbeat";
import {
  LOSES_A_WEEK,
  WEEKLY_RECOVERS,
  isWeekly,
  jobsAtRisk,
  nextClearMoment,
  report,
  runningJobs,
  windowOf,
} from "../scripts/job_windows";

const T = (iso: string) => Date.parse(iso);
const ids = (at: string, min = 20) => jobsAtRisk(T(at), min).map((r) => r.id);

test("Sunday 18:30 ET names earnings_qoq_weekly and dtcc_trs_gate2_weekly as LOSES A WEEK", () => {
  const risk = jobsAtRisk(T("2026-12-06T23:30:00Z"));
  const losing = risk.filter((r) => r.losesAWeek).map((r) => r.id).sort();
  assert.deepEqual(losing, ["dtcc_trs_gate2_weekly", "earnings_qoq_weekly"]);
  assert.equal(risk[0].losesAWeek, true, "weekly losers are listed first");
  const text = report(T("2026-12-06T23:30:00Z"), 20, null).text;
  assert.match(text, /LOSES A WEEK IF CUT\s+dtcc_trs_gate2_weekly/);
  assert.match(text, /LOSES A WEEK IF CUT\s+earnings_qoq_weekly/);
});

test("REGRESSION 2026-12-06 18:50 ET: the merge that cut earnings_qoq_weekly would have been told to wait until 19:15 ET", () => {
  const r = report(T("2026-12-06T23:50:00Z"), 20, null);
  assert.match(r.text, /LOSES A WEEK IF CUT\s+earnings_qoq_weekly/);
  assert.match(r.text, /Next clear moment: Sun 2026-12-06 19:15 ET/);
  assert.equal(r.strictFail, true);
});

test("Tuesday 05:00 ET names only daily jobs, none weekly", () => {
  const risk = jobsAtRisk(T("2026-12-08T10:00:00Z"));
  assert.ok(risk.length > 0);
  assert.ok(risk.every((r) => !r.weekly && !r.losesAWeek));
  assert.deepEqual(risk.map((r) => r.id).sort(), ["cushing_tanks_daily", "daily_reset", "filings13f_clusters_nightly", "form4_completeness_nightly"]);
  assert.equal(nextClearMoment(T("2026-12-08T10:00:00Z")), T("2026-12-08T10:00:00Z"));
  assert.equal(report(T("2026-12-08T10:00:00Z"), 20, null).strictFail, false);
});

test("a deploy starting 17:50 ET Sunday is flagged: it is still restarting at 18:00", () => {
  const risk = jobsAtRisk(T("2026-12-06T22:50:00Z"));
  const e = risk.find((r) => r.id === "earnings_qoq_weekly");
  assert.ok(e && e.losesAWeek);
  assert.equal(e.firstOpen, "2026-12-06T23:00:00.000Z");
  assert.ok(ids("2026-12-06T22:50:00Z").includes("lazy_prices_weekly"), "16:00-18:00 ET is still open at 17:50");
  // a 5-minute deploy at 17:50 ends before 18:00 and misses earnings
  assert.ok(!ids("2026-12-06T22:50:00Z", 5).includes("earnings_qoq_weekly"));
});

test("next clear moment: Saturday noon waits for 16:00 ET (walkforward, event study); Sunday morning waits for 19:15 ET", () => {
  assert.equal(nextClearMoment(T("2026-12-05T17:00:00Z")), T("2026-12-05T21:00:00Z"));
  assert.equal(nextClearMoment(T("2026-12-06T14:00:00Z")), T("2026-12-07T00:15:00Z"));
  // a longer deploy needs a longer gap, never a shorter one
  assert.equal(nextClearMoment(T("2026-12-06T14:00:00Z"), 60), T("2026-12-07T00:15:00Z"));
});

test("daylight saving: the registry's windows follow America/New_York", () => {
  // Sunday 2026-11-01, the first day of EST: 18:30 ET is 23:30Z
  assert.ok(ids("2026-11-01T23:30:00Z").includes("earnings_qoq_weekly"));
  // 22:30Z the same day is 17:30 EST: a 20-minute deploy ends 17:50, before the window
  assert.ok(!ids("2026-11-01T22:30:00Z").includes("earnings_qoq_weekly"));
  // Sunday 2027-03-14, the first day of EDT: 18:30 ET is 22:30Z
  assert.ok(ids("2027-03-14T22:30:00Z").includes("earnings_qoq_weekly"));
  assert.ok(!ids("2027-03-14T23:30:00Z", 5).includes("earnings_qoq_weekly"), "19:30 EDT is past the window");
});

test("RATCHET: every weekly job in the registry is classified, once, and has its module's window", () => {
  const weekly = JOB_REGISTRY.filter(isWeekly).map((s) => s.id).sort();
  const classified = [...Object.keys(LOSES_A_WEEK), ...Object.keys(WEEKLY_RECOVERS)].sort();
  assert.deepEqual(classified, weekly);
  assert.equal(new Set(classified).size, classified.length);
  for (const s of JOB_REGISTRY.filter(isWeekly)) assert.equal(windowOf(s).kind, "module", s.id);
  // every job resolves to a window source; daily jobs without an exported window say so
  for (const s of JOB_REGISTRY) {
    const w = windowOf(s);
    if (w.kind === "not_in_registry") assert.match(w.where, /^window not in the registry/);
  }
});

test("running jobs from the public job view: a start newer than the last finish", () => {
  assert.deepEqual(runningJobs([
    { id: "a", last_start_at: "2026-12-06T23:57:19Z", last_finish_at: "2026-11-29T23:59:00Z" },
    { id: "b", last_start_at: "2026-12-06T23:00:00Z", last_finish_at: "2026-12-06T23:05:00Z" },
    { id: "c", last_start_at: "2026-12-06T23:00:00Z", last_finish_at: null },
    { id: "d", last_start_at: null, last_finish_at: null },
  ]), ["a", "c"]);
  const r = report(T("2026-12-08T10:00:00Z"), 20, ["earnings_qoq_weekly"]);
  assert.match(r.text, /Running now \(public job view\): earnings_qoq_weekly \[WEEKLY\]/);
  assert.equal(r.strictFail, true);
});
