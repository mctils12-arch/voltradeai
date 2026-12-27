// imageryWeekly — the weekly imagery refresh + GRID VISION retrain attempt
// (Map Master Prompt Part 18). Run: npx tsx --test server/imageryWeekly.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  IMAGERY_WEEKLY_CMD, IMAGERY_WEEKLY_TIMEOUT_MS, decideImageryWeekly, imageryWeeklyFlag, imageryWeeklyTick,
  inImageryWeeklyWindow, parseImageryWeeklySummary, readLastRunWeek, runImageryWeekly,
} from "./imageryWeekly";
import { JOB_REGISTRY, evaluateJob, heartbeatStore } from "./jobHeartbeat";
import { jobRows } from "./freshnessTable";
import { inWalkforwardWindow } from "./walkforward";
import { inEventStudyWindow } from "./eventStudy";
import { WEEKLY_RECOVERS, windowOf } from "../scripts/job_windows";
import type { WalkforwardExec } from "./walkforward";

const here = path.dirname(fileURLToPath(import.meta.url));
// 2026-12-19 is a Saturday; 22:00Z = 17:00 ET (EST)
const SAT_IN = Date.parse("2026-12-19T22:00:00Z");
const DAY = 86_400_000;
const cal = { holidays: new Set<string>(), halfDays: new Set<string>() };

test("registry: weekly interval job in imageryWeekly.ts, flag default on, budget inside maxRunMs, window registered as recovering", () => {
  const job = JOB_REGISTRY.find((j) => j.id === "imagery_weekly");
  assert.ok(job && job.kind === "interval" && job.source === "server/imageryWeekly.ts");
  assert.equal(job!.kind === "interval" && job!.cadenceMs, 7 * DAY);
  assert.ok(job!.maxRunMs >= IMAGERY_WEEKLY_TIMEOUT_MS);
  for (const [v, on] of [[undefined, true], ["1", true], ["0", false], ["off", false], ["", false]] as const) {
    const env = v === undefined ? {} : { VOLTRADE_IMAGERY_WEEKLY: v };
    assert.equal(imageryWeeklyFlag(env).on, on);
    assert.equal(job!.enabledWhen!(env), on);
  }
  assert.equal(windowOf(job!).kind, "module");
  assert.ok("imagery_weekly" in WEEKLY_RECOVERS);
  assert.equal(IMAGERY_WEEKLY_CMD, "python3 imagery_weekly_job.py --run", "root file: the image ships no scripts/");
  assert.ok(fs.existsSync(path.join(here, "..", "imagery_weekly_job.py")));
});

test("scheduling: Saturday 16:00-22:00 ET only, clear of walkforward and the event study; once per ISO week", () => {
  assert.equal(inImageryWeeklyWindow(SAT_IN), true);
  assert.equal(inImageryWeeklyWindow(Date.parse("2026-12-19T20:30:00Z")), false); // 15:30 ET
  assert.equal(inImageryWeeklyWindow(Date.parse("2026-12-20T03:30:00Z")), false); // 22:30 ET
  assert.equal(inImageryWeeklyWindow(Date.parse("2026-12-20T22:00:00Z")), false); // Sunday
  for (let t = Date.parse("2026-12-19T21:00:00Z"); t < Date.parse("2026-12-20T03:00:00Z"); t += 30 * 60_000) {
    assert.equal(inWalkforwardWindow(t), false);
    assert.equal(inEventStudyWindow(t), false);
  }
  const base = { enabled: true, lastRunWeek: null, inFlightWeek: "" };
  const run = decideImageryWeekly(SAT_IN, base);
  assert.equal(run.action, "run");
  const week = (run as { week: string }).week;
  assert.equal(week, "2026-W51");
  assert.equal(decideImageryWeekly(SAT_IN, { ...base, lastRunWeek: week }).action, "idle", "a finished run (persisted) is not repeated after a restart");
  assert.equal(decideImageryWeekly(SAT_IN, { ...base, inFlightWeek: week }).action, "idle");
  assert.equal(decideImageryWeekly(SAT_IN, { ...base, lastRunWeek: "2026-W50" }).action, "run");
  assert.equal(decideImageryWeekly(SAT_IN, { ...base, enabled: false }).action, "idle");
  assert.equal(decideImageryWeekly(SAT_IN - DAY, base).action, "idle");
});

test("summary parse: errored steps lead the detail; the no-key retrain skip is carried verbatim; junk is an error", () => {
  const line = JSON.stringify({ status: "error", week: "2026-W51", elapsed_s: 12, steps: [
    { step: "sentinel2_captures", status: "ok", detail: "9 new captures over 16 watched sites, newest 2026-12-18" },
    { step: "gibs_polar", status: "error", detail: "STALE 5d: north_map 2026-12-14" },
    { step: "gridvision_retrain", status: "skipped", detail: "skipped: no RunPod key in this runtime" },
  ] });
  const out = parseImageryWeeklySummary(`noise\n${line}\n`);
  assert.equal(out.status, "error");
  assert.ok(out.detail.startsWith("gibs_polar error: STALE"));
  assert.ok(out.detail.includes("gridvision_retrain skipped: skipped: no RunPod key in this runtime"));
  assert.equal(parseImageryWeeklySummary("Traceback ...").status, "error");
  assert.equal(parseImageryWeeklySummary(JSON.stringify({ status: "ok", steps: [] })).status, "error");
});

test("run: the summary of an exit-1 run is its outcome; a timeout is an error; the command runs from the repo root with thread caps", async () => {
  const seen: string[] = [];
  const ok: WalkforwardExec = async (cmd, opts) => {
    seen.push(cmd);
    assert.equal((opts.env as Record<string, string>).OMP_NUM_THREADS, "1");
    return { stdout: JSON.stringify({ status: "skipped", steps: [{ step: "gridvision_retrain", status: "skipped", detail: "skipped: no RunPod key in this runtime" }] }), stderr: "" };
  };
  assert.equal((await runImageryWeekly({}, ok)).status, "skipped");
  assert.deepEqual(seen, [IMAGERY_WEEKLY_CMD]);
  const exit1: WalkforwardExec = async () => { throw Object.assign(new Error("exit 1"), { code: 1, stdout: JSON.stringify({ status: "error", steps: [{ step: "sentinel2_captures", status: "error", detail: "16/16 sites failed" }] }) }); };
  const r1 = await runImageryWeekly({}, exit1);
  assert.equal(r1.status, "error");
  assert.equal(r1.summarized, true);
  const killed: WalkforwardExec = async () => { throw Object.assign(new Error("t"), { killed: true }); };
  const r2 = await runImageryWeekly({}, killed);
  assert.equal(r2.status, "error");
  assert.equal(r2.summarized, false);
  assert.match(r2.detail, /budget/);
});

test("heartbeat + ledger: a tick in the window beats start and finish, writes last_run.json, and a dead job still gets its ledger line", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "imgwk-"));
  const env = { DATA_DIR: dir } as NodeJS.ProcessEnv;
  const state = { inFlightWeek: "", running: false };
  const crashed: WalkforwardExec = async () => { throw Object.assign(new Error("boom"), { code: 1, stderr: "ModuleNotFoundError" }); };
  const d = await imageryWeeklyTick(SAT_IN, env, state, crashed);
  assert.equal(d.action, "run");
  const root = path.join(dir, "imagery_weekly");
  assert.equal(readLastRunWeek(root), "2026-W51");
  const ledger = fs.readFileSync(path.join(root, "runs.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));
  assert.equal(ledger.length, 1);
  assert.equal(ledger[0].status, "error");
  assert.match(ledger[0].detail, /wrote no ledger line/);
  const runs = heartbeatStore().snapshot().jobs.imagery_weekly ?? [];
  const last = runs[runs.length - 1];
  assert.ok(last && typeof last.finishedAt === "number" && last.status === "error");
  // the second tick of the same week is idle (persisted), and writes nothing more
  assert.equal((await imageryWeeklyTick(SAT_IN + 30 * 60_000, env, { inFlightWeek: "", running: false }, crashed)).action, "idle");
  assert.equal(fs.readFileSync(path.join(root, "runs.jsonl"), "utf8").trim().split("\n").length, 1);
  // a summarized run: the Python wrote its own ledger line, so the server adds none
  const ok: WalkforwardExec = async () => ({ stdout: JSON.stringify({ status: "skipped", steps: [{ step: "gridvision_retrain", status: "skipped", detail: "skipped: no RunPod key in this runtime" }] }), stderr: "" });
  await imageryWeeklyTick(SAT_IN + 7 * DAY, env, { inFlightWeek: "", running: false }, ok);
  assert.equal(readLastRunWeek(root), "2026-W52");
  assert.equal(fs.readFileSync(path.join(root, "runs.jsonl"), "utf8").trim().split("\n").length, 1);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("freshness: a missed week reads late, then stale on the freshness table (the Law V alarm)", () => {
  const spec = JOB_REGISTRY.find((j) => j.id === "imagery_weekly")!;
  const started = SAT_IN;
  const runs = [{ startedAt: started, finishedAt: started + 60_000, status: "skipped" as const }];
  const fine = evaluateJob(spec, runs, started + 7 * DAY, { calendar: cal, bootAtMs: started - DAY });
  assert.equal(fine.status, "ok", "a skipped run (no key) is a run: it keeps the row fresh");
  const missed = evaluateJob(spec, runs, started + 10 * DAY, { calendar: cal, bootAtMs: started - DAY });
  assert.equal(missed.status, "late");
  const [row] = jobRows([{ id: spec.id, label: spec.label, status: missed.status, disabled: false, last_finish_at: missed.lastFinishAt, schedule: missed.schedule }], started + 10 * DAY);
  assert.equal(row.id, "job:imagery_weekly");
  assert.equal(row.status, "late");
  const never = evaluateJob(spec, [], started + 10 * DAY, { calendar: cal, bootAtMs: started - DAY });
  assert.equal(never.status, "missing");
  const [row2] = jobRows([{ id: spec.id, label: spec.label, status: never.status, disabled: false, last_finish_at: null, schedule: never.schedule }], started + 10 * DAY);
  assert.equal(row2.status, "stale");
});
