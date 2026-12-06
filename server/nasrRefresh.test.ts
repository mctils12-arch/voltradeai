// NASR automatic rollover battery (2026-12-06): which copy the readers serve,
// when the nightly job runs, how its summary reads, and the 0901Z switch.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chooseNasr, completeVolumeCycles, headCycle, nasrChoice, nasrTablePath, bundledNasrPath, _resetNasrBundledCycle } from "./nasrTables";
import {
  adoptNasrChoice, decideNasrRefresh, nasrRefreshCmd, parseNasrRefreshSummary, runNasrRefresh, _resetNasrAdoption,
  NASR_REFRESH_MIN_FREE_BYTES,
} from "./nasrRefresh";
import { JOB_REGISTRY } from "./jobHeartbeat";

const here = path.dirname(fileURLToPath(import.meta.url));
const BEFORE_ROLL = Date.parse("2026-12-24T08:00:00Z"); // 2612 (11-26) still in effect
const AFTER_ROLL = Date.parse("2026-12-24T09:30:00Z");  // 2613 (12-24) in effect
// a measured summary line (session machine, 2026-12-06)
const LIVE = '{"status": "ok", "in_effect": "2026-11-26", "next": "2026-12-24", "cycles": {"2026-11-26": {"status": "built", "fix_cycle": "2026-11-26", "fixes": 71617, "airway_cycle": "2026-10-29", "airways": 1503, "atc_airports": 7673}, "2026-12-24": {"status": "built", "fix_cycle": "2026-12-24", "fixes": 71691, "airway_cycle": "2026-12-24", "airways": 1503, "atc_airports": 7689}}, "pruned": [], "bundled": "2026-11-26", "elapsed_s": 3.9, "peak_rss_mb": 56.1, "finished_at": "2026-12-06T23:20:10+00:00"}';

function volume(cycles: string[], incomplete: string[] = []): { env: Record<string, string>; root: string } {
  const data = fs.mkdtempSync(path.join(os.tmpdir(), "nasr-vol-"));
  const root = path.join(data, "nasr_refresh");
  for (const c of [...cycles, ...incomplete]) {
    fs.mkdirSync(path.join(root, c), { recursive: true });
    for (const f of ["nasr_fixes.json", "nasr_airways.json", "nasr_atc.json"]) fs.writeFileSync(path.join(root, c, f), JSON.stringify({ cycle: c }));
    if (cycles.includes(c)) fs.writeFileSync(path.join(root, c, "complete.json"), "{}");
  }
  return { env: { DATA_DIR: data }, root };
}

test("choice: the newest complete cycle IN EFFECT and newer than the bundled copy; a staged cycle is never served early", () => {
  assert.deepEqual(chooseNasr(["2026-11-26", "2026-12-24"], "2026-11-26", "2026-11-26", true),
    { origin: "bundled", cycle: null, bundledCycle: "2026-11-26", inEffect: "2026-11-26", staged: "2026-12-24" });
  const after = chooseNasr(["2026-11-26", "2026-12-24"], "2026-11-26", "2026-12-24", true);
  assert.equal(after.origin, "refreshed");
  assert.equal(after.cycle, "2026-12-24");
  assert.equal(after.staged, null);
  assert.equal(chooseNasr(["2026-12-24"], "2026-11-26", "2026-12-24", false).origin, "bundled", "the flag off ignores the volume");
  assert.equal(chooseNasr(["2026-10-29"], "2026-11-26", "2026-11-26", true).origin, "bundled", "an older volume copy never replaces a newer bundle");
});

test("volume listing counts only complete cycles; the path flips to the volume at the rollover and back to the bundle when switched off", () => {
  const { env, root } = volume(["2026-11-26", "2026-12-24"], ["2027-01-21"]);
  assert.deepEqual(completeVolumeCycles(root), ["2026-11-26", "2026-12-24"], "a cycle without complete.json is not a candidate");
  _resetNasrBundledCycle();
  assert.equal(nasrTablePath("nasr_fixes.json", BEFORE_ROLL, env), bundledNasrPath("nasr_fixes.json"));
  assert.equal(nasrChoice(BEFORE_ROLL, env).staged, "2026-12-24");
  assert.equal(nasrTablePath("nasr_atc.json", AFTER_ROLL, env), path.join(root, "2026-12-24", "nasr_atc.json"));
  assert.equal(nasrTablePath("nasr_atc.json", AFTER_ROLL, { ...env, VOLTRADE_NASR_REFRESH: "0" }), bundledNasrPath("nasr_atc.json"));
});

test("the bundled cycle is read from the file's first bytes", () => {
  const c = headCycle(bundledNasrPath("nasr_fixes.json"));
  assert.match(String(c), /^\d{4}-\d{2}-\d{2}$/);
  const committed = JSON.parse(fs.readFileSync(path.join(here, "..", "datacore", "aircraft", "nasr_fixes.json"), "utf8")).cycle;
  assert.equal(c, committed);
  assert.equal(headCycle("/nonexistent/x.json"), null);
});

test("adoption: the readers are reset once, at the 0901Z rollover, with no download", () => {
  const { env } = volume(["2026-11-26", "2026-12-24"]);
  _resetNasrBundledCycle();
  _resetNasrAdoption();
  let resets = 0;
  const reset = () => { resets++; };
  assert.equal(adoptNasrChoice(BEFORE_ROLL, env, reset), null, "the first call only records");
  assert.equal(adoptNasrChoice(BEFORE_ROLL + 600_000, env, reset), null);
  assert.equal(adoptNasrChoice(AFTER_ROLL, env, reset), "2026-12-24");
  assert.equal(adoptNasrChoice(AFTER_ROLL + 1_200_000, env, reset), null);
  assert.equal(resets, 1);
  _resetNasrAdoption();
});

test("schedule: 00:00-01:00 ET, once per ET day (also across a restart), skipped on a full volume, off by flag", () => {
  const inWin = Date.parse("2026-12-07T05:20:00Z"); // 00:20 ET
  const base = { enabled: true, lastFinishedAt: null, lastAttemptDay: "", freeBytes: 5e9 };
  assert.equal(decideNasrRefresh(inWin, base).action, "run");
  assert.equal(decideNasrRefresh(Date.parse("2026-12-07T07:00:00Z"), base).action, "idle");
  assert.equal(decideNasrRefresh(inWin, { ...base, lastAttemptDay: "2026-12-07" }).action, "idle");
  assert.equal(decideNasrRefresh(inWin, { ...base, lastFinishedAt: "2026-12-07T05:05:00Z" }).action, "idle");
  assert.equal(decideNasrRefresh(inWin, { ...base, freeBytes: NASR_REFRESH_MIN_FREE_BYTES - 1 }).action, "skip");
  assert.equal(decideNasrRefresh(inWin, { ...base, enabled: false }).action, "idle");
  assert.match(nasrRefreshCmd("/data/voltrade/nasr_refresh", "/app/dist/datacore/aircraft"),
    /^python3 nasr_refresh_job\.py --run --nice 19 --max-rss-mb \d+ --out-root '\/data\/voltrade\/nasr_refresh' --bundled-dir '\/app\/dist\/datacore\/aircraft'$/);
});

test("summary: the measured run reads as two cycles built; failures lead the row; a bad line is an error", () => {
  const ok = parseNasrRefreshSummary(`cycle 2026-12-24: 1503 airway ids -> x\n${LIVE}`);
  assert.equal(ok.status, "ok");
  assert.equal(ok.built, 2);
  assert.equal(ok.detail, "2026-11-26 built (71617 fixes); 2026-12-24 built (71691 fixes) (3.9s, peak 56.1 MB)");
  const mixed = parseNasrRefreshSummary(JSON.stringify({ status: "error", cycles: {
    "2026-11-26": { status: "present" }, "2026-12-24": { status: "rejected", reason: "fixes 11 < 90% of the bundled 71617" } }, elapsed_s: 1, peak_rss_mb: 40 }));
  assert.equal(mixed.status, "error");
  assert.match(mixed.detail, /^2026-12-24 rejected: fixes 11 < 90% of the bundled 71617; 2026-11-26 present/);
  assert.equal(parseNasrRefreshSummary("not json").status, "error");
});

test("run: the command goes through the exec with a budget; a killed run says so", async () => {
  const data = fs.mkdtempSync(path.join(os.tmpdir(), "nasr-run-"));
  let seen = "";
  const ok = await runNasrRefresh({ DATA_DIR: data } as NodeJS.ProcessEnv, async (cmd) => { seen = cmd; return { stdout: LIVE, stderr: "" }; });
  assert.equal(ok.built, 2);
  assert.ok(seen.includes(`--out-root '${path.join(data, "nasr_refresh")}'`));
  const killed = await runNasrRefresh({ DATA_DIR: data } as NodeJS.ProcessEnv, async () => { throw Object.assign(new Error("k"), { killed: true }); });
  assert.match(killed.detail, /exceeded the 15-minute budget/);
});

test("wiring: a registered job, booted with the routes; the three readers load through the chooser", () => {
  const spec = JOB_REGISTRY.find((j) => j.id === "nasr_refresh_nightly");
  assert.ok(spec, "registered in jobHeartbeat.ts");
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.match(routes, /bootNasrRefresh\(\);/);
  for (const [f, t] of [["navFixes.ts", "nasr_fixes.json"], ["navAirways.ts", "nasr_airways.json"], ["atcFrequencies.ts", "nasr_atc.json"]]) {
    assert.match(fs.readFileSync(path.join(here, f), "utf8"), new RegExp(`nasrTablePath\\("${t.replace(".", "\\.")}"\\)`), f);
  }
});

// Replay onto main (2026-12-09): the job beside the others in the registry; switched off it reads OFF, not missing;
// the freshness table's FAA NASR row says which copy is served.
test("heartbeat: one nasr_refresh_nightly beside the others; switched off it is not due (off), never missing", async () => {
  const { evaluateJob } = await import("./jobHeartbeat");
  const { jobRows, faaRows } = await import("./freshnessTable");
  const ids = JOB_REGISTRY.map((j) => j.id);
  assert.equal(ids.filter((i) => i === "nasr_refresh_nightly").length, 1);
  assert.equal(new Set(ids).size, ids.length, "no other job was displaced or duplicated");
  const spec = JOB_REGISTRY.find((j) => j.id === "nasr_refresh_nightly")!;
  const evening = Date.parse("2026-12-09T23:00:00Z"); // 18:00 ET, long past the 00:00 ET due time
  const off = evaluateJob(spec, undefined, evening, { env: { VOLTRADE_NASR_REFRESH: "0" } });
  assert.equal(off.status, "not_due");
  assert.match(off.reason, /^disabled: VOLTRADE_NASR_REFRESH off/);
  const row = jobRows([{ id: spec.id, label: spec.label, status: off.status, disabled: true, last_finish_at: null, schedule: off.schedule }], evening)[0];
  assert.equal(row.status, "off");
  // control: switched on with no run recorded past its grace it IS missing (the alarm the off state must not raise)
  assert.equal(evaluateJob(spec, undefined, evening, { env: {} }).status, "missing");
  // the FAA NASR row names the copy served
  const noFaa = { cifp: null, dtpp: null, aero: null };
  const lbl = (o: "bundled" | "refreshed" | null) => faaRows({ ...noFaa, nasr: "2026-11-26", nasrOrigin: o }, evening).find((r) => r.id === "faa:nasr")!.label;
  assert.match(lbl("refreshed"), /\(built on this server\)$/);
  assert.match(lbl("bundled"), /\(bundled\)$/);
  assert.match(lbl(null), /\(bundled\)$/);
});

test("by construction the job never starts inside NYSE hours: every ET minute from 01:00 to 23:59 is idle", () => {
  const day = Date.parse("2026-12-09T05:00:00Z"); // 00:00 ET
  for (let m = 0; m < 24 * 60; m += 5) {
    const d = decideNasrRefresh(day + m * 60_000, { enabled: true, lastFinishedAt: null, lastAttemptDay: "", freeBytes: 1e12 });
    if (m < 60) assert.equal(d.action, "run", `minute ${m}`);
    else assert.equal(d.action, "idle", `minute ${m}`);
  }
});
