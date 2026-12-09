// server/testDataDir.test.ts — no test reads or writes the machine's real state (2026-12-09).
// scripts/testDataDir.mjs (loaded for every node process of scripts/gated_tests.sh through NODE_OPTIONS) gives each
// test file its own DATA_DIR; conftest.py does the same for pytest. These pin the mechanism and the #2032 shape.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { heartbeatStore, heartbeatDir, MAX_RUNS_PER_JOB } from "./jobHeartbeat";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SETUP = path.join(ROOT, "scripts", "testDataDir.mjs");
// the run under test is the gate's: scripts/gated_tests.sh exports the setup for every node process
const underGate = (process.env.NODE_OPTIONS || "").includes("testDataDir.mjs");

test("the gate gives this test process its own DATA_DIR, never the machine's /data/voltrade", { skip: !underGate && "run outside scripts/gated_tests.sh (NODE_OPTIONS has no testDataDir.mjs)" }, () => {
  const d = process.env.DATA_DIR || "";
  assert.ok(d && path.resolve(d).startsWith(path.resolve(os.tmpdir())), `DATA_DIR is ${JSON.stringify(d)}`);
  assert.equal(process.env.VOLTRADE_TEST_DATA_DIR, d, "the python side (storage_config) is pointed at the same directory");
  assert.notEqual(heartbeatDir(), "/data/voltrade");
});

test("#2032's shape: a run recorded through the default heartbeat store is counted, whatever the machine's own file holds", { skip: !underGate && "run outside scripts/gated_tests.sh" }, () => {
  // On a machine whose real /data/voltrade/voltrade_job_heartbeats.json already holds MAX_RUNS_PER_JOB runs of a
  // job, a test that counted runs there could never see the count rise (it read 12 !== 13). Here the store is this
  // process's own: it starts empty and every run counts.
  // the job #2032 counted: on this machine's real file it sits at the cap
  const JOB = "event_study_weekly";
  const store = heartbeatStore();
  const runs = () => (store.snapshot().jobs[JOB] ?? []).length;
  const before = runs();
  store.beat(JOB, "start");
  store.beat(JOB, "finish", "ok");
  assert.equal(runs(), before + 1, `one run recorded is one run counted (store ${store.file})`);
  assert.ok(store.file.startsWith(process.env.DATA_DIR as string), store.file);
  assert.ok(before < MAX_RUNS_PER_JOB, "a fresh directory is never at the cap");
});

const probe = (env: NodeJS.ProcessEnv, script: string) => spawnSync(process.execPath, ["--import", SETUP, "-e", script], {
  env: { PATH: process.env.PATH, ...env }, encoding: "utf8",
});

test("the setup: an unset DATA_DIR becomes a fresh temporary directory, removed when the process exits", () => {
  const r = probe({}, "const fs=require('fs');console.log(process.env.DATA_DIR);console.log(fs.existsSync(process.env.DATA_DIR));console.log(process.env.VOLTRADE_TEST_DATA_DIR)");
  assert.equal(r.status, 0, r.stderr);
  const [dir, existed, py] = r.stdout.trim().split("\n");
  assert.ok(dir.startsWith(path.join(os.tmpdir(), "voltrade-test-data-")), dir);
  assert.equal(existed, "true");
  assert.equal(py, dir);
  assert.equal(fs.existsSync(dir), false, "removed at exit");
});

test("the setup: a DATA_DIR that is already set is kept and never removed", () => {
  const own = fs.mkdtempSync(path.join(os.tmpdir(), "own-data-"));
  try {
    const r = probe({ DATA_DIR: own }, "console.log(process.env.DATA_DIR)");
    assert.equal(r.status, 0, r.stderr);
    assert.equal(r.stdout.trim(), own);
    assert.equal(fs.existsSync(own), true, "never removes a directory it did not make");
  } finally {
    fs.rmSync(own, { recursive: true, force: true });
  }
});

test("the gate gives the setup to the node TEST suites only, never to the deploy-gate smoke", () => {
  // lead review of #2048, 2026-12-09: a script-wide export also reached `node scripts/deploy_gate_smoke.mjs`, which
  // boots the real bundle against the real default state directory (KNOWN BROKEN #41's outage shape)
  const gate = fs.readFileSync(path.join(ROOT, "scripts", "gated_tests.sh"), "utf8");
  assert.ok(!/^\s*export NODE_OPTIONS/m.test(gate), "NODE_OPTIONS is never exported script-wide");
  assert.match(gate, /TEST_NODE_OPTIONS="\$\{NODE_OPTIONS:\+\$NODE_OPTIONS \}--import \$\(pwd\)\/scripts\/testDataDir\.mjs"/);
  const tsxRuns = gate.split("\n").filter((l) => /npx tsx --test/.test(l));
  assert.ok(tsxRuns.length >= 3, tsxRuns.join("\n"));
  for (const l of tsxRuns) assert.match(l, /env NODE_OPTIONS="\$TEST_NODE_OPTIONS" npx tsx --test/, l);
  const smoke = gate.split("\n").filter((l) => /deploy_gate_smoke\.mjs/.test(l) && !/^\s*#/.test(l));
  assert.ok(smoke.length >= 1 && smoke.every((l) => !/NODE_OPTIONS|testDataDir/.test(l)), smoke.join("\n"));
  const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, "package.json"), "utf8"));
  for (const [name, cmd] of Object.entries(pkg.scripts as Record<string, string>)) {
    if (/testDataDir/.test(cmd)) assert.equal(name, "test:node", `only the node test script loads the setup (${name})`);
  }
});
