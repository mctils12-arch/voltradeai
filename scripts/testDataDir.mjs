// scripts/testDataDir.mjs — a test never reads or writes the machine's real state (2026-12-09).
//
// THE GENERATOR THIS REMOVES. Server modules resolve their state directory as
// `DATA_DIR || (/data exists ? "/data/voltrade" : "/tmp")`, and storage_config.py
// picks /data/voltrade whenever /data exists. A test that set nothing therefore
// read and wrote the machine's REAL state: on a machine with a Railway-style
// volume that is /data/voltrade, which other runs and the bot itself also use.
// Measured on main faee40d with DATA_DIR unset: 7 node test files and 34 pytest
// files wrote there (heartbeats, archive days, the kill switch, the drawdown peak,
// the option fill ledger...). #2032 was one of them: the event-study boot test
// counted runs in the real heartbeat file, which sits at its 12-run cap here.
//
// HOW IT IS LOADED: scripts/gated_tests.sh (what CI runs) exports
// NODE_OPTIONS="--import ./scripts/testDataDir.mjs", so every node process of
// the run loads this before any test code. The test RUNNER (the process started
// with --test, and tsx's own wrapper) does nothing; each test-file process makes
// its own fresh directory and removes it when it exits. A process whose DATA_DIR
// is already set keeps it: a test that sets its own, a run that sets one, and a
// subprocess a test spawns (it inherits its parent test's directory, as before).
//
// VOLTRADE_TEST_DATA_DIR is set to the same directory: storage_config.py honours
// it (and only it), so a python subprocess a node test spawns is isolated too.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const isRunner = process.execArgv.includes("--test") || process.argv.includes("--test");

if (!isRunner && !process.env.DATA_DIR) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "voltrade-test-data-"));
  process.env.DATA_DIR = dir;
  if (!process.env.VOLTRADE_TEST_DATA_DIR) process.env.VOLTRADE_TEST_DATA_DIR = dir;
  process.on("exit", () => {
    try { fs.rmSync(dir, { recursive: true, force: true }); } catch (e) {
      process.stderr.write(`[testDataDir] could not remove ${dir}: ${e instanceof Error ? e.message : String(e)}\n`);
    }
  });
}
