// THE TEST GATE (MASTER PROGRAM T1.2 / T1.3, 2026-08-14).
//
// scripts/gated_tests.sh is what makes ~3,586 tests able to block a merge.
// Before T1.1 CI ran four test files; T1.1 ran all 368 non-blocking to measure
// a baseline; this is the half that gives them teeth.
//
// These tests exercise the gate's DECISION LOGIC against synthetic quarantine
// files rather than running the real suites — the suites are already run by the
// gate itself in CI, and a test that takes three minutes to assert an exit code
// gets skipped by the next person in a hurry.
//
// What needs pinning is that the gate BLOCKS. A gate nobody has watched fail is
// a decoration, and this repo has already shipped one: `npx tsc --noEmit
// || true` ran on every build for months and gated nothing.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SCRIPT = path.join(repoRoot, "scripts", "gated_tests.sh");
const QUARANTINE = path.join(repoRoot, "ci", "quarantine.txt");
const MAX_FILE = path.join(repoRoot, "ci", "quarantine_max.txt");

/** The gate dates "today" with the machine's local calendar (python
 *  date.today()); iso() below dates with UTC. Pin the child to UTC so the two
 *  calendars agree — on a machine west of UTC they otherwise disagree every
 *  evening (2026-12-20: TZ=America/New_York after 19:00 ET made "review by
 *  yesterday" read as "today" to the gate, which then ran every suite). */
const GATE_ENV: Record<string, string> = { TZ: "UTC" };

/** Run the gate with a synthetic quarantine/pin, returning exit code + output. */
function runGate(env: Record<string, string>): { code: number; out: string } {
  try {
    const out = execFileSync("bash", [SCRIPT], {
      cwd: repoRoot,
      encoding: "utf8",
      env: { ...process.env, ...GATE_ENV, ...env },
      stdio: ["ignore", "pipe", "pipe"],
      timeout: 120_000,
    });
    return { code: 0, out };
  } catch (err) {
    const e = err as { status?: number; stdout?: string; stderr?: string };
    return { code: e.status ?? -1, out: `${e.stdout ?? ""}${e.stderr ?? ""}` };
  }
}

function withFile(body: string, fn: (file: string) => void): void {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gate-"));
  const file = path.join(dir, "q.txt");
  fs.writeFileSync(file, body);
  try {
    fn(file);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

const iso = (offsetDays: number): string => {
  const d = new Date();
  d.setUTCDate(d.getUTCDate() + offsetDays);
  return d.toISOString().slice(0, 10);
};

test("the test's calendar and the gate's calendar agree on today, whatever the machine's zone", () => {
  // the gate's own date call, run in the environment runGate gives the gate,
  // from the westernmost zone (local date lags UTC for 12 hours of every day)
  const gateToday = execFileSync("python3", ["-c", "import datetime; print(datetime.date.today())"], {
    encoding: "utf8",
    env: { ...process.env, TZ: "Etc/GMT+12", ...GATE_ENV },
  }).trim();
  assert.equal(gateToday, iso(0));
});

test("the committed quarantine is within its pin and every entry is dated", () => {
  const entries = fs.readFileSync(QUARANTINE, "utf8")
    .split("\n")
    .filter((l) => l.trim() && !l.trimStart().startsWith("#"));
  const pin = Number(
    fs.readFileSync(MAX_FILE, "utf8").split("\n")
      .find((l) => l.trim() && !l.trimStart().startsWith("#"))?.trim(),
  );

  assert.ok(Number.isInteger(pin), "ci/quarantine_max.txt must hold a numeric pin");
  assert.ok(entries.length <= pin, `quarantine ${entries.length} exceeds pin ${pin}`);
  assert.ok(
    pin <= 1,
    `the pin is downward-only (MASTER PROGRAM D4). Found ${pin}; raising it is ` +
    `stop condition 2 and needs a human, because "quarantine the test I just ` +
    `broke" is the easiest way to turn a merge gate into decoration.`,
  );

  for (const line of entries) {
    assert.match(
      line, /review by \d{4}-\d{2}-\d{2}/,
      `every quarantine entry needs an expiry — a quarantine is a promise to ` +
      `come back, and the date is what makes it one:\n  ${line}`,
    );
    const due = new Date(line.match(/review by (\d{4}-\d{2}-\d{2})/)![1]);
    assert.ok(due.getTime() > Date.now(), `overdue quarantine entry:\n  ${line}`);
  }
});

test("a GROWN quarantine fails the build (T1.3) — you cannot park a test you just broke", () => {
  // The load-bearing rule. Without it the gate is trivially defeated: any red
  // test gets appended here and CI goes green having checked nothing.
  withFile(
    `a/one.test.ts  # x (added ${iso(0)}, review by ${iso(20)})\n` +
    `b/two.test.ts  # y (added ${iso(0)}, review by ${iso(20)})\n`,
    (file) => {
      const { code, out } = runGate({ QUARANTINE_FILE: file });
      assert.equal(code, 1, `expected exit 1 on a grown quarantine, got ${code}\n${out}`);
      assert.match(out, /quarantine grew 1 -> 2/);
      assert.match(out, /belongs FIXED, not parked/, "must say why, not just that");
    },
  );
});

test("an OVERDUE entry fails the build (T1.3)", () => {
  withFile(`a/one.test.ts  # x (added ${iso(-60)}, review by ${iso(-1)})\n`, (file) => {
    const { code, out } = runGate({ QUARANTINE_FILE: file });
    assert.equal(code, 1, `expected exit 1 on an overdue entry, got ${code}\n${out}`);
    assert.match(out, /review date .* passed/);
    assert.match(out, /do NOT simply push the date out/i);
  });
});

test("an UNDATED entry fails the build — no open-ended quarantines", () => {
  withFile("a/one.test.ts  # no expiry on this one\n", (file) => {
    const { code, out } = runGate({ QUARANTINE_FILE: file });
    assert.equal(code, 1, `expected exit 1 on an undated entry, got ${code}`);
    assert.match(out, /no 'review by/);
  });
});

test("a review date beyond the 30-day ceiling fails — you cannot date it into next year", () => {
  withFile(`a/one.test.ts  # x (added ${iso(0)}, review by ${iso(400)})\n`, (file) => {
    const { code, out } = runGate({ QUARANTINE_FILE: file });
    assert.equal(code, 1, `expected exit 1 on an over-long window, got ${code}`);
    assert.match(out, /more than 30 days out/);
  });
});

test("a missing quarantine or pin file fails rather than silently passing", () => {
  // "Cannot check" must never be reported as "checked and fine" — that is the
  // drift this whole program exists to prevent.
  const absent = path.join(os.tmpdir(), "definitely-absent-quarantine.txt");
  assert.equal(runGate({ QUARANTINE_FILE: absent }).code, 2);
  assert.equal(runGate({ QUARANTINE_MAX_FILE: absent }).code, 2);
});

test("ci.yml runs the gate, and the test job no longer tolerates failure", () => {
  const raw = fs.readFileSync(path.join(repoRoot, ".github", "workflows", "ci.yml"), "utf8");
  // Strip comments FIRST (PROGRAM_STATE.md L15): the comments explaining this
  // change quote `continue-on-error`, and a source scan cannot tell code from
  // prose about code.
  const code = raw.split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");

  assert.match(code, /run: bash scripts\/gated_tests\.sh/, "ci.yml must invoke the gate");

  const testJob = code.slice(code.indexOf("\n  test:"), code.indexOf("\n  docker-build:"));
  assert.ok(
    !/^\s{4}continue-on-error:\s*true/m.test(testJob),
    "the `test` JOB must not carry continue-on-error — that is what made it " +
    "advisory under T1.1, and T1.2 is the step that gives it teeth",
  );
  assert.ok(
    /needs\.test\.result != 'failure'/.test(code),
    "auto-merge must block on the test job; being in `needs` alone only makes " +
    "it WAIT, which is exactly what T1.1 shipped deliberately",
  );
});

test("the gate runs the deploy probe (KNOWN BROKEN #41) as a required suite", () => {
  // Five days of 502 across 30 green merges: every test passed, and nothing
  // ever asked the built bundle the one question Railway asks. The smoke is
  // wired here rather than in ci.yml (FROZEN) — this pins that it stays wired
  // and stays blocking.
  const raw = fs.readFileSync(SCRIPT, "utf8");
  const code = raw.split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
  assert.match(code, /run_suite "deploy-gate smoke[^"]*"\s*\\?\s*\n?\s*node scripts\/deploy_gate_smoke\.mjs/,
    "gated_tests.sh must run scripts/deploy_gate_smoke.mjs through run_suite (so a failure sets fail=1)");
  assert.ok(fs.existsSync(path.join(repoRoot, "scripts", "deploy_gate_smoke.mjs")), "the smoke script must exist");
  const smoke = fs.readFileSync(path.join(repoRoot, "scripts", "deploy_gate_smoke.mjs"), "utf8");
  assert.match(smoke, /killSwitch: true/, "the smoke must boot with the kill switch latched — the Sept-10 state");
  assert.match(smoke, /HEALTHCHECK_TIMEOUT_S = 60/, "the window must match railway.json's healthcheckTimeout");
  assert.match(smoke, /last\.status === 200/, "only HTTP 200 passes — a 503 is Railway's rejection");
});

test("the gate also times the health answer with the broker silent (KNOWN BROKEN #67) as a required suite", () => {
  // 2026-12-15: a listening container answered no probe in Railway's window and the site went down
  // for 8 minutes. The deploy probe above cannot see that (no broker key: Alpaca refuses at once).
  const raw = fs.readFileSync(SCRIPT, "utf8");
  const code = raw.split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
  assert.match(code, /run_suite "health-latency smoke[^"]*"\s*\\?\s*\n?\s*node scripts\/health_latency_smoke\.mjs/,
    "gated_tests.sh must run scripts/health_latency_smoke.mjs through run_suite (so a failure sets fail=1)");
  // after the deploy probe, whose build it reuses
  assert.ok(code.indexOf("deploy_gate_smoke.mjs") < code.indexOf("health_latency_smoke.mjs"));
  const smoke = fs.readFileSync(path.join(repoRoot, "scripts", "health_latency_smoke.mjs"), "utf8");
  // 10 s: under the broker read's own 15 s limit (what an unbounded wait costs), over the 3 s deadline
  // plus the event-loop stalls of a process that has just booted (the first budget, 5 s, failed a runner once)
  assert.match(smoke, /BUDGET_MS = 10_000/, "each answer must come inside 10 s");
  const budget = 10_000;
  assert.ok(budget < 15_000 && budget > 3_000, "the budget must separate a bounded answer from a wait on the broker's limit");
  assert.match(smoke, /r\.status !== 200 \|\| r\.ms > BUDGET_MS/, "a late answer and a non-200 answer both fail");
  assert.match(smoke, /no answer within/, "the run must prove the stall took: the payload has to say the read was given up");
  const stall = fs.readFileSync(path.join(repoRoot, "scripts", "health_latency_stall.cjs"), "utf8");
  assert.match(stall, /paper-api\.alpaca\.markets\/v2\/account/, "the preload stalls the account read the handler makes");
  // the URL the preload stalls is the one bot.ts asks: if the base moves, this fails instead of the smoke passing on nothing
  const bot = fs.readFileSync(path.join(repoRoot, "server", "bot.ts"), "utf8");
  assert.match(bot, /const ALPACA_BASE = "https:\/\/paper-api\.alpaca\.markets"/);
});
