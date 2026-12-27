// gtrendsArchive — the nightly job that runs gtrends_archive_job.py (repo root):
// one round of 20 Google Trends pulls per ET night, 21:00-23:00 ET; each night
// is also the gate-1 access record (research/open_questions.md 2026-12-19).
// Run: npx tsx --test server/gtrendsArchive.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  gtrendsArchiveCmd, inGtrendsArchiveWindow, decideGtrendsArchive, parseGtrendsArchiveSummary, runGtrendsArchive,
  gtrendsArchiveEnabled, gtrendsArchiveRoot, gtrendsArchiveLastFinishedAt,
  GTRENDS_ARCHIVE_JOB, GTRENDS_ARCHIVE_TIMEOUT_MS, GTRENDS_ARCHIVE_WINDOW_START_MIN, GTRENDS_ARCHIVE_WINDOW_END_MIN,
  GTRENDS_ARCHIVE_MIN_FREE_BYTES,
} from "./gtrendsArchive";
import { WALKFORWARD_ENV_CAPS, type WalkforwardExec } from "./walkforward";
import { JOB_REGISTRY } from "./jobHeartbeat";

const here = path.dirname(fileURLToPath(import.meta.url));
// 2026-12-19 02:30Z = 21:30 ET on Fri 2026-12-18 (EST)
const IN = Date.parse("2026-12-19T02:30:00Z");
const base = { enabled: true, lastFinishedAt: null as string | null, lastAttemptDay: "", freeBytes: 5e9 as number | null };

// The Python's own last stdout lines (2026-12-19, session machine: a real round, and a 429 stop).
const REAL_OK = JSON.stringify({ status: "ok", day: "2026-12-19", ok: 20, of: 20, met_bar: true, stopped_at_429: null, first_errors: {}, nights: 1, nights_met_bar: 1, elapsed_s: 18.3, peak_rss_mb: 135.4 });
const REAL_429 = JSON.stringify({ status: "error", day: "2026-12-19", ok: 0, of: 20, met_bar: false, stopped_at_429: "barkbox", first_errors: { barkbox: "TooManyRequestsError: 429" }, nights: 1, nights_met_bar: 0, elapsed_s: 0.0, peak_rss_mb: 109.5, reason: "0/20 terms (bar 80%), stopped at the first 429 on 'barkbox'" });

test("registry: a daily job due when the window opens, grace covering the window and the budget; one flag", () => {
  const job = JOB_REGISTRY.find((j) => j.id === GTRENDS_ARCHIVE_JOB);
  assert.ok(job && job.kind === "daily" && job.source === "server/gtrendsArchive.ts");
  assert.ok(job!.maxRunMs >= GTRENDS_ARCHIVE_TIMEOUT_MS);
  if (job!.kind === "daily") {
    assert.equal(job!.tz, "America/New_York");
    assert.equal(job!.dueMin, GTRENDS_ARCHIVE_WINDOW_START_MIN);
    assert.equal(job!.tradingDaysOnly, false, "search happens every day");
    assert.ok(job!.graceMs >= (GTRENDS_ARCHIVE_WINDOW_END_MIN - GTRENDS_ARCHIVE_WINDOW_START_MIN) * 60_000 + GTRENDS_ARCHIVE_TIMEOUT_MS);
  }
  for (const [v, on] of [[undefined, true], ["1", true], ["on", true], ["0", false], ["off", false], ["", false]] as const) {
    const env = v === undefined ? {} : { VOLTRADE_GTRENDS_ARCHIVE: v };
    assert.equal(gtrendsArchiveEnabled(env), on);
    assert.equal(job!.enabledWhen!(env), on);
  }
});

test("window: 21:00-23:00 ET, DST-aware", () => {
  assert.equal(inGtrendsArchiveWindow(IN), true);
  assert.equal(inGtrendsArchiveWindow(Date.parse("2026-12-19T01:59:00Z")), false); // 20:59 EST
  assert.equal(inGtrendsArchiveWindow(Date.parse("2026-12-19T02:00:00Z")), true); // 21:00 EST
  assert.equal(inGtrendsArchiveWindow(Date.parse("2026-12-19T04:00:00Z")), false); // 23:00 EST
  assert.equal(inGtrendsArchiveWindow(Date.parse("2026-07-15T01:30:00Z")), true); // 21:30 EDT
});

test("decide: one attempt per ET night, also after an error; restart-safe; volume floor", () => {
  assert.deepEqual(decideGtrendsArchive(IN, { ...base, enabled: false }), { action: "idle", reason: "VOLTRADE_GTRENDS_ARCHIVE off" });
  assert.equal(decideGtrendsArchive(Date.parse("2026-12-18T20:00:00Z"), base).action, "idle");
  const run = decideGtrendsArchive(IN, base);
  assert.equal(run.action, "run");
  assert.equal((run as { day: string }).day, "2026-12-18", "the ET day, not the UTC date");
  assert.equal(decideGtrendsArchive(IN, { ...base, lastAttemptDay: "2026-12-18" }).action, "idle");
  // finished 21:05 ET the same night before a restart
  assert.match(decideGtrendsArchive(IN, { ...base, lastFinishedAt: "2026-12-19T02:05:00Z" }).reason, /before a restart/);
  // the previous night's finish does not block tonight
  assert.equal(decideGtrendsArchive(IN, { ...base, lastFinishedAt: "2026-12-18T02:05:00Z" }).action, "run");
  const low = decideGtrendsArchive(IN, { ...base, freeBytes: GTRENDS_ARCHIVE_MIN_FREE_BYTES - 1 });
  assert.equal(low.action, "skip");
  assert.equal(decideGtrendsArchive(IN, { ...base, freeBytes: null }).action, "run", "unknown free space does not block");
});

test("parse: the night's count and the access record lead the row; below the bar says why", () => {
  const ok = parseGtrendsArchiveSummary(`noise\n${REAL_OK}\n`);
  assert.equal(ok.status, "ok");
  assert.match(ok.detail, /^20\/20 terms; access record 1\/1 nights met the 80% bar/);
  const bad = parseGtrendsArchiveSummary(REAL_429);
  assert.equal(bad.status, "error");
  assert.match(bad.detail, /0\/20 terms — 0\/20 terms \(bar 80%\), stopped at the first 429 on 'barkbox'; access record 0\/1/);
  const sk = parseGtrendsArchiveSummary(JSON.stringify({ status: "skipped", reason: "2026-12-19 already on file", nights: 3, nights_met_bar: 2 }));
  assert.equal(sk.status, "skipped");
  assert.match(sk.detail, /already on file; access record 2\/3/);
  assert.equal(parseGtrendsArchiveSummary("Traceback ...").status, "error");
  assert.equal(parseGtrendsArchiveSummary(JSON.stringify({ status: "error", reason: "ModuleNotFoundError: pytrends" })).detail, "ModuleNotFoundError: pytrends");
  assert.equal(parseGtrendsArchiveSummary(JSON.stringify([1])).status, "error");
});

test("run: the exact command, the env caps, the budget; a below-bar exit 1 keeps its summary; a kill is named", async () => {
  let seen: { cmd: string; opts: Record<string, unknown> } | null = null;
  const okExec: WalkforwardExec = async (cmd, opts) => { seen = { cmd, opts: opts as Record<string, unknown> }; return { stdout: REAL_OK, stderr: "" }; };
  const out = await runGtrendsArchive({ DATA_DIR: "/x" }, okExec);
  assert.equal(out.status, "ok");
  assert.match(seen!.cmd, /^python3 gtrends_archive_job\.py --run --nice 19 --code-version [0-9A-Za-z.+-]+$/);
  assert.equal(seen!.opts.timeout, GTRENDS_ARCHIVE_TIMEOUT_MS);
  for (const [k, v] of Object.entries(WALKFORWARD_ENV_CAPS)) assert.equal((seen!.opts.env as Record<string, string>)[k], v);
  const exit1: WalkforwardExec = async () => { throw Object.assign(new Error("exit 1"), { code: 1, stdout: REAL_429, stderr: "" }); };
  const r1 = await runGtrendsArchive({}, exit1);
  assert.equal(r1.status, "error");
  assert.match(r1.detail, /stopped at the first 429/);
  const killed: WalkforwardExec = async () => { throw Object.assign(new Error("killed"), { killed: true, signal: "SIGKILL" }); };
  assert.match((await runGtrendsArchive({}, killed)).detail, /exceeded the 10-minute budget/);
  const crash: WalkforwardExec = async () => { throw Object.assign(new Error("x"), { code: 2, stderr: "ImportError: no pytrends" }); };
  assert.match((await runGtrendsArchive({}, crash)).detail, /code=2 .*no pytrends/);
  assert.equal(gtrendsArchiveCmd("bad version; rm -rf /"), "python3 gtrends_archive_job.py --run --nice 19 --code-version unknown");
});

test("root + _last_run.json: DATA_DIR/datacore_archive/gtrends; missing file is null, not a throw", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gtrends-"));
  const root = gtrendsArchiveRoot({ DATA_DIR: dir });
  assert.equal(root, path.join(dir, "datacore_archive", "gtrends"));
  assert.equal(gtrendsArchiveLastFinishedAt(root), null);
  fs.mkdirSync(root, { recursive: true });
  fs.writeFileSync(path.join(root, "_last_run.json"), JSON.stringify({ finished_at: "2026-12-19T02:44:48Z", status: "ok" }));
  assert.equal(gtrendsArchiveLastFinishedAt(root), "2026-12-19T02:44:48Z");
});

test("the Python the command names ships at the repo root, with the flags the command passes", () => {
  const py = fs.readFileSync(path.join(here, "..", "gtrends_archive_job.py"), "utf8");
  for (const flag of ["--run", "--nice", "--code-version"]) assert.ok(py.includes(`"${flag}"`), flag);
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.match(routes, /bootGtrendsArchive\(\);/);
});
