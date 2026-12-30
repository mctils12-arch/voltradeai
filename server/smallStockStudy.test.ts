// smallStockStudy — the night job that runs the pre-registered small-stock
// direction study once. Run: npx tsx --test server/smallStockStudy.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  MAX_STARTS, SMALL_STOCK_JOB, SMALL_STOCK_TIMEOUT_MS, SMALL_STOCK_WAITS_FOR, SMALL_STOCK_WINDOW_END_MIN,
  decideSmallStock, inSmallStockWindow, parseSmallStockSummary, runSmallStock, smallStockCmd, smallStockFlag, smallStockRoot, smallStockVerdict,
} from "./smallStockStudy";
import { WALKFORWARD_ENV_CAPS, type WalkforwardExec } from "./walkforward";
import { NEED_FREE_MB } from "./skyNight";
import { JOB_REGISTRY, type JobRun } from "./jobHeartbeat";

const here = path.dirname(fileURLToPath(import.meta.url));
const T = (s: string) => Date.parse(s);
const NIGHT = T("2026-12-30T06:00:00Z");       // Wednesday 01:00 ET
const LATE = T("2026-12-30T08:30:00Z");        // 03:30 ET
const base = { enabled: true, done: null as string | null, panelBuildId: "b20261129" as string | null, busy: null as string | null, headroomMB: 6000 as number | null, runs: [] as JobRun[] };
const run = (at: string, status: JobRun["status"] = "error"): JobRun => ({ startedAt: T(at), finishedAt: T(at) + 1000, status });

test("flag and registry agree; the kill ends every run before the bot's day at 04:00 ET", () => {
  const job = JOB_REGISTRY.find((j) => j.id === SMALL_STOCK_JOB);
  assert.ok(job && job.source === "server/smallStockStudy.ts" && job.kind === "daily");
  for (const [v, on] of [[undefined, true], ["1", true], ["0", false], ["off", false], ["", false]] as const) {
    const env = v === undefined ? {} : { VOLTRADE_SMALL_STOCK_STUDY: v };
    assert.equal(smallStockFlag(env).on, on);
    assert.equal(job.enabledWhen!(env), on);
  }
  assert.ok(SMALL_STOCK_WINDOW_END_MIN + SMALL_STOCK_TIMEOUT_MS / 60_000 < 4 * 60);
  assert.ok(job.maxRunMs! > SMALL_STOCK_TIMEOUT_MS);
  for (const id of SMALL_STOCK_WAITS_FOR) assert.ok(JOB_REGISTRY.some((j) => j.id === id), id);
  for (const id of ["price_panel_build", "sky_day_nightly", "ml_retrain"]) assert.ok(SMALL_STOCK_WAITS_FOR.includes(id), id);
});

test("starts only at night, never in market hours, summer and winter", () => {
  assert.equal(inSmallStockWindow(NIGHT), true);
  for (const at of ["2026-12-30T05:20:00Z", "2026-12-30T08:15:00Z", "2026-12-30T14:30:00Z", "2026-12-30T21:00:00Z", "2026-07-01T14:00:00Z"]) assert.equal(inSmallStockWindow(T(at)), false, at);
  assert.equal(inSmallStockWindow(T("2026-07-01T05:00:00Z")), true);
  for (let h = 4; h < 24; h++) assert.equal(decideSmallStock(T("2026-12-30T05:00:00Z") + h * 3_600_000, base).action, "idle", `${h}:00 ET`);
});

test("one look: with a result the night is one skipped line and nothing runs", () => {
  const d = decideSmallStock(NIGHT, { ...base, done: "NOTHING_PREDICTS" });
  assert.equal(d.action, "skip");
  assert.match(d.reason, /one registered run is done: NOTHING_PREDICTS/);
  assert.equal(decideSmallStock(NIGHT, { ...base, done: "NOTHING_PREDICTS", runs: [run("2026-12-30T05:35:00Z", "skipped")] }).action, "idle");
});

test("waits for the panel's other users, for memory and for a panel; two starts a night at most", () => {
  assert.equal(decideSmallStock(NIGHT, base).action, "run");
  assert.deepEqual(decideSmallStock(NIGHT, { ...base, busy: "price_panel_build" }), { action: "idle", reason: "waiting for price_panel_build" });
  assert.equal(decideSmallStock(NIGHT, { ...base, panelBuildId: null }).action, "idle");
  assert.match(decideSmallStock(NIGHT, { ...base, headroomMB: NEED_FREE_MB - 1 }).reason, /memory was short/);
  assert.equal(decideSmallStock(NIGHT, { ...base, headroomMB: null }).action, "run", "a container without a limit");
  const once = [run("2026-12-30T05:35:00Z")];
  assert.equal(decideSmallStock(NIGHT, { ...base, runs: once }).action, "run", "a run cut by a release starts again");
  assert.equal(decideSmallStock(NIGHT, { ...base, runs: Array(MAX_STARTS).fill(once[0]) }).action, "idle");
  assert.equal(decideSmallStock(NIGHT, { ...base, runs: [run("2026-12-29T06:00:00Z"), run("2026-12-29T07:00:00Z")] }).action, "run", "last night's do not count");
});

test("a night on which nothing could start says why, once", () => {
  const d = decideSmallStock(LATE, { ...base, busy: "price_panel_build" });
  assert.equal(d.action, "skip");
  assert.match(d.reason, /no start tonight: waiting for price_panel_build/);
  assert.equal(decideSmallStock(LATE, { ...base, runs: [run("2026-12-30T06:00:00Z")] }).action, "idle");
  assert.equal(decideSmallStock(LATE, base).action, "skip", "never starts after 03:15");
});

test("run: long-job lane, parsed summary, version never interpolated unchecked", async () => {
  const calls: Array<{ cmd: string; opts: Record<string, unknown> }> = [];
  const ok: WalkforwardExec = async (cmd, opts) => {
    calls.push({ cmd, opts: opts as Record<string, unknown> });
    return { stdout: 'x\n{"status":"ok","verdict":"NOTHING_PREDICTS","build_id":"b20261129","predicts":0,"pays":0,"elapsed_s":700,"peak_rss_mb":1000}\n', stderr: "" };
  };
  const r = await runSmallStock({ PATH: "/usr/bin" }, ok);
  assert.equal(r.status, "ok");
  assert.match(r.detail, /NOTHING_PREDICTS: 0 predict, 0 pay/);
  assert.match(calls[0].cmd, /^python3 small_stock_direction\.py --run --nice 19 --max-rss-mb 1500 --code-version /);
  assert.equal(calls[0].opts.timeout, SMALL_STOCK_TIMEOUT_MS);
  assert.equal(calls[0].opts.killSignal, "SIGKILL");
  for (const [k, v] of Object.entries(WALKFORWARD_ENV_CAPS)) assert.equal((calls[0].opts.env as Record<string, string>)[k], v);
  const killed: WalkforwardExec = async () => { throw Object.assign(new Error("x"), { killed: true }); };
  assert.match((await runSmallStock({}, killed)).detail, /40-minute budget/);
  const failed: WalkforwardExec = async () => { throw Object.assign(new Error("x"), { code: 1, stdout: '{"status":"error","reason":"MemoryBudgetExceeded: 1501 MB"}\n' }); };
  assert.deepEqual(await runSmallStock({}, failed), { status: "error", detail: "MemoryBudgetExceeded: 1501 MB" });
  assert.equal(parseSmallStockSummary('{"status":"insufficient","reason":"asset names unavailable"}').status, "insufficient");
  assert.equal(parseSmallStockSummary("Traceback").status, "error");
  assert.equal(smallStockCmd("1.0.9; rm -rf /"), smallStockCmd("unknown"));
});

test("the result is read where the Python writes it, and a broken file is not a result", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "ssd-"));
  try {
    const root = smallStockRoot({ DATA_DIR: tmp });
    assert.equal(path.basename(root), "small_stock_direction");
    assert.match(fs.readFileSync(path.join(here, "..", "storage_config.py"), "utf8"), /SMALL_STOCK_DIR = os\.path\.join\(DATA_DIR, "small_stock_direction"\)/);
    assert.equal(smallStockVerdict(root), null);
    fs.mkdirSync(root);
    fs.writeFileSync(path.join(root, "latest.json"), JSON.stringify({ verdict: "TRAITS_ONLY" }));
    assert.equal(smallStockVerdict(root), "TRAITS_ONLY");
  } finally { fs.rmSync(tmp, { recursive: true, force: true }); }
});

test("wiring: booted from routes.ts, no new route, no order path, not the shared Python queue", () => {
  assert.ok(fs.readFileSync(path.join(here, "routes.ts"), "utf8").includes("bootSmallStockStudy();"));
  const src = fs.readFileSync(path.join(here, "smallStockStudy.ts"), "utf8");
  assert.ok(!/app\.(get|post)|execPythonSerialized|pythonRunning|pythonRpc|\/orders|method:\s*"/.test(src));
  const py = fs.readFileSync(path.join(here, "..", "small_stock_direction.py"), "utf8");
  assert.ok(!/requests\.(post|put|patch|delete)|\/v2\/orders/.test(py));
});
