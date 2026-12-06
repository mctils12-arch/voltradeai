// G.3 battery (2026-12-06): one freshness table for archive streams, FAA
// cycle data and scheduled jobs; cadence from a registry in code; late at 2x,
// stale at 5x; informational on /api/health, never a gate.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { cycleAt } from "./cifp";
import {
  STREAM_CADENCE, archiveRows, buildFreshnessTable, cadenceStatus, cycleRow, faaRows, freshnessHealthBlock, jobRows,
  ROLLOVER_GRACE_H, type FaaInputs, type JobFact,
} from "./freshnessTable";

const here = path.dirname(fileURLToPath(import.meta.url));
const NOW = Date.UTC(2026, 11, 6, 21, 0); // 2026-12-06 21:00Z, cycle 2612 in effect
const noFaa: FaaInputs = { cifp: null, dtpp: null, nasr: null, aero: null };

test("registry: every manifested stream states a numeric cadence (or a mode), and nothing is registered without a manifest", () => {
  const manifests = fs.readdirSync(path.join(here, "..", "datacore", "manifests")).filter((f) => f.endsWith(".json")).map((f) => f.replace(/\.json$/, "")).sort();
  assert.deepEqual(Object.keys(STREAM_CADENCE).sort(), manifests);
  for (const [k, v] of Object.entries(STREAM_CADENCE)) {
    if (v.mode === "polled") assert.ok(typeof v.cadenceH === "number" && v.cadenceH > 0, `${k}: a polled stream needs cadenceH`);
    else assert.equal(v.cadenceH, undefined, `${k}: event/session streams are not cadence-judged`);
  }
});

test("cadence status: fresh <= 2x < late <= 5x < stale; no record is dead", () => {
  assert.equal(cadenceStatus(2, 1), "fresh");
  assert.equal(cadenceStatus(2.01, 1), "late");
  assert.equal(cadenceStatus(5, 1), "late");
  assert.equal(cadenceStatus(5.01, 1), "stale");
  assert.equal(cadenceStatus(null, 1), "dead");
});

test("archive rows: polled streams judged on their own cadence; event/session streams shown, not judged; out of season is off", () => {
  const rows = archiveRows([
    { stream: "vessels", age_hours: 0.5, newest_file: "x" },
    { stream: "aircraft", age_hours: 3, newest_file: "x" },        // 3x an hourly cadence
    { stream: "cftccot", age_hours: 6 * 24, newest_file: "x" },     // weekly, 6 days: fresh
    { stream: "earthquakes", age_hours: 10, newest_file: "x" },    // 10x hourly
    { stream: "griddemand", age_hours: null, newest_file: null },
    { stream: "fdicfailures", age_hours: 2000, newest_file: "x" },
    { stream: "sentinel2", age_hours: 900, newest_file: "x" },
    { stream: "cropconditions", age_hours: 60 * 24, newest_file: "x" }, // December
    { stream: "brand_new", age_hours: 1, newest_file: "x" },
  ], NOW);
  const st = Object.fromEntries(rows.map((r) => [r.label, r.status]));
  assert.deepEqual(st, {
    vessels: "fresh", aircraft: "late", cftccot: "fresh", earthquakes: "stale", griddemand: "dead",
    fdicfailures: "event", sentinel2: "session", cropconditions: "off", brand_new: "stale",
  });
  const air = rows.find((r) => r.label === "aircraft")!;
  assert.equal(air.cadence_h, 1);
  assert.equal(air.age_h, 3);
  assert.equal(air.newest, new Date(NOW - 3 * 3_600_000).toISOString());
  assert.match(String(rows.find((r) => r.label === "brand_new")!.note), /no cadence registered/);
});

test("FAA cycle rows: fresh on the cycle in effect, late in the first 24 h after a rollover, stale after, idle until loaded", () => {
  const cur = cycleAt(NOW);
  const prev = cycleAt(NOW, -1);
  assert.equal(cycleRow("x", "x", true, cur.ident, cur.effectiveMs, cur.ident, cur.effectiveMs, NOW).status, "fresh");
  const justRolled = cur.effectiveMs + 2 * 3_600_000;
  assert.equal(cycleRow("x", "x", true, prev.ident, prev.effectiveMs, cur.ident, cur.effectiveMs, justRolled).status, "late");
  const dayLater = cur.effectiveMs + (ROLLOVER_GRACE_H + 1) * 3_600_000;
  const r = cycleRow("x", "x", true, prev.ident, prev.effectiveMs, cur.ident, cur.effectiveMs, dayLater);
  assert.equal(r.status, "stale");
  assert.match(String(r.note), new RegExp(`serving ${prev.ident}; ${cur.ident} has been in effect for 25 h`));
  assert.equal(cycleRow("x", "x", false, null, null, cur.ident, cur.effectiveMs, NOW).status, "idle");
});

test("FAA rows from production's 2026-12-06 shape: CIFP and d-TPP on 2612, NASR 2026-11-26, charts on 2026-09-03 against 2026-10-29", () => {
  const cur = cycleAt(NOW);
  const rows = faaRows({
    cifp: { loaded: true, cycle: { ident: cur.ident, effectiveMs: cur.effectiveMs } },
    dtpp: { loaded: true, cycle: cur.ident },
    nasr: "2026-11-26",
    aero: { current_faa_cycle: "2026-10-29", editions: { sectional: "2026-09-03", tac: "2026-09-03" }, stale: ["sectional", "tac"], unverified: [] },
  }, NOW);
  const st = Object.fromEntries(rows.map((r) => [r.id, r.status]));
  assert.equal(cur.ident, "2612");
  assert.deepEqual(st, { "faa:cifp": "fresh", "faa:dtpp": "fresh", "faa:nasr": "fresh", "faa:chart:sectional": "stale", "faa:chart:tac": "stale" });
  const sec = rows.find((r) => r.id === "faa:chart:sectional")!;
  assert.equal(sec.cadence_h, 56 * 24);
  assert.match(String(sec.note), /serving 2026-09-03; 2026-10-29 has been in effect/);
  // a NASR bundle one cycle behind, days after the rollover, is stale
  const behind = faaRows({ ...noFaa, nasr: "2026-10-29" }, NOW).find((r) => r.id === "faa:nasr")!;
  assert.equal(behind.status, "stale");
  // a d-TPP store still on 2611 an hour after 2612 took effect is late, not yet stale
  const t = cur.effectiveMs + 3_600_000;
  assert.equal(faaRows({ ...noFaa, dtpp: { loaded: true, cycle: cycleAt(NOW, -1).ident } }, t).find((r) => r.id === "faa:dtpp")!.status, "late");
});

test("job rows keep the heartbeat registry's own verdict", () => {
  const j = (id: string, status: JobFact["status"], disabled = false): JobFact => ({ id, label: id, status, disabled, last_finish_at: "2026-12-06T20:00:00Z", schedule: "nightly" });
  const rows = jobRows([j("a", "ok"), j("b", "not_due"), j("c", "late"), j("d", "missing"), j("e", "errored"), j("f", "errored", true)], NOW);
  assert.deepEqual(rows.map((r) => r.status), ["fresh", "fresh", "late", "stale", "stale", "off"]);
  assert.equal(rows[0].age_h, 1);
  assert.match(String(rows[4].note), /last run errored/);
});

test("table: degraded when any row is late/stale/dead, alarms first, never a gate; unknown while an input is missing", () => {
  const t = buildFreshnessTable({
    streams: [{ stream: "vessels", age_hours: 0.2, newest_file: "x" }, { stream: "aircraft", age_hours: 9, newest_file: "x" }],
    faa: noFaa,
    jobs: [{ id: "j", label: "j", status: "ok", disabled: false, last_finish_at: null, schedule: "s" }],
  }, NOW);
  assert.equal(t.status, "degraded");
  assert.deepEqual(t.not_fresh, ["archive:aircraft"]);
  assert.equal(t.rows[0].id, "archive:aircraft", "alarms sort first");
  assert.equal(t.counts.stale, 1);
  assert.equal(t.gates_top_level_status, false);
  const h = freshnessHealthBlock(t);
  assert.equal(h.rows_at, "/api/data/freshness");
  assert.equal(h.rows.length, t.rows.length);
  const warming = buildFreshnessTable({ streams: null, faa: noFaa, jobs: [] }, NOW);
  assert.equal(warming.status, "unknown");
  assert.match(warming.missing_inputs[0], /inventory/);
});

test("wiring: /api/health carries the block without touching the top-level status; the route and the d-TPP source are registered", () => {
  const bot = fs.readFileSync(path.join(here, "bot.ts"), "utf8");
  const i = bot.indexOf("checks.checks.freshness = freshnessHealthBlock(liveFreshnessTable(publicJobsReport().jobs))");
  assert.ok(i > 0);
  const block = bot.slice(i - 600, i + 400);
  assert.ok(!/checks\.status\s*=/.test(block), "the freshness block never sets the top-level status");
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.match(routes, /app\.get\("\/api\/data\/freshness"[\s\S]{0,400}liveFreshnessTable\(jobs\)/);
  const proc = fs.readFileSync(path.join(here, "procedures.ts"), "utf8");
  assert.match(proc, /setDtppStatusSource\(\(\) => \{ const s = ctx\(\)\.dtpp\.status\(\)/);
});
