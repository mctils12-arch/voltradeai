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
    { stream: "waitlist", age_hours: 2000, newest_file: "x" },
    { stream: "sentinel2", age_hours: 900, newest_file: "x" },
    { stream: "cropconditions", age_hours: 60 * 24, newest_file: "x" }, // December
    { stream: "brand_new", age_hours: 1, newest_file: "x" },
  ], NOW);
  const st = Object.fromEntries(rows.map((r) => [r.label, r.status]));
  assert.deepEqual(st, {
    vessels: "fresh", aircraft: "late", cftccot: "fresh", earthquakes: "stale", griddemand: "dead",
    waitlist: "event", sentinel2: "session", cropconditions: "off", brand_new: "stale",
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

// ── [RULE-REVIEW] 2026-12-09: archives judged by a cadence that is not how they write ──
// faastatus writes only when a program starts or changes: its row is judged on
// the poller's heartbeat. settlementstress writes a date only once the SEC
// fails-to-deliver half-month file covering it lands: it runs on secftd's clock.

const T = Date.parse("2026-12-09T13:55:50.967Z"); // the production payload read 2026-12-09
const HB = (lastOk: string | null, standing: string | null = "6 programs standing", boot = "2026-12-09T09:00:00Z") =>
  ({ lastOkMs: lastOk ? Date.parse(lastOk) : null, bootMs: Date.parse(boot), pollEveryMs: 15 * 60_000, standing });

test("faastatus: a quiet archive with a live poller is fresh; newest stays the archived change; the note says why", () => {
  const [r] = archiveRows([{ stream: "faastatus", age_hours: 7.7, newest_file: "x" }], T, { faastatus: HB("2026-12-09T13:41:45Z") });
  assert.equal(r.status, "fresh");
  assert.equal(r.age_h, 7.7, "age is still the archive's");
  assert.equal(r.newest, new Date(T - 7.7 * 3_600_000).toISOString());
  assert.equal(r.cadence_h, 0.25, "judged at the 15-min poll interval");
  assert.equal(r.note, "writes only when a program starts or changes; last polled 13:41 UTC; 6 programs standing");
});

test("faastatus CONTROL: a dead poller still reads not-fresh, then stale, whatever the archive says", () => {
  const at = (lastOk: string) => archiveRows([{ stream: "faastatus", age_hours: 0.1, newest_file: "x" }], T, { faastatus: HB(lastOk) })[0].status;
  assert.equal(at("2026-12-09T13:26:00Z"), "fresh", "30 min since the last poll (2 polls)");
  assert.equal(at("2026-12-09T12:55:00Z"), "late", "an hour without a poll is late");
  assert.equal(at("2026-12-09T12:40:00Z"), "stale", "more than 75 min (5 polls) without one is stale");
  // even a just-written archive does not rescue a silent poller
  assert.equal(at("2026-12-09T08:00:00Z"), "stale");
});

test("faastatus after a restart: not judged for one poll interval (labelled), then late/stale if no poll succeeds", () => {
  const boot = "2026-12-09T13:50:00Z";
  const first = archiveRows([{ stream: "faastatus", age_hours: 7.7, newest_file: "x" }], T, { faastatus: HB(null, null, boot) })[0];
  assert.equal(first.status, "idle");
  assert.equal(first.note, "writes only when a program starts or changes; no poll has finished since the server started at 13:50 UTC, not judged until 14:05 UTC");
  const later = (min: number) => archiveRows([{ stream: "faastatus", age_hours: 7.7, newest_file: "x" }], Date.parse(boot) + min * 60_000, { faastatus: HB(null, null, boot) })[0];
  assert.equal(later(20).status, "late", "past the first interval with no successful poll: never fresh");
  assert.match(String(later(20).note), /no poll has succeeded since the server started at 13:50 UTC/);
  assert.equal(later(80).status, "stale");
  // no heartbeat wired at all: shown, labelled, not judged
  const unwired = archiveRows([{ stream: "faastatus", age_hours: 7.7, newest_file: "x" }], T)[0];
  assert.equal(unwired.status, "idle");
  assert.match(String(unwired.note), /heartbeat is not wired/);
});

test("settlementstress runs on secftd's clock, derived from secftd's spec", () => {
  assert.equal(STREAM_CADENCE.settlementstress.cadenceH, STREAM_CADENCE.secftd.cadenceH);
  assert.equal(STREAM_CADENCE.settlementstress.mode, "polled");
  const src = fs.readFileSync(path.join(here, "freshnessTable.ts"), "utf8");
  assert.match(src, /settlementstress: \{ mode: "polled", cadenceH: SECFTD_SPEC\.cadenceH,/, "derived, not restated");
  assert.match(src, /secftd: SECFTD_SPEC,/);
  const [r] = archiveRows([{ stream: "settlementstress", age_hours: 207.5, newest_file: "x" }], T);
  assert.equal(r.status, "fresh");
  assert.equal(r.note, "waits for the SEC fails-to-deliver half-month file (secftd's cadence)");
});

test("settlementstress CONTROL: if secftd stops landing, settlementstress turns late and stale on secftd's own clock", () => {
  const c = STREAM_CADENCE.secftd.cadenceH!;
  const st = (h: number) => archiveRows([{ stream: "secftd", age_hours: h, newest_file: "x" }, { stream: "settlementstress", age_hours: h, newest_file: "x" }], T)
    .map((r) => r.status);
  assert.deepEqual(st(2 * c + 1), ["late", "late"]);
  assert.deepEqual(st(5 * c + 1), ["stale", "stale"]);
});

test("the live table carries registered heartbeats; routes.ts registers the FAA poller's", () => {
  const routes = fs.readFileSync(path.join(here, "routes.ts"), "utf8");
  assert.match(routes, /setHeartbeatSource\("faastatus", \(\) => faaPollHeartbeat\(\)\)/);
  const t = buildFreshnessTable({ streams: [{ stream: "faastatus", age_hours: 7.7, newest_file: "x" }], faa: noFaa, jobs: [], heartbeats: { faastatus: HB("2026-12-09T13:41:45Z") } }, T);
  assert.ok(!t.not_fresh.includes("archive:faastatus"));
});

test("volcanoes and bank failures: a quiet stretch is calm, a poller that stopped getting answers is flagged (2026-12-30: both were shown, never judged)", () => {
  const now = Date.parse("2026-12-30T00:00:00Z"), H = 3_600_000;
  const facts = [{ stream: "volcanoes", age_hours: 2000, newest_file: "x" }, { stream: "fdicfailures", age_hours: 900, newest_file: "x" }];
  const at = (h: number) => Object.fromEntries(archiveRows(facts, now, {
    volcanoes: { lastOkMs: now - h * 0.5 * H, bootMs: now - 99 * H, pollEveryMs: 0.5 * H, standing: null },
    fdicfailures: { lastOkMs: now - h * 12 * H, bootMs: now - 99 * H, pollEveryMs: 12 * H, standing: null },
  }).map((r) => [r.label, r.status]));
  assert.deepEqual(at(1), { volcanoes: "fresh", fdicfailures: "fresh" });
  assert.deepEqual(at(3), { volcanoes: "late", fdicfailures: "late" });
  assert.deepEqual(at(6), { volcanoes: "stale", fdicfailures: "stale" });
});
