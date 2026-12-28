import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { classifyFleetAnswer, fleetWarmingLine, FLEET_ROW_WARMING_NOTE, WARM_RETRY_S_DEFAULT } from "./fleetWarming";

const clock = (ms: number) => new Date(ms).toISOString().slice(11, 16); // UTC HH:MM, stable in a test
const ASKED = Date.parse("2026-12-09T15:02:00Z");

test("503 + Retry-After + warming_up with a start time still ahead: the line names it", () => {
  const a = classifyFleetAnswer(503, "60", { warming_up: true, first_pass_due_at: "2026-12-09T15:07:00.000Z" });
  assert.deepEqual(a, { kind: "warming", retryS: 60, dueAt: "2026-12-09T15:07:00.000Z" });
  assert.equal(
    fleetWarmingLine(a as { retryS: number; dueAt: string | null }, ASKED, clock),
    "The site restarted and is adding up these flights again, starting at 15:07. We last checked at 15:02 and will check again in 60 seconds.",
  );
});

test("503 warming without a start time, or with one already past: no start time is claimed", () => {
  const none = classifyFleetAnswer(503, "30", { warming_up: true, first_pass_due_at: null });
  assert.deepEqual(none, { kind: "warming", retryS: 30, dueAt: null });
  const line = "The site restarted and is adding up these flights again. We last checked at 15:02 and will check again in 30 seconds.";
  assert.equal(fleetWarmingLine(none as { retryS: number; dueAt: string | null }, ASKED, clock), line);
  const past = classifyFleetAnswer(503, "30", { warming_up: true, first_pass_due_at: "2026-12-09T14:55:00Z" });
  assert.equal(fleetWarmingLine(past as { retryS: number; dueAt: string | null }, ASKED, clock), line);
});

test("Retry-After missing or nonsense falls back to the default; tiny values are floored", () => {
  assert.deepEqual(classifyFleetAnswer(503, null, { warming_up: true }), { kind: "warming", retryS: WARM_RETRY_S_DEFAULT, dueAt: null });
  assert.deepEqual(classifyFleetAnswer(503, "soon", { warming_up: true }), { kind: "warming", retryS: WARM_RETRY_S_DEFAULT, dueAt: null });
  assert.deepEqual(classifyFleetAnswer(503, "1", { warming_up: true }), { kind: "warming", retryS: 5, dueAt: null });
});

test("another error is an error, including a 503 that is not the warming answer", () => {
  assert.deepEqual(classifyFleetAnswer(500, null, { warming_up: false }), { kind: "error", status: 500 });
  assert.deepEqual(classifyFleetAnswer(503, "60", { }), { kind: "error", status: 503 });
  assert.deepEqual(classifyFleetAnswer(502, null, null), { kind: "error", status: 502 });
});

test("a normal answer is ok", () => {
  assert.deepEqual(classifyFleetAnswer(200, null, { warming_up: undefined }), { kind: "ok" });
});

test("the row's note says building and when the row asks again", () => {
  assert.match(FLEET_ROW_WARMING_NOTE, /^adding up flights after a restart, checking again in 5 minutes$/);
});

test("a failed ask while a saved answer shows is asked again", () => {
  const src = readFileSync(new URL("../pages/fleetUtilization.tsx", import.meta.url), "utf8");
  assert.equal((src.match(/setError\(true\); askAgainForKept\(\)/g) ?? []).length, 2);
});
