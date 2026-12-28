import { test } from "node:test";
import assert from "node:assert/strict";
import { DAY_TRACE_CACHE, DAY_TRACE_MAX_PER_MIN, DAY_TRACE_TTL_MS, createDayTraces, dayTraceRows } from "./aircraftDayTrace";
import { parseTrace } from "./trackedPlanes";

const body = (hex: string) => ({ icao: hex, timestamp: 1_000_000, trace: [[0, 35.21, -80.94, "ground", 5, 180], [60, 35.3, -80.9, 5000, 220, 40], [120.4, 35.4, -80.8, 9000, 260, 40]] });
const fake = (o: { fail?: boolean } = {}) => {
  const urls: string[] = [];
  const f = (async (u: string | URL | Request) => {
    urls.push(String(u));
    if (o.fail) return new Response("no", { status: 503 });
    return new Response(JSON.stringify(body(/full_(\w+)\.json/.exec(String(u))![1])));
  }) as typeof fetch;
  return { f, urls, o };
};

test("the whole day comes back in order, ground fixes without an altitude", async () => {
  const s = fake(), d = createDayTraces({ fetchImpl: s.f, headers: {} }), a = await d.get("ab8c8e");
  assert.equal(a.status, "ok");
  assert.deepEqual(a.rows.map((r) => [r[0], r[3], r[4]]), [[1_000_000, null, 1], [1_000_060, 1524, 0], [1_000_120, 2743, 0]]);
  assert.match(s.urls[0], /\/traces\/8e\/trace_full_ab8c8e\.json$/);
});
test("one request serves everybody who looks at the same plane", async () => {
  let t = 0; const s = fake(), d = createDayTraces({ fetchImpl: s.f, headers: {}, now: () => t });
  await Promise.all([d.get("ab8c8e"), d.get("ab8c8e")]); await d.get("ab8c8e");
  assert.equal(s.urls.length, 1);
  t = DAY_TRACE_TTL_MS + 1; await d.get("ab8c8e");
  assert.equal(s.urls.length, 2);
});
test("no more than the limit a minute, and a full cache drops the oldest", async () => {
  let t = 0; const s = fake(), d = createDayTraces({ fetchImpl: s.f, headers: {}, now: () => t });
  const hex = (i: number) => i.toString(16).padStart(6, "0");
  for (let i = 0; i < DAY_TRACE_MAX_PER_MIN; i++) assert.equal((await d.get(hex(i))).status, "ok");
  assert.deepEqual((await d.get(hex(99))).status, "busy");
  assert.equal(s.urls.length, DAY_TRACE_MAX_PER_MIN);
  t = 60_001; for (let i = 100; i < 110; i++) await d.get(hex(i));
  assert.equal(d.size(), DAY_TRACE_CACHE);
});
test("a failed refresh keeps the day that is already held; a first failure is an empty answer", async () => {
  let t = 0; const s = fake(), d = createDayTraces({ fetchImpl: s.f, headers: {}, now: () => t });
  await d.get("ab8c8e"); s.o.fail = true; t = DAY_TRACE_TTL_MS + 1;
  assert.equal((await d.get("ab8c8e")).rows.length, 3);
  assert.deepEqual(await d.get("ab8c8f"), { status: "empty", at: t, rows: [] });
});
test("a long day is thinned evenly, with its first and last fix kept", () => {
  const fixes = parseTrace({ icao: "ab8c8e", timestamp: 0, trace: Array.from({ length: 1000 }, (_, i) => [i, 35, -80, 30000, 400, 90]) });
  const rows = dayTraceRows(fixes, 100);
  assert.ok(rows.length <= 101); assert.equal(rows[0][0], 0); assert.equal(rows[rows.length - 1][0], 999);
});
