import { test } from "node:test";
import assert from "node:assert/strict";
import { DAY_TRACE_LIMITED_PAUSE_MS, DAY_TRACE_REFUSED_PAUSE_MS, DAY_TRACE_UA, createDayTraceSource } from "./dayTraceSource";
import { TRACE_QUIET_MS, fetchDayTrace, traceDue, traceUrl, type TrackedPlane } from "./trackedPlanes";
import { createDayTraces } from "./aircraftDayTrace";

const day = { icao: "ab8c8e", timestamp: 1_000_000, trace: [[0, 35.2, -80.9, "ground", 5, 180], [60, 35.3, -80.9, 5000, 220, 40]] };
const setup = (answer: () => Response) => {
  let t = 1_000_000; const lines: string[] = [], asked: Array<{ url: string; init?: RequestInit }> = [];
  const f = (async (u: string | URL | Request, init?: RequestInit) => { asked.push({ url: String(u), init }); return answer(); }) as typeof fetch;
  const source = createDayTraceSource({ now: () => t, log: (l) => lines.push(l) });
  return { f, source, lines, asked, tick: (ms: number) => { t += ms; } };
};

test("the track is asked of adsb.lol under our own name, with no Referer and no key", async () => {
  const s = setup(() => Response.json(day));
  assert.equal((await fetchDayTrace("AB8C8E", s.f, s.source)).length, 2);
  assert.equal(s.asked[0].url, "https://adsb.lol/data/traces/8e/trace_full_ab8c8e.json");
  assert.deepEqual(s.asked[0].init?.headers, { "User-Agent": DAY_TRACE_UA });
  assert.equal(s.source.status().state, "ok");
});

test("a failure is recorded, logged once per change, and never read as 'no flights'", async () => {
  let status = 503; const s = setup(() => (status === 200 ? Response.json(day) : new Response("no", { status })));
  assert.deepEqual(await fetchDayTrace("ab8c8e", s.f, s.source), []);
  await fetchDayTrace("ab8c8e", s.f, s.source);
  assert.equal(s.lines.length, 1); assert.match(s.lines[0], /failed: 503/);
  assert.equal(s.source.status().failed, 2);
  status = 200; await fetchDayTrace("ab8c8e", s.f, s.source);
  assert.match(s.lines[1], /again/);
});

test("a web page in place of a track is a failure that keeps its status", async () => {
  const s = setup(() => new Response("<html>", { status: 200 }));
  assert.deepEqual(await fetchDayTrace("ab8c8e", s.f, s.source), []);
  assert.deepEqual([s.source.status().state, s.source.status().http], ["failed", 200]);
});

test("no track today (404) is ordinary: counted, not logged, no pause", async () => {
  const s = setup(() => new Response("", { status: 404 }));
  assert.equal((await s.source.get(traceUrl("ab8c8e"), s.f)).state, "none");
  assert.deepEqual([s.lines.length, s.source.status().none, s.source.status().paused_until], [0, 1, null]);
});

test("a refusal stops every request until its pause ends", async () => {
  const s = setup(() => new Response("", { status: 403 }));
  assert.equal((await s.source.get(traceUrl("ab8c8e"), s.f)).state, "refused");
  s.tick(DAY_TRACE_REFUSED_PAUSE_MS - 1);
  assert.equal((await s.source.get(traceUrl("ab8c8f"), s.f)).state, "paused");
  assert.equal(s.asked.length, 1);
  s.tick(1); await s.source.get(traceUrl("ab8c8e"), s.f);
  assert.equal(s.asked.length, 2);
});

test("a rate limit waits at least half an hour, longer when the provider says so", async () => {
  const s = setup(() => new Response("", { status: 429, headers: { "retry-after": "7200" } }));
  await s.source.get(traceUrl("ab8c8e"), s.f);
  assert.equal(s.source.status().paused_until, 1_000_000 + 7_200_000);
  const q = setup(() => new Response("", { status: 429 }));
  await q.source.get(traceUrl("ab8c8e"), q.f);
  assert.equal(q.source.status().paused_until, 1_000_000 + DAY_TRACE_LIMITED_PAUSE_MS);
});

test("an opened plane's empty day says how the provider answered", async () => {
  const s = setup(() => new Response("", { status: 403 })), d = createDayTraces({ fetchImpl: s.f, source: s.source });
  assert.equal((await d.get("ab8c8e")).status, "empty");
  assert.deepEqual([d.upstream().state, d.upstream().http], ["refused", 403]);
});

test("the backfill asks for a plane heard since its last answer, and a quiet one every few hours", () => {
  const tp = (o: Partial<TrackedPlane>): TrackedPlane => ({ reg: "N1", added_at: 0, hex: "ab8c8e", ...o });
  assert.equal(traceDue(tp({ hex: null }), undefined, 1), false);
  assert.equal(traceDue(tp({}), undefined, 1), true);
  assert.equal(traceDue(tp({ last_seen: 50 }), 100, 200), false);
  assert.equal(traceDue(tp({ last_seen: 150 }), 100, 200), true);
  assert.equal(traceDue(tp({ last_heard: 150 }), 100, 200), true);
  assert.equal(traceDue(tp({ last_seen: 50 }), 100, 100 + TRACE_QUIET_MS), true);
});
