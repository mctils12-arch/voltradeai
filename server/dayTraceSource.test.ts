import { test } from "node:test";
import assert from "node:assert/strict";
import { DAY_TRACE_LIMITED_PAUSE_MS, DAY_TRACE_REFUSED_PAUSE_MS, KEEP_BACKFILL, KEEP_OPENED, createDayTraceSource, dayTraceSource } from "./dayTraceSource";
import { TRACE_FLYING_MS, TRACE_QUIET_MS, fetchDayTrace, traceDue, traceUrl, type TrackedPlane } from "./trackedPlanes";
import { createDayTraces } from "./aircraftDayTrace";
import { ADSB_LOL_UA, UpstreamGovernor, adsbLolGovernor } from "./adsbGovernor";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const day = { icao: "ab8c8e", timestamp: 1_000_000, trace: [[0, 35.2, -80.9, "ground", 5, 180], [60, 35.3, -80.9, 5000, 220, 40]] };
const setup = (answer: () => Response, governor?: UpstreamGovernor) => {
  let t = 1_000_000; const lines: string[] = [], asked: Array<{ url: string; init?: RequestInit }> = [];
  const f = (async (u: string | URL | Request, init?: RequestInit) => { asked.push({ url: String(u), init }); return answer(); }) as typeof fetch;
  const source = createDayTraceSource({ now: () => t, log: (l) => lines.push(l), governor });
  return { f, source, lines, asked, tick: (ms: number) => { t += ms; } };
};

test("the track is asked of adsb.lol's documented API under our own name, with no Referer", async () => {
  const s = setup(() => Response.json(day));
  assert.equal((await fetchDayTrace("AB8C8E", s.f, s.source)).length, 2);
  assert.equal(s.asked[0].url, "https://api.adsb.lol/1/trace/full/ab8c8e");
  const h = s.asked[0].init?.headers as Record<string, string>;
  assert.equal(h["User-Agent"], ADSB_LOL_UA);
  assert.deepEqual(Object.keys(h).filter((k) => k !== "User-Agent" && k !== "x-api-key"), []); // the key only when one is set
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
  assert.equal(traceDue(tp({ last_seen: 150 }), 100, 100 + TRACE_FLYING_MS), true);
  assert.equal(traceDue(tp({ last_heard: 150 }), 100, 100 + TRACE_FLYING_MS), true);
  assert.equal(traceDue(tp({ last_seen: 150 }), 100, 99 + TRACE_FLYING_MS), false); // the answer is the whole day: once an hour does
  assert.equal(traceDue(tp({ last_seen: 50 }), 100, 100 + TRACE_QUIET_MS), true);
});

test("no server file asks for the provider's live map or its files", () => {
  // agents.txt keeps programs off the live map: only the API, the route files it publishes and its daily archive are read
  const bad: string[] = [], here = path.dirname(fileURLToPath(import.meta.url));
  for (const f of fs.readdirSync(here, { recursive: true }) as string[]) {
    if (!/\.ts$/.test(f) || /\.test\.ts$/.test(f)) continue;
    const code = fs.readFileSync(path.join(here, f), "utf8").split("\n").filter((l) => !/^\s*(\/\/|\*|\/\*)/.test(l)).join("\n");
    if (/https?:\/\/(globe\.|www\.)?adsb\.lol\/(data|globe_history|re-api)\b/.test(code)) bad.push(f);
  }
  assert.deepEqual(bad, []);
});

test("an answer packed without saying so in its header is still read", async () => {
  const s = setup(() => new Response(new Uint8Array(gzipSync(JSON.stringify(day)))));
  assert.equal((await fetchDayTrace("ab8c8e", s.f, s.source)).length, 2);
});

const governed = (left: number, resetSec: number, limit = 500) => {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
  const h = (n: number) => new Headers({ "x-ratelimit-limit": `${limit}, ${limit};w=86400`, "x-ratelimit-remaining": String(n), "x-ratelimit-reset": String(resetSec) });
  g.noteQuota(h(left), 1_000_000, 200);
  return { g, h };
};

test("a track is not asked for once what is left of the day belongs to the watched planes", async () => {
  // half the day to go at 500 a day: an opened plane leaves 162.5 alone, the backfill 212.5
  const { g, h } = governed(200, 43_200), s = setup(() => new Response(JSON.stringify(day), { headers: h(163) }), g);
  assert.equal((await s.source.get(traceUrl("ab8c8e"), s.f, KEEP_BACKFILL)).state, "held");
  assert.equal(s.asked.length, 0);
  assert.equal((await s.source.get(traceUrl("ab8c8e"), s.f, KEEP_OPENED)).state, "ok");
  assert.equal(g.quotaStats(1_000_000).remaining, 163); // the answer's own count is kept
  assert.equal((await s.source.get(traceUrl("ab8c8f"), s.f)).state, "held");
  assert.deepEqual([s.asked.length, s.source.status().held, s.source.status().state], [1, 2, "ok"]);
});

test("a spent day is waited out to its reset by everybody who shares the quota", async () => {
  const { g, h } = governed(400, 43_200);
  const spent = h(0); spent.set("x-envoy-ratelimited", "true");
  const s = setup(() => new Response("", { status: 429, headers: spent }), g);
  assert.equal((await s.source.get(traceUrl("ab8c8e"), s.f)).state, "refused");
  assert.equal(g.laneAllowed("tracked", 1_000_001), false);
  assert.equal(s.source.status().paused_until, 1_000_000 + 43_200_000);
});

test("before adsb.lol has stated its limit a track may be asked for, and every request is accounted", async () => {
  const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 }), s = setup(() => new Response("", { status: 404 }), g);
  assert.equal((await s.source.get(traceUrl("ab8c8e"), s.f)).state, "none");
  assert.equal(g.stats(1_000_000).totals.fg, 1);
});

test("the server's own gate is on the shared adsb.lol accounting", async () => {
  const before = adsbLolGovernor.stats(Date.now()).totals.fg;
  await dayTraceSource.get(traceUrl("ab8c8e"), (async () => new Response("", { status: 404 })) as typeof fetch);
  assert.equal(adsbLolGovernor.stats(Date.now()).totals.fg, before + 1);
});
