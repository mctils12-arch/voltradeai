// The small timed questions behind the feed rows. No network: every answer is made up here.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { CHECKS, RADAR_CAPS_URL, _resetFeedChecks, checkedFact, loadStore, newestInBucket, nextCheck, noteFromPage, readStart, runCheck } from "./feedChecks";
import { CameraService, type CameraAdapter } from "./cameras";
import { FEEDS, liveFeedRows, setFeedCheckStore } from "./liveFeeds";

const NOW = Date.parse("2026-12-30T02:05:00Z"), MIN = 60_000, H = 60 * MIN;
const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "feeds-")), "feed_checks.json");
beforeEach(() => { _resetFeedChecks(); fs.rmSync(file, { force: true }); });
type Asked = { url: string; method: string };
const web = (answer: (url: string, method: string) => Response): { f: typeof fetch; asked: Asked[] } => {
  const asked: Asked[] = [];
  return { asked, f: (async (u: string, i?: RequestInit) => { const m = i?.method ?? "GET"; asked.push({ url: String(u), method: m }); return answer(String(u), m); }) as unknown as typeof fetch };
};
const list = (...times: string[]): Response => new Response(`<ListBucketResult>${times.map((t) => `<Contents><Key>k</Key><LastModified>${t}</LastModified></Contents>`).join("")}</ListBucketResult>`);

test("a NASA picture: one HEAD, its date from the header; no header is a failure, not a fresh answer", async () => {
  const { f, asked } = web(() => new Response(null, { headers: { "layer-time-actual": "2026-12-28T00:00:00Z" } }));
  const got = await runCheck("floods", f, NOW, file);
  assert.deepEqual([got.okMs, got.dataMs, got.error], [NOW, Date.parse("2026-12-28"), null]);
  assert.deepEqual(asked, [{ url: "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_Combined_Flood_3-Day/default/default/GoogleMapsCompatible_Level9/0/0/0.png", method: "HEAD" }]);
  const bad = await runCheck("floods", web(() => new Response(null)).f, NOW + H, file);
  assert.deepEqual([bad.okMs, bad.triedMs], [NOW, NOW + H], "the last good answer stays, and its age shows");
  assert.match(bad.error!, /did not say how new/);
});

test("the radar: reads the start of NOAA's list and stops at the time it needs", async () => {
  let sent = 0;
  const body = new ReadableStream<Uint8Array>({ pull(c) { sent++; c.enqueue(new TextEncoder().encode(sent === 3 ? '<Dimension name="time" units="ISO8601" default="2026-12-30T01:58:00.000Z">' : " ".repeat(4000))); if (sent > 500) c.close(); } });
  const { f, asked } = web(() => new Response(body));
  assert.equal((await runCheck("weather", f, NOW, file)).dataMs, Date.parse("2026-12-30T01:58:00Z"));
  assert.equal(asked[0].url, RADAR_CAPS_URL);
  assert.ok(sent < 10, `${sent} pieces read of 500`);
  assert.equal((await readStart(new Response("x".repeat(9000)), 1000)).length >= 1000, true);
});

test("a NOAA bucket: skips to the last names, falls back to the hours before, and says null when there is nothing", async () => {
  const { f, asked } = web((u) => (u.includes("start-after") || u.includes("%2F02%2F") ? list() : list("2026-12-30T01:51:02.000Z", "2026-12-30T01:50:27.000Z")));
  assert.equal(await newestInBucket(f, "noaa-goes19", ["GLM/02/", "GLM/02/", "GLM/01/"], "GLM/02/x"), Date.parse("2026-12-30T01:51:02Z"));
  assert.equal(asked.length, 3);
  assert.equal(await newestInBucket(web(() => list()).f, "b", ["a/"]), null);
});

test("lightning in the first minutes of a day skips nothing it needs (the hour and the day both roll over)", async () => {
  const { f, asked } = web(() => list("2026-12-30T00:03:00Z"));
  const got = await runCheck("lightning", f, Date.parse("2026-12-30T00:03:20Z"), file);
  const q = new URL(asked[0].url).searchParams;
  assert.equal(q.get("prefix"), "GLM-L2-LCFA/2026/364/00/");
  assert.equal(q.get("start-after"), "GLM-L2-LCFA/2026/364/00/OR_GLM-L2-LCFA_G19_s20263632353");
  assert.ok("GLM-L2-LCFA/2026/364/00/OR_GLM-L2-LCFA_G19_s20263640000000" > q.get("start-after")!, "the day's first file is still listed");
  assert.deepEqual(got.parts!.map((p) => p.name), ["GOES-East", "GOES-West"]);
});

test("the 3D clouds: one quiet source is that source's trouble; all of them quiet is a failed check", async () => {
  const some = await runCheck("clouds_3d", web((u) => (u.includes("mrms") ? new Response("no", { status: 503 }) : list("2026-12-30T01:55:00Z"))).f, NOW, file);
  assert.equal(some.error, null);
  assert.deepEqual(some.parts!.filter((p) => p.dataMs == null).map((p) => p.name), ["US radar"]);
  const none = await runCheck("clouds_3d", web(() => new Response("no", { status: 503 })).f, NOW + H, file);
  assert.match(none.error!, /HTTP 503 from noaa-/);
  assert.equal(none.okMs, NOW);
});

test("the weather key never reaches a row, a log line or the saved file", async () => {
  const was = process.env.OPENWEATHERMAP_KEY, said: string[] = [], log = console.error;
  process.env.OPENWEATHERMAP_KEY = "s3cretkey";
  console.error = (...a: unknown[]) => { said.push(a.join(" ")); };
  try {
    const bad = await runCheck("weather_temp", web(() => new Response("", { status: 401 })).f, NOW, file);
    assert.equal(bad.error, "HTTP 401 from OpenWeatherMap");
    delete process.env.OPENWEATHERMAP_KEY;
    assert.match((await runCheck("weather_wind", web(() => new Response("")).f, NOW, file)).error!, /no OpenWeatherMap key/);
  } finally { console.error = log; if (was === undefined) delete process.env.OPENWEATHERMAP_KEY; else process.env.OPENWEATHERMAP_KEY = was; }
  assert.ok(!`${said.join("\n")}${fs.readFileSync(file, "utf8")}`.includes("s3cretkey"));
});

test("answers outlive a restart, and a damaged file starts over instead of breaking the start", async () => {
  await runCheck("floods", web(() => new Response(null, { headers: { "layer-time-actual": "2026-12-28" } })).f, NOW, file);
  _resetFeedChecks();
  assert.equal(checkedFact("floods")?.okMs, null);
  loadStore(file);
  assert.equal(checkedFact("floods")?.okMs, NOW);
  fs.writeFileSync(file, "{half");
  loadStore(file);
  assert.equal(checkedFact("floods")?.okMs, null);
});

test("one question at a time, the most overdue first; a failed one waits a quarter of its interval, not a tight loop", async () => {
  const ok = web(() => new Response(null, { headers: { "layer-time-actual": "2026-12-28", "content-type": "image/png" } })).f;
  const seen = new Set<string>();
  for (let i = 0; i < CHECKS.size; i++) { const id = nextCheck(NOW)!; assert.ok(id && !seen.has(id)); seen.add(id); await runCheck(id, ok, NOW, file); }
  assert.equal(nextCheck(NOW), null, "each asked once");
  await runCheck("weather", web(() => new Response("", { status: 500 })).f, NOW, file);
  assert.equal(nextCheck(NOW + 4 * MIN), null);
  const perDay = [...CHECKS.values()].reduce((n, c) => n + 86_400_000 / c.everyMs, 0);
  assert.ok(perDay < 500, `${perDay} questions a day`);
});

test("what a page says it got: a date and a number only, checked, and at most every five minutes", () => {
  const say = (b: unknown, at = NOW) => noteFromPage(b, at, file).status;
  assert.equal(say({ id: "weather", ok: true, newest: "2026-12-29T00:00:00Z" }), 400, "the server asks NOAA itself");
  assert.equal(say({ id: "space_junk", ok: "yes" }), 400);
  assert.equal(say({ id: "space_junk", ok: true, newest: "2031-01-01T00:00:00Z" }), 400, "no dates from the future");
  assert.equal(say({ id: "space_junk", ok: true, newest: "<b>hi</b>" }), 400);
  assert.equal(say(null), 400);
  assert.deepEqual(checkedFact("space_junk"), { okMs: null }, "nothing refused is kept");
  assert.equal(say({ id: "space_junk", ok: true, newest: "2026-12-29T00:00:00Z" }), 204);
  assert.equal(say({ id: "space_junk", ok: false, http: 403, error: "<script>" }, NOW + MIN), 204);
  assert.equal(checkedFact("space_junk")?.error, null, "too soon after the last word: not taken");
  assert.equal(say({ id: "space_junk", ok: false, http: 403, error: "<script>" }, NOW + 6 * MIN), 204);
  const f = checkedFact("space_junk")!;
  assert.deepEqual([f.okMs, f.dataMs, f.error], [NOW, Date.parse("2026-12-29"), "HTTP 403"], "the words a visitor sends are never kept");
});

test("a camera source: its list and one recent picture; a list without pictures, or none, is a failure", async () => {
  const cam = (n: number) => ({ id: `t:${n}`, source: "t", source_id: String(n), name: "c", src_lat: 1, src_lon: 1, in_service: true, still_url: `https://cams.test/${n}.jpg` });
  const make = (cams: unknown[], still: (u: string) => Response) => {
    const w = web(still);
    return { w, svc: new CameraService([{ id: "t", catalogTtlMs: H, minStillIntervalMs: 1, stillRatePerSec: 1, stillBurst: 1, fetchCatalog: async () => cams } as unknown as CameraAdapter], { fetchImpl: w.f, now: () => NOW, log: () => {} }) };
  };
  const jpg = (lm?: string): Response => new Response("x", { headers: { "content-type": "image/jpeg", ...(lm ? { "last-modified": lm } : {}) } });
  const twenty = Array.from({ length: 20 }, (_, i) => cam(i));
  const good = make(twenty, () => jpg("Wed, 30 Dec 2026 02:00:00 GMT"));
  assert.deepEqual(await good.svc.probe("t"), { newestStillMs: Date.parse("2026-12-30T02:00:00Z") });
  assert.equal(good.w.asked.length, 1, "one recent picture is enough");
  assert.equal((await good.svc.catalog(["t"])).cameras.length, 20);
  const undated = make(twenty, () => jpg());
  assert.deepEqual(await undated.svc.probe("t"), { newestStillMs: null });
  assert.equal(undated.w.asked.length, 2);
  const old = make(twenty, () => jpg("Tue, 01 Dec 2026 00:00:00 GMT"));
  assert.equal((await old.svc.probe("t")).newestStillMs, Date.parse("2026-12-01"));
  assert.equal(old.w.asked.length, 8, "several looked at before the source is called old");
  await assert.rejects(make(twenty, () => new Response("", { status: 404 })).svc.probe("t"), /none of its pictures/);
  await assert.rejects(make([], () => jpg()).svc.probe("t"), /no working camera/);
});

test("a server that has just started says its checks are still to come, not that the data is gone", () => {
  setFeedCheckStore(checkedFact);
  const early = liveFeedRows(NOW + 10 * MIN, NOW).filter((r) => CHECKS.has(r.id.slice(5)));
  assert.ok(early.length > 15);
  assert.deepEqual([...new Set(early.map((r) => r.status))], ["idle"]);
  assert.match(early[0].note!, /first answer still to come/);
  const late = liveFeedRows(NOW + 2 * H, NOW).filter((r) => CHECKS.has(r.id.slice(5)));
  assert.deepEqual([...new Set(late.map((r) => r.status))], ["dead"], "after an hour without one it is a warning");
  // the first round is over well inside that hour: one every 20 s after 3 minutes
  assert.ok(3 + (Object.keys(FEEDS).length * 20) / 60 < 30);
});
