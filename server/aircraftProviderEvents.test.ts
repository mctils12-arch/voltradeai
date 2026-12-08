// PROVIDER EVENTS (server/providers/aircraft/providerEvents.ts, 2026-12-06).
//
// On 2026-12-04, 16:30-18:00Z, the viewport route answered 502 to one browser
// 972 times and nothing recorded it. These tests hold that a provider's
// backoff, the spent daily quota and the viewport feed going unavailable each
// write ONE audit line when they start and ONE when they end (never one per
// request), and that /api/health shows each provider's backoff state now.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  PROVIDER_AUDIT_TYPE, noteBackoff, noteRecovered, noteViewportOutage, noteViewportServed, providerBackoffStates,
  resetProviderEvents, setProviderAuditWriter, viewportOutageState,
} from "./providers/aircraft/providerEvents";
import { UpstreamGovernor } from "./adsbGovernor";
import { aircraftProvidersHealth } from "./providers/aircraft/health";
import { AIRCRAFT_PROVIDERS } from "./providers/aircraft/index";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const T0 = Date.UTC(2026, 11, 4, 16, 30, 0);

/** capture the audit lines; console output of the module is silenced for the test */
function capture(): { lines: { type: string; message: string }[]; done: () => void } {
  const lines: { type: string; message: string }[] = [];
  resetProviderEvents();
  setProviderAuditWriter((type, message) => { lines.push({ type, message }); });
  const orig = console.error;
  console.error = () => {};
  return { lines, done: () => { console.error = orig; setProviderAuditWriter(null); resetProviderEvents(); } };
}

test("a provider's backoff writes ONE line when it starts and ONE when it ends, however many requests fail in between", () => {
  const c = capture();
  try {
    // adsb.fi starts failing on the viewport path: 50 failed requests over 15 minutes
    for (let i = 0; i < 50; i++) noteBackoff("adsbfi", "viewport", T0 + i * 18_000 + 30_000, "adsbfi 429", T0 + i * 18_000);
    assert.equal(c.lines.length, 1, "one line for the whole run of failures");
    assert.deepEqual(c.lines[0], { type: PROVIDER_AUDIT_TYPE, message: "adsbfi entered backoff on the viewport path: adsbfi 429; not asked for 30 s" });
    const st = providerBackoffStates().find((s) => s.provider === "adsbfi" && s.path === "viewport")!;
    assert.equal(st.in_backoff, true);
    assert.equal(st.failures, 50);
    assert.equal(st.since, T0);
    assert.equal(st.until, T0 + 49 * 18_000 + 30_000);
    // it answers again
    noteRecovered("adsbfi", "viewport", T0 + 900_000);
    assert.equal(c.lines.length, 2);
    assert.equal(c.lines[1].message, "adsbfi left backoff on the viewport path after 900 s and 50 failed request(s)");
    // every later success is silent
    for (let i = 0; i < 100; i++) noteRecovered("adsbfi", "viewport", T0 + 901_000 + i);
    assert.equal(c.lines.length, 2);
    assert.equal(providerBackoffStates().find((s) => s.provider === "adsbfi")!.in_backoff, false);
    // the next failure is a new backoff: a new line, and the count of entries says two
    noteBackoff("adsbfi", "viewport", T0 + 2_000_000, "adsbfi 503", T0 + 1_970_000);
    assert.equal(c.lines.length, 3);
    assert.equal(providerBackoffStates().find((s) => s.provider === "adsbfi")!.entered_total, 2);
  } finally { c.done(); }
});

test("each (provider, path) has its own state; a success on one path does not end another's backoff", () => {
  const c = capture();
  try {
    noteBackoff("airplaneslive", "viewport", T0 + 1_800_000, "airplaneslive 403", T0);
    noteBackoff("airplaneslive", "sweep-failover", T0 + 1_800_000, "403", T0);
    noteBackoff("adsbfi", "tracked-backup", T0 + 30_000, "adsb.fi 429", T0);
    assert.equal(c.lines.length, 3);
    noteRecovered("adsbfi", "viewport", T0 + 5_000); // never backed off there: silent
    noteRecovered("adsbfi", "tracked-backup", T0 + 40_000);
    assert.equal(c.lines.length, 4);
    assert.match(c.lines[3].message, /^adsbfi left backoff on the tracked-backup path after 40 s and 1 failed request/);
    const live = providerBackoffStates().filter((s) => s.in_backoff).map((s) => `${s.provider}/${s.path}`).sort();
    assert.deepEqual(live, ["airplaneslive/sweep-failover", "airplaneslive/viewport"]);
  } finally { c.done(); }
});

test("2026-12-04 replayed: 972 requests with no live answer write ONE line at the start and ONE when the feed is back, with the count", () => {
  const c = capture();
  try {
    const detail = "adsblol held by its daily quota | airplaneslive in backoff | adsbfi in backoff";
    for (let i = 0; i < 972; i++) noteViewportOutage(detail, "502", T0 + i * 5_556); // 90 minutes
    assert.equal(c.lines.length, 1, "972 refused requests, one line");
    assert.equal(c.lines[0].message, `viewport aircraft feed unavailable (answering with 502): ${detail}`);
    const mid = viewportOutageState(T0 + 3_600_000);
    assert.equal(mid.active, true);
    assert.equal(mid.requests_without_live_answer, 972);
    assert.equal(mid.for_s, 3600);
    assert.equal(mid.last_detail, detail);
    noteViewportServed(T0 + 5_400_000);
    assert.equal(c.lines.length, 2);
    assert.equal(c.lines[1].message, "viewport aircraft feed answering again after 5400 s; 972 request(s) got no live answer meanwhile");
    for (let i = 0; i < 50; i++) noteViewportServed(T0 + 5_400_000 + i * 1000);
    assert.equal(c.lines.length, 2, "an ordinary live answer writes nothing");
    assert.equal(viewportOutageState(T0 + 6_000_000).active, false);
    assert.equal(viewportOutageState(T0 + 6_000_000).outages_total, 1);
  } finally { c.done(); }
});

test("an audit writer that throws never breaks the caller, and with no writer the state is still kept", () => {
  resetProviderEvents();
  const orig = console.error;
  const said: string[] = [];
  console.error = (...a: unknown[]) => { said.push(a.map(String).join(" ")); };
  try {
    setProviderAuditWriter(() => { throw new Error("database is locked"); });
    assert.doesNotThrow(() => noteBackoff("adsbfi", "viewport", T0 + 30_000, "x", T0));
    assert.ok(said.some((l) => l.includes("audit write failed: database is locked")), "the failed write is said, not swallowed");
    setProviderAuditWriter(null);
    assert.doesNotThrow(() => noteRecovered("adsbfi", "viewport", T0 + 40_000));
    assert.equal(providerBackoffStates()[0].in_backoff, false);
  } finally { console.error = orig; setProviderAuditWriter(null); resetProviderEvents(); }
});

test("adsb.lol's governor: a run of failures is one backoff event stream; the tracker turns it into one line in, one line out; the quota's own 429 is not a backoff", () => {
  const c = capture();
  try {
    const g = new UpstreamGovernor({
      bgRps: 0.4, ceilingRps: 1,
      events: {
        backoff: (untilMs, error, now) => noteBackoff("adsblol", "governor", untilMs, error, now),
        recovered: (now) => noteRecovered("adsblol", "governor", now),
      },
    });
    for (let i = 0; i < 20; i++) g.noteResult("fg", 503, T0 + i * 1_000);
    g.noteResult("bg", 0, T0 + 21_000);
    assert.equal(c.lines.length, 1);
    assert.match(c.lines[0].message, /^adsblol entered backoff on the governor path: 503; not asked for 30 s$/);
    g.noteResult("fg", 200, T0 + 60_000);
    assert.equal(c.lines.length, 2);
    assert.match(c.lines[1].message, /^adsblol left backoff on the governor path after 60 s and 21 failed request\(s\)$/);
    g.noteResult("bg", 200, T0 + 61_000);
    g.noteResult("fg", 200, T0 + 62_000);
    assert.equal(c.lines.length, 2);
    // the daily quota's 429 is the quota's (its own single log line), not an outage
    const said: string[] = [];
    const q = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1, log: (m) => said.push(m), events: { backoff: () => { throw new Error("must not be called"); }, recovered: () => {} } });
    const h: Record<string, string> = { "x-ratelimit-limit": "500", "x-ratelimit-remaining": "0", "x-ratelimit-reset": "600", "x-envoy-ratelimited": "true" };
    for (let i = 0; i < 30; i++) { q.noteQuota({ get: (n: string) => h[n] ?? null }, T0 + i, 429); q.noteResult("fg", 429, T0 + i); }
    assert.equal(said.length, 1, "the spent quota is said once, not once per request");
    assert.match(said[0], /adsb\.lol daily quota spent \(limit 500\/day\)/);
    // a governor with no events wired (every test's, and any other caller's) behaves as before
    const plain = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
    assert.doesNotThrow(() => { plain.noteResult("bg", 503, T0); plain.noteResult("bg", 200, T0 + 40_000); });
  } finally { c.done(); }
});

test("the process singleton writes the spent quota and its backoff changes to the audit log", () => {
  const src = fs.readFileSync(path.join(HERE, "adsbGovernor.ts"), "utf8");
  const single = src.slice(src.indexOf("export const adsbLolGovernor: UpstreamGovernor = governorFromEnv("));
  assert.match(single, /console\.error\(msg\); providerAuditWrite\(msg\.replace/, "quota spent: console as before, plus the audit log");
  assert.ok(single.includes('backoff: (untilMs, error, now) => noteBackoff(ADSB_LOL.key, "governor", untilMs, error, now),'));
  assert.ok(single.includes('recovered: (now) => noteRecovered(ADSB_LOL.key, "governor", now),'));
  // the one place the quota line is produced still guards it with "was it already spent?"
  assert.match(src, /if \(!was\) \{\s*this\.quotaExhaustedTotal\+\+;\s*this\.log\?\.\(/);
});

test("every path reports its backoff changes, and the audit writer is wired where the server starts", () => {
  const src = (f: string) => fs.readFileSync(path.join(HERE, f), "utf8");
  const routes = src("routes.ts");
  const route = src("aircraftViewportRoute.ts");
  assert.ok(routes.includes("setProviderAuditWriter((type, message) => {"), "the audit log receives the lines");
  assert.ok(route.includes('backoffBump: (p, error) => { backoffBump(p); noteBackoff(p, "viewport", backoffUntil(p), error ?? null); },'));
  assert.ok(route.includes('backoffClear: (p) => { noteRecovered(p, "viewport"); backoffClear(p); },'));
  // routes.ts's helpers are shared with the trains and AIS feeds: they must not label those as aircraft providers
  assert.doesNotMatch(routes, /noteBackoff|noteRecovered/);
  assert.ok(routes.includes('backoffBump("digitraffic")') && routes.includes('backoffBump("entur")'), "other feeds still use the plain helpers");
  assert.ok(route.includes('noteViewportOutage(String(e?.message || e), "502");'));
  assert.ok(route.includes('if (answer.refreshError) noteViewportOutage(answer.refreshError, "held rows");'), "a cold view answered from the snapshot through a failed refresh is an outage too");
  assert.ok(route.includes('.catch((e) => noteViewportOutage(String(e?.message || e), "cached rows"));'), "a warm view whose refresh fails is an outage too");
  assert.equal(src("sweepFailover.ts").split('noteBackoff(s.p.key, "sweep-failover"').length - 1, 2, "both failure branches");
  assert.ok(src("sweepFailover.ts").includes('noteRecovered(s.p.key, "sweep-failover", at);'));
  assert.ok(src("trackedBackup.ts").includes('noteBackoff(TRACKED_BACKUP_PROVIDER, "tracked-backup", backoffUntil, error, now());'));
  assert.ok(src("trackedBackup.ts").includes('noteRecovered(TRACKED_BACKUP_PROVIDER, "tracked-backup", now());'));
  // the viewport chain passes the failure's own words to the backoff
  assert.ok(src("aircraftTiling.ts").includes("backoffBump(p.key, String(e?.message || e));"));
  // the module imports nothing, so every one of those files can load it
  assert.doesNotMatch(src("providers/aircraft/providerEvents.ts"), /^import /m);
});

test("health: each provider's backoff state now, per path, and a warning while the viewport feed has no live answer", () => {
  const c = capture();
  try {
    noteBackoff("airplaneslive", "viewport", T0 + 1_800_000, "airplaneslive 403", T0);
    noteBackoff("adsbfi", "viewport", T0 + 30_000, "adsbfi 429", T0 + 1_000);
    noteBackoff("adsbfi", "viewport", T0 + 62_000, "adsbfi 429", T0 + 2_000);
    noteViewportOutage("adsblol held by its daily quota | airplaneslive in backoff | adsbfi in backoff", "502", T0 + 2_000);
    const g = new UpstreamGovernor({ bgRps: 0.4, ceilingRps: 1 });
    const h: Record<string, string> = { "x-ratelimit-limit": "500", "x-ratelimit-remaining": "239", "x-ratelimit-reset": "3600" };
    g.noteQuota({ get: (n: string) => h[n] ?? null }, T0, 200);
    const out = aircraftProvidersHealth(T0 + 120_000, {} as NodeJS.ProcessEnv, { adsblol: g }, AIRCRAFT_PROVIDERS, null);
    // quota used vs ceiling for the enabled provider, as before
    assert.equal(out.providers.adsblol.per_day.used, 261);
    assert.equal(out.providers.adsblol.per_day.ceiling, 500);
    // backoff, per provider and path
    assert.deepEqual(Object.keys(out.backoff).sort(), ["adsbfi", "airplaneslive"]);
    assert.deepEqual(out.backoff.adsbfi, [{
      path: "viewport", in_backoff: true, until: T0 + 62_000, failures: 2, since: T0 + 1_000, last_error: "adsbfi 429", entered_total: 1,
    }]);
    assert.equal(out.backoff.airplaneslive[0].last_error, "airplaneslive 403");
    // the outage is in the block and raises its (non-gating) status
    assert.equal(out.viewport_feed.active, true);
    assert.equal(out.viewport_feed.for_s, 118);
    assert.equal(out.status, "warning");
    assert.match(out.detail!, /the viewport aircraft feed has had no live answer for 118 s: adsblol held by its daily quota/);
    assert.equal(out.gates_top_level_status, false);
    noteViewportServed(T0 + 130_000);
    const after = aircraftProvidersHealth(T0 + 131_000, {} as NodeJS.ProcessEnv, { adsblol: g }, AIRCRAFT_PROVIDERS, null);
    assert.equal(after.viewport_feed.active, false);
    assert.equal(after.status, "ok");
  } finally { c.done(); }
});
