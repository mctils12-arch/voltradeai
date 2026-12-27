// Source-text pins: the map's live-points poll (aircraft, ships) follows
// lib/pollBackoff.ts. The rule itself is tested in lib/pollBackoff.test.ts and
// the running page in the harness (`--page pollbackoff`); this file pins the
// wiring, so the loop cannot quietly go back to "re-arm at the same interval
// after an error" (production 2026-12-04: ~8,800 requests to a 502).
// Run: npx tsx --test client/src/pages/datamap.pollBackoff.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";

const here = path.dirname(new URL(import.meta.url).pathname);
const datamap = readFileSync(path.resolve(here, "./datamap.tsx"), "utf8");

// the live-points wiring, from its declaration to the next effect
const start = datamap.indexOf("const wireLivePoints = useCallback((opts: {");
const end = datamap.indexOf("}, [setStatus]);", start);
const wire = datamap.slice(start, end);
const flat = wire.replace(/\s+/g, " ");

test("the wiring block is found", () => {
  assert.ok(start > 0 && end > start && wire.length > 5_000);
});

test("every ask goes through one gate, and reports how it ended", () => {
  assert.match(flat, /const backoff = createPollBackoff\(\);/);
  assert.match(flat, /const load = async \(newView = false\): Promise<PollOutcome> => \{/);
  // hidden tab, a gesture in progress, a running wait: nothing is asked
  assert.match(flat, /if \(document\.hidden\) return SKIPPED;/);
  // …except a camera move to an uncovered view, which asks under its own rule (once per 5 s, never inside a Retry-After)
  const GATE = "if (!(newView ? mayAskForNewView(backoff, Date.now()) : mayPollNow(backoff, Date.now()))) return SKIPPED;";
  assert.ok(flat.includes(GATE), "the one gate");
  const gate = wire.indexOf(GATE);
  assert.ok(gate > 0 && gate < wire.indexOf("await fetch(`/api/data/${id}?${q}`"), "the gate stands before the viewport fetch");
  assert.ok(gate < wire.indexOf("airFeed.fetchGlobal("), "and before the worldwide fetch");
  // a failure is returned, never swallowed into a bare status write
  assert.match(flat, /return \{ kind: "failed", retryAfterMs: err instanceof PollHttpError \? err\.retryAfterMs : null \};/);
  assert.doesNotMatch(wire, /feed error — backing off, retrying/, "the line that claimed a backoff that did not exist is gone");
});

test("a non-OK answer carries the server's Retry-After (header or body) on the error", () => {
  assert.match(flat, /if \(!r\.ok\) \{ .*?throw new PollHttpError\(r\.status, retryAfterMs\(r\.headers\.get\("retry-after"\), body, Date\.now\(\)\)\); \}/);
});

test("the next ask is armed from the rule, in one place, and nothing re-arms at a fixed interval", () => {
  assert.doesNotMatch(wire, /schedulePoll/, "the fixed-interval scheduler is gone");
  assert.match(flat, /const wait = nextPollDelayMs\(backoff, out, normalMs\(\), Date\.now\(\)\);/);
  // exactly one setTimeout arms the poll
  assert.equal((wire.match(/pollTimer = window\.setTimeout\(/g) || []).length, 1);
  assert.match(flat, /const arm = \(ms: number\) => \{ window\.clearTimeout\(pollTimer\); parked = false; pollTimer = window\.setTimeout\(\(\) => \{ void cycle\(true\); \}, ms\); \};/);
  // the first load, the camera-settle reload and the resume all go through cycle()
  assert.match(flat, /arm\(wait\); \}; void cycle\(true\);/, "the first load");
  // 2026-12-16: the settle guard was `needsRefetch(lastFetch, next)` (the last GOOD answer only). It is now the
  // stricter isNewQuestion (also not covered by the last FAILED ask): through an outage the old guard let a
  // moving camera ask on every settle. Same promise as before: the settle reload goes through cycle().
  assert.match(flat, /if \(!isNewQuestion\(lastFetch, lastFailedAsk, next\)\) return; \} catch \{\} void cycle\(false\);/);
  assert.doesNotMatch(flat, /if \(!needsRefetch\(lastFetch, next\)\) return; \} catch \{\} void cycle\(false\);/);
  // (2026-12-08) the resume reaches this poller through the ONE moving-layer
  // resume path (render/motionResume.ts registerMover), which replaced its own
  // onTabResume listener; it still goes through cycle(true), behind the gate
  assert.match(flat, /onResume: \(ev\) => \{ if \(stop \|\| document\.hidden\) return; .*?if \(ev\.poll\) \{ followUp\.begin\(\); void cycle\(true\); \} else if \(parked\) void cycle\(true\);/);
  // load() has exactly one caller, cycle(): no one asks around the schedule
  const calls = wire.split("\n").filter((l) => !/^\s*(\/\/|\*|\/\*)/.test(l) && /(^|[^.\w])load\(/.test(l.replace(/\/\/.*$/, "")));
  assert.deepEqual(calls.map((l) => l.trim()), ["const out = await load(!own);"]);
  // only the camera-settle reload is a new view: the timer, the first load and the resume own the schedule
  assert.equal((flat.match(/cycle\(false\)/g) || []).length, 1);
  // the card's re-arm takes the current cadence but never cuts a running wait short
  assert.match(flat, /opts\.rearmRef\.current = \(\) => \{ if \(stop \|\| parked\) return; .*?arm\(nextPollDelayMs\(backoff, SKIPPED, normalMs\(\), Date\.now\(\)\)\); \};/);
});

test("a hidden tab asks nothing and schedules nothing; the resume starts it again", () => {
  assert.match(flat, /if \(document\.hidden\) \{ window\.clearTimeout\(pollTimer\); parked = true; return; \}/);
});

test("a partial answer is drawn, is not allowed to advance the delta cursor, and keeps its coverage note", () => {
  assert.match(flat, /const outcome = outcomeOfAnswer\(d, Date\.now\(\)\);/);
  assert.match(flat, /if \(outcome\.kind === "ok"\) \{ if \(d\.time != null\) \{ sinceRef\.current\[id\] = String\(d\.time\); sinceViewRef\.current\[id\] = view; \} \} else delete sinceRef\.current\[id\];/);
  assert.match(flat, /if \(\(dd\.coverage === "partial" \|\| d\.partial === true\) && dd\.coverage_note\) note = dd\.coverage_note; else if \(d\.partial === true\) note = partialProgressNote\(d\) \?\? undefined;/);
});

test("while the feed is down the status line says how old the drawn rows are and when the next try is (Law V)", () => {
  assert.match(flat, /lastGoodAt = Date\.now\(\); lastGoodCount = shown; setStatus\(id, "active", shown, note\);/);
  assert.match(wire, /\$\{why\} — showing \$\{lastGoodCount\.toLocaleString\(\)\} \$\{unit\} as of \$\{at\(lastGoodAt\)\}; next try \$\{at\(Date\.now\(\) \+ wait\)\}/);
  // a wait the server named is said in the line (it is why a camera move shows nothing new)
  assert.match(flat, /const why = retryAfterInForce\(backoff, Date\.now\(\)\) \? "feed not answering and asked us to wait" : "feed not answering";/);
  // a failure never clears the source: no setData / removeSource in the failure branch
  const failBranch = wire.slice(wire.indexOf('if (out.kind === "failed") {'), wire.indexOf("arm(wait);"));
  assert.ok(failBranch.length > 100);
  assert.doesNotMatch(failBranch, /setData|removeSource|removeLayer/);
});

test("the delta cursor is sent only with an ask for the view it was issued for", () => {
  // found by the feeds agent 2026-12-07: the server compares `since` by time alone, so a cursor carried
  // into another view could be answered "unchanged" and leave the old view's aircraft drawn
  assert.match(flat, /const view = `lamin=\$\{b\.getSouth\(\)\.toFixed\(2\)\}&lamax=\$\{b\.getNorth\(\)\.toFixed\(2\)\}&lomin=\$\{b\.getWest\(\)\.toFixed\(2\)\}&lomax=\$\{b\.getEast\(\)\.toFixed\(2\)\}`;/);
  assert.match(flat, /const since = sinceForView\(cur \? \{ view: sinceViewRef\.current\[id\] \?\? "", since: cur \} : null, view\);/);
  assert.match(flat, /const q = `\$\{view\}\$\{since \? `&since=\$\{since\}` : ""\}\$\{fresh\}`/);
  // the cursor and its view are written together, and nowhere else is the cursor written
  assert.match(flat, /sinceRef\.current\[id\] = String\(d\.time\); sinceViewRef\.current\[id\] = view;/);
  assert.equal((wire.match(/sinceRef\.current\[id\] = /g) || []).length, 1);
  // no ask reads the bare cursor any more
  assert.doesNotMatch(wire, /const since = sinceRef\.current\[id\] \|\| "";/);
});
