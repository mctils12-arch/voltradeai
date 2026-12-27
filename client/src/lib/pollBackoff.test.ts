// pollBackoff: when a live feed's poll may ask again.
// Run: npx tsx --test client/src/lib/pollBackoff.test.ts
//
// The regression these pin (production, 2026-12-04): GET /api/data/aircraft
// answered 502 for hours and one session asked it every ~2 s, about 8,800
// requests, because the poll re-armed at its normal interval after an error.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  POLL_BACKOFF, PollHttpError, backoffBaseMs, createPollBackoff, mayAskForNewView, mayPollNow, nextPollDelayMs,
  outcomeOfAnswer, partialProgressNote, retryAfterInForce, retryAfterMs, sinceForView, type PollOutcome,
} from "./pollBackoff";

const MID = () => 0.5; // no jitter: the middle of the spread
const FAIL: PollOutcome = { kind: "failed", retryAfterMs: null };
const OK: PollOutcome = { kind: "ok" };

/** Drive the rule the way the map's poll does: ask, get `answer(now)`, wait what it says. */
function simulate(opts: { totalMs: number; normalMs: number; answer: (nowMs: number) => PollOutcome; rand?: () => number }) {
  const st = createPollBackoff();
  const asks: number[] = [];
  let now = 0;
  while (now <= opts.totalMs) {
    assert.ok(mayPollNow(st, now), "the schedule never asks inside its own wait");
    asks.push(now);
    now += nextPollDelayMs(st, opts.answer(now), opts.normalMs, now, opts.rand ?? MID);
  }
  return asks;
}

test("a feed answering 502 for 10 minutes gets a bounded number of asks, at any cadence", () => {
  // the incident: a card open, the 2 s cadence. Before: one ask per 2 s = 300.
  const fast = simulate({ totalMs: 600_000, normalMs: 2_000, answer: () => FAIL });
  assert.equal(fast.length, 9, "waits of 5, 10, 20, 40, 80 s, then one ask per 120 s");
  assert.deepEqual(fast.slice(0, 7).map((t) => t / 1000), [0, 5, 15, 35, 75, 155, 275]);
  // the 15 s cadence (no card): never faster than normal, same ceiling
  const slow = simulate({ totalMs: 600_000, normalMs: 15_000, answer: () => FAIL });
  assert.deepEqual(slow.slice(0, 6).map((t) => t / 1000), [0, 15, 30, 50, 90, 170]);
  assert.ok(slow.length <= 10);
  // worst case of the jitter (every wait 20% short) is still bounded
  const worst = simulate({ totalMs: 600_000, normalMs: 2_000, answer: () => FAIL, rand: () => 0 });
  assert.ok(worst.length <= 12, `worst-case jitter: ${worst.length} asks`);
  // the hours the incident lasted: about one ask per two minutes, not 1,800 an hour
  const hours = simulate({ totalMs: 5 * 3_600_000, normalMs: 2_000, answer: () => FAIL });
  assert.ok(hours.length <= 160, `${hours.length} asks in 5 h of 502 (8,800 before)`);
});

test("the waits grow by the factor to the ceiling, spread by the jitter, never below the normal cadence", () => {
  assert.deepEqual([1, 2, 3, 4, 5, 6, 7, 40].map((n) => backoffBaseMs(n, 2_000)), [5_000, 10_000, 20_000, 40_000, 80_000, 120_000, 120_000, 120_000]);
  assert.equal(backoffBaseMs(1, 15_000), 15_000, "never below the normal cadence");
  assert.equal(backoffBaseMs(1, 300_000), 120_000, "a cadence slower than the ceiling is held to the ceiling here…");
  const st = createPollBackoff();
  assert.equal(nextPollDelayMs(st, FAIL, 300_000, 0, MID), 300_000, "…but the wait itself is never shorter than normal");
  // jitter: +/- 20% around the base
  const lo = nextPollDelayMs(createPollBackoff(), FAIL, 2_000, 0, () => 0);
  const hi = nextPollDelayMs(createPollBackoff(), FAIL, 2_000, 0, () => 0.999999);
  assert.equal(lo, 4_000);
  assert.ok(hi > 5_990 && hi <= 6_000, String(hi));
  // jitter can never pull a wait under the normal cadence
  assert.equal(nextPollDelayMs(createPollBackoff(), FAIL, 15_000, 0, () => 0), 15_000);
});

test("no ask goes out while a wait is running, whoever wants one", () => {
  const st = createPollBackoff();
  assert.equal(mayPollNow(st, 0), true);
  const wait = nextPollDelayMs(st, FAIL, 2_000, 1_000, MID);
  assert.equal(wait, 5_000);
  assert.equal(st.notBeforeMs, 6_000);
  assert.equal(mayPollNow(st, 5_999), false, "a camera move or a tab coming back inside the wait asks nothing");
  assert.equal(mayPollNow(st, 6_000), true);
  // an ask that was skipped inside the wait is told the REST of the wait, not a new one
  assert.equal(nextPollDelayMs(st, { kind: "skipped" }, 2_000, 3_000, MID), 3_000);
  assert.equal(st.failures, 1, "a skipped ask is not a failure");
  // and outside any wait, the normal cadence
  assert.equal(nextPollDelayMs(createPollBackoff(), { kind: "skipped" }, 2_000, 3_000, MID), 2_000);
});

test("the first success resets everything: recovery is one normal interval away", () => {
  const st = createPollBackoff();
  for (let i = 0; i < 9; i++) nextPollDelayMs(st, FAIL, 2_000, i * 1000, MID);
  assert.equal(st.failures, 9);
  assert.equal(nextPollDelayMs(st, OK, 2_000, 500_000, MID), 2_000);
  assert.deepEqual([st.failures, st.notBeforeMs, st.retryAfterUntilMs], [0, 0, 0]);
  assert.equal(nextPollDelayMs(st, FAIL, 2_000, 600_000, MID), 5_000, "a later failure starts from the base again");
  // the feed returns mid-outage: the next scheduled ask succeeds within one backoff interval (<= ceiling + jitter)
  const back = 400_000;
  const asks = simulate({ totalMs: 700_000, normalMs: 2_000, answer: (now) => (now >= back ? OK : FAIL) });
  const firstOk = asks.find((t) => t >= back)!;
  assert.ok(firstOk - back <= POLL_BACKOFF.CEILING_MS * (1 + POLL_BACKOFF.JITTER), `recovered ${firstOk - back} ms after the feed returned`);
  const after = asks.filter((t) => t > firstOk);
  assert.equal(after[0] - firstOk, 2_000, "and the normal cadence is back on the very next ask");
});

test("Retry-After is honoured whatever the cadence, from the header or the body, and is held to a maximum", () => {
  const st = createPollBackoff();
  const wait = nextPollDelayMs(st, { kind: "failed", retryAfterMs: 90_000 }, 2_000, 0, MID);
  assert.equal(wait, 90_000, "a first failure would wait 5 s; the server said 90");
  assert.equal(mayPollNow(st, 89_999), false);
  // a Retry-After shorter than the backoff does not shorten it
  const st2 = createPollBackoff();
  for (let i = 0; i < 5; i++) nextPollDelayMs(st2, FAIL, 2_000, 0, MID);
  assert.equal(nextPollDelayMs(st2, { kind: "failed", retryAfterMs: 1_000 }, 2_000, 0, MID), 120_000);
  // reading it
  assert.equal(retryAfterMs("90", null, 0), 90_000);
  assert.equal(retryAfterMs(" 1.5 ", null, 0), 1_500);
  assert.equal(retryAfterMs("Sun, 06 Dec 2026 12:01:30 GMT", null, Date.parse("2026-12-06T12:00:00Z")), 90_000);
  assert.equal(retryAfterMs("Sun, 06 Dec 2026 11:00:00 GMT", null, Date.parse("2026-12-06T12:00:00Z")), 0, "a date in the past is no wait");
  assert.equal(retryAfterMs(null, { retry_after_s: 45 }, 0), 45_000);
  assert.equal(retryAfterMs(undefined, { retry_after_ms: 700 }, 0), 700);
  assert.equal(retryAfterMs("30", { retry_after_s: 45 }, 0), 30_000, "the header wins");
  assert.equal(retryAfterMs("soon", { error: "x" }, 0), null);
  assert.equal(retryAfterMs(null, null, 0), null);
  assert.equal(retryAfterMs(null, { retry_after_s: -5 }, 0), null);
  assert.equal(retryAfterMs("86400", null, 0), POLL_BACKOFF.RETRY_AFTER_MAX_MS, "a wrong header cannot park the layer for a day");
  const st3 = createPollBackoff();
  assert.equal(nextPollDelayMs(st3, { kind: "failed", retryAfterMs: 86_400_000 }, 2_000, 0, MID), POLL_BACKOFF.RETRY_AFTER_MAX_MS);
  // the error the fetch throws carries it
  const e = new PollHttpError(502, 90_000);
  assert.ok(e instanceof Error);
  assert.deepEqual([e.status, e.retryAfterMs, e.message], [502, 90_000, "502"]);
});

test("a partial answer is asked again after the server's retry_after_ms, and a full one ends the fast re-ask", () => {
  const st = createPollBackoff();
  assert.equal(nextPollDelayMs(st, { kind: "partial", retryAfterMs: 1_000 }, 15_000, 0, MID), 1_000);
  assert.equal(st.notBeforeMs, 0, "a partial answer opens no wait: a camera move may still ask");
  assert.equal(nextPollDelayMs(st, { kind: "partial", retryAfterMs: 0 }, 15_000, 0, MID), POLL_BACKOFF.PARTIAL_MIN_MS, "never a hot loop");
  assert.equal(nextPollDelayMs(st, { kind: "partial", retryAfterMs: 600_000 }, 15_000, 0, MID), POLL_BACKOFF.PARTIAL_MAX_MS);
  assert.equal(nextPollDelayMs(st, { kind: "partial", retryAfterMs: null }, 15_000, 0, MID), POLL_BACKOFF.PARTIAL_DEFAULT_MS);
  assert.equal(nextPollDelayMs(st, OK, 15_000, 0, MID), 15_000, "the first full answer returns to the normal cadence");
  // a partial answer after failures clears them (the server answered)
  const st2 = createPollBackoff();
  nextPollDelayMs(st2, FAIL, 2_000, 0, MID);
  nextPollDelayMs(st2, { kind: "partial", retryAfterMs: 1_000 }, 2_000, 10_000, MID);
  assert.deepEqual([st2.failures, st2.notBeforeMs, st2.retryAfterUntilMs], [0, 0, 0]);
});

test("a camera move to an uncovered view asks once during a backoff, at most one per 5 s, and never inside a Retry-After", () => {
  // outside any wait: always
  const free = createPollBackoff();
  assert.equal(mayAskForNewView(free, 1_000), true);
  assert.equal(mayAskForNewView(free, 1_001), true, "no rate limit outside a wait");
  assert.equal(free.lastNewViewAskMs, 0, "nothing is recorded outside a wait");
  // a plain backoff (no Retry-After): six failures in, the wait is 120 s
  const st = createPollBackoff();
  for (let i = 0; i < 6; i++) nextPollDelayMs(st, FAIL, 2_000, 0, MID);
  assert.equal(st.notBeforeMs, 120_000);
  assert.equal(mayPollNow(st, 30_000), false, "the timer and a resume still wait");
  assert.equal(retryAfterInForce(st, 30_000), false);
  assert.equal(mayAskForNewView(st, 30_000), true, "a new view is a new question: it asks at once");
  assert.equal(mayAskForNewView(st, 30_400), false, "the next settle 0.4 s later does not");
  assert.equal(mayAskForNewView(st, 34_999), false);
  assert.equal(mayAskForNewView(st, 35_000), true, "one per 5 s");
  assert.equal(mayAskForNewView(st, 35_001), false);
  // continuous panning through a 10-minute outage: at most one ask per 5 s
  const pan = createPollBackoff();
  nextPollDelayMs(pan, FAIL, 2_000, 0, MID);
  let asked = 0;
  for (let t = 400; t <= 600_000; t += 400) {
    if (!mayAskForNewView(pan, t)) continue;
    asked++;
    nextPollDelayMs(pan, FAIL, 2_000, t, MID); // and it fails too
  }
  assert.ok(asked <= 121, `${asked} asks while panning through 10 minutes of 502 (1,500 settles)`);
  // a Retry-After is the server's own wait: a camera move does not cut it short
  const told = createPollBackoff();
  assert.equal(nextPollDelayMs(told, { kind: "failed", retryAfterMs: 90_000 }, 2_000, 0, MID), 90_000);
  assert.equal(retryAfterInForce(told, 89_999), true);
  assert.equal(mayAskForNewView(told, 30_000), false);
  assert.equal(mayAskForNewView(told, 89_999), false);
  assert.equal(mayAskForNewView(told, 90_000), true, "once it has passed the move asks (the wait is over)");
  // a Retry-After shorter than the backoff: obeyed for its own length, then the new-view rule applies
  const mixed = createPollBackoff();
  for (let i = 0; i < 6; i++) nextPollDelayMs(mixed, FAIL, 2_000, 0, MID);
  assert.equal(nextPollDelayMs(mixed, { kind: "failed", retryAfterMs: 10_000 }, 2_000, 0, MID), 120_000);
  assert.equal(mayAskForNewView(mixed, 9_999), false, "inside the server's 10 s");
  assert.equal(mayAskForNewView(mixed, 10_000), true, "after it, inside the rest of the backoff");
  // a success clears the server's wait
  nextPollDelayMs(told, OK, 2_000, 95_000, MID);
  assert.equal(retryAfterInForce(told, 95_001), false);
});

test("a 200 answer is read as ok, partial, or failed-with-rows", () => {
  assert.deepEqual(outcomeOfAnswer({ aircraft: [] } as never, 0), { kind: "ok" });
  assert.deepEqual(outcomeOfAnswer(null, 0), { kind: "ok" });
  assert.deepEqual(outcomeOfAnswer({ partial: "yes" }, 0), { kind: "ok" }, "only a literal true is partial");
  assert.deepEqual(outcomeOfAnswer({ partial: true, pending_discs: 3, discs_total: 8, retry_after_ms: 1_000 }, 0), { kind: "partial", retryAfterMs: 1_000 });
  assert.deepEqual(outcomeOfAnswer({ partial: true }, 0), { kind: "partial", retryAfterMs: null });
  // a partial answer whose refresh failed is a failure with rows: the Retry-After rule applies
  assert.deepEqual(outcomeOfAnswer({ partial: true, refresh_error: "upstream 502", retry_after_s: 60 }, 0), { kind: "failed", retryAfterMs: 60_000 });
  assert.deepEqual(outcomeOfAnswer({ partial: true, refresh_error: "quota", retry_after_ms: 1_000 }, 0), { kind: "failed", retryAfterMs: 1_000 });
  assert.deepEqual(outcomeOfAnswer({ partial: true, refresh_error: true }, 0), { kind: "failed", retryAfterMs: null });
  // the words the status line falls back to when the answer carries no coverage_note
  assert.equal(partialProgressNote({ partial: true, pending_discs: 3, discs_total: 8 }), "3 of 8 areas of this view still loading");
  assert.equal(partialProgressNote({ partial: true }), "part of this view is still loading");
  assert.equal(partialProgressNote({ partial: true, pending_discs: 0, discs_total: 8 }), "part of this view is still loading");
  assert.equal(partialProgressNote({ pending_discs: 3, discs_total: 8 }), null, "nothing to say about a full answer");
});

test("the delta cursor is sent only with an ask for the view it was issued for", () => {
  // the server compares `since` by time alone; two views refreshed in the same second share a time
  const A = "lamin=30.00&lamax=40.00&lomin=-100.00&lomax=-90.00";
  const B = "lamin=30.00&lamax=40.00&lomin=-92.00&lomax=-82.00";
  const cur = { view: A, since: "1796600000" };
  assert.equal(sinceForView(cur, A), "1796600000", "at rest the cheap unchanged poll still works");
  assert.equal(sinceForView(cur, B), "", "another view asks without a cursor and gets its whole answer");
  assert.equal(sinceForView(cur, A.replace("30.00", "30.01")), "", "any change of the requested box counts");
  assert.equal(sinceForView(null, A), "");
  assert.equal(sinceForView(undefined, A), "");
  assert.equal(sinceForView({ view: A, since: "" }, A), "");
  assert.equal(sinceForView({ view: "", since: "1796600000" }, A), "", "a cursor with no recorded view is never sent");
});
