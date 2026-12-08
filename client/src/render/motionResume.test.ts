// motionResume.test.ts — the resume policy for moving layers, mechanically
// ([REPAIR 2026-12-08], owner: "it takes too long to get from where the plane
// was to its new location" after a tab switch).

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

import {
  MOVING_LAYERS,
  RESUME,
  createMotionResume,
  createResumeFollowUp,
  decideResume,
  moverMayPoll,
  resumeAnswerStale,
  snapshotTimeMs,
  type ResumeEvent,
} from "./motionResume.ts";
import { FrameLoop, type FrameHost, type Scheduler } from "./frameCore.ts";
import { MOTION_SNAP_GAP_MS } from "../lib/air/planeMotion.ts";
import type { ResumeListener } from "../lib/tabResume.ts";

const here = path.dirname(fileURLToPath(import.meta.url));

// ── a manual world: one clock, a hand-cranked frame loop, a fake tab signal ──
function world() {
  let clock = 1000;
  let hidden = false;
  const queue = new Map<number, (ts: number) => void>();
  let next = 1;
  const visSubs = new Set<() => void>();
  const scheduler: Scheduler = {
    request(cb) { const h = next++; queue.set(h, cb); return h; },
    cancel(h) { queue.delete(h); },
  };
  const host: FrameHost = {
    now: () => clock,
    scheduler,
    visibility: {
      isHidden: () => hidden,
      subscribe(fn) { visSubs.add(fn); return () => visSubs.delete(fn); },
    },
  };
  const loop = new FrameLoop(() => host);
  const tabSubs = new Set<ResumeListener>();
  const mr = createMotionResume({
    now: () => clock,
    loop: () => loop,
    subscribeTab: (fn) => { tabSubs.add(fn); return () => tabSubs.delete(fn); },
  });
  const frame = (ms: number) => {
    clock += ms;
    const cbs = Array.from(queue.values());
    queue.clear();
    for (const cb of cbs) cb(clock);
  };
  const hide = () => { hidden = true; visSubs.forEach((f) => f()); };
  const show = (awayMs: number) => {
    hidden = false;
    visSubs.forEach((f) => f());
    tabSubs.forEach((f) => f({ reason: "visible", awayMs }));
  };
  return { mr, loop, frame, hide, show, idle: (ms: number) => { clock += ms; }, tabSubs, clock: () => clock };
}

test("the snap threshold is the selected-plane model's own (one cut threshold across the map)", () => {
  assert.equal(RESUME.SNAP_GAP_MS, MOTION_SNAP_GAP_MS);
});

test("policy: a gap at or above SNAP_GAP_MS is a cut (snap); below it springs keep the correction", () => {
  assert.deepEqual(decideResume(null, { gapMs: RESUME.SNAP_GAP_MS, nowMs: 0 }), { dispatch: true, snap: true });
  assert.deepEqual(decideResume(null, { gapMs: 5 * 60_000, nowMs: 0 }), { dispatch: true, snap: true });
  assert.deepEqual(decideResume(null, { gapMs: RESUME.SNAP_GAP_MS - 1, nowMs: 0 }), { dispatch: true, snap: false });
  assert.deepEqual(decideResume(null, { gapMs: NaN, nowMs: 0 }), { dispatch: true, snap: false });
});

test("policy: the same return heard twice (tab event, then its first frame) dispatches once", () => {
  const first = decideResume(null, { gapMs: 300_000, nowMs: 10_000 });
  assert.equal(first.dispatch, true);
  const again = decideResume({ atMs: 10_000, snap: true }, { gapMs: 300_000, nowMs: 10_016 });
  assert.equal(again.dispatch, false);
  // a short tab flip, then a frame that shows a real gap: the gap still gets its snap
  const upgraded = decideResume({ atMs: 10_000, snap: false }, { gapMs: 4_000, nowMs: 10_016 });
  assert.deepEqual(upgraded, { dispatch: true, snap: true });
  // a later return is a new episode
  assert.equal(decideResume({ atMs: 10_000, snap: true }, { gapMs: 300_000, nowMs: 10_000 + RESUME.EPISODE_MS }).dispatch, true);
});

test("policy: polls only on a cut, never twice inside the spacing, never past the mover's own gate", () => {
  assert.equal(moverMayPoll(false, null, 0), false);
  assert.equal(moverMayPoll(true, null, 0), true);
  assert.equal(moverMayPoll(true, 0, RESUME.MIN_POLL_SPACING_MS - 1), false);
  assert.equal(moverMayPoll(true, 0, RESUME.MIN_POLL_SPACING_MS), true);
  // provider backoff / Retry-After / quota: the gate says no, the resume does not ask
  assert.equal(moverMayPoll(true, null, 0, () => false), false);
  assert.equal(moverMayPoll(true, null, 0, () => { throw new Error("broken gate"); }), false);
  assert.equal(moverMayPoll(true, null, 0, () => true), true);
});

test("dispatcher: a 5-minute hidden tab → one event per mover, snap + exactly one poll, though tab and frame both report it", () => {
  const w = world();
  const evs: ResumeEvent[] = [];
  w.mr.register({ id: "aircraft", motion: "polled-live", onResume: (e) => evs.push(e) });
  w.frame(16); w.frame(16);
  w.hide();
  w.idle(5 * 60_000);
  w.show(5 * 60_000);
  w.frame(16);           // first frame after the pause: frameGapMs ≈ 5 min, same episode
  w.frame(16);
  assert.equal(evs.length, 1);
  assert.equal(evs[0].reason, "visible");
  assert.equal(evs[0].snap, true);
  assert.equal(evs[0].poll, true);
});

test("dispatcher: a stall with the tab in front (no tab event) is caught by the frame gap", () => {
  const w = world();
  const evs: ResumeEvent[] = [];
  w.mr.register({ id: "vessels", motion: "surface-2d", onResume: (e) => evs.push(e) });
  w.frame(16);
  w.frame(16);
  w.frame(3000);         // the main thread / device stalled 3 s
  assert.equal(evs.length, 1);
  assert.equal(evs[0].reason, "frame-gap");
  assert.equal(evs[0].snap, true);
  assert.equal(evs[0].poll, true);
  // ordinary frames say nothing
  for (let i = 0; i < 60; i++) w.frame(16);
  w.frame(1500);         // the slowest legitimate pacing (~1.1 Hz) stays under the cut
  assert.equal(evs.length, 1);
});

test("dispatcher: a quick tab flip dispatches (restart a parked schedule) but neither snaps nor polls", () => {
  const w = world();
  const evs: ResumeEvent[] = [];
  w.mr.register({ id: "aircraft", motion: "polled-live", onResume: (e) => evs.push(e) });
  w.frame(16);
  w.hide(); w.idle(800); w.show(800); w.frame(16);
  assert.equal(evs.length, 1);
  assert.equal(evs[0].snap, false);
  assert.equal(evs[0].poll, false);
});

test("dispatcher: provider backoff is respected — the gated mover is told, not polled; another mover still polls", () => {
  const w = world();
  const air: ResumeEvent[] = [];
  const trains: ResumeEvent[] = [];
  w.mr.register({ id: "aircraft", motion: "polled-live", onResume: (e) => air.push(e), mayPoll: () => false });
  w.mr.register({ id: "trains", motion: "surface-2d", onResume: (e) => trains.push(e) });
  w.frame(16);
  w.hide(); w.idle(60_000); w.show(60_000);
  assert.equal(air.length, 1);
  assert.equal(air[0].snap, true);
  assert.equal(air[0].poll, false);
  assert.equal(trains[0].poll, true);
});

test("dispatcher: two returns inside the spacing poll once; one throwing mover does not starve the others", () => {
  const w = world();
  let polls = 0;
  const errors = console.error;
  console.error = () => {};
  try {
    w.mr.register({ id: "bad", motion: "computed", onResume: () => { throw new Error("boom"); } });
    w.mr.register({ id: "trains", motion: "surface-2d", onResume: (e) => { if (e.poll) polls++; } });
    w.frame(16);
    w.hide(); w.idle(10_000); w.show(10_000); w.frame(16);
    w.idle(RESUME.EPISODE_MS);
    w.hide(); w.idle(10); w.show(3_000); // a second return 3 s later
    w.frame(16);
  } finally { console.error = errors; }
  assert.equal(polls, 1);
});

test("dispatcher: the last unregister removes the frame callback and the tab listener (Law IV)", () => {
  const w = world();
  const before = w.loop.registrationCount;
  const off1 = w.mr.register({ id: "a", motion: "polled-live", onResume: () => {} });
  const off2 = w.mr.register({ id: "b", motion: "computed", onResume: () => {} });
  assert.equal(w.loop.registrationCount, before + 1);
  assert.equal(w.tabSubs.size, 1);
  off1();
  assert.equal(w.loop.registrationCount, before + 1);
  off2(); off2();
  assert.equal(w.loop.registrationCount, before);
  assert.equal(w.tabSubs.size, 0);
  assert.equal(w.mr.moverCount, 0);
});

test("frameCore reports the unclamped gap across a hidden-tab pause while dt stays clamped", () => {
  const w = world();
  const off = w.loop.register(() => {});
  w.frame(16);
  w.frame(16);
  assert.equal(w.loop.frameGapMs, 16);
  w.hide(); w.idle(120_000); w.show(120_000);
  w.frame(16);
  assert.equal(w.loop.frameGapMs, 120_016);
  assert.equal(w.loop.dt, 0); // the first frame after a resume integrates nothing
  w.frame(16);
  assert.equal(w.loop.frameGapMs, 16);
  off();
});

test("stale answer after a resume: {unchanged}, or a snapshot older than STALE_ANSWER_MS", () => {
  const now = 1_765_000_000_000;
  assert.equal(resumeAnswerStale({ unchanged: true, time: Math.floor(now / 1000) }, now), true);
  assert.equal(resumeAnswerStale({ time: Math.floor((now - 300_000) / 1000) }, now), true); // aircraft: seconds
  assert.equal(resumeAnswerStale({ time: Math.floor(now / 1000) }, now), false);
  assert.equal(resumeAnswerStale({ time: String(now - 1000) }, now), false);                // vessels: ms string
  assert.equal(resumeAnswerStale({ time: String(now - 60_000) }, now), true);
  assert.equal(resumeAnswerStale({}, now), false);   // cannot be judged: taken as current
  assert.equal(resumeAnswerStale(null, now), false);
  assert.equal(snapshotTimeMs("abc"), null);
  assert.equal(snapshotTimeMs(1_765_000_000), 1_765_000_000_000);
});

test("follow-up budget: a stale resume answer is re-asked after FOLLOWUP_MS at most MAX_FOLLOWUPS times, then the normal cadence", () => {
  const f = createResumeFollowUp();
  assert.equal(f.answered(true), null); // not a resume ask: the normal schedule
  f.begin();
  assert.equal(f.active, true);
  for (let i = 0; i < RESUME.MAX_FOLLOWUPS; i++) {
    assert.equal(f.answered(true), RESUME.FOLLOWUP_MS);
    f.begin(); // the follow-up ask goes out (same episode: the budget is not refilled)
  }
  assert.equal(f.answered(true), null);
  assert.equal(f.active, false);
  f.begin();
  assert.equal(f.answered(false), null); // a current answer ends it at once
  f.begin();
  f.cancel();                            // a failed/skipped ask: backoff owns the schedule
  assert.equal(f.active, false);
  assert.equal(f.answered(true), null);
});

// ── per-layer registration (the standing rule: every moving layer registers) ──
const datamap = readFileSync(path.join(here, "..", "pages", "datamap.tsx"), "utf8");

test("every MOVING_LAYERS entry registers with the resume path in datamap.tsx, under its declared motion class", () => {
  for (const [id, motion] of Object.entries(MOVING_LAYERS)) {
    const re = new RegExp(`registerMover\\(\\{\\s*id:\\s*[^,]*?["'\`]${id.replace(/[-]/g, "\\-")}["'\`]`);
    const direct = re.test(datamap);
    // wireLivePoints registers for aircraft + vessels with the id it was given
    const viaWire = (id === "aircraft" || id === "vessels") && /registerMover\(\{\s*id,\s*motion: id === "aircraft" \? "polled-live" : "surface-2d"/.test(datamap);
    assert.ok(direct || viaWire, `${id} (${motion}) does not register with registerMover in datamap.tsx`);
  }
  assert.equal(MOVING_LAYERS.aircraft, "polled-live");
  assert.equal(MOVING_LAYERS.vessels, "surface-2d");
  assert.equal(MOVING_LAYERS.trains, "surface-2d");
  assert.equal(MOVING_LAYERS.orbital_sats, "computed");
});

test("every registerMover call in datamap.tsx names a declared layer and unregisters in its teardown", () => {
  const calls = datamap.match(/registerMover\(\{[^]*?\}\)/g) ?? [];
  assert.ok(calls.length >= 4, `expected the moving layers to register, found ${calls.length} calls`);
  for (const c of calls) {
    const m = /motion:\s*"([a-z0-9-]+)"/.exec(c);
    if (!/motion: id === "aircraft"/.test(c)) {
      assert.ok(m && ["polled-live", "surface-2d", "computed"].includes(m[1]), `undeclared motion class in: ${c.slice(0, 80)}`);
    }
  }
  // the old per-layer resume listener in the live-points poller is gone: one mechanism
  const wire = datamap.slice(datamap.indexOf("const wireLivePoints = useCallback"), datamap.indexOf("// ── live aircraft (RAW;"));
  assert.ok(!/onTabResume\(/.test(wire), "wireLivePoints still has its own onTabResume listener");
  assert.ok(/offMover\(\)/.test(wire), "wireLivePoints does not unregister its mover on teardown");
  // the resume ask tightens the server's cache window and re-asks while the answer shows the past
  assert.ok(/followUp\.active \? "&fresh=1"|resumeFresh/.test(wire), "the resume ask does not send fresh=1");
  assert.ok(/resumeAnswerStale\(/.test(wire), "the resume ask does not check whether its answer is still the past");
});
