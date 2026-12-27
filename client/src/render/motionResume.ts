// motionResume — ONE resume path for every layer that draws objects that MOVE.
//
// [REPAIR 2026-12-08] owner, 16:31 ET: "when you go off the site to a new tab
// then come back, it takes too long to get from where the plane was to its new
// location. This is not just a plane issue: it could be boats ... and sats ...
// There are other things that might have this issue." Measured in the harness
// (`--page liveresume`, a 5-minute hidden tab): the aircraft stayed ~72 km
// behind for 15.0 s after the return. The resume ask reached the server's
// stale-while-revalidate entry, which still held the snapshot from when the tab
// was hidden; the delta cursor made it answer {unchanged}, so nothing moved
// until the next normal poll. Each moving layer did its own return handling
// (or none), so nothing could say "this was a cut, show now".
//
// A resume is a DISCONTINUITY, not motion. Law I's springs smooth motion; a
// tab coming back after minutes away is a cut: the layer recomputes or asks,
// then draws the current state in one step. This module turns every way a tab
// comes back into one event per return and hands it to every registered mover:
//
//   signals  lib/tabResume (visibilitychange, wake from sleep, network back,
//            back/forward cache) and frameCore's own frames: the first frame
//            after a gap reports it (FrameLoop.frameGapMs), which also covers
//            a suspended device or a stalled main thread. No second loop: the
//            gap check is one callback on frameCore's loop.
//   episode  signals within RESUME.EPISODE_MS of the last one are the SAME
//            return (the visibility event, then its first frame): movers hear
//            it once, unless a later signal is the first to show the gap.
//   snap     gapMs >= RESUME.SNAP_GAP_MS (= planeMotion's MOTION_SNAP_GAP_MS,
//            the slowest legitimate frame pacing stays under it): draw the new
//            state without easing.
//   poll     allowed on a snap, at most once per RESUME.MIN_POLL_SPACING_MS per
//            mover, and never while the mover's own gate (provider backoff,
//            Retry-After, quota) says no — the mover's schedule asks when its
//            wait ends. A resume never evades a provider's refusal.
//
// MOTION CLASSES (the standing rule in CLAUDE.md, 2026-12-08):
//   polled-live  positions from a polled feed, dead-reckoned between polls
//                under an honesty cap (aircraft)
//   surface-2d   positions from a polled feed on the surface, shown as
//                received (vessels, trains)
//   computed     positions computed by a model at any instant (satellites,
//                SGP4): recompute at now, no catch-up animation
//
// DOM-free and clock-injectable: tsx --test drives it with fake time.

import { frameCore, PRIORITY, type FrameLoop } from "./frameCore.ts";
import { onTabResume, type ResumeListener } from "../lib/tabResume.ts";

export type MotionClass = "polled-live" | "surface-2d" | "computed";
export type ResumeSignalReason = "visible" | "wake" | "online" | "pageshow" | "frame-gap";

/** Resume-policy constants. SNAP_GAP_MS matches planeMotion.MOTION_SNAP_GAP_MS
 *  (one threshold for "this gap is a cut" across the map). */
export const RESUME = {
  /** a gap at least this long is a cut: snap, and ask the feed */
  SNAP_GAP_MS: 2000,
  /** signals closer than this to the last dispatched one are the same return */
  EPISODE_MS: 3000,
  /** a mover is never asked to poll twice inside this (never a burst) */
  MIN_POLL_SPACING_MS: 5000,
  /** a resume ask answered with an OLD snapshot (the server's cache still
   *  holds the one from before the gap) is asked again after this... */
  FOLLOWUP_MS: 1500,
  /** ...at most this many times per return */
  MAX_FOLLOWUPS: 2,
  /** an answer whose snapshot is older than this is not "now" */
  STALE_ANSWER_MS: 5000,
} as const;

/** Every layer that draws moving objects, and its motion class. A new moving
 *  layer is added HERE and registers with registerMover (the wiring test in
 *  motionResume.test.ts holds datamap.tsx to this table). */
export const MOVING_LAYERS: Readonly<Record<string, MotionClass>> = {
  aircraft: "polled-live",            // 2D icons + 3D silhouettes (one feed, wireLivePoints)
  "aircraft-selected": "polled-live", // the selected plane's one-hex fast lane (planeMotion draws it)
  vessels: "surface-2d",
  trains: "surface-2d",
  orbital_sats: "computed",
};

export interface ResumeEvent {
  reason: ResumeSignalReason;
  /** how long the page was away / the frames stopped (ms) */
  gapMs: number;
  /** the module's clock (performance.now domain) */
  nowMs: number;
  /** the gap was a cut: draw the new state without easing or catch-up */
  snap: boolean;
  /** this mover may ask its feed NOW (spacing and its own gate passed) */
  poll: boolean;
}

export interface MoverSpec {
  /** a MOVING_LAYERS key */
  id: string;
  motion: MotionClass;
  /** Called once per return. `ev.poll` authorizes one immediate ask; the
   *  callback is also where a parked schedule restarts (ev.poll false). */
  onResume: (ev: ResumeEvent) => void;
  /** The mover's own gate (backoff, Retry-After, quota). False = no ask now;
   *  the mover's schedule asks when its wait ends. */
  mayPoll?: (nowMs: number) => boolean;
}

export interface EpisodeState {
  atMs: number;
  snap: boolean;
}

/** Pure: does this signal start a new return, and is it a cut? */
export function decideResume(
  prev: EpisodeState | null,
  sig: { gapMs: number; nowMs: number },
): { dispatch: boolean; snap: boolean } {
  const gap = Number.isFinite(sig.gapMs) && sig.gapMs > 0 ? sig.gapMs : 0;
  const snap = gap >= RESUME.SNAP_GAP_MS;
  const same = prev != null && sig.nowMs - prev.atMs >= 0 && sig.nowMs - prev.atMs < RESUME.EPISODE_MS;
  // the same return heard twice (visibility event, then its first frame)
  // dispatches again only if this is the first signal to show the gap
  if (same && (!snap || prev!.snap)) return { dispatch: false, snap };
  return { dispatch: true, snap };
}

/** Pure: may this mover ask its feed now? */
export function moverMayPoll(
  snap: boolean,
  lastPollAtMs: number | null,
  nowMs: number,
  gate?: (nowMs: number) => boolean,
): boolean {
  if (!snap) return false;
  if (lastPollAtMs != null && nowMs - lastPollAtMs < RESUME.MIN_POLL_SPACING_MS) return false;
  if (gate) {
    try { return gate(nowMs) !== false; } catch { return false; }
  }
  return true;
}

/** A snapshot `time` as epoch ms: the aircraft feed stamps seconds, the
 *  vessel feed milliseconds (as a string). Null when absent or unreadable. */
export function snapshotTimeMs(t: unknown): number | null {
  const n = typeof t === "string" ? Number(t) : typeof t === "number" ? t : NaN;
  if (!Number.isFinite(n) || n <= 0) return null;
  return n < 1e11 ? n * 1000 : n;
}

/** Pure: after a resume ask, does this answer still show the past? An
 *  {unchanged} answer does (it is the snapshot held from before the gap); so
 *  does a snapshot stamped more than STALE_ANSWER_MS ago. An answer without a
 *  time cannot be judged and is taken as current. */
export function resumeAnswerStale(d: { unchanged?: unknown; time?: unknown } | null | undefined, nowEpochMs: number): boolean {
  if (!d) return false;
  if (d.unchanged === true) return true;
  const t = snapshotTimeMs(d.time);
  return t != null && nowEpochMs - t > RESUME.STALE_ANSWER_MS;
}

/** Per-return follow-up budget for a polled feed: one ask on the return, then
 *  up to MAX_FOLLOWUPS re-asks while the answers still show the past. */
export interface ResumeFollowUp {
  /** a resume ask is going out now (send fresh=1, count follow-ups) */
  begin(): void;
  /** is the ask in flight a resume ask? */
  readonly active: boolean;
  /** the answer to a resume ask arrived: the delay before the next ask, or
   *  null for the normal cadence (and the episode ends) */
  answered(stale: boolean): number | null;
  /** the ask failed or was skipped: the normal schedule (backoff) owns it */
  cancel(): void;
}

export function createResumeFollowUp(): ResumeFollowUp {
  let active = false;
  let left = 0;
  return {
    begin() {
      if (!active) left = RESUME.MAX_FOLLOWUPS;
      active = true;
    },
    get active() { return active; },
    answered(stale) {
      if (!active) return null;
      if (stale && left > 0) { left--; return RESUME.FOLLOWUP_MS; }
      active = false;
      return null;
    },
    cancel() { active = false; left = 0; },
  };
}

// ── the dispatcher ────────────────────────────────────────────────────────────

export interface MotionResumeDeps {
  now?: () => number;
  /** page-wide tab resume signal (lib/tabResume onTabResume) */
  subscribeTab?: (fn: ResumeListener) => () => void;
  /** the view's frame loop (gap detection rides one callback on it) */
  loop?: () => FrameLoop;
}

export interface MotionResume {
  register(spec: MoverSpec): () => void;
  /** feed a signal by hand (tests; the frame/tab wiring calls this) */
  signal(reason: ResumeSignalReason, gapMs: number): void;
  readonly moverCount: number;
  dispose(): void;
}

interface Entry { spec: MoverSpec; lastPollAtMs: number | null }

export function createMotionResume(deps: MotionResumeDeps = {}): MotionResume {
  const now = deps.now ?? (() => (typeof performance !== "undefined" ? performance.now() : Date.now()));
  const subscribeTab = deps.subscribeTab ?? onTabResume;
  const loopOf = deps.loop ?? frameCore;
  const entries = new Set<Entry>();
  let episode: EpisodeState | null = null;
  let offTab: (() => void) | null = null;
  let offFrame: (() => void) | null = null;

  const signal = (reason: ResumeSignalReason, gapMs: number) => {
    const t = now();
    const d = decideResume(episode, { gapMs, nowMs: t });
    if (!d.dispatch) return;
    episode = { atMs: t, snap: d.snap };
    for (const e of Array.from(entries)) {
      const poll = moverMayPoll(d.snap, e.lastPollAtMs, t, e.spec.mayPoll);
      if (poll) e.lastPollAtMs = t;
      try {
        e.spec.onResume({ reason, gapMs, nowMs: t, snap: d.snap, poll });
      } catch (err) {
        // one broken mover never starves the rest, and never fails silently
        console.error(`[motionResume] mover '${e.spec.id}' threw`, err);
      }
    }
  };

  const wire = () => {
    if (offTab) return;
    offTab = subscribeTab((ev) => signal(ev.reason, ev.awayMs));
    // one callback on THE frame loop: the first frame after a pause or stall
    // reports the whole gap (dt is clamped for springs; the gap is not)
    const loop = loopOf();
    offFrame = loop.register(() => {
      const g = loop.frameGapMs;
      if (g >= RESUME.SNAP_GAP_MS) signal("frame-gap", g);
    }, PRIORITY.INPUT, { label: "motion-resume" });
  };
  const unwire = () => {
    offTab?.(); offTab = null;
    offFrame?.(); offFrame = null;
  };

  return {
    register(spec) {
      const e: Entry = { spec, lastPollAtMs: null };
      entries.add(e);
      wire();
      let removed = false;
      return () => {
        if (removed) return;
        removed = true;
        entries.delete(e);
        if (entries.size === 0) unwire(); // no movers: no frame callback, no listener
      };
    },
    signal,
    get moverCount() { return entries.size; },
    dispose() { entries.clear(); unwire(); episode = null; },
  };
}

let shared: MotionResume | null = null;

/** Register a moving layer with the page-wide resume path. Returns the
 *  unregister — call it in the layer's teardown (Law IV). */
export function registerMover(spec: MoverSpec): () => void {
  if (typeof window === "undefined") return () => {};
  if (!shared) shared = createMotionResume();
  return shared.register(spec);
}
