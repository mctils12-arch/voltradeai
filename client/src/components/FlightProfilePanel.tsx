// ALTITUDE / TIME PROFILE — the handoff's bottom bar (design_handoff_
// flight_track_3d §3, installed 2026-07-20): the 2D twin of the 3D
// curtain. Terrain profile under the track (green fill), the altitude
// line (blue), the AGL band between them, 1px white playhead + dot riding
// the altitude line, play/pause + live UTC clock, and pointer scrub.
//
// LIVE-SITE ADAPTATION (per the handoff's own note): "now" = the latest
// ADS-B point — the panel opens pinned to live and new fixes extend the
// chart; the scrubber replays history (replay pauses live-pinning, play
// advances the replay, reaching the end snaps back to live). The 3D
// marker, the flight-card readouts and this playhead all read ONE clock
// (timeRef) so they can never disagree.
//
// HONESTY: the chart plots REAL recorded values — archived fixes densified
// linearly (no invented curves), altitude gaps break the line and the AGL
// band (the terrain floor continues — position history is real), terrain
// heights are the DEM reads under the track, unexaggerated. Grid lines are
// unit-aware via lib/units.ts (imperial 5,000 ft steps / metric 2,000 m).
//
// PERF: path geometry rebuilds only when the track changes (15–30s
// cadence); the playhead/clock are DOM-ref writes on a rAF that runs ONLY
// while replaying (live mode updates on data ticks) — zero idle frames.

import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { M_PER_FT, fmtAltitudeCompact, getUnits, subscribeUnits } from "@/lib/units";
import { fmtClock, fmtZuluClock, getTimeMode, subscribeTimeMode } from "@/lib/timeDisplay";
import { sampleAt, type TrackSample } from "@/lib/air/trackModel";
import { getPanelPrefs, savePanelPrefs } from "@/lib/panelLayout";
import { mapTakesKey } from "@/lib/mapKeys";

export interface FlightClock {
  /** epoch seconds the marker/card/profile display right now. */
  t: number;
  /** true = pinned to the newest fix (live); false = replaying history. */
  live: boolean;
  playing: boolean;
}

export interface FlightProfilePanelProps {
  samples: TrackSample[];
  /** REAL terrain meters under each sample (unexaggerated), same length. */
  groundM: Float32Array | null;
  altMin: number;
  altMax: number;
  /** shared playback clock — parent reads it every glide tick. */
  clockRef: React.MutableRefObject<FlightClock>;
  /** notify parent on user interaction (scrub/play) so the 3D marker
   *  repaints immediately instead of waiting for the next glide tick. */
  onClockChange?: () => void;
  /** phone: expanding the chart should minimize the card bottom-sheet. */
  onPhoneExpand?: () => void;
  /** track source note for the title row (honesty label). */
  sourceNote?: string;
  /** true = replaying a CLOSED archived trip. History has no live edge, so
   *  the axis is the trip's own t0..t1. [repair 2026-08-11] the video-editor
   *  domain always extended to NOW — correct for a live track, but it
   *  squeezed a 90-minute trip flown 10h ago into the leftmost ~13% of the
   *  chart (human: "i want it to fill the whole altitude time graph"). */
  historical?: boolean;
  /** time-zone crossings along the track (tzCrossings.ts; human 2026-08-11:
   *  "if it passed a time zone display it on the slider") — amber vertical
   *  marks with the offset-change label. */
  tzMarks?: { t: number; label: string }[];
  /** set while a past flight is shown: LIVE leaves it (it used to jump to that old flight's last position) */
  onBackToLive?: () => void;
  /** what that button says: a plane that isn't flying has no live position to go back to */
  backLabel?: string;
}

const CW = 1000;
const CH = 140;
const PAD_T = 8;
const PAD_B = 14;

/** replay speed: a full pass over the archived window takes ~80s (the
 *  prototype's 14× over its 1150s demo track ≈ the same feel). */
export function replaySpeed(spanSec: number): number {
  return Math.max(1, spanSec / 80);
}

/** The chart's right-hand time edge. A LIVE track's axis grows to wall-clock
 *  now (new fixes keep arriving); a CLOSED archived trip ends at its own last
 *  fix. Pure so the rule is testable: feeding a 10-hour-old 90-minute trip
 *  the live rule squeezed it into ~13% of the chart (2026-08-11 report). */
export function profileEdgeSec(historical: boolean | undefined, t1Sec: number, nowSec: number): number {
  return historical ? t1Sec : Math.max(t1Sec, nowSec);
}

/** Altitude gridlines: the base step (5,000 ft / 2,000 m), doubled until at
 *  most `maxLines` fit, so their labels never touch in an 84 to 118 px chart.
 *  At cruise the 5,000 ft step drew seven labels 12 px apart. */
export function gridStepM(yMaxM: number, baseStepM: number, maxLines = 4): number {
  let step = baseStepM;
  while (yMaxM / step > maxLines + 1) step *= 2;
  return step;
}

const halfOf = (text: string) => (text.length * 6.7) / 2;
/** the height names stand at the chart's left end ("30k ft", 11 px type, 6 px in) */
const HEIGHT_NAMES_PX = 54;
/** where a name stands: over its mark, beside the height names and whole at the right end (a border crossed right after takeoff) */
const tzLeft = (x: number, text: string) => `clamp(${(HEIGHT_NAMES_PX + halfOf(text)).toFixed(0)}px, ${x / (CW / 100)}%, calc(100% - ${halfOf(text).toFixed(0)}px))`;
/** Which time-zone names have room: each beside the last one shown. A flight that goes back and forth over a border
 *  printed them on top of each other; the marks all stay. `at` = middles, px; 11 px monospace, centered. */
export function labelsWithRoom(at: number[], text: string[], wide = Infinity): boolean[] {
  let end = -Infinity;
  return at.map((mark, i) => {
    const half = halfOf(text[i]), x = Math.max(HEIGHT_NAMES_PX + half, Math.min(wide - half, mark));
    if (x - half < end + 6) return false;
    end = x + half;
    return true;
  });
}

// LOCAL TIME (human directive 2026-08-11: "normal time not zulu... based on
// where you are"; zone named next to the clock, 2026-08-11 follow-up). Since
// 2026-12-15 the track's clock labels follow the site-wide time setting
// (lib/timeDisplay.ts, Part 16): Local by default with the viewer's zone named next
// to the clock (EST/CET/...), Zulu or the destination's zone on request. A
// Zulu reading rides in parentheses unless the setting already is Zulu.
// fmtClock caches its Intl formatter (this runs per frame while replaying).
const localT = (tSec: number) => fmtClock(tSec * 1000, { seconds: true });
const zuluT = (tSec: number) => fmtZuluClock(tSec * 1000, true);

export default function FlightProfilePanel({
  samples,
  groundM,
  altMin,
  altMax,
  clockRef,
  onClockChange,
  onPhoneExpand,
  sourceNote,
  historical,
  tzMarks,
  onBackToLive,
  backLabel = "BACK TO LIVE",
}: FlightProfilePanelProps) {
  const timeMode = useSyncExternalStore(subscribeTimeMode, getTimeMode, getTimeMode);
  const [playing, setPlaying] = useState(false);
  const [live, setLive] = useState(!historical);
  // desktop remembers collapsed/expanded (layout memory, human 2026-07-20);
  // phones stay collapsed by default
  const [expanded, setExpanded] = useState<boolean>(() => {
    if (typeof window === "undefined") return true;
    if (window.innerWidth < 768) return false;
    const saved = getPanelPrefs("flight-profile").min;
    return saved == null ? true : !saved;
  });
  const [, setUnitsTick] = useState(0);
  useEffect(() => subscribeUnits(() => setUnitsTick((v) => v + 1)), []);

  // DOCKED (human directive 2026-08-11: "pined to the bottom"): the panel
  // is a fixed bottom bar now — the drag/scale/lock chrome and remembered
  // free position are gone (a video-editor timeline lives at the bottom).
  const rootRef = useRef<HTMLDivElement | null>(null);

  const wrapRef = useRef<HTMLDivElement | null>(null);
  const playheadRef = useRef<SVGGElement | null>(null);
  const phDotRef = useRef<SVGGElement | null>(null);
  const clockElRef = useRef<HTMLSpanElement | null>(null);
  const zuluElRef = useRef<HTMLSpanElement | null>(null);
  const rafRef = useRef<number | null>(null);

  const t0 = samples.length ? samples[0].t : 0;
  const t1 = samples.length ? samples[samples.length - 1].t : 0;
  const span = Math.max(1, t1 - t0);
  // legend only appears when the track actually carries a held span —
  // most tracks never touch ALTITUDE HOLD (it needs a live-fix altitude
  // drop while the plane is being followed), so this stays silent then.
  const hasHeld = useMemo(() => samples.some((s) => s.held), [samples]);

  // LIVE EDGE (human 2026-07-20: the banner "should continuously update …
  // as it gets it from adsb"): while pinned live the time axis runs to NOW,
  // ticking every second — the sample paths (built once in the t0..t1
  // domain) compress horizontally via a group transform, and a DASHED tail
  // extends from the last real fix to the right edge at the held altitude
  // (the 3D glide tail's honesty model: position dead-reckoned, altitude
  // held at the last broadcast, drawn dashed — never passed off as data).
  const dataGRef = useRef<SVGGElement | null>(null);
  const tailRef = useRef<SVGLineElement | null>(null);
  // tz marks sit OUTSIDE dataG (text must not distort under the domain
  // compression) — repositioned by ref alongside the tail each tick
  const tzMarkRefs = useRef<(SVGGElement | null)[]>([]);
  const tzLabelRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const axisEndRef = useRef<HTMLSpanElement | null>(null);
  const liveEdgeRef = useRef(t1);
  const extOf = () => (historical ? span : Math.max(span, liveEdgeRef.current - t0));
  /** time → x under the DISPLAY domain (t0 → live edge). */
  const XT = (t: number) => ((t - t0) / extOf()) * CW;

  // y domain: REAL meters, headroom like the prototype (alt·1.08 → grid step)
  const yMaxM = useMemo(() => {
    const top = Math.max(altMax, 1) * 1.08;
    return Math.ceil(top / 500) * 500;
  }, [altMax]);

  const X = (t: number) => ((t - t0) / span) * CW;
  const Y = (m: number) => PAD_T + (1 - m / yMaxM) * (CH - PAD_T - PAD_B);

  // path geometry — rebuilt only when the track data changes
  const paths = useMemo(() => {
    if (samples.length < 2) return null;
    const g = (i: number) => (groundM && i < groundM.length ? groundM[i] : 0);
    let ter = `M0 ${CH}`;
    for (let i = 0; i < samples.length; i++) {
      ter += ` L${X(samples[i].t).toFixed(1)} ${Y(g(i)).toFixed(1)}`;
    }
    ter += ` L${CW} ${CH} Z`;
    // altitude line + AGL band per contiguous non-gap run (honest breaks).
    // Within a run, the line itself splits further into SOLID (real
    // broadcast altitude) vs HELD (breadcrumbs.ts ALTITUDE HOLD — carried
    // forward, not fresh — round-22 self-review follow-up 2026-07-31: a
    // held span must not read as real data). The two sub-paths share the
    // transition vertex so the line stays visually continuous. The AGL
    // band keeps the full run (position/terrain are real either way).
    const pt = (i: number) => `${X(samples[i].t).toFixed(1)} ${Y(samples[i].altM).toFixed(1)}`;
    let alt = "";
    let altHeld = "";
    let band = "";
    let run: number[] = [];
    const flush = () => {
      if (run.length < 2) { run = []; return; }
      let sub = "";
      let subHeld = !!samples[run[0]].held;
      for (let k = 0; k < run.length; k++) {
        const i = run[k];
        if (k === 0) { sub = `M${pt(i)}`; continue; }
        const segHeld = !!samples[run[k - 1]].held || !!samples[i].held;
        if (segHeld !== subHeld) {
          (subHeld ? (altHeld += sub + " ") : (alt += sub + " "));
          sub = `M${pt(run[k - 1])}`; // shared boundary vertex, no visual gap
          subHeld = segHeld;
        }
        sub += ` L${pt(i)}`;
      }
      (subHeld ? (altHeld += sub + " ") : (alt += sub + " "));
      band += run.map((i, k) =>
        `${k ? "L" : "M"}${X(samples[i].t).toFixed(1)} ${Y(samples[i].altM).toFixed(1)}`).join(" ")
        + " " + [...run].reverse().map((i) =>
          `L${X(samples[i].t).toFixed(1)} ${Y(g(i)).toFixed(1)}`).join(" ") + " Z ";
      run = [];
    };
    for (let i = 0; i < samples.length; i++) {
      if (samples[i].gap) flush();
      else run.push(i);
    }
    flush();
    // GREY "NO DATA" BANDS (human 2026-07-22: "within the timeline bar it had
    // missing data … make that area grey"): a gap is a real coverage break —
    // ADS-B is receiver-network-dependent, so a plane crossing a hole in
    // coverage (or between archive writes) has no fixes for that span. Draw
    // each maximal gap run as a grey rect so the break reads as "no data
    // here", not an ambiguous flat/empty stretch. Span = last real fix
    // before → first real fix after (clamped to the chart edges).
    const gaps: { x0: number; x1: number }[] = [];
    let gapStart = -1;
    for (let i = 0; i < samples.length; i++) {
      if (samples[i].gap) { if (gapStart < 0) gapStart = i; }
      else if (gapStart >= 0) {
        const x0 = X(samples[Math.max(0, gapStart - 1)].t);
        const x1 = X(samples[i].t);
        if (x1 - x0 > 0.5) gaps.push({ x0, x1 });
        gapStart = -1;
      }
    }
    if (gapStart >= 0) gaps.push({ x0: X(samples[Math.max(0, gapStart - 1)].t), x1: CW });
    return { ter, alt: alt.trim(), altHeld: altHeld.trim(), band: band.trim(), gaps };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [samples, groundM, yMaxM, t0, span]);

  // unit-aware gridlines: 5,000 ft (imperial) / 2,000 m (metric)
  const grid = useMemo(() => {
    const imperial = getUnits() === "imperial";
    const stepM = gridStepM(yMaxM, imperial ? 5000 * M_PER_FT : 2000);
    const out: { y: number; label: string }[] = [];
    for (let m = stepM; m < yMaxM; m += stepM) {
      out.push({
        y: Y(m),
        label: fmtAltitudeCompact(m, imperial ? "imperial" : "metric"),
      });
    }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [yMaxM, getUnits()]);

  // ── the shared clock ───────────────────────────────────────────────────
  /** both readings of the ONE clock, together: the Zulu time in brackets was
   *  written by React renders only, so it stood still while the local time
   *  ticked (3:26:47 PM beside 20:26:27Z on production, 2026-12-27) */
  const paintClock = (tSec: number) => {
    if (clockElRef.current) clockElRef.current.textContent = localT(tSec);
    if (zuluElRef.current) zuluElRef.current.textContent = `(${zuluT(tSec)})`;
  };
  const paintHead = (tSec: number) => {
    const ph = playheadRef.current;
    const dot = phDotRef.current;
    if (ph) ph.setAttribute("transform", `translate(${XT(tSec)},0)`);
    if (dot) {
      const s = sampleAt(samples, tSec);
      dot.setAttribute("transform", `translate(0,${Y(s && !s.gap ? s.altM : 0)})`);
      dot.style.display = s && !s.gap ? "" : "none";
    }
    paintClock(tSec);
  };

  /** One live-edge tick: extend the axis to NOW, compress the sample
   *  paths, place the dashed tail + playhead at the edge, tick the clock. */
  const paintLiveEdge = () => {
    if (samples.length < 2) return;
    const nowSec = Date.now() / 1000;
    liveEdgeRef.current = profileEdgeSec(historical, t1, nowSec);
    const sx = span / extOf();
    // smooth the per-second compression ("glitchy as it comes in"): a
    // linear 1s CSS transition on the group transform makes the domain
    // growth continuous instead of stepping
    const g = dataGRef.current;
    if (g) {
      if (!g.style.transition) g.style.transition = "transform 1s linear";
      g.style.transform = `scale(${sx}, 1)`;
    }
    const lastS = samples[samples.length - 1];
    const tail = tailRef.current;
    if (tail) {
      if (!lastS.gap && liveEdgeRef.current > t1 + 1) {
        const y = Y(lastS.altM).toFixed(1);
        tail.setAttribute("x1", XT(t1).toFixed(1));
        tail.setAttribute("x2", String(CW));
        tail.setAttribute("y1", y);
        tail.setAttribute("y2", y);
        tail.style.display = "";
      } else {
        tail.style.display = "none";
      }
    }
    // tz-crossing marks ride the same growing domain as the playhead
    if (tzMarks?.length) {
      const wide = tzMarks.length > 1 ? tzLabelRefs.current[0]?.parentElement?.clientWidth ?? 0 : 0;
      const room = labelsWithRoom(tzMarks.map((m) => (XT(m.t) / CW) * wide), tzMarks.map((m) => m.label), wide || undefined);
      for (let i = 0; i < tzMarks.length; i++) {
        tzMarkRefs.current[i]?.setAttribute("transform", `translate(${XT(tzMarks[i].t)},0)`);
        const lb = tzLabelRefs.current[i];
        if (lb) { lb.style.left = tzLeft(XT(tzMarks[i].t), tzMarks[i].label); lb.style.visibility = !wide || room[i] ? "" : "hidden"; }
      }
    }
    // the head/clock belong to the live edge ONLY while pinned live — a
    // scrubbed head is re-placed by the caller under the new domain
    if (clockRef.current.live) {
      const ph = playheadRef.current, dot = phDotRef.current;
      if (ph) ph.setAttribute("transform", `translate(${CW},0)`);
      if (dot) {
        dot.setAttribute("transform", `translate(0,${Y(lastS.gap ? 0 : lastS.altM)})`);
        dot.style.display = lastS.gap ? "none" : "";
      }
      paintClock(historical ? t1 : nowSec);
    }
    if (axisEndRef.current) axisEndRef.current.textContent = localT(historical ? t1 : nowSec);
  };

  // live mode: the edge ticks every second (clock even while collapsed —
  // the SVG refs are simply absent then); scrub/replay stops the ticking
  // VIDEO-EDITOR DOMAIN (recon-found bug 2026-08-11: this tick stopped
  // while scrubbed, so geometry rebuilds left a stale scale(sx) and a
  // drifting playhead mapping): it now runs in BOTH modes — the axis keeps
  // extending to NOW and new data keeps building; only the HEAD differs
  // (live = pinned to the edge; scrubbed = held at c.t, re-placed under
  // the growing domain each tick).
  useEffect(() => {
    const tick = () => {
      if (document.hidden) return;
      paintLiveEdge();
      const c = clockRef.current;
      if (!c.live) paintHead(c.t);
    };
    tick();
    const iv = window.setInterval(tick, 1000);
    return () => window.clearInterval(iv);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [live, expanded, t1, paths]);

  // pin to the newest fix whenever the track extends
  useEffect(() => {
    const c = clockRef.current;
    if (c.live) {
      c.t = t1;
      paintLiveEdge();
      onClockChange?.();
    } else {
      paintHead(c.t); // re-place after a geometry rebuild
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [t1, paths]);

  // replay loop (rAF only while playing)
  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    const speed = replaySpeed(span);
    const frame = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const c = clockRef.current;
      c.t += dt * speed;
      if (c.t >= t1) {
        // live track: reaching "now" snaps back to live (handoff rule).
        // archived trip: there is no live to snap to — stop at the end.
        c.t = t1;
        c.playing = false;
        setPlaying(false);
        if (!historical) { c.live = true; setLive(true); }
      }
      paintHead(c.t);
      onClockChange?.();
      if (clockRef.current.playing) rafRef.current = requestAnimationFrame(frame);
    };
    rafRef.current = requestAnimationFrame(frame);
    return () => { if (rafRef.current != null) cancelAnimationFrame(rafRef.current); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, span, t1]);

  const togglePlay = () => {
    const c = clockRef.current;
    if (playing) {
      c.playing = false;
      setPlaying(false);
    } else {
      if (c.live) c.t = t0; // play from the start when pinned to live
      c.live = false;
      c.playing = true;
      setLive(false);
      setPlaying(true);
    }
    onClockChange?.();
  };

  // Space = play/pause (prototype binding; profile owns it while mounted)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== " " && e.code !== "Space") return;
      if (!mapTakesKey(e, window.location.hash)) return;
      e.preventDefault();
      togglePlay();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, t0, t1]);

  // scrub: pointer down/drag sets time and pauses (prototype-exact)
  const scrubbing = useRef(false);
  const scrubTo = (e: React.PointerEvent) => {
    const el = wrapRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const u = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    const c = clockRef.current;
    // pointer maps over the DISPLAY domain (t0 → live edge); the dashed
    // tail region carries no data, so times past the last fix clamp to it
    c.t = Math.min(t1, t0 + u * extOf());
    c.live = false;
    c.playing = false;
    if (playing) setPlaying(false);
    if (live) setLive(false);
    paintHead(c.t);
    onClockChange?.();
  };
  const onScrubDown = (e: React.PointerEvent) => {
    scrubbing.current = true;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    scrubTo(e);
  };
  const onScrubMove = (e: React.PointerEvent) => { if (scrubbing.current) scrubTo(e); };
  const onScrubUp = () => { scrubbing.current = false; };

  const backToLive = () => {
    const c = clockRef.current;
    c.live = true;
    c.playing = false;
    c.t = t1;
    setPlaying(false);
    setLive(true);
    paintHead(t1);
    onClockChange?.();
  };

  if (samples.length < 2 || !paths) return null;

  return (
    <div ref={rootRef} className={`vt-flight-profile${expanded ? "" : " vt-flight-profile-min"}`} data-vt-flight-profile>
      <div className="vt-flight-profile-top">
        <button className="vt-flight-play" data-vt-flight-play onClick={togglePlay}
                aria-label={playing ? "Pause replay" : "Replay track"} title="Play / pause — Space">
          {playing ? (
            <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><path d="M6 5h4v14H6zM14 5h4v14h-4z" /></svg>
          ) : (
            <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z" /></svg>
          )}
        </button>
        <div className="vt-flight-profile-title">
          <span className="vt-flight-profile-name">ALTITUDE / TIME </span><span className="vt-flight-clock" ref={clockElRef}>{localT(clockRef.current.live ? t1 : clockRef.current.t)}</span>{" "}{timeMode !== "zulu" && <span className="vt-flight-profile-src" ref={zuluElRef}>({zuluT(clockRef.current.live ? t1 : clockRef.current.t)})</span>}
          <span className="vt-flight-profile-src"> · {sourceNote || "ADS-B track (our archive + live)"}</span>
        </div>
        {/* beside the title, never in it: a narrow title cuts its end off, and on a phone that was this button */}
        {(onBackToLive || !live) && (
          <button className={`vt-flight-live-btn${onBackToLive ? " vt-flight-live-past" : ""}`} onClick={onBackToLive ?? backToLive}
                  title={onBackToLive ? "Leave the past flight: back to where the plane is now" : "Snap back to the latest position"}>
            {onBackToLive ? backLabel : "● LIVE"}
          </button>
        )}
        <div className="vt-flight-legend">
          <span><i className="alt" />ALTITUDE</span>
          <span><i className="terr" />TERRAIN</span>
          <span><b />AGL BAND</span>
          {hasHeld && <span><i className="alt-hold" />ALT HOLD (carried, not fresh)</span>}
          {!!tzMarks?.length && <span><i className="tz-x" />TZ CROSSING</span>}
        </div>
        <button className="vt-flight-profile-toggle" aria-expanded={expanded}
                aria-label={expanded ? "Collapse altitude profile" : "Expand altitude profile"}
                onClick={() => {
                  const v = !expanded;
                  setExpanded(v);
                  savePanelPrefs("flight-profile", { min: !v });
                  if (v && window.innerWidth < 768) onPhoneExpand?.();
                }}>
          {/* a drawn chevron at the button's own size: the 12px ▾ glyph was
              near-invisible at the bar's far end */}
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4"
               strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d={expanded ? "M5 9l7 7 7-7" : "M5 15l7-7 7 7"} />
          </svg>
        </button>
      </div>
      {expanded && (
        <>
          <div className="vt-flight-chartwrap" ref={wrapRef}
               onPointerDown={onScrubDown} onPointerMove={onScrubMove}
               onPointerUp={onScrubUp} onPointerCancel={onScrubUp}>
            <svg className="vt-flight-chart" viewBox={`0 0 ${CW} ${CH}`} preserveAspectRatio="none">
              {grid.map((g) => (
                <line key={g.y} x1="0" y1={g.y} x2={CW} y2={g.y} stroke="rgba(130,170,230,.12)" strokeDasharray="3 5" />
              ))}
              {/* sample paths live in the t0..t1 domain; the group transform
                  compresses them as the live edge extends the axis to NOW
                  (non-scaling strokes keep line widths true) */}
              <g ref={dataGRef}>
                {/* grey "no data" bands over coverage gaps (2026-07-22) —
                    drawn first so the terrain/altitude paths sit on top at
                    the edges; a hatched grey reads as "missing", not zero */}
                {paths.gaps.map((gp, i) => (
                  <rect key={i} x={gp.x0} y={PAD_T} width={Math.max(0, gp.x1 - gp.x0)} height={CH - PAD_T - PAD_B}
                        fill="rgba(148,163,184,.16)" stroke="rgba(148,163,184,.35)" strokeWidth="0.5"
                        strokeDasharray="3 3" vectorEffect="non-scaling-stroke" />
                ))}
                <path d={paths.band} fill="rgba(77,163,255,.16)" />
                <path d={paths.ter} fill="rgba(56,84,52,.55)" stroke="#6b8f5e" strokeWidth="1.2" vectorEffect="non-scaling-stroke" />
                <path d={paths.alt} fill="none" stroke="#4da3ff" strokeWidth="2" vectorEffect="non-scaling-stroke" />
                {/* ALT HOLD spans (breadcrumbs.ts ALTITUDE HOLD — carried
                    forward, not fresh): same dash style as the dead-
                    reckoned tail below, so "not a real fix" reads
                    consistently across the chart (round-22 follow-up). */}
                {paths.altHeld && (
                  <path d={paths.altHeld} fill="none" stroke="#4da3ff" strokeWidth="2"
                        strokeDasharray="4 5" opacity="0.55" vectorEffect="non-scaling-stroke" />
                )}
              </g>
              {/* dashed dead-reckoned tail: last real fix → now, altitude
                  held at the last broadcast (never drawn as solid data) */}
              <line ref={tailRef} stroke="#4da3ff" strokeWidth="2" strokeDasharray="4 5"
                    opacity="0.55" style={{ display: "none" }} />
              {/* TZ CROSSINGS (human 2026-08-11: "display it on the slider"):
                  amber vertical mark + offset-change label at each committed
                  crossing — outside dataG so the label never distorts; the
                  live-edge tick re-places them under the growing domain */}
              {tzMarks?.map((m, i) => (
                <g key={`${m.t}-${m.label}`}
                   ref={(el) => { tzMarkRefs.current[i] = el; }}
                   transform={`translate(${XT(m.t)},0)`}>
                  <line x1="0" y1={PAD_T} x2="0" y2={CH - PAD_B}
                        stroke="#ffcc66" strokeWidth="1.5" strokeDasharray="2 3" opacity="0.85" />
                </g>
              ))}
              <g ref={playheadRef}>
                <line x1="0" y1="0" x2="0" y2={CH} stroke="rgba(223,232,245,.85)" strokeWidth="1" />
                {/* the dot: zero-length round-capped strokes, so it stays a
                    circle whatever the chart's width (a <circle> was an
                    ellipse in this stretched viewBox) */}
                <g ref={phDotRef}>
                  <path d="M0 0h0.01" stroke="#4da3ff" strokeWidth="12" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
                  <path d="M0 0h0.01" stroke="#fff" strokeWidth="8" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
                </g>
              </g>
            </svg>
            {/* labels as HTML: inside the stretched SVG they were squeezed to
                a third of their width on a phone and stretched on a desktop */}
            {grid.map((g) => (
              <span key={g.y} className="vt-flight-gridlabel" style={{ top: `${(g.y / CH) * 100}%` }}>{g.label}</span>
            ))}
            {tzMarks?.map((m, i) => (
              <span key={`${m.t}-${m.label}`} className="vt-flight-tzlabel" ref={(el) => { tzLabelRefs.current[i] = el; }}
                    style={{ left: tzLeft(XT(m.t), m.label) }}>{m.label}</span>
            ))}
          </div>
          <div className="vt-flight-axis">
            <span>{localT(t0)}</span>
            {/* right edge = the live clock while pinned (ticks via ref);
                a paused/replaying chart shows the last real fix time */}
            <span ref={axisEndRef}>{localT(t1)}</span>
          </div>
        </>
      )}
    </div>
  );
}
