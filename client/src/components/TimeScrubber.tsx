import { useEffect, useRef, useState } from "react";
import { Play, Pause, X, Clock, AlertTriangle, ChevronDown, ChevronUp, Satellite, ShieldAlert, Zap, Ship } from "lucide-react";
import type maplibregl from "maplibre-gl";
import { PanelGrip, usePanelSpot } from "@/components/PanelGrip";
// EARTH TWIN E1: this panel IS the global time axis's UI — every committed
// scrub publishes the instant so dated layers (GIBS imagery) follow the same
// moment the archive replay shows. Closing the panel returns the world to
// LIVE. (lib/timeAxis; datamap subscribes.)
import { setTimeAxis } from "@/lib/timeAxis";
import { subscribeUnits } from "@/lib/units";
import { fmtDateTime, subscribeTimeMode } from "@/lib/timeDisplay";
import {
  FleetReplayController, type ReplayState,
} from "@/lib/air/fleetReplayController";
import {
  WORLD_CHOICE, replayKindsFor, replayLayerId, worldCountsText,
  manifestBbox, replayManifestUrl, asReplayManifest, coverageSegments, coverageLine, coverageRowLabel,
  type ReplayManifest,
} from "@/lib/replay/worldReplay";
import {
  GnssReplayFollower, gnssStatusLine, GNSS_CLASS_COLOR, GNSS_CLASS_LABEL,
  type GnssFollowerState, type GnssClass,
} from "@/lib/replay/gnssReplay";
import { TfrReplayFollower, tfrStatusLine, tfrKind, type TfrFollowerState } from "@/lib/replay/tfrReplay";
import { GridReplayFollower, gridStatusLine, gridRegionLine, type GridFollowerState } from "@/lib/replay/gridReplay";
import {
  StraitsReplayFollower, straitsStatusLine, straitLine, COVERAGE_COLOR, COVERAGE_LABEL, UNDER_REVIEW_COLOR, UNDER_REVIEW_LABEL, type StraitsFollowerState,
} from "@/lib/replay/straitsReplay";
import { LatestRead, sliderAt } from "@/lib/replay/snapshotRead";
import { subscribeOpenReplay, takePendingReplay, replayLine, focusTrackLine, type PendingReplay } from "@/lib/replay/openReplay";
import { RESTRICTION_KIND_COLOR, RESTRICTION_KIND_LABEL, RESTRICTION_KIND_ORDER } from "@/lib/air/flightRestrictions";
import {
  fmtSeparation, fmtUtcTime, sideLabel, approachKey, confidenceText,
  type CloseApproachEntry,
} from "@/lib/air/closeApproachView";

/**
 * TimeScrubber — ANALYST CONSOLE W3: "pick a window, scrub, watch the world
 * move" over the archives we already record. Lazy-loaded from datamap.tsx
 * (zero-cost-when-off, same pattern as AnalystPane) — a closed panel loads
 * no code and issues no requests.
 *
 * Two modes, chosen by the selected layer:
 * - AIRCRAFT / VESSELS (TIME MACHINE v2 T-2/T-3/T-4 + FLIGHT PROGRAM replay,
 *   earth_twin_program.md; human directive 2026-09-28 "rewind and see ALL
 *   planes in my field of view with tracks and curtains at any pan/tilt/
 *   zoom; if two planes came close you can see it"): a FleetReplayController
 *   (lib/air/fleetReplayController.ts) owns the replay — the window read
 *   FOLLOWS THE CAMERA TARGET (pitched/horizon-clamped footprint + margin,
 *   re-read only when the view leaves what was fetched, abortable, old data
 *   drawn until new lands), every plane's curtain/line/head is drawn by ONE
 *   batched GL layer with device-tier LOD + hysteresis, and the playhead is
 *   a lerped target driven by the frameCore loop (no per-tick fetch, no
 *   per-tick jump). Aircraft windows also list CLOSE APPROACHES (server/
 *   closeApproach.ts: < 5 nm / 1,000 ft per our recorded ADS-B data — never
 *   an official report); clicking one frames the pair and highlights them.
 *   Vessels have no altitude (paths + heads, no curtains, no approaches).
 * - EVERYTHING ELSE (trains/fires/alerts/gauges): unchanged single-instant
 *   snapshot model (GET /api/data/snapshot, server/queryEngine.ts's
 *   querySnapshot) — these layers have no window-read backend yet.
 *
 * Both modes are RAW overlays (no ladder gate) and honestly labeled as
 * historical replay so neither is mistaken for a live layer.
 *
 * The map instance is owned by the PARENT (datamap.tsx); this component only
 * adds/removes its OWN sources/layers ("time-scrubber-*", "fleet-replay-3d")
 * on that instance — never touches any live layer's state.
 */

const SNAPSHOT_SOURCE = "time-scrubber-snapshot";
const SNAPSHOT_LAYER = "time-scrubber-points";
const PLAY_INTERVAL_MS = 900;
const DEFAULT_HOURS_BACK = 24;
const FALLBACK_MAX_HOURS = 7 * 24; // reconciled with the server's stated window once known
/** the global time axis follows the replay at this granularity (dated
 *  imagery is day-granular; per-frame publishes would thrash followers) */
const AXIS_PUBLISH_SEC = 60;
/** …and at most this often in wall-clock time while the playhead moves */
const AXIS_PUBLISH_MIN_MS = 1000;

const LAYERS: Array<{ value: string; label: string }> = [
  { value: WORLD_CHOICE, label: "Whole world (planes + ships)" },
  { value: "aircraft", label: "Aircraft" },
  { value: "vessels", label: "Vessels" },
  { value: "trains", label: "Trains" },
  { value: "fires", label: "Fire detections" },
  { value: "alerts", label: "NWS alerts" },
  { value: "gauges", label: "River gauges" },
];

// TIME MACHINE v2 T-2/T-4: layers with a window-read backend (same server
// route, kind= query param). Both replay through the fleet controller.
// WORLD REPLAY (2026-12-04): "world" replays both on one clock.
const WINDOW_KINDS = new Set([WORLD_CHOICE, "aircraft", "vessels"]);

const WINDOW_OPTIONS_SEC: Array<{ value: number; label: string }> = [
  { value: 3600, label: "1h" },
  { value: 6 * 3600, label: "6h" },
  { value: 24 * 3600, label: "24h" },
  { value: 7 * 24 * 3600, label: "7d" },
  { value: 30 * 24 * 3600, label: "30d" },
];
const STEP_OPTIONS_SEC: Array<{ value: number; label: string }> = [
  { value: 60, label: "1 min" },
  { value: 300, label: "5 min" },
  { value: 900, label: "15 min" },
  { value: 3600, label: "1 hour" },
];
const DEFAULT_WINDOW_SEC = 24 * 3600;
const DEFAULT_STEP_SEC = 300;

interface SnapshotPoint { id: string | null; lat: number; lon: number; label?: string; severity?: string | null; value?: number | null }
interface SnapshotEnvelope {
  layer: string; mode: "position" | "event"; bucket_at: string;
  data: SnapshotPoint[]; count: number; count_before_viewport: number; count_dropped_offscreen: number;
  viewport_filtered: boolean; capped: boolean; freshness: string | null; provenance: string;
  window: { min_iso: string; max_iso: string; days: number };
  note: string; error?: string;
}

/** a date + clock in the site-wide Local / Zulu setting (lib/timeDisplay.ts) */
function fmtAt(iso: string): string {
  const ms = new Date(iso).getTime();
  return Number.isFinite(ms) ? fmtDateTime(ms) : iso;
}

/** Law V: how old the drawn window read is */
function ageText(fetchedAtMs: number | null, nowMs: number): string {
  if (fetchedAtMs == null) return "";
  const s = Math.max(0, Math.round((nowMs - fetchedAtMs) / 1000));
  return s < 5 ? "read just now" : s < 120 ? `read ${s}s ago` : `read ${Math.round(s / 60)} min ago`;
}

export default function TimeScrubber({ map, onClose }: {
  map: maplibregl.Map | null;
  onClose: () => void;
}) {
  const [layer, setLayer] = useState(WORLD_CHOICE);
  const isWindowMode = WINDOW_KINDS.has(layer);
  const kinds = replayKindsFor(layer);
  const isWorld = kinds.length > 1;

  // Snapshot-mode state (trains/fires/alerts/gauges) — unchanged.
  const [hoursBack, setHoursBack] = useState(DEFAULT_HOURS_BACK);
  const [maxHours, setMaxHours] = useState(FALLBACK_MAX_HOURS);
  const [snap, setSnap] = useState<SnapshotEnvelope | null>(null);

  // Window-mode state — owned by the fleet replay controller.
  const [windowSec, setWindowSec] = useState(DEFAULT_WINDOW_SEC);
  const [stepSec, setStepSec] = useState(DEFAULT_STEP_SEC);
  // OPEN REPLAY (2026-12-06): a range asked for from a card or the search
  // sheet (lib/replay/openReplay) fixes the window's END; without one the
  // window ends "now" as before
  const [fixed, setFixed] = useState<PendingReplay | null>(null);
  const [replay, setReplay] = useState<ReplayState | null>(null);
  const [playhead, setPlayhead] = useState<{ value: number; target: number; playing: boolean } | null>(null);
  const ctrlRef = useRef<FleetReplayController | null>(null);
  // WORLD REPLAY: the kinds after the first ride the leader's clock
  const followersRef = useRef<FleetReplayController[]>([]);
  const [followerStates, setFollowerStates] = useState<Array<ReplayState | null>>([]);
  const axisRef = useRef<number | null>(null);
  // the asked-for replay whose track focus (and camera flight) was applied
  const focusSeqRef = useRef<number | null>(null);
  const axisPubAtRef = useRef(0);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const panelDrag = usePanelSpot("time-machine", panelRef);
  const [, setUnitsTick] = useState(0);
  const [caOpen, setCaOpen] = useState(false);
  // REPLAY WINDOW MANIFEST (Part B step 1): what each replayed layer really
  // holds in this window — one read per window, drawn under the scrub bar
  const [manifest, setManifest] = useState<ReplayManifest | null>(null);
  // DISRUPTION LAYERS (Part B step 2): GPS integrity cells follow the same
  // playhead; off until asked for (each read opens an archive hour)
  const [gnssOn, setGnssOn] = useState(false);
  const [gnss, setGnss] = useState<GnssFollowerState | null>(null);
  // layer 2: the FAA flight restrictions our record held at the playhead
  const [tfrOn, setTfrOn] = useState(false);
  const [tfr, setTfr] = useState<TfrFollowerState | null>(null);
  // layer 4: EIA-930 grid demand per balancing authority (a panel reading)
  const [gridOn, setGridOn] = useState(false);
  const [grid, setGrid] = useState<GridFollowerState | null>(null);
  // layer 3: strait gate-line crossings from our own vessel archive's record
  const [straitsOn, setStraitsOn] = useState(false);
  const [straits, setStraits] = useState<StraitsFollowerState | null>(null);
  const [nowTick, setNowTick] = useState(Date.now());

  const [playing, setPlaying] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const reads = useRef(new LatestRead()); // single-moment layers: the latest read wins (lib/replay/snapshotRead)
  const nowRef = useRef(Date.now()); // stable "now" for one panel session — a scrub session should not silently redefine hour 0 mid-drag

  const clearMapLayer = () => {
    const m = map;
    if (!m) return;
    try {
      if (m.getLayer(SNAPSHOT_LAYER)) m.removeLayer(SNAPSHOT_LAYER);
      if (m.getSource(SNAPSHOT_SOURCE)) m.removeSource(SNAPSHOT_SOURCE);
    } catch { /* style not ready / already gone — non-fatal */ }
  };

  const paint = (points: SnapshotPoint[]) => {
    const m = map;
    if (!m) return;
    const fc = {
      type: "FeatureCollection",
      features: points.map((p) => ({
        type: "Feature",
        geometry: { type: "Point", coordinates: [p.lon, p.lat] },
        properties: { label: p.label || "", severity: p.severity || "" },
      })),
    } as any;
    try {
      const existing = m.getSource(SNAPSHOT_SOURCE) as any;
      if (existing) {
        existing.setData(fc);
      } else {
        m.addSource(SNAPSHOT_SOURCE, { type: "geojson", data: fc });
        m.addLayer({
          id: SNAPSHOT_LAYER, type: "circle", source: SNAPSHOT_SOURCE,
          paint: {
            "circle-radius": 5,
            "circle-color": "#f5a524",
            "circle-opacity": 0.85,
            "circle-stroke-width": 1.5,
            "circle-stroke-color": "#3a1d00",
          },
        });
      }
    } catch { /* style not ready yet — next fetch retries */ }
  };

  const fetchSnapshot = async (hb: number, lyr: string) => {
    if (!map) return;
    const signal = reads.current.start();
    setLoading(true);
    setError(null);
    // E1 global time axis: every committed scrub position moves the WORLD's
    // clock, not just the replay dots — dated layers follow via lib/timeAxis.
    setTimeAxis(hb === 0 ? { mode: "live" } : { mode: "historical", atMs: nowRef.current - hb * 3600_000 });
    try {
      const at = new Date(nowRef.current - hb * 3600_000).toISOString();
      const b = map.getBounds();
      const bbox = [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()].join(",");
      const r = await fetch(`/api/data/snapshot?layer=${encodeURIComponent(lyr)}&at=${encodeURIComponent(at)}&bbox=${encodeURIComponent(bbox)}`, { signal });
      const d: SnapshotEnvelope = await r.json();
      if (!reads.current.wanted(signal)) return;
      if (!r.ok) { setError(d.error || `request failed (${r.status})`); setSnap(null); paint([]); return; }
      setSnap(d);
      setMaxHours(d.window.days * 24);
      paint(d.data);
    } catch (e: unknown) {
      if (!reads.current.wanted(signal)) return;
      setError(e instanceof Error && e.message ? e.message : "network error");
      setSnap(null);
      paint([]);
    } finally {
      if (reads.current.wanted(signal)) { setLoading(false); reads.current.end(signal); }
    }
  };

  // ── window mode: the fleet replay controller's lifetime ─────────────────
  useEffect(() => {
    if (!map || !isWindowMode) return;
    const ctrl = new FleetReplayController({
      map,
      getObstruction: () => panelRef.current?.getBoundingClientRect() ?? null,
      onState: (s) => setReplay(s),
      onPlayhead: (value, target, isPlaying) => {
        setPlayhead({ value, target, playing: isPlaying });
        // the world clock follows the replay: at most once a second while
        // the playhead moves (every axis change re-renders the map page's
        // HISTORICAL badge + dated-layer dates), and once more where it
        // settles — the old per-commit/per-tick cadence, never per frame
        const last = axisRef.current;
        const settled = !isPlaying && Math.abs(value - target) < 0.5;
        const wall = Date.now();
        const due = wall - axisPubAtRef.current >= AXIS_PUBLISH_MIN_MS && (last == null || Math.abs(value - last) >= AXIS_PUBLISH_SEC);
        if (last == null || due || (settled && last !== value)) {
          axisRef.current = value;
          axisPubAtRef.current = wall;
          const toSec = Math.floor(nowRef.current / 1000);
          setTimeAxis(value >= toSec - 1 ? { mode: "live" } : { mode: "historical", atMs: Math.round(value * 1000) });
        }
      },
    });
    ctrlRef.current = ctrl;
    const followers = isWorld ? replayKindsFor(WORLD_CHOICE).slice(1).map((k, i) => new FleetReplayController({
      map,
      layerId: replayLayerId(k),
      debugHook: false,
      clock: () => ctrl.getPlayhead(),
      getObstruction: () => panelRef.current?.getBoundingClientRect() ?? null,
      onState: (s) => setFollowerStates((prev) => { const n = prev.slice(); n[i] = s; return n; }),
      onPlayhead: () => {},
    })) : [];
    followersRef.current = followers;
    return () => {
      for (const f of followers) f.dispose();
      followersRef.current = [];
      ctrl.dispose();
      if (ctrlRef.current === ctrl) ctrlRef.current = null;
      setReplay(null);
      setFollowerStates([]);
      setPlayhead(null);
    };
  }, [map, isWindowMode, isWorld]);

  // GPS integrity: a follower of the leader's clock while the toggle is on
  useEffect(() => {
    if (!map || !isWindowMode || !gnssOn) return;
    const fol = new GnssReplayFollower({
      map,
      clock: () => ctrlRef.current?.getPlayhead() ?? { value: Math.floor(nowRef.current / 1000), target: Math.floor(nowRef.current / 1000) },
      onState: (s) => setGnss(s),
    });
    return () => { fol.dispose(); setGnss(null); };
  }, [map, isWindowMode, isWorld, gnssOn]);

  // flight restrictions: the same clock, while the toggle is on
  useEffect(() => {
    if (!map || !isWindowMode || !tfrOn) return;
    const fol = new TfrReplayFollower({
      map,
      clock: () => ctrlRef.current?.getPlayhead() ?? { value: Math.floor(nowRef.current / 1000), target: Math.floor(nowRef.current / 1000) },
      onState: (s) => setTfr(s),
    });
    return () => { fol.dispose(); setTfr(null); };
  }, [map, isWindowMode, isWorld, tfrOn]);

  // grid demand: the same clock; nothing on the map (no outlines to draw)
  useEffect(() => {
    if (!map || !isWindowMode || !gridOn) return;
    const fol = new GridReplayFollower({
      clock: () => ctrlRef.current?.getPlayhead() ?? { value: Math.floor(nowRef.current / 1000), target: Math.floor(nowRef.current / 1000) },
      onState: (s) => setGrid(s),
    });
    return () => { fol.dispose(); setGrid(null); };
  }, [map, isWindowMode, isWorld, gridOn]);

  // strait crossings: the same clock; the six gate lines styled by coverage
  useEffect(() => {
    if (!map || !isWindowMode || !straitsOn) return;
    const fol = new StraitsReplayFollower({
      map,
      clock: () => ctrlRef.current?.getPlayhead() ?? { value: Math.floor(nowRef.current / 1000), target: Math.floor(nowRef.current / 1000) },
      onState: (s) => setStraits(s),
    });
    return () => { fol.dispose(); setStraits(null); };
  }, [map, isWindowMode, isWorld, straitsOn]);

  // window/step/kind → the controller's query (it re-reads from the CURRENT
  // camera target; the cursor starts at the window's end, i.e. "now")
  useEffect(() => {
    if (!isWindowMode) return;
    const to = fixed ? fixed.toSec : Math.floor(nowRef.current / 1000);
    const from = fixed ? fixed.fromSec : to - windowSec;
    const ks = replayKindsFor(layer);
    if (ks.length) ctrlRef.current?.setQuery({ kind: ks[0], fromSec: from, toSec: to, stepSec });
    followersRef.current.forEach((f, i) => {
      const k = ks[i + 1];
      if (k) f.setQuery({ kind: k, fromSec: from, toSec: to, stepSec });
    });
    // an asked-for range plays from its start; "now" windows start at their end
    if (fixed) ctrlRef.current?.setPlayheadTarget(from);
    // "Replay this flight" (2026-12-08): a request naming a plane or ship
    // focuses its track AFTER setQuery (which clears a focus when the kind
    // changes). The camera flies to it once per request; a step change
    // re-applies the focus without a second flight. "Back to now", another
    // layer or another window length (each clears `fixed`) drop it.
    const c = ctrlRef.current;
    if (c) {
      if (fixed?.id && fixed.kind === ks[0]) {
        c.focusTrack(fixed.id, { fly: focusSeqRef.current !== fixed.seq });
        focusSeqRef.current = fixed.seq;
      } else if (focusSeqRef.current != null) {
        focusSeqRef.current = null;
        if (c.getFocusedTrack() != null) c.clearFocus();
      }
    }
    setTimeAxis({ mode: "live" });
    axisRef.current = null;
  }, [layer, isWindowMode, windowSec, stepSec, map, fixed]);

  // OPEN REPLAY: take a request made before this panel loaded, then apply
  // each later one while open (subscribe, not a map event: Law I holds)
  useEffect(() => {
    const apply = (p: PendingReplay) => {
      setPlaying(false);
      setLayer(p.kind === "world" ? WORLD_CHOICE : p.kind);
      setStepSec(p.stepSec);
      setWindowSec(p.toSec - p.fromSec);
      setFixed(p);
    };
    const first = takePendingReplay();
    if (first) apply(first);
    return subscribeOpenReplay(() => { const p = takePendingReplay(); if (p) apply(p); });
  }, []);

  // frame the asked-for area once per request (a camera command, not a
  // reaction to a map event)
  useEffect(() => {
    if (!map || !fixed?.bbox) return;
    const [w, s, e, n] = fixed.bbox;
    try { map.fitBounds([[w, s], [e, n]], { padding: 48, maxZoom: 11 }); } catch (err: unknown) { console.warn("[timescrub] frame replay:", err instanceof Error ? err.message : err); }
  }, [map, fixed?.seq]);

  // one manifest read per window/step/kind (never per frame or per drag):
  // coverage is per archive hour, so the view at the moment of asking only
  // parameterizes the source URLs the server echoes back
  useEffect(() => {
    setManifest(null);
    if (!map || !isWindowMode) return;
    const ks: string[] = replayKindsFor(layer);
    if (!ks.length) return;
    if (gnssOn) ks.push("gnss");
    if (tfrOn) ks.push("tfr");
    if (gridOn) ks.push("grid");
    if (straitsOn) ks.push("chokepoints");
    const to = fixed ? fixed.toSec : Math.floor(nowRef.current / 1000);
    let url: string;
    try {
      const b = map.getBounds();
      url = replayManifestUrl(ks, fixed ? fixed.fromSec : to - windowSec, to, manifestBbox(b.getWest(), b.getSouth(), b.getEast(), b.getNorth()), map.getZoom(), stepSec);
    } catch { return; } // style not ready — the strip simply stays off
    const ac = new AbortController();
    fetch(url, { signal: ac.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => { if (!ac.signal.aborted) setManifest(asReplayManifest(d)); })
      .catch(() => { /* no strip is better than a wrong one; the replay itself is unaffected */ });
    return () => ac.abort();
  }, [map, isWindowMode, layer, windowSec, stepSec, gnssOn, tfrOn, gridOn, straitsOn, fixed]);

  // units preference re-renders the separation readouts
  useEffect(() => subscribeUnits(() => setUnitsTick((v) => v + 1)), []);
  // the Local / Zulu setting re-renders the clocks, the gap titles and the close-approach times
  useEffect(() => subscribeTimeMode(() => setUnitsTick((v) => v + 1)), []);
  // Law V age readout refresh
  useEffect(() => {
    if (!isWindowMode) return;
    const iv = setInterval(() => setNowTick(Date.now()), 5000);
    return () => clearInterval(iv);
  }, [isWindowMode]);

  // Snapshot mode: initial fetch on open + whenever the layer changes.
  useEffect(() => {
    setPlaying(false);
    // the dots of the layer just left never stand under the new one's name
    setSnap(null);
    clearMapLayer();
    if (!isWindowMode) fetchSnapshot(hoursBack, layer);
    else reads.current.stop();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layer, isWindowMode]);

  // Snapshot-mode playback: step toward "now" (hoursBack -> 0), one fetch
  // per tick, never overlapping a fetch still in flight.
  useEffect(() => {
    if (!playing || isWindowMode) return;
    const iv = setInterval(() => {
      if (reads.current.busy) return;
      setHoursBack((prev) => {
        const next = Math.max(0, prev - 1);
        fetchSnapshot(next, layer);
        if (next === 0) setPlaying(false);
        return next;
      });
    }, PLAY_INTERVAL_MS);
    return () => clearInterval(iv);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, isWindowMode, layer]);

  // Cleanup the map layer when the panel closes (unmounts) — and return the
  // global time axis to LIVE: the panel is the axis's only UI, so a closed
  // panel must never leave the world silently stuck in the past.
  useEffect(() => () => { reads.current.stop(); clearMapLayer(); setTimeAxis({ mode: "live" }); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const onSliderCommit = (hb: number) => {
    setHoursBack(hb);
    setPlaying(false);
    fetchSnapshot(hb, layer);
  };

  const commit = (e: { currentTarget: HTMLInputElement }) => onSliderCommit(sliderAt(Number(e.currentTarget.value), maxHours));

  const onCursor = (cur: number) => {
    const c = ctrlRef.current;
    if (!c) return;
    if (c.isPlaying()) c.setPlaying(false);
    c.setPlayheadTarget(cur);
  };

  const data = replay?.data ?? null;
  const toSec = fixed ? fixed.toSec : Math.floor(nowRef.current / 1000);
  const fromSec = fixed ? fixed.fromSec : toSec - windowSec;
  const winPlaying = !!playhead?.playing;
  const atIso = new Date(nowRef.current - hoursBack * 3600_000).toISOString();
  const cursorValue = playhead?.value ?? toSec;
  const cursorIso = new Date(cursorValue * 1000).toISOString();
  const atLive = isWindowMode ? !fixed && cursorValue >= toSec - 1 && !winPlaying : hoursBack === 0;
  const windowOptions = WINDOW_OPTIONS_SEC.some((o) => o.value === windowSec) ? WINDOW_OPTIONS_SEC
    : [...WINDOW_OPTIONS_SEC, { value: windowSec, label: windowSec < 86400 ? `${+(windowSec / 3600).toFixed(1)}h` : `${+(windowSec / 86400).toFixed(1)}d` }];
  const hasAircraft = kinds[0] === "aircraft";
  const approaches: CloseApproachEntry[] = (hasAircraft && data?.closeApproaches) || [];
  const caMeta = hasAircraft ? data?.closeApproachesMeta : undefined;
  const followerData = followerStates.map((s) => s?.data ?? null);
  // a pair focus (close approach); a track focus ("Replay this flight") is
  // "track:<id>" and has its own line under the Replaying note
  const focusKey = replay?.focusKey && !replay.focusKey.startsWith("track:") ? replay.focusKey : null;
  const lod = replay?.lod;
  // collapsed by default (the panel shares the left edge with the Legend
  // card); a focused approach keeps it open
  const caExpanded = caOpen || !!focusKey;

  return (
    <div className="vt-timescrub-panel" data-vt-timescrub-panel role="dialog" aria-label="Time scrubber" ref={panelRef}>
      <div className="vt-timescrub-header vt-panel-bar" {...panelDrag}>
        <PanelGrip id="time-machine" name="the Time Machine" getEl={() => panelRef.current} />
        <span className="vt-timescrub-title"><Clock size={15} /> Time Machine</span>
        <button aria-label="Close time machine" onClick={() => { setPlaying(false); ctrlRef.current?.setPlaying(false); clearMapLayer(); onClose(); }}>
          <X size={16} />
        </button>
      </div>

      <select className="vt-timescrub-layer" data-vt-timescrub-layer value={layer}
              onChange={(e) => { setPlaying(false); setFixed(null); setLayer(e.target.value); }}>
        {LAYERS.map((l) => <option key={l.value} value={l.value}>{l.label}</option>)}
      </select>

      {isWindowMode && (
        <div className="vt-timescrub-window-row" data-vt-timescrub-window-row>
          <select className="vt-timescrub-layer" data-vt-timescrub-window value={windowSec}
                  aria-label="Replay window length"
                  onChange={(e) => { setFixed(null); setWindowSec(Number(e.target.value)); }}>
            {windowOptions.map((o) => <option key={o.value} value={o.value}>{o.label} window</option>)}
          </select>
          <select className="vt-timescrub-layer" data-vt-timescrub-step value={stepSec}
                  aria-label="Replay time step"
                  onChange={(e) => setStepSec(Number(e.target.value))}>
            {STEP_OPTIONS_SEC.map((o) => <option key={o.value} value={o.value}>{o.label} step</option>)}
          </select>
        </div>
      )}

      {isWindowMode && fixed && (
        <div className="vt-timescrub-cov-note" data-vt-timescrub-replaying style={{ display: "flex", gap: 8, alignItems: "center", justifyContent: "space-between" }}>
          <span>
            {replayLine(fixed)}
            {fixed.id && (fixed.kind === "aircraft" || fixed.kind === "vessels") && replay?.focusKey === `track:${fixed.id}` && (
              <span className="vt-timescrub-focus-line" data-vt-timescrub-focus-line>
                {focusTrackLine(fixed.kind, replay)}
              </span>
            )}
          </span>
          <button className="vt-timescrub-chip" data-vt-timescrub-replay-clear onClick={() => setFixed(null)}>Back to now</button>
        </div>
      )}

      {/* disruption overlays ride the replay clock: one row of toggles, so a
          fourth or fifth overlay never crowds the header */}
      {isWindowMode && (
        <div className="vt-timescrub-overlays" data-vt-timescrub-overlays role="group" aria-label="Overlays on the replay clock">
          <span className="vt-timescrub-overlays-label">On the clock</span>
          <button className="vt-timescrub-chip" data-vt-timescrub-gnss aria-pressed={gnssOn}
                  title="GPS interference: aircraft that reported no usable GPS position accuracy at the moment shown, from our archive"
                  onClick={() => setGnssOn((v) => !v)}>
            <Satellite size={13} /> GPS
          </button>
          <button className="vt-timescrub-chip" data-vt-timescrub-tfr aria-pressed={tfrOn}
                  title="Flight restrictions: the FAA's list as our record held it at the moment shown"
                  onClick={() => setTfrOn((v) => !v)}>
            <ShieldAlert size={13} /> Restrictions
          </button>
          <button className="vt-timescrub-chip" data-vt-timescrub-grid aria-pressed={gridOn}
                  title="Power demand: US electricity demand by grid operator at the moment shown (EIA-930)"
                  onClick={() => setGridOn((v) => !v)}>
            <Zap size={13} /> Grid
          </button>
          <button className="vt-timescrub-chip" data-vt-timescrub-straits aria-pressed={straitsOn}
                  title="Strait crossings: ships crossing the lines of six straits at the moment shown, counted from our ship archive"
                  onClick={() => setStraitsOn((v) => !v)}>
            <Ship size={13} /> Straits
          </button>
        </div>
      )}

      <div className="vt-timescrub-date">
        {atLive ? "Now" : isWindowMode ? fmtAt(cursorIso) : fmtAt(atIso)}
      </div>

      <div className="vt-timescrub-controls">
        <button className="vt-timescrub-play" data-vt-timescrub-play
                aria-label={(isWindowMode ? winPlaying : playing) ? "Pause playback" : "Play playback"}
                aria-pressed={isWindowMode ? winPlaying : playing}
                disabled={isWindowMode ? !data : (hoursBack === 0 && !playing)}
                title={isWindowMode && atLive ? "Play the loaded window from its start" : undefined}
                onClick={() => {
                  if (isWindowMode) ctrlRef.current?.setPlaying(!winPlaying);
                  else setPlaying((v) => !v);
                }}>
          {(isWindowMode ? winPlaying : playing) ? <Pause size={16} /> : <Play size={16} />}
        </button>
        {isWindowMode ? (
          <input type="range" data-vt-timescrub-slider
                 min={fromSec} max={toSec} step={1}
                 value={Math.round(playhead?.target ?? toSec)}
                 disabled={!data}
                 aria-label="Replay time within the loaded window"
                 onChange={(e) => onCursor(Number(e.target.value))} />
        ) : (
          <input type="range" data-vt-timescrub-slider
                 min={0} max={maxHours} step={1}
                 value={sliderAt(hoursBack, maxHours)}
                 aria-label="Time shown, now at the right"
                 aria-valuetext={hoursBack === 0 ? "Now" : `${hoursBack} hours ago`}
                 onChange={(e) => setHoursBack(sliderAt(Number(e.target.value), maxHours))}
                 onMouseUp={commit} onTouchEnd={commit} onKeyUp={commit} />
        )}
      </div>

      {isWindowMode && manifest && (
        <div className="vt-timescrub-coverage" data-vt-timescrub-coverage>
          {manifest.layers.map((l) => (
            <div key={l.layer} className="vt-timescrub-cov-row" data-vt-timescrub-cov-row={l.layer}>
              <span className="vt-timescrub-cov-label">{coverageRowLabel(l)}</span>
              <div className="vt-timescrub-cov-bar" role="img"
                   aria-label={coverageLine(l, manifest.window) ?? `${coverageRowLabel(l)}: recorded through the whole window`}>
                {coverageSegments(l, manifest.window.from, manifest.window.to).map((g) => (
                  <span key={`${g.state}-${g.from}`} className={`vt-timescrub-cov-seg vt-cov-${g.state}`}
                        style={{ left: `${g.left}%`, width: `${g.width}%` }}
                        title={`${g.state === "held" ? "recorded" : g.state === "expired" ? "past the replay retention" : "nothing recorded"}: ${fmtDateTime(g.from * 1000)} to ${fmtDateTime(g.to * 1000)}`} />
                ))}
              </div>
            </div>
          ))}
          {manifest.layers.map((l) => coverageLine(l, manifest.window)).filter((t): t is string => !!t).map((t) => (
            <div key={t} className="vt-timescrub-cov-note" data-vt-timescrub-cov-note>{t}</div>
          ))}
        </div>
      )}

      {isWindowMode && gnssOn && (
        <div className="vt-timescrub-gnss" data-vt-timescrub-gnss-panel>
          <div className="vt-timescrub-gnss-line" data-vt-timescrub-gnss-status>
            {gnss?.error ? <span className="vt-timescrub-error">GPS integrity: {gnss.error}</span>
              : gnssStatusLine(gnss?.data ?? null, gnss?.playheadSec || playhead?.value || Math.floor(nowRef.current / 1000), !!gnss?.loading)}
          </div>
          <div className="vt-timescrub-gnss-legend" data-vt-timescrub-gnss-legend>
            {(["high", "mid", "low", "thin"] as GnssClass[]).map((c) => (
              <span key={c}><i style={{ background: GNSS_CLASS_COLOR[c] }} />{GNSS_CLASS_LABEL[c]}</span>
            ))}
          </div>
          <div className="vt-timescrub-cov-note">
            Counts from our aircraft archive in the 15 minutes before the moment shown; broadcast positions only. A count, not proof of jamming.
          </div>
        </div>
      )}

      {isWindowMode && tfrOn && (
        <div className="vt-timescrub-gnss" data-vt-timescrub-tfr-panel>
          <div className="vt-timescrub-gnss-line" data-vt-timescrub-tfr-status>
            {tfr?.error ? <span className="vt-timescrub-error">Flight restrictions: {tfr.error}</span>
              : tfrStatusLine(tfr?.data ?? null, tfr?.playheadSec || playhead?.value || Math.floor(nowRef.current / 1000), !!tfr?.loading)}
          </div>
          {tfr?.data?.status === "ok" && tfr.data.restrictions.length > 0 && (
            <div className="vt-timescrub-gnss-legend" data-vt-timescrub-tfr-legend>
              {RESTRICTION_KIND_ORDER.filter((k) => tfr.data!.restrictions.some((r) => r.rings && tfrKind(r) === k)).map((k) => (
                <span key={k}><i style={{ background: RESTRICTION_KIND_COLOR[k] }} />{RESTRICTION_KIND_LABEL[k]}</span>
              ))}
            </div>
          )}
          <div className="vt-timescrub-cov-note">
            Our record of the FAA's list (tfr.faa.gov), read every 30 minutes since 2026-11-22. US only; not for flight planning.
          </div>
        </div>
      )}

      {isWindowMode && gridOn && (
        <div className="vt-timescrub-gnss" data-vt-timescrub-grid-panel>
          <div className="vt-timescrub-gnss-line" data-vt-timescrub-grid-status>
            {grid?.error ? <span className="vt-timescrub-error">Grid demand: {grid.error}</span> : gridStatusLine(grid?.data ?? null, !!grid?.loading)}
          </div>
          {grid?.data && grid.data.status !== "not_recorded" && (
            <ul className="vt-timescrub-grid-list" data-vt-timescrub-grid-list>
              {grid.data.regions.map((r) => (
                <li key={r.respondent} className={r.status === "ok" ? undefined : "vt-timescrub-grid-stale"}>
                  {gridRegionLine(r, grid.playheadSec || playhead?.value || grid.data!.at, grid.data!.at)}
                </li>
              ))}
            </ul>
          )}
          <div className="vt-timescrub-cov-note">
            EIA-930 hourly demand as our archive first received it (EIA revises later), against the same hour 24 h earlier. No forecast: the archived day-ahead forecast is incomplete. Balancing authorities are not drawn on the map.
          </div>
        </div>
      )}

      {isWindowMode && straitsOn && (
        <div className="vt-timescrub-gnss" data-vt-timescrub-straits-panel>
          <div className="vt-timescrub-gnss-line" data-vt-timescrub-straits-status>
            {straits?.error ? <span className="vt-timescrub-error">Strait crossings: {straits.error}</span> : straitsStatusLine(straits?.data ?? null, !!straits?.loading)}
          </div>
          {straits?.data && (
            <ul className="vt-timescrub-grid-list" data-vt-timescrub-straits-list>
              {straits.data.gates.map((g) => (
                <li key={g.id} data-vt-strait={g.id} className={g.traffic_reading ? undefined : "vt-timescrub-grid-stale"}>
                  {straitLine(g, straits.playheadSec || playhead?.value || straits.data!.at, straits.data!.at)}
                </li>
              ))}
            </ul>
          )}
          <div className="vt-timescrub-gnss-legend" data-vt-timescrub-straits-legend>
            {(["covered", "partial", "thin"] as const).map((c) => (
              <span key={c}><i style={{ background: COVERAGE_COLOR[c] }} />{COVERAGE_LABEL[c]}</span>
            ))}
            {straits?.data?.gates.some((g) => g.under_review) && (
              <span key="review"><i style={{ background: UNDER_REVIEW_COLOR }} />{UNDER_REVIEW_LABEL}</span>
            )}
          </div>
          <div className="vt-timescrub-cov-note" data-vt-timescrub-straits-source>
            Distinct vessels crossing each line in our terrestrial AIS archive, per hour; raw counts, not official transits. Coverage is the share of hours in the last 7 days with at least two vessels seen on EACH side of the line. Gate lines: {straits?.data?.source ?? "IHO S-23 (1953); digitized by Sieger 2012, doi:10.1594/PANGAEA.777975, CC BY 3.0"}.
          </div>
        </div>
      )}

      <div className="vt-timescrub-status" role="status" aria-live="polite">
        {isWindowMode && replay?.loading && !data && "Loading…"}
        {isWindowMode && replay?.error && <span className="vt-timescrub-error">{replay.error}{data ? " — showing the previous read" : ""}</span>}
        {isWindowMode && !replay?.error && data && (
          <>
            {isWorld
              ? worldCountsText([data, ...followerData].map((d, i) => d && kinds[i] ? { kind: kinds[i], shown: d.hexes.length, seen: d.hexes_seen } : null))
              : <>{data.hexes.length} {data.kind === "vessels" ? "vessels" : "aircraft"}{data.hexes_seen > data.hexes.length && ` (of ${data.hexes_seen})`}</>} in view
            {" · "}{data.step_sec === 0 ? "every recorded position" : `one position each ${data.step_sec / 60} min`}
            {lod && lod.tracks > 0 && ` · ${lod.full} drawn with their height, ${lod.thin} as lines, ${lod.headOnly} as points`}
            {" · "}{ageText(replay?.fetchedAtMs ?? null, nowTick)}{replay?.loading && " · updating view…"}
            {data.note && ` · ${data.note}`}
          </>
        )}
        {!isWindowMode && loading && "Loading…"}
        {!loading && !isWindowMode && error && <span className="vt-timescrub-error">{error}</span>}
        {!loading && !isWindowMode && !error && snap && (
          <>
            {snap.count} point{snap.count === 1 ? "" : "s"}
            {snap.capped && " (the most we show at once)"}
            {snap.viewport_filtered && snap.count_dropped_offscreen > 0 && ` · ${snap.count_dropped_offscreen} off-screen`}
            {" · "}{snap.provenance}
          </>
        )}
      </div>

      {isWindowMode && hasAircraft && data && (
        <div className="vt-timescrub-ca" data-vt-timescrub-ca>
          <button className="vt-timescrub-ca-head" data-vt-timescrub-ca-toggle
                  aria-expanded={caExpanded}
                  onClick={() => setCaOpen((v) => !v)}>
            <span><AlertTriangle size={13} /> Close approaches</span>
            <span className="vt-timescrub-ca-count">
              {caMeta ? `${caMeta.found}${caMeta.capped ? ` (top ${caMeta.returned})` : ""}` : approaches.length}
              {caExpanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            </span>
          </button>
          {!caExpanded ? null : approaches.length === 0 ? (
            <div className="vt-timescrub-ca-empty">
              {caMeta
                ? `None below 5 nm / 1,000 ft among ${caMeta.evaluated_hexes} aircraft in this window and view${caMeta.partial_scan ? " (partial scan — see note)" : ""}.`
                : "Close-approach scan unavailable for this read."}
            </div>
          ) : (
            <ul className="vt-timescrub-ca-list" data-vt-timescrub-ca-list>
              {approaches.map((ca) => {
                const k = approachKey(ca);
                const on = focusKey === k;
                return (
                  <li key={k}>
                    <button className="vt-timescrub-ca-row" aria-pressed={on}
                            title={`${confidenceText(ca.confidence)}. ${ca.basis}`}
                            onClick={() => ctrlRef.current?.focusApproach(on ? null : ca)}>
                      <span className="vt-ca-time">{fmtUtcTime(ca.t)}</span>
                      <span className="vt-ca-pair">{sideLabel(ca.a, ca.ca)} ↔ {sideLabel(ca.b, ca.cb)}</span>
                      <span className="vt-ca-sep">{fmtSeparation(ca.horizNm, ca.vertFt)}</span>
                      <span className={`vt-ca-conf vt-ca-conf-${ca.confidence}`}>{ca.confidence}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
          {caExpanded && focusKey && (
            <div className="vt-timescrub-ca-focus">
              <span>
                {replay?.focusFullRes === "loading" && "Loading the complete tracks of both…"}
                {replay?.focusFullRes === "ok" && "Both shown with every recorded position; other aircraft dimmed."}
                {replay?.focusFullRes === "failed" && "The complete tracks are unavailable — showing the simplified ones."}
              </span>
              <button onClick={() => ctrlRef.current?.focusApproach(null)}>Show all</button>
            </div>
          )}
          {caExpanded && (
            <div className="vt-timescrub-ca-basis">
              Separation below 5 nm / 1,000 ft per our recorded ADS-B data — not an official loss-of-separation report.
              En-route minima; terminal, parallel-approach, formation and same-airport traffic is routinely closer by design.
              Map readouts marked ≈ are live interpolations; the listed value is the minimum on archived fixes.
            </div>
          )}
        </div>
      )}

      <div className="vt-timescrub-note">
        {isWindowMode
          ? (isWorld ? "Planes and ships play on one clock. " : "") + (manifest ? "The bars under the slider show the hours our archive recorded anywhere in the world; gaps are hours with nothing recorded. " : "") + "Historical replay from our own archive — not live. The replay follows your view (pan, tilt, zoom) and loads again only when you leave the loaded area; markers move in straight lines between real recorded positions and never across a gap. Dated imagery layers (night lights, NDVI, soil moisture…) follow this clock to their nearest available day."
          : <>Historical replay from our own archive — not live. Window: last {Math.round(maxHours / 24)} days.
             Dated imagery layers (night lights, NDVI, soil moisture…) follow this clock to their nearest available day.</>}
      </div>
    </div>
  );
}
