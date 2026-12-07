// STRAIT CROSSINGS ON THE TIME MACHINE CLOCK (World Replay; chokepoints PR
// 2). A follower of the replay leader's playhead (the same `clock` the ships
// controller and the GPS / flight restriction / grid followers use).
//
// What it shows: each of six IHO S-23 strait limit lines, styled by our own
// receiver coverage there, and per strait the vessels that crossed it in the
// hour the playhead falls in and in the 24 hours to it, from the server's
// crossings record (server/replayChokepoints.ts). THE HONESTY RULE: where
// coverage is thin, a count is not traffic — the panel says "no receiver
// coverage" and shows the count only as vessels seen; a zero there is never
// "closed". Gate lines: IHO S-23 (1953); digitized by Sieger 2012,
// doi:10.1594/PANGAEA.777975, CC BY 3.0 (shown in the legend).
//
// Law I: no map.on(...); the playhead is polled in the frameCore loop, the
// read decided in STREAM, the source swapped in RENDER, the fade a lerp.
// Law IV: maxFeatures/vramBudget declared; dispose() removes everything.
// Law V: each strait's hour states its age at the playhead.

import type maplibregl from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";

export const maxFeatures = 6;
export const vramBudget = 1;
export const STRAITS_SOURCE_ID = "replay-straits";
export const STRAITS_LINE_ID = "replay-straits-line";
/** thin / unknown straits: a dashed layer (line-dasharray cannot be data-driven) */
export const STRAITS_DASH_ID = "replay-straits-dash";
export const STRAITS_BUCKET_SEC = 3600;
const MIN_FETCH_INTERVAL_MS = 400;
const CACHE_MAX = 96;
const FADE_HALF_LIFE_MS = 60;

export type CoverageClass = "thin" | "partial" | "covered" | "unknown";
export interface StraitReading {
  id: string;
  name: string;
  s23: string;
  line: [[number, number], [number, number]];
  seas: [string, string];
  status: "ok" | "no_vessel_data" | "not_recorded";
  hour: { crossings: number; dir: Record<string, number>; class: Record<string, number>; vessels_seen: number; carry: boolean } | null;
  why_no_data: string | null;
  last24h: { crossings: number; hours_counted: number; hours_no_data: number; hours_not_recorded: number; floor: boolean };
  coverage: { cls: CoverageClass; share: number | null; hours: number };
  traffic_reading: boolean;
  /** why this gate's count is under review (the gate table), or null */
  under_review?: string | null;
  age_sec: number | null;
}
export interface StraitsAtAnswer {
  kind: "raw";
  layer: "chokepoints";
  at: number;
  hour: string;
  gates: StraitReading[];
  left_out: Array<{ name: string; why: string }>;
  source: string;
  counts_source: string;
  basis: string;
}

export function asStraitsAnswer(d: unknown): StraitsAtAnswer | null {
  if (!d || typeof d !== "object") return null;
  const a = d as Partial<StraitsAtAnswer>;
  if (a.layer !== "chokepoints" || !Array.isArray(a.gates) || typeof a.at !== "number" || typeof a.source !== "string") return null;
  return a as StraitsAtAnswer;
}

export function straitsUrl(atSec: number): string {
  return `/api/data/replay/chokepoints?at=${Math.floor(atSec / STRAITS_BUCKET_SEC) * STRAITS_BUCKET_SEC}`;
}

export const COVERAGE_COLOR: Record<CoverageClass, string> = {
  // the GPS layer's palette: green = receivers see the strait, amber = partly, grey = they do not
  covered: "#2f9e6a", partial: "#e0a526", thin: "#8a8f98", unknown: "#8a8f98",
};
/** a gate under review is drawn like a thin one: grey and dashed, never as a counted lane */
export const UNDER_REVIEW_COLOR = "#8a8f98";
export const UNDER_REVIEW_LABEL = "count under review: not shown as traffic";
export const COVERAGE_LABEL: Record<CoverageClass, string> = {
  covered: "receiver coverage: counts are traffic",
  partial: "partial coverage: counts are a floor",
  thin: "no receiver coverage: a zero is not a closure",
  unknown: "coverage unknown (no recorded hours)",
};

export function straitsFeatures(a: StraitsAtAnswer | null): GeoJSON.FeatureCollection {
  return {
    type: "FeatureCollection",
    features: (a?.gates ?? []).slice(0, maxFeatures).map((g) => ({
      type: "Feature",
      geometry: { type: "LineString", coordinates: g.line },
      properties: g.under_review
        ? { id: g.id, cls: "review", color: UNDER_REVIEW_COLOR, dashed: 1 }
        : { id: g.id, cls: g.coverage.cls, color: COVERAGE_COLOR[g.coverage.cls], dashed: g.traffic_reading ? 0 : 1 },
    })),
  };
}

const ageWords = (sec: number) => (sec < 5400 ? `${Math.max(0, Math.round(sec / 60))} min` : `${(sec / 3600).toFixed(1)} h`);

/** One strait's line, in plain words; a thin strait never reads as traffic. */
export function straitLine(g: StraitReading, playheadSec: number, answerAt: number): string {
  if (g.status === "not_recorded") return `${g.name}: not in the record for this hour.`;
  if (g.status === "no_vessel_data") return `${g.name}: no vessel data for this hour${g.why_no_data ? ` (${g.why_no_data.replace(/_/g, " ")})` : ""}.`;
  const h = g.hour!;
  const hourStart = Math.floor(answerAt / 3600) * 3600;
  const age = ` · hour ${new Date(hourStart * 1000).toISOString().slice(11, 13)} UTC, ${ageWords(playheadSec - hourStart)} before the playhead`;
  if (g.under_review) {
    return `${g.name}: count under review (${g.under_review}). ${h.vessels_seen} vessel${h.vessels_seen === 1 ? "" : "s"} seen this hour${age}.`;
  }
  if (!g.traffic_reading) {
    return `${g.name}: no receiver coverage. ${h.vessels_seen} vessel${h.vessels_seen === 1 ? "" : "s"} seen this hour${age}.`;
  }
  const into = Object.entries(h.dir).filter(([, n]) => n > 0).map(([sea, n]) => `${n} into ${sea}`).join(", ");
  const floor = g.coverage.cls === "partial" || !h.carry ? "at least " : "";
  const day = `${g.last24h.floor ? "at least " : ""}${g.last24h.crossings} in the 24 h to this hour`;
  return `${g.name}: ${floor}${h.crossings} crossed this hour${into ? ` (${into})` : ""} · ${day}${age}.`;
}

export function straitsStatusLine(a: StraitsAtAnswer | null, loading: boolean): string {
  if (!a) return loading ? "Strait crossings: reading the record…" : "Strait crossings: no read yet.";
  const traffic = a.gates.filter((g) => g.traffic_reading).length;
  const review = a.gates.filter((g) => g.under_review).length;
  return `Strait crossings, hour ${a.hour.slice(11)} UTC: ${traffic} of ${a.gates.length} straits have receiver coverage${review ? ` (${review} under review)` : ""}. Raw counts from our AIS archive, not official transits.`;
}

export interface StraitsFollowerState { data: StraitsAtAnswer | null; loading: boolean; error: string | null; playheadSec: number }
type FetchLike = (url: string, init?: { signal?: AbortSignal }) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

export class StraitsReplayFollower {
  private readonly map: maplibregl.Map;
  private readonly loop: FrameLoop;
  private readonly clock: () => { value: number; target: number };
  private readonly onState: (s: StraitsFollowerState) => void;
  private readonly fetchImpl: FetchLike;
  private readonly unregister: Array<() => void> = [];
  private readonly cache = new Map<string, StraitsAtAnswer>();
  private state: StraitsFollowerState = { data: null, loading: false, error: null, playheadSec: 0 };
  private ac: AbortController | null = null;
  private fetchedBucket: number | null = null;
  private inFlight = false;
  private lastFetchAt = 0;
  private pending: StraitsAtAnswer | null | undefined = undefined;
  private opacity = 0;
  private lastReportAt = 0;
  private disposed = false;
  renderRetries = 0;
  lastRenderError: string | null = null;

  constructor(opts: { map: maplibregl.Map; clock: () => { value: number; target: number }; onState: (s: StraitsFollowerState) => void; fetchImpl?: FetchLike; loop?: FrameLoop }) {
    this.map = opts.map;
    this.clock = opts.clock;
    this.onState = opts.onState;
    this.fetchImpl = opts.fetchImpl ?? ((u, i) => fetch(u, i));
    this.loop = opts.loop ?? frameCore();
    this.unregister.push(
      this.loop.register((_dt, now) => this.streamTick(now), PRIORITY.STREAM, { label: "straitsReplay.stream" }),
      this.loop.register((dt) => this.renderTick(dt), PRIORITY.RENDER, { label: "straitsReplay.render" }),
      registerLayer({ id: STRAITS_LINE_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  private patch(p: Partial<StraitsFollowerState>): void { this.state = { ...this.state, ...p }; this.onState(this.state); }

  private streamTick(now: number): void {
    if (this.disposed) return;
    const playhead = this.clock().value;
    const bucket = Math.floor(playhead / STRAITS_BUCKET_SEC) * STRAITS_BUCKET_SEC;
    if (now - this.lastReportAt > 1000) { this.lastReportAt = now; this.patch({ playheadSec: playhead }); }
    if (bucket === this.fetchedBucket || this.inFlight || now - this.lastFetchAt < MIN_FETCH_INTERVAL_MS) return;
    const url = straitsUrl(bucket);
    const hit = this.cache.get(url);
    if (hit) { this.fetchedBucket = bucket; this.pending = hit; this.patch({ data: hit, error: null }); return; }
    this.lastFetchAt = now;
    this.inFlight = true;
    const ac = new AbortController();
    this.ac = ac;
    this.patch({ loading: true });
    this.fetchImpl(url, { signal: ac.signal })
      .then(async (r) => ({ ok: r.ok, status: r.status, d: await r.json() }))
      .then(({ ok, status, d }) => {
        if (this.disposed || ac.signal.aborted) return;
        this.inFlight = false;
        this.fetchedBucket = bucket;
        const a = ok ? asStraitsAnswer(d) : null;
        if (!a) {
          const err = (d && typeof d === "object" && "error" in d && typeof (d as { error: unknown }).error === "string") ? (d as { error: string }).error : `request failed (${status})`;
          this.pending = null;
          this.patch({ loading: false, error: err, data: null });
          return;
        }
        this.cache.set(url, a);
        while (this.cache.size > CACHE_MAX) this.cache.delete(this.cache.keys().next().value as string);
        this.pending = a;
        this.patch({ loading: false, error: null, data: a });
      })
      .catch((e: unknown) => {
        if (this.disposed || ac.signal.aborted) return;
        this.inFlight = false;
        this.patch({ loading: false, error: e instanceof Error ? e.message : "network error" });
      });
  }

  private renderTick(dt: number): void {
    if (this.disposed) return;
    const m = this.map;
    try {
      if (this.pending !== undefined) {
        const fc = straitsFeatures(this.pending);
        const src = m.getSource(STRAITS_SOURCE_ID) as maplibregl.GeoJSONSource | undefined;
        if (src) src.setData(fc);
        else {
          m.addSource(STRAITS_SOURCE_ID, { type: "geojson", data: fc });
          m.addLayer({
            id: STRAITS_LINE_ID, type: "line", source: STRAITS_SOURCE_ID, filter: ["==", ["get", "dashed"], 0],
            paint: { "line-color": ["get", "color"], "line-width": 4, "line-opacity": 0 },
          });
          // a thin or unknown strait is drawn dashed: never as a solid "open" lane
          m.addLayer({
            id: STRAITS_DASH_ID, type: "line", source: STRAITS_SOURCE_ID, filter: ["==", ["get", "dashed"], 1],
            paint: { "line-color": ["get", "color"], "line-width": 3, "line-opacity": 0, "line-dasharray": [1.5, 1.5] },
          });
          this.opacity = 0;
        }
        this.pending = undefined;
      }
      if (m.getLayer(STRAITS_LINE_ID) && Math.abs(this.opacity - 1) > 0.004) {
        this.opacity = lerpTowards(this.opacity, 1, FADE_HALF_LIFE_MS, dt);
        m.setPaintProperty(STRAITS_LINE_ID, "line-opacity", this.opacity);
        m.setPaintProperty(STRAITS_DASH_ID, "line-opacity", this.opacity);
      }
    } catch (e: unknown) {
      this.renderRetries++;
      this.lastRenderError = e instanceof Error ? e.message : String(e);
    }
  }

  getState(): StraitsFollowerState { return this.state; }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.ac?.abort();
    for (const u of this.unregister.splice(0)) u();
    try {
      if (this.map.getLayer(STRAITS_DASH_ID)) this.map.removeLayer(STRAITS_DASH_ID);
      if (this.map.getLayer(STRAITS_LINE_ID)) this.map.removeLayer(STRAITS_LINE_ID);
      if (this.map.getSource(STRAITS_SOURCE_ID)) this.map.removeSource(STRAITS_SOURCE_ID);
    } catch (e: unknown) {
      this.lastRenderError = e instanceof Error ? e.message : String(e);
    }
    this.cache.clear();
  }
}
