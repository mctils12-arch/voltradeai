// FLIGHT RESTRICTIONS ON THE TIME MACHINE CLOCK (World Replay, Part B step 2,
// layer 2 of 4). A follower of the replay leader's playhead (the same
// `clock` the ships controller and the GPS integrity follower use): it never
// owns a playhead of its own.
//
// What it draws: the US flight restrictions the FAA's public list held at our
// last read at or before the playhead, with the FAA's own outlines, from the
// server's record of that list (server/replayTfr.ts). Colored by the rule the
// FAA's detail file names, with the live layer's palette and words
// (lib/air/flightRestrictions.ts), so a replayed restriction reads like a
// live one. Before the record began, on an unrecorded day or inside a gap in
// the record, nothing is drawn and the panel says which.
//
// Law I: no map.on(...). The playhead is polled in the one frameCore loop; a
// read is decided in STREAM, its answer stored, the source swapped in
// RENDER. The fade on first show is a lerp. Law IV: maxFeatures and
// vramBudget are declared; dispose() unregisters, aborts, removes both
// layers and the source, and leaves the live registry. Law V: the age of
// the record's read at the playhead is stated.

import type maplibregl from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { restrictionKind, RESTRICTION_KIND_COLOR, type RestrictionKind } from "../air/flightRestrictions.ts";
import { fmtDateTime } from "../timeDisplay.ts";

/** the server's cap (server/replayTfr.ts TFR_MAX_RESTRICTIONS) */
export const maxFeatures = 300;
export const vramBudget = 2;

export const TFR_SOURCE_ID = "replay-tfr";
export const TFR_FILL_ID = "replay-tfr-fill";
export const TFR_LINE_ID = "replay-tfr-line";
export const TFR_BUCKET_SEC = 60;
const FILL_OPACITY = 0.18;
const FADE_HALF_LIFE_MS = 60;
const MIN_FETCH_INTERVAL_MS = 400;
const CACHE_MAX = 64;
/** US restrictions only: the whole world is one cheap read */
const WORLD = "-180,-90,180,90";

export interface TfrRestriction {
  notice: string;
  citation: string;
  list: { type: string | null; facility: string | null; state: string | null; description: string | null };
  listed_seen: number | null;
  listed_after: number | null;
  already_listed_at_record_start: boolean;
  published_start: number | null;
  published_end: number | null;
  rule: string | null;
  rings: Array<Array<[number, number]>> | null;
}

export interface TfrAtAnswer {
  kind: "raw";
  layer: "tfr";
  at: number;
  status: "ok" | "before_record" | "not_recorded" | "gap";
  record_started_at: number | null;
  complete: boolean;
  restrictions: TfrRestriction[];
  listed_total: number;
  with_outline: number;
  without_outline: number;
  outside_view: number;
  capped: boolean;
  last_read: number | null;
  age_sec: number | null;
  age_max_sec: number | null;
  gap: { from: number; to: number | null } | null;
  note: string;
  basis: string;
}

export function asTfrAnswer(d: unknown): TfrAtAnswer | null {
  if (!d || typeof d !== "object") return null;
  const a = d as Partial<TfrAtAnswer>;
  if (a.layer !== "tfr" || !Array.isArray(a.restrictions) || typeof a.at !== "number" || typeof a.status !== "string") return null;
  return a as TfrAtAnswer;
}

export function tfrUrl(atSec: number): string {
  return `/api/data/replay/tfr?at=${Math.floor(atSec / TFR_BUCKET_SEC) * TFR_BUCKET_SEC}&bbox=${encodeURIComponent(WORLD)}`;
}

/** the live layer's kind, read from the rule the FAA's detail file names */
export function tfrKind(r: TfrRestriction): RestrictionKind {
  return restrictionKind(r.rule, null);
}

/** restrictions → one polygon per outlined area, carrying its kind and notice */
export function tfrFeatures(a: TfrAtAnswer | null): GeoJSON.FeatureCollection {
  const features: GeoJSON.Feature[] = [];
  if (a && a.status === "ok") {
    for (const r of a.restrictions.slice(0, maxFeatures)) {
      if (!r.rings) continue;
      const kind = tfrKind(r);
      for (const ring of r.rings) {
        features.push({
          type: "Feature",
          geometry: { type: "Polygon", coordinates: [ring] },
          properties: { notice: r.notice, kind, color: RESTRICTION_KIND_COLOR[kind] },
        });
      }
    }
  }
  return { type: "FeatureCollection", features };
}

const hhmm = (s: number) => fmtDateTime(s * 1000); // the site-wide Local / Zulu setting (lib/timeDisplay.ts)
function fmtAge(sec: number): string {
  if (sec < 90) return `${Math.max(0, Math.round(sec))} s`;
  if (sec < 5400) return `${Math.round(sec / 60)} min`;
  return `${(sec / 3600).toFixed(1)} h`;
}

/** Law V: what the drawn restrictions are and how old the record's read is at the playhead */
export function tfrStatusLine(a: TfrAtAnswer | null, playheadSec: number, loading: boolean): string {
  if (!a) return loading ? "Flight restrictions: reading the record…" : "Flight restrictions: no read yet.";
  if (a.status === "before_record") {
    return a.record_started_at
      ? `Flight restrictions: our record of the FAA's list began ${hhmm(a.record_started_at)}, after this time, so nothing is shown.`
      : "Flight restrictions: this server holds no record of the FAA's list yet.";
  }
  if (a.status === "not_recorded") return "Flight restrictions: the FAA's list was not recorded on this day, so nothing is shown.";
  if (a.status === "gap") {
    return `Flight restrictions: the record has a gap here (no read from ${a.gap ? hhmm(a.gap.from) : "?"}` +
      `${a.gap?.to ? ` to ${hhmm(a.gap.to)}` : ""}), so nothing is shown.`;
  }
  const drawn = a.restrictions.filter((r) => r.rings).length;
  const named = a.restrictions.length - drawn;
  const age = a.last_read === null ? "" : ` · last change in the record ${fmtAge(playheadSec - a.last_read)} before the playhead; reads every 30 min`;
  const behind = Math.abs(playheadSec - a.at) >= TFR_BUCKET_SEC ? " · catching up to the playhead" : "";
  return `Flight restrictions: ${a.listed_total} on the FAA's list, ${drawn} drawn` +
    (named ? `, ${named} without a published outline` : "") +
    (a.outside_view ? `, ${a.outside_view} outside this read` : "") + age + behind;
}

export interface TfrFollowerState {
  data: TfrAtAnswer | null;
  loading: boolean;
  error: string | null;
  playheadSec: number;
}

type FetchLike = (url: string, init?: { signal?: AbortSignal }) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

export class TfrReplayFollower {
  private readonly map: maplibregl.Map;
  private readonly loop: FrameLoop;
  private readonly clock: () => { value: number; target: number };
  private readonly onState: (s: TfrFollowerState) => void;
  private readonly fetchImpl: FetchLike;
  private readonly unregister: Array<() => void> = [];
  private readonly cache = new Map<string, TfrAtAnswer>();
  private state: TfrFollowerState = { data: null, loading: false, error: null, playheadSec: 0 };
  private ac: AbortController | null = null;
  private fetchedBucket: number | null = null;
  private inFlight = false;
  private lastFetchAt = 0;
  private pending: TfrAtAnswer | null | undefined = undefined;
  private opacity = 0;
  private lastReportAt = 0;
  private disposed = false;
  /** frames whose source swap threw (style not ready) and was retried */
  renderRetries = 0;
  lastRenderError: string | null = null;

  constructor(opts: {
    map: maplibregl.Map;
    clock: () => { value: number; target: number };
    onState: (s: TfrFollowerState) => void;
    fetchImpl?: FetchLike;
    loop?: FrameLoop;
  }) {
    this.map = opts.map;
    this.clock = opts.clock;
    this.onState = opts.onState;
    this.fetchImpl = opts.fetchImpl ?? ((u, i) => fetch(u, i));
    this.loop = opts.loop ?? frameCore();
    this.unregister.push(
      this.loop.register((_dt, now) => this.streamTick(now), PRIORITY.STREAM, { label: "tfrReplay.stream" }),
      this.loop.register((dt) => this.renderTick(dt), PRIORITY.RENDER, { label: "tfrReplay.render" }),
      registerLayer({ id: TFR_FILL_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  private patch(p: Partial<TfrFollowerState>): void {
    this.state = { ...this.state, ...p };
    this.onState(this.state);
  }

  /** STREAM: a new playhead minute → (maybe) one abortable read */
  private streamTick(now: number): void {
    if (this.disposed) return;
    const playhead = this.clock().value;
    const bucket = Math.floor(playhead / TFR_BUCKET_SEC) * TFR_BUCKET_SEC;
    if (now - this.lastReportAt > 1000) { this.lastReportAt = now; this.patch({ playheadSec: playhead }); }
    if (bucket === this.fetchedBucket || this.inFlight) return;
    if (now - this.lastFetchAt < MIN_FETCH_INTERVAL_MS) return;
    const url = tfrUrl(bucket);
    const hit = this.cache.get(url);
    if (hit) {
      this.fetchedBucket = bucket;
      this.pending = hit;
      this.patch({ data: hit, error: null });
      return;
    }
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
        const a = ok ? asTfrAnswer(d) : null;
        if (!a) {
          const err = (d && typeof d === "object" && "error" in d && typeof (d as { error: unknown }).error === "string")
            ? (d as { error: string }).error : `request failed (${status})`;
          this.pending = null; // another time's restrictions never stay up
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

  /** RENDER: swap in a landed answer; fade toward the target opacity */
  private renderTick(dt: number): void {
    if (this.disposed) return;
    const m = this.map;
    try {
      if (this.pending !== undefined) {
        const fc = tfrFeatures(this.pending);
        const src = m.getSource(TFR_SOURCE_ID) as maplibregl.GeoJSONSource | undefined;
        if (src) src.setData(fc);
        else {
          m.addSource(TFR_SOURCE_ID, { type: "geojson", data: fc });
          m.addLayer({ id: TFR_FILL_ID, type: "fill", source: TFR_SOURCE_ID, paint: { "fill-color": ["get", "color"], "fill-opacity": 0 } });
          m.addLayer({ id: TFR_LINE_ID, type: "line", source: TFR_SOURCE_ID, paint: { "line-color": ["get", "color"], "line-width": 1.5, "line-opacity": 0 } });
          this.opacity = 0;
        }
        this.pending = undefined;
      }
      if (m.getLayer(TFR_FILL_ID) && Math.abs(this.opacity - 1) > 0.004) {
        this.opacity = lerpTowards(this.opacity, 1, FADE_HALF_LIFE_MS, dt);
        m.setPaintProperty(TFR_FILL_ID, "fill-opacity", this.opacity * FILL_OPACITY);
        m.setPaintProperty(TFR_LINE_ID, "line-opacity", this.opacity);
      }
    } catch (e: unknown) {
      // style not ready yet: `pending` is kept, so the next frame retries
      this.renderRetries++;
      this.lastRenderError = e instanceof Error ? e.message : String(e);
    }
  }

  getState(): TfrFollowerState { return this.state; }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.ac?.abort();
    for (const u of this.unregister.splice(0)) u();
    try {
      if (this.map.getLayer(TFR_LINE_ID)) this.map.removeLayer(TFR_LINE_ID);
      if (this.map.getLayer(TFR_FILL_ID)) this.map.removeLayer(TFR_FILL_ID);
      if (this.map.getSource(TFR_SOURCE_ID)) this.map.removeSource(TFR_SOURCE_ID);
    } catch (e: unknown) {
      // the map was torn down first: nothing left to remove, but say so
      this.lastRenderError = e instanceof Error ? e.message : String(e);
    }
    this.cache.clear();
  }
}
