// GPS INTEGRITY ON THE TIME MACHINE CLOCK (World Replay, Part B step 2,
// layer 1 of 4). A follower of the replay leader's playhead, the same
// `clock` pattern the ships controller uses (fleetReplayController.ts):
// it never owns a playhead of its own, it reads the leader's every frame.
//
// What it draws: per grid cell, how many airborne aircraft broadcast a
// position with zero GPS integrity containment (NIC 0) in the span before
// the playhead, out of all that broadcast an integrity reading — counted by
// the server from our own aircraft archive (server/replayGnss.ts). RAW
// counts, not a jamming verdict; the cells are what the archive held at the
// playhead or nothing (a missing hour clears them, it never shows "now").
//
// Law I: no map.on(...) at all. The camera and the playhead are polled in
// the one frameCore loop; a fetch is decided in STREAM, its answer is only
// stored, and the source swap happens in RENDER. The fade on show/hide is a
// lerp toward a target. Law IV: maxFeatures (the server's cell cap) and
// vramBudget are declared; dispose() unregisters the frame callbacks, aborts
// the read, removes the layer and source and leaves the live registry.
// Law V: the age of the drawn cells is stated against the playhead.

import type maplibregl from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { cameraQueryBBox, needsRefetch, bboxParam, CameraTargetTracker, type BBox, type CameraPose } from "../air/replayCamera.ts";

/** the server's cell cap (server/replayGnss.ts GNSS_MAX_CELLS) */
export const maxFeatures = 4000;
/** a fill layer of at most maxFeatures quads: well under a megabyte */
export const vramBudget = 4;

export const GNSS_SOURCE_ID = "replay-gnss";
export const GNSS_FILL_ID = "replay-gnss-cells";
/** the server buckets the playhead to the minute; asking finer is waste */
export const GNSS_BUCKET_SEC = 60;
/** fewer aircraft than this in a cell: drawn as a thin sample, never colored */
export const GNSS_MIN_AIRCRAFT = 3;
/** the share of NIC 0 aircraft that splits the classes (gpsjam.org's bands) */
export const GNSS_MID_SHARE = 0.02;
export const GNSS_HIGH_SHARE = 0.1;
const FILL_OPACITY = 0.42;
const FADE_HALF_LIFE_MS = 60;
const MIN_FETCH_INTERVAL_MS = 400;
const CACHE_MAX = 48;

export type GnssCell = [number, number, number, number, number, number];

export interface GnssAtAnswer {
  kind: "raw";
  layer: "gnss";
  at: number;
  span_sec: number;
  from: number;
  bbox: [number, number, number, number];
  zoom: number;
  cell_deg: number;
  cells: GnssCell[];
  cells_total: number;
  capped: boolean;
  fixes: number;
  fixes_without_integrity: number;
  newest_fix: number | null;
  age_sec: number | null;
  hours: Array<{ hour: number; state: string }>;
  status: "ok" | "none" | "missing" | "expired";
  note: string;
  basis: string;
  generated_at: string;
}

/** the harness answers unknown routes with {}: only a real answer counts */
export function asGnssAnswer(d: unknown): GnssAtAnswer | null {
  if (!d || typeof d !== "object") return null;
  const a = d as Partial<GnssAtAnswer>;
  if (a.layer !== "gnss" || !Array.isArray(a.cells) || typeof a.at !== "number" || typeof a.status !== "string") return null;
  return a as GnssAtAnswer;
}

export function gnssUrl(atSec: number, box: BBox, zoom: number): string {
  return `/api/data/replay/gnss?at=${Math.floor(atSec / GNSS_BUCKET_SEC) * GNSS_BUCKET_SEC}` +
    `&bbox=${encodeURIComponent(serverBbox(box))}&zoom=${zoom.toFixed(2)}`;
}

/** the server's bbox wants lon in -180..180, lat in -90..90, w != e */
export function serverBbox(b: BBox): string {
  const wrap = (x: number) => ((((x + 180) % 360) + 360) % 360) - 180;
  if (b.e - b.w >= 360) return "-180,-90,180,90";
  const s = Math.max(-90, b.s), n = Math.min(90, b.n);
  let w = wrap(b.w), e = wrap(b.e);
  if (e === -180 && b.e > b.w) e = 180;
  if (w === e) { w = -180; e = 180; }
  return bboxParam({ w, s, e, n });
}

export type GnssClass = "low" | "mid" | "high" | "thin";

export function gnssCellClass(aircraft: number, aircraftNic0: number): GnssClass {
  if (aircraft < GNSS_MIN_AIRCRAFT) return "thin";
  const share = aircraftNic0 / aircraft;
  return share > GNSS_HIGH_SHARE ? "high" : share > GNSS_MID_SHARE ? "mid" : "low";
}

export const GNSS_CLASS_COLOR: Record<GnssClass, string> = {
  low: "#2f9e6a",
  mid: "#e0a526",
  high: "#e5484d",
  thin: "#8a8f98",
};

export const GNSS_CLASS_LABEL: Record<GnssClass, string> = {
  low: `under ${GNSS_MID_SHARE * 100}% of aircraft without GPS accuracy`,
  mid: `${GNSS_MID_SHARE * 100}-${GNSS_HIGH_SHARE * 100}% without it`,
  high: `over ${GNSS_HIGH_SHARE * 100}% without it`,
  thin: `fewer than ${GNSS_MIN_AIRCRAFT} aircraft (no share shown)`,
};

/** cells → polygons, one per cell, carrying its class and counts */
export function gnssFeatures(a: GnssAtAnswer | null): GeoJSON.FeatureCollection {
  const features: GeoJSON.Feature[] = [];
  if (a) {
    const d = a.cell_deg;
    for (const [s, w, , , ac, acz] of a.cells.slice(0, maxFeatures)) {
      const n = Math.min(90, s + d), e = w + d;
      features.push({
        type: "Feature",
        geometry: { type: "Polygon", coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] },
        properties: { cls: gnssCellClass(ac, acz), aircraft: ac, nic0: acz },
      });
    }
  }
  return { type: "FeatureCollection", features };
}

function fmtAge(sec: number): string {
  if (sec < 90) return `${Math.max(0, Math.round(sec))} s`;
  if (sec < 5400) return `${Math.round(sec / 60)} min`;
  return `${(sec / 3600).toFixed(1)} h`;
}

/** Law V: one line saying what the drawn cells are and how old they are at
 *  the playhead. `playheadSec` is where the leader is now; the drawn answer
 *  may be a bucket behind while the next read is in flight. */
export function gnssStatusLine(a: GnssAtAnswer | null, playheadSec: number, loading: boolean): string {
  if (!a) return loading ? "GPS integrity: reading the archive…" : "GPS integrity: no read yet.";
  if (a.status === "expired") return "GPS integrity: this time is past the aircraft archive's replay retention, so nothing is shown.";
  if (a.status === "missing") return "GPS integrity: the archive recorded no aircraft at this time, so nothing is shown.";
  if (a.status === "none") return "GPS integrity: no airborne aircraft broadcast an integrity reading in this view before this time.";
  const flagged = a.cells.filter(([, , , , ac, acz]) => gnssCellClass(ac, acz) === "high").length;
  const behind = playheadSec - a.at;
  const age = a.newest_fix == null ? "" : `newest fix ${fmtAge(playheadSec - a.newest_fix)} before the playhead`;
  return `GPS integrity: ${a.cells.length}${a.capped ? ` of ${a.cells_total}` : ""} cells, ${flagged} with over ` +
    `${GNSS_HIGH_SHARE * 100}% of aircraft reporting no GPS accuracy · ${age}` +
    (Math.abs(behind) >= GNSS_BUCKET_SEC ? ` · catching up to the playhead` : "");
}

export interface GnssFollowerState {
  data: GnssAtAnswer | null;
  loading: boolean;
  error: string | null;
  /** the leader's playhead at the last report (for the age line) */
  playheadSec: number;
}

type FetchLike = (url: string, init?: { signal?: AbortSignal }) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

export class GnssReplayFollower {
  private readonly map: maplibregl.Map;
  private readonly loop: FrameLoop;
  private readonly clock: () => { value: number; target: number };
  private readonly onState: (s: GnssFollowerState) => void;
  private readonly fetchImpl: FetchLike;
  private readonly tracker = new CameraTargetTracker();
  private readonly unregister: Array<() => void> = [];
  private readonly cache = new Map<string, GnssAtAnswer>();
  private state: GnssFollowerState = { data: null, loading: false, error: null, playheadSec: 0 };
  private ac: AbortController | null = null;
  private fetched: { query: BBox; capped: boolean; bucket: number; zoomCell: number } | null = null;
  private inFlightKey: string | null = null;
  private lastFetchAt = 0;
  private pending: GnssAtAnswer | null | undefined = undefined;
  private opacity = 0;
  private opacityTarget = FILL_OPACITY;
  private lastReportAt = 0;
  private disposed = false;
  /** frames whose source swap threw (style not ready) and was retried */
  renderRetries = 0;
  lastRenderError: string | null = null;

  constructor(opts: {
    map: maplibregl.Map;
    clock: () => { value: number; target: number };
    onState: (s: GnssFollowerState) => void;
    fetchImpl?: FetchLike;
    loop?: FrameLoop;
  }) {
    this.map = opts.map;
    this.clock = opts.clock;
    this.onState = opts.onState;
    this.fetchImpl = opts.fetchImpl ?? ((u, i) => fetch(u, i));
    this.loop = opts.loop ?? frameCore();
    this.unregister.push(
      this.loop.register((_dt, now) => this.streamTick(now), PRIORITY.STREAM, { label: "gnssReplay.stream" }),
      this.loop.register((dt, now) => this.renderTick(dt, now), PRIORITY.RENDER, { label: "gnssReplay.render" }),
      registerLayer({ id: GNSS_FILL_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  private readPose(): CameraPose {
    const c = this.map.getCenter();
    return { lon: c.lng, lat: c.lat, zoom: this.map.getZoom(), pitch: this.map.getPitch(), bearing: this.map.getBearing() };
  }

  private patch(p: Partial<GnssFollowerState>): void {
    this.state = { ...this.state, ...p };
    this.onState(this.state);
  }

  /** STREAM: playhead bucket or view changed → (maybe) one abortable read */
  private streamTick(now: number): void {
    if (this.disposed) return;
    const playhead = this.clock().value;
    const bucket = Math.floor(playhead / GNSS_BUCKET_SEC) * GNSS_BUCKET_SEC;
    if (now - this.lastReportAt > 1000) { this.lastReportAt = now; this.patch({ playheadSec: playhead }); }
    const el = this.map.getContainer();
    const target = this.tracker.update(this.readPose(), now);
    if (!target) return; // the camera is moving: its destination is not known yet
    const boxes = cameraQueryBBox(target, { widthPx: el.clientWidth || 1, heightPx: el.clientHeight || 1 });
    const zoomCell = target.zoom < 3 ? 0 : target.zoom < 5 ? 1 : 2;
    const f = this.fetched;
    const viewOk = !!f && !needsRefetch(f, boxes) && f.zoomCell === zoomCell;
    if (viewOk && f!.bucket === bucket) return;
    if (this.inFlightKey) return; // one read at a time; the next tick asks for the latest bucket
    if (now - this.lastFetchAt < MIN_FETCH_INTERVAL_MS) return;
    const query = viewOk ? f!.query : boxes.query;
    const url = gnssUrl(bucket, query, target.zoom);
    const hit = this.cache.get(url);
    if (hit) {
      this.fetched = { query, capped: hit.capped, bucket, zoomCell };
      this.pending = hit;
      this.patch({ data: hit, error: null });
      return;
    }
    this.lastFetchAt = now;
    this.inFlightKey = url;
    const ac = new AbortController();
    this.ac = ac;
    this.patch({ loading: true });
    this.fetchImpl(url, { signal: ac.signal })
      .then(async (r) => ({ ok: r.ok, status: r.status, d: await r.json() }))
      .then(({ ok, status, d }) => {
        if (this.disposed || ac.signal.aborted) return;
        this.inFlightKey = null;
        const a = ok ? asGnssAnswer(d) : null;
        if (!a) {
          // keep the previous cells only if they are for this bucket; never
          // leave another time's cells up as if they were this one's
          const err = (d && typeof d === "object" && "error" in d && typeof (d as { error: unknown }).error === "string")
            ? (d as { error: string }).error : `request failed (${status})`;
          this.fetched = { query, capped: false, bucket, zoomCell };
          this.pending = null;
          this.patch({ loading: false, error: err, data: null });
          return;
        }
        this.cache.set(url, a);
        while (this.cache.size > CACHE_MAX) this.cache.delete(this.cache.keys().next().value as string);
        this.fetched = { query, capped: a.capped, bucket, zoomCell };
        this.pending = a;
        this.patch({ loading: false, error: null, data: a });
      })
      .catch((e: unknown) => {
        if (this.disposed || ac.signal.aborted) return;
        this.inFlightKey = null;
        this.patch({ loading: false, error: e instanceof Error ? e.message : "network error" });
      });
  }

  /** RENDER: swap in a landed answer; fade toward the target opacity */
  private renderTick(dt: number, _now: number): void {
    if (this.disposed) return;
    const m = this.map;
    try {
      if (this.pending !== undefined) {
        const fc = gnssFeatures(this.pending);
        const src = m.getSource(GNSS_SOURCE_ID) as maplibregl.GeoJSONSource | undefined;
        if (src) src.setData(fc);
        else {
          m.addSource(GNSS_SOURCE_ID, { type: "geojson", data: fc });
          m.addLayer({
            id: GNSS_FILL_ID, type: "fill", source: GNSS_SOURCE_ID,
            paint: {
              "fill-color": ["match", ["get", "cls"],
                "high", GNSS_CLASS_COLOR.high, "mid", GNSS_CLASS_COLOR.mid, "low", GNSS_CLASS_COLOR.low, GNSS_CLASS_COLOR.thin],
              "fill-opacity": 0,
              "fill-outline-color": "rgba(0,0,0,0.25)",
            },
          });
          this.opacity = 0;
        }
        this.pending = undefined; // only once the swap went through
      }
      if (m.getLayer(GNSS_FILL_ID) && Math.abs(this.opacity - this.opacityTarget) > 0.004) {
        this.opacity = lerpTowards(this.opacity, this.opacityTarget, FADE_HALF_LIFE_MS, dt);
        m.setPaintProperty(GNSS_FILL_ID, "fill-opacity", this.opacity);
      }
    } catch (e: unknown) {
      // style not ready yet: `pending` is kept, so the next frame retries the
      // same swap; the count is visible to tests and the perf HUD reader
      this.renderRetries++;
      this.lastRenderError = e instanceof Error ? e.message : String(e);
    }
  }

  getState(): GnssFollowerState { return this.state; }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.ac?.abort();
    for (const u of this.unregister.splice(0)) u();
    try {
      if (this.map.getLayer(GNSS_FILL_ID)) this.map.removeLayer(GNSS_FILL_ID);
      if (this.map.getSource(GNSS_SOURCE_ID)) this.map.removeSource(GNSS_SOURCE_ID);
    } catch (e: unknown) {
      // the map was torn down first: nothing left to remove, but say so
      this.lastRenderError = e instanceof Error ? e.message : String(e);
    }
    this.cache.clear();
  }
}
