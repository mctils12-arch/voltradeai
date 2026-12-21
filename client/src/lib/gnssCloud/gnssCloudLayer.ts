// GPS INTERFERENCE CLOUD — the drawn half (Map Master Prompt Part 19.3, the
// first renderKind "volume" layer). See gnssCloudModel.ts for what the slabs
// mean; this file only reads, builds and draws them.
//
// Law I: no map.on(...) at all. The camera is polled in the one frameCore
// loop (STREAM decides a read; an answer that lands is only stored), the
// geometry is rebuilt in RENDER only when a new answer was stored — never on
// a camera event — and the fade is a lerp toward a target. The slabs are
// world-space geometry transformed by the camera each frame, drawn by the
// shared volume renderer (lib/volume/volumeRenderer.ts: vtProject3D, the same
// globe/mercator projection the flight curtains use).
// Law IV: maxFeatures (the server's slab cap) and vramBudget are declared in
// the model; dispose() unregisters the frame callbacks, aborts the read,
// deletes every GL object and leaves the live registry.
// Law V: the answer's age travels with the state; the status line and the
// card say how old the newest report is.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, lerpTowards, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { cameraQueryBBox, needsRefetch, CameraTargetTracker, type BBox, type CameraPose } from "../air/replayCamera.ts";
import { serverBbox } from "../replay/gnssReplay.ts";
import { VolumeMesh, VOLUME_STRIDE, volumeLodTarget } from "../volume/volumeRenderer.ts";
import {
  asGnssCloudAnswer, buildSlabGeometry, maxFeatures, pickSlab, slabsOf, vramBudget, SLAB_STRIDE,
  GNSS_CLOUD_LAYER_ID, GNSS_CLOUD_LOD, type GnssCloudAnswer, type Slab,
} from "./gnssCloudModel.ts";

export { maxFeatures, vramBudget };

// the slab buffer is the shared volume renderer's vertex layout
if (SLAB_STRIDE !== VOLUME_STRIDE) throw new Error("gnssCloud: SLAB_STRIDE must equal VOLUME_STRIDE");

type AnyGl = WebGLRenderingContext | WebGL2RenderingContext;
type FetchLike = (url: string, init?: { signal?: AbortSignal }) => Promise<{ ok: boolean; status: number; json(): Promise<unknown> }>;

/** the live cloud is the span before now; the server buckets to the minute */
export const CLOUD_REFRESH_MS = 60_000;
const MIN_FETCH_INTERVAL_MS = 400;
const FADE_HALF_LIFE_MS = 90;

export function gnssCloudUrl(box: BBox, zoom: number): string {
  return `/api/data/gnss_cloud?bbox=${encodeURIComponent(serverBbox(box))}&zoom=${zoom.toFixed(2)}`;
}

export interface GnssCloudState {
  data: GnssCloudAnswer | null;
  loading: boolean;
  error: string | null;
  /** wall-clock ms the drawn answer was received */
  receivedAt: number | null;
}

export class GnssCloudLayer implements CustomLayerInterface {
  readonly id = GNSS_CLOUD_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;

  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly fetchImpl: FetchLike;
  private readonly onState: (s: GnssCloudState) => void;
  private readonly tracker = new CameraTargetTracker();
  private readonly unregister: Array<() => void> = [];
  private readonly mesh: VolumeMesh;
  private state: GnssCloudState = { data: null, loading: false, error: null, receivedAt: null };
  private ac: AbortController | null = null;
  private fetched: { query: BBox; capped: boolean; zoomCell: number; at: number } | null = null;
  private inFlight = false;
  private lastFetchAt = -Infinity;
  /** an answer that landed and waits for RENDER; null = clear */
  private pending: GnssCloudAnswer | null | undefined = undefined;
  private slabs: Slab[] = [];
  private alpha = 0;
  private alphaTarget = 1;
  private disposed = false;
  /** the last swallowed teardown/repaint error, said rather than hidden */
  lastError: string | null = null;
  /** render failures (shader/GL), visible to tests, the harness and the perf HUD */
  get renderErrors(): number { return this.mesh.renderErrors; }

  constructor(opts: { map: MapLibreMap; onState: (s: GnssCloudState) => void; fetchImpl?: FetchLike; loop?: FrameLoop }) {
    this.map = opts.map;
    this.onState = opts.onState;
    this.fetchImpl = opts.fetchImpl ?? ((u, i) => fetch(u, i));
    this.loop = opts.loop ?? frameCore();
    this.mesh = new VolumeMesh("GnssCloudLayer", this.map);
    this.unregister.push(
      this.loop.register((_dt, now) => this.streamTick(now), PRIORITY.STREAM, { label: "gnssCloud.stream" }),
      this.loop.register((dt) => this.renderTick(dt), PRIORITY.RENDER, { label: "gnssCloud.render" }),
      registerLayer({ id: GNSS_CLOUD_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  getState(): GnssCloudState { return this.state; }
  getSlabs(): readonly Slab[] { return this.slabs; }

  private patch(p: Partial<GnssCloudState>): void {
    this.state = { ...this.state, ...p };
    this.onState(this.state);
  }

  private readPose(): CameraPose {
    const c = this.map.getCenter();
    return { lon: c.lng, lat: c.lat, zoom: this.map.getZoom(), pitch: this.map.getPitch(), bearing: this.map.getBearing() };
  }

  /** STREAM: the view's destination or the minute changed -> one abortable read */
  private streamTick(now: number): void {
    if (this.disposed) return;
    const el = this.map.getContainer();
    const target = this.tracker.update(this.readPose(), now);
    if (!target) return; // the camera is moving: its destination is not known yet
    const boxes = cameraQueryBBox(target, { widthPx: el.clientWidth || 1, heightPx: el.clientHeight || 1 });
    const zoomCell = target.zoom < 3 ? 0 : target.zoom < 5 ? 1 : 2;
    const f = this.fetched;
    const viewOk = !!f && !needsRefetch(f, boxes) && f.zoomCell === zoomCell;
    if (viewOk && now - f!.at < CLOUD_REFRESH_MS) return;
    if (this.inFlight || now - this.lastFetchAt < MIN_FETCH_INTERVAL_MS) return;
    const query = viewOk ? f!.query : boxes.query;
    this.lastFetchAt = now;
    this.inFlight = true;
    const ac = new AbortController();
    this.ac = ac;
    this.patch({ loading: true });
    this.fetchImpl(gnssCloudUrl(query, target.zoom), { signal: ac.signal })
      .then(async (r) => ({ ok: r.ok, status: r.status, d: await r.json() }))
      .then(({ ok, status, d }) => {
        if (this.disposed || ac.signal.aborted) return;
        this.inFlight = false;
        this.fetched = { query, capped: false, zoomCell, at: now };
        const a = ok ? asGnssCloudAnswer(d) : null;
        if (!a) {
          const err = (d && typeof d === "object" && "error" in d && typeof (d as { error: unknown }).error === "string")
            ? (d as { error: string }).error : `request failed (${status})`;
          // never leave an older answer up as if it were now's
          this.pending = null;
          this.patch({ loading: false, error: err, data: null, receivedAt: null });
          return;
        }
        this.fetched.capped = a.capped;
        this.pending = a;
        this.patch({ loading: false, error: null, data: a, receivedAt: Date.now() });
      })
      .catch((e: unknown) => {
        if (this.disposed || ac.signal.aborted) return;
        this.inFlight = false;
        this.fetched = { query, capped: false, zoomCell, at: now };
        this.patch({ loading: false, error: e instanceof Error ? e.message : "network error" });
      });
  }

  /** RENDER: rebuild the world-space geometry once per landed answer; fade */
  private renderTick(dt: number): void {
    if (this.disposed) return;
    let repaint = false;
    if (this.pending !== undefined) {
      this.slabs = slabsOf(this.pending);
      const g = buildSlabGeometry(this.slabs);
      this.mesh.setGeometry(g.verts, g.indices);
      this.pending = undefined;
      this.alpha = Math.min(this.alpha, 0.35); // new slabs fade in from faint, never pop
      setGauge("gnssCloud.slabs", this.slabs.length);
      repaint = true;
    }
    // LOD director envelope (registry lod): read per frame, never on a camera event
    this.alphaTarget = volumeLodTarget(this.map, GNSS_CLOUD_LOD).target;
    if (Math.abs(this.alpha - this.alphaTarget) > 0.004) {
      this.alpha = lerpTowards(this.alpha, this.alphaTarget, FADE_HALF_LIFE_MS, dt);
      repaint = true;
    }
    if (repaint) {
      try { this.map.triggerRepaint(); } catch (e) { this.lastError = `repaint: ${String(e)}`; }
    }
  }

  /** CPU pick against the projection the last frame drew with. */
  pickAt(x: number, y: number): Slab | null {
    const project = this.mesh.projector();
    if (!project || this.slabs.length === 0) return null;
    const k = pickSlab(this.slabs, project, x, y);
    return k >= 0 ? this.slabs[k] : null;
  }

  /** CSS px (map container) of slab k's top-face centre as the last frame
   *  drew it; null off screen / behind the globe / before the first frame.
   *  The harness taps here. */
  slabScreenPoint(k: number): { x: number; y: number } | null {
    const s = this.slabs[k];
    if (!s) return null;
    const c = slabCentre(s);
    return this.mesh.screenPoint(c.lon, c.lat, s.ceilM);
  }

  // ── CustomLayerInterface: drawing is the shared volume renderer's ─────────
  onAdd(_map: MapLibreMap, gl: AnyGl): void { this.mesh.onAdd(gl); }
  onRemove(_map: MapLibreMap, gl: AnyGl): void { this.mesh.onRemove(gl); }
  render(gl: AnyGl, args: CustomRenderMethodInput): void {
    if (this.disposed) return;
    this.mesh.render(gl, args, this.alpha);
  }

  /** Law IV teardown: idempotent; frees GL, CPU buffers, the read and the frame callbacks. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.ac?.abort();
    for (const u of this.unregister.splice(0)) u();
    try {
      if (this.map.getLayer(GNSS_CLOUD_LAYER_ID)) this.map.removeLayer(GNSS_CLOUD_LAYER_ID); // calls onRemove
    } catch (e) { this.lastError = `remove (map torn down first?): ${String(e)}`; }
    this.mesh.dispose();
    this.slabs = [];
    this.pending = undefined;
    setGauge("gnssCloud.slabs", 0);
  }
}

/** for tests: the lon/lat of a slab's centre (used by the harness to tap it) */
export function slabCentre(s: Slab): { lon: number; lat: number } {
  return { lon: s.west + s.deg / 2, lat: Math.min(89.9, s.south + s.deg / 2) };
}
