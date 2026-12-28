/**
 * cameras.ts — the SHARED camera foundation for the /data "Cameras" group
 * (item 22, 2026-12-16). One schema, one adapter interface, one ingest +
 * serving module; every camera source (state DOT / 511 feeds, other
 * countries, NPS/USGS webcams, FAA WeatherCams once access exists) plugs
 * in as an ADAPTER in server/cameraAdapters/ and gets the rest for free:
 *
 *   - ONE upstream catalog call per SERVER per source (cached, TTL per
 *     adapter, in-flight calls shared), never per user or tab;
 *   - stills proxied LAZILY: only when a viewer asks for one camera, cached
 *     per camera for the source's own update interval, behind a per-source
 *     rate limit (token bucket) and an LRU byte cap (Law IV);
 *   - the image's AGE travels with it (upstream Last-Modified when the
 *     source sends one, else our fetch time — labelled which);
 *   - pluggable PLACEMENT: a RoadSnapper (the road layer, when it lands)
 *     snaps a camera to the segment it watches within SNAP_MAX_M and the
 *     snap distance is recorded; with no snapper or no segment in range the
 *     camera stays where the source put it, flagged `snapped: false`;
 *   - last-known catalog kept on an upstream failure, and the failure is
 *     logged loudly (Law V: provider fallthrough is never silent).
 *
 * HARD LIMIT (Mike, item 22): only cameras an owner deliberately publishes
 * for public viewing under terms that allow this use. An adapter is the
 * owner's own published feed — never a scanner list, never a login bypass,
 * never scraping against terms. Stills are served as published: no face or
 * plate enhancement, no upscaling.
 *
 * HONESTY: `heading_deg` comes ONLY from a source field that states the
 * direction the camera faces. A road's direction of travel is NOT a camera
 * heading (Caltrans "direction" = the travel direction of the road the
 * camera stands on) — it goes in `road.travel_direction`, and the camera is
 * drawn un-rotated with no arrow. Sensors attach only by the source's own
 * station id or a co-location the source itself documents.
 *
 * ADDING A SOURCE: see server/cameraAdapters/README.md.
 */

import type { Express, Request, Response } from "express";

// ── schema ─────────────────────────────────────────────────────────────

/** A reading from a sensor the SOURCE links to this camera site. */
export interface CameraSensor {
  kind: "air_temp" | "pavement_temp" | "wind_speed" | "wind_dir" | "visibility" | "precip" | "traffic_speed" | "traffic_volume" | "other";
  label: string;
  /** value in the source's NATIVE units (display converts — units.ts) */
  value: number | string | null;
  unit: string | null;
  observed_at: string | null;
  /** how the link to the camera is established — never guessed */
  link: "source_station_id" | "source_documented_colocation";
  station_id: string | null;
}

export interface CameraRecord {
  /** globally unique: `${source}:${source_id}` */
  id: string;
  source: string;
  source_id: string;
  name: string;
  /** where the SOURCE put it */
  src_lat: number;
  src_lon: number;
  /** where we draw it (snapped or == src) */
  lat: number;
  lon: number;
  snapped: boolean;
  snap_m: number | null;
  snap_ref: string | null;
  /** degrees clockwise from true north the camera FACES, only from a source
   *  heading field; null = not published (un-rotated icon, no arrow) */
  heading_deg: number | null;
  /** which source field the heading came from (provenance) */
  heading_field: string | null;
  road: { ref: string | null; travel_direction: string | null; locality: string | null } | null;
  /** an embeddable live stream the source publishes (HLS), or null */
  stream_url: string | null;
  in_service: boolean;
  /** the source's own stated still refresh period, seconds, or null */
  still_update_s: number | null;
  sensors: CameraSensor[];
  /** the source's record timestamp (ISO) */
  record_at: string | null;
}

/** Server-only extra: where the still lives upstream. Never sent to the
 *  client — the client always goes through our proxy (rate limit, cache). */
export interface IngestedCamera extends CameraRecord { still_url: string | null }

export interface CameraSourceMeta {
  id: string;
  label: string;
  /** the credit line shown in the viewer and legend (attributions.json) */
  credit: string;
  /** matches datacore/attributions.json */
  commercial_ok: boolean;
  terms_url: string;
}

export interface CameraAdapter extends CameraSourceMeta {
  /** catalog cache TTL (ms); camera lists change slowly */
  catalogTtlMs: number;
  /** never re-fetch one camera's still sooner than this (ms) */
  minStillIntervalMs: number;
  /** per-source still request budget: tokens per second + burst */
  stillRatePerSec: number;
  stillBurst: number;
  /** fetch + parse the source's own published catalog */
  fetchCatalog(fetchImpl: typeof fetch): Promise<IngestedCamera[]>;
  /** false = the source's cameras do not watch a road (volcano webcams,
   *  buoy cameras): never snap them to a road segment, keep the published
   *  position. Omitted = true (road cameras snap when a snapper exists). */
  roadSnap?: boolean;
}

// ── placement (pluggable road snap) ─────────────────────────────────────

export const SNAP_MAX_M = 60;

export interface RoadSnapHit { lat: number; lon: number; distance_m: number; ref: string }
/** Implemented by the road layer when it lands (branch claude/road-network).
 *  `hint.ref` is the source's own route ref ("I-580") so a snapper can
 *  prefer the named road over a nearer frontage road. */
export interface RoadSnapper {
  nearest(lat: number, lon: number, hint: { ref: string | null }, maxM: number): RoadSnapHit | null;
}

let roadSnapper: RoadSnapper | null = null;
export function setRoadSnapper(s: RoadSnapper | null): void { roadSnapper = s; }

/** Snap one camera (pure given the snapper). Unsnapped = source position,
 *  flagged; snapped = segment point + recorded distance. */
export function placeCamera<T extends CameraRecord>(c: T, snapper: RoadSnapper | null, maxM = SNAP_MAX_M): T {
  const base = { ...c, lat: c.src_lat, lon: c.src_lon, snapped: false, snap_m: null, snap_ref: null };
  if (!snapper) return base;
  const hit = snapper.nearest(c.src_lat, c.src_lon, { ref: c.road?.ref ?? null }, maxM);
  if (!hit || !(hit.distance_m <= maxM)) return base;
  return { ...base, lat: hit.lat, lon: hit.lon, snapped: true, snap_m: Math.round(hit.distance_m * 10) / 10, snap_ref: hit.ref };
}

/** Normalize a published heading: finite degrees only, wrapped to [0,360). */
export function normHeading(v: unknown): number | null {
  if (v == null || v === "") return null;
  const n = typeof v === "number" ? v : Number(v);
  if (!Number.isFinite(n)) return null;
  return ((n % 360) + 360) % 360;
}

// ── rate limit ─────────────────────────────────────────────────────────

export class TokenBucket {
  private tokens: number;
  private last: number;
  constructor(private ratePerSec: number, private burst: number, private now: () => number = Date.now) {
    this.tokens = burst; this.last = now();
  }
  take(): boolean {
    const t = this.now();
    this.tokens = Math.min(this.burst, this.tokens + ((t - this.last) / 1000) * this.ratePerSec);
    this.last = t;
    if (this.tokens < 1) return false;
    this.tokens -= 1;
    return true;
  }
}

// ── ingest + serving ───────────────────────────────────────────────────

export interface StillEntry {
  bytes: Buffer;
  contentType: string;
  fetched_at: number;
  /** upstream Last-Modified (ms) when sent */
  upstream_at: number | null;
}

export interface CameraServiceOpts {
  fetchImpl?: typeof fetch;
  now?: () => number;
  log?: (msg: string) => void;
  /** LRU byte cap for cached stills (Law IV) */
  stillCacheBytes?: number;
  maxStillBytes?: number;
  /** the last good catalog of each source, kept through a restart (none = memory only) */
  kept?: KeptCatalogs;
  /** how long one answer waits for the sources' own servers (ms) */
  catalogWaitMs?: number;
}

export interface KeptCatalogs {
  load(source: string): { at: number; cams: unknown } | null;
  save(source: string, at: number, cams: readonly IngestedCamera[]): void;
}

/** An answer never waits longer than this for a source: what is held goes out
 *  with its true age and `refreshing`, and the fetch finishes behind it. The
 *  slowest source used to hold back every other one: 10.1 s on the owner's phone
 *  after a restart (2026-12-28), of which 8 s were the water levels of the river cameras. */
export const CATALOG_WAIT_MS = 1_500;

/** The rows of a kept catalog that still hold together for this source. */
export function keptCameras(source: string, cams: unknown): IngestedCamera[] {
  if (!Array.isArray(cams)) return [];
  return cams.filter((c): c is IngestedCamera => !!c && typeof c === "object" && c.source === source && typeof c.id === "string"
    && [c.lat, c.lon, c.src_lat, c.src_lon].every((n) => typeof n === "number" && Number.isFinite(n)));
}

interface SourceState {
  cams: IngestedCamera[];
  byId: Map<string, IngestedCamera>;
  fetched_at: number | null;
  error: string | null;
  inflight: Promise<void> | null;
  /** the kept copy was looked for */
  looked: boolean;
  /** the rows came from the kept copy: shown at their true age, asked for again at once */
  fromKept: boolean;
  /** a failing source is left alone until then while there are kept rows to show */
  retryAt: number;
}

export class CameraService {
  private st = new Map<string, SourceState>();
  private buckets = new Map<string, TokenBucket>();
  private stills = new Map<string, StillEntry>(); // insertion order = LRU
  private stillBytes = 0;
  private stillInflight = new Map<string, Promise<StillEntry | null>>();
  private fetchImpl: typeof fetch;
  private now: () => number;
  private log: (m: string) => void;
  private cap: number;
  private maxStill: number;
  private kept: KeptCatalogs | null;
  private wait: number;
  upstreamCalls = 0;

  constructor(private adapters: CameraAdapter[], opts: CameraServiceOpts = {}) {
    this.fetchImpl = opts.fetchImpl ?? fetch;
    this.now = opts.now ?? Date.now;
    this.log = opts.log ?? ((m) => console.warn(m));
    this.cap = opts.stillCacheBytes ?? 48 * 1024 * 1024;
    this.maxStill = opts.maxStillBytes ?? 4 * 1024 * 1024;
    this.kept = opts.kept ?? null;
    this.wait = opts.catalogWaitMs ?? CATALOG_WAIT_MS;
    for (const a of adapters) {
      this.st.set(a.id, { cams: [], byId: new Map(), fetched_at: null, error: null, inflight: null, looked: false, fromKept: false, retryAt: 0 });
      this.buckets.set(a.id, new TokenBucket(a.stillRatePerSec, a.stillBurst, this.now));
    }
  }

  private adapter(id: string): CameraAdapter | undefined { return this.adapters.find((a) => a.id === id); }

  /** After a restart: the source's last good catalog, dated when it was fetched. */
  private restore(a: CameraAdapter, s: SourceState): void {
    if (s.looked) return;
    s.looked = true;
    const copy = this.kept?.load(a.id);
    const cams = copy ? keptCameras(a.id, copy.cams) : [];
    if (!copy || !cams.length) return;
    s.cams = cams;
    s.byId = new Map(cams.map((c) => [c.id, c]));
    s.fetched_at = copy.at;
    s.fromKept = true;
  }

  /** Refresh one source's catalog if its TTL lapsed (shared in-flight). */
  private async ensure(a: CameraAdapter): Promise<void> {
    const s = this.st.get(a.id)!;
    this.restore(a, s);
    const fresh = !s.fromKept && s.fetched_at != null && this.now() - s.fetched_at < a.catalogTtlMs;
    if (fresh || (s.fromKept && this.now() < s.retryAt)) return;
    if (s.inflight) return s.inflight;
    s.inflight = (async () => {
      try {
        this.upstreamCalls++;
        const raw = await a.fetchCatalog(this.fetchImpl);
        const cams = raw.map((c) => placeCamera(c, a.roadSnap === false ? null : roadSnapper));
        s.cams = cams;
        s.byId = new Map(cams.map((c) => [c.id, c]));
        s.fetched_at = this.now();
        s.error = null;
        s.fromKept = false;
        if (cams.length) this.kept?.save(a.id, s.fetched_at, cams);
      } catch (e) {
        s.error = e instanceof Error ? e.message : String(e);
        // keep last-known; retry no sooner than a tenth of the TTL
        // (rows from the kept copy keep their own date: it is hours old, and shown)
        const pause = Math.max(60_000, a.catalogTtlMs / 10);
        if (s.fromKept) s.retryAt = this.now() + pause;
        else s.fetched_at = s.fetched_at == null ? null : this.now() - a.catalogTtlMs + pause;
        this.log(`[cameras] PROVIDER FAILURE ${a.id}: ${s.error} — serving ${s.cams.length} last-known cameras`);
      } finally {
        s.inflight = null;
      }
    })();
    return s.inflight;
  }

  /** The catalog for the asked sources (all when omitted). Only the asked
   *  sources are fetched upstream — a sub-layer nobody has on costs nothing.
   *  A source still fetching after `waitMs` is answered from what is held and
   *  marked `refreshing`: ask again in a few seconds. */
  async catalog(only?: readonly string[], waitMs = this.wait): Promise<{ sources: Array<CameraSourceMeta & { count: number; fetched_at: string | null; error: string | null; refreshing: boolean }>; cameras: CameraRecord[] }> {
    const want = only && only.length ? this.adapters.filter((a) => only.includes(a.id)) : this.adapters;
    const all = Promise.all(want.map((a) => this.ensure(a)));
    if (Number.isFinite(waitMs)) {
      let timer: ReturnType<typeof setTimeout> | undefined;
      await Promise.race([all, new Promise<void>((done) => { timer = setTimeout(done, waitMs); })]);
      clearTimeout(timer);
    } else await all;
    const cameras: CameraRecord[] = [];
    const sources = want.map((a) => {
      const s = this.st.get(a.id)!;
      for (const c of s.cams) { const { still_url: _omit, ...pub } = c; cameras.push(pub); }
      return {
        id: a.id, label: a.label, credit: a.credit, commercial_ok: a.commercial_ok, terms_url: a.terms_url,
        count: s.cams.length, fetched_at: s.fetched_at == null ? null : new Date(s.fetched_at).toISOString(), error: s.error, refreshing: s.inflight != null,
      };
    });
    return { sources, cameras };
  }

  find(id: string): IngestedCamera | undefined {
    const src = id.split(":")[0];
    return this.st.get(src)?.byId.get(id);
  }

  /** The latest still for one camera: cached for the source's interval,
   *  rate-limited per source; on a limit or failure the last cached still
   *  is served with its true age. null = nothing to serve. */
  async still(id: string): Promise<{ entry: StillEntry; stale: boolean } | null> {
    const cam = this.find(id);
    if (!cam || !cam.still_url) return null;
    const a = this.adapter(cam.source)!;
    const hit = this.stills.get(id);
    const interval = Math.max(a.minStillIntervalMs, (cam.still_update_s ?? 0) * 1000);
    if (hit && this.now() - hit.fetched_at < interval) { this.touch(id, hit); return { entry: hit, stale: false }; }
    const pending = this.stillInflight.get(id);
    if (pending) { const e = await pending; return e ? { entry: e, stale: false } : hit ? { entry: hit, stale: true } : null; }
    if (!this.buckets.get(a.id)!.take()) return hit ? { entry: hit, stale: true } : null;
    const p = this.fetchStill(cam);
    this.stillInflight.set(id, p);
    try {
      const e = await p;
      if (e) return { entry: e, stale: false };
      return hit ? { entry: hit, stale: true } : null;
    } finally {
      this.stillInflight.delete(id);
    }
  }

  private async fetchStill(cam: IngestedCamera): Promise<StillEntry | null> {
    try {
      this.upstreamCalls++;
      const r = await this.fetchImpl(cam.still_url!, { signal: AbortSignal.timeout(15_000) });
      if (!r.ok) { this.log(`[cameras] still ${cam.id} HTTP ${r.status}`); return null; }
      const ct = r.headers.get("content-type") || "";
      if (!/^image\//.test(ct)) { this.log(`[cameras] still ${cam.id} not an image (${ct})`); return null; }
      const bytes = Buffer.from(await r.arrayBuffer());
      if (bytes.length === 0 || bytes.length > this.maxStill) { this.log(`[cameras] still ${cam.id} size ${bytes.length} rejected`); return null; }
      const lm = Date.parse(r.headers.get("last-modified") || "");
      const e: StillEntry = { bytes, contentType: ct, fetched_at: this.now(), upstream_at: Number.isFinite(lm) ? lm : null };
      this.put(cam.id, e);
      return e;
    } catch (err) {
      this.log(`[cameras] still ${cam.id} failed: ${err instanceof Error ? err.message : String(err)}`);
      return null;
    }
  }

  private touch(id: string, e: StillEntry) { this.stills.delete(id); this.stills.set(id, e); }

  private put(id: string, e: StillEntry) {
    const old = this.stills.get(id);
    if (old) { this.stillBytes -= old.bytes.length; this.stills.delete(id); }
    this.stills.set(id, e);
    this.stillBytes += e.bytes.length;
    for (const [k, v] of this.stills) {
      if (this.stillBytes <= this.cap) break;
      if (k === id) continue;
      this.stills.delete(k);
      this.stillBytes -= v.bytes.length;
    }
  }

  stats() { return { stills: this.stills.size, still_bytes: this.stillBytes, upstream_calls: this.upstreamCalls }; }
}

// ── routes ─────────────────────────────────────────────────────────────

export function registerCameraRoutes(app: Express, svc: CameraService): void {
  // RAW overlay (no predictive claim): the camera catalog across sources.
  // ?sources=caltrans,other limits the payload (and the upstream calls) to
  // the sub-layers the viewer has on.
  app.get("/api/data/cameras", async (req: Request, res: Response) => {
    try {
      const q = typeof req.query.sources === "string" ? req.query.sources.split(",").map((x) => x.trim()).filter(Boolean) : [];
      const out = await svc.catalog(q);
      // an answer that is about to be replaced is not kept by the browser
      res.set("Cache-Control", out.sources.some((s) => s.refreshing) ? "no-store" : "public, max-age=300");
      res.json({ kind: "raw", count: out.cameras.length, ...out });
    } catch (e) {
      res.status(500).json({ kind: "raw", error: e instanceof Error ? e.message : String(e), count: 0, sources: [], cameras: [] });
    }
  });
  // One camera's latest still, proxied lazily. Only ids from a published
  // catalog resolve — this is not an open proxy.
  app.get("/api/data/cameras/still/:id", async (req: Request, res: Response) => {
    const id = String(req.params.id || "");
    if (!svc.find(id)) {
      await svc.catalog([id.split(":")[0]], Infinity); // first request after boot may arrive before the catalog
      if (!svc.find(id)) return res.status(404).json({ error: "unknown camera" });
    }
    const out = await svc.still(id);
    if (!out) return res.status(503).json({ error: "still unavailable" });
    const { entry, stale } = out;
    res.set("Content-Type", entry.contentType);
    res.set("Cache-Control", "public, max-age=15");
    res.set("X-Image-Fetched-At", new Date(entry.fetched_at).toISOString());
    if (entry.upstream_at != null) res.set("X-Image-Upstream-Modified", new Date(entry.upstream_at).toISOString());
    res.set("X-Image-Stale", stale ? "1" : "0");
    res.set("Access-Control-Expose-Headers", "X-Image-Fetched-At, X-Image-Upstream-Modified, X-Image-Stale");
    res.send(entry.bytes);
  });
}
