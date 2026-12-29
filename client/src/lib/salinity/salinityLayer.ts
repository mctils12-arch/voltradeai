// The ocean-salinity layer on the map, whole: the worker, the tiles, the six-hourly refresh and the teardown. Nothing
// exists until the layer is switched on; switching it off frees all of it (Law IV).
import type { Map as MapLibreMap, RasterTileSource, RequestParameters } from "maplibre-gl";
import type { SalinityHeader } from "../../../../shared/salinityField.ts";
import { RASTER_FADE_MS } from "../../render/mapBaseConfig";
import { pollWhenVisible } from "../tabResume";
import type { SalinityPoint } from "./salinity.ts";
import type { SalinityAnswer, SalinityAsk } from "./salinityWorker.ts";

export const SALINITY_LAYER = "ocean-salinity";
const PROTOCOL = "vtsalt";
const TILE_PX = 256;
/** about 20 pixels a grid cell; the field is smooth, so closer in the tiles simply stretch */
const TILE_MAX_ZOOM = 6;
/** Law IV: tiles MapLibre may hold, and what they take at most (MB) */
export const maxFeatures = 512;
export const vramBudget = 128;
export const SALINITY_ATTRIBUTION = "Salinity: NASA SMAP (JPL, via GIBS) · NOAA CFSv2";

export interface WorkerLike { postMessage(m: SalinityAsk): void; terminate(): void; onmessage: ((e: MessageEvent<SalinityAnswer>) => void) | null; onerror: ((e: ErrorEvent) => void) | null }
export type SalinityStatus = { kind: "loading" } | { kind: "ok"; header: SalinityHeader } | { kind: "error" };
export interface SalinityLayerOptions {
  map: MapLibreMap;
  maplibre: { addProtocol(name: string, fn: (p: RequestParameters, a: AbortController) => Promise<{ data: unknown }>): void; removeProtocol(name: string): void };
  makeWorker: () => WorkerLike;
  /** addresses of the field and the coastline mask */
  urls: { field: string; mask: string };
  onStatus: (s: SalinityStatus) => void;
  poll?: typeof pollWhenVisible;
}

/** full from space down to a coast, lighter over a harbour, where one value fills the view and the picture matters more */
export const salinityOpacity = (pct: number): unknown[] => ["interpolate", ["linear"], ["zoom"], 6.5, pct / 100, 10.5, (pct / 100) * 0.3];

type Ok = Extract<SalinityAnswer, { ok: true }>;
type Ask = SalinityAsk extends infer T ? (T extends { id: number } ? Omit<T, "id"> : never) : never;

export class SalinityLayer {
  private readonly worker: WorkerLike;
  private readonly waiting = new Map<number, { resolve: (a: Ok) => void; reject: (e: Error) => void }>();
  private seq = 0;
  private header: SalinityHeader | null = null;
  private pct: number;
  private closed = false;
  private readonly stopPoll: () => void;

  constructor(private readonly o: SalinityLayerOptions, pct: number) {
    this.pct = pct;
    this.worker = o.makeWorker();
    this.worker.onmessage = (e) => { const w = this.waiting.get(e.data.id); this.waiting.delete(e.data.id); if (e.data.ok) w?.resolve(e.data); else w?.reject(new Error(e.data.error)); };
    this.worker.onerror = (e) => this.failAll(e.message || "salinity worker failed");
    o.maplibre.addProtocol(PROTOCOL, async (p, abort) => {
      const m = /^vtsalt:\/\/[^/]+\/(\d+)\/(\d+)\/(\d+)/.exec(p.url);
      if (!m || abort.signal.aborted) throw new Error("tile not wanted");
      return { data: (await this.ask({ type: "tile", z: +m[1], x: +m[2], y: +m[3], size: TILE_PX })).image };
    });
    o.map.on("styledata", this.reconcile);
    o.onStatus({ kind: "loading" });
    void this.load();
    this.stopPoll = (o.poll ?? pollWhenVisible)(() => void this.load(), 3 * 3_600_000);
  }

  private ask(m: Ask): Promise<Ok> {
    if (this.closed) return Promise.reject(new Error("salinity layer is off"));
    const id = ++this.seq;
    return new Promise((resolve, reject) => { this.waiting.set(id, { resolve, reject }); this.worker.postMessage({ ...m, id } as SalinityAsk); });
  }
  private failAll(why: string): void { this.waiting.forEach((w) => w.reject(new Error(why))); this.waiting.clear(); }

  private async load(tries = 0): Promise<void> {
    try {
      const { header } = await this.ask({ type: "load", ...this.o.urls });
      if (this.closed || !header) return;
      const newer = this.header !== null && this.header.bakedAt !== header.bakedAt;
      this.header = header;
      if (newer) (this.o.map.getSource(SALINITY_LAYER) as RasterTileSource | undefined)?.setTiles([this.tiles()]);
      this.reconcile();
      this.o.onStatus({ kind: "ok", header });
    } catch (e) {
      if (this.closed) return;
      console.warn("[salinity]", e instanceof Error ? e.message : e);
      if (this.header) return; // the older field stays, with its own dates on it
      this.o.onStatus({ kind: "error" });
      if (tries < 5) window.setTimeout(() => { if (!this.closed) void this.load(tries + 1); }, 30_000 * (tries + 1));
    }
  }

  private tiles(): string { return `${PROTOCOL}://${Date.parse(this.header!.bakedAt).toString(36)}/{z}/{x}/{y}`; }

  /** put back what a style rebuild (globe or flat) threw away; a no-op when it is all there */
  private readonly reconcile = (): void => {
    const { map } = this.o;
    if (this.closed || !this.header) return;
    try {
      if (!map.getSource(SALINITY_LAYER)) map.addSource(SALINITY_LAYER, { type: "raster", tiles: [this.tiles()], tileSize: TILE_PX, maxzoom: TILE_MAX_ZOOM, attribution: SALINITY_ATTRIBUTION });
      if (!map.getLayer(SALINITY_LAYER)) {
        const above = map.getStyle().layers.find((l) => ["symbol", "circle", "line"].includes(l.type));
        map.addLayer({ id: SALINITY_LAYER, type: "raster", source: SALINITY_LAYER, paint: { "raster-opacity": salinityOpacity(this.pct) as never, "raster-fade-duration": RASTER_FADE_MS } }, above?.id);
      }
    } catch (e) { console.debug("[salinity] style not ready:", e); } // the next styledata puts it right
  };

  setOpacity(pct: number): void {
    this.pct = pct;
    if (this.o.map.getLayer(SALINITY_LAYER)) this.o.map.setPaintProperty(SALINITY_LAYER, "raster-opacity", salinityOpacity(pct));
  }

  async at(lon: number, lat: number): Promise<{ point: SalinityPoint; header: SalinityHeader } | null> {
    const h = this.header;
    if (!h) return null;
    const { point } = await this.ask({ type: "point", lon, lat });
    return point ? { point, header: h } : null;
  }

  dispose(): void {
    if (this.closed) return;
    this.closed = true;
    this.stopPoll();
    const { map } = this.o;
    try {
      map.off("styledata", this.reconcile);
      if (map.getLayer(SALINITY_LAYER)) map.removeLayer(SALINITY_LAYER);
      if (map.getSource(SALINITY_LAYER)) map.removeSource(SALINITY_LAYER);
    } catch (e) { console.debug("[salinity] map already gone:", e); }
    this.o.maplibre.removeProtocol(PROTOCOL);
    this.worker.terminate();
    this.failAll("salinity layer is off");
  }
}
