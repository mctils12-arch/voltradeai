// weatherLayers — the wind and temperature layers of the /data map, whole.
//
// The page says what is on (set); this module owns everything after that:
// the worker with NOAA's fields, the colour tiles, the moving arrows, the
// numbers, the hourly refresh and the teardown. Nothing is created until a
// layer is switched on, and switching both off frees all of it.

import type { GeoJSONSource, Map as MapLibreMap, RasterTileSource, RequestParameters } from "maplibre-gl";
import { PRIORITY, frameCore, type FrameLoop } from "../../render/frameCore";
import { RASTER_FADE_MS } from "../../render/mapBaseConfig";
import { isOverloaded } from "../deviceTier";
import { pollWhenVisible } from "../tabResume";
import { M_S_TO_KT, latToMercY, type Clearing } from "./field.ts";
import type { PointReading, TileKind } from "./fieldEngine.ts";
import { FieldClient, type WorkerLike } from "./fieldClient.ts";
import type { GfsStep } from "./gfs.ts";
import { ProjectionTap, WindFlow, horizonSide, type FlowTileId, type SeenTile } from "./windFlow.ts";

export const WX_LAYER = { wind: "wx-wind", temp: "wx-temp" } as const;
export const WX_LABELS = { wind: "wx-wind-arrows", temp: "wx-temp-labels" } as const;
const LABEL_SOURCE = { wind: "wx-grid-wind", temp: "wx-grid-temp" } as const;
const TAP_ID = "wx-view";
export const WX_PROTOCOL = "vtwx";
const TILE_PX = 512;
/** Colour tiles stop here (about 22 px per grid point); the field is smooth, so closer in they simply stretch. Fewer tiles is what keeps panning quick. */
const TILE_MAX_ZOOM = 6;
/** The map cuts the numbers into tiles of its own and lays out and draws each one: a handful of big ones costs far less while the map moves. */
const LABEL_MAX_ZOOM = 5;
const KINDS: readonly TileKind[] = ["wind", "temp"];
const LABEL_TILES_KEPT = 160;
const LABEL_GAP_MS = 450;
/** wind numbers on the cell centres, temperature on the corners: with both on, no number sits on another */
const LABEL_SHIFT: Record<TileKind, number> = { wind: 0.5, temp: 0 };
/** the clear space the moving arrows leave around each number, px */
const LABEL_CLEAR_PX: Record<TileKind, number> = { wind: 42, temp: 24 };
/** numbers per tile side; temperature on its own has no arrows to leave room for, so it shows more; over a city every number would be the same, so fewer */
const labelsPerSide = (z: number, k: TileKind, s: WeatherState): number => (z <= 2 || z >= 8 ? 2 : k === "temp" && !s.wind ? 4 : 3);

export interface WeatherState {
  wind: boolean;
  temp: boolean;
  /** number labels, per layer */
  windLabels: boolean;
  tempLabels: boolean;
  /** 0-100 from the layer's intensity slider */
  windPct: number;
  tempPct: number;
  /** wind and temperature as short label text, in the reader's units */
  windText: (ms: number) => string;
  tempText: (c: number) => string;
  /** goes up when the label text would change (a unit switch) */
  unitsKey: string;
  /** 3D terrain is on */
  terrain: boolean;
  /** the camera has left Earth (Moon, planets) */
  hidden: boolean;
}

export type WeatherStatus = { kind: "off" } | { kind: "loading" } | { kind: "ok"; step: GfsStep } | { kind: "error"; note: string };

export interface WeatherLayersOptions {
  map: MapLibreMap;
  maplibre: { addProtocol(name: string, fn: (p: RequestParameters, a: AbortController) => Promise<{ data: unknown }>): void; removeProtocol(name: string): void };
  makeWorker: () => WorkerLike;
  onStatus: (kind: TileKind, s: WeatherStatus) => void;
  loop?: FrameLoop;
  now?: () => number;
}

/** intensity by zoom: full over a country, lighter over a city, where the whole view is one shade and the ground matters more */
export function fieldOpacity(pct: number): unknown[] {
  const o = Math.max(0, Math.min(1, pct / 100));
  return ["interpolate", ["linear"], ["zoom"], 6.5, o, 10.5, o * 0.25];
}

export function labelFeatures(kind: TileKind, pts: readonly PointReading[], s: Pick<WeatherState, "windText" | "tempText">) {
  const features = [];
  for (const p of pts) {
    if (kind === "wind") {
      if (p.windMs === null || p.windFrom === null) continue;
      const kt = p.windMs * M_S_TO_KT;
      features.push({
        type: "Feature" as const, geometry: { type: "Point" as const, coordinates: [p.lon, p.lat] },
        // the arrow points where the air is GOING; the card names where it comes FROM
        properties: { rot: (p.windFrom + 180) % 360, lbl: s.windText(p.windMs), kt: Math.round(kt), calm: kt < 2 },
      });
    } else if (p.tempC !== null) {
      features.push({
        type: "Feature" as const, geometry: { type: "Point" as const, coordinates: [p.lon, p.lat] }, properties: { lbl: s.tempText(p.tempC) },
      });
    }
  }
  return { type: "FeatureCollection" as const, features };
}

export class WeatherLayers {
  private readonly map: MapLibreMap;
  private readonly loop: FrameLoop;
  private readonly now: () => number;
  private s: WeatherState | null = null;
  private client: FieldClient | null = null;
  private tap: ProjectionTap | null = null;
  private flow: WindFlow | null = null;
  private readonly steps: Partial<Record<TileKind, GfsStep>> = {};
  private readonly epoch: Record<TileKind, number> = { wind: 0, temp: 0 };
  private offFrame: Array<() => void> = [];
  private stopPoll: (() => void) | null = null;
  private lastPick = 0;
  private lastLabels = -1e9;
  private lastFrame = -1;
  private inView: SeenTile[] = [];
  private labelView: SeenTile[] = [];
  private inViewKey = "";
  private readonly labelTiles = new Map<string, PointReading[]>();
  private labelsKey: Partial<Record<TileKind, string>> = {};
  private slowUntil = 0;
  private slowDt = 16;
  private disposed = false;

  constructor(private readonly o: WeatherLayersOptions) {
    this.map = o.map;
    this.loop = o.loop ?? frameCore();
    this.now = o.now ?? (() => Date.now());
  }

  /** what the page wants now; call it whenever any of it changes */
  set(next: WeatherState): void {
    if (this.disposed) return;
    const prev = this.s;
    this.s = next;
    if (!next.wind && !next.temp) { this.stopAll(); if (prev?.wind || prev?.temp) KINDS.forEach((k) => prev[k] && this.o.onStatus(k, { kind: "off" })); return; }
    this.startAll();
    for (const k of KINDS) {
      if (next[k] && !prev?.[k]) void this.load(k);
      if (!next[k] && prev?.[k]) { this.removeKind(k); this.o.onStatus(k, { kind: "off" }); }
    }
    if (prev && (prev.unitsKey !== next.unitsKey || prev.wind !== next.wind)) this.labelsKey = {};
    // the arrows step aside for the numbers, so a change in which numbers show redraws them
    if (this.flow && prev && (prev.windLabels !== next.windLabels || (prev.temp && prev.tempLabels) !== (next.temp && next.tempLabels))) this.flow.refresh(performance.now());
    if (this.flow && prev?.terrain && !next.terrain) this.flow.flatten();
    this.reconcile();
    this.paint();
    this.lastFrame = -1; // look at the view again
  }

  get step(): GfsStep | null { return this.steps.wind ?? this.steps.temp ?? null; }
  /** streaks drawn in the last frame (harness and speed checks) */
  get arrowsDrawn(): number { return this.flow?.drawn ?? 0; }

  /** the reading under a point, for the card; null when no field is loaded */
  async at(lon: number, lat: number): Promise<PointReading | null> {
    if (!this.client || !this.step) return null;
    const p = await this.client.point(lon, lat);
    return p.windMs === null && p.tempC === null ? null : p;
  }

  // ── life of the shared parts ──────────────────────────────────────────────

  private startAll(): void {
    if (this.client) return;
    const client = (this.client = new FieldClient(this.o.makeWorker()));
    this.tap = new ProjectionTap(TAP_ID);
    this.o.maplibre.addProtocol(WX_PROTOCOL, async (p, abort) => {
      const m = /^vtwx:\/\/(wind|temp)\/[^/]+\/(\d+)\/(\d+)\/(\d+)/.exec(p.url);
      if (!m || abort.signal.aborted) throw new Error("weather tile not wanted");
      const image = await client.tile(m[1] as TileKind, Number(m[2]), Number(m[3]), Number(m[4]), TILE_PX);
      if (!image) throw new Error("weather field not loaded");
      return { data: image };
    });
    this.map.on("styledata", this.reconcile);
    this.offFrame = [
      this.loop.register((dt, t) => this.stream(dt, t), PRIORITY.STREAM, { label: "weather-view" }),
      this.loop.register((_dt, t) => this.drawIdle(t), PRIORITY.RENDER, { label: "wind-arrows" }),
    ];
    // the forecast hour changes on the half hour; look every five minutes, and at once when the tab comes back
    this.stopPoll = pollWhenVisible(() => {
      const hour = Math.round(this.now() / 3_600_000) * 3_600_000;
      for (const k of KINDS) if (this.s?.[k] && this.steps[k]?.validMs !== hour) void this.load(k);
    }, 5 * 60_000);
  }

  private stopAll(): void {
    if (!this.client) return;
    this.offFrame.forEach((f) => f());
    this.offFrame = [];
    this.stopPoll?.();
    this.stopPoll = null;
    this.map.off("styledata", this.reconcile);
    KINDS.forEach((k) => this.removeKind(k));
    this.drop(() => { if (this.map.getLayer(TAP_ID)) this.map.removeLayer(TAP_ID); });
    this.o.maplibre.removeProtocol(WX_PROTOCOL);
    this.client.close();
    this.client = null;
    this.tap = null;
    this.labelTiles.clear();
    this.inView = [];
    this.inViewKey = "";
  }

  dispose(): void { this.stopAll(); this.disposed = true; }

  // ── data ──────────────────────────────────────────────────────────────────

  private async load(k: TileKind): Promise<void> {
    const client = this.client, epoch = ++this.epoch[k];
    if (!client) return;
    if (!this.steps[k]) this.o.onStatus(k, { kind: "loading" });
    try {
      const step = await client.load(k, this.now());
      if (epoch !== this.epoch[k] || client !== this.client) return;
      this.steps[k] = step;
      this.labelTiles.clear();
      this.labelsKey = {};
      this.reconcile();
      const src = this.map.getSource(WX_LAYER[k]) as RasterTileSource | undefined;
      src?.setTiles([this.tileUrl(k)]);
      if (k === "wind") this.flow?.refresh(performance.now());
      this.lastFrame = -1;
      this.o.onStatus(k, { kind: "ok", step });
    } catch (e) {
      if (epoch !== this.epoch[k] || client !== this.client) return;
      const note = e instanceof Error ? e.message : String(e);
      console.warn(`[weather] ${k}:`, note);
      // an older hour stays on screen, with its own time on it; the poll tries again
      const held = this.steps[k];
      if (held && this.now() - held.validMs < 6 * 3_600_000) this.o.onStatus(k, { kind: "ok", step: held });
      else { this.removeKind(k); this.o.onStatus(k, { kind: "error", note }); }
    }
  }

  private tileUrl(k: TileKind): string {
    const st = this.steps[k]!;
    return `${WX_PROTOCOL}://${k}/${st.runMs / 3_600_000}-${st.fhour}/{z}/{x}/{y}`;
  }

  // ── map layers ────────────────────────────────────────────────────────────

  /** put back whatever a style rebuild (globe/flat switch) threw away; a no-op when all is there */
  private readonly reconcile = (): void => {
    const s = this.s, map = this.map;
    if (!s || !this.client || !this.tap) return;
    this.drop(() => { if (!map.getLayer(TAP_ID)) map.addLayer(this.tap!); });
    for (const k of KINDS) {
      if (!s[k] || !this.steps[k]) continue;
      this.drop(() => {
        const id = WX_LAYER[k];
        if (!map.getSource(id)) {
          map.addSource(id, { type: "raster", tiles: [this.tileUrl(k)], tileSize: TILE_PX, maxzoom: TILE_MAX_ZOOM, attribution: "Wind and temperature: NOAA GFS" });
        }
        if (!map.getLayer(id)) {
          const above = map.getStyle().layers.find((l) => ["symbol", "circle", "line"].includes(l.type));
          map.addLayer({
            id, type: "raster", source: id,
            paint: { "raster-opacity": fieldOpacity(k === "wind" ? s.windPct : s.tempPct) as never, "raster-fade-duration": RASTER_FADE_MS },
          }, above?.id);
        }
      });
      this.labelLayer(k, k === "wind" ? s.windLabels : s.tempLabels);
    }
    if (s.wind && this.steps.wind && !this.flow) this.startFlow();
  };

  private labelLayer(k: TileKind, want: boolean): void {
    const map = this.map, id = WX_LABELS[k], src = LABEL_SOURCE[k];
    this.drop(() => {
      if (!want) {
        if (map.getLayer(id)) map.removeLayer(id);
        if (map.getSource(src)) map.removeSource(src);
        delete this.labelsKey[k];
        return;
      }
      if (!map.getSource(src)) {
        map.addSource(src, { type: "geojson", maxzoom: LABEL_MAX_ZOOM, tolerance: 0, data: { type: "FeatureCollection", features: [] } });
        delete this.labelsKey[k];
      }
      if (map.getLayer(id)) return;
      const halo = { "text-color": "#ffffff", "text-halo-color": "rgba(5,10,19,0.92)", "text-halo-width": 1.5 };
      if (k === "wind") {
        map.addLayer({
          id, type: "symbol", source: src,
          layout: {
            "icon-image": ["case", ["get", "calm"], "", "vt-wind-arrow"],
            "icon-rotate": ["get", "rot"],
            // the arrow lies on the MAP: turn or tilt the map and it still points the way the air goes
            "icon-rotation-alignment": "map", "icon-pitch-alignment": "map",
            "icon-size": ["interpolate", ["linear"], ["get", "kt"], 0, 0.62, 40, 0.9],
            "icon-allow-overlap": true, "icon-ignore-placement": true,
            "text-field": ["get", "lbl"], "text-font": ["Open Sans Semibold"], "text-size": 11.5,
            // one fixed side: a label that picks its side makes the map lay all of them out again on every moving frame
            "text-anchor": "left", "text-offset": [1.35, 0], "text-optional": true,
          },
          paint: { "icon-color": "#ffffff", "icon-halo-color": "rgba(5,10,19,0.92)", "icon-halo-width": 1.4, ...halo },
        });
      } else {
        map.addLayer({
          id, type: "symbol", source: src,
          layout: { "text-field": ["get", "lbl"], "text-font": ["Open Sans Semibold"], "text-size": 13.5, "text-padding": 6 },
          paint: halo,
        });
      }
    });
  }

  private paint(): void {
    const s = this.s;
    if (!s) return;
    this.drop(() => {
      if (this.map.getLayer(WX_LAYER.wind)) this.map.setPaintProperty(WX_LAYER.wind, "raster-opacity", fieldOpacity(s.windPct));
      if (this.map.getLayer(WX_LAYER.temp)) this.map.setPaintProperty(WX_LAYER.temp, "raster-opacity", fieldOpacity(s.tempPct));
    });
    this.flow?.setAlpha(Math.min(1, 0.35 + s.windPct / 100));
    this.flow?.setHidden(s.hidden);
  }

  private removeKind(k: TileKind): void {
    this.epoch[k]++;
    delete this.steps[k];
    delete this.labelsKey[k];
    this.labelTiles.clear();
    this.drop(() => {
      for (const l of [WX_LAYER[k], WX_LABELS[k]]) if (this.map.getLayer(l)) this.map.removeLayer(l);
      for (const x of [WX_LAYER[k], LABEL_SOURCE[k]]) if (this.map.getSource(x)) this.map.removeSource(x);
    });
    if (k === "wind") { this.flow?.dispose(); this.flow = null; if (this.tap) this.tap.onFrame = null; }
    this.client?.drop(k);
  }

  /** style calls throw while the map is rebuilding or already gone; the next styledata puts things right */
  private drop(fn: () => void): void {
    try { fn(); } catch (e) { console.debug("[weather] style not ready:", e); }
  }

  // ── arrows ────────────────────────────────────────────────────────────────

  private startFlow(): void {
    const mapCanvas = this.map.getCanvas(), host = mapCanvas.parentElement, tap = this.tap, client = this.client;
    if (!host || !tap || !client) return;
    const still = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.flow = new WindFlow(host, mapCanvas.nextElementSibling, tap, {
      fetchTile: (z, x, y, n) => client.flow(z, x, y, n, this.clearings(z)),
      groundAt: (lon, lat) => (this.s?.terrain ? this.map.queryTerrainElevation([lon, lat]) : null),
      // close in, the whole view has one wind: fewer arrows say it, and the ground stays readable
      perSide: (z) => (z <= 5 ? 13 : z <= 7 ? 11 : 9),
      reducedMotion: still,
    });
    // same frame, same projection as the map: arrows never trail behind the ground
    tap.onFrame = () => this.flow?.draw(performance.now());
    this.paint();
    this.lastFrame = -1;
    this.map.triggerRepaint();
  }

  private clearings(z: number): Clearing[] {
    const s = this.s;
    if (!s) return [];
    return KINDS.filter((k) => s[k] && (k === "wind" ? s.windLabels : s.tempLabels)).map((k) => ({ perSide: labelsPerSide(z, k, s), shift: LABEL_SHIFT[k], px: LABEL_CLEAR_PX[k] }));
  }

  /** the map is still: only the arrows move, at most 60 times a second (half that on a device at its limit) */
  private drawIdle(t: number): void { this.flow?.draw(Math.max(t, performance.now()), isOverloaded() ? 32 : 15); }

  private stream(dt: number, t: number): void {
    const tap = this.tap, s = this.s;
    if (!tap?.fp.valid || !s || s.hidden) return;
    this.shed(dt, t);
    if (s.terrain) this.flow?.sampleGround(t);
    if (tap.frame === this.lastFrame || t - this.lastPick < 100) return;
    this.lastPick = t;
    this.lastFrame = tap.frame;
    this.inView = tap.tilesInView();
    this.flow?.setTiles(this.inView, t);
    // labels stop well before the horizon of a tilted map, where they would pile up
    this.labelView = this.inView.filter((i) => i.far < 1.35);
    // on a globe the edge moves as it turns, so the set of labels is looked at every few degrees
    const edge = tap.fp.t > 0 && tap.cam.zoom < 5 ? `@${Math.round(tap.cam.x * 90)},${Math.round(tap.cam.y * 90)},${Math.round(tap.cam.zoom * 2)}` : "";
    const key = this.labelView.map((i) => `${i.z}/${i.x}/${i.y}`).sort().join(" ") + edge;
    if (key !== this.inViewKey) { this.inViewKey = key; this.labelsKey = {}; }
    // new numbers are laid out by the map itself, which costs a frame: while it moves, a few times a second is plenty
    if (t - this.lastLabels < LABEL_GAP_MS) { this.lastFrame = -1; return; }
    this.labels(s, t);
  }

  /** fewer arrows when frames run long for two seconds, all of them back after five good ones */
  private shed(dt: number, t: number): void {
    const flow = this.flow;
    if (!flow) return;
    this.slowDt += (dt - this.slowDt) * 0.03;
    if (this.slowDt > 34) { this.slowUntil = t + 5_000; flow.density = Math.max(0.4, flow.density - dt / 4_000); }
    else if (t > this.slowUntil) flow.density = Math.min(1, flow.density + dt / 4_000);
  }

  /** not on the rim of the globe, where a number would hang in space */
  private clearOfEdge(p: PointReading): boolean {
    const tap = this.tap;
    return !tap || tap.fp.t <= 0 || horizonSide((p.lon + 180) / 360, latToMercY(p.lat), tap.plane) > 0.5;
  }

  private labels(s: WeatherState, t: number): void {
    const client = this.client;
    if (!client) return;
    const want = KINDS.filter((k) => this.steps[k] && (k === "wind" ? s.windLabels : s.tempLabels) && this.labelsKey[k] !== this.inViewKey);
    if (!want.length) return;
    this.lastLabels = t;
    for (const k of want) this.labelsKey[k] = this.inViewKey;
    const key = this.inViewKey, ids = this.labelView;
    const read = (id: FlowTileId, k: TileKind): Promise<PointReading[]> => {
      const shift = LABEL_SHIFT[k], perSide = labelsPerSide(id.z, k, s);
      const n = 2 ** id.z, x = ((id.x % n) + n) % n, ck = `${id.z}/${x}/${id.y}/${shift}/${perSide}`;
      const hit = this.labelTiles.get(ck);
      if (hit) return Promise.resolve(hit);
      return client.labels({ z: id.z, x0: x, x1: x, y0: id.y, y1: id.y, perSide, shift }).then((pts) => {
        if (this.labelTiles.size > LABEL_TILES_KEPT) this.labelTiles.clear();
        this.labelTiles.set(ck, pts);
        return pts;
      });
    };
    for (const k of want) {
      const epoch = this.epoch[k];
      Promise.all(ids.map((id) => read(id, k))).then((all) => {
        if (epoch !== this.epoch[k] || key !== this.inViewKey || !this.s) return;
        this.drop(() => { (this.map.getSource(LABEL_SOURCE[k]) as GeoJSONSource | undefined)?.setData(labelFeatures(k, all.flat().filter((p) => this.clearOfEdge(p)), this.s!)); });
      }, (e) => console.debug("[weather] labels skipped:", e));
    }
  }
}
