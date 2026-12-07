// mapPerfHud — the `?perf=1` HUD on /data (GridVision overhaul A.5).
//
// The A.5 gate (frame p95 < 16.7 ms on the S24) cannot be measured in the
// sandbox: headless Chromium renders on the CPU (SwiftShader), so its frame
// times are relative only. The owner's phone is the instrument. Opening
// /data with `?perf=1` mounts the shared HUD (render/perfHud.ts) with the
// map's own rows — imagery and DEM tiles loaded / pending, long tasks in the
// last minute, JS heap — and a "copy numbers" button, so a reading from the
// phone can be pasted back as text.
//
// Zero cost without the flag: datamap calls attachMapPerfHud only when
// perfEnabledFromHost() is true; nothing here runs at import.

import { frameCore, type FrameLoop } from "./frameCore.ts";
import { mountPerfHud, perfEnabledFromHost, type HudRow } from "./perfHud.ts";
import { MAP_VIEW_KEY } from "../lib/mapViewMemory.ts";

/** Long tasks are counted over this window (the HUD shows the last minute). */
export const LONG_TASK_WINDOW_MS = 60_000;

export interface TileCounts { loaded: number; pending: number; errored: number }

/** The slice of a MapLibre map the HUD reads (a test passes a shim). */
export interface PerfMapLike {
  getZoom(): number;
  getPitch(): number;
  getCenter(): { lng: number; lat: number };
  getTerrain?(): unknown;
  getProjection?(): { type?: string } | undefined;
  getCanvas?(): { width: number; height: number; getContext?(kind: string): unknown } | undefined;
  getPixelRatio?(): number;
  getStyle?(): { layers?: unknown[]; sources?: Record<string, unknown> } | undefined;
}

/** What the machine is and what the page has decided about it. Every field is
 *  read, never guessed: an unreadable one is null and prints as "n/a". */
export interface DeviceReading {
  /** the WebGL renderer string (the GPU, or the software renderer's name) */
  gpu: string | null;
  /** the map canvas in device pixels: what is actually drawn each frame */
  canvas: { width: number; height: number } | null;
  /** the pixel ratio the map renders at (the governor may have lowered it) */
  mapPixelRatio: number | null;
  /** the page's own device class and its reasons (lib/deviceTier) */
  tier: string | null;
  tierReasons: string[];
  /** the governor's overload flag, and the ratio it last applied (null: never stepped) */
  overloaded: boolean | null;
  governorRatio: number | null;
  cores: number | null;
  memoryGB: number | null;
  /** registry ids of the layers that are on (the page's own view memory) */
  layersOn: string[] | null;
  styleLayers: number | null;
  sources: number | null;
}

/** The layers the page remembers as on, from its own stored record (pure). */
export function layersOnFromStored(raw: string | null): string[] | null {
  if (!raw) return null;
  try {
    const rec = JSON.parse(raw) as { layers?: unknown };
    if (!Array.isArray(rec.layers)) return null;
    return rec.layers.filter((x): x is string => typeof x === "string");
  } catch {
    return null;
  }
}

/** The device lines of the copied reading (pure). */
export function deviceLines(d: DeviceReading): string[] {
  const na = "n/a";
  const megapixels = d.canvas ? (d.canvas.width * d.canvas.height) / 1e6 : null;
  return [
    `gpu: ${d.gpu ?? na}`,
    `canvas: ${d.canvas ? `${d.canvas.width}x${d.canvas.height} (${megapixels!.toFixed(1)} MP drawn per frame)` : na} · map pixel ratio ${d.mapPixelRatio ?? na}`,
    `device class: ${d.tier ?? na}${d.tierReasons.length ? ` (${d.tierReasons.join("; ")})` : ""} · overloaded ${d.overloaded == null ? na : d.overloaded ? "yes" : "no"} · governor ratio ${d.governorRatio ?? "not stepped"}`,
    `cpu cores: ${d.cores ?? na} · device memory: ${d.memoryGB == null ? na : `${d.memoryGB} GB`}`,
    `layers on (${d.layersOn ? d.layersOn.length : na}): ${d.layersOn ? d.layersOn.join(", ") || "none" : na}`,
    `style layers: ${d.styleLayers ?? na} · sources: ${d.sources ?? na}`,
  ];
}

/**
 * One source's tiles by state. MapLibre v5 keeps them in style.tileManagers
 * (sourceCaches before v5); both are private, so this reads defensively and
 * answers null when the source is absent.
 */
export function sourceTileCounts(map: unknown, sourceId: string): TileCounts | null {
  const style = (map as { style?: { tileManagers?: Record<string, unknown>; sourceCaches?: Record<string, unknown> } }).style;
  const tm = (style?.tileManagers?.[sourceId] ?? style?.sourceCaches?.[sourceId]) as { _tiles?: Record<string, { state?: string }> } | undefined;
  if (!tm || !tm._tiles) return null;
  const c: TileCounts = { loaded: 0, pending: 0, errored: 0 };
  for (const t of Object.values(tm._tiles)) {
    if (t.state === "loaded") c.loaded++;
    else if (t.state === "loading" || t.state === "reloading") c.pending++;
    else if (t.state === "errored") c.errored++;
  }
  return c;
}

/** Long tasks seen in a sliding window. Fed by a PerformanceObserver where the
 *  browser has one (Chrome, Android WebView); `record` is the testable seam. */
export class LongTaskMeter {
  private readonly entries: Array<{ at: number; ms: number }> = [];
  private observer: { disconnect(): void } | null = null;
  readonly supported: boolean;

  constructor(private readonly windowMs = LONG_TASK_WINDOW_MS, observe = true) {
    const PO = (globalThis as unknown as {
      PerformanceObserver?: { new (cb: (l: { getEntries(): Array<{ startTime: number; duration: number }> }) => void): { observe(o: object): void; disconnect(): void }; supportedEntryTypes?: readonly string[] };
    }).PerformanceObserver;
    this.supported = !!PO && (PO.supportedEntryTypes ?? []).includes("longtask");
    if (observe && this.supported && PO) {
      const obs = new PO((list) => { for (const e of list.getEntries()) this.record(e.startTime + e.duration, e.duration); });
      obs.observe({ type: "longtask", buffered: false });
      this.observer = obs;
    }
  }

  record(endMs: number, durationMs: number): void {
    this.entries.push({ at: endMs, ms: durationMs });
  }

  /** count and summed duration within the window ending at nowMs */
  read(nowMs: number): { count: number; totalMs: number; worstMs: number } {
    while (this.entries.length && this.entries[0].at < nowMs - this.windowMs) this.entries.shift();
    let total = 0, worst = 0;
    for (const e of this.entries) { total += e.ms; if (e.ms > worst) worst = e.ms; }
    return { count: this.entries.length, totalMs: total, worstMs: worst };
  }

  dispose(): void {
    this.observer?.disconnect();
    this.observer = null;
    this.entries.length = 0;
  }
}

/** JS heap in MB where the browser reports it (Chromium only), else null. */
export function heapMB(): number | null {
  const mem = (globalThis as unknown as { performance?: { memory?: { usedJSHeapSize?: number } } }).performance?.memory;
  const used = mem?.usedJSHeapSize;
  return typeof used === "number" && Number.isFinite(used) ? used / (1024 * 1024) : null;
}

const fmtTiles = (c: TileCounts | null): string =>
  c == null ? "off" : `${c.loaded} / ${c.pending} pend${c.errored ? ` / ${c.errored} 404` : ""}`;

/** The map's rows (pure). */
export function mapPerfRows(input: {
  imagery: TileCounts | null;
  dem: TileCounts | null;
  longTasks: { count: number; totalMs: number; worstMs: number } | null;
  heapMB: number | null;
}): HudRow[] {
  const lt = input.longTasks;
  return [
    { label: "imagery tiles", value: fmtTiles(input.imagery), level: "ok" },
    { label: "DEM tiles", value: fmtTiles(input.dem), level: input.dem && input.dem.pending > 0 && input.dem.loaded === 0 ? "warn" : "ok" },
    {
      // short enough for the 214-px overlay on a 412-px phone (the total is its own row)
      label: "long tasks 60s",
      value: lt == null ? "n/a (browser)" : `${lt.count} · max ${Math.round(lt.worstMs)} ms`,
      level: lt == null || lt.count === 0 ? "ok" : lt.worstMs > 200 ? "bad" : "warn",
    },
    { label: "long task total", value: lt == null ? "n/a (browser)" : `${Math.round(lt.totalMs)} ms`, level: "ok" },
    { label: "JS heap", value: input.heapMB == null ? "n/a (browser)" : `${input.heapMB.toFixed(1)} MB`, level: "ok" },
  ];
}

/** The text the "copy numbers" button puts on the clipboard (pure). */
export function perfReadingText(rows: HudRow[], meta: {
  atIso: string; url: string; userAgent: string; viewport: string; dpr: number;
  camera: { lng: number; lat: number; zoom: number; pitch: number } | null; terrain: boolean | null; projection: string | null;
  device?: DeviceReading;
}): string {
  const cam = meta.camera
    ? `${meta.camera.lat.toFixed(4)},${meta.camera.lng.toFixed(4)} z${meta.camera.zoom.toFixed(2)} pitch ${Math.round(meta.camera.pitch)}`
    : "n/a";
  return [
    `voltrade /data perf reading · ${meta.atIso}`,
    `page: ${meta.url}`,
    `device: ${meta.userAgent}`,
    `viewport: ${meta.viewport} @ DPR ${meta.dpr}`,
    `camera: ${cam} · projection ${meta.projection ?? "n/a"} · terrain ${meta.terrain == null ? "n/a" : meta.terrain ? "on" : "off"}`,
    ...(meta.device ? deviceLines(meta.device) : []),
    ...rows.map((r) => `${r.label}: ${r.value}${r.level === "ok" ? "" : ` (${r.level})`}`),
  ].join("\n");
}

/** The rows the /data overlay SHOWS: frame time, tiles, long tasks, heap. The
 *  full set (draw calls, textures, springs, ...) is in the copied reading;
 *  the short list keeps the overlay clear of the map's controls (measured at
 *  768 with the layers panel open: the full list covered the nav cluster). */
export const MAP_HUD_SHOWN = ["frame p50", "frame p95", "over budget", "imagery tiles", "DEM tiles", "long tasks 60s", "JS heap"] as const;

/** One guarded read: the value, or null when the browser or a lost context
 *  refuses it. Each field of the reading goes through this on its own, so one
 *  blocked API leaves the rest of the reading. */
function attempt<T>(read: () => T | null | undefined): T | null {
  try {
    return read() ?? null;
  } catch {
    return null;
  }
}

/** Read the machine and the page's own decisions about it. */
export function readDevice(map: PerfMapLike): DeviceReading {
  const g = globalThis as unknown as {
    navigator?: { hardwareConcurrency?: number; deviceMemory?: number };
    localStorage?: { getItem(k: string): string | null };
    __vtDeviceTier?: { tier?: string; reasons?: string[] }; __vtOverloaded?: boolean; __vtGovRatio?: number;
  };
  const num = (x: unknown): number | null => (typeof x === "number" && Number.isFinite(x) ? x : null);
  const canvas = attempt(() => map.getCanvas?.());
  const gpu = attempt(() => {
    // the map's own context: asking the same canvas again returns it, never a second one
    const gl = (canvas?.getContext?.("webgl2") ?? canvas?.getContext?.("webgl")) as
      | { getExtension(n: string): { UNMASKED_RENDERER_WEBGL: number } | null; getParameter(p: number): unknown; RENDERER: number }
      | null | undefined;
    if (!gl) return null;
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    const r = gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
    return typeof r === "string" && r ? r : null;
  });
  const tier = attempt(() => g.__vtDeviceTier);
  const style = attempt(() => map.getStyle?.());
  return {
    gpu,
    canvas: canvas ? { width: canvas.width, height: canvas.height } : null,
    mapPixelRatio: attempt(() => num(map.getPixelRatio?.())),
    tier: typeof tier?.tier === "string" ? tier.tier : null,
    tierReasons: Array.isArray(tier?.reasons) ? tier.reasons.filter((x) => typeof x === "string") : [],
    // a classified device with no flag written yet has not been found overloaded
    overloaded: typeof g.__vtOverloaded === "boolean" ? g.__vtOverloaded : tier ? false : null,
    governorRatio: num(g.__vtGovRatio),
    cores: attempt(() => num(g.navigator?.hardwareConcurrency)),
    memoryGB: attempt(() => num(g.navigator?.deviceMemory)),
    layersOn: attempt(() => layersOnFromStored(g.localStorage?.getItem(MAP_VIEW_KEY) ?? null)),
    styleLayers: style && Array.isArray(style.layers) ? style.layers.length : null,
    sources: style?.sources ? Object.keys(style.sources).length : null,
  };
}

/** DEM source ids on /data, in the order the mesh may use them. */
export const DEM_SOURCE_IDS = ["terrain-dem", "ocean-terrain-dem"] as const;

/**
 * Mount the HUD on /data. Call only when perfEnabledFromHost() is true (the
 * function also checks, so a stray call costs nothing). Returns the Law IV
 * disposer: HUD element, frame callback and long-task observer all go.
 */
export function attachMapPerfHud(map: PerfMapLike, opts: { loop?: FrameLoop; enabled?: boolean } = {}): () => void {
  if (!(opts.enabled ?? perfEnabledFromHost())) return () => {};
  const loop = opts.loop ?? frameCore();
  const meter = new LongTaskMeter();
  const g = globalThis as unknown as {
    location?: { href?: string }; navigator?: { userAgent?: string }; innerWidth?: number; innerHeight?: number;
    devicePixelRatio?: number; performance?: { now(): number };
  };
  const now = () => g.performance?.now() ?? Date.now();
  const hud = mountPerfHud(loop, {
    enabled: true,
    // top-left, right of the map's control rail and under the page header:
    // the default bottom-right corner is the map's navigation cluster
    // 72 px clears the rail; on a 390-px phone 52vw left a row 10 px too wide
    placement: { top: "calc(64px + env(safe-area-inset-top, 0px))", left: "72px", "max-width": "min(calc(100vw - 88px), 260px)" },
    shownLabels: MAP_HUD_SHOWN,
    extraRows: () => {
      const dem = DEM_SOURCE_IDS.map((id) => sourceTileCounts(map, id)).find((c) => c != null) ?? null;
      return mapPerfRows({
        imagery: sourceTileCounts(map, "imagery"),
        dem,
        longTasks: meter.supported ? meter.read(now()) : null,
        heapMB: heapMB(),
      });
    },
    copyText: (rows) => {
      let camera: { lng: number; lat: number; zoom: number; pitch: number } | null = null;
      try { const c = map.getCenter(); camera = { lng: c.lng, lat: c.lat, zoom: map.getZoom(), pitch: map.getPitch() }; } catch { camera = null; }
      let terrain: boolean | null = null;
      try { terrain = map.getTerrain ? !!map.getTerrain() : null; } catch { terrain = null; }
      let projection: string | null = null;
      try { projection = map.getProjection?.()?.type ?? "mercator"; } catch { projection = null; }
      return perfReadingText(rows, {
        atIso: new Date().toISOString(), url: g.location?.href ?? "", userAgent: g.navigator?.userAgent ?? "",
        viewport: `${g.innerWidth ?? 0}x${g.innerHeight ?? 0}`, dpr: g.devicePixelRatio ?? 1, camera, terrain, projection,
        device: readDevice(map),
      });
    },
  });
  return () => {
    hud.dispose();
    meter.dispose();
  };
}
