// mapViewMemory — the /data map remembers the view it was left in.
//
// Brief A1 (2026-12-05, human: "the map opens with the layers I had on last
// time … store it per browser and fall back to a sensible default set
// (aircraft, ships, satellite imagery, borders) on a first visit").
//
// What THIS module owns: which layers were on, and the camera (center, zoom,
// bearing, pitch). What it deliberately does NOT own, because each already
// persists per browser under its own key and has its own tests/harness
// battery: the base-map preset (`vt-map-preset`), globe vs flat
// (`vt-map-globe`), the FAA chart base view (lib/aeroCharts) and the terrain
// exaggeration (lib/terrainExag). Terrain on/off is a layer (`terrain`), so
// it rides in the layer list here.
//
// Rules this file encodes (each one has a test in mapViewMemory.test.ts):
//  · versioned schema; anything else in storage — corrupt JSON, another
//    version, wrong shapes, non-finite camera numbers — falls back to the
//    first-visit defaults instead of throwing or half-restoring;
//  · only the layers that were ON are stored, so a layer the user had off is
//    never named and can never be started by a restore (zero-cost-when-off);
//  · a stored id that is no longer in the layer registry is dropped once the
//    registry has loaded; a stored layer the registry lists but that cannot
//    run right now (awaiting a key, feed down) is HELD — not started, not
//    fetched — and kept in the record so it comes back when it is live;
//  · writes are debounced and driven from state (the layer map, a camera
//    sample from the shared frame loop) — never from a map event (Law I);
//  · the harness all-off escape and the crash-recovery safe mode never
//    restore anything.
//
// DOM/React-free: storage and timers are injected so tsx --test drives it.

export const MAP_VIEW_KEY = "vt-map-view";
export const MAP_VIEW_VERSION = 1;

/** First visit (or nothing usable stored): aircraft, ships, satellite
 *  imagery, and the reference lines the human wants on by default: country
 *  borders, state / province borders and time zone lines (Dec 2026). A browser
 *  that has been here before keeps the layers it was left with. */
export const FIRST_VISIT_LAYERS: readonly string[] = ["imagery", "aircraft", "vessels", "boundaries", "boundaries_admin1", "timezones"];

/** Layer toggles are written shortly after they change. */
export const LAYERS_WRITE_DEBOUNCE_MS = 400;
/** The camera is sampled at most this often (from the shared frame loop). */
export const CAMERA_SAMPLE_MS = 1000;
/** …and written only once it has stopped changing for this long, so a
 *  long pan is one write when it ends, not one per sample. The page-hide
 *  flush covers a tab closed mid-gesture. */
export const CAMERA_WRITE_DEBOUNCE_MS = 1500;

/** Guards against a stored record that is not ours or has grown absurd. */
const MAX_LAYER_IDS = 400;
const LAYER_ID_RE = /^[a-z0-9_]{1,64}$/;

export interface MapCamera {
  lng: number;
  lat: number;
  zoom: number;
  bearing: number;
  pitch: number;
}

export interface MapViewRecord {
  v: typeof MAP_VIEW_VERSION;
  /** ids of the layers that were on (sorted, unique) */
  layers: string[];
  camera: MapCamera | null;
}

export interface KVStore {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export interface RegistryRow {
  id: string;
  status: string;
}

const finite = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);

/** Bearing into (-180, 180]. */
function wrapBearing(b: number): number {
  let r = ((b + 180) % 360 + 360) % 360 - 180;
  if (r === -180) r = 180;
  return r;
}

/** Validate + clamp a camera. Null when any field is missing or non-finite —
 *  a half-valid camera is not restored. Ranges: latitude inside Web
 *  Mercator's limit, longitude wrapped, zoom within what MapLibre accepts,
 *  pitch within the map's own maxPitch (84, datamap.tsx). */
export function sanitizeCamera(x: unknown): MapCamera | null {
  if (!x || typeof x !== "object") return null;
  const c = x as Record<string, unknown>;
  if (!finite(c.lng) || !finite(c.lat) || !finite(c.zoom) || !finite(c.bearing) || !finite(c.pitch)) return null;
  const lng = ((c.lng + 180) % 360 + 360) % 360 - 180;
  return {
    lng: Math.round(lng * 1e6) / 1e6,
    lat: Math.round(Math.min(85, Math.max(-85, c.lat)) * 1e6) / 1e6,
    zoom: Math.round(Math.min(24, Math.max(-2, c.zoom)) * 1e3) / 1e3,
    bearing: Math.round(wrapBearing(c.bearing) * 10) / 10,
    pitch: Math.round(Math.min(84, Math.max(0, c.pitch)) * 10) / 10,
  };
}

function cleanIds(x: unknown): string[] | null {
  if (!Array.isArray(x) || x.length > MAX_LAYER_IDS) return null;
  const out = new Set<string>();
  for (const id of x) {
    if (typeof id !== "string" || !LAYER_ID_RE.test(id)) return null;
    out.add(id);
  }
  return Array.from(out).sort();
}

/** Parse a stored value. Null for anything that is not a valid record of
 *  THIS schema version — the caller then uses the first-visit defaults. */
export function parseMapView(raw: string | null): MapViewRecord | null {
  if (raw == null || raw === "") return null;
  let j: unknown;
  try { j = JSON.parse(raw); } catch { return null; }
  if (!j || typeof j !== "object") return null;
  const r = j as Record<string, unknown>;
  if (r.v !== MAP_VIEW_VERSION) return null;
  const layers = cleanIds(r.layers);
  if (!layers) return null;
  const camera = r.camera == null ? null : sanitizeCamera(r.camera);
  // a camera that is present but broken invalidates only the camera
  return { v: MAP_VIEW_VERSION, layers, camera };
}

export function readMapView(store: KVStore): MapViewRecord | null {
  try { return parseMapView(store.getItem(MAP_VIEW_KEY)); } catch { return null; }
}

export function serializeMapView(rec: MapViewRecord): string {
  return JSON.stringify({ v: rec.v, layers: rec.layers, camera: rec.camera });
}

export interface BootView {
  /** the page's initial layer on/off map */
  layers: Record<string, boolean>;
  /** the camera to open on; null = the map's own default */
  camera: MapCamera | null;
  /** true when this boot came from a stored record */
  restored: boolean;
  /** false under the harness all-off escape: nothing is written either */
  persist: boolean;
}

/**
 * Decide what the map opens with.
 *  · allOff (harness kill switch, sessionStorage vt-layers-all-off): only the
 *    base imagery, nothing restored, nothing persisted.
 *  · safe (the previous start crashed, or ?safe=1 / ?reset=1): the
 *    persisted configuration is not trusted — first-visit defaults, the
 *    map's default camera. The defaults are then saved like any state, so a
 *    stored set that keeps killing the start cannot alternate with recovery.
 *  · otherwise the stored record, or the first-visit defaults without one.
 */
export function bootMapView(rec: MapViewRecord | null, opts: { allOff: boolean; safe: boolean }): BootView {
  if (opts.allOff) return { layers: { imagery: true }, camera: null, restored: false, persist: false };
  const toMap = (ids: readonly string[]) => Object.fromEntries(ids.map((id) => [id, true])) as Record<string, boolean>;
  if (opts.safe || !rec) return { layers: toMap(FIRST_VISIT_LAYERS), camera: null, restored: false, persist: true };
  return { layers: toMap(rec.layers), camera: rec.camera, restored: true, persist: true };
}

/**
 * Check the opening layer set against the registry once it has loaded.
 * Returns the same `enabled` object when nothing changes (React bail-out).
 *  · an id the registry no longer lists is dropped (removed layer);
 *  · an id the registry lists with a status other than "live" (the panel's
 *    toggleable rule) is switched off and returned in `held`, so it is not
 *    fetched while it cannot run, and is still saved (see layersToSave).
 */
export function reconcileLayers(
  enabled: Record<string, boolean>,
  registry: readonly RegistryRow[],
): { enabled: Record<string, boolean>; held: string[] } {
  if (!registry.length) return { enabled, held: [] };
  const status = new Map(registry.map((r) => [r.id, r.status]));
  const held: string[] = [];
  let next: Record<string, boolean> | null = null;
  for (const [id, on] of Object.entries(enabled)) {
    if (!on) continue;
    const st = status.get(id);
    if (st === "live") continue;
    if (st !== undefined) held.push(id);
    next ??= { ...enabled };
    delete next[id];
  }
  return { enabled: next ?? enabled, held: held.sort() };
}

/** The ids to store: every layer that is on, plus the held ones (each
 *  still in the registry, or the registry has not loaded). */
export function layersToSave(
  enabled: Record<string, boolean>,
  held: readonly string[],
  registryIds?: ReadonlySet<string>,
): string[] {
  const out = new Set<string>();
  for (const [id, on] of Object.entries(enabled)) if (on && LAYER_ID_RE.test(id)) out.add(id);
  for (const id of held) if (!registryIds || registryIds.has(id)) out.add(id);
  return Array.from(out).sort();
}

/** Minimal camera surface — MapLibre's Map satisfies it. */
export interface CameraSource {
  getCenter(): { lng: number; lat: number };
  getZoom(): number;
  getBearing(): number;
  getPitch(): number;
}

export function readCamera(map: CameraSource): MapCamera | null {
  try {
    const c = map.getCenter();
    return sanitizeCamera({ lng: c.lng, lat: c.lat, zoom: map.getZoom(), bearing: map.getBearing(), pitch: map.getPitch() });
  } catch {
    return null;
  }
}

export interface TimerApi {
  set(fn: () => void, ms: number): unknown;
  clear(handle: unknown): void;
}

const defaultTimers: TimerApi = {
  set: (fn, ms) => setTimeout(fn, ms),
  clear: (h) => clearTimeout(h as ReturnType<typeof setTimeout>),
};

/**
 * Debounced writer. Holds the latest layers + camera and writes the whole
 * record when a debounce expires or on flush(). A write that would store
 * the same bytes as the last one is skipped; storage errors (quota,
 * private mode) are swallowed — remembering is a convenience, never a
 * reason for the map to fail.
 */
export class MapViewWriter {
  private layers: string[];
  private camera: MapCamera | null;
  private last: string | null;
  private timer: unknown = null;
  private disposed = false;
  writes = 0;
  /** storage writes that threw (quota, private mode) */
  failures = 0;

  constructor(
    private readonly store: KVStore,
    initial: { layers: readonly string[]; camera: MapCamera | null },
    private readonly timers: TimerApi = defaultTimers,
  ) {
    this.layers = [...initial.layers].sort();
    this.camera = initial.camera;
    let raw: string | null = null;
    try { raw = store.getItem(MAP_VIEW_KEY); } catch { raw = null; } // storage blocked: nothing on record
    this.last = raw;
  }

  setLayers(ids: readonly string[]): void {
    const next = Array.from(new Set(ids)).sort();
    if (next.length === this.layers.length && next.every((id, i) => id === this.layers[i])) {
      // unchanged from what we hold; still make sure it reached storage once
      if (this.last !== this.payload()) this.schedule(LAYERS_WRITE_DEBOUNCE_MS);
      return;
    }
    this.layers = next;
    this.schedule(LAYERS_WRITE_DEBOUNCE_MS);
  }

  setCamera(cam: MapCamera | null): void {
    if (!cam || sameCamera(cam, this.camera)) return;
    this.camera = cam;
    this.schedule(CAMERA_WRITE_DEBOUNCE_MS);
  }

  /** Write now if anything is pending (page hide, unmount). */
  flush(): void {
    if (this.timer != null) { this.timers.clear(this.timer); this.timer = null; }
    this.write();
  }

  dispose(): void {
    this.flush();
    this.disposed = true;
  }

  private payload(): string {
    return serializeMapView({ v: MAP_VIEW_VERSION, layers: this.layers, camera: this.camera });
  }

  private schedule(ms: number): void {
    if (this.disposed) return;
    if (this.timer != null) this.timers.clear(this.timer);
    this.timer = this.timers.set(() => { this.timer = null; this.write(); }, ms);
  }

  private write(): void {
    if (this.disposed) return;
    const p = this.payload();
    if (p === this.last) return;
    try {
      this.store.setItem(MAP_VIEW_KEY, p);
      this.last = p;
      this.writes++;
    } catch {
      // quota / private mode: keep the map working, and count it (`failures`)
      this.failures++;
    }
  }
}

/** Minimal window/document surfaces for onPageLeave (injectable in tests). */
export interface LeaveTargets {
  win: { addEventListener(t: "pagehide", f: () => void): void; removeEventListener(t: "pagehide", f: () => void): void };
  doc: {
    visibilityState: string;
    addEventListener(t: "visibilitychange", f: () => void): void;
    removeEventListener(t: "visibilitychange", f: () => void): void;
  };
}

/** Run `fn` when the page may be about to go away: pagehide, or the tab
 *  going hidden (phones discard background tabs with no pagehide). This is
 *  a save trigger only — never a poller or a refresh (those use
 *  lib/tabResume). Returns the unsubscribe. */
export function onPageLeave(fn: () => void, t?: LeaveTargets): () => void {
  const targets: LeaveTargets | null = t ?? (typeof window !== "undefined" && typeof document !== "undefined"
    ? { win: window, doc: document } : null);
  if (!targets) return () => {};
  const onVis = () => { if (targets.doc.visibilityState === "hidden") fn(); };
  targets.win.addEventListener("pagehide", fn);
  targets.doc.addEventListener("visibilitychange", onVis);
  return () => {
    targets.win.removeEventListener("pagehide", fn);
    targets.doc.removeEventListener("visibilitychange", onVis);
  };
}

/** Cameras equal to the precision we store (sanitizeCamera's rounding). */
export function sameCamera(a: MapCamera | null, b: MapCamera | null): boolean {
  if (!a || !b) return a === b;
  return a.lng === b.lng && a.lat === b.lat && a.zoom === b.zoom && a.bearing === b.bearing && a.pitch === b.pitch;
}
