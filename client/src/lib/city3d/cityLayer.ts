// THE 3D CITY ON THE TERRAIN MAP. Tiles of buildings and trees stand on the map's own terrain; the ground, roads and
// every other layer stay as they are. See worldGrid.ts (what is asked for), quality.ts (how much this device draws).
//
// Law I: no map.on(...). A STREAM step looks at the camera and starts or drops tiles; drawing happens in the map's own
// frame. Law II: a tile rises when it is whole; the ground under it never blanks. Law IV: only tiles in the picture are
// asked for, at most the quality step's count is held, every fetch is aborted and every GL object freed on dispose.
// Law V: status() says what is drawn, loading or failed.
import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import type { SplatMesh } from "@sparkjsdev/spark";
import { frameCore, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { ESRI_IMAGERY_TILES } from "../baseImagery.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { originAt } from "./camera.ts";
import type { CityRender, Drawn } from "./cityRender.ts";
import type { MeshTile } from "./meshTile.ts";
import { Governor } from "./quality.ts";
import type { LookFiles } from "./looks.ts";
import { cityAt, placeAbout, RegionTiles } from "./regions.ts";
import { TileHelper } from "./tileHelper.ts";
import type { TreeRender } from "./treeRender.ts";
import type { TreePhoto } from "./treeTile.ts";
import { photoSetFor, type CityPhotoSet } from "@shared/cityPhotoSets";
import { lookedAt, MIN_ZOOM, STEPS, TILE_Z, wanted, type GridIndex, type RoofPx, type Want } from "./worldGrid.ts";

export const CITY_LAYER_ID = "vt-city3d";
/** hard cap on buildings' parts held (150 tiles at the average of the densest city measured) */
export const maxFeatures = 400_000;
const CITY_MB = 420, PHOTO_MB = 270;
/** the city's own share, and what eight photos for its walls take on top (computers only) */
export const vramBudget = CITY_MB + PHOTO_MB; // MB
const LOOK_EVERY_MS = 160;
const PARALLEL = 4;
const RETRY_MS = 30_000;
const KEEP_AWAY_MS = 45_000;

/** the most graphics memory held, bytes: Law IV's phone budget is shared with the map, so the city takes less of it.
 * Photos on the walls come on top of a computer's share, never of a phone's: inside it they left no room for half of the buildings */
export function memoryFor(phone: boolean, photoBytes = PHOTO_MB * 1e6): number { return phone ? 200e6 : CITY_MB * 1e6 + Math.min(photoBytes, PHOTO_MB * 1e6); }

/** A phone or a tablet: a small screen, or a finger as the main pointer. `width`, `height`: the whole screen's, never the window's.
 * A laptop at 150% keeps 551 of its 720 dots under the browser's bars, and counted as a phone by its window it lost the photos on the walls.
 * A phone that asks for the desktop page reports a wide one, and its graphics memory is no larger for it: the finger tells. */
export function handheld(width: number, height: number, finger: boolean): boolean { return finger || Math.min(width, height) < 500; }

export interface CityStatus { state: "off" | "loading" | "on" | "error"; note: string; step: number; about: string }
interface Held { want: Want; files: GridIndex["tiles"][string]; drawn: Drawn | null; trees: SplatMesh | null; treeExag: number; ctl: AbortController; busy: number; failedAt: number; seen: number; roofAsked: number; treesAsked: boolean; ready: boolean }

export class CityLayer implements CustomLayerInterface {
  readonly id = CITY_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "3d" as const;
  private readonly map: MapLibreMap;
  private readonly indexUrl: string;
  private readonly onStatus: (s: CityStatus) => void;
  private readonly off: Array<() => void> = [];
  readonly governor: Governor;
  private index: GridIndex | null = null;
  private indexAt = 0;
  private regions: RegionTiles | null = null;
  private about = "";
  private asking = false;
  private gl: WebGL2RenderingContext | null = null;
  private draw: CityRender | null = null;
  private drawAsked = false;
  private trees: TreeRender | null = null;
  private treesAsked = false;
  private readonly held = new Map<string, Held>();
  private since = LOOK_EVERY_MS;
  private clock = 1;
  private away = 0;
  private lastFrame = 0;
  private lastCam = "";
  private matrix: ArrayLike<number> | null = null;
  private exag = 0;
  private disposed = false;
  private error = "";
  private readonly phone: boolean;
  private readonly lookCtl = new AbortController();
  /** builds the tiles away from the page: two on a computer, one on a phone */
  private helper: TileHelper;
  private photos: { set: CityPhotoSet; ctl: AbortController; on: boolean; failedAt: number } | null = null;
  status: CityStatus = { state: "off", note: "", step: 0, about: "" };

  constructor(opts: { map: MapLibreMap; loop?: FrameLoop; phone: boolean; memoryGB?: number; indexUrl?: string; onStatus?: (s: CityStatus) => void }) {
    this.map = opts.map;
    this.indexUrl = opts.indexUrl ?? "/city3d/index.json";
    this.onStatus = opts.onStatus ?? (() => undefined);
    this.phone = opts.phone;
    this.helper = this.helpers();
    this.governor = new Governor(opts);
    this.off.push(
      (opts.loop ?? frameCore()).register((dt) => this.look(dt), PRIORITY.STREAM, { label: "city3d.look" }),
      registerLayer({ id: CITY_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  /** tiles standing on the map, for the harness and the settings row */
  get count(): number { let n = 0; for (const h of this.held.values()) if (h.drawn) n++; return n; }
  get loading(): number { let n = 0; for (const h of this.held.values()) if (h.busy) n++; return n; }

  private say(): void {
    const loading = this.loading, count = this.count;
    const state = this.error && !count ? "error" : loading && !count ? "loading" : count ? "on" : "off", note = this.error;
    if (state === this.status.state && note === this.status.note && this.governor.step === this.status.step && this.about === this.status.about) return;
    this.status = { state, note, step: this.governor.step, about: this.about };
    this.onStatus(this.status);
  }

  private at(): ReturnType<typeof lookedAt> {
    const t = this.map.transform, c = this.map.getCenter();
    try { const e = t.getCameraLngLat(); return lookedAt(c, this.map.getZoom(), { lng: e.lng, lat: e.lat, altM: t.getCameraAltitude() }); } catch { return lookedAt(c, this.map.getZoom()); /* a map with no camera of its own */ }
  }

  private look(dt: number): void {
    if (this.disposed || !this.gl) return;
    this.clock += dt;
    if ((this.since += dt) < LOOK_EVERY_MS) return;
    const step = this.since; this.since = 0;
    const c = this.at(), zoom = c.zoom;
    if (zoom < MIN_ZOOM - 0.3) {
      if (this.held.size && (this.away += step) > KEEP_AWAY_MS) { this.dropAll(); this.say(); }
      return;
    }
    this.away = 0;
    if (!this.index) { void this.loadIndex(); return; }
    const at = originAt(c.lng, c.lat), q = STEPS[this.governor.step];
    const tx = Math.floor(at.x * 2 ** TILE_Z), ty = Math.floor(at.y * 2 ** TILE_Z);
    this.regions?.step(tx, ty, Math.ceil(q.radiusM * at.unitsPerM * 2 ** TILE_Z) + 1, this.clock).catch((e: unknown) => { this.error = `part of the 3D city list did not load (${e instanceof Error ? e.message : String(e)})`; this.say(); });
    const by = this.photos?.on ? [...new Set(this.photos.set.photos.map((p) => `${p.by} (${p.license})`))].join(", ") : "";
    this.about = (this.regions?.here(tx, ty)?.about ?? placeAbout(tx, ty)) + (by ? ` Photos on the walls here: ${by}, Wikimedia Commons.` : "");
    const list = wanted(this.index, { x: at.x, y: at.y, zoom, unitsPerM: at.unitsPerM, mercToClip: this.matrix ?? undefined }, q);
    if (!this.draw) { if (list.length) void this.startDraw(at); return; }
    this.lookPhotos(c.lng, c.lat);
    this.exag = this.map.getTerrain()?.exaggeration ?? 0;
    for (const w of list) {
      let h = this.held.get(w.key);
      if (!h) { h = { want: w, files: this.index.tiles[w.key], drawn: null, trees: null, treeExag: 0, ctl: new AbortController(), busy: 0, failedAt: 0, seen: 0, roofAsked: 0, treesAsked: false, ready: false }; this.held.set(w.key, h); }
      h.want = w; h.seen = this.clock;
    }
    // over the count: let go of what has been out of the picture longest; a tile still wanted always stays
    // over the memory: the same, two at a time, and nothing more is fetched until there is room (the nearest came first)
    const room = memoryFor(this.phone, this.draw.photoBytes), full = this.draw.bytes > room;
    // walls before sharper roofs once memory gets short: a missing block shows, a soft roof far away does not
    const wallsFirst = this.draw.bytes > room * 0.6 && list.some((w) => { const h = this.held.get(w.key)!; return !h.ready && !h.failedAt; });
    if (full || this.held.size > q.tiles) {
      const old = [...this.held].filter(([, h]) => h.seen !== this.clock).sort((a, b) => a[1].seen - b[1].seen);
      for (const [k, h] of old.slice(0, Math.max(full ? 2 : 0, this.held.size - q.tiles))) this.drop(k, h);
    }
    let busy = 0;
    for (const h of this.held.values()) busy += h.busy;
    for (const w of list) {
      if (busy >= PARALLEL) break;
      const h = this.held.get(w.key)!, t = h.files;
      if (h.busy || (h.failedAt && this.clock - h.failedAt < RETRY_MS)) continue;
      if (full && (!h.ready || h.roofAsked < w.roofPx)) continue;
      if (!h.ready) { busy++; void this.run(h, () => this.loadBuildings(h)); }
      else if (h.drawn && h.roofAsked < w.roofPx && !wallsFirst) { busy++; h.roofAsked = w.roofPx; void this.run(h, () => this.loadRoof(h, w.roofPx)); }
      else if (w.trees && (!h.treesAsked || (h.trees && Math.abs(h.treeExag - this.exag) > 0.01 && !this.map.isMoving()))) { busy++; h.treesAsked = true; void this.run(h, () => this.loadTrees(h)); }
    }
    for (const h of this.held.values()) if (h.trees) { const show = h.want.trees && h.seen === this.clock; if (h.trees.visible !== show) { h.trees.visible = show; this.repaint(); } }
    this.trees?.budget(Math.max(1, q.treeSplats));
    this.say();
  }

  private async run(h: Held, job: () => Promise<void>): Promise<void> {
    h.busy = 1;
    try { await job(); h.failedAt = 0; this.error = ""; } catch (e) {
      if (!h.ctl.signal.aborted) { h.failedAt = this.clock; this.error = `part of the 3D city did not load (${e instanceof Error ? e.message : String(e)})`; }
    } finally { h.busy = 0; if (!this.disposed) { this.say(); this.repaint(); } }
  }

  private async read(name: string, signal: AbortSignal): Promise<Response> {
    const r = await fetch(name.startsWith("/") ? name : this.index!.base + name, { signal });
    if (!r.ok) throw new Error(`${r.status}`);
    return r;
  }

  private async loadIndex(): Promise<void> {
    if (this.asking || (this.indexAt && this.clock - this.indexAt < RETRY_MS)) return;
    this.asking = true; this.indexAt = this.clock;
    try {
      const r = await fetch(this.indexUrl);
      if (!r.ok) throw new Error(`${r.status}`);
      this.index = (await r.json()) as GridIndex;
      this.regions ??= new RegionTiles(this.index.tiles);
      this.error = "";
    } catch (e) { this.error = `3D city did not load (${e instanceof Error ? e.message : String(e)})`; } finally { this.asking = false; if (!this.disposed) this.say(); }
  }

  private async startDraw(at: ReturnType<typeof originAt>): Promise<void> {
    if (this.drawAsked) return;
    this.drawAsked = true;
    try {
      const { CityRender } = await import("./cityRender.ts");
      if (!this.disposed && this.gl) { this.draw = new CityRender(this.gl, at, this.phone ? 1024 : 2048); void this.loadLooks(); }
    } catch (e) { this.error = `3D city did not start (${e instanceof Error ? e.message : String(e)})`; this.say(); }
  }

  /** Plain walls stand until the pictures are here, and stay if they never come. */
  private async loadLooks(): Promise<void> {
    const f = (this.index as (GridIndex & { looks?: LookFiles }) | null)?.looks;
    if (!f || !this.draw) return;
    try {
      const { loadLooks } = await import("./looks.ts");
      const l = await loadLooks(this.index!.base, f, this.phone ? 256 : 512, this.draw.anisotropy, this.lookCtl.signal);
      if (this.draw) this.draw.dress(l); this.repaint();
    } catch (e) { if (!this.lookCtl.signal.aborted) console.warn(`[3D city] wall pictures did not load, walls stay plain: ${e instanceof Error ? e.message : String(e)}`); }
  }

  /** Real photos for the walls, where a set was taken. Drawn walls stand until they are here, and stay if they never come. Not on phones: they take more memory than a phone's share. */
  private lookPhotos(lng: number, lat: number): void {
    if (this.phone || !this.draw) return;
    const p = this.photos, set = photoSetFor(lng, lat, p?.set);
    if (p && set !== p.set) { p.ctl.abort(); this.draw.dropPhotos(); this.photos = null; }
    if (this.photos) { const q = this.photos; if (q.failedAt && this.clock - q.failedAt > RETRY_MS * 10) this.photos = null; return; }
    if (set) void this.loadPhotos((this.photos = { set, ctl: new AbortController(), on: false, failedAt: 0 }));
  }
  private async loadPhotos(p: NonNullable<CityLayer["photos"]>): Promise<void> {
    try {
      const [{ loadPhotos, packPhotos, photoCams, PACKED_PX, PLAIN_PX }, { PHOTO_WATER }] = await Promise.all([import("./photo.ts"), import("./photoWater.ts")]), packs = this.draw!.packs, px = packs ? PACKED_PX : PLAIN_PX, { cams, not, more } = photoCams(p.set, px);
      const pictures = packs ? { px, packed: await packPhotos(cams, px, p.ctl.signal) } : { px, plain: await loadPhotos(cams, px, p.ctl.signal) };
      if (p.ctl.signal.aborted || !this.draw) return;
      const o = this.draw.origin, at = originAt(p.set.lng, p.set.lat);
      this.draw.setPhotos(cams, not, (at.x - o.x) / o.unitsPerM, -(at.y - o.y) / o.unitsPerM, pictures, { ...more, water: PHOTO_WATER[p.set.id] }); p.on = true; this.repaint();
    } catch (e) { if (!p.ctl.signal.aborted) { p.failedAt = this.clock; console.warn(`[3D city] photos did not load, walls stay drawn: ${e instanceof Error ? e.message : String(e)}`); } }
  }

  private async loadBuildings(h: Held): Promise<void> {
    const t = h.files, names = [t.b, t.o, t.s].flatMap((f) => (f ? [f[0]] : []));
    const parts = await Promise.all(names.map(async (n) => this.helper.build({ walls: await (await this.read(n, h.ctl.signal)).arrayBuffer(), city: cityAt(h.want.x, h.want.y) }) as Promise<MeshTile>));
    if (h.ctl.signal.aborted || !this.draw) return;
    if (parts.length) h.drawn = this.draw.add(h.want.x, h.want.y, parts);
    h.ready = true;
    setGauge("city3d.tiles", this.count);
  }

  private async loadRoof(h: Held, px: RoofPx): Promise<void> {
    const img = h.files.r ? await createImageBitmap(await (await this.read(h.files.r[0], h.ctl.signal)).blob(), { resizeWidth: px, resizeHeight: px, resizeQuality: "high" }) : await this.mapPhoto(h, px);
    if (h.ctl.signal.aborted || !h.drawn || !this.draw) { img.close(); return; }
    this.draw.roof(h.drawn, img);
    setGauge("city3d.mb", Math.round(this.draw.bytes / 1e6));
  }

  /** No roof photo of its own: the map's own aerial picture, from the tiles the ground under it is drawn with. */
  private async mapPhoto(h: Held, px: RoofPx): Promise<ImageBitmap> {
    const deep = px === 896 ? 2 : px === 448 ? 1 : 0, n = 2 ** deep, c = new OffscreenCanvas(256 * n, 256 * n), g = c.getContext("2d")!;
    await Promise.all(Array.from({ length: n * n }, async (_, i) => {
      const a = i % n, b = Math.floor(i / n), u = ESRI_IMAGERY_TILES.replace("{z}", String(TILE_Z + deep)).replace("{x}", String(h.want.x * n + a)).replace("{y}", String(h.want.y * n + b)), r = await fetch(u, { signal: h.ctl.signal });
      if (!r.ok) throw new Error(`${r.status}`);
      const t = await createImageBitmap(await r.blob()); g.drawImage(t, a * 256, b * 256, 256, 256); t.close();
    }));
    return c.transferToImageBitmap();
  }

  private async loadTrees(h: Held): Promise<void> {
    if (!this.trees) {
      if (this.treesAsked) { h.treesAsked = false; return; }
      this.treesAsked = true;
      const { TreeRender } = await import("./treeRender.ts");
      if (this.disposed || !this.draw) return;
      this.trees = new TreeRender(this.draw, STEPS[this.governor.step].treeSplats, () => this.repaint());
    }
    const exag = this.exag, trees = await (await this.read(h.files.t![0], h.ctl.signal)).arrayBuffer(), photo = await this.treePhoto(h);
    if (h.ctl.signal.aborted) return;
    const { spz, unitsPerM } = (await this.helper.build({ trees, exag, photo })) as { spz: Uint8Array; unitsPerM: number };
    if (h.ctl.signal.aborted || !this.trees) return;
    const m = await this.trees.add(h.want.x, h.want.y, unitsPerM, spz);
    if (!m) return;
    if (h.ctl.signal.aborted) { this.trees.remove(m); return; }
    if (h.trees) this.trees.remove(h.trees);
    h.trees = m; h.treeExag = exag;
  }

  /** what the ground under the trees looks like from above: the leaves take their greens from it, or keep their own when it does not come */
  private async treePhoto(h: Held): Promise<TreePhoto | undefined> {
    try {
      const img = await this.mapPhoto(h, 448), size = img.width, g = new OffscreenCanvas(size, size).getContext("2d", { willReadFrequently: true })!; g.drawImage(img, 0, 0); img.close();
      return { size, rgba: g.getImageData(0, 0, size, size).data };
    } catch { return undefined; /* a picture that did not come is no reason to leave the trees out */ }
  }

  private repaint(): void { if (!this.disposed) this.map.triggerRepaint(); }
  private drop(key: string, h: Held): void {
    h.ctl.abort();
    if (h.trees) this.trees?.remove(h.trees);
    if (h.drawn) this.draw?.remove(h.drawn);
    this.held.delete(key);
  }
  private dropAll(): void { for (const [k, h] of [...this.held]) this.drop(k, h); setGauge("city3d.tiles", 0); }

  onAdd(_map: MapLibreMap, gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    if (typeof WebGL2RenderingContext !== "undefined" && gl instanceof WebGL2RenderingContext) this.gl = gl;
    else { this.error = "the 3D city needs a newer browser"; this.say(); }
  }
  onRemove(): void { this.free(); this.gl = null; }

  render(_gl: WebGLRenderingContext | WebGL2RenderingContext, args: CustomRenderMethodInput): void {
    if (this.disposed) return;
    const m = args.defaultProjectionData.fallbackMatrix, now = performance.now(), dt = now - (this.lastFrame || now);
    this.lastFrame = now;
    this.matrix = m;
    if (!this.draw || !this.held.size) return;
    // only frames in which the camera really moved say how fast this device is
    const cam = `${m[0]},${m[5]},${m[12]},${m[13]}`;
    if (cam !== this.lastCam && this.governor.frame(dt, now)) this.say();
    const moved = cam !== this.lastCam; this.lastCam = cam;
    this.draw.simple = this.governor.step < 2; this.trees?.pace(moved, now);
    const c = this.at();
    if (this.draw.draw(m, args.projectionMatrix, this.map.getTerrain()?.exaggeration ?? 0, Math.min(100, dt), originAt(c.lng, c.lat))) this.repaint();
  }

  private helpers(): TileHelper { return new TileHelper(this.phone ? 1 : 2); }
  private free(): void {
    this.dropAll();
    this.helper.dispose(); this.helper = this.helpers();
    this.photos?.ctl.abort(); this.photos = null;
    this.trees?.dispose(); this.trees = null; this.treesAsked = false;
    this.draw?.dispose(); this.draw = null; this.drawAsked = false;
  }

  /** Law IV teardown: idempotent. */
  dispose(): void {
    if (this.disposed) return;
    this.free();
    this.disposed = true;
    this.lookCtl.abort();
    this.regions?.dispose();
    for (const u of this.off.splice(0)) u();
    // leaving the map page removes the map before this runs, and a removed map has no style: getLayer throws there.
    // Uncaught, that took the whole site to "Something went wrong" (2026-12-27).
    try {
      if (this.map.getLayer(CITY_LAYER_ID)) this.map.removeLayer(CITY_LAYER_ID);
    } catch (err) { console.debug("[VT] 3D city layer already gone with the map:", err); }
  }
}
