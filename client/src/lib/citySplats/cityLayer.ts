// CITY SPLATS ON THE 3D MAP — the MapLibre layer. Buildings and trees of a scanned city stand on the map's own
// terrain (cityModel.ts says what is in the file; cityRender.ts draws it and is only fetched when a city is near).
//
// Law I: no map.on(...). STREAM step looks where the camera is and starts or frees a city; drawing happens in the
// map's own frame; the fade-in is stepped from the frame's dt. Law II: the satellite picture and terrain are always
// underneath, so nothing blanks while a city loads. Law IV: one city at a time, capped splats, every fetch aborted
// and every GL object freed on dispose. Law V: status() says loading, drawn, or why not.
import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { frameCore, PRIORITY, type FrameLoop } from "../../render/frameCore.ts";
import { registerLayer } from "../../render/layerContract.ts";
import { setGauge } from "../../render/perfMetrics.ts";
import { CITY_KEEP_MS, CITY_SPLATS_LAYER_ID, cityInView, cityOrigin, maxFeatures, MAX_FEATURES_PHONE, vramBudget, type CityFile, type CityIndex } from "./cityModel.ts";
import type { CityRender } from "./cityRender.ts";

export { maxFeatures, vramBudget };
const LOOK_EVERY_MS = 400;
const RETRY_MS = 60_000;

export interface CityStatus { state: "off" | "loading" | "on" | "error"; city: string | null; note: string }

export class CitySplatsLayer implements CustomLayerInterface {
  readonly id = CITY_SPLATS_LAYER_ID;
  readonly type = "custom" as const;
  readonly renderingMode = "3d" as const; // hidden by hills and sunk below ground where the terrain says so

  private readonly map: MapLibreMap;
  private readonly onStatus: (s: CityStatus) => void;
  private readonly phone: boolean;
  private readonly unregister: Array<() => void> = [];
  private gl: WebGL2RenderingContext | null = null;
  private held: CityIndex | null = null;
  private draw: CityRender | null = null;
  private ctl: AbortController | null = null;
  private since = LOOK_EVERY_MS;
  private away = 0;
  private wait = 0;
  private lastFrame = 0;
  private disposed = false;
  status: CityStatus = { state: "off", city: null, note: "" };

  constructor(opts: { map: MapLibreMap; loop?: FrameLoop; phone: boolean; onStatus?: (s: CityStatus) => void }) {
    this.map = opts.map;
    this.phone = opts.phone;
    this.onStatus = opts.onStatus ?? (() => undefined);
    this.unregister.push(
      (opts.loop ?? frameCore()).register((dt) => this.look(dt), PRIORITY.STREAM, { label: "citySplats.look" }),
      registerLayer({ id: CITY_SPLATS_LAYER_ID, maxFeatures, vramBudget, dispose: () => this.dispose() }),
    );
  }

  private say(state: CityStatus["state"], note = ""): void {
    this.status = { state, city: this.held?.name ?? null, note };
    this.onStatus(this.status);
  }

  private look(dt: number): void {
    if (this.disposed || !this.gl) return;
    this.wait = Math.max(0, this.wait - dt);
    if ((this.since += dt) < LOOK_EVERY_MS) return;
    const c = this.map.getCenter(), city = cityInView({ lng: c.lng, lat: c.lat, zoom: this.map.getZoom() }, !!this.held);
    if (city) {
      this.away = 0;
      if (city.id !== this.held?.id && this.wait === 0) { this.free(); void this.load(city); }
    } else if (this.held && (this.away += this.since) > CITY_KEEP_MS) { this.free(); this.say("off"); }
    this.since = 0;
  }

  private async load(city: CityIndex): Promise<void> {
    this.held = city;
    const ctl = (this.ctl = new AbortController());
    const read = async (name: string) => {
      const r = await fetch(`/splats/${name}`, { signal: ctl.signal });
      if (!r.ok) throw new Error(`${name}: ${r.status}`);
      return r;
    };
    try {
      this.say("loading");
      const [file, mod] = await Promise.all([read(`${city.id}.json`).then((r) => r.json() as Promise<CityFile>), import("./cityRender.ts")]);
      if (ctl.signal.aborted || !this.gl) return;
      const draw = (this.draw = new mod.CityRender(this.gl, file, cityOrigin(file.lon, file.lat), this.phone ? MAX_FEATURES_PHONE : maxFeatures, () => this.repaint()));
      this.repaint();
      for (const f of file.files) { // the middle of the city first
        const bytes = new Uint8Array(await (await read(f)).arrayBuffer());
        if (ctl.signal.aborted) return;
        await draw.add(bytes);
        if (ctl.signal.aborted) return;
        setGauge("citySplats.held", draw.count);
        this.say("on");
        this.repaint();
      }
    } catch (e) {
      if (ctl.signal.aborted) return;
      const drew = (this.draw?.count ?? 0) > 0;
      if (!drew) { this.free(); this.wait = RETRY_MS; }
      this.say(drew ? "on" : "error", drew ? "the outskirts did not load" : `3D city did not load (${e instanceof Error ? e.message : String(e)})`);
    }
  }

  private repaint(): void { if (!this.disposed) this.map.triggerRepaint(); }

  private free(): void {
    this.ctl?.abort();
    this.ctl = null;
    this.draw?.dispose();
    this.draw = null;
    this.held = null;
    this.away = 0;
    setGauge("citySplats.held", 0);
  }

  onAdd(_map: MapLibreMap, gl: WebGLRenderingContext | WebGL2RenderingContext): void {
    if (typeof WebGL2RenderingContext !== "undefined" && gl instanceof WebGL2RenderingContext) this.gl = gl;
    else this.say("error", "3D city needs a newer browser");
  }
  onRemove(): void { this.free(); this.gl = null; }

  render(_gl: WebGLRenderingContext | WebGL2RenderingContext, args: CustomRenderMethodInput): void {
    if (!this.draw || this.disposed) return;
    const now = performance.now(), dt = Math.min(100, now - (this.lastFrame || now));
    this.lastFrame = now;
    // the exaggeration the terrain is drawn with this frame; flat ground when terrain is off
    const exag = this.map.getTerrain()?.exaggeration ?? 0;
    if (this.draw.draw(args.defaultProjectionData.fallbackMatrix, args.projectionMatrix, exag, dt)) this.repaint();
  }

  /** Law IV teardown: idempotent. */
  dispose(): void {
    if (this.disposed) return;
    this.free();
    this.disposed = true;
    for (const u of this.unregister.splice(0)) u();
    if (this.map.getLayer(CITY_SPLATS_LAYER_ID)) this.map.removeLayer(CITY_SPLATS_LAYER_ID);
  }
}
