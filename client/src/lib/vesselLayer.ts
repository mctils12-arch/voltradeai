// SHIPS IN 3D — draws each ship in view as a lit model of its AIS class,
// stretched to the length and beam it broadcasts (lib/models/shipTypes.ts says
// what each shape stands for; every one is a general class shape and the card
// says so). Below VESSEL_3D_MIN_ZOOM the flat class symbols own the map.
//
// HAND-OFF is all or nothing: models show only when EVERY ship in view that
// has a known class can be drawn as one, and only then are those symbols
// hidden. While a model is loading, or in a harbour too crowded for the
// machine's triangle budget, the symbols stay. A ship is never missing, and
// never drawn twice.
//
// THE SELECTED SHIP is the exception: tapping it shows its model large at any
// zoom, as a tapped satellite's or plane's is, and hides that one symbol.

import type { CustomLayerInterface, CustomRenderMethodInput, Map as MapLibreMap } from "maplibre-gl";
import { FrameProjection, customLayerTransition, projectFrameClip } from "./glElev.js";
import { isOverloaded, type TierReading } from "./deviceTier.js";
import { lonLatToMercator } from "./orbital/satBuffer.js";
import { SmoothPass } from "./models/smoothPass.js";
import { CLOSE_MIN_PX, CraftField, DEPTH_SLICE_NEAR, chooseClose, closeModel, viewMargin, metresPerPx, craftFloorPx, craftTriangleBudget, craftTris, cssPixelRatio, freeShortSide, planCraft, requestCraft, selectedPx, type CraftCandidate, type CraftItem } from "./models/craftField.js";
import { shipModelFor, shipScale } from "./models/shipTypes.js";
import { applyFeatureCap } from "../render/layerContract.js";

export const VESSEL_3D_MIN_ZOOM = 11;
export const VESSEL_HI_ZOOM = 12;
const PLAN_MS = 300;
/** the open ship glides to its next report for this long, evenly; the view that holds it goes the same way */
export const SHIP_GLIDE_MS = 900;
/** further than this between two reports is no sailing: it is simply there */
const GLIDE_MAX_M = 2500;
/** Law IV: the server caps a poll at 15,000 ships */
export const maxFeatures = 15_000;
export const vramBudget = 14; // MB: 28 class meshes, up to three close-up ones, instances

export interface VesselRow { mmsi: string; /** knots */ sog?: number | null; name?: string | null; lat: number; lon: number; cog?: number | null; hdg?: number | null; shiptype?: number | null; len?: number | null; beam?: number | null }

interface Ship extends CraftItem { lengthM: number; id: string }

/** Pure: feed rows -> drawable ships; rows with no known class are left out. */
export function buildShips(rows: readonly VesselRow[]): Ship[] {
  const out: Ship[] = [];
  for (const v of rows) {
    if (!Number.isFinite(v.lat) || !Number.isFinite(v.lon) || Math.abs(v.lat) > 85) continue;
    const m = shipModelFor(v.shiptype, v.name, v.len); if (!m) continue;
    const s = shipScale(m, v.len, v.beam), p = lonLatToMercator(v.lon, v.lat);
    out.push({ model: m.model, mercX: p.x, mercY: p.y, altM: 0, headingDeg: v.hdg ?? v.cog ?? 0, climb: 0, velX: 0, velY: 0, ground: false, scaleX: s.sx, scaleY: s.sy, floorPx: 0, band: -1, hi: false, water: true, speed: Math.min(1, Math.max(0, (v.sog ?? 0) - 0.5) / 16), lengthM: m.lengthM * s.sy, id: String(v.mmsi) });
  }
  return out;
}

/** Pure: near enough to its last report to glide there */
export function glides(a: { mercX: number; mercY: number }, b: { mercX: number; mercY: number }): boolean {
  const lat = 2 * Math.atan(Math.exp(Math.PI * (1 - 2 * b.mercY))) - Math.PI / 2;
  return Math.hypot(a.mercX - b.mercX, a.mercY - b.mercY) * 40_075_017 * Math.cos(lat) < GLIDE_MAX_M;
}

const lonLatOf = (s: { mercX: number; mercY: number }) => ({ lon: s.mercX * 360 - 180, lat: (2 * Math.atan(Math.exp(Math.PI * (1 - 2 * s.mercY))) * 180) / Math.PI - 90 });

const NO_TINT = [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]] as const;
const _clip = new Float64Array(3);

/** Pure: the symbol opacity to set so ships drawn as models (all of them, or
 *  just the selected one) hide their symbol, or null when it is already right.
 *  Keeps whatever opacity was chosen. */
export function symbolHandover(current: unknown, covered: boolean, selected: string | null = null): number | unknown[] | null {
  const handed = Array.isArray(current) && current[0] === "case";
  const base = handed ? Number((current as unknown[])[3]) : typeof current === "number" ? current : 1;
  const hide: unknown[] = [];
  if (covered) hide.push(["get", "m3d"]);
  if (selected) hide.push(["==", ["to-string", ["get", "mmsi"]], selected]);
  if (!hide.length) return handed ? base : null;
  const next = ["case", hide.length > 1 ? ["any", ...hide] : hide[0], 0, base];
  return handed && JSON.stringify(next) === JSON.stringify(current) ? null : next;
}

/** Pure: planCraft for ships, which are drawn all or none: when the detailed
 *  shapes of the nearest would leave too little for the rest, every ship gets
 *  its light shape instead of every ship losing its model. */
export function planShips(cands: CraftCandidate[], budget: number, wantHi: boolean, tris: (model: string) => { hi: number; lo: number } | null): { index: number; hi: boolean }[] {
  const plan = planCraft(cands, budget, wantHi, tris);
  return wantHi && plan.length < cands.length ? planCraft(cands, budget, false, tris) : plan;
}

export class VesselLayer implements CustomLayerInterface {
  readonly id: string;
  readonly type = "custom" as const;
  readonly renderingMode = "2d" as const;
  private map: MapLibreMap | null = null;
  private gl: WebGLRenderingContext | WebGL2RenderingContext | null = null;
  private ships: Ship[] = [];
  private models = new Set<string>();
  private readonly field = new CraftField({ meshBudgetMB: vramBudget });
  private readonly frame = new FrameProjection();
  private planAt = -1e9;
  private planKey = "";
  private covered = false;
  private fails = 0;
  private readonly onCovered?: (all: boolean, selected: string | null) => void;
  private readonly onGlide?: (at: { lon: number; lat: number }) => void;
  private readonly one = new CraftField();
  private readonly smooth = new SmoothPass();
  private selected: string | null = null;
  private shown: string | null = null; // the selected ship, while its own large model is on the map

  constructor(opts: { id?: string; onCovered?: (all: boolean, selected: string | null) => void; /** each frame of the open ship's glide to a new report: where it is drawn */ onGlide?: (at: { lon: number; lat: number }) => void } = {}) { this.id = opts.id ?? "vessels-3d"; this.onCovered = opts.onCovered; this.onGlide = opts.onGlide; }

  onAdd(map: MapLibreMap, gl: WebGLRenderingContext | WebGL2RenderingContext): void { this.map = map; this.gl = gl; }
  onRemove(_m: MapLibreMap | null, gl: WebGLRenderingContext | WebGL2RenderingContext): void { this.field.dropGl(gl); this.one.dropGl(gl); this.smooth.dropGl(gl); this.map = null; }
  dispose(): void { const gl = this.gl; this.gl = null; if (gl) this.onRemove(null, gl); this.ships = []; }

  setVessels(rows: readonly VesselRow[]): void {
    const was = this.selectedNow();
    const kept = applyFeatureCap("vessels-3d", rows as VesselRow[], { maxFeatures }, (v) => Number(v.len) || 0).kept;
    this.ships = buildShips(kept);
    this.models = new Set(this.ships.map((s) => s.model));
    const to = this.selectedShip();
    this.glide = was && to && (was.mercX !== to.mercX || was.mercY !== to.mercY) && glides(was, to) ? { x: was.mercX, y: was.mercY, t0: performance.now() } : null;
    this.planAt = -1e9; this.planKey = ""; this.fails = 0;
    this.map?.triggerRepaint();
  }

  getDrawn(): number { return this.field.size; }

  /** the ship whose card is open (null = none), and its Inspect size */
  setSelected(mmsi: string | null): void {
    if (mmsi === this.selected) return;
    this.selected = mmsi; this.glide = null; this.planAt = -1e9; this.planKey = "";
    this.map?.triggerRepaint();
  }
  private glide: { x: number; y: number; t0: number } | null = null;
  private selectedShip(): Ship | undefined { return this.selected ? this.ships.find((x) => x.id === this.selected) : undefined; }
  /** the open ship where it is drawn now: on its way from its last report to the newest */
  private selectedNow(): Ship | undefined {
    const s = this.selectedShip(), g = this.glide;
    if (!s || !g) return s;
    const k = (performance.now() - g.t0) / SHIP_GLIDE_MS;
    if (k >= 1) { this.glide = null; return s; }
    return { ...s, mercX: g.x + (s.mercX - g.x) * k, mercY: g.y + (s.mercY - g.y) * k };
  }
  /** its newest report, not where it is drawn on the way there */
  getSelectedLonLat(): { lon: number; lat: number } | null {
    const s = this.selectedShip();
    return s ? lonLatOf(s) : null;
  }
  /** its length, metres (its broadcast one, or its class's) */
  getSelectedLengthM(): number | null { return this.selectedShip()?.lengthM || null; }
  /** the selected ship drawn as its large model, or null (harness seam) */
  getSelectedShown(): string | null { return this.shown; }
  /** how long it is on screen, CSS px (0 = its symbol) */
  getSelectedPx(): number { return this.shown ? this.shownPx : 0; }

  private paintSelected: (() => void) | null = null;
  private shownPx = 0;
  /** gets the selected ship ready to paint, large; false = its symbol or ordinary model stays */
  private readySelected(gl: WebGL2RenderingContext, args: CustomRenderMethodInput): boolean {
    const gliding = !!this.glide, s = this.selectedNow();
    const wake = () => { this.map?.triggerRepaint(); };
    if (gliding && s) { wake(); this.onGlide?.(lonLatOf(s)); }
    if (!s || !requestCraft(s.model, wake) || !this.one.prepare(gl, args, this.map, wake)) return false;
    const zoom = this.map?.getZoom() ?? 0, mpp = metresPerPx(zoom, this.map?.getCenter().lat ?? 0), floor = selectedPx(zoom, freeShortSide(this.map), 0, mpp);
    const weak = (globalThis as { __vtDeviceTier?: TierReading }).__vtDeviceTier?.tier === "minimal";
    const px = Math.max(floor, s.lengthM / mpp);
    const close = !weak && px >= CLOSE_MIN_PX && requestCraft(closeModel(s.model), wake);
    this.one.setItems([{ ...s, hi: true, close, floorPx: floor * cssPixelRatio(this.map, gl.drawingBufferWidth || 1) }], s.mercX, s.mercY);
    if (!this.one.size) return false;
    this.shownPx = px;
    this.paintSelected = () => this.smooth.at(gl, this.frame, { mercX: s.mercX, mercY: s.mercY, altZ: 0 }, px * cssPixelRatio(this.map, gl.drawingBufferWidth || 1) * 2.2, DEPTH_SLICE_NEAR, wake, () =>
      this.one.draw(gl, args, this.map, this.frame, { bandColors: NO_TINT, dateMs: Date.now() }), this.one.boxOf(gl, this.map, this.frame, { dateMs: Date.now() }));
    return true;
  }

  /** Repeated every frame on purpose: the symbol layer can arrive, or be
   *  rebuilt, after the models did, and would then draw each ship twice. */
  private report(all: boolean): void { this.covered = all; this.onCovered?.(all, this.shown); }

  private plan(gl: WebGL2RenderingContext, args: CustomRenderMethodInput): void {
    const map = this.map as MapLibreMap, t = performance.now(), bufferW = gl.drawingBufferWidth || 1;
    const wake = () => { this.planKey = ""; this.planAt = -1e9; this.map?.triggerRepaint(); };
    // the projection changed and its program is still building: the symbols come back now, not at the next plan
    if (this.field.size && !this.field.prepare(gl, args, this.map, wake)) { this.planKey = ""; this.planAt = -1e9; }
    if (t - this.planAt < PLAN_MS) return;
    this.planAt = t;
    const zoom = map.getZoom(), c = map.getCenter(), key = `${zoom.toFixed(2)}|${c.lng.toFixed(5)}|${c.lat.toFixed(5)}|${map.getBearing().toFixed(0)}|${map.getPitch().toFixed(0)}|${bufferW}|${isOverloaded()}|${this.shown}`;
    if (key === this.planKey) return; // nothing moved
    this.planKey = key;
    const cands: CraftCandidate[] = [], el = map.getCanvas(), scale = metresPerPx(zoom, c.lat);
    this.ships.forEach((s, i) => {
      if (s.id === this.shown) return; // drawn on its own, large
      const p = projectFrameClip(this.frame, s.mercX, s.mercY, 0, _clip); if (!(p[2] > 0)) return;
      const x = p[0] / p[2], y = p[1] / p[2];
      if (Math.abs(x) < viewMargin(s.lengthM, scale, el.clientWidth) && Math.abs(y) < viewMargin(s.lengthM, scale, el.clientHeight)) cands.push({ model: s.model, lengthM: s.lengthM, index: i, d2: x * x + y * y, ground: false });
    });
    cands.sort((p, q) => p.d2 - q.d2);
    // ask for every class on the map, not only those in view, so panning
    // does not flip back to symbols while the next one downloads
    this.models.forEach((m) => requestCraft(m, wake));
    const loaded = cands.filter((k) => requestCraft(k.model, wake));
    const ready = loaded.length && this.field.prepare(gl, args, this.map, wake) ? loaded : [];
    const tier = (globalThis as { __vtDeviceTier?: TierReading }).__vtDeviceTier?.tier ?? "full";
    const picked = planShips(ready, craftTriangleBudget(tier, isOverloaded()) / 2, zoom >= VESSEL_HI_ZOOM, craftTris);
    const ratio = cssPixelRatio(map, bufferW), ref = lonLatToMercator(c.lng, c.lat);
    const all = cands.length > 0 && picked.length === cands.length;
    const mpp = metresPerPx(zoom, c.lat), close = all ? chooseClose(picked, (i) => this.ships[i].lengthM / mpp, (i) => this.ships[i].model, tier === "minimal" || isOverloaded(), wake) : new Set<number>();
    this.field.setItems((all ? picked : []).map(({ index, hi }) => ({ ...this.ships[index], hi, close: close.has(index), floorPx: craftFloorPx(zoom, this.ships[index].lengthM / 3, "water", mpp) * ratio })), ref.x, ref.y);
    this.covered = all;
  }

  render(gl: WebGLRenderingContext | WebGL2RenderingContext, args: CustomRenderMethodInput): void {
    if (!this.map || this.fails >= 5 || !this.ships.length || !(gl instanceof WebGL2RenderingContext)) return;
    const far = this.map.getZoom() < VESSEL_3D_MIN_ZOOM;
    if (far && !this.selected) { this.shown = null; this.report(false); return; }
    try {
      const pd = args.defaultProjectionData;
      this.frame.capture(pd, customLayerTransition(this.map, pd));
      this.paintSelected = null;
      this.shown = this.readySelected(gl, args) ? this.selected : null;
      const selected = this.paintSelected as (() => void) | null;
      if (far) { this.report(false); selected?.(); this.fails = 0; return; }
      this.plan(gl, args);
      this.report(this.covered);
      this.field.draw(gl, args, this.map, this.frame, { bandColors: NO_TINT, dateMs: Date.now() });
      selected?.();
      this.fails = 0;
    } catch (e) {
      this.fails++; this.field.dropGl(gl); this.one.dropGl(gl); this.smooth.dropGl(gl); this.shown = null; this.report(false);
      // eslint-disable-next-line no-console
      console.error(`VesselLayer: render failure ${this.fails}/5 (symbols stay):`, e);
    }
  }
}
