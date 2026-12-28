// THE TILTED MAP'S SYMBOLS STAND UP. Seen from the side, a flat symbol centred on its spot floats: nothing ties it to
// the ground, and one turned with the map lies down and cannot be read. Past STAND_AT degrees of tilt each registry
// symbol (lib/mapIcons.ts) becomes a solid little sign: the same drawing with a lit face and a dark side, on a stem,
// with its foot and a soft shadow exactly on the spot. Towers and turbines have no stem, they stand on the ground
// themselves. Road and line names face the viewer, and a city's name hangs on a thin line over the city.
//
// How: the layers stay maplibre's own symbol layers, so hills hide what is behind them, far ones are smaller, taps,
// filters, fades and clutter rules all go on as before, and a frame draws the same number of symbols. Only the picture
// asked for changes, "<symbol>^<colour>", painted once per symbol and colour when a tile first needs it.
//
// Law I: no map.on(...) here decides anything visual. A STREAM step reads the camera; the change happens once, when the
// tilt has rested past the mark, a few layers at a time. Not hidden by buildings: maplibre draws symbols over them.
import { frameCore, PRIORITY, type FrameLoop } from "../render/frameCore.ts";
import { surfacePixelRatio } from "./deviceTier.ts";
import { ICON_CANVAS_2D, symbolCoverage, WATER_COLOR } from "./mapIcons.ts";

/** tilt in degrees: up past the first, back flat under the second */
export const STAND_AT = 40, LIE_AT = 28;
const REST_MS = 180, LOOK_MS = 90;
export const LAYERS_PER_LOOK = 5;

// ── the picture, on the 40-unit grid of the symbols ──
const W = 48, H = 64, GROUND = 57, STEM = 17;
/** drawn a little larger than flat: a sign seen from the side carries its stem and shadow too */
const LARGER = 1.12;
const GROUNDED = /^vt-(tower-(?!other)|wind-turbine)/;
const INK = [9, 14, 26], SHADE = [4, 8, 20], WHITE = [255, 255, 255];
type Rgb = readonly number[];
const mix = (a: Rgb, b: Rgb, t: number): number[] => a.map((v, i) => v + (b[i] - v) * t);
const css = (c: Rgb): string => `rgb(${c.map(Math.round).join(",")})`;
const hexRgb = (h: string): number[] => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

/** "#rrggbb" or maplibre's own "rgba(r,g,b,a)" (a colour an expression worked out) */
export function parseColor(s: string): number[] | null {
  if (/^#[0-9a-f]{3}$/i.test(s)) s = s.replace(/[0-9a-f]/gi, "$&$&");
  if (/^#[0-9a-f]{6}$/i.test(s)) return hexRgb(s);
  const m = /^rgba?\(([^)]+)\)$/.exec(s);
  const n = m ? m[1].split(",").slice(0, 3).map(Number) : [];
  return n.length === 3 && n.every(Number.isFinite) ? n : null;
}

function canvas(w: number, h: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return [c, c.getContext("2d", ICON_CANVAS_2D)!];
}

/** `name` in `rgb` as a standing sign, `scale` pixels per grid unit; null for a name that is no symbol. */
export function standingPicture(name: string, rgb: Rgb, scale: number): ImageData | null {
  const cov = symbolCoverage(name, scale);
  if (!cov) return null;
  const { size, body, water } = cov, wet = hexRgb(WATER_COLOR), grounded = GROUNDED.test(name);
  const all = new Uint8ClampedArray(body.length);
  let low = 0;
  for (let i = 3; i < all.length; i += 4) {
    all[i] = Math.max(body[i], water ? water[i] : 0);
    if (all[i] > 128) low = Math.floor(i / 4 / size);
  }
  const w = Math.round(W * scale), h = Math.round(H * scale), left = (w - size) / 2;
  const top = (grounded ? GROUND : GROUND - STEM) * scale - low - 1, gx = (W / 2) * scale, gy = GROUND * scale;
  const cut = (mask: Uint8ClampedArray, fill: (x: CanvasRenderingContext2D) => string | CanvasGradient): HTMLCanvasElement => {
    const [c, x] = canvas(size, size), im = x.createImageData(size, size);
    for (let i = 3; i < mask.length; i += 4) im.data[i] = mask[i];
    x.putImageData(im, 0, 0);
    x.globalCompositeOperation = "source-in";
    x.fillStyle = fill(x); x.fillRect(0, 0, size, size);
    return c;
  };
  const face = (c: Rgb) => (x: CanvasRenderingContext2D) => {
    const g = x.createLinearGradient(0, 0, size * 0.25, size);
    g.addColorStop(0, css(mix(c, WHITE, 0.2))); g.addColorStop(0.45, css(c)); g.addColorStop(1, css(mix(c, [0, 0, 0], 0.12)));
    return g;
  };
  const [, x] = canvas(w, h);
  const disc = (r: number, flat: number, fill: string | CanvasGradient, dx = 0, dy = 0) => {
    x.save(); x.translate(gx + dx, gy + dy); x.scale(1, flat); x.fillStyle = fill;
    x.beginPath(); x.arc(0, 0, r, 0, Math.PI * 2); x.fill(); x.restore();
  };
  const r = (grounded ? 14 : 12) * scale, soft = x.createRadialGradient(0, 0, 0, 0, 0, r);
  soft.addColorStop(0, "rgba(0,0,0,0.62)"); soft.addColorStop(0.55, "rgba(0,0,0,0.34)"); soft.addColorStop(1, "rgba(0,0,0,0)");
  disc(r, 0.34, soft, 3.4 * scale, 1.2 * scale);
  if (!grounded) {
    const stem = (width: number, stroke: string | CanvasGradient) => {
      x.strokeStyle = stroke; x.lineWidth = width; x.lineCap = "round";
      x.beginPath(); x.moveTo(gx, top + low - 2 * scale); x.lineTo(gx, gy); x.stroke();
    };
    const steel = x.createLinearGradient(gx - 1.3 * scale, 0, gx + 1.3 * scale, 0);
    steel.addColorStop(0, "#ffffff"); steel.addColorStop(0.5, "#cfd8e6"); steel.addColorStop(1, "#7b879b");
    stem(3.6 * scale, css(INK));
    disc(4.6 * scale, 0.42, css(INK)); disc(3.2 * scale, 0.42, css(mix(rgb, WHITE, 0.15)), 0, -0.3 * scale);
    stem(1.6 * scale, steel);
  }
  // the block: dark outline, its side going back to the lower right, then the lit face
  const ink = cut(all, () => css(INK)), side = cut(body, () => css(mix(rgb, SHADE, 0.6)));
  const wetSide = water ? cut(water, () => css(mix(wet, SHADE, 0.55))) : null;
  const deep = Math.max(2, Math.round(2.2 * scale)), rim = 1.15 * scale;
  for (const k of [0, deep]) for (let a = 0; a < 8; a++) x.drawImage(ink, left + k * 0.9 + Math.cos((a * Math.PI) / 4) * rim, top + k * 0.55 + Math.sin((a * Math.PI) / 4) * rim);
  for (let k = deep; k > 0; k--) { if (wetSide) x.drawImage(wetSide, left + k * 0.9, top + k * 0.55); x.drawImage(side, left + k * 0.9, top + k * 0.55); }
  if (water) x.drawImage(cut(water, face(wet)), left, top);
  x.drawImage(cut(body, face(rgb)), left, top);
  // light along the upper left edge
  const [edge, e] = canvas(size, size);
  e.drawImage(cut(all, () => "#fff"), 0, 0); e.globalCompositeOperation = "destination-out"; e.drawImage(ink, 0.9 * scale, 0.9 * scale);
  x.globalAlpha = 0.32; x.drawImage(edge, left, top); x.globalAlpha = 1;
  return x.getImageData(0, 0, w, h);
}

/** the thin line a city's name hangs on, its dot on the city */
export const LEAD_ICON = "vt-lead^";
const LEAD_W = 12, LEAD_H = 34;
function leadPicture(scale: number): ImageData {
  const [, x] = canvas(LEAD_W * scale, LEAD_H * scale);
  x.scale(scale, scale);
  const g = x.createLinearGradient(0, 0, 0, LEAD_H);
  g.addColorStop(0, "rgba(226,232,240,0.95)"); g.addColorStop(1, "rgba(226,232,240,0.6)");
  x.fillStyle = "rgba(3,7,13,0.7)"; x.fillRect(4.7, 0, 2.6, LEAD_H - 4);
  x.beginPath(); x.ellipse(6, LEAD_H - 4, 4.6, 2.6, 0, 0, Math.PI * 2); x.fill();
  x.fillStyle = g; x.fillRect(5.45, 0, 1.1, LEAD_H - 4);
  x.fillStyle = "#e2e8f0"; x.beginPath(); x.ellipse(6, LEAD_H - 4, 3, 1.6, 0, 0, Math.PI * 2); x.fill();
  return x.getImageData(0, 0, LEAD_W * scale, LEAD_H * scale);
}

/** What maplibre is asked for: "<symbol>^<colour>", or a two-tone "<symbol>~<own colour>^<colour>". */
export function parseStanding(id: string): { icon: string; color: number[] } | null {
  const at = id.indexOf("^");
  if (at < 0) return null;
  const [icon, own] = id.slice(0, at).split("~"), color = parseColor(own ?? id.slice(at + 1));
  return color ? { icon, color } : null;
}

/** How far above its spot the middle of a standing sign is drawn, in pixels (a far one stands a little lower);
 *  0 for a flat symbol. `layer` is the one maplibre gives with a drawn feature, its values worked out for it. */
export function standingLift(layer: unknown): number {
  const layout = (layer as { layout?: Record<string, unknown> } | null | undefined)?.layout;
  const image = layout?.["icon-image"] as { name?: string } | string | undefined, name = typeof image === "string" ? image : image?.name;
  if (!name?.includes("^") || name === LEAD_ICON) return 0;
  const size = layout?.["icon-size"];
  return ((GROUNDED.test(name) ? 0 : STEM) + 17) * LARGER * (typeof size === "number" ? size : 1);
}

// ── the layers ──
type Json = unknown;
/** the part of a maplibre map this needs */
export interface StandMap {
  getPitch(): number;
  getLayersOrder(): string[];
  getLayer(id: string): { type: string } | undefined;
  getLayoutProperty(id: string, prop: string): Json;
  getPaintProperty(id: string, prop: string): Json;
  setLayoutProperty(id: string, prop: string, value: Json): unknown;
  hasImage(id: string): boolean;
  addImage(id: string, img: ImageData, o: { pixelRatio: number }): unknown;
  on(type: string, fn: (e: { id: string }) => void): unknown;
  off(type: string, fn: (e: { id: string }) => void): unknown;
}

const text = (v: Json): string => (v === undefined || v === null ? "" : JSON.stringify(v));
const depends = (v: Json, on: string): boolean => text(v).includes(`["${on}"`);
/** cameras and plate readers turn with the map to point where they look; standing, they face the viewer */
const TURNS_TO_VIEWER = /"vt-(camera|plate-reader)/;
/** a direction on the ground, a count of a whole area, a flash that lasts minutes */
const FLAT_ONLY = /"vt-(camera-arrow|wind-arrow|agg-cell|lightning)"/;

/** The layout a layer takes while the map is tilted, or null for a layer that stays as it is. */
export function standingLayout(get: { layout(p: string): Json; paint(p: string): Json }): Record<string, Json> | null {
  const icon = get.layout("icon-image"), words = get.layout("text-field");
  if (!icon) {
    if (!words) return null;
    const placement = get.layout("symbol-placement");
    // a name along a road or a line lies on the ground: turn it to the viewer
    return placement === "line" ? { "text-pitch-alignment": "viewport", "text-rotation-alignment": "viewport" } : null;
  }
  const names = text(icon), color = get.paint("icon-color") ?? "#e2e8f0";
  if (FLAT_ONLY.test(names) || names.includes("^")) return null;
  if (!names.includes('"vt-') && (names !== '["get","icon"]' || words)) return null;
  const turned = get.layout("icon-rotate");
  if (turned !== undefined && turned !== 0 && !TURNS_TO_VIEWER.test(names)) return null;   // a heading: planes, ships, trains, barbs
  if ([icon, color].some((v) => depends(v, "zoom") || depends(v, "feature-state"))) return null;
  const facing: Json = JSON.parse(names.replace(/"vt-(camera|plate-reader)"/g, '"vt-$1-round"').replace('"vt-plate-reader-several"', '"vt-plate-reader-round"'));
  return {
    "icon-image": typeof facing === "string" && typeof color === "string" ? `${facing}^${color}` : ["concat", facing, "^", color],
    "icon-anchor": "bottom", "icon-offset": [0, (H - GROUND) * LARGER],
    "icon-rotate": 0, "icon-rotation-alignment": "viewport", "icon-pitch-alignment": "viewport",
    // all shown, ranked: standing, the near one covers the far one
    ...(get.layout("icon-allow-overlap") === true && get.layout("symbol-sort-key") !== undefined ? { "symbol-z-order": "viewport-y" } : {}),
    // a count beside the symbol goes up with it
    ...(words && get.layout("text-anchor") === "left" ? { "text-offset": [1.2, -2.2] } : {}),
  };
}

/** A city's name over the city, on its line. */
export const CITY_NAME_LAYOUT: Readonly<Record<string, Json>> = {
  "icon-image": LEAD_ICON, "icon-anchor": "bottom", "icon-offset": [0, 4], "icon-padding": 0,
  "icon-size": ["interpolate", ["linear"], ["zoom"], 2, 0.75, 8, 1],   // as the name's own size
  "text-anchor": "bottom", "text-offset": [0, -2.6],
};

export class StandingSymbols {
  private readonly map: StandMap;
  private readonly cityNames: readonly string[];
  private readonly off: () => void;
  private readonly scale: number;
  private up = false;
  private rest = 0;
  private since = 0;
  /** what each changed layer had before */
  private readonly before = new Map<string, Record<string, Json>>();
  private readonly seen = new Map<string, unknown>();
  private readonly missing = (e: { id: string }) => this.paint(e.id);

  constructor(o: { map: StandMap; loop?: FrameLoop; cityNames?: readonly string[] }) {
    this.map = o.map;
    this.cityNames = o.cityNames ?? [];
    // most signs are drawn at about half size: enough pixels for that on this screen, no more
    this.scale = Math.max(1, Math.min(1.8, 0.62 * surfacePixelRatio() * LARGER));
    this.map.on("styleimagemissing", this.missing);
    this.off = (o.loop ?? frameCore()).register((dt) => this.look(dt), PRIORITY.STREAM, { label: "standing-symbols" });
  }

  get standing(): boolean { return this.up; }

  private paint(id: string): void {
    if (!id.includes("^") || this.map.hasImage(id)) return;
    if (id === LEAD_ICON) { this.map.addImage(id, leadPicture(2), { pixelRatio: 2 }); return; }
    const want = parseStanding(id), img = want && standingPicture(want.icon, want.color, this.scale);
    if (img) this.map.addImage(id, img, { pixelRatio: this.scale / LARGER });
    else console.warn(`[standing symbols] no drawing for ${id}`);
  }

  look(dt: number): void {
    if ((this.since += dt) < LOOK_MS) return;
    const step = this.since; this.since = 0;
    const pitch = this.map.getPitch(), want = this.up ? pitch > LIE_AT : pitch >= STAND_AT;
    if (want !== this.up) {
      if ((this.rest += step) < REST_MS) return;
      this.up = want; this.seen.clear();
    }
    this.rest = 0;
    if (this.up) this.raise(LAYERS_PER_LOOK); else if (this.before.size) this.lower(LAYERS_PER_LOOK);
  }

  private raise(n: number): void {
    const order = this.map.getLayersOrder();
    // a layer that went, or was put back new by its own switch, is flat again: forget it
    for (const [id, layer] of this.seen) if (this.map.getLayer(id) !== layer) { this.seen.delete(id); this.before.delete(id); }
    for (const id of order) {
      if (n <= 0) return;
      if (this.seen.has(id)) continue;
      const layer = this.map.getLayer(id);
      this.seen.set(id, layer);
      if (layer?.type !== "symbol" || this.before.has(id)) continue;
      const next = this.cityNames.includes(id) ? CITY_NAME_LAYOUT
        : standingLayout({ layout: (p) => this.map.getLayoutProperty(id, p), paint: (p) => this.map.getPaintProperty(id, p) });
      if (!next) continue;
      const had: Record<string, Json> = {};
      for (const p of Object.keys(next)) had[p] = this.map.getLayoutProperty(id, p);
      this.before.set(id, had);
      this.set(id, next);
      n--;
    }
  }

  private lower(n: number): void {
    for (const [id, had] of this.before) {
      if (n-- <= 0) return;
      this.before.delete(id);
      // a layer switched off and on again meanwhile came back flat by itself
      if (this.map.getLayer(id)) this.set(id, had);
    }
  }

  private set(id: string, layout: Record<string, Json>): void {
    for (const [p, v] of Object.entries(layout)) this.map.setLayoutProperty(id, p, v);
  }

  /** `mapLives` false: the map was removed before this. */
  dispose(mapLives = true): void {
    this.off();
    this.map.off("styleimagemissing", this.missing);
    if (mapLives) this.lower(Infinity);
  }
}
