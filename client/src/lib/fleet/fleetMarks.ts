// The fleet's own marks on the map: a ring round each saved plane and its tail number. At most 20, so
// they are page elements, like the selected plane's tag, and stay readable over any overlay.
//
// PLACED INSIDE THE FRAME. A custom layer that draws nothing: MapLibre calls render() with the view it
// is drawing, and the marks move in that same frame, at the plane's height (the ring neither trails
// behind the plane nor hangs under it when the map is tilted).
//
// COST. No marks: render() returns at once and no clock runs. With the aircraft layer on, the planes'
// own movement redraws the map and the marks ride along. With it off, this layer asks for a frame only
// as often as its fastest plane crosses a pixel at this zoom (paceMs).
import type { CustomLayerInterface, CustomRenderMethodInput, Map as MlMap } from "maplibre-gl";
import { FrameProjection, customLayerTransition, inDoubles, projectFrameToScreen } from "../glElev.ts";
import { lonLatToMercator } from "../orbital/satBuffer.ts";
import { SteadyTag } from "../air/planeTag.ts";

export interface FleetMark {
  hex: string | null; reg: string; state: "air" | "ground" | "quiet";
  lon: number; lat: number; altM: number | null; trackDeg: number | null; gsMs: number | null; seenMs: number | null;
}
export interface MarkPlace { lon: number; lat: number; altM: number; /** the plane itself is drawn here in 3D: the mark needs no plane of its own */ drawn: boolean }

/** a plane is moved on from its last fix for this long at most, then it waits there for the next one */
export const COAST_MS = 60_000;
/** where a plane is now, from its last fix, speed and track */
export function coast(m: FleetMark, now: number): { lon: number; lat: number } {
  const s = m.state !== "air" || m.seenMs == null || m.gsMs == null || m.trackDeg == null ? 0 : Math.min(COAST_MS, Math.max(0, now - m.seenMs)) / 1000;
  if (!s) return { lon: m.lon, lat: m.lat };
  const d = (m.gsMs! * s) / 111_195, a = (m.trackDeg! * Math.PI) / 180;
  return { lon: m.lon + (d * Math.sin(a)) / Math.max(0.05, Math.cos((m.lat * Math.PI) / 180)), lat: m.lat + d * Math.cos(a) };
}
/** ms the fastest plane takes to cross one pixel, 100 ms to 5 s; 0: none is moving */
export function paceMs(marks: readonly FleetMark[], zoom: number, lat: number): number {
  const v = Math.max(0, ...marks.filter((m) => m.state === "air").map((m) => m.gsMs ?? 0));
  if (!v) return 0;
  return Math.min(5000, Math.max(100, (40_075_017 * Math.cos((lat * Math.PI) / 180)) / (512 * 2 ** zoom) / v * 1000));
}

/** from here on a drawn plane is bigger than its ring: only the tag stays */
export const RING_MAX_ZOOM = 12;

export interface Spot { x: number; y: number; w: number }
export type Side = "r" | "l" | "b" | "t";
export interface Laid { /** which mark speaks for this one: its own index when it shows itself */ lead: number; side: Side; more: number }
const NEAR = 24, TAG_H = 20, OFF = 17, RING = 15;
type Box = [number, number, number, number];
/** Planes on one apron share one mark ("N901FLT +2"). A tag goes to the first side, right, left, below, above, where it
 *  lies on no ring and no other tag and stays inside a view this wide; with no such side, to the right. */
export function layTags(spots: readonly (Spot | null)[], width = Infinity): (Laid | null)[] {
  const out: (Laid | null)[] = [];
  spots.forEach((s, i) => {
    if (!s) { out.push(null); return; }
    const lead = spots.findIndex((o, j) => j < i && !!o && out[j]?.lead === j && Math.hypot(o.x - s.x, o.y - s.y) < NEAR);
    if (lead >= 0) { out[lead]!.more++; out.push({ lead, side: "r", more: 0 }); } else out.push({ lead: i, side: "r", more: 0 });
  });
  const taken: { of: number; b: Box }[] = [];
  spots.forEach((s, i) => { if (s && out[i]!.lead === i) taken.push({ of: i, b: [s.x - RING, s.y - RING, s.x + RING, s.y + RING] }); });
  spots.forEach((s, i) => {
    const l = out[i];
    if (!s || !l || l.lead !== i) return;
    const w = s.w + (l.more ? 22 : 0), h = TAG_H / 2;
    const at: Record<Side, Box> = { r: [s.x + OFF, s.y - h, s.x + OFF + w, s.y + h], l: [s.x - OFF - w, s.y - h, s.x - OFF, s.y + h], b: [s.x - w / 2, s.y + OFF, s.x + w / 2, s.y + OFF + TAG_H], t: [s.x - w / 2, s.y - OFF - TAG_H, s.x + w / 2, s.y - OFF] };
    const free = (b: Box) => b[0] >= 0 && b[2] <= width && !taken.some((o) => o.of !== i && b[0] < o.b[2] && o.b[0] < b[2] && b[1] < o.b[3] && o.b[1] < b[3]);
    l.side = (["r", "l", "b", "t"] as const).find((k) => free(at[k])) ?? "r";
    taken.push({ of: i, b: at[l.side] });
  });
  return out;
}

export interface FleetMarksDeps {
  /** where the page draws this plane now: the feed's own glide when it has the plane, else its last fix moved on */
  place: (m: FleetMark, now: number) => MarkPlace;
  /** hex of the plane whose card is open: it has a tag of its own */
  selected: () => string | null;
  open: (m: FleetMark) => void;
  /** several planes stand here: go closer */
  closer: (lon: number, lat: number) => void;
  /** the aircraft layer redraws the map by itself */
  moving: () => boolean;
}
const GLYPH = "M12 2c.8 0 1.3 1.6 1.3 3.4v4.2l8.2 5v2l-8.2-2.4v4.5l2.4 1.7v1.6L12 21l-3.7 1v-1.6l2.4-1.7v-4.5l-8.2 2.4v-2l8.2-5V5.4C10.7 3.6 11.2 2 12 2z";

interface El { root: HTMLButtonElement; svg: SVGElement; more: HTMLElement; steady: SteadyTag; w: number }
export class FleetMarks implements CustomLayerInterface {
  readonly id = "fleet-marks"; readonly type = "custom" as const; readonly renderingMode = "2d" as const;
  private map: MlMap | null = null;
  private box: HTMLDivElement | null = null;
  private marks: readonly FleetMark[] = [];
  private els = new Map<string, El>();
  private frame = new FrameProjection();
  private timer: ReturnType<typeof setTimeout> | undefined;
  constructor(private d: FleetMarksDeps) {}

  onAdd(map: MlMap): void {
    this.map = map;
    if (!this.box) { this.box = document.createElement("div"); this.box.className = "vt-fleet-marks"; }
    map.getCanvasContainer().appendChild(this.box); // inside the map's own box, so a drag or a pinch that starts on a mark still moves the map
    this.set(this.marks);
  }
  onRemove(): void { clearTimeout(this.timer); this.box?.remove(); this.map = null; }

  set(marks: readonly FleetMark[]): void {
    this.marks = marks;
    const keep = new Set(marks.map((m) => m.reg));
    this.els.forEach((e, reg) => { if (!keep.has(reg)) { e.root.remove(); this.els.delete(reg); } });
    if (!this.box) return;
    for (const m of marks) {
      const e = this.els.get(m.reg) ?? this.make(m.reg);
      e.root.dataset.state = m.state;
      e.root.setAttribute("aria-label", `${m.reg}, ${m.state === "air" ? "in flight" : m.state === "ground" ? "on the ground" : "not heard now"}`);
    }
    this.map?.triggerRepaint();
    this.tick();
  }
  private make(reg: string): El {
    const root = document.createElement("button");
    root.type = "button"; root.className = "vt-fleet-mark"; root.style.visibility = "hidden";
    root.innerHTML = `<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="${GLYPH}"/></svg><span class="tag"><b></b><i></i></span>`;
    root.querySelector("b")!.textContent = reg;
    // a drag of the map that began here ends here too, since the mark moves along with it: that is no tap
    let down = { x: 0, y: 0 };
    root.addEventListener("pointerdown", (ev) => { down = { x: ev.clientX, y: ev.clientY }; });
    root.addEventListener("pointermove", (ev) => ev.stopPropagation()); // the map would name what lies under it
    root.addEventListener("click", (ev) => {
      ev.stopPropagation(); // the map's own click would open what lies under it
      if (ev.detail && Math.abs(ev.clientX - down.x) + Math.abs(ev.clientY - down.y) > 6) return; // detail 0: the keyboard
      const m = this.marks.find((x) => x.reg === reg);
      if (!m) return;
      if (root.dataset.more && (this.map?.getZoom() ?? 99) < 15) this.d.closer(m.lon, m.lat); else this.d.open(m);
    });
    this.box!.appendChild(root);
    const e: El = { root, svg: root.querySelector("svg")!, more: root.querySelector("i")!, steady: new SteadyTag(), w: 16 + reg.length * 7.2 };
    this.els.set(reg, e);
    return e;
  }
  /** its own slow clock, only while nothing else redraws the map */
  private tick(): void {
    clearTimeout(this.timer);
    const map = this.map;
    if (!map || !this.marks.length) return;
    const ms = this.d.moving() || document.hidden ? 0 : paceMs(this.marks, map.getZoom(), map.getCenter().lat);
    this.timer = setTimeout(() => { if (ms) this.map?.triggerRepaint(); this.tick(); }, ms || 5000);
  }

  render(_gl: unknown, args: CustomRenderMethodInput): void {
    const map = this.map;
    if (!map || !this.marks.length) return;
    const pd = args.defaultProjectionData, c = map.getCanvas(), w = c.clientWidth || 1, h = c.clientHeight || 1, now = Date.now(), dpr = map.getPixelRatio();
    this.frame.capture(inDoubles(map, pd), customLayerTransition(map, pd));
    const cx = lonLatToMercator(map.getCenter().lng, 0).x, sel = this.d.selected(), hidden = (map as unknown as { transform?: { isLocationOccluded?: (l: { lng: number; lat: number }) => boolean } }).transform;
    const places: (MarkPlace | null)[] = [];
    const spots = this.marks.map((m): Spot | null => {
      const p = sel && m.hex === sel ? null : this.d.place(m, now);
      places.push(p);
      if (!p || hidden?.isLocationOccluded?.({ lng: p.lon, lat: p.lat })) return null;
      const q = lonLatToMercator(p.lon, p.lat), x = q.x + Math.round(cx - q.x); // the copy of the world in view
      const s = projectFrameToScreen(this.frame, x, q.y, p.altM, w, h);
      return !s || s.x < -60 || s.y < -30 || s.x > w + 60 || s.y > h + 30 ? null : { ...s, w: this.els.get(m.reg)?.w ?? 60 };
    });
    const laid = layTags(spots, w), bearing = map.getBearing(), near = map.getZoom() >= RING_MAX_ZOOM ? "1" : "";
    if (this.box && this.box.dataset.near !== near) this.box.dataset.near = near;
    this.marks.forEach((m, i) => {
      const e = this.els.get(m.reg), s = spots[i], l = laid[i];
      if (!e) return;
      if (!s || !l || l.lead !== i) { if (e.root.style.visibility !== "hidden") { e.root.style.visibility = "hidden"; e.steady.reset(); } return; }
      const at = e.steady.place(s.x, s.y, dpr);
      e.root.style.transform = `translate(${at.x}px, ${at.y}px)`;
      if (e.root.style.visibility !== "visible") e.root.style.visibility = "visible";
      const more = l.more ? `+${l.more}` : "", drawn = places[i]!.drawn ? "1" : "";
      if (e.more.textContent !== more) { e.more.textContent = more; e.root.dataset.more = more; }
      if (e.root.dataset.side !== l.side) e.root.dataset.side = l.side;
      if (e.root.dataset.drawn !== drawn) e.root.dataset.drawn = drawn;
      if (!drawn) e.svg.style.transform = `rotate(${Math.round((m.trackDeg ?? 0) - bearing)}deg)`;
    });
  }
}
