// THE OPEN SHIP'S TRACK ON THE MAP, UP TO THE SHIP (the owner, 2026-12-29: "Why is the boat track over land and it seems
// to flicker at certain zooms", "and where our ships").
//
//   - its saved places, joined by water (lib/shipTrack);
//   - the places the live feed has given since the last saved one, so the line ends at the ship and not up to ten
//     minutes behind it;
//   - from the last report to where the ship is drawn (lib/vesselMotion carries it on), a short piece of its own that goes
//     with the ship, so that the long line need not;
//   - a ring round the ship itself while it is small on the screen.
//
// The line is a full one. It was dashed, and MapLibre blends two sizes of dash into each other at every whole zoom level:
// that was the flicker. What is estimated is thinner and dimmer instead.
//
// The ground the track is checked against arrives in tiles, so a track can take a moment: what is known is drawn at once,
// and the rest is asked for again a few times a second until it is there. No map and no page in here:
// `npx tsx --test client/src/lib/shipTrail.test.ts`.

import { ShipTrackBuilder, metresBetween, reachable, trackNote, type Coord, type Ground, type ShipTrack, type TrackFix } from "./shipTrack";
import { TRAIL_LINE_COLOR } from "./vesselTrail";

type LineFeature = { type: "Feature"; geometry: { type: "LineString"; coordinates: Coord[] }; properties: { other: boolean; est: boolean } };
export interface TrailData { type: "FeatureCollection"; features: LineFeature[] }
export interface TrailDrawing { data: TrailData; ship: { lon: number; lat: number } | null; note: string | null; /** the newest place's time: the ship moved there while its card was open */ lastT: number | null }

const est = (yes: number, no: number) => ["case", ["==", ["get", "est"], true], yes, no];
/** the "trail-line" layer: ships and trains */
export const TRAIL_LINE_LAYER = {
  id: "trail-line", type: "line", source: "trail",
  layout: { "line-join": "round", "line-cap": "round" },
  paint: { "line-color": TRAIL_LINE_COLOR, "line-width": est(1.3, 2.5), "line-opacity": est(0.5, 0.9) },
} as const;
/** the "trail-end" layer: the line's last piece, up to the ship; with the ring on a source of its own */
export const TRAIL_END_LAYER = { ...TRAIL_LINE_LAYER, id: "trail-end", source: "trail-ship", filter: ["==", ["geometry-type"], "LineString"] } as const;
/** the "trail-ship" layer: the ring round the open ship, gone once the ship is a good size itself */
export const TRAIL_SHIP_LAYER = {
  id: "trail-ship", type: "circle", source: "trail-ship", filter: ["==", ["geometry-type"], "Point"],
  paint: {
    "circle-radius": ["interpolate", ["linear"], ["zoom"], 11, 42, 14, 28], "circle-opacity": 0,
    "circle-stroke-color": "#ffffff", "circle-stroke-width": 2,
    "circle-stroke-opacity": ["interpolate", ["linear"], ["zoom"], 15, 0.9, 16, 0],
  },
} as const;
export const TRAIL_LAYERS = [TRAIL_LINE_LAYER.id, TRAIL_END_LAYER.id, TRAIL_SHIP_LAYER.id] as const;

type PointFeature = { type: "Feature"; geometry: { type: "Point"; coordinates: Coord }; properties: Record<string, never> };
export interface TrailEnd { type: "FeatureCollection"; features: Array<LineFeature | PointFeature> }

/** Pure: the last piece, from the place before the newest one, through the newest once the ship is past it, to the ship:
 *  a ship still on its way to a report has no line sticking out ahead of it. */
export function endPiece(before: Coord, newest: Coord, ship: Coord): Coord[] {
  const k = Math.cos((newest[1] * Math.PI) / 180) ** 2;
  const past = (ship[0] - newest[0]) * (newest[0] - before[0]) * k + (ship[1] - newest[1]) * (newest[1] - before[1]);
  return before === newest ? [newest, ship] : past > 0 ? [before, newest, ship] : [before, ship];
}

export function trailData(main: ShipTrack, others: readonly ShipTrack[]): TrailData {
  const features: TrailData["features"] = [];
  const lines = (t: ShipTrack, other: boolean) => {
    for (const l of t.legs) features.push({ type: "Feature", geometry: { type: "LineString", coordinates: l.coords }, properties: { other, est: l.estimated } });
  };
  others.forEach((t) => lines(t, true));
  lines(main, false);
  return { type: "FeatureCollection", features };
}

/** nearer than this to the last place, the ship has not moved: a GPS at rest wanders */
const MOVED_M = 15;
/** the line reaches the ship when its newest place is the ship's report, or as good as: not while ground is on its way, nor for another transmitter */
const JOIN_M = 30;
const AGAIN_MS = 250, NEXT_MS = 100, /** goes that brought nothing new */ TRIES = 40;

export interface ShipTrailHost {
  ground: Ground;
  draw(d: TrailDrawing): void;
  later?(fn: () => void, ms: number): unknown;
  cancel?(h: unknown): void;
}

export class ShipTrail {
  private id: string | null = null;
  private saved: readonly TrackFix[] = [];
  private others: ReadonlyArray<readonly TrackFix[]> = [];
  private live: TrackFix[] = [];
  private ship: { lon: number; lat: number } | null = null;
  private builder: ShipTrackBuilder;
  private timer: unknown = null;
  private tries = 0;
  private waiting = Infinity;
  constructor(private readonly host: ShipTrailHost) { this.builder = new ShipTrackBuilder(host.ground); }

  /** a ship's card opened: its ring is there before its track is */
  open(id: string, ship: { lon: number; lat: number } | null, nowSec: number): void {
    if (this.id !== id) { this.close(); this.id = id; }
    if (ship) this.heard(id, ship, nowSec);
  }
  close(): void {
    if (this.timer != null) (this.host.cancel ?? clearTimeout)(this.timer as number);
    this.timer = null; this.id = null; this.saved = []; this.others = []; this.live = []; this.ship = null; this.tail = null; this.tries = 0; this.waiting = Infinity;
    this.builder = new ShipTrackBuilder(this.host.ground);
  }
  /** its saved places, as read */
  track(id: string, saved: readonly TrackFix[], others: ReadonlyArray<readonly TrackFix[]> = []): void {
    if (this.id !== id) return;
    this.saved = saved; this.others = others;
    const last = saved[saved.length - 1];
    if (last) this.live = this.live.filter((p) => p.t > last.t);
    this.tries = 0;
    this.draw();
  }
  /** where the live feed has it now; true when it moved */
  heard(id: string, at: { lon: number; lat: number }, nowSec: number): boolean {
    if (this.id !== id || !Number.isFinite(at.lon) || !Number.isFinite(at.lat)) return false;
    const was = this.ship;
    if (was && metresBetween(was.lon, was.lat, at.lon, at.lat) < MOVED_M) return false;
    this.ship = { lon: at.lon, lat: at.lat };
    this.live.push({ t: nowSec, lo: at.lon, la: at.lat });
    this.tries = 0;
    this.draw();
    return was != null;
  }
  /** the ring, and the line's last piece up to the ship where it is drawn now; `carried` = on through a gap, an estimate */
  end(ship: { lon: number; lat: number }, carried = false): TrailEnd {
    const at: Coord = [ship.lon, ship.lat], features: TrailEnd["features"] = [], t = this.tail;
    const near: Coord = t ? [at[0] + 360 * Math.round((t.newest[0] - at[0]) / 360), at[1]] : at; // the line's side of the date line
    if (t && t.joins) features.push({ type: "Feature", geometry: { type: "LineString", coordinates: endPiece(t.before, t.newest, near) }, properties: { other: false, est: carried } });
    features.push({ type: "Feature", geometry: { type: "Point", coordinates: at }, properties: {} });
    return { type: "FeatureCollection", features };
  }
  private tail: { before: Coord; newest: Coord; joins: boolean } | null = null;
  /** takes the newest leg's last step off the long line: `end` draws it, as far as the ship is */
  private cutTail(main: ShipTrack): ShipTrack {
    const last = main.legs[main.legs.length - 1], n = last?.coords.length ?? 0;
    if (!last || !n) { this.tail = null; return main; }
    const newest = last.coords[n - 1], joins = !!this.ship && metresBetween(newest[0], newest[1], this.ship.lon, this.ship.lat) < JOIN_M;
    if (!joins || last.estimated || n < 2) { this.tail = { before: newest, newest, joins }; return main; }
    this.tail = { before: last.coords[n - 2], newest, joins };
    const legs = main.legs.slice(0, -1); if (n > 2) legs.push({ ...last, coords: last.coords.slice(0, -1) });
    return { ...main, legs };
  }
  /** what is drawn as one line: the saved places, then the live ones this ship can have reached */
  private fixes(): TrackFix[] {
    const out = this.saved.slice();
    for (const p of this.live) {
      const last = out[out.length - 1];
      if (!last || (metresBetween(last.lo, last.la, p.lo, p.la) >= MOVED_M && reachable(last, p))) out.push(p);
    }
    return out;
  }
  private after(ms: number): void {
    if (this.timer != null) (this.host.cancel ?? clearTimeout)(this.timer as number);
    this.timer = (this.host.later ?? setTimeout)(() => { this.timer = null; this.draw(); }, ms);
  }
  private draw(): void {
    if (this.timer != null) { (this.host.cancel ?? clearTimeout)(this.timer as number); this.timer = null; }
    const settle = this.tries >= TRIES, fixes = this.fixes();
    const main = this.builder.build(fixes, settle), others = this.others.map((o) => this.builder.build(o, settle));
    const lastLive = this.live.length > 1 ? this.live[this.live.length - 1].t : null; // the first one can be minutes old
    this.host.draw({ data: trailData(this.cutTail(main), others), ship: this.ship, note: trackNote(main), lastT: lastLive });
    const waiting = others.reduce((n, o) => n + o.waiting, main.waiting), on = waiting < this.waiting;
    this.waiting = waiting;
    if (settle || !waiting) return;
    this.tries = on ? 0 : this.tries + 1; // a long track through a sound takes many goes, a few milliseconds each
    this.after(on ? NEXT_MS : AGAIN_MS);
  }
}
