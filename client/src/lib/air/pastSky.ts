// pastSky.ts: the real planes that were in the sky around a past flight (2026-12-28).
//
// Mike: "it shouldn't show other planes that are live as it does this but if we have the past data on the real
// planes from the past flight we could add those". While a past flight is on the map the live planes are away
// and these stand in for them: the recorded tracks of that place and time (GET /api/data/aircraft/past-sky,
// server/pastSky.ts), each plane drawn as the live map draws it, where it was at the time bar's moment.
//
//  - The view is read when it rests, never while it moves, and asked for again only when it leaves what was
//    fetched, or comes close enough for finer tracks (replayCamera.ts needsRefetch, the Time Machine's own rule).
//  - Between two recorded positions a plane moves along the straight way (fleetModel.ts headAt); over a hole in
//    its record it is not drawn at all.
//  - Playing, the graphics chip carries each plane on between two steps (airLayer.ts glide, here at the playback's
//    speed), so 600 planes cost a few buffer writes a second.

import type maplibregl from "maplibre-gl";
import { registerLayer } from "../../render/layerContract.ts";
import { AIR_INST_STRIDE, AirLayer, buildAircraftInstances, maxFeatures, vramBudget, type AircraftInstanceInput } from "./airLayer.ts";
import { MAX_AIR_GLIDE_SEC } from "./airGlide.ts";
import { fixIndexAtOrBefore, prepareFleet, headAt, mercX, mercY, type FleetTrack, type Head, type WindowHexIn } from "./fleetModel.ts";
import { bboxParam, cameraQueryBBox, needsRefetch, type BBox } from "./replayCamera.ts";
import { distMeters } from "./trackModel.ts";

/** finer tracks are served from this zoom on (server/pastSky.ts PAST_SKY_FINE_ZOOM) */
export const PAST_FINE_ZOOM = 6.5;
/** planes asked for: what a phone, and what a computer, moves with ease */
export const PAST_SKY_MAX = { minimal: 250, reduced: 400, full: 800 } as const;
/** how often the planes are put in place anew while time runs; between two of these they glide */
export const PAST_STEP_MS = 250;
const REST_MS = 400;
/** past this far around the globe a plane is on its other side */
const FAR_SIDE_M = 8_500_000;

export interface PastSkyState {
  status: "loading" | "shown" | "none" | "failed";
  /** planes drawn, and recorded in that view */
  shown: number;
  seen: number;
  /** the server's own sentence, when it has one */
  reason: string | null;
  credit: { text: string; url: string } | null;
}
export interface PastSkyAnswer {
  recorded?: boolean; status?: string; reason?: string; hexes?: WindowHexIn[]; hexes_seen?: number; level?: string;
  credit?: { text: string; url: string } | null;
}
export interface PastPlane extends AircraftInstanceInput { icao24: string; callsign: string; type: string | null }

/** the planes there at one moment, as rows the plane layer takes */
export function planesAt(tracks: readonly FleetTrack[], types: ReadonlyMap<string, string | null>, t: number, mid?: { lng: number; lat: number }): { rows: PastPlane[]; heads: Head[]; tracks: FleetTrack[] } {
  const rows: PastPlane[] = [], heads: Head[] = [], out: FleetTrack[] = [];
  for (const tr of tracks) {
    // heard now, or on its way between two heard positions; the Time Machine holds a lost plane a while, a past day need not
    const k = fixIndexAtOrBefore(tr, t), h = k >= 0 && (t === tr.t[k] || (k < tr.n - 1 && !tr.gapBefore[k + 1])) ? headAt(tr, t) : null;
    if (!h || (mid && distMeters(mid.lat, mid.lng, h.lat, h.lon) > FAR_SIDE_M)) continue;
    const ground = !Number.isFinite(h.altM), on = headAt(tr, t + 10);
    const speed = on && !ground ? distMeters(h.lat, h.lon, on.lat, on.lon) / 10 : 0;
    rows.push({
      icao24: tr.id, callsign: tr.label, type: types.get(tr.id) ?? null, lon: h.lon, lat: h.lat, altitude_m: ground ? 0 : h.altM, heading: h.hdg, on_ground: ground,
      velocity_ms: speed, vertical_rate_ms: on && !ground && Number.isFinite(on.altM) ? (on.altM - h.altM) / 10 : 0,
    });
    heads.push(h); out.push(tr);
  }
  return { rows, heads, tracks: out };
}

/** each plane's way per second of the viewer's own time, for time running `rate` times as fast; 0 = it stands */
export function glideAt(tr: FleetTrack, h: Head, t: number, rate: number): [number, number] {
  if (!(rate > 0)) return [0, 0];
  const wall = PAST_STEP_MS / 1000, n = headAt(tr, t + rate * wall);
  if (!n) return [0, 0];
  let dx = mercX(n.lon) - mercX(h.lon);
  if (dx > 0.5) dx -= 1; else if (dx < -0.5) dx += 1;
  return [dx / wall, (mercY(n.lat) - mercY(h.lat)) / wall];
}

export class PastSky {
  readonly layer: AirLayer;
  private readonly o: {
    map: maplibregl.Map; hex: string; from: number; to: number; max: number;
    displayAlt: (altM: number, lon: number, lat: number, onGround: boolean) => number;
    onState: (s: PastSkyState) => void; fetchImpl?: typeof fetch; now?: () => number;
  };
  private tracks: FleetTrack[] = [];
  private types = new Map<string, string | null>();
  private fetched: { query: BBox; capped: boolean } | null = null;
  private coarse = false;
  private ac: AbortController | null = null;
  private readonly timer: number;
  private readonly unregister: () => void;
  private t = NaN;
  private rate = 0;
  private placedAt = -Infinity;
  private placedT = NaN;
  private failedAt = -Infinity;
  private fails = 0;
  private gone = false;
  private readonly now: () => number;

  constructor(o: PastSky["o"]) {
    this.o = o;
    this.now = o.now ?? (() => performance.now());
    this.layer = new AirLayer({ id: "past-sky-3d", now: this.now, minZoom: 0 });
    try { o.map.addLayer(this.layer); } catch (e) { console.warn("[past sky] the map is loading its style; the layer keeper adds the planes", (e as Error)?.message); }
    this.unregister = registerLayer({ id: this.layer.id, maxFeatures, vramBudget, dispose: () => this.layer.dispose() });
    this.timer = window.setInterval(() => this.look(), REST_MS);
    this.look();
  }

  stop(): void {
    this.gone = true;
    window.clearInterval(this.timer);
    this.ac?.abort();
    this.unregister();
    try { if (this.o.map.getLayer(this.layer.id)) this.o.map.removeLayer(this.layer.id); } catch (e) { console.debug("[past sky] the layer went with its map", (e as Error)?.message); }
    this.layer.dispose();
  }

  /** the time bar's moment, and how many seconds of the flight pass in one of the viewer's (0 = paused) */
  at(t: number, rate: number): void {
    const jumped = rate !== this.rate || t < this.t || Math.abs(t - this.t) > Math.max(30, rate);
    this.t = t; this.rate = rate;
    // standing still, every change is shown at once: the last move of a drag has no next one to carry it
    if (jumped || (rate === 0 && t !== this.placedT) || this.now() - this.placedAt >= PAST_STEP_MS) this.place();
  }

  /** put every plane where it was (again) */
  place(): void {
    if (this.gone || !Number.isFinite(this.t)) return;
    if (this.placedT === this.t && this.rate === 0 && this.placedAt > this.dataAt) return;
    const c = this.o.map.getCenter(), p = planesAt(this.tracks, this.types, this.t, c), byId = new Map(p.rows.map((r, i) => [r.icao24, i]));
    const b = buildAircraftInstances(p.rows, { displayAlt: this.o.displayAlt });
    b.rows.forEach((r, k) => {
      const i = byId.get(r.icao24) as number, [vx, vy] = glideAt(p.tracks[i], p.heads[i], this.t, this.rate);
      b.inst[k * AIR_INST_STRIDE + 6] = vx; b.inst[k * AIR_INST_STRIDE + 7] = vy;
    });
    // far out every plane is the same plain shape: with the 3D ones among them, the nearest few looked like another kind
    this.near = this.o.map.getZoom() >= PAST_FINE_ZOOM;
    this.layer.setInstances(b.rows.length ? b.inst : null, b.groups, this.near ? b.models : undefined);
    // paused: a glide already at its end asks for no frames
    this.layer.setTickTime(this.rate > 0 ? this.now() : this.now() - MAX_AIR_GLIDE_SEC * 1000);
    this.placedAt = this.now(); this.placedT = this.t;
  }
  private dataAt = -Infinity;
  private near = false;

  /** the ground or the height scale changed under the planes */
  redraw(): void { this.placedT = NaN; this.place(); }

  private look(): void {
    if (this.gone || document.hidden) return;
    const { map } = this.o;
    if (this.near !== map.getZoom() >= PAST_FINE_ZOOM) this.redraw();
    if (map.isMoving() || this.now() < this.failedAt + Math.min(30_000, 1000 * 2 ** this.fails)) return;
    const el = map.getContainer(), c = map.getCenter(), zoom = map.getZoom();
    const boxes = cameraQueryBBox({ lon: c.lng, lat: c.lat, zoom, pitch: map.getPitch(), bearing: map.getBearing() },
      { widthPx: el.clientWidth || 1, heightPx: el.clientHeight || 1 }, { maxDistKm: 4000, marginFrac: 0.15 });
    const finer = this.coarse && zoom >= PAST_FINE_ZOOM;
    if (!finer && !needsRefetch(this.fetched, boxes)) return;
    this.ac?.abort();
    const ac = this.ac = new AbortController(), before = this.fetched;
    this.fetched = { query: boxes.query, capped: false }; // asked for: not again while it is on its way
    this.coarse = false;
    if (!this.tracks.length) this.o.onState({ status: "loading", shown: 0, seen: 0, reason: null, credit: null });
    const url = `/api/data/aircraft/past-sky?bbox=${bboxParam(boxes.query)}&from=${Math.floor(this.o.from)}&to=${Math.ceil(this.o.to)}&zoom=${zoom.toFixed(1)}&max=${this.o.max}&exclude=${this.o.hex}`;
    (this.o.fetchImpl ?? fetch)(url, { signal: ac.signal })
      .then(async (r) => { if (!r.ok) throw new Error(String(r.status)); return (await r.json()) as PastSkyAnswer; })
      .then((d) => {
        if (this.gone || ac.signal.aborted) return;
        if (d.recorded !== true || !Array.isArray(d.hexes)) throw new Error("not an answer");
        this.fails = 0; this.failedAt = -Infinity;
        this.tracks = prepareFleet(d.hexes, 0);
        this.types = new Map(d.hexes.map((h) => [h.i, h.ty ?? null]));
        this.coarse = d.level === "coarse" && zoom < PAST_FINE_ZOOM;
        const seen = d.hexes_seen ?? this.tracks.length;
        this.fetched = { query: boxes.query, capped: seen > this.tracks.length };
        this.dataAt = this.now(); this.placedT = NaN;
        this.place();
        this.o.onState({ status: this.tracks.length ? "shown" : "none", shown: this.tracks.length, seen, reason: d.reason ?? null, credit: d.credit ?? null });
      })
      .catch((e: unknown) => {
        if (this.gone || ac.signal.aborted) return;
        this.fetched = before; this.fails++; this.failedAt = this.now();
        // a site without this record yet answers with its page: said once, tried again ever more rarely
        console.warn("[past sky]", (e as Error)?.message);
        if (!this.tracks.length) this.o.onState({ status: "failed", shown: 0, seen: 0, reason: null, credit: null });
      });
  }
}
