// weatherRadar — the flat US weather radar on the map: what it asks NOAA for, when it swaps to a newer picture, and what its row says.
//
// WHY (owner, 2026-12-29: "I said US weather radar, and it doesn't seem like it's populating anymore", then "it's
// populating a little bit actually"). NOAA was answering. The layer asked for far too much and never said how it went:
//   1. no closest level: each zoom step asked NOAA, which draws every picture on request, for a whole new set, down to
//      street level, though its radar has one reading per kilometre; and it asked all over the world, not only the US;
//   2. a picture that failed left a hole until the view changed, and every 5 minutes all of them were thrown away first;
//   3. the row said "active" the moment it was switched on, with rain, without rain, or with nothing loaded at all.
//
// WHAT THIS DOES. Pictures stop at RADAR_LEVEL_MAX (8 pixels a radar cell, nothing is lost) and are four times as large, so a
// view needs a few; outside NOAA's coverage nothing is asked. A failed one is asked again. A newer picture loads out of
// sight and replaces the old one when it is there. If nowCOAST does not answer, the National Weather Service's own
// server is asked (both US public domain). The row tells the picture's time, that no rain is in view, or that pictures
// don't load. Nothing exists until it is switched on; switching it off frees all of it (Law IV).
import type { Map as MapLibreMap } from "maplibre-gl";
import { fullLayerOrder } from "./drapeOrder.ts";
import { pollWhenVisible } from "./tabResume.ts";
import { RASTER_FADE_MS } from "../render/mapBaseConfig.ts";

export const RADAR_IDS = ["weather-radar", "weather-radar-2"] as const;
export const RADAR_SCHEME = "vtradar";
export const RADAR_TILE_PX = 512;
/** about 120 m a pixel over the US; one radar reading covers 1 km */
export const RADAR_LEVEL_MAX = 9;
export const RADAR_REFRESH_MS = 4 * 60_000;
export const RADAR_RETRY_MS = 60_000;
export const RADAR_TICK_MS = 1000;
/** one picture may take this long before it is asked again */
export const ANSWER_MS = 15_000;
/** nothing at all of nowCOAST after this long: the other server is asked */
export const SILENT_MS = 20_000;
/** a picture this old gives way to the other server's when nowCOAST has no newer one */
export const OLD_MS = 15 * 60_000;
export const PAUSES_MS = [700, 2500];
/** Law IV: tiles MapLibre may hold in the two sources, and what they take at most (MB) */
export const maxFeatures = 128;
export const vramBudget = 180;
export const RADAR_ATTRIBUTION = "Radar: NOAA/NWS";

export type Box = readonly [west: number, south: number, east: number, north: number];
/** NOAA's own limits of the five mosaics (nowCOAST service description, 2026-12-30) */
export const RADAR_COVERAGE: readonly Box[] = [
  [-130, 20, -60, 55], [-176, 50, -126, 72], [-164, 15, -151, 26], [-90, 10, -60, 25], [140, 9, 150, 18],
];
/** longitudes of a view may run past 180: the same place one turn on counts too */
const meets = (a: Box, b: Box): boolean => a[1] < b[3] && a[3] > b[1] && [-360, 0, 360].some((t) => a[0] + t < b[2] && a[2] + t > b[0]);

export type Server = "nowcoast" | "nws";
const SERVERS: Record<Server, { url: string; layer: string; covers: readonly Box[] }> = {
  nowcoast: { url: "https://nowcoast.noaa.gov/geoserver/observations/weather_radar/ows", layer: "base_reflectivity_mosaic", covers: RADAR_COVERAGE },
  nws: { url: "https://opengeo.ncep.noaa.gov/geoserver/conus/conus_bref_qcd/ows", layer: "conus_bref_qcd", covers: RADAR_COVERAGE.slice(0, 1) },
};
export const TIMES_URL = `${SERVERS.nowcoast.url}?service=WMS&version=1.3.0&request=GetCapabilities`;

const HALF = 20037508.342789244;
export const tileBox = (z: number, x: number, y: number): Box => {
  const n = 2 ** z, lat = (v: number) => Math.atan(Math.sinh(Math.PI * (1 - (2 * v) / n))) * 180 / Math.PI;
  return [x / n * 360 - 180, lat(y + 1), (x + 1) / n * 360 - 180, lat(y)];
};
export const covered = (server: Server, box: Box): boolean => SERVERS[server].covers.some((c) => meets(c, box));

/** `time` null: the newest NOAA has; `stamp` keeps the browser from reusing an older answer then. */
export function pictureUrl(server: Server, z: number, x: number, y: number, time: number | null, stamp: string): string {
  const s = SERVERS[server], w = 2 * HALF / 2 ** z, west = -HALF + x * w, north = HALF - y * w;
  return `${s.url}?service=WMS&version=1.3.0&request=GetMap&layers=${s.layer}&styles=&format=image/png&transparent=true&crs=EPSG:3857`
    + `&bbox=${west},${north - w},${west + w},${north}&width=${RADAR_TILE_PX}&height=${RADAR_TILE_PX}`
    + (time !== null && server === "nowcoast" ? `&time=${new Date(time).toISOString()}` : `&_t=${stamp}`);
}

/** The newest picture's time in NOAA's service description (the 48 states' mosaic); null when it isn't in there. */
export function newestTime(xml: string): number | null {
  const at = xml.indexOf("<Name>conus_base_reflectivity_mosaic</Name>");
  const m = at < 0 ? null : /<Dimension[^>]*\bname="time"[^>]*\bdefault="([^"]+)"/.exec(xml.slice(at));
  const t = m ? Date.parse(m[1]) : NaN;
  return Number.isFinite(t) ? t : null;
}

/** Where rain is in one picture, in RADAR_CELLS × RADAR_CELLS parts. */
export const RADAR_CELLS = 16;
export function rainCells(rgba: Uint8ClampedArray, size: number): Uint8Array {
  const out = new Uint8Array(RADAR_CELLS * RADAR_CELLS), step = size / RADAR_CELLS;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    if (rgba[(y * size + x) * 4 + 3] > 8) out[Math.floor(y / step) * RADAR_CELLS + Math.floor(x / step)] = 1;
  }
  return out;
}

export interface Piece { z: number; x: number; y: number; rain: Uint8Array | null }
/** Rain in the view, by the closest pictures there: true, false, or null when none of them is in view. */
export function rainInView(pieces: Iterable<Piece>, view: Box): boolean | null {
  const seen = [...pieces].filter((p) => meets(tileBox(p.z, p.x, p.y), view));
  if (!seen.length) return null;
  const near = Math.max(...seen.map((p) => p.z));
  return seen.some((p) => p.z === near && p.rain?.some((r, i) =>
    r === 1 && meets(tileBox(p.z + 4, p.x * RADAR_CELLS + i % RADAR_CELLS, p.y * RADAR_CELLS + Math.floor(i / RADAR_CELLS)), view)));
}

export interface RadarState {
  server: Server; time: number | null;
  /** pictures here and given up on, in the set on screen */
  ok: number; failed: number; waiting: boolean;
  /** the last try for a newer set failed */
  stuck: boolean;
  rain: boolean | null; inCoverage: boolean;
}
export type Row = { status: "loading" | "active" | "error"; note: string };
const clockTime = (t: number, now: number): string => {
  const d = new Date(t), hm = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return now - t < 12 * 3_600_000 ? hm : `${d.toLocaleDateString([], { month: "short", day: "numeric" })}, ${hm}`;
};
export function radarRow(s: RadarState, now: number): Row {
  const from = s.server === "nws" ? "newest from the National Weather Service, nowCOAST doesn't answer" : s.time !== null ? `NOAA's picture of ${clockTime(s.time, now)}` : "NOAA's newest picture";
  if (!s.inCoverage) return { status: "active", note: "no US radar in this view: it covers the US, the Caribbean and Guam" };
  if (!s.ok && s.failed) return { status: "error", note: "NOAA's radar pictures don't load right now; trying again every minute" };
  if (!s.ok) return { status: "loading", note: "getting the radar picture from NOAA" };
  const late = s.stuck ? " · a newer one doesn't load yet" : "";
  if (s.failed) return { status: "active", note: `${from}${late} · ${s.failed === 1 ? "one piece" : `${s.failed} pieces`} didn't load, trying again` };
  if (s.waiting) return { status: "active", note: `${from}${late} · more is loading` };
  return { status: "active", note: `${s.rain === false ? "no rain in this view · " : ""}${from}${late} · US only` };
}

interface Stop { signal: AbortSignal }
export interface RadarLib {
  addProtocol(name: string, fn: (p: { url: string }, a: AbortController) => Promise<{ data: unknown }>): void;
  removeProtocol(name: string): void;
  config?: { MAX_PARALLEL_IMAGE_REQUESTS: number; MAX_PARALLEL_IMAGE_REQUESTS_PER_FRAME: number };
}
export interface RadarOptions {
  map: MapLibreMap; maplibre: RadarLib;
  onRow: (r: Row) => void;
  /** the picture and where rain is in it; tests give their own */
  unpack?: (b: Blob) => Promise<{ image: unknown; rain: Uint8Array | null }>;
  blank?: () => Promise<unknown>;
  fetch?: typeof fetch;
  now?: () => number;
  poll?: typeof pollWhenVisible;
}

async function unpackPicture(blob: Blob): Promise<{ image: ImageBitmap; rain: Uint8Array | null }> {
  const image = await createImageBitmap(blob);
  try {
    const side = 128, c = new OffscreenCanvas(side, side), g = c.getContext("2d", { willReadFrequently: true });
    if (!g) return { image, rain: null };
    g.imageSmoothingQuality = "medium";
    g.drawImage(image, 0, 0, side, side);
    return { image, rain: rainCells(g.getImageData(0, 0, side, side).data, side) };
  } catch (e) { console.debug("[radar] rain not looked for:", e); return { image, rain: null }; }
}

/** One picture of the whole country: its source and layer on the map, and how its pieces do. */
interface Pic { n: number; id: string; server: Server; time: number | null; stamp: string; asked: number; pieces: Map<string, Piece>; failed: Set<string>; open: number; openAt: number }

export class WeatherRadar {
  private shown: Pic | null = null;
  private next: Pic | null = null;
  private seq = 0;
  private closed = false;
  private stuck = false;
  private triedAt = -Infinity;
  private last: Server = "nowcoast";
  private readonly ending = new AbortController();
  private readonly stops: (() => void)[];
  private blank: Promise<unknown> | null = null;
  private readonly now: () => number;

  constructor(private readonly o: RadarOptions, private pct: number) {
    this.now = o.now ?? Date.now;
    o.maplibre.addProtocol(RADAR_SCHEME, (p, stop) => this.piece(p.url, stop));
    const poll = o.poll ?? pollWhenVisible;
    this.shown = this.pic("nowcoast", null, RADAR_IDS[0]);
    this.tick();
    void this.newest().then((t) => { if (this.shown?.server === "nowcoast" && this.shown.time === null) { this.shown.time = t; this.tick(); } });
    this.stops = [poll(() => void this.refresh(), RADAR_REFRESH_MS), poll(() => this.tick(), RADAR_TICK_MS)];
  }

  private pic(server: Server, time: number | null, id: string): Pic {
    return { n: ++this.seq, id, server, time, stamp: Math.floor(this.now() / 1000).toString(36), asked: this.now(), pieces: new Map(), failed: new Set(), open: 0, openAt: 0 };
  }
  private of(n: number): Pic | null { return this.shown?.n === n ? this.shown : this.next?.n === n ? this.next : null; }

  // ── one piece ──
  private async piece(url: string, stop: Stop): Promise<{ data: unknown }> {
    const m = /^vtradar:\/\/(\d+)\/(\d+)\/(\d+)\/(\d+)$/.exec(url), pic = m && this.of(+m[1]);
    if (!m || !pic || stop.signal.aborted) throw Object.assign(new Error("not wanted"), { name: "AbortError" });
    const [z, x, y] = [+m[2], +m[3], +m[4]], key = `${z}/${x}/${y}`;
    if (!covered(pic.server, tileBox(z, x, y))) return { data: await (this.blank ??= (this.o.blank ?? (() => createImageBitmap(new ImageData(1, 1))))()) };
    // a slow answer keeps no other layer's pictures waiting: this one brings its own place in MapLibre's queue
    const cfg = this.o.maplibre.config, room = (n: 1 | -1) => { if (cfg) { cfg.MAX_PARALLEL_IMAGE_REQUESTS += n; cfg.MAX_PARALLEL_IMAGE_REQUESTS_PER_FRAME += n; } };
    // the time may have become known since: every piece is then of the same picture
    const address = pictureUrl(pic.server, z, x, y, pic.time, pic.stamp);
    room(1);
    if (!pic.open++) pic.openAt = this.now();
    try {
      const { image, rain } = await this.ask(address, stop.signal);
      pic.failed.delete(key);
      pic.pieces.set(key, { z, x, y, rain });
      return { data: image };
    } catch (e) {
      if (!stop.signal.aborted && !this.closed) pic.failed.add(key);
      throw e;
    } finally { room(-1); pic.open--; }
  }

  private async ask(url: string, stop: AbortSignal): Promise<{ image: unknown; rain: Uint8Array | null }> {
    for (let i = 0; ; i++) {
      const one = new AbortController(), end = () => one.abort();
      const late = setTimeout(end, ANSWER_MS);
      stop.addEventListener("abort", end); this.ending.signal.addEventListener("abort", end);
      try {
        const r = await (this.o.fetch ?? fetch)(url, { signal: one.signal });
        // the server reports its own faults as text with a 200
        if (!r.ok || !/^image\//.test(r.headers.get("content-type") ?? "")) throw new Error(`radar picture: ${r.status}`);
        return await (this.o.unpack ?? unpackPicture)(await r.blob());
      } catch (e) {
        if (stop.aborted || this.closed) throw Object.assign(new Error("given up"), { name: "AbortError" });
        if (i >= PAUSES_MS.length) throw e;
      } finally {
        clearTimeout(late);
        stop.removeEventListener("abort", end); this.ending.signal.removeEventListener("abort", end);
      }
      await new Promise((ok) => setTimeout(ok, PAUSES_MS[i]));
      if (stop.aborted || this.closed) throw Object.assign(new Error("given up"), { name: "AbortError" });
    }
  }

  /** when NOAA's newest picture was taken; null when it doesn't say */
  private async newest(): Promise<number | null> {
    try {
      const one = new AbortController(), late = setTimeout(() => one.abort(), ANSWER_MS);
      this.ending.signal.addEventListener("abort", () => one.abort(), { once: true });
      try {
        const r = await (this.o.fetch ?? fetch)(TIMES_URL, { signal: one.signal, cache: "no-cache" });
        return r.ok ? newestTime(await r.text()) : null;
      } finally { clearTimeout(late); }
    } catch (e) { if (!this.closed) console.debug("[radar] picture time not known:", e); return null; }
  }

  // ── a newer picture ──
  async refresh(server: Server = "nowcoast"): Promise<void> {
    if (this.closed || this.next || !this.shown) return;
    this.triedAt = this.now(); this.last = server;
    const time = server === "nowcoast" ? await this.newest() : null, s = this.shown;
    if (this.closed || this.next) return;
    if (time !== null && s.server === server && s.time !== null && time <= s.time && !s.failed.size) { this.stuck = false; return; } // it has that one
    this.next = this.pic(server, time, RADAR_IDS.find((id) => id !== s.id)!);
    this.tick();
  }

  /** Once a second while the tab is in front: puts back what a style rebuild threw away, keeps the rain above the other
   *  colours, brings the newer picture up when it is there, and tells the row. Changes nothing that is already right. */
  private readonly tick = (): void => {
    if (this.closed || !this.shown) return;
    const { map } = this.o;
    try {
      this.put(this.shown, this.pct);
      if (this.next) {
        this.put(this.next, 0);
        const n = this.next, waited = this.now() - n.asked;
        const there = waited >= RADAR_TICK_MS && !n.open && map.isSourceLoaded(n.id);
        if (there && n.failed.size <= n.pieces.size) { this.swap(); this.stuck = false; }
        else if (there || waited > 60_000) {
          this.drop(n); this.next = null; this.stuck = true;
          if (n.server === "nowcoast" && (this.shown.server === "nws" || (this.shown.time !== null && this.now() - this.shown.time > OLD_MS))) void this.refresh("nws");
        }
      }
      const s = this.shown, wait = this.now() - this.triedAt;
      const silent = !s.pieces.size && (s.open ? this.now() - s.openAt > SILENT_MS : s.failed.size > 0);
      // nothing comes: the other server at once, then each in turn every minute. A few holes: the same one again.
      if (!this.next && silent && wait >= RADAR_RETRY_MS) void this.refresh(this.last === "nowcoast" ? "nws" : "nowcoast");
      else if (!this.next && s.failed.size && !s.open && wait >= RADAR_RETRY_MS) void this.refresh(s.server);
    } catch (e) { console.debug("[radar] style not ready:", e); } // the next second puts it right
    this.tell();
  };

  private put(p: Pic, pct: number): void {
    const { map } = this.o;
    if (!map.getSource(p.id)) map.addSource(p.id, { type: "raster", tiles: [`${RADAR_SCHEME}://${p.n}/{z}/{x}/{y}`], tileSize: RADAR_TILE_PX, maxzoom: RADAR_LEVEL_MAX, attribution: RADAR_ATTRIBUTION });
    if (!map.getLayer(p.id)) map.addLayer({ id: p.id, type: "raster", source: p.id, paint: { "raster-opacity": pct / 100, "raster-opacity-transition": { duration: 0, delay: 0 }, "raster-fade-duration": RASTER_FADE_MS } }, this.above(p.id));
    else {
      const order = fullLayerOrder(map as never).map((l) => l.id), above = this.above(p.id), at = order.indexOf(p.id);
      const next = order.slice(at + 1).find((id) => !(RADAR_IDS as readonly string[]).includes(id));
      if (next !== above) map.moveLayer(p.id, above);
    }
  }
  /** under every line, icon and label, over every colour (heat, vegetation, city lights): those hid the rain */
  private above(own: string): string | undefined {
    const order = fullLayerOrder(this.o.map as never).filter((l) => l.id !== own);
    return (order.find((l) => ["symbol", "circle", "line"].includes(l.type)) ?? order.find((l) => l.type === "custom"))?.id;
  }
  private swap(): void {
    const old = this.shown!, n = this.next!;
    this.o.map.setPaintProperty(n.id, "raster-opacity", this.pct / 100);
    this.shown = n; this.next = null;
    this.drop(old);
  }
  private drop(p: Pic): void {
    const { map } = this.o;
    if (map.getLayer(p.id)) map.removeLayer(p.id);
    if (map.getSource(p.id)) map.removeSource(p.id);
  }

  private tell(): void {
    const s = this.shown;
    if (!s || this.closed) return;
    const b = this.o.map.getBounds(), view: Box = [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()];
    this.o.onRow(radarRow({
      server: s.server, time: s.time, ok: s.pieces.size, failed: s.failed.size, waiting: s.open > 0, stuck: this.stuck,
      rain: rainInView(s.pieces.values(), view), inCoverage: covered("nowcoast", view),
    }, this.now()));
  }

  setOpacity(pct: number): void {
    this.pct = pct;
    if (this.shown && this.o.map.getLayer(this.shown.id)) this.o.map.setPaintProperty(this.shown.id, "raster-opacity", pct / 100);
  }

  dispose(): void {
    if (this.closed) return;
    this.closed = true;
    this.ending.abort();
    this.stops.forEach((f) => f());
    try { for (const p of [this.next, this.shown]) if (p) this.drop(p); } catch (e) { console.debug("[radar] map already gone:", e); }
    this.next = this.shown = null;
    this.o.maplibre.removeProtocol(RADAR_SCHEME);
  }
}
