// Every plane on the map, worked out off the main thread: which feed to ask, the
// merge of its answers, and the packed numbers the graphics chip draws from.
// Runs inside fleetWorker.ts; pure enough to run in a test as well.
import {
  GLOBAL_FEED_POLL_MS, GLOBAL_RESYNC_MS, STALE_ROW_MS, adaptGlobalPayload, globalQueryBBox, heldQueryCovers, mergeGlobalAnswer, queryUrl, wantsGlobalFeed,
  type AdaptedAircraft, type Bounds, type HeldSet,
} from "@/lib/air/globalFeed";
import { AIR_3D_MIN_ZOOM, buildAircraftInstances, type AirShapeGroup } from "@/lib/air/airLayer";
import { MAX_AIR_GLIDE_SEC, mercVelPerSec } from "@/lib/air/airGlide";
import { PLANE_HOLD_AFTER_SEC } from "@/lib/air/planeMotion";
import { AIRCRAFT_ICON, classifyAircraft } from "@/lib/mapIcons";
import { lonLatToMercator } from "@/lib/orbital/satBuffer";
import { record, type Fetcher } from "./api";

/** the website's own pace for the area feed */
export const AREA_POLL_MS = 15_000;
/** floats per plane: x, y, heading, style, icon, rank, vx, vy, fix time, ease x, ease y */
export const PLANE_STRIDE = 11;
/** a plane is drawn dark once nobody has heard it for this long. The site's two minutes left half the
 *  country dark for a while after each restart of its server; what is older than that already stands still */
const DIM_SEC = 300;
/** how long a plane is carried along its broadcast track without a new fix */
export const FLEET_GLIDE_SEC = PLANE_HOLD_AFTER_SEC;
/** a new fix is eased in over this long, so no plane jumps */
export const FLEET_EASE_SEC = 1.5;
/** a correction larger than this (share of the world) is a new place, not a correction */
const EASE_MAX = 0.002;
export const FLEET_ICONS = [AIRCRAFT_ICON.jet, AIRCRAFT_ICON.turboprop, AIRCRAFT_ICON.helicopter, AIRCRAFT_ICON.unknown];

export interface FleetFrame {
  seq: number; inst: Float32Array; count: number;
  air: Float32Array; airGroups: AirShapeGroup[];
  /** planes in the air among them */
  up: number;
  /** seconds since the shared origin when this was packed */
  at: number;
}
export interface FleetView { bounds: Bounds; zoom: number; lat: number; lon: number }

/** the website's stable per-plane hash (which planes stay when zoomed far out) */
export function rankOf(s: string): number {
  let h = 0;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0;
  return (Math.abs(h) % 100) / 100;
}
const wrap = (d: number) => d - Math.round(d);
/** what is left of a correction, `t` seconds after it was handed over */
export function easeLeft(t: number): number { const k = Math.min(1, Math.max(0, t / FLEET_EASE_SEC)); return 1 - k * k * (3 - 2 * k); }
/** where plane i is drawn: the exact sum the shader does */
export function drawnAt(inst: ArrayLike<number>, i: number, now: number, packedAt: number): { x: number; y: number } {
  const o = i * PLANE_STRIDE, age = Math.min(FLEET_GLIDE_SEC, Math.max(0, now - inst[o + 8])), k = easeLeft(now - packedAt);
  const x = inst[o] + inst[o + 6] * age + inst[o + 9] * k;
  return { x: x - Math.floor(x), y: Math.min(1, Math.max(0, inst[o + 1] + inst[o + 7] * age + inst[o + 10] * k)) };
}

export const cleanQuery = (q: string): string => q.toUpperCase().replace(/[^A-Z0-9-]/g, "").slice(0, 10);
export function matchPlanes(rows: Iterable<AdaptedAircraft>, q: string, max = 12): AdaptedAircraft[] {
  const k = cleanQuery(q).replace(/-/g, "");
  if (k.length < 2) return [];
  const scored: [number, AdaptedAircraft][] = [];
  for (const a of rows) {
    const reg = a.registration.toUpperCase().replace(/-/g, ""), cs = a.callsign.trim().toUpperCase(), ty = (a.type ?? "").toUpperCase();
    const s = reg === k || cs === k ? 0 : reg.startsWith(k) || cs.startsWith(k) ? 1 : ty === k ? 2 : reg.includes(k) || cs.includes(k) ? 3 : -1;
    if (s >= 0) scored.push([s + (a.stale ? 0.5 : 0) + (a.on_ground ? 0.25 : 0), a]);
  }
  return scored.sort((x, y) => x[0] - y[0]).slice(0, max).map((x) => x[1]);
}

/** rows to the packed buffer; `prev` keeps every plane where it was drawn a moment ago */
export function packFleet(rows: AdaptedAircraft[], now: number, receivedAt: number, prev?: { inst: Float32Array; at: number; index: Map<string, number> } | null): { inst: Float32Array; index: Map<string, number>; up: number } {
  const inst = new Float32Array(rows.length * PLANE_STRIDE), index = new Map<string, number>();
  let up = 0;
  rows.forEach((a, i) => {
    const o = i * PLANE_STRIDE, m = lonLatToMercator(a.lon, a.lat), hex = a.icao24!;
    const v = a.stale ? { vx: 0, vy: 0 } : mercVelPerSec(a.lon, a.lat, a.heading, a.velocity_ms, a.on_ground);
    if (!a.on_ground) up++;
    inst[o] = m.x; inst[o + 1] = m.y; inst[o + 2] = a.heading ?? 0;
    // the website's colour rule: ground, under 3,000 m, the rest; dim when the fix is old
    inst[o + 3] = (a.on_ground ? 0 : a.altitude_m != null && a.altitude_m < 3000 ? 1 : 2) + (a.stale && (a.seen_pos ?? Infinity) > DIM_SEC ? 3 : 0);
    inst[o + 4] = Math.max(0, FLEET_ICONS.indexOf(AIRCRAFT_ICON[classifyAircraft(a.type, a.category)]));
    inst[o + 5] = rankOf(hex || a.callsign);
    inst[o + 6] = v.vx; inst[o + 7] = v.vy; inst[o + 8] = receivedAt - (a.seen_pos ?? 0);
    index.set(hex, i);
    const p = prev?.index.get(hex);
    if (prev && p != null) {
      const was = drawnAt(prev.inst, p, now, prev.at), is = drawnAt(inst, i, now, now - FLEET_EASE_SEC);
      const dx = wrap(was.x - is.x), dy = was.y - is.y;
      if (Math.abs(dx) < EASE_MAX && Math.abs(dy) < EASE_MAX) { inst[o + 9] = dx; inst[o + 10] = dy; }
    }
  });
  return { inst, index, up };
}

export class FleetCore {
  rows: AdaptedAircraft[] = [];
  view: FleetView | null = null;
  paused = false;
  private receivedAt = 0;
  private held: HeldSet | null = null;
  private busy: AbortController | null = null;
  private last = 0;
  private wide = true;
  private areaKey = "";
  private areaWait = 0;
  private world: { at: number; rows: AdaptedAircraft[] } | null = null;
  private hidden: string | null = null;
  private own: ReadonlySet<string> = new Set();
  private seq = 0;
  private prev: { inst: Float32Array; at: number; index: Map<string, number> } | null = null;
  private drawn = new Map<number, { fleet: AdaptedAircraft[]; air: AdaptedAircraft[] }>();
  /** origin: the Date.now() that both sides count seconds from */
  constructor(private get: Fetcher, private origin: number, private out: (f: FleetFrame | null) => void) {}
  private sec(): number { return (Date.now() - this.origin) / 1000; }

  /** call about once a second; it paces itself */
  tick(now = Date.now(), force = false): void {
    if (!this.view || this.paused) return;
    const { bounds: b, zoom } = this.view;
    this.wide = b.east > 180 || b.west < -180 || wantsGlobalFeed(this.wide, b, zoom);
    if (!this.wide) return this.area(b, now, force);
    this.areaKey = "";
    const next = globalQueryBBox(b);
    const covers = this.held && heldQueryCovers(this.held.q, next);
    if (this.busy && covers !== false) return;
    if (!force && covers && now - this.last < GLOBAL_FEED_POLL_MS) return;
    if (!force && !covers && now - this.last < 1200) return;
    void this.pull(now, covers ? this.held!.q : next, !!covers);
  }
  private async pull(now: number, q: HeldSet["q"], delta: boolean): Promise<void> {
    this.busy?.abort();
    const ac = (this.busy = new AbortController());
    this.last = now;
    const base = queryUrl(q);
    const useDelta = delta && this.held && now - this.held.lastFullAt < GLOBAL_RESYNC_MS;
    try {
      const raw = await this.get(useDelta ? `${base}${base.includes("?") ? "&" : "?"}changed=${this.held!.at}` : base, ac.signal);
      if (ac.signal.aborted) return;
      const m = mergeGlobalAnswer(this.held, raw, q, Date.now());
      this.held = m.held;
      if (m.changed || !this.rows.length) this.take(adaptGlobalPayload({ at: this.held.at, fields: this.held.fields, rows: Array.from(this.held.rows.values()) }).aircraft);
    } catch { if (!ac.signal.aborted) this.out(null); }
    finally { if (this.busy === ac) this.busy = null; }
  }
  private area(b: Bounds, now: number, force: boolean): void {
    this.held = null;
    // whole half degrees with room around the view, so a small pan asks nothing new
    const la = (b.north - b.south) * 0.2, lo = (b.east - b.west) * 0.2, r = (v: number, f: (n: number) => number) => f(v * 2) / 2;
    const key = `lamin=${Math.max(-85, r(b.south - la, Math.floor))}&lamax=${Math.min(85, r(b.north + la, Math.ceil))}&lomin=${Math.max(-180, r(b.west - lo, Math.floor))}&lomax=${Math.min(180, r(b.east + lo, Math.ceil))}`;
    if (!force && key === this.areaKey && now - this.last < this.areaWait) return;
    if (!force && key !== this.areaKey && now - this.last < 1200) return;
    if (this.busy && key === this.areaKey) return;
    void this.pullArea(key, now);
  }
  private async pullArea(key: string, now: number): Promise<void> {
    this.busy?.abort();
    const ac = (this.busy = new AbortController());
    this.last = now; this.areaKey = key; this.areaWait = AREA_POLL_MS;
    try {
      const d = record(await this.get(`/api/data/aircraft?${key}`, ac.signal));
      if (ac.signal.aborted) return;
      // first rows come at once; the rest of the area is ready a moment later
      if (d.partial) this.areaWait = Math.max(1500, Math.min(60_000, Number(d.retry_after_ms) || 1500));
      if (Array.isArray(d.aircraft)) this.take((d.aircraft as Partial<AdaptedAircraft>[]).map((a) => ({ ...a, callsign: a?.callsign ?? "", registration: a?.registration ?? "", stale: a?.stale === true || (a?.seen_pos ?? 0) * 1000 > STALE_ROW_MS }) as AdaptedAircraft));
    } catch { if (!ac.signal.aborted) this.out(null); }
    finally { if (this.busy === ac) this.busy = null; }
  }
  private take(rows: AdaptedAircraft[]): void {
    this.rows = rows.filter((a) => a.icao24 && Number.isFinite(a.lat) && Number.isFinite(a.lon) && Math.abs(a.lat) <= 85);
    this.receivedAt = this.sec();
    this.pack();
  }
  private pack(): void {
    const now = this.sec(), show = this.hidden ? this.rows.filter((a) => a.icao24 !== this.hidden) : this.rows;
    const flat = this.own.size ? show.filter((a) => !this.own.has(a.icao24!)) : show, p = packFleet(flat, now, this.receivedAt, this.prev);
    this.prev = { inst: p.inst, at: now, index: p.index };
    // the close 3D shapes: only what is around the view, moved up to this moment
    const v = this.view;
    const near = v && v.zoom >= AIR_3D_MIN_ZOOM - 1.5 ? show.filter((a) => !a.stale && Math.abs(a.lat - v.lat) < 8 && Math.abs(a.lon - v.lon) < 12) : [];
    const air = buildAircraftInstances(near), n = near.length ? air.inst.length / air.rows.length : 9;
    air.rows.forEach((a, i) => {
      const age = Math.min(MAX_AIR_GLIDE_SEC, Math.max(0, now - this.receivedAt + ((a as AdaptedAircraft).seen_pos ?? 0)));
      air.inst[i * n] += air.inst[i * n + 6] * age; air.inst[i * n + 1] += air.inst[i * n + 7] * age;
    });
    const seq = ++this.seq;
    this.drawn.set(seq, { fleet: flat, air: air.rows as AdaptedAircraft[] }); this.drawn.delete(seq - 3);
    this.out({ seq, inst: p.inst.slice(), count: flat.length, air: air.inst, airGroups: air.groups, up: p.up + (flat === show ? 0 : show.filter((a) => this.own.has(a.icao24!) && !a.on_ground).length), at: now });
  }
  /** the selected plane is drawn by its own track, so it leaves this set. The owner's planes have a
   *  mark of their own on the flat map; the close 3D shapes keep them */
  hide(hex: string | null, own: readonly string[] = []): void { if (hex === this.hidden && own.length === this.own.size && own.every((h) => this.own.has(h))) return; this.hidden = hex; this.own = new Set(own); if (this.rows.length) this.pack(); }
  row(seq: number, kind: "fleet" | "air", i: number): AdaptedAircraft | null { return this.drawn.get(seq)?.[kind][i] ?? null; }
  /** the whole world once, for search */
  async everyone(): Promise<number> {
    if (!this.world || Date.now() - this.world.at > 60_000) this.world = { at: Date.now(), rows: adaptGlobalPayload(await this.get("/api/data/aircraft/global")).aircraft };
    return this.world.rows.length;
  }
  search(q: string, max?: number): AdaptedAircraft[] { return matchPlanes(this.world?.rows ?? this.rows, q, max); }
}
