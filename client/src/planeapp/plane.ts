// The one selected plane: its live fixes, its flown track, its filed route and
// the smooth motion between fixes.
import { climbRatio, shapeForCategory } from "@/lib/air/airLayer";
import { createPlaneMotion, motionFixFromRow, retargetPlaneMotion, stepPlaneMotion, type MotionOut, type PlaneMotion } from "@/lib/air/planeMotion";
import { createPlanRouteStore, startPlanRoute, type PlanRouteHandle, type PlanRouteState } from "@/lib/air/planRouteController";
import { EtaSmoother, flightEta, remainingRouteKm, type FlightEta } from "@/lib/air/flightEta";
import { airportCode, type PlanAirport } from "@/lib/air/flightPlan";
import { headingAt, type RawTrackPoint } from "@/lib/air/trackModel";
import { frameCore } from "@/render/frameCore";
import type { AdaptedAircraft } from "@/lib/air/globalFeed";
import { record, type Fetcher } from "./api";
import { recorded } from "./myFleet";
import { KT_PER_MS, buildFlight, decodeLive, decodeTrack, fillFixes, gapLines, leadIn, mergeFixes, readingAt, trackGeometry, type Flight, type LiveRow } from "./data";
import { mercOf, type MapView, type Port } from "./map";

export const LIVE_POLL_MS = 2500, TRACK_POLL_MS = 60_000, DAY_POLL_MS = 4 * 60_000, FRESH_MS = 120_000;
/** the whole track is rebuilt at most this often; the newest stretch is drawn from the live fixes */
export const REBUILD_MS = 20_000;
export interface TripPort { id?: string; n?: string; la?: number; lo?: number }
/** began, ended: false when the recording starts or stops in the air, so that end's time is only when the plane was seen */
export interface Trip { start_t: number; end_t: number; duration_s: number; from_airport: TripPort | null; to_airport: TripPort | null; is_flight?: boolean; callsigns?: string[]; began?: boolean; ended?: boolean }
const tripPort = (p: TripPort | null | undefined): Port | null => (p && typeof p.la === "number" && typeof p.lo === "number" ? { code: p.id ?? "", name: p.n ?? "", lat: p.la, lon: p.lo } : null);
const portOf = (a: PlanAirport | null | undefined): Port | null => (a ? { code: airportCode(a) ?? "", name: a.name ?? "", lat: a.lat, lon: a.lon } : null);
export interface PlaneSeed { hex: string; reg?: string | null; callsign?: string | null; type?: string | null; row?: AdaptedAircraft | null; note?: string | null }

export class Plane {
  hex: string; reg: string; callsign: string; type: string;
  row: LiveRow | null = null;
  intent: Record<string, unknown> = {};
  flight: Flight | null = null;
  trackState: "loading" | "ok" | "none" | "error" = "loading";
  trips: Trip[] | null = null;
  motion: MotionOut | null = null;
  liveOk = true;
  note: string | null;
  /** a finished flight chosen from the list, instead of the current one */
  past: Trip | null = null;
  /** that flight is shown only because there is nothing newer (no signal) */
  stale = false;
  /** the scrubber: null follows the plane */
  scrubT: number | null = null;
  readonly plan = createPlanRouteStore();
  private pm: PlaneMotion | null = null;
  private route: PlanRouteHandle | null = null;
  /** the part before the first recorded fix, from the departure airport */
  lead: [number, number][] | null = null;
  private archive: RawTrackPoint[] = [];
  private day: RawTrackPoint[] = [];
  private drawnPlan: PlanRouteState["plan"] = null;
  private crumbs: RawTrackPoint[] = [];
  private builtAt = -Infinity;
  private eta = new EtaSmoother();
  private ac = new AbortController();
  private timers: ReturnType<typeof setTimeout>[] = [];
  private stopped = false;

  constructor(private view: MapView, private get: Fetcher, seed: PlaneSeed, private changed: () => void) {
    this.hex = seed.hex.toLowerCase();
    this.reg = seed.reg ?? ""; this.callsign = seed.callsign?.trim() ?? ""; this.type = seed.type ?? "";
    this.note = seed.note ?? null;
    if (seed.row) this.take({ ...seed.row, baroRateFpm: null, fixMs: Date.now() - (seed.row.seen_pos ?? 0) * 1000 }, seed.row.seen_pos);
    void this.pollLive(); void this.pollTrack(); void this.pollDay(); void this.loadTrips();
    this.startRoute();
  }

  get live(): boolean { return !!this.row && Date.now() - this.row.fixMs < FRESH_MS; }
  get position(): { lon: number; lat: number } | null {
    if (this.motion) return this.motion;
    const s = this.flight?.samples; return s?.length ? s[s.length - 1] : null;
  }
  get planState(): PlanRouteState { return this.plan.get(); }

  private startRoute(): void {
    this.route?.stop();
    this.route = startPlanRoute({
      map: this.view.map as unknown as Parameters<typeof startPlanRoute>[0]["map"], hex: this.hex, store: this.plan, loop: frameCore(), doc: document,
      getLive: () => this.motion && this.row && this.live ? {
        lon: this.motion.lon, lat: this.motion.lat, altM: this.motion.altM, trkDeg: this.motion.headingDeg, callsign: this.callsign || null,
      } : null,
      getCallsign: () => this.callsign || null,
      // the grey route starts where the coloured track ends
      getSeam: () => { const e = this.view.track.getTailEnd(); return e && { mercX: e.mercX, mercY: e.mercY, altM: e.altZ, groundZ: e.groundZ }; },
      fetchImpl: (async (u: string, o?: RequestInit) => {
        const j = { ...record(await this.get(u, o?.signal ?? undefined)) };
        // heights here are above sea level everywhere, so the airports' own
        // elevation must not be subtracted from the route
        for (const k of ["origin", "destination"]) if (j[k]) j[k] = { ...record(j[k]), elevM: null };
        return { ok: true, status: 200, json: async () => j };
      }) as unknown as typeof fetch,
    });
    this.plan.subscribe(() => { if (this.stopped) return; if (this.planState.plan !== this.drawnPlan) this.lines(); this.changed(); });
  }

  private later(fn: () => void, ms: number): void { if (!this.stopped) this.timers.push(setTimeout(fn, ms)); }

  private take(row: LiveRow, ageSec: number | null): void {
    if (this.row && row.fixMs <= this.row.fixMs) { // the same fix again: only its extras can be new
      if (row.baroRateFpm != null) this.row.baroRateFpm = row.baroRateFpm;
      return;
    }
    this.row = row;
    if (row.registration) this.reg = row.registration;
    if (row.callsign.trim()) this.callsign = row.callsign.trim();
    if (row.type) this.type = row.type;
    const now = performance.now(), fix = motionFixFromRow(row), anchor = now - (ageSec ?? 0) * 1000;
    if (this.pm) retargetPlaneMotion(this.pm, fix, anchor, now); else this.pm = createPlaneMotion(fix, anchor, now);
    this.motion = stepPlaneMotion(this.pm, now);
    this.crumbs.push({ t: row.fixMs / 1000, la: row.lat, lo: row.lon, al: row.on_ground ? null : row.altitude_m });
    if (this.crumbs.length > 4000) this.crumbs.splice(0, 1000);
    if (this.trackState !== "loading" && (!this.flight || now - this.builtAt >= REBUILD_MS)) this.rebuild();
  }

  private async pollLive(): Promise<void> {
    if (this.stopped) return;
    if (!document.hidden) try {
      const a = decodeLive(await this.get(`/api/data/aircraft/live/${this.hex}`, this.ac.signal));
      if (this.stopped) return;
      this.liveOk = true; this.intent = a.intent;
      if (a.row) this.take(a.row, a.row.seen_pos);
      this.changed();
    } catch { if (this.stopped) return; this.liveOk = false; this.changed(); }
    this.later(() => void this.pollLive(), this.liveOk ? LIVE_POLL_MS : 8000);
  }

  private async pollTrack(): Promise<void> {
    if (this.stopped) return;
    if (!document.hidden && (!this.past || this.stale)) try {
      const pts = decodeTrack(await this.get(`/api/data/aircraft/track/${this.hex}?max=3000`, this.ac.signal));
      if (this.stopped) return;
      if (pts.length) this.archive = pts;
      this.trackState = "ok"; this.rebuild();
    } catch { if (this.stopped) return; if (this.trackState === "loading") this.trackState = "error"; this.changed(); }
    this.later(() => void this.pollTrack(), this.trackState === "error" ? 10_000 : TRACK_POLL_MS);
  }

  /** the whole day as every receiver heard it: this is what holds the departure */
  private async pollDay(): Promise<void> {
    if (this.stopped) return;
    let wait = DAY_POLL_MS;
    if (!document.hidden && (!this.past || this.stale)) try {
      const d = record(await this.get(`/api/data/aircraft/daytrace/${this.hex}`, this.ac.signal)), pts = decodeTrack(d);
      if (this.stopped) return;
      if (pts.length) { this.day = pts; this.rebuild(); } else if (d.status === "busy") wait = 15_000;
    } catch (e) {
      if (this.stopped) return;
      // the rest of the card works without it, and the filed route stands in for what is missing
      console.warn("planes: the whole day's track didn't load", e);
    }
    this.later(() => void this.pollDay(), wait);
  }

  private async loadTrips(): Promise<void> {
    try {
      const d = record(await this.get(`/api/data/aircraft/trips/${this.hex}`, this.ac.signal));
      if (this.stopped) return;
      this.trips = recorded(d.trips);
      // nothing flown in the last day: show the newest flight on record
      if (this.trackState === "none" && !this.past && this.trips![0]) void this.showTrip(this.trips![0]);
      this.lines(); this.changed();
    } catch { if (!this.stopped) { this.trips = this.trips ?? []; this.changed(); } }
  }

  /** picked: chosen from the list, so it is shown alone, without today's route */
  async showTrip(t: Trip | null, picked = false): Promise<void> {
    this.past = t; this.scrubT = null; this.stale = !!t && !picked;
    if (picked) { this.route?.stop(); this.route = null; }
    if (!t) { this.startRoute(); this.trackState = this.archive.length ? "ok" : "loading"; this.rebuild(); return; }
    this.trackState = "loading"; this.changed();
    try {
      const from = Math.floor(t.start_t), to = Math.min(Math.ceil(t.end_t), from + 48 * 3600);
      const pts = decodeTrack(await this.get(`/api/data/aircraft/track/${this.hex}?from=${from}&to=${to}&max=3000`, this.ac.signal));
      if (this.stopped || this.past !== t) return;
      this.flight = buildFlight(pts, { trim: false });
      this.trackState = this.flight ? "ok" : "none";
      this.draw();
    } catch { if (!this.stopped && this.past === t) { this.trackState = "error"; this.changed(); } }
  }

  private rebuild(): void {
    if (this.past && !this.stale) return;
    const f = buildFlight(mergeFixes(fillFixes(this.day, this.archive), this.crumbs));
    if (this.past && !f) return; // still nothing newer than the old flight
    this.past = null; this.stale = false; this.flight = f; this.builtAt = performance.now();
    this.trackState = this.flight ? "ok" : "none";
    if (!this.flight && this.trips?.[0]) { void this.showTrip(this.trips[0]); return; }
    this.draw();
  }
  private draw(): void {
    this.view.track.setTrack(this.flight ? trackGeometry(this.flight) : null, 1); this.lines();
    this.frame(performance.now()); this.changed();
  }

  /** today's flight, not one chosen from the list */
  get current(): boolean { return !this.past || this.stale; }
  /** where the shown flight began and where it ends (or is going) */
  get from(): Port | null { return this.current && !this.stale ? portOf(this.planState.plan?.origin) ?? tripPort(this.sameTrip()?.from_airport) : tripPort(this.past?.from_airport); }
  get to(): Port | null { return this.current && !this.stale ? portOf(this.planState.plan?.destination) : tripPort(this.past?.to_airport); }
  /** the site's own record of the flight on screen, which names its airport when the recording began on the ground */
  private sameTrip(): Trip | undefined { const t0 = this.flight?.t0; return t0 == null ? undefined : this.trips?.find((t) => Math.abs(t.start_t - t0) < 600); }
  /** the lines on the ground: what wasn't recorded, dashed, and the two airports */
  private lines(): void {
    const f = this.flight, plan = this.planState.plan; this.drawnPlan = plan;
    this.lead = this.past ? null : leadIn(f, plan?.origin ?? null, plan?.points ?? []);
    this.view.setGaps([...(this.lead ? [this.lead] : []), // where heights were sent, the dashes hang at height and need no second line below them
      ...(f ? gapLines(f).filter((_, i) => f.samples[f.breaks[i] - 1].gap || f.samples[f.breaks[i]].gap) : [])]);
    this.view.setPorts([this.from, this.to].filter((p): p is Port => !!p));
  }

  /** the drawn plane and the short stretch from its last real fix */
  frame(now: number): void {
    if (this.pm) this.motion = stepPlaneMotion(this.pm, now);
    const t = this.view.track, f = this.flight;
    if (this.scrubT != null || this.past) {
      const at = this.scrubT ?? f?.t1 ?? null, s = f && at != null ? readingAt(f, at) : null;
      if (s && f) {
        const m = mercOf(s.lon, s.lat);
        t.setMarker({ mercX: m.x, mercY: m.y, altM: s.altM, groundZ: 0, headingDeg: headingAt(f.samples, Math.min(s.t, f.t1 - 5)) ?? 0, climb: climbRatio(s.vsFpm * 0.00508, s.gsKt * 0.514444, false), shape: this.shape });
      } else t.setMarker(null);
      if (this.past) { t.setTail(null); return; }
    }
    const o = this.motion, last = f?.samples[f.samples.length - 1];
    if (!o || !this.row) { if (this.scrubT == null && last && f) {
      const m = mercOf(last.lon, last.lat);
      t.setMarker({ mercX: m.x, mercY: m.y, altM: last.altM, groundZ: 0, headingDeg: headingAt(f.samples, f.t1 - 5) ?? 0, shape: this.shape, estimated: true });
    } t.setTail(null); return; }
    const m = mercOf(o.lon, o.lat), alt = this.row.on_ground ? 0 : o.altM ?? NaN, est = o.phase !== "live";
    if (this.scrubT == null) t.setMarker({
      mercX: m.x, mercY: m.y, altM: alt, groundZ: 0, headingDeg: o.headingDeg ?? 0, shape: this.shape, estimated: est,
      climb: climbRatio(this.row.baroRateFpm == null ? null : this.row.baroRateFpm * 0.00508, this.row.velocity_ms, this.row.on_ground),
    });
    if (last && f && Math.abs(last.t - this.row.fixMs / 1000) < 300) {
      const a = mercOf(last.lon, last.lat);
      t.setTail({ fromMercX: a.x, fromMercY: a.y, fromAltM: last.altM, fromGroundZ: 0, inner: this.sinceTrack(last.t), toMercX: m.x, toMercY: m.y, toAltM: alt, toGroundZ: 0, altMin: f.altMin, altMax: Math.max(f.altMax, f.altMin + 1), drapeBelowM: 0, estimated: est });
    } else t.setTail(null);
  }
  /** live fixes newer than the drawn track, without the newest: the plane is drawn from that one */
  private sinceTrack(t: number): { mercX: number; mercY: number; altM: number; groundZ: number }[] {
    const out = [];
    for (let i = this.crumbs.length - 2; i >= 0 && (this.crumbs[i].t as number) > t; i--) {
      const c = this.crumbs[i], m = mercOf(c.lo as number, c.la as number);
      out.push({ mercX: m.x, mercY: m.y, altM: c.al ?? 0, groundZ: 0 });
    }
    return out.reverse();
  }
  private get shape(): number { return shapeForCategory(this.row?.category ?? null); }

  arrival(nowMs: number): (FlightEta & { shownMs: number }) | null {
    const p = this.planState.plan;
    if (!this.live || !this.motion || !this.row || this.past) return null;
    const e = flightEta(p, { lat: this.motion.lat, lon: this.motion.lon, gsKt: this.row.velocity_ms == null ? null : this.row.velocity_ms * KT_PER_MS, onGround: this.row.on_ground }, nowMs);
    return e && { ...e, shownMs: this.eta.update(`${this.hex}|${e.destCode}`, e.etaMs, nowMs) };
  }
  /** put the grey route back after the map was rebuilt */
  restoreRoute(): void {
    const l = this.route?.layer, m = this.view.map;
    if (l && !m.getLayer(l.id)) m.addLayer(l, m.getLayer(this.view.track.id) ? this.view.track.id : undefined);
  }
  remainingKm(): number | null {
    const p = this.planState.plan, pos = this.position;
    return p?.destination && pos ? remainingRouteKm(p.points.length ? p.points : [p.destination], pos.lat, pos.lon) : null;
  }
  stop(): void {
    this.stopped = true; this.ac.abort(); this.timers.forEach(clearTimeout);
    this.route?.stop(); this.view.setGaps([]); this.view.setPorts([]); this.view.track.setTrack(null); this.view.track.setTail(null); this.view.track.setMarker(null);
  }
}
