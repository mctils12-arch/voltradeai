// probes: the paths the probes really flew, the missions that have ended, and what they found (owner, 2026-12-29: "you
// can go out and see like some of the probes that we've sent off into space. And those are what we wanted rendered").
// The craft that still fly get their places from our server (deepSpace.ts), a year or so either way. This adds:
//  * the whole path each one flew, launch to end or to today and as planned from here (public/space/probes/paths, NASA/JPL
//    Horizons, one small file each, fetched when its probe is picked), which also gives its place at any earlier time;
//  * the ones that are no more: Cassini, Galileo, MESSENGER, Rosetta, at the last place NASA has for them;
//  * the words for the cards (public/space/probes/facts.json), each with the page it was read on.
// scripts/space/probe_paths.mjs makes the path files; probes.test.ts fails 60 days before one of them runs out.
import { rowAt, between, trackFrom, trackTo, type CraftTrack } from "@shared/deepSpace";
import { versioned } from "../fileVersions";
import { edgedText, spaceFont } from "./spaceText";
import { toDateAxes, type CraftDraw } from "./deepSpace";
import { compressDistance } from "./scaleModel";
import type { CurveView } from "./orbitCurve";
import type { SpaceBodyDef, Vec3 } from "./spaceFrame";

export type ProbeHome = "sun" | "mercury" | "jupiter" | "saturn";
export interface ProbeLeg { home: ProbeHome; rides?: true; t0: number; rows: number[][] }
export interface ProbePath { id: string; source: string; asked: string; legs: ProbeLeg[] }
export interface ProbeWords {
  src: string[]; visits: [string, string][]; found: string;
  /** only for the ones our server has no positions for: the missions that ended. */
  name?: string; who?: string; launched?: string; what?: string; end?: [string, string]; home?: ProbeHome;
}
export interface ProbeFacts { checked: string; sources: Record<string, [string, string, string]>; probes: Record<string, ProbeWords> }

/** the probes with a path file. */
export const PROBE_PATHS: ReadonlySet<string> = new Set(["voyager1", "voyager2", "pioneer10", "pioneer11", "new-horizons", "cassini", "galileo", "messenger", "rosetta", "dawn", "juno", "parker", "clipper", "juice", "psyche", "lucy"]);

/** Where the ended ones were last, km from the middle of their home (J2000 ecliptic), and when: the last row of their
 *  path files (probes.test.ts), here so that they can be shown before any path is loaded. */
export const LAST_PLACE: Readonly<Record<string, { home: ProbeHome; atMs: number; km: readonly [number, number, number] }>> = Object.freeze({
  cassini: { home: "saturn", atMs: 1505469600000, km: [49118, 57455, 36625] },
  galileo: { home: "jupiter", atMs: 1064167200000, km: [129507, 122402, 4227] },
  messenger: { home: "mercury", atMs: 1430421480000, km: [2816, -714, -84] },
});
const FOREVER = 1e11;                                     // seconds: three thousand years
const still = (id: string): ProbeLeg => { const l = LAST_PLACE[id]; return { home: l.home, t0: l.atMs, rows: [[0, ...l.km, 0, 0, 0], [FOREVER, ...l.km, 0, 0, 0]] }; };
const inside = (l: { t0: number; rows: number[][] }, t: number): boolean => { const s = (t - l.t0) / 1000; return s >= l.rows[0][0] && s <= l.rows[l.rows.length - 1][0]; };
const asTrack = (l: ProbeLeg): CraftTrack => ({ t0: l.t0, rows: l.rows, gotAt: l.t0 });

/** Pure: what gives a probe's place at a moment: our server's rows where they reach, else the path it flew, else, once
 *  it has ended, the last place it was at. Null: nobody has a place for it then. */
export function legAt(id: string, t: number, server: { home: ProbeHome; track: CraftTrack } | null, path: ProbePath | null): { home: ProbeHome; track: CraftTrack; kind: "server" | "path" | "last" } | null {
  if (server && inside(server.track, t)) return { ...server, kind: "server" };
  const leg = path?.legs.find((l) => inside(l, t));
  if (leg) return { home: leg.home, track: asTrack(leg), kind: leg.rides ? "last" : "path" };
  if (LAST_PLACE[id] && t >= LAST_PLACE[id].atMs) return { home: LAST_PLACE[id].home, track: asTrack(still(id)), kind: "last" };
  return null;
}

/** What the space frame keeps for its probes. */
export class ProbeBook {
  facts: ProbeFacts | null = null;
  readonly paths = new Map<string, ProbePath>();
  private asked = new Set<string>();
  private server = new Map<string, { home: ProbeHome; track: CraftTrack }>();
  private abort = new AbortController();
  /** bytes of the files read, for the tests and the timing. */
  bytes = 0;
  constructor(private onUpdate: () => void, private load: (url: string, s: AbortSignal) => Promise<string> = async (url, signal) => { const r = await fetch(url, { signal }); if (!r.ok) throw new Error(`${r.status}`); return r.text(); }) {}

  private get<T>(file: string, take: (v: T) => void): void {
    if (this.asked.has(file)) return;
    this.asked.add(file);
    const { signal } = this.abort;
    void this.load(versioned(`/space/probes/${file}`), signal).then((s) => {
      if (signal.aborted) return;
      this.bytes += s.length;
      take(JSON.parse(s) as T);
      this.onUpdate();
    }).catch((e) => { if (!signal.aborted) { this.asked.delete(file); console.warn(`[probes] ${file} did not load`, e); } });
  }
  wantFacts(): void { this.get<ProbeFacts>("facts.json", (v) => { this.facts = v; }); }
  wantPath(id: string): void { if (PROBE_PATHS.has(id)) this.get<ProbePath>(`paths/${id}.json`, (v) => { this.paths.set(id, v); }); }

  /** our server's own rows for a craft, kept beside the path so either can answer. */
  setServer(id: string, home: ProbeHome, track: CraftTrack): void { this.server.set(id, { home, track }); }
  at(id: string, t: number): ReturnType<typeof legAt> { return legAt(id, t, this.server.get(id) ?? null, this.paths.get(id) ?? null); }
  serverTrack(id: string): CraftTrack | null { return this.server.get(id)?.track ?? null; }

  /** The ended missions as bodies, once their words are in. Rosetta's place is its comet's, which only its path has. */
  ended(have: (id: string) => boolean, homePos: (id: string, t: number) => Vec3, offset: (t: CraftTrack, ms: number, out: number[]) => void): SpaceBodyDef[] {
    const out: SpaceBodyDef[] = [];
    if (this.facts) for (const [id, w] of Object.entries(this.facts.probes)) {
      if (!w.end || !w.name || have(id)) continue;
      const leg = LAST_PLACE[id] ? still(id) : this.paths.get(id)?.legs.find((l) => l.rides);
      if (!leg) { this.wantPath(id); continue; }
      const draw: CraftDraw = { state: "ended", track: asTrack(leg), fromMs: trackFrom(asTrack(leg)), toMs: trackTo(asTrack(leg)) };
      const def: SpaceBodyDef = {
        id, name: w.name, radiusKm: 0.005, color: "#9fe3ff", mapAnchor: null, parentId: leg.home === "sun" ? null : leg.home, craft: draw,
        ephemeris: (ms) => {
          const p = [0, 0, 0]; offset(def.craft!.track, ms, p);
          const h = def.parentId ? homePos(def.parentId, ms) : null;
          return { x: (h?.x ?? 0) + p[0], y: (h?.y ?? 0) + p[1], z: (h?.z ?? 0) + p[2] };
        },
      };
      out.push(def);
    }
    return out;
  }
  dispose(): void { this.abort.abort(); this.paths.clear(); this.server.clear(); this.facts = null; }
}

// ── the path it flew ──
const TOL_PX = 0.35, MAX_DEEP = 13;
interface P3 { x: number; y: number; z: number }
export interface PathPaint {
  c: CanvasRenderingContext2D; view: CurveView; timeMs: number; squeeze: number;
  /** where a home is drawn. */
  pos: Record<string, P3>;
  color: string;
  /** 1, less as its 3D shape takes over. */
  alpha: number;
  /** its places at the visits get a dot and a name. */
  names: boolean;
  taken: { x: number; y: number; w: number; h: number }[];
}
/** Draws every leg, the flown part brighter than what is planned. Each row's piece is a cubic, halved on the screen
 *  until it bends by less than a third of a pixel: a handful of rows gives a smooth line at any zoom. Returns the count of points. */
export function paintPath(path: ProbePath, near: CraftTrack | null, words: ProbeWords | null, p: PathPaint): number {
  const { c, view: v } = p, NEAR = 1e-6;
  let points = 0;
  const w = [0, 0, 0];
  const place = (leg: ProbeLeg, i: number, s: number): P3 => {
    // where our server's newer rows reach, they are the line, so that it runs through the craft itself
    const ms = leg.t0 + s * 1000;
    if (near && leg.home === "sun" && inside(near, ms)) { const u = (ms - near.t0) / 1000, k = Math.min(rowAt(near.rows, u), near.rows.length - 2); between(near.rows[k], near.rows[k + 1], u, w); }
    else between(leg.rows[i], leg.rows[i + 1], s, w);
    toDateAxes(w, 0, p.timeMs);
    let [x, y, z] = w; x *= 1000; y *= 1000; z *= 1000;
    if (leg.home === "sun") { const r = Math.hypot(x, y, z), f = r > 0 ? compressDistance(r, p.squeeze) / r : 0; return { x: x * f, y: y * f, z: z * f }; }
    const h = p.pos[leg.home];
    return { x: h.x + x, y: h.y + y, z: h.z + z };
  };
  interface S { x: number; y: number; d: number; q: P3 }
  const see = (q: P3): S => {
    const x = q.x - v.x, y = q.y - v.y, z = q.z - v.z, d = x * v.f.x + y * v.f.y + z * v.f.z;
    return { x: v.cx + (v.k * (x * v.r.x + y * v.r.y + z * v.r.z)) / d, y: v.cy - (v.k * (x * v.u.x + y * v.u.y + z * v.u.z)) / d, d, q };
  };
  /** the point where a piece comes into view in front of the camera. */
  const cut = (a: S, b: S): S => { const e = Math.max(a.d, b.d) * NEAR, t = (e - a.d) / (b.d - a.d); return see({ x: a.q.x + (b.q.x - a.q.x) * t, y: a.q.y + (b.q.y - a.q.y) * t, z: a.q.z + (b.q.z - a.q.z) * t }); };
  let pen: S | null = null;
  const line = (a: S, b: S): void => {
    if (a.d <= 0 && b.d <= 0) { pen = null; return; }
    const from = a.d > 0 ? a : cut(a, b), to = b.d > 0 ? b : cut(a, b);
    // far outside the picture a line is only a number for the canvas to clip: keep them sane
    const lim = 1e6; if (Math.abs(from.x) > lim || Math.abs(from.y) > lim || Math.abs(to.x) > lim || Math.abs(to.y) > lim) { pen = null; return; }
    if (pen !== a || a.d <= 0) c.moveTo(from.x, from.y);
    c.lineTo(to.x, to.y); points++;
    pen = b.d > 0 ? b : null;
  };
  const piece = (leg: ProbeLeg, i: number, s0: number, a: S, s1: number, b: S, deep: number): void => {
    if (a.d <= 0 && b.d <= 0 && deep > 3) { pen = null; return; }
    const sm = (s0 + s1) / 2, m = see(place(leg, i, sm));
    let split: boolean;
    if (a.d > 0 && b.d > 0 && m.d > 0) {
      const x0 = Math.min(a.x, b.x, m.x), x1 = Math.max(a.x, b.x, m.x), y0 = Math.min(a.y, b.y, m.y), y1 = Math.max(a.y, b.y, m.y), pad = 40 + 0.5 * Math.max(x1 - x0, y1 - y0);
      const L = Math.hypot(b.x - a.x, b.y - a.y) || 1e-9, bend = L < 1e-6 ? Math.hypot(m.x - a.x, m.y - a.y) : Math.abs((b.x - a.x) * (a.y - m.y) - (a.x - m.x) * (b.y - a.y)) / L;
      split = Math.max(bend, Math.hypot(m.x - a.x, m.y - a.y) - L) > TOL_PX && x1 > -pad && x0 < v.w + pad && y1 > -pad && y0 < v.h + pad;
    } else split = deep < 9;
    if (split && deep < MAX_DEEP) { piece(leg, i, s0, a, sm, m, deep + 1); piece(leg, i, sm, m, s1, b, deep + 1); } else { line(a, m); line(m, b); }
  };
  const stretch = (leg: ProbeLeg, from: number, to: number): void => {
    if (to <= from) return;
    pen = null;
    let i = Math.min(rowAt(leg.rows, from), leg.rows.length - 2), s = from, a = see(place(leg, i, s));
    for (; i < leg.rows.length - 1 && s < to; i++) { const e = Math.min(to, leg.rows[i + 1][0]); if (e <= s) continue; const b = see(place(leg, i, e)); piece(leg, i, s, a, e, b, 0); s = e; a = b; }
  };
  c.save();
  c.lineWidth = 1.6; c.lineJoin = "round"; c.strokeStyle = p.color;
  for (const leg of path.legs) {
    const now = (p.timeMs - leg.t0) / 1000, a = leg.rows[0][0], b = leg.rows[leg.rows.length - 1][0];
    if (leg.rides) continue;                              // the comet's own way since: not something the probe flew
    c.globalAlpha = 0.75 * p.alpha; c.beginPath(); stretch(leg, a, Math.min(b, now)); c.stroke();
    if (now < b) { c.globalAlpha = 0.3 * p.alpha; c.beginPath(); stretch(leg, Math.max(a, now), b); c.stroke(); }
  }
  if (words && p.names && p.alpha > 0.3) {
    c.font = spaceFont(11); c.textBaseline = "middle"; c.textAlign = "left";
    for (const [day, what] of words.visits) {
      const ms = Date.parse(`${day}T12:00:00Z`), leg = path.legs.find((l) => l.home === "sun" && !l.rides && inside(l, ms));
      if (!leg) continue;
      const s = (ms - leg.t0) / 1000, q = see(place(leg, Math.min(rowAt(leg.rows, s), leg.rows.length - 2), s));
      if (!(q.d > 0 && q.x > 0 && q.y > 0 && q.x < v.w && q.y < v.h)) continue;
      const words2 = `${what} ${day.slice(0, 4)}`, tw = c.measureText(words2).width, box = { x: q.x + 8, y: q.y - 8, w: tw, h: 15 };
      if (p.taken.some((t) => box.x < t.x + t.w && box.x + box.w > t.x && box.y < t.y + t.h && box.y + box.h > t.y) || box.x + box.w > v.w - 4) continue;
      p.taken.push(box);
      c.globalAlpha = p.alpha;
      c.beginPath(); c.arc(q.x, q.y, 2.6, 0, Math.PI * 2); c.fillStyle = "#020409"; c.fill(); c.lineWidth = 1.4; c.strokeStyle = p.color; c.stroke();
      edgedText(c, words2, box.x, q.y, "rgba(176,206,222,0.95)");
    }
  }
  c.restore();
  return points;
}
export const maxFeatures = PROBE_PATHS.size + Object.keys(LAST_PLACE).length;
export const vramBudget = 0;                             // MB: words and strokes; the 3D shapes' own is in probeModels.ts
