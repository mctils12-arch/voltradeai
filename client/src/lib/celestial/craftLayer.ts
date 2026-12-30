// craftLayer: draws the craft far from Earth in the space frame: a symbol each, its name where there is room, the path
// of the ones around the body you are at and of the one you picked. The places come from deepSpace.ts.
//
// A SYMBOL IS NEVER BIGGER THAN ITS ERRAND: a craft whose whole loop is a few pixels on the screen is counted in its
// body's name ("+10 craft") and comes out as you get closer, the way the small moons do.
import { OrbitCurve, type CurveView } from "./orbitCurve";
import { compressDistance } from "./scaleModel";
import { craftOffsetM, type CraftDraw } from "./deepSpace";
import type { CraftHome } from "@shared/deepSpace";
import { placeName, type NameSide, type NamedSpot } from "./spaceTargets";
import { edgedText, spaceFont } from "./spaceText";
import type { CraftState } from "./craftFacts";

interface V { x: number; y: number; z: number }
export const CRAFT_HIT_R = 11;
/** a loop smaller than this on the screen stays in its body's name, px from its middle. */
export const CRAFT_FOLD_PX = 14;
const CROWD_PX = 13;
/** a shape reaching farther than this has no name beside it. */
const NAME_OFF_PX = 90;
const FONT = spaceFont(12);
/** How hard each body pulls, km³/s² (JPL). */
const GM: Record<CraftHome, number> = { sun: 1.327e11, mercury: 22_032, earth: 398_600, moon: 4_903, mars: 42_828, jupiter: 1.267e8 };

export const CRAFT_COLOR: Record<CraftState, string> = { working: "#8fe0ff", unsure: "#8fe0ff", silent: "#a9b4c6", retired: "#a9b4c6", ended: "#a9b4c6" };

/** A small craft with its two wings, filled while it works, an outline once it has stopped. */
export function drawCraftGlyph(c: CanvasRenderingContext2D, x: number, y: number, state: CraftState, s = 1): void {
  const live = state === "working" || state === "unsure";
  c.save();
  c.translate(x, y);
  c.rotate(-Math.PI / 5);
  const parts: [number, number, number, number][] = [[-2.2, -2.6, 4.4, 5.2], [-8.4, -1.7, 5, 3.4], [3.4, -1.7, 5, 3.4]];
  c.beginPath();
  for (const [a, b, w, h] of parts) c.rect(a * s, b * s, w * s, h * s);
  c.moveTo(-3.4 * s, 0); c.lineTo(3.4 * s, 0);
  c.lineJoin = "round";
  c.strokeStyle = "rgba(3,7,14,0.85)"; c.lineWidth = 3 * s; c.stroke();
  if (live) { c.fillStyle = CRAFT_COLOR[state]; c.fill(); }
  c.strokeStyle = CRAFT_COLOR[state]; c.lineWidth = 1 * s; c.stroke();
  c.restore();
}

/** The same symbol for the card. */
export function craftGlyphDataURL(state: CraftState, px = 48): string | undefined {
  try {
    const el = document.createElement("canvas"), c = (el.width = el.height = px, el.getContext("2d"));
    if (!c) return undefined;
    drawCraftGlyph(c, px / 2, px / 2, state, px / 22);
    return el.toDataURL();
  } catch { return undefined; }
}

/** How much of the path is drawn, ms: once round for a craft in orbit, all there is for one on its way. */
export function pathSpanMs(d: CraftDraw, home: CraftHome, timeMs: number): number {
  const all = d.toMs - d.fromMs, rows = d.track.rows, s = (timeMs - d.track.t0) / 1000;
  let i = 0;
  while (i < rows.length - 2 && rows[i + 1][0] <= s) i++;
  const [, x, y, z, vx, vy, vz] = rows[i], r = Math.hypot(x, y, z), a = 1 / (2 / r - (vx * vx + vy * vy + vz * vz) / GM[home]);
  const round = a > 0 ? 2 * Math.PI * Math.sqrt(a ** 3 / GM[home]) * 1000 : Infinity;
  // the still points beside Earth are no orbit around it: the sum above means nothing there
  return home === "earth" ? all : Math.min(round, 2 * all);
}

export interface CraftDef { id: string; name: string; home: CraftHome; draw: CraftDraw }
export interface CraftPaint {
  c: CanvasRenderingContext2D; view: CurveView; timeMs: number; squeeze: number;
  /** drawn place of a body or a craft, and of the camera's own body. */
  pos: Record<string, V>; atId: string;
  /** what the page picked: ringed, named and with its path, whatever else is in the way. */
  picked: string | null;
  names: boolean; paths: boolean;
  hidden: (id: string, x: number, y: number, distM: number) => boolean;
  /** a body's radius as drawn, metres. */
  radiusM: (id: string) => number;
  /** true: its path is drawn elsewhere (probes.ts), the whole of it. */
  flown?: (id: string) => boolean;
  /** its 3D shape, where one is drawn: how far it reaches from its middle, px, and how much of it shows (0 to 1). */
  shape?: (id: string) => { px: number; shows: number } | null;
  /** boxes already written on. */
  taken: { x: number; y: number; w: number; h: number }[];
}

/** Which craft are counted in their body's name from here, by body. */
export function foldCraft(defs: readonly CraftDef[], pos: Record<string, V>, v: CurveView, timeMs: number): { shown: CraftDef[]; folded: Map<string, number> } {
  const shown: CraftDef[] = [], folded = new Map<string, number>();
  for (const d of defs) {
    if (shown.length >= maxFeatures) break;
    if (timeMs < d.draw.fromMs || timeMs > d.draw.toMs) continue;
    if (d.home !== "sun") {
      const p = pos[d.id], h = pos[d.home];
      const depth = Math.hypot(h.x - v.x, h.y - v.y, h.z - v.z);
      if ((Math.hypot(p.x - h.x, p.y - h.y, p.z - h.z) / Math.max(1, depth)) * v.k < CRAFT_FOLD_PX) {
        folded.set(d.home, (folded.get(d.home) ?? 0) + 1);
        continue;
      }
    }
    shown.push(d);
  }
  return { shown, folded };
}

export class CraftLayer {
  private sides = new Map<string, NameSide>();
  private curves = new Map<string, { c: OrbitCurve; track: unknown; span: number; squeeze: number }>();

  private curve(d: CraftDef, p: CraftPaint): OrbitCurve {
    const span = pathSpanMs(d.draw, d.home, p.timeMs), was = this.curves.get(d.id);
    if (was && was.track === d.draw.track && Math.abs(was.span / span - 1) < 0.2) {
      if (was.squeeze !== p.squeeze) { was.squeeze = p.squeeze; was.c.replace(); }
      return was.c;
    }
    const kept = { track: d.draw.track as unknown, span, squeeze: p.squeeze, c: null as unknown as OrbitCurve };
    kept.c = new OrbitCurve((t, out, o) => craftOffsetM(d.draw.track, t, out, o), span, 192, d.home !== "sun" ? undefined : (q, o) => {
      const r = Math.hypot(q[o], q[o + 1], q[o + 2]), f = r > 0 ? compressDistance(r, kept.squeeze) / r : 0;
      q[o] *= f; q[o + 1] *= f; q[o + 2] *= f;
    });
    this.curves.set(d.id, kept);
    return kept.c;
  }

  /** The stretches of a path that its body does not cover, as [from, to] in ms. */
  private inSight(d: CraftDef, p: CraftPaint, from: number, to: number): [number, number][] {
    const R = d.home === "sun" ? 0 : p.radiusM(d.home), h = p.pos[d.home];
    if (!R || !h) return [[from, to]];
    const hx = h.x - p.view.x, hy = h.y - p.view.y, hz = h.z - p.view.z, H2 = hx * hx + hy * hy + hz * hz;
    if ((R / Math.sqrt(H2)) * p.view.k < 3 || H2 <= R * R) return [[from, to]];
    const q = [0, 0, 0];
    const covered = (t: number): boolean => {
      craftOffsetM(d.draw.track, t, q);
      const x = hx + q[0], y = hy + q[1], z = hz + q[2], L = Math.hypot(x, y, z), along = (hx * x + hy * y + hz * z) / L;
      const off2 = H2 - along * along;
      return off2 < R * R && along > 0 && L > along - Math.sqrt(R * R - off2);
    };
    const out: [number, number][] = [], N = 120;
    let a = from, was = covered(from);
    const edge = (lo: number, hi: number, start: boolean): number => {
      for (let i = 0; i < 12; i++) { const m = (lo + hi) / 2; if (covered(m) === start) lo = m; else hi = m; }
      return (lo + hi) / 2;
    };
    for (let i = 1; i <= N; i++) {
      const t0 = from + ((to - from) * (i - 1)) / N, t1 = from + ((to - from) * i) / N, now = covered(t1);
      if (now !== was) { const e = edge(t0, t1, was); if (now) out.push([a, e]); else a = e; }
      was = now;
    }
    if (!was) out.push([a, to]);
    return out;
  }

  /** Paths first, then symbols and names, the picked one last to be drawn and first to be named. */
  paint(shown: readonly CraftDef[], p: CraftPaint): { spots: NamedSpot[]; fastestPxPerS: number } {
    const { c, view: v, pos } = p, spots: NamedSpot[] = [];
    let fastest = 0;
    const sees = (d: CraftDef): { x: number; y: number; dist: number } | null => {
      const q = pos[d.id], rx = q.x - v.x, ry = q.y - v.y, rz = q.z - v.z;
      const depth = rx * v.f.x + ry * v.f.y + rz * v.f.z;
      if (depth <= 0) return null;
      const x = v.cx + (v.k * (rx * v.r.x + ry * v.r.y + rz * v.r.z)) / depth, y = v.cy - (v.k * (rx * v.u.x + ry * v.u.y + rz * v.u.z)) / depth;
      if (!(x > -20 && y > -20 && x < v.w + 20 && y < v.h + 20)) return null;
      return { x, y, dist: Math.hypot(rx, ry, rz) };
    };
    c.save();
    for (const d of shown) {
      const mine = d.id === p.picked;
      // a path for what you picked, and for the working ones around the body you are at
      if (!mine && !(p.paths && (d.id === p.atId || (d.home === p.atId && d.draw.state !== "retired")))) continue;
      if (p.flown?.(d.id)) continue;
      const curve = this.curve(d, p), h = d.home === "sun" ? { x: 0, y: 0, z: 0 } : pos[d.home];
      curve.ready(p.timeMs);
      const half = curve.periodMs / 2, from = Math.max(d.draw.fromMs, p.timeMs - half), to = Math.min(d.draw.toMs, p.timeMs + half);
      const rgb = CRAFT_COLOR[d.draw.state], line = (a: number, b: number, alpha: number): void => {
        if (b <= a) return;
        c.globalAlpha = alpha;
        c.beginPath();
        curve.draw(c, v, h.x, h.y, h.z, p.timeMs, pos[d.id], a, b);
        c.stroke();
      };
      c.strokeStyle = rgb;
      c.lineWidth = mine ? 1.6 : 1;
      for (const [a, b] of this.inSight(d, p, from, to)) {
        line(a, Math.min(b, p.timeMs), mine ? 0.8 : 0.3);
        line(Math.max(a, p.timeMs), b, mine ? 0.35 : 0.14);       // where it goes next is fainter than where it has been
      }
    }
    c.restore();
    const order = [...shown].sort((a, b) => Number(b.id === p.picked) - Number(a.id === p.picked));
    const names: { d: CraftDef; x: number; y: number; spot: NamedSpot }[] = [];
    for (const d of order) {
      const s = sees(d);
      if (!s || (d.id !== p.picked && p.hidden(d.id, s.x, s.y, s.dist))) continue;
      const spot: NamedSpot = { id: d.id, x: s.x, y: s.y, r: Math.max(CRAFT_HIT_R, p.shape?.(d.id)?.px ?? 0) };
      spots.push(spot);
      names.push({ d, x: s.x, y: s.y, spot });
      const [, , , , vx, vy, vz] = d.draw.track.rows[0];
      fastest = Math.max(fastest, (Math.hypot(vx, vy, vz) * 1000 * v.k) / s.dist);
    }
    c.save();
    c.font = FONT; c.textAlign = "left"; c.textBaseline = "middle"; c.lineJoin = "round";
    for (let i = names.length - 1; i >= 0; i--) {
      const n = names[i];
      // where several crowd together the first keeps its size and the others are small beside it
      const crowded = names.slice(0, i).some((m) => Math.hypot(m.x - n.x, m.y - n.y) < CROWD_PX);
      const gone = p.shape?.(n.d.id)?.shows ?? 0;
      if (gone >= 1) continue;                            // the craft itself is there to see
      c.globalAlpha = 1 - gone;
      drawCraftGlyph(c, n.x, n.y, n.d.draw.state, crowded ? 0.6 : 1);
      if (n.d.id !== p.picked) continue;
      c.strokeStyle = "rgba(77,163,255,0.95)"; c.lineWidth = 2;
      c.beginPath(); c.arc(n.x, n.y, CRAFT_HIT_R + 2, 0, Math.PI * 2); c.stroke();
    }
    c.globalAlpha = 1;
    const taken = p.taken.slice();
    for (const n of names) {
      if (!p.names && n.d.id !== p.picked) continue;
      if (n.spot.r > NAME_OFF_PX) continue;               // it fills the picture and the line at the top names it
      const put = placeName(n, n.spot.r, c.measureText(n.d.name).width, taken, this.sides.get(n.d.id), v);
      if (!put) continue;
      this.sides.set(n.d.id, put.side);
      taken.push(put.box);
      n.spot.label = put.box;
      edgedText(c, n.d.name, put.box.x, put.box.y + 8, n.d.draw.state === "working" || n.d.draw.state === "unsure" ? "rgba(196,236,250,0.96)" : "rgba(176,186,202,0.95)");
    }
    c.restore();
    return { spots, fastestPxPerS: fastest };
  }

  /** Lets go of the kept paths: all this layer holds. */
  dispose(): void { this.curves.clear(); this.sides.clear(); }
}

// ── Law IV budget: strokes and glyphs on the space view's own 2D canvas, no textures and no buffers of its own. ──
/** more craft than this are not drawn (45 are listed today). */
export const maxFeatures = 64;
export const vramBudget = 0; // MB

/** How soon the picture is out of date by a pixel, for the page's clock: between ten times a second and once a minute. */
export const tickFor = (pxPerS: number): number => Math.max(100, Math.min(60_000, 1000 / Math.max(1e-6, pxPerS)));
