// galaxy/spaceDeep: what the space view (celestial/spaceFrame.ts) needs to know once it zooms out past the planets, kept
// out of that file: how far, how fast, which way is up, what the camera looks at, the distance rings and the names. Pure,
// but for the two that draw on a 2D canvas.
import { CENTRE_M, R_SUN_KPC } from "./galaxyModel";
import { GAL } from "./frames";
import { AU_M, LY_M, PC_M, add, dot, len, mul, toScreen, unit, type DeepSpot, type DeepView, type Vec3 } from "./types";
import { boxesMeet, type NameBox, type NamedSpot } from "../celestial/spaceTargets";
import { edgedText, spaceFont } from "../celestial/spaceText";

const smooth = (a: number, b: number, x: number): number => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
/** 0 at distance `a`, 1 at `b`, evenly over the powers of ten between. */
const over = (a: number, b: number, d: number): number => smooth(Math.log(a), Math.log(b), Math.log(Math.max(1, d)));

/** As far out as the wheel goes: the whole galaxy with room around it (480,000 light years: a phone held upright needs that). */
export const DEEP_MAX_M = 4.5e21;
/** Past this the planets are one point and one name. */
export const FOLD_M = 500 * AU_M;
/** The sky comes up as you leave the Earth and the Moon behind. */
export const skyShare = (earthDistM: number): number => over(1.6e9, 3e10, earthDistM);
export const SKY_FROM_M = 8e8;

/** How much further one step of the wheel goes out there: at a fifth a notch it is 117 notches from Neptune to the whole
 *  galaxy, at this about 40. The power a zoom factor is raised to. */
export const farGain = (distM: number): number => 1 + 2 * over(50 * AU_M, 5_000 * AU_M, distM);

/** Which way is up: the solar system's own north among the planets, the galaxy's once the stars are around you. The two
 *  are 60 degrees apart, so the view leans over slowly, between 1 and 1,000 light years. */
export function deepUp(distM: number, ecliptic: Vec3): Vec3 {
  const t = over(1 * LY_M, 1_000 * LY_M, distM);
  return t <= 0 ? ecliptic : t >= 1 ? GAL.Z : unit(add(mul(ecliptic, 1 - t), mul(GAL.Z, t)));
}

/** From far out the view is of the galaxy and not of the Sun: what the camera looks at slides to the middle. */
export const lookDrift = (distM: number): Vec3 => mul(CENTRE_M, over(2_600 * LY_M, 40_000 * LY_M, distM));

/** Zooming out lifts the camera above the disc, or a zoom out from the planets could end edge-on in the dust. */
export function liftOut(dir: Vec3, wasM: number, nowM: number): Vec3 {
  if (!(nowM > wasM) || nowM < 100 * LY_M || nowM > 60_000 * LY_M) return dir;
  const s = dot(dir, GAL.Z), goal = Math.sin((38 * Math.PI) / 180);
  if (s >= goal) return dir;
  const part = Math.min(1, Math.log(nowM / wasM) * 0.45), flat = unit(add(dir, mul(GAL.Z, -s))), s2 = s + (goal - s) * part;
  return unit(add(mul(flat, Math.sqrt(1 - s2 * s2)), mul(GAL.Z, s2)));
}
/** The camera's place out of a distance and a direction can't be read back at once where the look-at slides: the
 *  distance that puts the camera there. */
export function undrift(cam: Vec3): { dir: Vec3; dist: number } {
  let d = len(cam), q = cam;
  for (let i = 0; i < 40; i++) { q = add(cam, mul(lookDrift(d), -1)); d += (len(q) - d) * 0.6; }
  return { dir: unit(q), dist: d };
}

/** "4.24 light years", from where an AU stops meaning anything. */
export const LY_FROM_M = 0.1 * LY_M;
export function fmtLightYears(m: number): string {
  const ly = m / LY_M;
  if (ly >= 999_500) return `${Number((ly / 1e6).toPrecision(3)).toLocaleString("en-US")} million light years`;
  return `${ly < 10 ? ly.toFixed(2) : ly < 100 ? ly.toFixed(1) : Number(ly.toPrecision(3)).toLocaleString("en-US")} light years`;
}

// ── distance rings ──
const RINGS = [1, 10, 100, 1_000, 10_000] as const, SEG = 160;
interface RingStyle { alpha: number; dash: boolean; text: string }
function circle(c: CanvasRenderingContext2D, v: DeepView, mid: Vec3, r: number, s: RingStyle, boxes: NameBox[]): void {
  let open = false, best: { x: number; y: number } | null = null;
  c.beginPath();
  for (let i = 0; i <= SEG; i++) {
    const a = (i / SEG) * Math.PI * 2, p = toScreen(add(mid, add(mul(GAL.X, r * Math.cos(a)), mul(GAL.Y, r * Math.sin(a)))), v);
    if (!p || Math.abs(p.x) > 2e4 || Math.abs(p.y) > 2e4) { open = false; continue; }
    if (open) c.lineTo(p.x, p.y); else c.moveTo(p.x, p.y);
    open = true;
    if (p.x > 90 && p.x < v.w - 90 && p.y > 70 && p.y < v.h - 60 && (!best || p.y > best.y)) best = p;
  }
  c.setLineDash(s.dash ? [5, 6] : []);
  c.strokeStyle = `rgba(150,185,235,${(0.34 * s.alpha).toFixed(3)})`; c.lineWidth = 1; c.stroke(); c.setLineDash([]);
  if (!best || s.alpha < 0.3) return;
  c.font = spaceFont(11); c.textAlign = "center"; c.textBaseline = "middle";
  const w = c.measureText(s.text).width, box = { x: best.x - w / 2, y: best.y - 7, w, h: 14 };
  if (!boxes.some((b) => boxesMeet(b, box))) { boxes.push(box); edgedText(c, s.text, best.x, best.y, `rgba(170,198,238,${(0.9 * s.alpha).toFixed(3)})`); }
  c.textAlign = "left";
}
/** Circles round the Sun in the galaxy's plane, 1 to 10,000 light years, each while it is a sensible size on screen; and
 *  from far out the Sun's own way round the galaxy. */
export function drawRings(c: CanvasRenderingContext2D, v: DeepView, boxes: NameBox[]): void {
  const d = len(v.cam);
  if (d < 0.2 * LY_M) return;
  for (const ly of RINGS) {
    const px = ((ly * LY_M) / d) * v.k, alpha = smooth(35, 110, px) * (1 - smooth(1.6 * v.h, 4 * v.h, px));
    if (alpha > 0.02) circle(c, v, { x: 0, y: 0, z: 0 }, ly * LY_M, { alpha, dash: false, text: `${ly.toLocaleString("en-US")} light year${ly === 1 ? "" : "s"}` }, boxes);
  }
  const alpha = over(9_000 * LY_M, 30_000 * LY_M, d) * (1 - over(300_000 * LY_M, 500_000 * LY_M, d));
  if (alpha > 0.02) circle(c, v, CENTRE_M, R_SUN_KPC * 1000 * PC_M, { alpha, dash: true, text: "The Sun's path, once in 230 million years" }, boxes);
}

/** The names of deep space, biggest first, where there is room; returns what can be tapped. */
export function drawNames(c: CanvasRenderingContext2D, v: DeepView, spots: DeepSpot[], boxes: NameBox[], skip: string): NamedSpot[] {
  const out: NamedSpot[] = [], most = v.w < 600 ? 12 : 26;
  let n = 0;
  c.font = spaceFont(12); c.textBaseline = "middle"; c.textAlign = "left";
  for (const s of spots.filter((x) => x.alpha > 0.05).sort((a, b) => b.rank - a.rank)) {
    const spot: NamedSpot = { id: s.id, x: s.x, y: s.y, r: s.r };
    if (s.r > 0) out.push(spot);
    if (!v.labels || s.id === skip || n >= most) continue;
    const note = s.note ? ` · ${s.note}` : "", nw = c.measureText(s.name).width, w = nw + (note ? c.measureText(note).width : 0), gap = s.r > 0 ? 9 : -w / 2;
    const box = [{ x: s.x + gap, y: s.y - 7, w, h: 14 }, { x: s.x - gap - w, y: s.y - 7, w, h: 14 }]
      .find((b) => b.x > 4 && b.x + w < v.w - 4 && b.y > 4 && b.y < v.h - 18 && !boxes.some((q) => boxesMeet(q, b)));
    if (!box) continue;
    boxes.push(box); spot.label = box; n++;
    edgedText(c, s.name, box.x, s.y, `rgba(222,231,245,${(0.95 * s.alpha).toFixed(3)})`);
    if (note) edgedText(c, note, box.x + nw, s.y, `rgba(150,166,192,${(0.95 * s.alpha).toFixed(3)})`);
  }
  return out;
}
