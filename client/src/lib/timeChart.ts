// The maths behind a small chart of readings over time (components/CushingTanksPanel.tsx): straight pieces of line that
// stop where readings are too far apart to join, tidy marks on both axes, and the reading nearest a finger.
// Hermetic. `npx tsx --test client/src/lib/timeChart.test.ts`.

export type Reading = readonly [day: string, value: number];
const DAY = 86_400_000;
export const dayMs = (iso: string): number => Date.parse(`${iso.slice(0, 10)}T00:00:00Z`);

export interface Frame { x0: number; x1: number; lo: number; hi: number; w: number; h: number; left: number; right: number; top: number; bottom: number }
export const xOf = (f: Frame, ms: number): number => f.left + ((ms - f.x0) / Math.max(1, f.x1 - f.x0)) * (f.w - f.left - f.right);
export const yOf = (f: Frame, v: number): number => f.top + (1 - (v - f.lo) / Math.max(1e-9, f.hi - f.lo)) * (f.h - f.top - f.bottom);
export const msAt = (f: Frame, x: number): number => f.x0 + ((x - f.left) / (f.w - f.left - f.right)) * (f.x1 - f.x0);

/** One path, lifted wherever two readings are more than `gapDays` apart. */
export function linePath(f: Frame, points: readonly Reading[], gapDays: number): string {
  let out = "", was = -Infinity;
  for (const [d, v] of points) {
    const ms = dayMs(d);
    out += `${ms - was > gapDays * DAY ? "M" : "L"}${xOf(f, ms).toFixed(1)} ${yOf(f, v).toFixed(1)}`;
    was = ms;
  }
  return out;
}

/** Round marks that hold every value: 3 to 6 of them. */
export function valueTicks(lo: number, hi: number): number[] {
  if (hi - lo < 1e-6) { lo -= 1; hi += 1; }
  const span = hi - lo, raw = span / 4, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const out: number[] = [];
  for (let v = Math.floor(lo / step + 1e-9) * step; ; v += step) { out.push(+v.toFixed(6)); if (v >= hi - 1e-9) break; }
  return out;
}

/** Years over a long span, every third month over about one. */
export function timeTicks(x0: number, x1: number): { ms: number; label: string }[] {
  const years = (x1 - x0) / (365.25 * DAY), out: { ms: number; label: string }[] = [];
  const a = new Date(x0), step = years > 1.6 ? 12 : 3;
  for (let i = 0; i < 80; i++) {
    const ms = Date.UTC(a.getUTCFullYear(), i * step, 1);
    if (ms > x1) break;
    if (ms < x0) continue;
    const d = new Date(ms);
    out.push({ ms, label: step === 12 || d.getUTCMonth() === 0 ? String(d.getUTCFullYear()) : d.toLocaleDateString("en-US", { month: "short", timeZone: "UTC" }) });
  }
  return out;
}

/** The reading nearest `ms`; null when none is within `maxDays`. */
export function nearest(points: readonly Reading[], ms: number, maxDays = Infinity): Reading | null {
  let best: Reading | null = null, gap = maxDays * DAY;
  for (const p of points) { const g = Math.abs(dayMs(p[0]) - ms); if (g <= gap) { best = p; gap = g; } }
  return best;
}

export const since = (points: readonly Reading[], iso: string): Reading[] => points.filter((p) => p[0] >= iso);
