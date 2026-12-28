// skyFill.ts: a day of the archive that fades, filled from its second copy (2026-12-28).
//
// adsb.lol publishes most days twice, from two collectors. Of the 31 days checked,
// one (2026-12-18) falls away from 22:40 UTC to midnight in the first copy and is
// whole in the second. A short sample of the day says so before the long read
// starts: aircraft heard per ten minutes, against the day's own median. An ordinary
// night's low is 0.47 to 0.78 of it; that evening went down to 0.09.
//
// Only the thin stretch is taken from the second copy, and the file says which
// (SkyHeader.extra), so past-track reads the same two copies. Every position is
// still one that was broadcast. Pure. Imports carry .ts for the builder's workers.
import type { SkyAlt, SkyExtra, SourceTrace } from "./skyDay.ts";

export const SLOT_SEC = 600;
export const DAY_SLOTS = 144;
/** below this part of the day's median a ten-minute stretch has faded */
export const FADED = 0.35;
/** a fade comes on slowly, so this much either side is taken too: more of the second copy only adds positions */
export const EITHER_SIDE = 12;
/** the two collectors can hear one broadcast: closer than this is the same moment */
export const SAME_SEC = 2;

/** one aircraft's day -> its ten-minute stretches, counted once each */
export function countSlots(n: number[] | Uint32Array, times: Iterable<number>, t0: number): void {
  let last = -1;
  for (const t of times) {
    const s = Math.floor((t - t0) / SLOT_SEC);
    if (s !== last && s >= 0 && s < DAY_SLOTS) { n[s]++; last = s; }
  }
}
/** the stretches that faded, as seconds after 00:00 UTC; none on an ordinary day */
export function fadedWindows(n: ArrayLike<number>, side = EITHER_SIDE): Array<[number, number]> {
  const all = Array.from(n), mid = all.slice().sort((a, b) => a - b)[all.length >> 1];
  if (!(mid > 0)) return [];
  const out: Array<[number, number]> = [];
  all.forEach((v, k) => {
    if (v >= FADED * mid) return;
    const from = Math.max(0, k - side) * SLOT_SEC, to = Math.min(all.length, k + 1 + side) * SLOT_SEC, p = out[out.length - 1];
    if (p && from <= p[1]) p[1] = to; else out.push([from, to]);
  });
  return out;
}
export const inWindows = (sec: number, w: ReadonlyArray<readonly [number, number]>): boolean => w.some(([a, b]) => sec >= a && sec < b);

type Fix = SourceTrace["fixes"][number];
/** the first copy's day with the second copy's positions added inside the thin stretch */
export function mergeCopies(first: Fix[], second: Fix[], t0: number, win: SkyExtra["windows"]): Fix[] {
  const add = second.filter((f) => inWindows(f.t - t0, win));
  if (!add.length) return first;
  const out: Fix[] = [];
  let i = 0, j = 0;
  while (i < first.length || j < add.length) {
    if (j >= add.length || (i < first.length && first[i].t <= add[j].t)) { out.push(first[i++]); continue; }
    const f = add[j++], p = out[out.length - 1], q = first[i];
    if ((p && f.t - p.t < SAME_SEC) || (q && q.t - f.t < SAME_SEC)) continue;
    out.push(f.c || !p ? f : { ...f, c: p.c });
  }
  return out;
}
export function mergeTraces(a: SourceTrace | null, b: SourceTrace | null, t0: number, win: SkyExtra["windows"]): SourceTrace | null {
  if (!b) return a;
  if (!a) return { ...b, fixes: b.fixes.filter((f) => inWindows(f.t - t0, win)) };
  return { ...a, rg: a.rg || b.rg, ty: a.ty || b.ty, flags: a.flags | b.flags, fixes: mergeCopies(a.fixes, b.fixes, t0, win) };
}

/** the thin stretch of one aircraft, held small until the first copy's day comes by */
export interface HeldTrace { hex: string; rg: string; ty: string; flags: number; at: Int32Array; calls: Array<[number, string]> }
const alt = (a: SkyAlt): number => (a === "ground" ? -100_000 : a == null ? -100_001 : Math.round(a));
export function holdTrace(tr: SourceTrace, t0: number, win: SkyExtra["windows"]): HeldTrace | null {
  const f = tr.fixes.filter((x) => inWindows(x.t - t0, win));
  if (!f.length) return null;
  const at = new Int32Array(f.length * 4), calls: HeldTrace["calls"] = [];
  f.forEach((x, k) => {
    at.set([Math.round((x.t - t0) * 1000), Math.round(x.la * 1e6), Math.round(x.lo * 1e6), alt(x.alt)], k * 4);
    if (!calls.length || calls[calls.length - 1][1] !== x.c) calls.push([k, x.c]);
  });
  return { hex: tr.hex, rg: tr.rg, ty: tr.ty, flags: tr.flags, at, calls };
}
export function heldTrace(h: HeldTrace, t0: number): SourceTrace {
  const fixes: Fix[] = [];
  let c = "", n = 0;
  for (let k = 0; k * 4 < h.at.length; k++) {
    if (n < h.calls.length && h.calls[n][0] === k) c = h.calls[n++][1];
    const z = h.at[k * 4 + 3];
    fixes.push({ t: t0 + h.at[k * 4] / 1000, la: h.at[k * 4 + 1] / 1e6, lo: h.at[k * 4 + 2] / 1e6, alt: z === -100_000 ? "ground" : z === -100_001 ? null : z, c });
  }
  return { hex: h.hex, rg: h.rg, ty: h.ty, flags: h.flags, fixes };
}
