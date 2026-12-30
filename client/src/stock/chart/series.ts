// series: the stock chart's data and arithmetic. No canvas, no React, no requests (series.test.ts).
//
// Three sets of bars serve nine ranges, so changing the range or dragging into the past rarely asks for more:
// five-minute bars for 1D and 5D, hourly bars for 1M, daily bars for the rest.
// The indicators use the settings every charting service starts with. They describe past prices; nothing in
// research/ has shown that any of them says what a price does next, and no text here says so.
import { etParts, type Bar, type Viewport } from "../../bot/chart/scales";
export type { Bar, Viewport };

export type RangeKey = "1D" | "5D" | "1M" | "3M" | "6M" | "YTD" | "1Y" | "5Y" | "All";
export type SetKey = "min" | "hour" | "day";
export const RANGE_KEYS: readonly RangeKey[] = ["1D", "5D", "1M", "3M", "6M", "YTD", "1Y", "5Y", "All"];
export const RANGE_WORDS: Record<RangeKey, string> = {
  "1D": "today", "5D": "past 5 trading days", "1M": "past month", "3M": "past 3 months", "6M": "past 6 months", YTD: "this year", "1Y": "past year", "5Y": "past 5 years", All: "all we have",
};
const DAY = 86_400_000;
/** `back` = calendar days asked for; the daily set asks from a fixed day, before our price source begins. */
export const SETS: Record<SetKey, { tf: string; limit: number; back: number | null; minutes: number }> = {
  min: { tf: "5Min", limit: 2000, back: 10, minutes: 5 },
  hour: { tf: "1Hour", limit: 2000, back: 45, minutes: 60 },
  day: { tf: "1Day", limit: 10000, back: null, minutes: 1440 },
};
export const DAILY_FROM = "2016-01-01";
export const setOf = (r: RangeKey): SetKey => (r === "1D" || r === "5D" ? "min" : r === "1M" ? "hour" : "day");
export function askFrom(set: SetKey, nowMs: number): string {
  const back = SETS[set].back;
  return back === null ? DAILY_FROM : new Date(nowMs - back * DAY).toISOString().slice(0, 10);
}

/** The New York day of a bar. A daily bar is stamped at midnight in New York, so its day needs no time-zone work. */
export const dayOf = (b: Bar, set: SetKey): string => (set === "day" ? new Date(b.time * 1000).toISOString().slice(0, 10) : etParts(b.time).date);

export interface Series { set: SetKey; bars: Bar[]; days: string[] }
/** Clean, in order, regular trading hours only, each bar with its day. */
export function toSeries(raw: ReadonlyArray<Partial<Bar>>, set: SetKey): Series {
  const bars = raw.map((b) => ({ time: Number(b.time), open: Number(b.open), high: Number(b.high), low: Number(b.low), close: Number(b.close), volume: Number(b.volume ?? 0) }))
    .filter((b) => [b.time, b.open, b.high, b.low, b.close].every(Number.isFinite)).sort((a, b) => a.time - b.time);
  if (set === "day") return { set, bars, days: bars.map((b) => dayOf(b, set)) };
  const out: Series = { set, bars: [], days: [] };
  for (const b of bars) {
    const p = etParts(b.time);
    if (p.minuteOfDay < (set === "hour" ? 540 : 570) || p.minuteOfDay >= 960) continue;
    out.bars.push(b); out.days.push(p.date);
  }
  return out;
}
/** Today's bar from the live price, when the daily bars end before today. */
export function withToday(s: Series, today: (Bar & { day: string }) | null): Series {
  const last = s.days[s.days.length - 1];
  if (s.set !== "day" || !today || !last || today.day <= last) return s;
  const { day, ...bar } = today;
  return { set: s.set, bars: [...s.bars, bar], days: [...s.days, day] };
}

/** First bar of a range, or null when the bars don't reach across it. */
export function rangeFirst(r: RangeKey, s: Series, nowMs: number): number | null {
  const n = s.bars.length;
  if (setOf(r) !== s.set || n < 2) return null;
  const uniq = [...new Set(s.days)];
  if (r === "1D") return s.days.indexOf(uniq[uniq.length - 1]);
  if (uniq.length < 2) return null;
  if (r === "5D") return s.days.indexOf(uniq[Math.max(0, uniq.length - 5)]);
  if (r === "All") return 0;
  const start = r === "YTD" ? `${new Date(nowMs).getUTCFullYear()}-01-01` : monthsBack(nowMs, r === "1M" ? 1 : r === "3M" ? 3 : r === "6M" ? 6 : r === "1Y" ? 12 : 60);
  const i = s.days.findIndex((d) => d >= start);
  // a range starts from the close before it, so "this year" is measured from last year's last price
  return i < 0 ? null : Math.max(0, Math.min(i - 1, n - 2));
}
function monthsBack(nowMs: number, m: number): string {
  const d = new Date(nowMs), day = d.getUTCDate();
  d.setUTCDate(1); d.setUTCMonth(d.getUTCMonth() - m);
  d.setUTCDate(Math.min(day, new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 0)).getUTCDate()));
  return d.toISOString().slice(0, 10);
}
export function rangeView(first: number, n: number): Viewport { const span = n - first; return { from: first, to: n + Math.max(0.4, span * 0.015) }; }

const MIN_SPAN = 8;
/** Never past the ends, never closer than eight bars. */
export function clampView(vp: Viewport, n: number): Viewport {
  const full = rangeView(0, Math.max(n, 1)), max = full.to - full.from;
  const span = Math.min(max, Math.max(Math.min(MIN_SPAN, max), vp.to - vp.from));
  const from = Math.max(0, Math.min(full.to - span, vp.from));
  return { from, to: from + span };
}
export const panBy = (vp: Viewport, bars: number, n: number): Viewport => clampView({ from: vp.from + bars, to: vp.to + bars }, n);
/** factor above 1 zooms out; the bar at `at` stays where it is. */
export function zoomBy(vp: Viewport, factor: number, at: number, n: number): Viewport {
  const full = rangeView(0, Math.max(n, 1)).to, old = vp.to - vp.from, span = Math.min(full, Math.max(Math.min(MIN_SPAN, full), old * factor)), part = (at - vp.from) / old;
  return clampView({ from: at - part * span, to: at + (1 - part) * span }, n);
}
/** All of the bars are in view, so there is nowhere to drag to. */
export const seesAll = (vp: Viewport, n: number): boolean => vp.to - vp.from >= rangeView(0, Math.max(n, 1)).to - 0.01;

// ── indicators ──────────────────────────────────────────────────────────────
type Line = Array<number | null>;
export function sma(v: readonly number[], n: number): Line {
  const out: Line = new Array(v.length).fill(null);
  let sum = 0;
  for (let i = 0; i < v.length; i++) { sum += v[i]; if (i >= n) sum -= v[i - n]; if (i >= n - 1) out[i] = sum / n; }
  return out;
}
function ema(v: Line, n: number): Line {
  const out: Line = new Array(v.length).fill(null);
  const k = 2 / (n + 1);
  let prev: number | null = null, sum = 0, seen = 0;
  v.forEach((x, i) => {
    if (x === null) return;
    if (prev === null) { sum += x; if (++seen === n) { prev = sum / n; out[i] = prev; } } else { prev = x * k + prev * (1 - k); out[i] = prev; }
  });
  return out;
}
/** Wilder's relative strength index, 14 bars. */
export function rsi(v: readonly number[], n = 14): Line {
  const out: Line = new Array(v.length).fill(null);
  let g = 0, l = 0;
  for (let i = 1; i < v.length; i++) {
    const d = v[i] - v[i - 1], up = Math.max(d, 0), dn = Math.max(-d, 0);
    if (i <= n) { g += up / n; l += dn / n; } else { g = (g * (n - 1) + up) / n; l = (l * (n - 1) + dn) / n; }
    if (i >= n) out[i] = g + l === 0 ? 50 : (100 * g) / (g + l);
  }
  return out;
}
export interface Macd { line: Line; signal: Line; hist: Line }
export function macd(v: readonly number[], fast = 12, slow = 26, sig = 9): Macd {
  const f = ema([...v], fast), s = ema([...v], slow);
  const line = f.map((x, i) => (x === null || s[i] === null ? null : x - s[i]!));
  const signal = ema(line, sig);
  return { line, signal, hist: line.map((x, i) => (x === null || signal[i] === null ? null : x - signal[i]!)) };
}
/** Volume-weighted average price, starting again each trading day. */
export function vwap(s: Series): Line {
  let day = "", pv = 0, vol = 0;
  return s.bars.map((b, i) => {
    if (s.days[i] !== day) { day = s.days[i]; pv = 0; vol = 0; }
    pv += ((b.high + b.low + b.close) / 3) * b.volume; vol += b.volume;
    return vol > 0 ? pv / vol : null;
  });
}

// ── comparing ───────────────────────────────────────────────────────────────
/** Another stock's closes laid over these bars: the last one at or before each bar; null before it began. */
export function alignTo(base: Series, other: Series): Line {
  let j = -1;
  return base.bars.map((b, i) => {
    while (j + 1 < other.bars.length && (base.set === "day" ? other.days[j + 1] <= base.days[i] : other.bars[j + 1].time <= b.time)) j++;
    return j < 0 ? null : other.bars[j].close;
  });
}
export const firstValue = (v: ReadonlyArray<number | null>, from: number): number | null => { for (let i = Math.max(0, from); i < v.length; i++) if (v[i] !== null) return v[i]; return null; };

// ── bars too thin to draw ───────────────────────────────────────────────────
/** Groups of `k` bars as one, so a candle is never thinner than a few pixels. `i` is the group's middle. */
export function group(bars: readonly Bar[], first: number, last: number, k: number): Array<Bar & { i: number; k: number }> {
  const out: Array<Bar & { i: number; k: number }> = [];
  for (let a = Math.floor(first / k) * k; a <= last; a += k) {
    const g = bars.slice(a, a + k);
    if (!g.length) break;
    out.push({ i: a + g.length / 2, k: g.length, time: g[0].time, open: g[0].open, close: g[g.length - 1].close, high: Math.max(...g.map((b) => b.high)), low: Math.min(...g.map((b) => b.low)), volume: g.reduce((s, b) => s + b.volume, 0) });
  }
  return out;
}

// ── the time axis ───────────────────────────────────────────────────────────
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export const dayShort = (d: string) => `${MON[Number(d.slice(5, 7)) - 1]} ${Number(d.slice(8, 10))}`;
export const clock = (timeS: number) => { const p = etParts(timeS), h = Math.floor(p.minuteOfDay / 60), m = p.minuteOfDay % 60; return `${h % 12 || 12}${m ? `:${String(m).padStart(2, "0")}` : ""} ${h < 12 ? "AM" : "PM"}`; };
export interface Tick { i: number; label: string }
/** Labels at the start of a year, quarter, month, week, day or hour: the finest step that leaves them room. */
export function ticks(s: Series, vp: Viewport, w: number, minPx = 62): Tick[] {
  const n = s.bars.length, first = Math.max(0, Math.floor(vp.from)), last = Math.min(n - 1, Math.ceil(vp.to) - 1);
  if (last <= first || w <= 0) return [];
  const px = w / (vp.to - vp.from), oneDay = s.days[first] === s.days[last];
  const keys: Array<{ key: (i: number) => string; label: (i: number) => string }> = [];
  const month = (i: number) => { const m = Number(s.days[i].slice(5, 7)); return m === 1 ? s.days[i].slice(0, 4) : MON[m - 1]; };
  if (s.set !== "day" && (oneDay || s.set === "min")) for (const step of [30, 60, 120]) keys.push({ key: (i) => `${s.days[i]}${Math.floor(etParts(s.bars[i].time).minuteOfDay / step)}`, label: (i) => (i && s.days[i] !== s.days[i - 1] && !oneDay ? dayShort(s.days[i]) : clock(s.bars[i].time)) });
  if (!oneDay) {
    keys.push({ key: (i) => s.days[i], label: (i) => dayShort(s.days[i]) });
    const week = (i: number) => String(Math.floor((Date.parse(`${s.days[i]}T00:00:00Z`) / DAY + 3) / 7));
    keys.push({ key: week, label: (i) => dayShort(s.days[i]) });
    for (const m of [1, 3, 6]) keys.push({ key: (i) => `${s.days[i].slice(0, 4)}-${Math.floor((Number(s.days[i].slice(5, 7)) - 1) / m)}`, label: month });
    for (const y of [1, 2, 5]) keys.push({ key: (i) => String(Math.floor(Number(s.days[i].slice(0, 4)) / y)), label: (i) => s.days[i].slice(0, 4) });
  }
  let best: Tick[] = [];
  for (const { key, label } of keys) {
    const at: Tick[] = [];
    let prev = key(first);
    for (let i = first + 1; i <= last; i++) { const k = key(i); if (k !== prev) { at.push({ i, label: label(i) }); prev = k; } }
    if (!at.length) continue;
    best = at;
    if (at.length === 1 || ((at[at.length - 1].i - at[0].i) / (at.length - 1)) * px >= minPx) break;
  }
  // a short first step can still crowd: keep each label its room
  let x = -Infinity;
  return best.filter((t) => { const tx = t.i * px; if (tx - x < minPx * 0.8) return false; x = tx; return true; });
}

// ── marks ───────────────────────────────────────────────────────────────────
export type MarkKind = "report" | "dividend" | "insider" | "plant";
export const MARK_KINDS: readonly MarkKind[] = ["report", "dividend", "insider", "plant"];
export interface Mark { kind: MarkKind; day: string; end?: string; text: string; source: string; url?: string; buy?: boolean }
export interface PlacedMark extends Mark { i: number; iEnd: number }
/** Where each mark falls on these bars: its own day, or the next one that traded. Days before the first bar have no place. */
export function placeMarks(marks: readonly Mark[], s: Series): PlacedMark[] {
  const at = (day: string): number => { let lo = 0, hi = s.days.length; while (lo < hi) { const m = (lo + hi) >> 1; if (s.days[m] < day) lo = m + 1; else hi = m; } return lo; };
  const n = s.days.length, out: PlacedMark[] = [];
  if (!n) return out;
  for (const m of marks) {
    const last = m.end ?? m.day;
    if (last < s.days[0] || m.day > s.days[n - 1]) continue;
    out.push({ ...m, i: Math.min(n - 1, at(m.day)), iEnd: Math.min(n - 1, at(last)) });
  }
  return out;
}
export const pct = (v: number): string => `${v > 0 ? "+" : v < 0 ? "\u2212" : ""}${Math.abs(v).toFixed(Math.abs(v) >= 100 ? 0 : 2)}%`;
