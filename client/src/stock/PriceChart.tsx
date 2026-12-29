// PriceChart: the price over time. It opens as one plain line with volume; comparisons, styles, indicators and
// marks are four words under it. Pointing at a day turns the page's own big price into that day's price. Drawn on a canvas (chart/paint.ts) from bars worked out in chart/series.ts.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react";
import { surfacePixelRatio } from "@/lib/deviceTier";
import { centroid, spread, wheelToLogDelta } from "@/render/zoomInput";
import { readTheme, type Theme } from "../bot/chart/draw";
import { money, type InsiderRow, type Site } from "./facts";
import ChartOptions from "./chart/ChartOptions";
import { layout, PANE, paint, type Ink, type Overlay } from "./chart/paint";
import {
  alignTo, clampView, clock, dayShort, firstValue, macd, panBy, pct, placeMarks, RANGE_KEYS, RANGE_WORDS, rangeFirst, rangeView, rsi, seesAll, setOf, sma, vwap, withToday, zoomBy,
  type Mark, type RangeKey, type Series, type Viewport,
} from "./chart/series";
import { useChoices, useCompare, useDates, useSet, useShutdowns, type LineKey } from "./chart/useChart";

/** What the chart is showing, for the line of numbers above it. `at` is set while a day is being read. */
export interface Reading { range: string; gain: number | null; at: { price: number; when: string; since: string; bar: { open: number; high: number; low: number; close: number } | null; volume: number | null } | null }
/** The S&P 500 is always the neutral line; other stocks keep the colour they were added with. */
const BENCH = 2;

const EMPTY: Series = { set: "day", bars: [], days: [] };
const LINE_WORDS: Record<LineKey, string> = { a20: "20-day", a50: "50-day", a200: "200-day", vwap: "VWAP" };
const HOLD_MS = 280, PHONE = 620;
/** the screen's height on a phone held sideways, else null */
const sideways = (): number | null => (matchMedia("(orientation: landscape) and (max-height: 500px)").matches ? window.innerHeight : null);

export default function PriceChart({ sym, insiders, sites, prevClose, nowMs, head }: { sym: string; insiders: readonly InsiderRow[]; sites: readonly Site[]; prevClose: number | null; nowMs: number; head: (r: Reading) => ReactNode }) {
  const [c, change] = useChoices();
  const [picked, setPicked] = useState<RangeKey | null>(null);
  const [moved, setMoved] = useState<{ key: string; vp: Viewport; sliding?: boolean } | null>(null);
  const [pin, setPin] = useState<number | null>(null);
  const [cross, setCross] = useState<number | null>(null), [onRail, setOnRail] = useState(false);
    const [w, setW] = useState(0), [screen, setScreen] = useState(sideways);
  const [theme, setTheme] = useState<Theme | null>(null), [hues, setHues] = useState<string[]>([]), [ink, setInk] = useState<Ink>({ up: "white", down: "white" });
  const box = useRef<HTMLDivElement>(null), wrap = useRef<HTMLDivElement>(null), legend = useRef<HTMLUListElement>(null), slots = useRef(new Map<string, number>()), canvas = useRef<HTMLCanvasElement>(null);

  // ── bars ──
  const day = useSet(sym, "day", true);
  const history = (day.data?.bars.length ?? 0) > 1;
  const range: RangeKey | null = picked ?? (day.isLoading ? null : history ? "1Y" : "1D");
  const set = range ? setOf(range) : "day";
  const min = useSet(sym, "min", !day.isLoading), hour = useSet(sym, "hour", set === "hour");
  const q = set === "day" ? day : set === "hour" ? hour : min;
  const s = useMemo<Series>(() => {
    const got = q.data;
    if (!got) return EMPTY;
    const m = min.data, d = m?.days[m.days.length - 1];
    if (got.set !== "day" || !m || !d) return got;
    const today = m.bars.filter((_, i) => m.days[i] === d);
    return withToday(got, { day: d, time: Date.parse(`${d}T05:00:00Z`) / 1000, open: today[0].open, close: today[today.length - 1].close, high: Math.max(...today.map((b) => b.high)), low: Math.min(...today.map((b) => b.low)), volume: 0 });
  }, [q.data, min.data]);
  const n = s.bars.length, first = range ? rangeFirst(range, s, nowMs) : null;
  const key = `${sym}|${range}`;
  const vp = first === null ? null : moved?.key === key ? clampView(moved.vp, n) : rangeView(first, n);
  const mine = moved?.key === key && !moved.sliding;

  // ── what is drawn with them ──
  const others = useCompare(c.compare, set), otherData = others.map((o) => o.data);
  for (const x of [...slots.current.keys()]) if (!c.compare.includes(x)) slots.current.delete(x);
  for (const x of c.compare) if (!slots.current.has(x)) slots.current.set(x, x === "SPY" ? BENCH : [0, 1, BENCH].find((k) => ![...slots.current.values()].includes(k)) ?? BENCH);
  const notFound = c.compare.filter((_, i) => others[i].isError || (others[i].isSuccess && !others[i].data?.bars.length));
  const comparing = c.compare.length > notFound.length;
  const compare = useMemo<Overlay[]>(() => c.compare.flatMap((x, i) => { const d = otherData[i]; return d?.bars.length && d.set === s.set ? [{ key: x, label: x === "SPY" ? "S&P 500" : x, color: hues[slots.current.get(x) ?? 0] ?? "white", values: alignTo(s, d) }] : []; }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [c.compare, s, hues, ...Array.from({ length: 3 }, (_, i) => otherData[i])]);
  const closes = useMemo(() => s.bars.map((b) => b.close), [s]);
  const lines = useMemo<Overlay[]>(() => (comparing ? [] : c.lines.flatMap((k) => {
    if ((k === "vwap") === (s.set === "day")) return [];
    // averages are greys told apart by their stroke, so the price keeps the only colour
    const dash = { a20: [1.5, 3.5], a50: undefined, a200: [7, 4], vwap: [4, 3] }[k];
    return [{ key: k, label: LINE_WORDS[k], color: hues[3] ?? "white", dash, values: k === "vwap" ? vwap(s) : sma(closes, k === "a20" ? 20 : k === "a50" ? 50 : 200) }];
  })), [c.lines, comparing, s, closes, hues]);
  const rsiV = useMemo(() => (c.rsi ? rsi(closes) : null), [c.rsi, closes]), macdV = useMemo(() => (c.macd ? macd(closes) : null), [c.macd, closes]);

  // ── marks ──
  const units = useMemo(() => sites.flatMap((x) => x.units.flatMap((u) => (u.nrc ? [u.nrc] : []))), [sites]);
  const dates = useDates(sym, history && (c.marks.includes("report") || c.marks.includes("dividend"))), shut = useShutdowns(units, history && c.marks.includes("plant"));
  const marks = useMemo(() => {
    const all: Mark[] = [];
    if (s.set === "min" && range === "1D") return [];
    if (c.marks.includes("plant")) for (const r of shut.data?.runs ?? []) all.push({ kind: "plant", day: r.from, end: r.to, text: `${r.unit} ${r.to === shut.data?.through ? `has made no power since ${dayWord(r.from, nowMs)}` : `made no power, ${r.from === r.to ? dayWord(r.from, nowMs) : `${dayWord(r.from, nowMs)} to ${dayWord(r.to, nowMs)}`}`}.`, source: "NRC daily reactor reports" });
    if (c.marks.includes("report")) for (const r of dates.data?.reports ?? []) all.push({ kind: "report", day: r.day, text: `Reported earnings, ${dayWord(r.day, nowMs)}.`, source: "SEC filing", url: r.url });
    if (c.marks.includes("dividend")) for (const r of dates.data?.dividends ?? []) all.push({ kind: "dividend", day: r.day, text: `${money(r.amount)} dividend a share for holders before ${dayWord(r.day, nowMs)}.`, source: "Alpaca" });
    if (c.marks.includes("insider")) for (const r of insiders) if (r.kind === "open_market_buy" || r.kind === "open_market_sale") all.push({
      kind: "insider", buy: r.kind === "open_market_buy", day: r.day, source: "SEC filing", url: r.url ?? undefined,
      text: `${r.name} ${r.kind === "open_market_buy" ? "bought" : "sold"} ${r.shares ? `${Math.round(r.shares).toLocaleString("en-US")} shares` : "shares"}${r.price ? ` at ${money(r.price)}` : ""}, ${dayWord(r.day, nowMs)}.`,
    });
    return placeMarks(all, s);
  }, [c.marks, s, range, shut.data, dates.data, insiders, nowMs]);

  // ── size and colours ──
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const css = getComputedStyle(el), t = readTheme(el);
    setTheme({ ...t, surface: css.getPropertyValue("--bg-primary").trim() || t.surface, font: css.fontFamily, textFaint: css.getPropertyValue("--sp-quiet").trim() || t.textFaint, grid: css.getPropertyValue("--sp-line").trim() || t.grid, gridStrong: css.getPropertyValue("--sp-line2").trim() || t.gridStrong });
    setHues([1, 2, 3, 4].map((i) => css.getPropertyValue(`--sp-c${i}`).trim()));
    setInk({ up: css.getPropertyValue("--sp-up").trim(), down: css.getPropertyValue("--sp-down").trim() });
    const ro = new ResizeObserver(() => { setW(el.clientWidth); setScreen(sideways()); });
    ro.observe(el); setW(el.clientWidth);
    return () => ro.disconnect();
  }, []);
  const panes = (rsiV ? PANE : 0) + (macdV ? PANE : 0);
  // on a phone held sideways the whole chart fits the screen
  const phone = w < PHONE, h = (screen !== null ? Math.max(200, screen - 76 - panes) : phone ? 296 : 430) + panes;
  const L = layout({ w, h, rsi: rsiV, macd: macdV, marks });
  const at = cross !== null && cross < n ? cross : null;
  const refPrice = range === "1D" && !mine && prevClose && prevClose > 0 ? prevClose : null;
  useEffect(() => {
    const el = canvas.current, ctx = el?.getContext("2d");
    if (!el || !ctx || !theme || !vp || !w) return;
    const dpr = surfacePixelRatio(), pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (el.width !== pw || el.height !== ph) { el.width = pw; el.height = ph; }
    const draw = () => { ctx.setTransform(dpr, 0, 0, dpr, 0, 0); paint(ctx, { s, vp, w, h, theme, style: c.style, volume: c.volume, lines, compare, rsi: rsiV, macd: macdV, marks, ref: refPrice, cross: at, phone, ink }); };
    draw();
  });
  // the page's font may arrive after the first drawing
  const [, again] = useState(0);
  useEffect(() => { let live = true; void document.fonts?.ready.then(() => live && again(1)); return () => { live = false; }; }, []);

  // ── moving about ──
  const now = useRef({ vp, n, key, plotW: L.plotW, railY: L.railY, rsiY: L.rsiY, marks, cross: at });
  now.current = { vp, n, key, plotW: L.plotW, railY: L.railY, rsiY: L.rsiY, marks, cross: at };
  const next = useRef<{ vp?: Viewport; cross?: number | null; rail?: boolean; raf: number }>({ raf: 0 });
  const ask = useCallback((want: { vp?: Viewport; cross?: number | null; rail?: boolean }) => {
    Object.assign(next.current, want);
    if (next.current.raf) return;
    next.current.raf = requestAnimationFrame(() => {
      const p = next.current; next.current = { raf: 0 };
      if (p.vp) { const go = p.vp; setMoved({ key: now.current.key, vp: go }); }
      if (p.cross !== undefined) { setCross(p.cross); setOnRail(!!p.rail); }
    });
  }, []);
  useEffect(() => () => cancelAnimationFrame(next.current.raf), []);
  const glide = useRef(0), goal = useRef<{ key: string; vp: Viewport } | null>(null);
  /** Buttons and keys move the view smoothly; a finger or a wheel moves it directly. */
  const glideTo = useCallback((to: Viewport, then?: () => void) => {
    cancelAnimationFrame(glide.current);
    const from = now.current.vp;
    goal.current = { key: now.current.key, vp: to };
    if (!from || matchMedia("(prefers-reduced-motion: reduce)").matches) { if (then) then(); else ask({ vp: to }); return; }
    const t0 = performance.now();
    const step = (t: number) => {
      const k = Math.min(1, Math.max(0, (t - t0) / (then ? 320 : 180))), e = 1 - (1 - k) ** 3;
      setMoved({ key: now.current.key, sliding: !!then, vp: { from: from.from + (to.from - from.from) * e, to: from.to + (to.to - from.to) * e } });
      if (k < 1) glide.current = requestAnimationFrame(step); else { goal.current = null; then?.(); }
    };
    glide.current = requestAnimationFrame(step);
  }, [ask]);
  useEffect(() => () => cancelAnimationFrame(glide.current), []);
  /** where the view is heading, so quick presses add up */
  const heading = () => (goal.current?.key === now.current.key ? goal.current.vp : now.current.vp);
  const stop = () => { cancelAnimationFrame(glide.current); goal.current = null; };
  const zoom = (factor: number) => { const g = now.current, v = heading(); if (v) glideTo(zoomBy(v, factor, g.cross ?? (v.to >= g.n ? g.n : (v.from + v.to) / 2), g.n)); };

  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const G = () => now.current;
    const iAt = (x: number) => { const g = G(); return g.vp ? g.vp.from + (x / g.plotW) * (g.vp.to - g.vp.from) : 0; };
    /** the bar under a point, or the mark when the point is on the rail near one */
    const barAt = (x: number, y: number): number | null => {
      const g = G();
      if (!g.vp || !g.n) return null;
      const i = Math.max(0, Math.min(g.n - 1, Math.floor(iAt(x))));
      if (rail(y)) {
        const reach = (16 / g.plotW) * (g.vp.to - g.vp.from), m = g.marks.filter((k) => k.kind !== "insider" && i >= k.i - reach && i <= k.iEnd + reach).sort((a, b) => Math.abs(a.i - i) - Math.abs(b.i - i))[0];
        if (m) return Math.max(m.i, Math.min(m.iEnd, i));
      }
      return i;
    };
    const rail = (y: number) => { const g = G(); return y >= g.railY - 6 && y < g.rsiY + 4; };
    const down = new Map<number, { x: number; y: number }>();
    let drag: { x: number; y: number; vp: Viewport; mode: "wait" | "pan" | "read" } | null = null, pinch: { d: number; cx: number; vp: Viewport } | null = null, hold = 0;
    const P = (e: PointerEvent) => { const r = el.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
    const onDown = (e: PointerEvent) => {
      const g = G();
      if (!g.vp || (e.pointerType === "mouse" && e.button !== 0)) return;
      cancelAnimationFrame(glide.current); goal.current = null; clearTimeout(hold);
      try { el.setPointerCapture(e.pointerId); } catch { return; } // the pointer has already left
      const p = P(e); down.set(e.pointerId, p);
      if (down.size === 2) { const [a, b] = [...down.values()]; pinch = { d: Math.max(20, spread(a, b)), cx: centroid(a, b).x, vp: g.vp }; drag = null; ask({ cross: null }); return; }
      if (down.size > 2) return;
      const touch = e.pointerType !== "mouse";
      drag = { ...p, vp: g.vp, mode: touch && seesAll(g.vp, g.n) ? "read" : "wait" };
      if (touch) hold = window.setTimeout(() => { if (drag?.mode === "wait") { drag.mode = "read"; ask({ cross: barAt(p.x, p.y), rail: rail(p.y) }); } }, HOLD_MS);
    };
    const onMove = (e: PointerEvent) => {
      const p = P(e), g = G();
      if (!g.vp) return;
      if (down.has(e.pointerId)) down.set(e.pointerId, p);
      if (pinch && down.size >= 2) {
        const [a, b] = [...down.values()], mid = centroid(a, b).x, span = pinch.vp.to - pinch.vp.from, anchor = pinch.vp.from + (pinch.cx / g.plotW) * span;
        const z = zoomBy(pinch.vp, pinch.d / Math.max(20, spread(a, b)), anchor, g.n);
        ask({ vp: panBy(z, (-(mid - pinch.cx) / g.plotW) * (z.to - z.from), g.n) });
        return;
      }
      if (drag) {
        if (drag.mode === "wait" && Math.abs(p.x - drag.x) > 5) { drag.mode = "pan"; clearTimeout(hold); }
        if (drag.mode === "pan") { ask({ vp: panBy(drag.vp, (-(p.x - drag.x) / g.plotW) * (drag.vp.to - drag.vp.from), g.n), cross: null }); return; }
        if (drag.mode === "read") ask({ cross: barAt(p.x, p.y), rail: rail(p.y) });
        return;
      }
      if (e.pointerType === "mouse") ask({ cross: p.x <= g.plotW ? barAt(p.x, p.y) : null, rail: rail(p.y) });
    };
    const onUp = (e: PointerEvent) => {
      clearTimeout(hold); down.delete(e.pointerId);
      // a tap reads the price there and leaves it showing; a second tap on the same bar puts it away
      if (e.type === "pointerup" && drag && drag.mode !== "pan" && e.pointerType !== "mouse" && Math.abs(P(e).x - drag.x) <= 5) { const i = barAt(drag.x, drag.y); ask({ cross: i === G().cross ? null : i, rail: rail(drag.y) }); }
      if (e.type === "pointerup" && drag?.mode === "wait" && e.pointerType === "mouse") { // a click on a mark keeps its words up, so its link can be reached
        const g = G(), i = barAt(drag.x, drag.y), px = g.vp ? g.plotW / (g.vp.to - g.vp.from) : 1;
        setPin(i !== null && g.marks.some((m) => (m.kind === "plant" ? i >= m.i && i <= m.iEnd : Math.abs(m.i - i) * px <= 7)) ? i : null);
      }
      if (down.size < 2) pinch = null;
      drag = null;
    };
    const onLeave = (e: PointerEvent) => { if (e.pointerType === "mouse" && !drag) ask({ cross: null }); };
    const onWheel = (e: WheelEvent) => {
      const g = G();
      if (!g.vp) return;
      if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) { if (seesAll(g.vp, g.n)) return; e.preventDefault(); ask({ vp: panBy(next.current.vp ?? g.vp, (e.deltaX / g.plotW) * (g.vp.to - g.vp.from), g.n) }); return; }
      // the page keeps scrolling under the wheel until the chart has been clicked; a trackpad pinch always zooms
      if (!e.ctrlKey && document.activeElement !== el) return;
      e.preventDefault();
      const r = el.getBoundingClientRect();
      ask({ vp: zoomBy(next.current.vp ?? g.vp, Math.exp(wheelToLogDelta(e.deltaY, e.deltaMode, r.height) * (e.ctrlKey ? 4 : 1)), iAt(e.clientX - r.left), g.n) });
    };
    el.addEventListener("pointerdown", onDown); el.addEventListener("pointermove", onMove); el.addEventListener("pointerup", onUp); el.addEventListener("pointercancel", onUp); el.addEventListener("pointerleave", onLeave);
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => { clearTimeout(hold); el.removeEventListener("pointerdown", onDown); el.removeEventListener("pointermove", onMove); el.removeEventListener("pointerup", onUp); el.removeEventListener("pointercancel", onUp); el.removeEventListener("pointerleave", onLeave); el.removeEventListener("wheel", onWheel); };
  }, [ask]);
  const onKey = (e: React.KeyboardEvent) => {
    const g = now.current;
    if (!g.vp) return;
    const step = e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0;
    if (step && e.shiftKey) { const v = heading() ?? g.vp; glideTo(panBy(v, step * (v.to - v.from) * 0.25, g.n)); }
    else if (step) { const i = Math.max(0, Math.min(g.n - 1, (g.cross ?? g.n) + step)); setCross(i); setOnRail(true); if (i < g.vp.from || i >= g.vp.to) setMoved({ key: g.key, vp: panBy(g.vp, i < g.vp.from ? i - g.vp.from : i + 1 - g.vp.to, g.n) }); }
    else if (e.key === "+" || e.key === "=") zoom(0.6); else if (e.key === "-") zoom(1.6); else if (e.key === "Escape") { setCross(null); setPin(null); } else return;
    e.preventDefault();
  };

  /** A new range over the same bars slides there; new bars fade in. */
  const pick = (r: RangeKey) => {
    const was = now.current.vp, to = rangeFirst(r, s, nowMs), next = `${sym}|${r}`;
    stop(); setPicked(r); setCross(null); setPin(null);
    if (!was || to === null || matchMedia("(prefers-reduced-motion: reduce)").matches) return setMoved(null);
    setMoved({ key: next, vp: was, sliding: true }); now.current = { ...now.current, key: next };
    glideTo(rangeView(to, n), () => setMoved(null));
  };
  useEffect(() => { if (n && !matchMedia("(prefers-reduced-motion: reduce)").matches) canvas.current?.animate?.([{ opacity: 0.15 }, { opacity: 1 }], { duration: 220, easing: "ease-out" }); }, [sym, s.set, n > 0]);

  // ── words ──
  // while the line slides to a range, the words already give that range's figures
  const told = moved?.key === key && moved.sliding && goal.current?.key === key ? goal.current.vp : vp;
  const lo = told ? Math.max(0, Math.floor(told.from)) : 0, hi = told ? Math.min(n - 1, Math.ceil(told.to) - 1) : 0;
  const end = at ?? hi, bar = s.bars[end];
  const from = refPrice && !comparing ? refPrice : closes[lo];
  const gain = bar && from ? (bar.close / from - 1) * 100 : null;
  const when = (i: number) => (s.set === "day" ? dayWord(s.days[i], nowMs) : range === "1D" ? clock(s.bars[i].time) : `${dayShort(s.days[i])}, ${clock(s.bars[i].time)}`);
  const px = vp ? L.plotW / (vp.to - vp.from) : 1, spot = pin !== null && pin < n ? pin : at;
  const here = spot === null || !vp ? [] : marks.filter((m) => (m.kind === "plant" ? (onRail || pin !== null) && spot >= m.i && spot <= m.iEnd : Math.abs(m.i - spot) * px <= (onRail || pin !== null ? 7 : 3))).slice(0, 3);
  const msg = !range || q.isLoading ? "Reading the prices." : q.isError ? "The prices didn\u2019t load. They will be asked for again." : range === "1D" ? "No trades yet today." : `No prices for ${RANGE_WORDS[range]} yet.`;
  const ohlc = c.style === "candles" || c.style === "bars";
  const reading: Reading = {
    range: !vp || !range ? "" : mine ? `${when(lo)} to ${when(hi)}` : range === "1D" ? "" : RANGE_WORDS[range], gain: vp ? gain : null,
    at: at === null || !bar ? null : { price: bar.close, when: when(at), since: refPrice && !comparing ? "from yesterday\u2019s close" : `from ${when(lo)}`, volume: c.volume && bar.volume > 0 && !(phone && ohlc) ? bar.volume : null, bar: ohlc ? bar : null },
  };
  useHold(legend, JSON.stringify([key, w, c]));
  const tipX = here.length && vp && spot !== null ? Math.max(130, Math.min(w - 130, L.plotW * ((spot + 0.5 - vp.from) / (vp.to - vp.from)))) : 0;
  const tipAbove = here.every((m) => m.kind === "insider") ? null : h - L.railY + 8;

  return (
    <div className="sp-chartwrap" ref={wrap} data-ohlc={ohlc || undefined}>
      {head(reading)}
      {(compare.length > 0 || lines.length > 0) && vp && bar && (
        <ul className="sp-legend" ref={legend}>
          {comparing && <li><i style={{ color: "var(--accent)" }} />{sym}<b>{gain !== null && pct(gain)}</b></li>}
          {compare.map((o) => { const a = firstValue(o.values, lo), v = o.values[end]; return <li key={o.key}><i style={{ color: o.color }} />{o.label}<b>{a && v ? pct((v / a - 1) * 100) : "no price"}</b></li>; })}
          {lines.map((o) => <li key={o.key}><i data-dash={o.key} style={{ color: o.color }} />{o.label}<b>{o.values[end] === null ? "needs more days" : money(o.values[end]!)}</b></li>)}
        </ul>
      )}
      <div className="sp-chart" ref={box} style={{ height: h }}>
        <canvas ref={canvas} style={{ width: w, height: h, visibility: vp ? undefined : "hidden" }} tabIndex={vp ? 0 : -1} role="img" onKeyDown={onKey} onBlur={(e) => { if (wrap.current?.contains(e.relatedTarget)) return; setCross(null); setPin(null); }}
          aria-label={vp && bar && range ? `${sym} price, ${RANGE_WORDS[range]}: from ${money(closes[lo])} to ${money(closes[hi])}. Arrow keys read each ${set === "day" ? "day" : "bar"}.` : `${sym} price`} />
        {!vp && <p className="sp-chartmsg" role="status">{msg}</p>}
        {rsiV && vp && <span className="sp-panev" style={{ top: L.rsiY }}>{rsiV[end] === null ? "needs 15 bars" : rsiV[end]!.toFixed(0)}</span>}
        {macdV && vp && <span className="sp-panev" style={{ top: L.macdY, left: 46 }}>{macdV.line[end] === null ? "needs 26 bars" : signed(macdV.line[end]!)}</span>}
        {here.length > 0 && (
          <div className="sp-tip" style={{ left: tipX, ...(tipAbove === null ? { bottom: h - L.priceH + 4 } : { bottom: tipAbove }) }} data-pinned={pin !== null || undefined} aria-live="polite">
            {here.map((m, i) => <p key={i}>{m.url ? <a href={m.url} target="_blank" rel="noopener noreferrer">{m.text}</a> : m.text}<small>{m.source}</small></p>)}
          </div>
        )}
        {vp && mine && (
          <div className="sp-zoom" role="group" aria-label="Zoom">
            <button type="button" onClick={() => { const f0 = rangeFirst(range!, s, nowMs); if (f0 !== null) glideTo(rangeView(f0, n), () => setMoved(null)); }}>Back to {range}</button>
            <button type="button" aria-label="Zoom out" disabled={seesAll(vp, n)} onClick={() => zoom(1.7)}>&minus;</button>
            <button type="button" aria-label="Zoom in" onClick={() => zoom(0.6)}>+</button>
          </div>
        )}
      </div>
      <div className="sp-bar">
        <div className="sp-ranges" role="group" aria-label="Time range">
          {RANGE_KEYS.map((r) => <button key={r} type="button" aria-pressed={range === r} disabled={r !== "1D" && !history} onClick={() => pick(r)}>{r}</button>)}
        </div>
        <ChartOptions sym={sym} c={c} change={change} daily={set === "day"} history={history} reactors={units.length > 0} notFound={notFound}
          onOpen={() => { if (phone || screen !== null) box.current?.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }); }} />
      </div>
      {vp && <p className="sp-from">{key2(marks)}<span>{history ? `Prices from Alpaca since ${dayWord(day.data!.days[0], nowMs, true)}, adjusted for splits.` : "Today\u2019s trades on the IEX exchange, from Alpaca. The longer ranges are coming with the next update."}{set !== "day" && history ? " This range counts trades on the IEX exchange only." : ""}{shut.data?.from && marks.some((m) => m.kind === "plant") ? ` Reactor reports since ${dayWord(shut.data.from, nowMs, true)}.` : ""}</span></p>}
    </div>
  );
}

/** Keeps the tallest height a line has needed, so the chart under it never moves while a day is read. */
function useHold(ref: RefObject<HTMLElement | null>, shape: string) {
  const held = useRef({ shape: "", h: 0 });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (held.current.shape !== shape) { held.current = { shape, h: 0 }; el.style.minHeight = ""; }
    if (el.offsetHeight > held.current.h) { held.current.h = el.offsetHeight; el.style.minHeight = `${el.offsetHeight}px`; }
  });
}
function key2(marks: ReadonlyArray<{ kind: string; buy?: boolean }>) {
  const has = (k: string) => marks.some((m) => m.kind === k);
  return <>
    {marks.some((m) => m.buy) && <span><i className="sp-key buy" />Insider bought</span>}{marks.some((m) => m.kind === "insider" && !m.buy) && <span><i className="sp-key" />Insider sold</span>}
    {has("report") && <span>E Earnings</span>}{has("dividend") && <span>D Dividend</span>}{has("plant") && <span><i className="sp-key plant" />Reactor shut down</span>}
  </>;
}
const dayWord = (d: string, nowMs: number, year = false) => `${dayShort(d)}${year || d.slice(0, 4) !== new Date(nowMs).toISOString().slice(0, 4) ? `, ${d.slice(0, 4)}` : ""}`;
const signed = (v: number) => `${v < 0 ? "\u2212" : "+"}${Math.abs(v).toFixed(2)}`;
