// PriceChart: the price over time. It opens as one plain line; styles, comparisons, indicators and marks
// are behind one button. Drawn on a canvas (chart/paint.ts) from bars worked out in chart/series.ts.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type RefObject } from "react";
import { surfacePixelRatio } from "@/lib/deviceTier";
import { centroid, spread, wheelToLogDelta } from "@/render/zoomInput";
import { readTheme, type Theme } from "../bot/chart/draw";
import { money, type InsiderRow, type Site } from "./facts";
import ChartOptions from "./chart/ChartOptions";
import { layout, paint, type Overlay } from "./chart/paint";
import {
  alignTo, clampView, clock, dayShort, firstValue, macd, panBy, pct, placeMarks, RANGE_KEYS, RANGE_WORDS, rangeFirst, rangeView, rsi, seesAll, setOf, sma, vwap, withToday, zoomBy,
  type Mark, type RangeKey, type Series, type Viewport,
} from "./chart/series";
import { useChoices, useCompare, useDates, useSet, useShutdowns, type LineKey } from "./chart/useChart";

const EMPTY: Series = { set: "day", bars: [], days: [] };
const LINE_WORDS: Record<LineKey, string> = { a20: "20-day", a50: "50-day", a200: "200-day", vwap: "VWAP" };
const HOLD_MS = 280, PHONE = 620;

export default function PriceChart({ sym, insiders, sites, prevClose, nowMs }: { sym: string; insiders: readonly InsiderRow[]; sites: readonly Site[]; prevClose: number | null; nowMs: number }) {
  const [c, change] = useChoices();
  const [picked, setPicked] = useState<RangeKey | null>(null);
  const [moved, setMoved] = useState<{ key: string; vp: Viewport } | null>(null);
  const [cross, setCross] = useState<number | null>(null);
  const [open, setOpen] = useState(false), [big, setBig] = useState(false);
  const [w, setW] = useState(0);
  const [theme, setTheme] = useState<Theme | null>(null), [hues, setHues] = useState<string[]>([]);
  const box = useRef<HTMLDivElement>(null), read = useRef<HTMLDivElement>(null), under = useRef<HTMLDivElement>(null), canvas = useRef<HTMLCanvasElement>(null);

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
  const mine = moved?.key === key;

  // ── what is drawn with them ──
  const others = useCompare(c.compare, set), otherData = others.map((o) => o.data);
  const notFound = c.compare.filter((_, i) => others[i].isError || (others[i].isSuccess && !others[i].data?.bars.length));
  const comparing = c.compare.length > notFound.length;
  const compare = useMemo<Overlay[]>(() => c.compare.flatMap((x, i) => { const d = otherData[i]; return d?.bars.length && d.set === s.set ? [{ key: x, label: x === "SPY" ? "S&P 500" : x, color: hues[i] ?? "white", values: alignTo(s, d) }] : []; }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [c.compare, s, hues, ...Array.from({ length: 3 }, (_, i) => otherData[i])]);
  const closes = useMemo(() => s.bars.map((b) => b.close), [s]);
  const lines = useMemo<Overlay[]>(() => (comparing ? [] : c.lines.flatMap((k) => {
    if ((k === "vwap") === (s.set === "day")) return [];
    const at = (["a20", "a50", "a200", "vwap"] as const).indexOf(k);
    return [{ key: k, label: LINE_WORDS[k], color: hues[at] ?? "white", values: k === "vwap" ? vwap(s) : sma(closes, k === "a20" ? 20 : k === "a50" ? 50 : 200) }];
  })), [c.lines, comparing, s, closes, hues]);
  const rsiV = useMemo(() => (c.rsi ? rsi(closes) : null), [c.rsi, closes]), macdV = useMemo(() => (c.macd ? macd(closes) : null), [c.macd, closes]);

  // ── marks ──
  const units = useMemo(() => sites.flatMap((x) => x.units.flatMap((u) => (u.nrc ? [u.nrc] : []))), [sites]);
  const dates = useDates(sym, history && (c.marks.includes("report") || c.marks.includes("dividend"))), shut = useShutdowns(units, history && c.marks.includes("plant"));
  const marks = useMemo(() => {
    const all: Mark[] = [];
    if (s.set === "min" && range === "1D") return [];
    if (c.marks.includes("plant")) for (const r of shut.data?.runs ?? []) all.push({ kind: "plant", day: r.from, end: r.to, text: `${r.unit} ${r.to === shut.data?.through ? `has made no power since ${dayWord(r.from, nowMs)}` : `made no power, ${r.from === r.to ? dayWord(r.from, nowMs) : `${dayWord(r.from, nowMs)} to ${dayWord(r.to, nowMs)}`}`}.`, source: "NRC daily reactor reports" });
    if (c.marks.includes("report")) for (const r of dates.data?.reports ?? []) all.push({ kind: "report", day: r.day, text: `Reported results, ${dayWord(r.day, nowMs)}.`, source: "SEC filing", url: r.url });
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
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el); setW(el.clientWidth);
    return () => ro.disconnect();
  }, []);
  const phone = w < PHONE, h = (phone ? 300 : big ? 520 : 350) + (rsiV ? 86 : 0) + (macdV ? 86 : 0);
  const L = layout({ w, h, rsi: rsiV, macd: macdV, marks });
  const at = cross !== null && cross < n ? cross : null;
  const refPrice = range === "1D" && !mine && prevClose && prevClose > 0 ? prevClose : null;
  useEffect(() => {
    const el = canvas.current, ctx = el?.getContext("2d");
    if (!el || !ctx || !theme || !vp || !w) return;
    const dpr = surfacePixelRatio(), pw = Math.round(w * dpr), ph = Math.round(h * dpr);
    if (el.width !== pw || el.height !== ph) { el.width = pw; el.height = ph; }
    const draw = () => { ctx.setTransform(dpr, 0, 0, dpr, 0, 0); paint(ctx, { s, vp, w, h, theme, style: c.style, volume: c.volume, lines, compare, rsi: rsiV, macd: macdV, marks, ref: refPrice, cross: at, phone }); };
    draw();
  });
  // the page's font may arrive after the first drawing
  const [, again] = useState(0);
  useEffect(() => { let live = true; void document.fonts?.ready.then(() => live && again(1)); return () => { live = false; }; }, []);

  // ── moving about ──
  const now = useRef({ vp, n, key, plotW: L.plotW, railY: L.railY, rsiY: L.rsiY, marks, cross: at });
  now.current = { vp, n, key, plotW: L.plotW, railY: L.railY, rsiY: L.rsiY, marks, cross: at };
  const next = useRef<{ vp?: Viewport; cross?: number | null; raf: number }>({ raf: 0 });
  const ask = useCallback((want: { vp?: Viewport; cross?: number | null }) => {
    Object.assign(next.current, want);
    if (next.current.raf) return;
    next.current.raf = requestAnimationFrame(() => {
      const p = next.current; next.current = { raf: 0 };
      if (p.vp) { const go = p.vp; setMoved({ key: now.current.key, vp: go }); }
      if (p.cross !== undefined) setCross(p.cross);
    });
  }, []);
  useEffect(() => () => cancelAnimationFrame(next.current.raf), []);
  const glide = useRef(0), goal = useRef<{ key: string; vp: Viewport } | null>(null);
  /** Buttons and keys move the view smoothly; a finger or a wheel moves it directly. */
  const glideTo = useCallback((to: Viewport) => {
    cancelAnimationFrame(glide.current);
    const from = now.current.vp;
    goal.current = { key: now.current.key, vp: to };
    if (!from || matchMedia("(prefers-reduced-motion: reduce)").matches) return ask({ vp: to });
    const t0 = performance.now();
    const step = (t: number) => {
      const k = Math.min(1, Math.max(0, (t - t0) / 180)), e = 1 - (1 - k) ** 3;
      setMoved({ key: now.current.key, vp: { from: from.from + (to.from - from.from) * e, to: from.to + (to.to - from.to) * e } });
      if (k < 1) glide.current = requestAnimationFrame(step); else goal.current = null;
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
      if (y >= g.railY - 6 && y < g.rsiY + 4) {
        const reach = (16 / g.plotW) * (g.vp.to - g.vp.from), m = g.marks.filter((k) => k.kind !== "insider" && i >= k.i - reach && i <= k.iEnd + reach).sort((a, b) => Math.abs(a.i - i) - Math.abs(b.i - i))[0];
        if (m) return Math.max(m.i, Math.min(m.iEnd, i));
      }
      return i;
    };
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
      if (touch) hold = window.setTimeout(() => { if (drag?.mode === "wait") { drag.mode = "read"; ask({ cross: barAt(p.x, p.y) }); } }, HOLD_MS);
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
        if (drag.mode === "read") ask({ cross: barAt(p.x, p.y) });
        return;
      }
      if (e.pointerType === "mouse") ask({ cross: p.x <= g.plotW ? barAt(p.x, p.y) : null });
    };
    const onUp = (e: PointerEvent) => {
      clearTimeout(hold); down.delete(e.pointerId);
      // a tap reads the price there and leaves it showing; a second tap on the same bar puts it away
      if (e.type === "pointerup" && drag && drag.mode !== "pan" && e.pointerType !== "mouse" && Math.abs(P(e).x - drag.x) <= 5) { const i = barAt(drag.x, drag.y); ask({ cross: i === G().cross ? null : i }); }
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
    else if (step) { const i = Math.max(0, Math.min(g.n - 1, (g.cross ?? g.n) + step)); setCross(i); if (i < g.vp.from || i >= g.vp.to) setMoved({ key: g.key, vp: panBy(g.vp, i < g.vp.from ? i - g.vp.from : i + 1 - g.vp.to, g.n) }); }
    else if (e.key === "+" || e.key === "=") zoom(0.6); else if (e.key === "-") zoom(1.6); else if (e.key === "Escape") setCross(null); else return;
    e.preventDefault();
  };

  // ── words ──
  // the lines above and below the chart keep the tallest height they have needed, so it never moves under a finger
  const shape = JSON.stringify([key, w, c]);
  useHold(read, shape); useHold(under, shape);
  const lo = vp ? Math.max(0, Math.floor(vp.from)) : 0, hi = vp ? Math.min(n - 1, Math.ceil(vp.to) - 1) : 0;
  const end = at ?? hi, bar = s.bars[end];
  const from = refPrice && !comparing ? refPrice : closes[lo];
  const gain = bar && from ? (bar.close / from - 1) * 100 : null;
  const when = (i: number) => (s.set === "day" ? dayWord(s.days[i], nowMs) : range === "1D" && !mine ? clock(s.bars[i].time) : `${dayShort(s.days[i])}, ${clock(s.bars[i].time)}`);
  const px = vp ? L.plotW / (vp.to - vp.from) : 1;
  const here = at === null ? [] : marks.filter((m) => (m.kind === "plant" ? at >= m.i && at <= m.iEnd : Math.abs(m.i - at) * px <= 7)).slice(0, 3);
  const msg = !range || q.isLoading ? "Reading the prices." : q.isError ? "The prices didn\u2019t load. They will be asked for again." : range === "1D" ? "No trades yet today." : `No prices for ${RANGE_WORDS[range]} yet.`;
  const ohlc = (c.style === "candles" || c.style === "bars") && !comparing;

  return (
    <div className="sp-chartwrap" data-big={(big && !phone) || undefined}>
      <div className="sp-chartbar">
        <div className="sp-seg sp-ranges" role="group" aria-label="Time range">
          {RANGE_KEYS.map((r) => <button key={r} type="button" aria-pressed={range === r} disabled={r !== "1D" && !history} onClick={() => { stop(); setPicked(r); setMoved(null); setCross(null); }}>{r}</button>)}
        </div>
        <button type="button" className="sp-btn sp-more" aria-label="Chart options" aria-expanded={open} aria-controls="sp-opts" onClick={() => { if (!open) read.current?.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }); setOpen(!open); }}>{phone ? "More" : "Chart options"}</button>
      </div>
      <div className="sp-read" ref={read} data-busy={(ohlc || c.compare.length + c.lines.length > 0 || c.rsi || c.macd) || undefined}>
        {vp && bar && (
          <>
            <span>{at !== null ? when(at) : mine ? `${when(lo)} to ${when(hi)}` : cap(comparing && range === "1D" ? "since the open" : RANGE_WORDS[range!])}</span>
            {comparing ? <b><i className="sp-dash" style={{ background: "var(--accent)" }} />{sym} {gain !== null && pct(gain)}</b>
              : ohlc && at !== null ? <><span>Open <b>{money(bar.open)}</b></span><span>High <b>{money(bar.high)}</b></span><span>Low <b>{money(bar.low)}</b></span><span>Close <b>{money(bar.close)}</b></span></>
                : at !== null ? <b>{money(bar.close)}</b> : null}
            {!comparing && gain !== null && <b className={gain > 0.004 ? "sp-up" : gain < -0.004 ? "sp-down" : ""}>{pct(gain)}</b>}
            {compare.map((o) => { const a = firstValue(o.values, lo), v = o.values[end]; return <b key={o.key}><i className="sp-dash" style={{ background: o.color }} />{o.label} {a && v ? pct((v / a - 1) * 100) : "no price"}</b>; })}
            {lines.map((o) => <span key={o.key}><i className="sp-dash" style={{ background: o.color }} />{o.label} {o.values[end] === null ? "needs more days" : money(o.values[end]!)}</span>)}
            {c.volume && at !== null && bar.volume > 0 && <span>{shares(bar.volume)} shares</span>}
            {rsiV && <span><i className="sp-dash" style={{ background: "var(--accent-purple)" }} />RSI {rsiV[end] === null ? "needs 15 bars" : rsiV[end]!.toFixed(0)}</span>}
            {macdV && <span><i className="sp-dash" style={{ background: "var(--accent)" }} />MACD {macdV.line[end] === null ? "needs 26 bars" : signed(macdV.line[end]!)}</span>}
          </>
        )}
      </div>
      <div className="sp-chart" ref={box} style={{ height: h }}>
        <canvas ref={canvas} style={{ width: w, height: h, visibility: vp ? undefined : "hidden" }} tabIndex={vp ? 0 : -1} role="img" onKeyDown={onKey} onBlur={() => setCross(null)}
          aria-label={vp && bar && range ? `${sym} price, ${RANGE_WORDS[range]}: from ${money(closes[lo])} to ${money(closes[hi])}. Arrow keys read each ${set === "day" ? "day" : "bar"}.` : `${sym} price`} />
        {!vp && <p className="sp-chartmsg" role="status">{msg}</p>}
        {vp && (!phone || mine) && (
          <div className="sp-zoom" role="group" aria-label="Zoom" style={{ bottom: h - L.priceH + 10 }}>
            {mine && <button type="button" onClick={() => { stop(); setMoved(null); }}>Back to {range}</button>}
            <button type="button" aria-label="Zoom out" disabled={seesAll(vp, n)} onClick={() => zoom(1.7)}>&minus;</button>
            <button type="button" aria-label="Zoom in" onClick={() => zoom(0.6)}>+</button>
            {!phone && <button type="button" aria-pressed={big} onClick={() => setBig(!big)}>{big ? "Smaller" : "Bigger"}</button>}
          </div>
        )}
      </div>
      <div className="sp-under" aria-live="polite" ref={under}>
        {here.length ? here.map((m, i) => <p key={i}>{m.url ? <a href={m.url} target="_blank" rel="noopener noreferrer">{m.text}</a> : m.text} <span className="sp-src">{m.source}</span></p>)
          : vp && <>{marks.length > 0 && <p className="sp-src sp-keyrow">{key2(marks)}</p>}<p className="sp-src">{history ? `Prices since ${dayWord(day.data!.days[0], nowMs, true)}, adjusted for splits. Source: Alpaca.` : "Today\u2019s trades on the IEX exchange. Source: Alpaca."}{set !== "day" && history ? " This range counts trades on the IEX exchange only." : ""}{shut.data?.from && marks.some((m) => m.kind === "plant") ? ` Reactor reports since ${dayWord(shut.data.from, nowMs, true)}.` : ""}</p></>}
      </div>
      {open && <ChartOptions sym={sym} c={c} change={change} daily={set === "day"} history={history} reactors={units.length > 0} notFound={notFound} />}
    </div>
  );
}

function useHold(ref: RefObject<HTMLDivElement | null>, shape: string) {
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
    {marks.some((m) => m.buy) && <span className="sp-k"><i className="sp-key buy" />Insider bought</span>}{marks.some((m) => m.kind === "insider" && !m.buy) && <span className="sp-k"><i className="sp-key" />Insider sold</span>}
    {has("plant") && <span className="sp-k"><i className="sp-key plant" />Reactor shut down</span>}{has("report") && <span className="sp-k">R Reported results</span>}{has("dividend") && <span className="sp-k">D Dividend</span>}
  </>;
}
const cap = (t: string) => t.charAt(0).toUpperCase() + t.slice(1);
const dayWord = (d: string, nowMs: number, year = false) => `${dayShort(d)}${year || d.slice(0, 4) !== new Date(nowMs).toISOString().slice(0, 4) ? `, ${d.slice(0, 4)}` : ""}`;
const shares = (v: number) => (v >= 1e6 ? `${(v / 1e6).toFixed(1)} million` : Math.round(v).toLocaleString("en-US"));
const signed = (v: number) => `${v < 0 ? "\u2212" : "+"}${Math.abs(v).toFixed(2)}`;
