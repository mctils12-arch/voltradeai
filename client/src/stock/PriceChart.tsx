// PriceChart: one line of closing prices with the days insiders bought or sold marked on it. Plain SVG,
// drawn once per size or data change; the pointer moves one line and one small label.
import { useEffect, useRef, useState } from "react";
import { axisPrices, dayWords, money, RANGES, type InsiderRow, type Range } from "./facts";
import { useBars } from "./useStock";

const H = 270, RIGHT = 54;

export default function PriceChart({ sym, insiders, nowMs }: { sym: string; insiders: readonly InsiderRow[]; nowMs: number }) {
  const [range, setRange] = useState<Range>("1Y");
  const [w, setW] = useState(0);
  const [at, setAt] = useState<number | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const q = useBars(sym, range, true);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el); setW(el.clientWidth);
    return () => ro.disconnect();
  }, []);
  useEffect(() => setAt(null), [range, sym]);

  const bars = q.data ?? [], enough = bars.length >= RANGES[range].least;
  const plot = Math.max(0, w - RIGHT);
  let drawing = null;
  let marks: Array<{ x: number; y: number; row: InsiderRow }> = [];
  if (enough && w > 0) {
    const lo0 = Math.min(...bars.map((b) => b.close)), hi0 = Math.max(...bars.map((b) => b.close)), pad = (hi0 - lo0 || hi0 * 0.01) * 0.08;
    const lo = lo0 - pad, hi = hi0 + pad;
    const X = (i: number) => (i / (bars.length - 1)) * plot, Y = (p: number) => 8 + (1 - (p - lo) / (hi - lo)) * (H - 36);
    const path = bars.map((b, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(b.close).toFixed(1)}`).join("");
    const label = (t: number) => (range === "1D" ? clock(t * 1000) : dayWords(new Date(t * 1000).toISOString(), nowMs));
    if (range !== "1D") {
      marks = insiders.filter((r) => r.kind === "open_market_buy" || r.kind === "open_market_sale").flatMap((row) => {
        const t = Date.parse(`${row.day}T21:00:00Z`) / 1000;
        if (t < bars[0].time || t > bars[bars.length - 1].time + 7 * 86_400) return [];
        let i = bars.findIndex((b) => b.time > t); i = i < 0 ? bars.length - 1 : Math.max(0, i - 1);
        return [{ x: X(i), y: Y(bars[i].close), row }];
      }).slice(0, 12);
    }
    const cur = at === null ? null : bars[at];
    drawing = (
      <>
        <svg width={w} height={H} role="img" aria-label={`${sym} price, ${rangeWords(range)}: from ${money(bars[0].close)} to ${money(bars[bars.length - 1].close)}`}
          onPointerMove={(e) => { const x = e.clientX - e.currentTarget.getBoundingClientRect().left; setAt(Math.max(0, Math.min(bars.length - 1, Math.round((x / plot) * (bars.length - 1))))); }}
          onPointerLeave={() => setAt(null)}>
          {axisPrices(lo, hi).map((p) => (
            <g key={p}><line x1={0} x2={plot} y1={Y(p)} y2={Y(p)} className="sp-grid" /><text x={w} y={Y(p) + 4} textAnchor="end" className="sp-axis">{p >= 10 ? p.toLocaleString("en-US", { maximumFractionDigits: 1 }) : p.toFixed(2)}</text></g>
          ))}
          <path d={`${path}L${plot} ${H - 28}L0 ${H - 28}z`} className="sp-area" />
          <path d={path} className="sp-line" />
          {marks.map((m) => <circle key={`${m.row.key}${m.row.day}`} cx={m.x} cy={m.y} r={5.5} className={`sp-mark${m.row.kind === "open_market_buy" ? " buy" : ""}`} />)}
          {cur && at !== null && <><line x1={X(at)} x2={X(at)} y1={0} y2={H - 28} className="sp-cursor" /><circle cx={X(at)} cy={Y(cur.close)} r={4} className="sp-dot" /></>}
          <text x={0} y={H - 6} className="sp-axis">{label(bars[0].time)}</text>
          <text x={plot} y={H - 6} textAnchor="end" className="sp-axis">{label(bars[bars.length - 1].time)}</text>
        </svg>
        {cur && at !== null && <span className="sp-tip" style={{ left: Math.max(70, Math.min(w - 70, X(at))) }}>{money(cur.close)}<i>{label(cur.time)}</i></span>}
      </>
    );
  }
  return (
    <div className="sp-chartwrap">
      <div className="sp-chartbar">
        <div className="sp-seg" role="group" aria-label="Time range">
          {(Object.keys(RANGES) as Range[]).map((r) => <button key={r} type="button" aria-pressed={range === r} onClick={() => setRange(r)}>{r}</button>)}
        </div>
        {marks.length > 0 && <span className="sp-quiet"><i className="sp-key buy" />Insider bought <i className="sp-key" />Insider sold</span>}
      </div>
      <div className="sp-chart" ref={box}>
        {drawing ?? <p className="sp-chartmsg" role="status">{
          q.isLoading ? "Reading the prices." : q.isError ? "The price history didn\u2019t load. It will be asked for again." : range === "1D"
            ? "No trades yet today." : "The longer price history isn\u2019t connected to this page yet."}</p>}
      </div>
    </div>
  );
}
const clock = (ms: number) => new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", hour: "numeric", minute: "2-digit" }).format(ms);
const rangeWords = (r: Range) => ({ "1D": "today", "1M": "past month", "1Y": "past year", "5Y": "past five years" })[r];
