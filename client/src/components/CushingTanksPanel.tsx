// The oil tank card's chart: one tank's level over the past year, or the whole hub's total beside the government's
// weekly count. Asked for when the card opens. Slide a finger or the mouse along it to read a day.
import { useId, useRef, useState, type PointerEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import { TANKS_URL, day, type TankDoc } from "@/lib/cushingTanks";
import { type Frame, type Reading, dayMs, linePath, msAt, nearest, since, timeTicks, valueTicks, xOf, yOf } from "@/lib/timeChart";
import "./cushingTanksPanel.css";

interface Series { name: string; cls: string; points: Reading[]; gapDays: number; dots?: boolean }
const W = 340, H = 168;

function TimeChart({ title, series, lo, hi, show, axis }: { title: string; series: Series[]; lo: number; hi: number; /** a value in words */ show: (v: number) => string; axis: (v: number) => string }) {
  const [at, setAt] = useState<number | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  const label = useId();
  const all = series.flatMap((s) => s.points);
  if (all.length < 2) return <div className="vt-tanks-note">Not enough readings yet for a chart.</div>;
  const ticks = valueTicks(lo, hi), xs = all.map((p) => dayMs(p[0]));
  const f: Frame = { x0: Math.min(...xs), x1: Math.max(...xs), lo: ticks[0], hi: ticks[ticks.length - 1], w: W, h: H, left: 40, right: 8, top: 8, bottom: 22 };
  const read = (e: PointerEvent) => {
    const r = svg.current?.getBoundingClientRect();
    if (r) setAt(Math.max(f.x0, Math.min(f.x1, msAt(f, ((e.clientX - r.left) / r.width) * W))));
  };
  const shown = series.map((s) => ({ s, p: at == null ? s.points[s.points.length - 1] : nearest(s.points, at) }));
  return (
    <figure className="vt-tanks-chart">
      <figcaption id={label}>{title}</figcaption>
      <div className="vt-tanks-read" aria-live="off">
        {shown.map(({ s, p }) => p && (
          <span key={s.name}><i className={s.cls} aria-hidden />{series.length > 1 && <>{s.name} </>}<b>{show(p[1])}</b> {day(p[0])}</span>
        ))}
      </div>
      <svg ref={svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby={label}
           onPointerDown={read} onPointerMove={(e) => { if (e.pointerType === "mouse" || e.buttons) read(e); }} onPointerLeave={() => setAt(null)}>
        {ticks.map((v) => <g key={v}><line className="grid" x1={f.left} x2={W - f.right} y1={yOf(f, v)} y2={yOf(f, v)} /><text x={f.left - 6} y={yOf(f, v) + 3.5} textAnchor="end">{axis(v)}</text></g>)}
        {timeTicks(f.x0, f.x1).map((t) => <text key={t.ms} x={xOf(f, t.ms)} y={H - 6} textAnchor={xOf(f, t.ms) > W - 24 ? "end" : "middle"}>{t.label}</text>)}
        {series.map((s) => <path key={s.name} className={s.cls} d={linePath(f, s.points, s.gapDays)} />)}
        {series.filter((s) => s.dots).flatMap((s) => s.points.map((p) => <circle key={s.name + p[0]} className={s.cls} cx={xOf(f, dayMs(p[0]))} cy={yOf(f, p[1])} r={2.4} />))}
        {at != null && <line className="cross" x1={xOf(f, at)} x2={xOf(f, at)} y1={f.top} y2={H - f.bottom} />}
        {shown.map(({ s, p }) => p && <circle key={s.name} className={`${s.cls} now`} cx={xOf(f, dayMs(p[0]))} cy={yOf(f, p[1])} r={4} />)}
      </svg>
      <details>
        <summary>Show the numbers</summary>
        <div className="vt-tanks-tables">
          {series.map((s) => (
            <table key={s.name}>
              <caption>{s.name}</caption>
              <tbody>{s.points.slice(-26).reverse().map((p) => <tr key={p[0]}><th scope="row">{day(p[0])}</th><td>{show(p[1])}</td></tr>)}</tbody>
            </table>
          ))}
        </div>
      </details>
    </figure>
  );
}

function useTanks<T>(url: string) {
  return useQuery<T>({ queryKey: [url], staleTime: 900_000, retry: 1, queryFn: async ({ signal }) => {
    const r = await fetch(url, { signal });
    const j = await r.json().catch(() => null);
    if (!r.ok) throw new Error(j?.error || `HTTP ${r.status}`);
    return j;
  } });
}
const Waiting = ({ error, again }: { error: unknown; again: () => void }) => error
  ? <div className="vt-tanks-note" role="alert">The history didn't load. <button type="button" onClick={again}>Try again</button></div>
  : <div className="vt-tanks-note" role="status">Loading its history…</div>;

function OneTank({ id }: { id: string }) {
  const { data, error, refetch } = useTanks<{ id: string; levels: Reading[] }>(`${TANKS_URL}?tank=${encodeURIComponent(id)}`);
  if (!data) return <Waiting error={error} again={() => void refetch()} />;
  const last = data.levels[data.levels.length - 1];
  const from = last ? new Date(dayMs(last[0]) - 365 * 86_400_000).toISOString().slice(0, 10) : "";
  const year = since(data.levels, from);
  return <TimeChart title="How full, over the past year" lo={0} hi={100} show={(v) => `${v}% full`} axis={(v) => `${v}%`}
    series={[{ name: "Read from pictures", cls: "sat", points: year, gapDays: 45, dots: true }]} />;
}

/** The checked years: the readings were tuned on 2017 to 2022, so the comparison starts after them. */
function Hub() {
  const { data: d, error, refetch } = useTanks<TankDoc>(TANKS_URL);
  if (!d) return <Waiting error={error} again={() => void refetch()} />;
  const hub = since(d.hub.map((h) => [h.date, h.mbbl] as Reading), "2023-01-01"), eia = since(d.eia, "2023-01-01");
  const vals = [...hub, ...eia].map((p) => p[1]);
  return <TimeChart title="Million barrels at Cushing since 2023" lo={Math.min(...vals)} hi={Math.max(...vals)} show={(v) => v.toFixed(1)} axis={(v) => String(v)}
    series={[{ name: "Government's count", cls: "eia", points: eia, gapDays: 20 }, { name: "Read from pictures", cls: "sat", points: hub, gapDays: 45 }]} />;
}

export default function CushingTanksPanel({ id }: { id: string }) {
  return <section className="vt-tanks" data-vt-tanks={id}>{id === "hub" ? <Hub /> : <OneTank id={id} />}</section>;
}
