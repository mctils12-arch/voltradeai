// A year of the stock's own volatility as one picture, with what options
// charge today drawn across it. Both come with the look-up (vol_metrics
// .hv_series, one value a trading day; atm_iv); nothing is fetched here.
import { useState } from "react";

const W = 1000, H = 260;

/** What the picture covers, by its number of trading days: a new listing has no year yet. */
export function volSpan(days: number): { title: string; over: string; start: string } {
  if (days >= 230) return { title: "A year of volatility", over: "the past year", start: "A year ago" };
  return { title: `${days} trading days of volatility`, over: `the past ${days} trading days`, start: `${days - 1} trading days ago` };
}

export function VolYear({ series, implied }: { series: number[]; implied: number | null }) {
  const [at, setAt] = useState<number | null>(null);
  if (series.length < 30) return null;
  const top = Math.max(...series, implied ?? 0) * 1.12;
  const x = (i: number) => (i / (series.length - 1)) * W;
  const y = (v: number) => H - (v / top) * H;
  const line = series.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const last = series[series.length - 1];
  // the next stock can have a shorter history than the point the mouse still rests on
  const i = Math.min(at ?? series.length - 1, series.length - 1);
  const span = volSpan(series.length);
  const ago = series.length - 1 - i;
  const pick = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setAt(Math.round(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (series.length - 1)));
  };
  return (
    <figure className="vt-t-vol">
      <figcaption>
        <h2>{span.title}</h2>
        <p>
          <span><i data-k="own" />Realized, 20 days <b>{series[i].toFixed(1)}%</b>{ago ? <em> {ago} trading {ago === 1 ? "day" : "days"} ago</em> : <em> now</em>}</span>
          {implied !== null ? <span><i data-k="implied" />Implied by options now <b>{implied.toFixed(1)}%</b></span> : null}
        </p>
      </figcaption>
      <div className="vt-t-vol-plot" role="img" onPointerMove={pick} onPointerDown={pick} onPointerLeave={() => setAt(null)}
        aria-label={`Realized volatility over ${span.over}, now ${last.toFixed(1)}%${implied !== null ? `, against ${implied.toFixed(1)}% implied by options` : ""}`}>
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">
          <path d={`${line}V${H}H0Z`} className="area" />
          <path d={line} className="own" />
          {implied !== null ? <line x1="0" x2={W} y1={y(implied)} y2={y(implied)} className="implied" /> : null}
          {at !== null ? <line x1={x(i)} x2={x(i)} y1="0" y2={H} className="cursor" /> : null}
        </svg>
        <span className="vt-t-vol-dot" style={{ left: `${(i / (series.length - 1)) * 100}%`, top: `${(y(series[i]) / H) * 100}%` }} />
      </div>
      <div className="vt-t-vol-x"><span>{span.start}</span><span>Today</span></div>
    </figure>
  );
}
