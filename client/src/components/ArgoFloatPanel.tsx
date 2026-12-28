// The Argo float card's own section: where it has been (drawn on the map while the card's float is selected) and what
// it measured on its last dives, temperature and salinity against depth. Asked once, when the card opens.
import { useEffect, useSyncExternalStore } from "react";
import { useQuery } from "@tanstack/react-query";
import type maplibregl from "maplibre-gl";
import { type ArgoFloat, type Quantity, type TrackMap, depthShown, drawArgoTrack, latestReading, profileChart, removeArgoTrack, trackBounds, trackKm } from "@/lib/argoFloat";
import { fmtCelsius, fmtKm, getUnits, subscribeUnits } from "@/lib/units";
import "./argoFloatPanel.css";

const W = 250, H = 210;
const day = (iso: string) => new Date(iso).toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
const dayYear = (iso: string) => new Date(iso).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });

function useArgoFloat(wmo: string) {
  return useQuery<ArgoFloat>({ queryKey: ["/api/data/argo", wmo], staleTime: 3600_000, retry: 1, queryFn: async ({ signal }) => {
    const r = await fetch(`/api/data/argo/${wmo}`, { signal });
    const j = await r.json().catch(() => null);
    if (!r.ok) throw new Error(j?.error || `HTTP ${r.status}`);
    return j;
  } });
}

/** The selected float's track. Lives beside the card, not in it: folding the card to see the map must not erase it. */
export function ArgoTrack({ wmo, map }: { wmo: string; map: maplibregl.Map | null }) {
  const { data } = useArgoFloat(wmo);
  useEffect(() => {
    if (!data || !map) return;
    const m = map as unknown as TrackMap;
    drawArgoTrack(m, data.track);
    return () => removeArgoTrack(m);
  }, [data, map]);
  return null;
}

export default function ArgoFloatPanel({ wmo, map, onShowTrack }: { wmo: string; map: maplibregl.Map | null; onShowTrack: () => void }) {
  const units = useSyncExternalStore(subscribeUnits, getUnits, getUnits);
  const { data: f, error, refetch } = useArgoFloat(wmo);
  if (error) return <div className="vt-argo-note" role="alert">Track and readings: {String((error as Error).message || error)}. <button type="button" onClick={() => void refetch()}>Try again</button></div>;
  if (!f) return <div className="vt-argo-note" role="status">Loading its track and readings…</div>;
  const now = latestReading(f.profiles), first = f.track[0], last = f.track[f.track.length - 1], box = trackBounds(f.track);
  return (
    <section className="vt-argo" data-vt-argo={wmo}>
      {now && (
        <table className="vt-argo-now" data-testid="argo-latest">
          <caption>Measured by this float on {dayYear(now.t)}</caption>
          <thead><tr><th scope="col">Depth</th><th scope="col">Salinity</th><th scope="col">Water</th></tr></thead>
          <tbody>{now.rows.map((r) => (
            <tr key={r.depthDbar}>
              <th scope="row">{Math.round(depthShown(r.depthDbar, units)).toLocaleString("en-US")} {units === "imperial" ? "ft" : "m"}</th>
              <td>{r.sal == null ? "no reading" : `${r.sal.toFixed(2)} PSU`}</td>
              <td>{r.temp == null ? "no reading" : fmtCelsius(r.temp, 1, units)}</td>
            </tr>
          ))}</tbody>
        </table>
      )}
      <div className="vt-argo-row">
        <span><b>{f.track.length}</b> {f.track.length === 1 ? "dive" : "dives"} since {dayYear(first.t)}{f.track.length > 1 && <> · about <b>{fmtKm(trackKm(f.track), 0)}</b> drifted</>}</span>
        {box && <button type="button" onClick={() => {
          map?.fitBounds(box, { padding: { top: 120, bottom: 160, left: 60, right: 60 }, maxZoom: 9, duration: 900 });
          onShowTrack();
        }}>Show track</button>}
      </div>
      {f.profiles.length > 0 && (
        <div className="vt-argo-key" aria-label="Dives shown, oldest to newest">
          {(profileChart(f.profiles, "temp", W, H, units) ?? profileChart(f.profiles, "sal", W, H, units))?.lines.map((l) => (
            <span key={l.c}><i style={{ background: l.color }} aria-hidden />#{l.c} {day(l.t)}</span>
          ))}
        </div>
      )}
      <Chart f={f} q="temp" title={`Water temperature (${units === "imperial" ? "°F" : "°C"})`} />
      <Chart f={f} q="sal" title="Salinity (PSU)" />
      <div className="vt-argo-src">Last reading {dayYear(last.t)}. Depth from pressure (about 1% off). PSU is about the grams of salt in a kilogram of seawater. Only readings the Argo data centers flag good. Argo Program, CC BY 4.0.</div>
    </section>
  );

  function Chart({ f, q, title }: { f: ArgoFloat; q: Quantity; title: string }) {
    const c = profileChart(f.profiles, q, W, H, units);
    if (!c) return <div className="vt-argo-note">{title}: no readings flagged good on its last dives.</div>;
    const x = (v: number) => ((v - c.x.min) / (c.x.max - c.x.min)) * W, y = (v: number) => (v / c.y.max) * H;
    return (
      <figure className="vt-argo-chart">
        <figcaption>{title}</figcaption>
        <svg viewBox={`-52 -6 ${W + 66} ${H + 30}`} role="img" aria-label={`${title} against depth for the last ${c.lines.length} dives`}>
          {c.y.ticks.map((t) => <g key={t}><line x1={0} x2={W} y1={y(t)} y2={y(t)} className="grid" /><text x={-6} y={y(t) + 3.5} textAnchor="end">{t.toLocaleString("en-US")}</text></g>)}
          {c.x.ticks.map((t) => <text key={t} x={x(t)} y={H + 16} textAnchor="middle">{t}</text>)}
          <text x={-52} y={2} className="unit">{units === "imperial" ? "ft" : "m"}</text>
          {c.lines.map((l, i) => <path key={l.c} d={l.d} stroke={l.color} strokeWidth={i === c.lines.length - 1 ? 2.2 : 1.4}><title>{`Dive ${l.c}, ${dayYear(l.t)}`}</title></path>)}
        </svg>
      </figure>
    );
  }
}
