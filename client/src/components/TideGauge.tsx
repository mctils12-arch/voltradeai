// TIDE GAUGE row (2026-12-16, map work order item 17): the trend of one CO-OPS
// water-level station on its card — the last 48 h observed against the
// predicted tide (with the next 12 h of prediction drawn ahead of "now"), and
// the residual "observed minus predicted" under it. Data: GET
// /api/data/tide-gauges/:id (server/coopsTides.ts; the server fetches the
// trace once per 10 min per station, capped). RAW, as published.
//
// Lifecycle (Law IV): one abortable request per selection, a refresh every
// 6 min while the station stays selected (CO-OPS publishes 6-minute data);
// deselecting aborts and clears the timer. No map layer, no per-frame work.
// Heights through lib/units.ts; times through lib/timeDisplay.ts.
import { useEffect, useState, useSyncExternalStore } from "react";
import { residColor, tracePath, yRange, DATUM_WORDS, type TideDetail } from "@/lib/tideGauges";
import { fmtMeters, getUnits, subscribeUnits } from "@/lib/units";
import { fmtClockDay, fmtRelative } from "@/lib/timeDisplay";
import { useCardFull } from "@/lib/detailCard";

export const TIDE_ROW_REFRESH_MS = 6 * 60_000;

export function useTideGauge(opts: { id: string | null | undefined }): { row: JSX.Element | null; detail: TideDetail | null } {
  const id = opts.id && /^[0-9A-Za-z]{5,9}$/.test(opts.id) ? opts.id : null;
  const [got, setGot] = useState<{ id: string; d: TideDetail | null; failed: string | null } | null>(null);
  useEffect(() => {
    if (!id) { setGot(null); return; }
    setGot(null);
    let stopped = false;
    let ac: AbortController | null = null;
    const load = () => {
      ac?.abort();
      ac = new AbortController();
      fetch(`/api/data/tide-gauges/${encodeURIComponent(id)}`, { signal: ac.signal })
        .then(async (r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return (await r.json()) as TideDetail; })
        .then((d) => { if (!stopped) setGot({ id, d, failed: null }); })
        .catch((err: unknown) => {
          if (stopped || (err as { name?: string } | null)?.name === "AbortError") return;
          const why = String(err instanceof Error ? err.message : err).slice(0, 80);
          setGot((prev) => (prev && prev.id === id ? { ...prev, failed: why } : { id, d: null, failed: why }));
        });
    };
    load();
    const iv = window.setInterval(load, TIDE_ROW_REFRESH_MS);
    return () => { stopped = true; window.clearInterval(iv); ac?.abort(); };
  }, [id]);
  if (!id || !got || got.id !== id) return { row: null, detail: null };
  return { row: <TideRow key={id} d={got.d} id={id} failed={got.failed} />, detail: got.d };
}

const W = 300, H = 70, HR = 34;

function TideRow({ d, id, failed }: { d: TideDetail | null; id: string; failed: string | null }) {
  const full = useCardFull();
  const units = useSyncExternalStore(subscribeUnits, getUnits, getUnits);
  const now = Date.now();
  const mono = { fontFamily: "var(--font-mono)", fontSize: full ? 12 : 10.5, lineHeight: 1.4, color: "var(--flight-ink-dim)" } as const;
  if (!d) return <div data-testid="tide-row" data-station={id} style={{ padding: "8px 14px 0", ...mono }}>{failed ? `Water level not read for ${id} (${failed})` : "No water level for this station."}</div>;
  const t0 = d.obs.length ? d.obs[0][0] : now - 48 * 3600_000;
  const t1 = d.pred.length ? Math.max(d.pred[d.pred.length - 1][0], now) : now;
  const yr = yRange(d.obs, d.pred);
  const rr = yRange(d.resid, [[t0, 0]]);
  const xNow = ((now - t0) / (t1 - t0 || 1)) * W;
  const last = d.resid.length ? d.resid[d.resid.length - 1][1] : null;
  return (
    <div data-testid="tide-row" data-station={id} style={{ padding: "8px 14px 0", flex: "0 0 auto", display: "flex", flexDirection: "column", gap: 4 }}>
      <div style={{ ...mono, display: "flex", gap: 12, flexWrap: "wrap" }}>
        <span><span style={{ display: "inline-block", width: 14, height: 2, background: "#38bdf8", verticalAlign: "middle", marginRight: 5 }} />Observed</span>
        {d.pred.length > 0 && <span><span style={{ display: "inline-block", width: 14, height: 0, borderTop: "2px dashed #e2e8f0", verticalAlign: "middle", marginRight: 5 }} />Predicted tide</span>}
        <span>{`${fmtMeters(yr ? yr[1] : 0, 1, units)} top · above ${d.datum}`}</span>
      </div>
      {yr ? (
        <svg data-vt-tide-trace width="100%" height={H} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img"
             aria-label={`Water level at ${d.station.name}, last 48 hours observed against the predicted tide`}>
          {d.pred.length > 1 && <polyline data-vt-tide-pred points={tracePath(d.pred, W, H, t0, t1, yr[0], yr[1])} fill="none" stroke="#e2e8f0" strokeOpacity={0.7} strokeWidth={1.3} strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />}
          {d.obs.length > 1 && <polyline data-vt-tide-obs points={tracePath(d.obs, W, H, t0, t1, yr[0], yr[1])} fill="none" stroke="#38bdf8" strokeWidth={1.8} vectorEffect="non-scaling-stroke" />}
          {xNow > 0 && xNow < W && <line x1={xNow} x2={xNow} y1={0} y2={H} stroke="var(--flight-ink-dim)" strokeWidth={1} strokeDasharray="2 3" vectorEffect="non-scaling-stroke" />}
        </svg>
      ) : <div style={mono}>No observed or predicted values to draw.</div>}
      {rr && d.resid.length > 1 && (
        <>
          <div style={mono}>
            Observed minus predicted{" "}
            <span style={{ color: residColor(last), fontWeight: 700 }}>{last == null ? "" : `${last >= 0 ? "+" : "−"}${fmtMeters(Math.abs(last), 2, units)}`}</span>
          </div>
          <svg data-vt-tide-resid width="100%" height={HR} viewBox={`0 0 ${W} ${HR}`} preserveAspectRatio="none" aria-hidden>
            <line x1={0} x2={W} y1={HR - ((0 - rr[0]) / (rr[1] - rr[0] || 1)) * (HR - 2) - 1} y2={HR - ((0 - rr[0]) / (rr[1] - rr[0] || 1)) * (HR - 2) - 1} stroke="var(--flight-ink-dim)" strokeWidth={1} strokeOpacity={0.5} vectorEffect="non-scaling-stroke" />
            <polyline points={tracePath(d.resid, W, HR, t0, t1, rr[0], rr[1])} fill="none" stroke={residColor(last)} strokeWidth={1.6} vectorEffect="non-scaling-stroke" />
          </svg>
        </>
      )}
      <div style={mono}>
        {d.obs.length ? `${d.obs.length} six-minute readings since ${fmtClockDay(t0, now)}${d.pred.length ? `; prediction drawn to ${fmtClockDay(t1, now)}` : ""}. ` : ""}
        {d.predictions === "none-great-lakes" ? "Great Lakes: CO-OPS publishes no tide prediction here, so there is no residual. " : d.predictions === "none-published" ? "No tide prediction is published for this station, so there is no residual. " : ""}
        {`Heights above ${DATUM_WORDS[d.datum] ?? d.datum}.`}
        {d.traceAt ? ` Trace read ${fmtRelative(d.traceAt, now)}.` : ""}{d.traceError ? ` The last read failed (${d.traceError}).` : ""}{failed ? ` The last refresh of this card failed (${failed}).` : ""}
      </div>
    </div>
  );
}
