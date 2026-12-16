// AIRPORT WEATHER row (2026-12-16, map work order item 15): the live METAR,
// its recent trend and the TAF for one station, shown in two cards —
//   - the airport-weather card (layer "airport_wx"), full: trend sparklines,
//     the flight-category strip, every TAF period decoded;
//   - the FAA airport card (layer "faa_airports"), as the tie: the same row,
//     headed by the current conditions, with a button that opens the weather
//     card for that station (and turns the weather layer on).
// Data: GET /api/data/airport-wx/:id (server/airportWx.ts — the AWC bulk cache
// poll; the server backfills a cold trend once, rate-capped). RAW, as issued.
//
// Lifecycle (Law IV): one abortable request per selection, one refresh every
// 5 min while the station stays selected (the server polls AWC on the same
// cadence); deselecting aborts and clears the timer. No map layer, no per-frame
// work. Units through lib/units.ts; times through lib/timeDisplay.ts.
import { useEffect, useState, useSyncExternalStore } from "react";
import {
  AIRPORT_WX_POLL_MS, FLIGHT_CAT_COLOR, STATION_ID_RE, airportWxCard, sparkPath, tafLines, trendCats, trendSeries, windWords, visWords, ceilingWords,
  type AirportWxDetail,
} from "@/lib/airportWx";
import { getUnits, subscribeUnits } from "@/lib/units";
import { fmtClockDay, fmtRelative } from "@/lib/timeDisplay";
import { useCardFull } from "@/lib/detailCard";

export function useAirportWeather(opts: { id: string | null | undefined; onOpen?: (d: AirportWxDetail) => void; compact?: boolean }): { row: JSX.Element | null; detail: AirportWxDetail | null } {
  const id = opts.id && STATION_ID_RE.test(opts.id.toUpperCase()) ? opts.id.toUpperCase() : null;
  const [got, setGot] = useState<{ id: string; d: AirportWxDetail | null; failed: string | null } | null>(null);
  useEffect(() => {
    if (!id) { setGot(null); return; }
    setGot(null);
    let stopped = false;
    let ac: AbortController | null = null;
    const load = () => {
      ac?.abort();
      ac = new AbortController();
      fetch(`/api/data/airport-wx/${encodeURIComponent(id)}`, { signal: ac.signal })
        .then(async (r) => {
          if (r.status === 404) return null;
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return (await r.json()) as AirportWxDetail;
        })
        .then((d) => { if (!stopped) setGot({ id, d, failed: null }); })
        .catch((err: unknown) => {
          if (stopped || (err as { name?: string } | null)?.name === "AbortError") return;
          const why = String(err instanceof Error ? err.message : err).slice(0, 80);
          setGot((prev) => (prev && prev.id === id ? { ...prev, failed: why } : { id, d: null, failed: why }));
        });
    };
    load();
    const iv = window.setInterval(load, AIRPORT_WX_POLL_MS);
    return () => { stopped = true; window.clearInterval(iv); ac?.abort(); };
  }, [id]);
  if (!id || !got || got.id !== id) return { row: null, detail: null };
  return { row: <AirportWeatherRow key={id} id={id} d={got.d} failed={got.failed} onOpen={opts.onOpen} compact={!!opts.compact} />, detail: got.d };
}

const SPARK_W = 132, SPARK_H = 22;

function AirportWeatherRow({ id, d, failed, onOpen, compact }: { id: string; d: AirportWxDetail | null; failed: string | null; onOpen?: (d: AirportWxDetail) => void; compact: boolean }) {
  const full = useCardFull();
  const units = useSyncExternalStore(subscribeUnits, getUnits, getUnits);
  const now = Date.now();
  const dim = "var(--flight-ink-dim)";
  const mono = { fontFamily: "var(--font-mono)", fontSize: full ? 12 : 10.5, lineHeight: 1.4, color: dim } as const;
  const o = d?.obs ?? null;
  if (!d) {
    return (
      <div data-testid="airport-wx-row" data-station={id} style={{ padding: "8px 14px 0", ...mono }}>
        {failed ? `Airport weather not read for ${id} (${failed})` : `No current METAR or TAF for ${id} in the Aviation Weather Center cache.`}
      </div>
    );
  }
  const series = trendSeries(d.trend, units);
  const cats = trendCats(d.trend);
  const t0 = d.trend.length ? d.trend[0][0] : now;
  const t1 = d.trend.length ? d.trend[d.trend.length - 1][0] : now;
  const taf = tafLines(d.taf, now, units);
  const card = compact ? airportWxCard(d, now, units) : null;
  return (
    <div data-testid="airport-wx-row" data-station={id} style={{ padding: "8px 14px 0", flex: "0 0 auto", display: "flex", flexDirection: "column", gap: 6 }}>
      {compact && (
        <div style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
          <button
            className="vt-flight-follow" data-vt-airport-wx-open
            style={{ margin: 0, flex: "0 0 auto", padding: "0 12px", minHeight: full ? 44 : 32 }}
            title="Open this airport's weather card (METAR, trend, TAF) and show the airport weather layer"
            onClick={() => onOpen?.(d)}
          >
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" aria-hidden>
              <path d="M12 21V5M12 5l6-2M12 9l6-2M8 21h8" />
            </svg>
            Weather
          </button>
          <div style={{ ...mono, flex: "1 1 auto", minWidth: 0, overflowWrap: "anywhere" }}>
            {o ? (
              <>
                <span style={{ color: FLIGHT_CAT_COLOR[o.cat ?? "none"], fontWeight: 700 }}>{o.cat ?? "No category"}</span>
                <span style={{ color: "var(--flight-ink)" }}>{` · ${windWords(o)} · visibility ${visWords(o.visSm, o.visPlus, units)} · ${ceilingWords(o.ceilingFt, units).replace(" (no broken or overcast layer)", "")}`}</span>
                <div>{`METAR ${d.id}, observed ${fmtRelative(o.t, now)}`}{card?.stats[2] ? ` · ${card.stats[2].value}` : ""}</div>
              </>
            ) : <span>{`No current METAR for ${d.id}; latest TAF below`}</span>}
          </div>
        </div>
      )}
      {cats.length > 1 && (
        <div data-vt-airport-wx-cats aria-label="Flight category, oldest to newest" style={{ display: "flex", gap: 2, alignItems: "center", ...mono }}>
          <span style={{ marginRight: 6 }}>Category</span>
          {cats.map((c) => (
            <span key={c.t} title={`${fmtClockDay(c.t, now)}: ${c.cat ?? "not published"}`}
                  style={{ width: 14, height: 8, borderRadius: 2, background: FLIGHT_CAT_COLOR[c.cat ?? "none"], opacity: c.cat ? 1 : 0.5 }} />
          ))}
        </div>
      )}
      {series.length > 0 && (
        <div data-vt-airport-wx-trend role="list" aria-label={`Recent trend for ${d.id}`}
             style={{ display: "grid", gridTemplateColumns: full ? "1fr" : "repeat(2, minmax(0, 1fr))", gap: "4px 12px", ...mono }}>
          {series.map((s) => {
            const last = s.pts[s.pts.length - 1][1];
            return (
              <div key={s.key} role="listitem" data-vt-wx-series={s.key} style={{ display: "flex", flexDirection: "column", minWidth: 0 }}>
                <span>{s.label} <span style={{ color: "var(--flight-ink)" }}>{`${Math.round(last * 10) / 10} ${s.unit}`}</span></span>
                <svg width="100%" height={SPARK_H} viewBox={`0 0 ${SPARK_W} ${SPARK_H}`} preserveAspectRatio="none" aria-hidden>
                  {s.pts.length > 1
                    ? <polyline points={sparkPath(s.pts, SPARK_W, SPARK_H, t0, t1)} fill="none" stroke={s.color} strokeWidth={1.6} vectorEffect="non-scaling-stroke" />
                    : <circle cx={SPARK_W - 3} cy={SPARK_H / 2} r={2.5} fill={s.color} />}
                </svg>
              </div>
            );
          })}
        </div>
      )}
      <div style={mono}>
        {d.trend.length > 0
          ? `Trend: ${d.trend.length} report${d.trend.length === 1 ? "" : "s"} since ${fmtClockDay(t0, now)} (our 5-minute poll of the AWC cache; a deploy keeps it)`
          : "Trend: no earlier reports held yet"}
      </div>
      {taf.length > 0 && (
        <div data-vt-airport-wx-taf role="list" aria-label={`TAF for ${d.id}`} style={{ ...mono, display: "flex", flexDirection: "column", gap: 3 }}>
          <span style={{ color: "var(--flight-ink)", fontWeight: 600 }}>
            {`TAF${d.taf?.issued ? `, issued ${fmtClockDay(d.taf.issued, now)} (${fmtRelative(d.taf.issued, now)})` : ""}`}
          </span>
          {taf.map((l, i) => <div key={i} role="listitem" style={{ overflowWrap: "anywhere" }}>{l}</div>)}
        </div>
      )}
      <div style={mono}>
        {`AWC cache polled ${fmtRelative(d.at, now)}`}{d.error ? `; the last poll failed (${d.error}), showing the last good one` : ""}{failed ? `; the last refresh of this card failed (${failed})` : ""}.
      </div>
    </div>
  );
}
